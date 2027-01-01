use super::*;

// Expectations are the InputForm of wolframscript.
fn check(cases: &[(&str, &str)]) {
  for (code, expected) in cases {
    let input_form = format!("ToString[{code}, InputForm]");
    let actual = interpret(&input_form).unwrap();
    if !same_up_to_libm(&actual, expected) {
      assert_eq!(actual, *expected, "{code}");
    }
  }
}

/// Whether two outputs are equal except for the last digits of machine reals,
/// which depend on the platform's math library. Everything else, including
/// numbers with fewer than 15 digits, has to match exactly.
fn same_up_to_libm(actual: &str, expected: &str) -> bool {
  let split = |text: &str| -> (String, Vec<f64>) {
    let mut rest = String::new();
    let mut reals = Vec::new();
    let mut number = String::new();
    for c in text.chars().chain(std::iter::once('\n')) {
      if c.is_ascii_digit() || c == '.' {
        number.push(c);
        continue;
      }
      let digits = number.trim_start_matches(['0', '.']).len();
      match number.parse() {
        // A backquote would mark an arbitrary-precision number.
        Ok(real) if number.contains('.') && digits >= 15 && c != '`' => {
          reals.push(real);
          rest.push('~');
        }
        _ => rest.push_str(&number),
      }
      number.clear();
      rest.push(c);
    }
    (rest, reals)
  };
  if actual == expected {
    return true;
  }
  let (rest, reals) = split(actual);
  let (expected_rest, expected_reals) = split(expected);
  rest == expected_rest
    && reals
      .iter()
      .zip(&expected_reals)
      .all(|(a, b)| (a - b).abs() <= 1e-14 * b.abs())
}

#[test]
fn machine_reals_match_up_to_the_last_digits() {
  let same = same_up_to_libm;
  assert!(same("-0.5997880977781291", "-0.5997880977781292"));
  assert!(same("{1, 2.718281828459045*x}", "{1, 2.718281828459046*x}"));
  // A wrong digit further up, sign, structure, or exact number
  assert!(!same("-0.5997880977781291", "-0.5997880977791291"));
  assert!(!same("0.5997880977781291", "-0.5997880977781291"));
  assert!(!same("f[2.718281828459045]", "g[2.718281828459045]"));
  assert!(!same("1.5", "1.6"));
  assert!(!same("1234567890123456", "1234567890123457"));
  assert!(!same("2.718281828459045`20.", "2.718281828459046`20."));
  assert!(!same("{2.718281828459045}", "{2.718281828459045, 1}"));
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

#[test]
fn transformed_fields_and_charts() {
  check(&[
    (
      "TransformedField[\"Polar\"->\"Cartesian\",r^2,{r,t}->{x,y}]",
      "x^2 + y^2",
    ),
    (
      "TransformedField[\"Polar\"->\"Cartesian\",r Cos[t],{r,t}->{x,y}]",
      "x",
    ),
    (
      "TransformedField[\"Polar\"->\"Cartesian\",t,{r,t}->{x,y}]",
      "ArcTan[x, y]",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",x^2+y^2,{x,y}->{r,t}]",
      "r^2*Cos[t]^2 + r^2*Sin[t]^2",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",x y,{x,y}->{r,t}]",
      "r^2*Cos[t]*Sin[t]",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",{x,y},{x,y}->{r,t}]",
      "{r*Cos[t]^2 + r*Sin[t]^2, 0}",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",{-y,x},{x,y}->{r,t}]",
      "{0, r*Cos[t]^2 + r*Sin[t]^2}",
    ),
    (
      "TransformedField[\"Polar\"->\"Cartesian\",{r,0},{r,t}->{x,y}]",
      "{x, y}",
    ),
    (
      "TransformedField[\"Polar\"->\"Cartesian\",{0,r},{r,t}->{x,y}]",
      "{-y, x}",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Spherical\",x^2+y^2+z^2,{x,y,z}->{r,t,p}]",
      "r^2*Cos[t]^2 + r^2*Cos[p]^2*Sin[t]^2 + r^2*Sin[p]^2*Sin[t]^2",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Spherical\",{x,y,z},{x,y,z}->{r,t,p}]",
      "{r*Cos[t]^2 + r*Cos[p]^2*Sin[t]^2 + r*Sin[p]^2*Sin[t]^2, -(r*Cos[t]*Sin[t]) + r*Cos[p]^2*Cos[t]*Sin[t] + r*Cos[t]*Sin[p]^2*Sin[t], 0}",
    ),
    (
      "TransformedField[\"Spherical\"->\"Cartesian\",r,{r,t,p}->{x,y,z}]",
      "Sqrt[x^2 + y^2 + z^2]",
    ),
    (
      "TransformedField[\"Spherical\"->\"Cartesian\",{1/r^2,0,0},{r,t,p}->{x,y,z}]",
      "{x/(x^2 + y^2 + z^2)^(3/2), y/(x^2 + y^2 + z^2)^(3/2), z/(x^2 + y^2 + z^2)^(3/2)}",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Cylindrical\",{-y,x,z},{x,y,z}->{r,t,h}]",
      "{0, r*Cos[t]^2 + r*Sin[t]^2, h}",
    ),
    (
      "TransformedField[\"Cylindrical\"->\"Cartesian\",r^2 z,{r,t,z}->{x,y,w}]",
      "w*(x^2 + y^2)",
    ),
    (
      "TransformedField[\"Cylindrical\"->\"Spherical\",r z,{r,t,z}->{a,b,c}]",
      "a^2*Cos[b]*Sin[b]",
    ),
    (
      "TransformedField[\"Spherical\"->\"Cylindrical\",{r,0,0},{r,t,p}->{a,b,c}]",
      "{a, 0, c}",
    ),
    (
      "TransformedField[\"Polar\"->\"Cartesian\",{{r,0},{0,1}},{r,t}->{x,y}]",
      "{{y^2/(x^2 + y^2) + x^2/Sqrt[x^2 + y^2], -((x*y)/(x^2 + y^2)) + (x*y)/Sqrt[x^2 + y^2]}, {-((x*y)/(x^2 + y^2)) + (x*y)/Sqrt[x^2 + y^2], x^2/(x^2 + y^2) + y^2/Sqrt[x^2 + y^2]}}",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",f[x,y],{x,y}->{r,t}]",
      "f[r*Cos[t], r*Sin[t]]",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",5,{x,y}->{r,t}]",
      "5",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Cartesian\",{x,y},{x,y}->{r,t}]",
      "{r, t}",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Elliptic\",x,{x,y}->{u,v}]",
      "*Cos[v]*Cosh[u]",
    ),
    (
      "TransformedField[\"Cartesian\"->\"PlanarParabolic\",{x,y},{x,y}->{u,v}]",
      "{(u*v^2)/Sqrt[u^2 + v^2] + (u*(u^2 - v^2))/(2*Sqrt[u^2 + v^2]), (u^2*v)/Sqrt[u^2 + v^2] - (v*(u^2 - v^2))/(2*Sqrt[u^2 + v^2])}",
    ),
    ("TransformedField[\"Polar\"->\"Polar\",r,{r,t}->{a,b}]", "a"),
    (
      "TransformedField[a,r,{r,t}->{x,y}]",
      "TransformedField[a, r, {r, t} -> {x, y}]",
    ),
    (
      "TransformedField[{\"Cartesian\",2}->\"Polar\",x,{x,y}->{r,t}]",
      "r*Cos[t]",
    ),
    (
      "TransformedField[\"Polar\"->\"Cartesian\",Sin[2t],{r,t}->{x,y}]",
      "Sin[2*ArcTan[x, y]]",
    ),
    (
      "TransformedField[\"Polar\"->\"Cartesian\",r^n Cos[n t],{r,t}->{x,y}]",
      "(x^2 + y^2)^(n/2)*Cos[n*ArcTan[x, y]]",
    ),
    (
      "TransformedField[\"Polar\"->\"Cartesian\",{Cos[t],Sin[t]},{r,t}->{x,y}]",
      "{x^2/(x^2 + y^2) - y^2/(x^2 + y^2), (2*x*y)/(x^2 + y^2)}",
    ),
    (
      "CoordinateTransformData[\"Cartesian\"->\"Polar\",\"OrthonormalBasisRotation\",{x,y}]",
      "{{x/Sqrt[x^2 + y^2], -(y/Sqrt[x^2 + y^2])}, {y/Sqrt[x^2 + y^2], x/Sqrt[x^2 + y^2]}}",
    ),
    (
      "CoordinateTransformData[\"Polar\"->\"Cartesian\",\"OrthonormalBasisRotation\",{r,t}]",
      "{{Cos[t], Sin[t]}, {-Sin[t], Cos[t]}}",
    ),
    (
      "CoordinateTransformData[\"Spherical\"->\"Cartesian\",\"OrthonormalBasisRotation\",{r,t,p}]",
      "{{Cos[p]*Sin[t], Sin[p]*Sin[t], Cos[t]}, {Cos[p]*Cos[t], Cos[t]*Sin[p], -Sin[t]}, {-Sin[p], Cos[p], 0}}",
    ),
    (
      "CoordinateTransformData[\"Cartesian\"->\"Spherical\",\"OrthonormalBasisRotation\",{x,y,z}]",
      "{{x/Sqrt[x^2 + y^2 + z^2], (x*z)/(Sqrt[x^2 + y^2]*Sqrt[x^2 + y^2 + z^2]), -(y/Sqrt[x^2 + y^2])}, {y/Sqrt[x^2 + y^2 + z^2], (y*z)/(Sqrt[x^2 + y^2]*Sqrt[x^2 + y^2 + z^2]), x/Sqrt[x^2 + y^2]}, {z/Sqrt[x^2 + y^2 + z^2], -(Sqrt[x^2 + y^2]/Sqrt[x^2 + y^2 + z^2]), 0}}",
    ),
    (
      "CoordinateTransformData[\"Cylindrical\"->\"Cartesian\",\"OrthonormalBasisRotation\",{r,t,z}]",
      "{{Cos[t], Sin[t], 0}, {-Sin[t], Cos[t], 0}, {0, 0, 1}}",
    ),
    (
      "CoordinateTransformData[\"Cartesian\"->\"Cylindrical\",\"OrthonormalBasisRotation\",{x,y,z}]",
      "{{x/Sqrt[x^2 + y^2], -(y/Sqrt[x^2 + y^2]), 0}, {y/Sqrt[x^2 + y^2], x/Sqrt[x^2 + y^2], 0}, {0, 0, 1}}",
    ),
    (
      "CoordinateTransformData[\"Cylindrical\"->\"Spherical\",\"OrthonormalBasisRotation\",{r,t,z}]",
      "{{r/Sqrt[r^2 + z^2], z/Sqrt[r^2 + z^2], 0}, {0, 0, 1}, {z/Sqrt[r^2 + z^2], -(r/Sqrt[r^2 + z^2]), 0}}",
    ),
    (
      "CoordinateTransformData[\"Spherical\"->\"Cylindrical\",\"OrthonormalBasisRotation\",{r,t,p}]",
      "{{Sin[t], 0, Cos[t]}, {Cos[t], 0, -Sin[t]}, {0, 1, 0}}",
    ),
    (
      "CoordinateTransformData[\"Polar\"->\"Cartesian\",\"Properties\"]",
      "{\"InverseMappingJacobian\", \"Mapping\", \"MappingJacobian\", \"MappingJacobianDeterminant\", \"OrthonormalBasisRotation\", \"StandardName\"}",
    ),
    (
      "CoordinateTransform[\"Cylindrical\"->\"Spherical\",{r,t,z}]",
      "{Sqrt[r^2 + z^2], ArcTan[z, r], t}",
    ),
    (
      "CoordinateTransform[\"Spherical\"->\"Cylindrical\",{r,t,p}]",
      "{r*Sin[t], p, r*Cos[t]}",
    ),
    (
      "CoordinateTransform[\"Cartesian\"->\"Spherical\",{x,y,z}]",
      "{Sqrt[x^2 + y^2 + z^2], ArcTan[z, Sqrt[x^2 + y^2]], ArcTan[x, y]}",
    ),
    (
      "CoordinateTransform[\"Cartesian\"->\"Cylindrical\",{x,y,z}]",
      "{Sqrt[x^2 + y^2], ArcTan[x, y], z}",
    ),
    (
      "CoordinateTransform[\"Cartesian\"->\"Cartesian\",{x,y,z}]",
      "{x, y, z}",
    ),
    ("CoordinateTransform[\"Polar\"->\"Polar\",{r,t}]", "{r, t}"),
    (
      "CoordinateTransform[\"Elliptic\"->\"Cartesian\",{u,v}]",
      "{*Cos[v]*Cosh[u], *Sin[v]*Sinh[u]}",
    ),
    (
      "CoordinateTransform[{\"Cartesian\",2}->\"Polar\",{x,y}]",
      "{Sqrt[x^2 + y^2], ArcTan[x, y]}",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",{x^2,y^2},{x,y}->{r,t}]",
      "{r^2*Cos[t]^3 + r^2*Sin[t]^3, -(r^2*Cos[t]^2*Sin[t]) + r^2*Cos[t]*Sin[t]^2}",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",{1,0},{x,y}->{r,t}]",
      "{Cos[t], -Sin[t]}",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",{{1,0},{0,1}},{x,y}->{r,t}]",
      "{{Cos[t]^2 + Sin[t]^2, 0}, {0, Cos[t]^2 + Sin[t]^2}}",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",{{a,b},{c,d}},{x,y}->{r,t}]",
      "{{a*Cos[t]^2 + b*Cos[t]*Sin[t] + c*Cos[t]*Sin[t] + d*Sin[t]^2, b*Cos[t]^2 - a*Cos[t]*Sin[t] + d*Cos[t]*Sin[t] - c*Sin[t]^2}, {c*Cos[t]^2 - a*Cos[t]*Sin[t] + d*Cos[t]*Sin[t] - b*Sin[t]^2, d*Cos[t]^2 - b*Cos[t]*Sin[t] - c*Cos[t]*Sin[t] + a*Sin[t]^2}}",
    ),
    (
      "TransformedField[\"Cylindrical\"->\"Cartesian\",{0,1/r,0},{r,t,z}->{x,y,w}]",
      "{-(y/(x^2 + y^2)), x/(x^2 + y^2), 0}",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Spherical\",{0,0,1},{x,y,z}->{r,t,p}]",
      "{Cos[t], -Sin[t], 0}",
    ),
    (
      "TransformedField[\"Cylindrical\"->\"Spherical\",{r,0,z},{r,t,z}->{a,b,c}]",
      "{a*Cos[b]^2 + a*Sin[b]^2, 0, 0}",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",x+y==1,{x,y}->{r,t}]",
      "r*Cos[t] + r*Sin[t] == 1",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",x,{x,y}:>{r,t}]",
      "r*Cos[t]",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",x,{x[1],x[2]}->{r,t}]",
      "x",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",x[1],{x[1],x[2]}->{r,t}]",
      "r*Cos[t]",
    ),
    (
      "TransformedField[\"Polar\"->\"Cartesian\",{1/r^2,0},{r,t}->{x,y}]",
      "{x/(x^2 + y^2)^(3/2), y/(x^2 + y^2)^(3/2)}",
    ),
    (
      "TransformedField[\"Polar\"->\"Cartesian\",{r Cos[t],r Sin[t]},{r,t}->{x,y}]",
      "{x^2/Sqrt[x^2 + y^2] - y^2/Sqrt[x^2 + y^2], (2*x*y)/Sqrt[x^2 + y^2]}",
    ),
    (
      "CoordinateTransformData[\"Cartesian\"->\"Polar\",\"InverseMappingJacobian\",{x,y}]",
      "{{x/Sqrt[x^2 + y^2], -y}, {y/Sqrt[x^2 + y^2], x}}",
    ),
    (
      "CoordinateTransformData[\"Polar\"->\"Cartesian\",\"InverseMappingJacobian\",{r,t}]",
      "{{Cos[t], Sin[t]}, {-(Sin[t]/r), Cos[t]/r}}",
    ),
    (
      "CoordinateTransformData[\"Spherical\"->\"Cartesian\",\"InverseMappingJacobian\",{r,t,p}]",
      "{{Cos[p]*Sin[t], Sin[p]*Sin[t], Cos[t]}, {(Cos[p]*Cos[t])/r, (Cos[t]*Sin[p])/r, -(Sin[t]/r)}, {-((Csc[t]*Sin[p])/r), (Cos[p]*Csc[t])/r, 0}}",
    ),
    (
      "CoordinateTransformData[\"Polar\"->\"Cartesian\",\"StandardName\"]",
      "{\"Polar\" -> \"Cartesian\", \"Euclidean\", 2}",
    ),
    (
      "CoordinateTransformData[\"Spherical\"->\"Cartesian\",\"StandardName\"]",
      "{\"Spherical\" -> \"Cartesian\", \"Euclidean\", 3}",
    ),
    (
      "CoordinateTransformData[\"Properties\"]",
      "{\"InverseMappingJacobian\", \"Mapping\", \"MappingJacobian\", \"MappingJacobianDeterminant\", \"OrthonormalBasisRotation\", \"StandardName\"}",
    ),
    (
      "CoordinateTransformData[\"PlanarParabolic\"->\"Cartesian\",\"OrthonormalBasisRotation\",{u,v}]",
      "{{u/Sqrt[u^2 + v^2], v/Sqrt[u^2 + v^2]}, {-(v/Sqrt[u^2 + v^2]), u/Sqrt[u^2 + v^2]}}",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",{{{1,0},{0,0}},{{0,0},{0,0}}},{x,y}->{r,t}]",
      "{{{Cos[t]^3, -(Cos[t]^2*Sin[t])}, {-(Cos[t]^2*Sin[t]), Cos[t]*Sin[t]^2}}, {{-(Cos[t]^2*Sin[t]), Cos[t]*Sin[t]^2}, {Cos[t]*Sin[t]^2, -Sin[t]^3}}}",
    ),
    (
      "TransformedField[\"Cartesian\"->\"PlanarParabolic\",x^2,{x,y}->{u,v}]",
      "(u^2 - v^2)^2/4",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",D[f[x,y],{{x,y}}],{x,y}->{r,t}]",
      "{Sin[t]*Derivative[0, 1][f][r*Cos[t], r*Sin[t]] + Cos[t]*Derivative[1, 0][f][r*Cos[t], r*Sin[t]], Cos[t]*Derivative[0, 1][f][r*Cos[t], r*Sin[t]] - Sin[t]*Derivative[1, 0][f][r*Cos[t], r*Sin[t]]}",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",{x/Sqrt[x^2+y^2],y/Sqrt[x^2+y^2]},{x,y}->{r,t}]",
      "{(r*Cos[t]^2)/Sqrt[r^2*Cos[t]^2 + r^2*Sin[t]^2] + (r*Sin[t]^2)/Sqrt[r^2*Cos[t]^2 + r^2*Sin[t]^2], 0}",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",(x+y)^2,{x,y}->{r,t}]",
      "(r*Cos[t] + r*Sin[t])^2",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",{(x+y)^2,0},{x,y}->{r,t}]",
      "{Cos[t]*(r*Cos[t] + r*Sin[t])^2, -(Sin[t]*(r*Cos[t] + r*Sin[t])^2)}",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",{x+y,x-y},{x,y}->{r,t}]",
      "{Sin[t]*(r*Cos[t] - r*Sin[t]) + Cos[t]*(r*Cos[t] + r*Sin[t]), Cos[t]*(r*Cos[t] - r*Sin[t]) - Sin[t]*(r*Cos[t] + r*Sin[t])}",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",x,{x,y}->{Subscript[r,1],t}]",
      "Cos[t]*Subscript[r, 1]",
    ),
  ]);
}

#[test]
fn trigonometry_of_a_point_angle() {
  check(&[
    ("Cos[ArcTan[x,y]]", "x/Sqrt[x^2 + y^2]"),
    ("Sin[ArcTan[x,y]]", "y/Sqrt[x^2 + y^2]"),
    ("Tan[ArcTan[x,y]]", "y/x"),
    ("Cot[ArcTan[x,y]]", "x/y"),
    ("Sec[ArcTan[x,y]]", "Sqrt[x^2 + y^2]/x"),
    ("Csc[ArcTan[x,y]]", "Sqrt[x^2 + y^2]/y"),
    ("Cos[2ArcTan[x,y]]", "Cos[2*ArcTan[x, y]]"),
    ("Cos[-ArcTan[x,y]]", "x/Sqrt[x^2 + y^2]"),
    ("Sin[-ArcTan[x,y]]", "-(y/Sqrt[x^2 + y^2])"),
    ("Sin[ArcTan[x,y]/2]", "Sin[ArcTan[x, y]/2]"),
    (
      "Sin[ArcTan[z,Sqrt[x^2+y^2]]]",
      "Sqrt[x^2 + y^2]/Sqrt[x^2 + y^2 + z^2]",
    ),
    ("Cos[ArcTan[z,Sqrt[x^2+y^2]]]", "z/Sqrt[x^2 + y^2 + z^2]"),
    ("Tan[ArcTan[z,Sqrt[x^2+y^2]]]", "Sqrt[x^2 + y^2]/z"),
    (
      "Sin[ArcTan[r Cos[t],r Sin[t]]]",
      "(r*Sin[t])/Sqrt[r^2*Cos[t]^2 + r^2*Sin[t]^2]",
    ),
    ("Sin[ArcTan[1,x]]", "x/Sqrt[1 + x^2]"),
    ("Cos[ArcTan[1,x]]", "1/Sqrt[1 + x^2]"),
    ("Sin[ArcTan[x,1]]", "1/Sqrt[1 + x^2]"),
    ("Sin[ArcTan[x,0]]", "0"),
    ("Cos[ArcTan[0,y]]", "0"),
    ("Sin[ArcTan[2x,2y]]", "(2*y)/Sqrt[4*x^2 + 4*y^2]"),
    ("Cos[ArcTan[-x,y]]", "-(x/Sqrt[x^2 + y^2])"),
    ("Cos[ArcTan[x,-y]]", "x/Sqrt[x^2 + y^2]"),
    ("Cos[Pi/2-ArcTan[x,y]]", "y/Sqrt[x^2 + y^2]"),
    ("Cos[a+ArcTan[x,y]]", "Cos[a + ArcTan[x, y]]"),
    ("Sin[ArcTan[a+b,c]]", "c/Sqrt[(a + b)^2 + c^2]"),
    ("Sinh[ArcTan[x,y]]", "Sinh[ArcTan[x, y]]"),
    ("E^(I ArcTan[x,y])", "E^(I*ArcTan[x, y])"),
    ("Cos[ArcTan[f[x],g[x]]]", "f[x]/Sqrt[f[x]^2 + g[x]^2]"),
    ("Cos[ArcTan[x,x]]", "x/(Sqrt[2]*Sqrt[x^2])"),
    ("Cos[ArcTan[x,I]]", "x/Sqrt[-1 + x^2]"),
    ("Cos[ArcTan[x,2.5]]", "x/Sqrt[6.25 + x^2]"),
    ("Sin[ArcTan[Sqrt[a],Sqrt[b]]]", "Sqrt[b]/Sqrt[a + b]"),
    ("Cos[ArcTan[r,Sqrt[a-r^2]]]", "r/Sqrt[a]"),
    ("Sin[ArcTan[x^2,y^2]]", "y^2/Sqrt[x^4 + y^4]"),
    ("Sin[ArcTan[x/z,y/z]]", "y/(Sqrt[x^2/z^2 + y^2/z^2]*z)"),
    ("Cos[Pi+ArcTan[x,y]]", "-(x/Sqrt[x^2 + y^2])"),
    ("Sinh[ArcTanh[x]]", "x/Sqrt[1 - x^2]"),
  ]);
}

#[test]
fn next_and_previous_dates() {
  check(&[
    (
      "NextDate[{2024,5,15},\"Quarter\"]",
      "DateObject[{2024, 7}, \"Quarter\"]",
    ),
    (
      "NextDate[{2024,5,15},\"Hour\"]",
      "DateObject[{2024, 5, 16, 0}, \"Hour\", \"Gregorian\", 0.]",
    ),
    (
      "NextDate[{2024,5,15},\"Minute\"]",
      "DateObject[{2024, 5, 16, 0, 0}, \"Minute\", \"Gregorian\", 0.]",
    ),
    (
      "NextDate[{2024,5,15},\"Second\"]",
      "DateObject[{2024, 5, 16, 0, 0, 0}, \"Second\", \"Gregorian\", 0.]",
    ),
    (
      "NextDate[{2024,5,15},\"Weekend\"]",
      "DateObject[{2024, 5, 18}, \"Day\"]",
    ),
    (
      "NextDate[{2024,5,15},\"Weekday\"]",
      "DateObject[{2024, 5, 16}, \"Day\"]",
    ),
    (
      "NextDate[{2024,5,15},\"Decade\"]",
      "DateObject[{2030}, \"Decade\"]",
    ),
    (
      "NextDate[{2024,5,15},\"Century\"]",
      "DateObject[{2100}, \"Century\"]",
    ),
    (
      "NextDate[{2024,5,15},\"Month\"]",
      "DateObject[{2024, 6}, \"Month\"]",
    ),
    (
      "NextDate[{2024,5,15},\"Year\"]",
      "DateObject[{2025}, \"Year\"]",
    ),
    (
      "NextDate[{2024,5,15},\"Day\"]",
      "DateObject[{2024, 5, 16}, \"Day\"]",
    ),
    (
      "NextDate[{2024,5,15},Monday]",
      "DateObject[{2024, 5, 20}, \"Day\"]",
    ),
    (
      "NextDate[{2024,5,15},\"Monday\"]",
      "DateObject[{2024, 5, 20}, \"Day\"]",
    ),
    (
      "NextDate[{2024,5,15},\"Millennium\"]",
      "DateObject[{3000}, \"Millennium\"]",
    ),
    (
      "NextDate[{2024,5,15},\"month\"]",
      "NextDate[{2024, 5, 15}, \"month\"]",
    ),
    (
      "NextDate[{2024,5,15},\"EndOfMonth\"]",
      "DateObject[{2024, 5, 31}, \"Day\"]",
    ),
    (
      "NextDate[{2024,5,15},\"BeginningOfMonth\"]",
      "DateObject[{2024, 6, 1}, \"Day\"]",
    ),
    (
      "NextDate[{2024,5,15},{2,\"Day\"}]",
      "NextDate[{2024, 5, 15}, {2, \"Day\"}]",
    ),
    (
      "NextDate[{2024,5,15},{1,\"Month\"}]",
      "NextDate[{2024, 5, 15}, {1, \"Month\"}]",
    ),
    (
      "NextDate[{2024,5,15},Quantity[1,\"Months\"]]",
      "NextDate[{2024, 5, 15}, Quantity[1, \"Months\"]]",
    ),
    (
      "NextDate[{2024,5,15},\"LeapYear\"]",
      "NextDate[{2024, 5, 15}, \"LeapYear\"]",
    ),
    (
      "NextDate[{2024,5,15},\"January\"]",
      "NextDate[{2024, 5, 15}, \"January\"]",
    ),
    (
      "NextDate[{2024,5,15,10,30,20},\"Hour\"]",
      "DateObject[{2024, 5, 15, 11}, \"Hour\", \"Gregorian\", 0.]",
    ),
    (
      "NextDate[{2024,5,15,10,30,20},\"Day\"]",
      "DateObject[{2024, 5, 16}, \"Day\"]",
    ),
    (
      "NextDate[{2024,5,15,10,30,20},\"Month\"]",
      "DateObject[{2024, 6}, \"Month\"]",
    ),
    (
      "NextDate[{2024,5,15,10,30,20},\"Week\"]",
      "DateObject[{2024, 5, 20}, \"Week\"]",
    ),
    (
      "NextDate[{2024,5,15,10,30,20},\"Quarter\"]",
      "DateObject[{2024, 7}, \"Quarter\"]",
    ),
    (
      "NextDate[{2024,5,15,10,30,20},\"Year\"]",
      "DateObject[{2025}, \"Year\"]",
    ),
    (
      "NextDate[{2024,5,15,10,30,20},\"Weekday\"]",
      "DateObject[{2024, 5, 16}, \"Day\"]",
    ),
    (
      "NextDate[{2024,5,15,10,30,20},\"Minute\"]",
      "DateObject[{2024, 5, 15, 10, 31}, \"Minute\", \"Gregorian\", 0.]",
    ),
    (
      "NextDate[{2024,5,15,10,30,20},\"Second\"]",
      "DateObject[{2024, 5, 15, 10, 30, 21}, \"Second\", \"Gregorian\", 0.]",
    ),
    (
      "NextDate[{2024,5,15,10,30,20},Friday]",
      "DateObject[{2024, 5, 17}, \"Day\"]",
    ),
    (
      "NextDate[{2024},\"Hour\"]",
      "DateObject[{2025, 1, 1, 0}, \"Hour\", \"Gregorian\", 0.]",
    ),
    (
      "NextDate[{2024},\"Day\"]",
      "DateObject[{2025, 1, 1}, \"Day\"]",
    ),
    (
      "NextDate[{2024},\"Month\"]",
      "DateObject[{2025, 1}, \"Month\"]",
    ),
    (
      "NextDate[{2024},\"Quarter\"]",
      "DateObject[{2025, 1}, \"Quarter\"]",
    ),
    ("NextDate[{2024},\"Year\"]", "DateObject[{2025}, \"Year\"]"),
    (
      "NextDate[{2024},\"Weekday\"]",
      "DateObject[{2024, 1, 2}, \"Day\"]",
    ),
    (
      "NextDate[{2024},\"Minute\"]",
      "DateObject[{2025, 1, 1, 0, 0}, \"Minute\", \"Gregorian\", 0.]",
    ),
    (
      "NextDate[{2024},\"Second\"]",
      "DateObject[{2025, 1, 1, 0, 0, 0}, \"Second\", \"Gregorian\", 0.]",
    ),
    (
      "NextDate[{2024},Friday]",
      "DateObject[{2024, 1, 5}, \"Day\"]",
    ),
    (
      "NextDate[{2024,12},\"Hour\"]",
      "DateObject[{2025, 1, 1, 0}, \"Hour\", \"Gregorian\", 0.]",
    ),
    (
      "NextDate[{2024,12},\"Day\"]",
      "DateObject[{2025, 1, 1}, \"Day\"]",
    ),
    (
      "NextDate[{2024,12},\"Month\"]",
      "DateObject[{2025, 1}, \"Month\"]",
    ),
    (
      "NextDate[{2024,12},\"Week\"]",
      "DateObject[{2025, 1, 6}, \"Week\"]",
    ),
    (
      "NextDate[{2024,12},\"Quarter\"]",
      "DateObject[{2025, 1}, \"Quarter\"]",
    ),
    (
      "NextDate[{2024,12},\"Year\"]",
      "DateObject[{2025}, \"Year\"]",
    ),
    (
      "NextDate[{2024,12},\"Weekday\"]",
      "DateObject[{2024, 12, 2}, \"Day\"]",
    ),
    (
      "NextDate[{2024,12},\"Minute\"]",
      "DateObject[{2025, 1, 1, 0, 0}, \"Minute\", \"Gregorian\", 0.]",
    ),
    (
      "NextDate[{2024,12},\"Second\"]",
      "DateObject[{2025, 1, 1, 0, 0, 0}, \"Second\", \"Gregorian\", 0.]",
    ),
    (
      "NextDate[{2024,12},Friday]",
      "DateObject[{2024, 12, 6}, \"Day\"]",
    ),
    (
      "NextDate[{2024,12,31},\"Hour\"]",
      "DateObject[{2025, 1, 1, 0}, \"Hour\", \"Gregorian\", 0.]",
    ),
    (
      "NextDate[{2024,12,31},\"Day\"]",
      "DateObject[{2025, 1, 1}, \"Day\"]",
    ),
    (
      "NextDate[{2024,12,31},\"Month\"]",
      "DateObject[{2025, 1}, \"Month\"]",
    ),
    (
      "NextDate[{2024,12,31},\"Week\"]",
      "DateObject[{2025, 1, 6}, \"Week\"]",
    ),
    (
      "NextDate[{2024,12,31},\"Quarter\"]",
      "DateObject[{2025, 1}, \"Quarter\"]",
    ),
    (
      "NextDate[{2024,12,31},\"Year\"]",
      "DateObject[{2025}, \"Year\"]",
    ),
    (
      "NextDate[{2024,12,31},\"Weekday\"]",
      "DateObject[{2025, 1, 1}, \"Day\"]",
    ),
    (
      "NextDate[{2024,12,31},\"Minute\"]",
      "DateObject[{2025, 1, 1, 0, 0}, \"Minute\", \"Gregorian\", 0.]",
    ),
    (
      "NextDate[{2024,12,31},\"Second\"]",
      "DateObject[{2025, 1, 1, 0, 0, 0}, \"Second\", \"Gregorian\", 0.]",
    ),
    (
      "NextDate[{2024,12,31},Friday]",
      "DateObject[{2025, 1, 3}, \"Day\"]",
    ),
    (
      "NextDate[\"2024-05-15\",\"Hour\"]",
      "DateObject[{2024, 5, 16, 0}, \"Hour\", \"Gregorian\", 0.]",
    ),
    (
      "NextDate[\"2024-05-15\",\"Day\"]",
      "DateObject[{2024, 5, 16}, \"Day\"]",
    ),
    (
      "NextDate[\"2024-05-15\",\"Month\"]",
      "DateObject[{2024, 6}, \"Month\"]",
    ),
    (
      "NextDate[\"2024-05-15\",\"Week\"]",
      "DateObject[{2024, 5, 20}, \"Week\"]",
    ),
    (
      "NextDate[\"2024-05-15\",\"Quarter\"]",
      "DateObject[{2024, 7}, \"Quarter\"]",
    ),
    (
      "NextDate[\"2024-05-15\",\"Year\"]",
      "DateObject[{2025}, \"Year\"]",
    ),
    (
      "NextDate[\"2024-05-15\",\"Weekday\"]",
      "DateObject[{2024, 5, 16}, \"Day\"]",
    ),
    (
      "NextDate[\"2024-05-15\",\"Minute\"]",
      "DateObject[{2024, 5, 16, 0, 0}, \"Minute\", \"Gregorian\", 0.]",
    ),
    (
      "NextDate[\"2024-05-15\",\"Second\"]",
      "DateObject[{2024, 5, 16, 0, 0, 0}, \"Second\", \"Gregorian\", 0.]",
    ),
    (
      "NextDate[\"2024-05-15\",Friday]",
      "DateObject[{2024, 5, 17}, \"Day\"]",
    ),
    (
      "NextDate[DateObject[{2024,5}],\"Hour\"]",
      "DateObject[{2024, 6, 1, 0}, \"Hour\", \"Gregorian\", None]",
    ),
    (
      "NextDate[DateObject[{2024,5}],\"Day\"]",
      "DateObject[{2024, 6, 1}, \"Day\"]",
    ),
    (
      "NextDate[DateObject[{2024,5}],\"Month\"]",
      "DateObject[{2024, 6}, \"Month\"]",
    ),
    (
      "NextDate[DateObject[{2024,5}],\"Quarter\"]",
      "DateObject[{2024, 7}, \"Quarter\"]",
    ),
    (
      "NextDate[DateObject[{2024,5}],\"Year\"]",
      "DateObject[{2025}, \"Year\"]",
    ),
    (
      "NextDate[DateObject[{2024,5}],\"Weekday\"]",
      "DateObject[{2024, 5, 2}, \"Day\"]",
    ),
    (
      "NextDate[DateObject[{2024,5}],\"Minute\"]",
      "DateObject[{2024, 6, 1, 0, 0}, \"Minute\", \"Gregorian\", None]",
    ),
    (
      "NextDate[DateObject[{2024,5}],\"Second\"]",
      "DateObject[{2024, 6, 1, 0, 0, 0}, \"Second\", \"Gregorian\", None]",
    ),
    (
      "NextDate[DateObject[{2024,5}],Friday]",
      "DateObject[{2024, 5, 3}, \"Day\"]",
    ),
    (
      "PreviousDate[{2024,5,15},\"Week\"]",
      "DateObject[{2024, 5, 6}, \"Week\"]",
    ),
    (
      "PreviousDate[{2024,5,15},\"Quarter\"]",
      "DateObject[{2024, 1}, \"Quarter\"]",
    ),
    (
      "PreviousDate[{2024,5,15},\"Hour\"]",
      "DateObject[{2024, 5, 14, 23}, \"Hour\", \"Gregorian\", 0.]",
    ),
    (
      "PreviousDate[{2024,5,15},\"Minute\"]",
      "DateObject[{2024, 5, 14, 23, 59}, \"Minute\", \"Gregorian\", 0.]",
    ),
    (
      "PreviousDate[{2024,5,15},\"Second\"]",
      "DateObject[{2024, 5, 14, 23, 59, 59}, \"Second\", \"Gregorian\", 0.]",
    ),
    (
      "PreviousDate[{2024,5,15},\"Weekend\"]",
      "DateObject[{2024, 5, 12}, \"Day\"]",
    ),
    (
      "PreviousDate[{2024,5,15},\"Weekday\"]",
      "DateObject[{2024, 5, 14}, \"Day\"]",
    ),
    (
      "PreviousDate[{2024,5,15},\"Decade\"]",
      "DateObject[{2010}, \"Decade\"]",
    ),
    (
      "PreviousDate[{2024,5,15},\"Century\"]",
      "DateObject[{1900}, \"Century\"]",
    ),
    (
      "PreviousDate[{2024,5,15},\"Month\"]",
      "DateObject[{2024, 4}, \"Month\"]",
    ),
    (
      "PreviousDate[{2024,5,15},\"Year\"]",
      "DateObject[{2023}, \"Year\"]",
    ),
    (
      "PreviousDate[{2024,5,15},\"Day\"]",
      "DateObject[{2024, 5, 14}, \"Day\"]",
    ),
    (
      "PreviousDate[{2024,5,15},Monday]",
      "DateObject[{2024, 5, 13}, \"Day\"]",
    ),
    (
      "PreviousDate[{2024,5,15},\"Monday\"]",
      "DateObject[{2024, 5, 13}, \"Day\"]",
    ),
    (
      "PreviousDate[{2024,5,15},\"Millennium\"]",
      "DateObject[{1000}, \"Millennium\"]",
    ),
    (
      "PreviousDate[{2024,5,15},\"month\"]",
      "PreviousDate[{2024, 5, 15}, \"month\"]",
    ),
    (
      "PreviousDate[{2024,5,15},\"EndOfMonth\"]",
      "DateObject[{2024, 4, 30}, \"Day\"]",
    ),
    (
      "PreviousDate[{2024,5,15},\"BeginningOfMonth\"]",
      "DateObject[{2024, 5, 1}, \"Day\"]",
    ),
    (
      "PreviousDate[{2024,5,15},{2,\"Day\"}]",
      "PreviousDate[{2024, 5, 15}, {2, \"Day\"}]",
    ),
    (
      "PreviousDate[{2024,5,15},{1,\"Month\"}]",
      "PreviousDate[{2024, 5, 15}, {1, \"Month\"}]",
    ),
    (
      "PreviousDate[{2024,5,15},Quantity[1,\"Months\"]]",
      "PreviousDate[{2024, 5, 15}, Quantity[1, \"Months\"]]",
    ),
    (
      "PreviousDate[{2024,5,15},\"LeapYear\"]",
      "PreviousDate[{2024, 5, 15}, \"LeapYear\"]",
    ),
    (
      "PreviousDate[{2024,5,15},\"January\"]",
      "PreviousDate[{2024, 5, 15}, \"January\"]",
    ),
    (
      "PreviousDate[{2024,5,15,10,30,20},\"Hour\"]",
      "DateObject[{2024, 5, 15, 9}, \"Hour\", \"Gregorian\", 0.]",
    ),
    (
      "PreviousDate[{2024,5,15,10,30,20},\"Day\"]",
      "DateObject[{2024, 5, 14}, \"Day\"]",
    ),
    (
      "PreviousDate[{2024,5,15,10,30,20},\"Month\"]",
      "DateObject[{2024, 4}, \"Month\"]",
    ),
    (
      "PreviousDate[{2024,5,15,10,30,20},\"Quarter\"]",
      "DateObject[{2024, 1}, \"Quarter\"]",
    ),
    (
      "PreviousDate[{2024,5,15,10,30,20},\"Year\"]",
      "DateObject[{2023}, \"Year\"]",
    ),
    (
      "PreviousDate[{2024,5,15,10,30,20},\"Weekday\"]",
      "DateObject[{2024, 5, 14}, \"Day\"]",
    ),
    (
      "PreviousDate[{2024,5,15,10,30,20},\"Minute\"]",
      "DateObject[{2024, 5, 15, 10, 29}, \"Minute\", \"Gregorian\", 0.]",
    ),
    (
      "PreviousDate[{2024,5,15,10,30,20},\"Second\"]",
      "DateObject[{2024, 5, 15, 10, 30, 19}, \"Second\", \"Gregorian\", 0.]",
    ),
    (
      "PreviousDate[{2024,5,15,10,30,20},Friday]",
      "DateObject[{2024, 5, 10}, \"Day\"]",
    ),
    (
      "PreviousDate[{2024},\"Hour\"]",
      "DateObject[{2023, 12, 31, 23}, \"Hour\", \"Gregorian\", 0.]",
    ),
    (
      "PreviousDate[{2024},\"Day\"]",
      "DateObject[{2023, 12, 31}, \"Day\"]",
    ),
    (
      "PreviousDate[{2024},\"Month\"]",
      "DateObject[{2023, 12}, \"Month\"]",
    ),
    (
      "PreviousDate[{2024},\"Week\"]",
      "DateObject[{2023, 12, 25}, \"Week\"]",
    ),
    (
      "PreviousDate[{2024},\"Quarter\"]",
      "DateObject[{2023, 10}, \"Quarter\"]",
    ),
    (
      "PreviousDate[{2024},\"Year\"]",
      "DateObject[{2023}, \"Year\"]",
    ),
    (
      "PreviousDate[{2024},\"Weekday\"]",
      "DateObject[{2023, 12, 29}, \"Day\"]",
    ),
    (
      "PreviousDate[{2024},\"Minute\"]",
      "DateObject[{2023, 12, 31, 23, 59}, \"Minute\", \"Gregorian\", 0.]",
    ),
    (
      "PreviousDate[{2024},\"Second\"]",
      "DateObject[{2023, 12, 31, 23, 59, 59}, \"Second\", \"Gregorian\", 0.]",
    ),
    (
      "PreviousDate[{2024},Friday]",
      "DateObject[{2023, 12, 29}, \"Day\"]",
    ),
    (
      "PreviousDate[{2024,12},\"Hour\"]",
      "DateObject[{2024, 11, 30, 23}, \"Hour\", \"Gregorian\", 0.]",
    ),
    (
      "PreviousDate[{2024,12},\"Day\"]",
      "DateObject[{2024, 11, 30}, \"Day\"]",
    ),
    (
      "PreviousDate[{2024,12},\"Month\"]",
      "DateObject[{2024, 11}, \"Month\"]",
    ),
    (
      "PreviousDate[{2024,12},\"Week\"]",
      "DateObject[{2024, 11, 18}, \"Week\"]",
    ),
    (
      "PreviousDate[{2024,12},\"Quarter\"]",
      "DateObject[{2024, 7}, \"Quarter\"]",
    ),
    (
      "PreviousDate[{2024,12},\"Year\"]",
      "DateObject[{2023}, \"Year\"]",
    ),
    (
      "PreviousDate[{2024,12},\"Weekday\"]",
      "DateObject[{2024, 11, 29}, \"Day\"]",
    ),
    (
      "PreviousDate[{2024,12},\"Minute\"]",
      "DateObject[{2024, 11, 30, 23, 59}, \"Minute\", \"Gregorian\", 0.]",
    ),
    (
      "PreviousDate[{2024,12},\"Second\"]",
      "DateObject[{2024, 11, 30, 23, 59, 59}, \"Second\", \"Gregorian\", 0.]",
    ),
    (
      "PreviousDate[{2024,12},Friday]",
      "DateObject[{2024, 11, 29}, \"Day\"]",
    ),
    (
      "PreviousDate[{2024,12,31},\"Hour\"]",
      "DateObject[{2024, 12, 30, 23}, \"Hour\", \"Gregorian\", 0.]",
    ),
    (
      "PreviousDate[{2024,12,31},\"Day\"]",
      "DateObject[{2024, 12, 30}, \"Day\"]",
    ),
    (
      "PreviousDate[{2024,12,31},\"Month\"]",
      "DateObject[{2024, 11}, \"Month\"]",
    ),
    (
      "PreviousDate[{2024,12,31},\"Week\"]",
      "DateObject[{2024, 12, 23}, \"Week\"]",
    ),
    (
      "PreviousDate[{2024,12,31},\"Quarter\"]",
      "DateObject[{2024, 7}, \"Quarter\"]",
    ),
    (
      "PreviousDate[{2024,12,31},\"Year\"]",
      "DateObject[{2023}, \"Year\"]",
    ),
    (
      "PreviousDate[{2024,12,31},\"Weekday\"]",
      "DateObject[{2024, 12, 30}, \"Day\"]",
    ),
    (
      "PreviousDate[{2024,12,31},\"Minute\"]",
      "DateObject[{2024, 12, 30, 23, 59}, \"Minute\", \"Gregorian\", 0.]",
    ),
    (
      "PreviousDate[{2024,12,31},\"Second\"]",
      "DateObject[{2024, 12, 30, 23, 59, 59}, \"Second\", \"Gregorian\", 0.]",
    ),
    (
      "PreviousDate[{2024,12,31},Friday]",
      "DateObject[{2024, 12, 27}, \"Day\"]",
    ),
    (
      "PreviousDate[\"2024-05-15\",\"Hour\"]",
      "DateObject[{2024, 5, 14, 23}, \"Hour\", \"Gregorian\", 0.]",
    ),
    (
      "PreviousDate[\"2024-05-15\",\"Day\"]",
      "DateObject[{2024, 5, 14}, \"Day\"]",
    ),
    (
      "PreviousDate[\"2024-05-15\",\"Month\"]",
      "DateObject[{2024, 4}, \"Month\"]",
    ),
    (
      "PreviousDate[\"2024-05-15\",\"Quarter\"]",
      "DateObject[{2024, 1}, \"Quarter\"]",
    ),
    (
      "PreviousDate[\"2024-05-15\",\"Year\"]",
      "DateObject[{2023}, \"Year\"]",
    ),
    (
      "PreviousDate[\"2024-05-15\",\"Weekday\"]",
      "DateObject[{2024, 5, 14}, \"Day\"]",
    ),
    (
      "PreviousDate[\"2024-05-15\",\"Minute\"]",
      "DateObject[{2024, 5, 14, 23, 59}, \"Minute\", \"Gregorian\", 0.]",
    ),
    (
      "PreviousDate[\"2024-05-15\",\"Second\"]",
      "DateObject[{2024, 5, 14, 23, 59, 59}, \"Second\", \"Gregorian\", 0.]",
    ),
    (
      "PreviousDate[\"2024-05-15\",Friday]",
      "DateObject[{2024, 5, 10}, \"Day\"]",
    ),
    (
      "PreviousDate[DateObject[{2024,5}],\"Hour\"]",
      "DateObject[{2024, 4, 30, 23}, \"Hour\", \"Gregorian\", None]",
    ),
    (
      "PreviousDate[DateObject[{2024,5}],\"Day\"]",
      "DateObject[{2024, 4, 30}, \"Day\"]",
    ),
    (
      "PreviousDate[DateObject[{2024,5}],\"Month\"]",
      "DateObject[{2024, 4}, \"Month\"]",
    ),
    (
      "PreviousDate[DateObject[{2024,5}],\"Week\"]",
      "DateObject[{2024, 4, 22}, \"Week\"]",
    ),
    (
      "PreviousDate[DateObject[{2024,5}],\"Quarter\"]",
      "DateObject[{2024, 1}, \"Quarter\"]",
    ),
    (
      "PreviousDate[DateObject[{2024,5}],\"Year\"]",
      "DateObject[{2023}, \"Year\"]",
    ),
    (
      "PreviousDate[DateObject[{2024,5}],\"Weekday\"]",
      "DateObject[{2024, 4, 30}, \"Day\"]",
    ),
    (
      "PreviousDate[DateObject[{2024,5}],\"Minute\"]",
      "DateObject[{2024, 4, 30, 23, 59}, \"Minute\", \"Gregorian\", None]",
    ),
    (
      "PreviousDate[DateObject[{2024,5}],\"Second\"]",
      "DateObject[{2024, 4, 30, 23, 59, 59}, \"Second\", \"Gregorian\", None]",
    ),
    (
      "PreviousDate[DateObject[{2024,5}],Friday]",
      "DateObject[{2024, 4, 26}, \"Day\"]",
    ),
  ]);
}

#[test]
fn estimated_distributions() {
  check(&[
    (
      "EstimatedDistribution[{-1,1,2},NormalDistribution[a,b]]",
      "NormalDistribution[0.6666666666666666, 1.247219128924647]",
    ),
    (
      "EstimatedDistribution[{0,1,2},NormalDistribution[a,b]]",
      "NormalDistribution[1., 0.816496580927726]",
    ),
    (
      "EstimatedDistribution[{0.5,1,1},NormalDistribution[a,b]]",
      "NormalDistribution[0.8333333333333334, 0.23570226039551584]",
    ),
    (
      "EstimatedDistribution[{1,1,2},NormalDistribution[a,b]]",
      "NormalDistribution[1.3333333333333333, 0.4714045207910317]",
    ),
    (
      "EstimatedDistribution[{0,1,1},NormalDistribution[a,b]]",
      "NormalDistribution[0.6666666666666666, 0.4714045207910317]",
    ),
    (
      "EstimatedDistribution[{0.2,0.5},NormalDistribution[a,b]]",
      "NormalDistribution[0.35, 0.15]",
    ),
    (
      "EstimatedDistribution[{-1,1,2},LaplaceDistribution[a,b]]",
      "LaplaceDistribution[1., 1.]",
    ),
    (
      "EstimatedDistribution[{0,1,2},LaplaceDistribution[a,b]]",
      "LaplaceDistribution[1., 0.6666666666666666]",
    ),
    (
      "EstimatedDistribution[{0.5,1,1},LaplaceDistribution[a,b]]",
      "LaplaceDistribution[1., 0.16666666666666666]",
    ),
    (
      "EstimatedDistribution[{1,1,2},LaplaceDistribution[a,b]]",
      "LaplaceDistribution[1., 0.3333333333333333]",
    ),
    (
      "EstimatedDistribution[{0,1,1},LaplaceDistribution[a,b]]",
      "LaplaceDistribution[1., 0.3333333333333333]",
    ),
    (
      "EstimatedDistribution[{0.2,0.5},LaplaceDistribution[a,b]]",
      "LaplaceDistribution[0.35, 0.15]",
    ),
    (
      "EstimatedDistribution[{0,1,2},GumbelDistribution[a,b]]",
      "GumbelDistribution[1.4056144337504104, 0.7168677978281395]",
    ),
    (
      "EstimatedDistribution[{1,1,2},GumbelDistribution[a,b]]",
      "GumbelDistribution[1.5828953848091774, 0.4725087296133735]",
    ),
    (
      "EstimatedDistribution[{0,1,2},ExtremeValueDistribution[a,b]]",
      "ExtremeValueDistribution[0.5943855662495896, 0.7168677978281395]",
    ),
    (
      "EstimatedDistribution[{0,1,1},ExtremeValueDistribution[a,b]]",
      "ExtremeValueDistribution[0.4171046151908227, 0.4725087296133734]",
    ),
    (
      "EstimatedDistribution[{0,1,2},PoissonDistribution[a]]",
      "PoissonDistribution[1.]",
    ),
    (
      "EstimatedDistribution[{1,1,2},PoissonDistribution[a]]",
      "PoissonDistribution[1.3333333333333333]",
    ),
    (
      "EstimatedDistribution[{0,1,1},PoissonDistribution[a]]",
      "PoissonDistribution[0.6666666666666666]",
    ),
    (
      "EstimatedDistribution[{-1,1,2},GeometricDistribution[a]]",
      "EstimatedDistribution[{-1, 1, 2}, GeometricDistribution[a]]",
    ),
    (
      "EstimatedDistribution[{0,1,2},GeometricDistribution[a]]",
      "GeometricDistribution[0.5]",
    ),
    (
      "EstimatedDistribution[{0.5,1,1},GeometricDistribution[a]]",
      "EstimatedDistribution[{0.5, 1, 1}, GeometricDistribution[a]]",
    ),
    (
      "EstimatedDistribution[{1,1,2},GeometricDistribution[a]]",
      "GeometricDistribution[0.42857142857142855]",
    ),
    (
      "EstimatedDistribution[{0,1,1},GeometricDistribution[a]]",
      "GeometricDistribution[0.6]",
    ),
    (
      "EstimatedDistribution[{0.2,0.5},GeometricDistribution[a]]",
      "EstimatedDistribution[{0.2, 0.5}, GeometricDistribution[a]]",
    ),
    (
      "EstimatedDistribution[{-1,1,2},NegativeBinomialDistribution[a,b]]",
      "EstimatedDistribution[{-1, 1, 2}, NegativeBinomialDistribution[a, b]]",
    ),
    (
      "EstimatedDistribution[{0.5,1,1},NegativeBinomialDistribution[a,b]]",
      "EstimatedDistribution[{0.5, 1, 1}, NegativeBinomialDistribution[a, b]]",
    ),
    (
      "EstimatedDistribution[{0.2,0.5},NegativeBinomialDistribution[a,b]]",
      "EstimatedDistribution[{0.2, 0.5}, NegativeBinomialDistribution[a, b]]",
    ),
    (
      "EstimatedDistribution[{-1,1,2},BinomialDistribution[3,a]]",
      "EstimatedDistribution[{-1, 1, 2}, BinomialDistribution[3, a]]",
    ),
    (
      "EstimatedDistribution[{0,1,2},BinomialDistribution[3,a]]",
      "BinomialDistribution[3, 0.3333333333333333]",
    ),
    (
      "EstimatedDistribution[{0.5,1,1},BinomialDistribution[3,a]]",
      "EstimatedDistribution[{0.5, 1, 1}, BinomialDistribution[3, a]]",
    ),
    (
      "EstimatedDistribution[{1,1,2},BinomialDistribution[3,a]]",
      "BinomialDistribution[3, 0.4444444444444444]",
    ),
    (
      "EstimatedDistribution[{0,1,1},BinomialDistribution[3,a]]",
      "BinomialDistribution[3, 0.2222222222222222]",
    ),
    (
      "EstimatedDistribution[{0.5,1,1},BernoulliDistribution[a]]",
      "EstimatedDistribution[{0.5, 1, 1}, BernoulliDistribution[a]]",
    ),
    (
      "EstimatedDistribution[{1,1,2},BernoulliDistribution[a]]",
      "EstimatedDistribution[{1, 1, 2}, BernoulliDistribution[a]]",
    ),
    (
      "EstimatedDistribution[{0,1,1},BernoulliDistribution[a]]",
      "BernoulliDistribution[0.6666666666666666]",
    ),
    (
      "EstimatedDistribution[{0.2,0.5},BernoulliDistribution[a]]",
      "EstimatedDistribution[{0.2, 0.5}, BernoulliDistribution[a]]",
    ),
    (
      "EstimatedDistribution[{-1,1,2},ExponentialDistribution[a]]",
      "EstimatedDistribution[{-1, 1, 2}, ExponentialDistribution[a]]",
    ),
    (
      "EstimatedDistribution[{0,1,2},ExponentialDistribution[a]]",
      "ExponentialDistribution[1.]",
    ),
    (
      "EstimatedDistribution[{0.5,1,1},ExponentialDistribution[a]]",
      "ExponentialDistribution[1.2]",
    ),
    (
      "EstimatedDistribution[{1,1,2},ExponentialDistribution[a]]",
      "ExponentialDistribution[0.75]",
    ),
    (
      "EstimatedDistribution[{0,1,1},ExponentialDistribution[a]]",
      "ExponentialDistribution[1.5]",
    ),
    (
      "EstimatedDistribution[{0.2,0.5},ExponentialDistribution[a]]",
      "ExponentialDistribution[2.857142857142857]",
    ),
    (
      "EstimatedDistribution[{-1,1,2},HalfNormalDistribution[a]]",
      "EstimatedDistribution[{-1, 1, 2}, HalfNormalDistribution[a]]",
    ),
    (
      "EstimatedDistribution[{0,1,2},HalfNormalDistribution[a]]",
      "EstimatedDistribution[{0, 1, 2}, HalfNormalDistribution[a]]",
    ),
    (
      "EstimatedDistribution[{0.5,1,1},HalfNormalDistribution[a]]",
      "HalfNormalDistribution[1.4472025091165353]",
    ),
    (
      "EstimatedDistribution[{1,1,2},RayleighDistribution[a]]",
      "RayleighDistribution[1.]",
    ),
    (
      "EstimatedDistribution[{0,1,1},RayleighDistribution[a]]",
      "EstimatedDistribution[{0, 1, 1}, RayleighDistribution[a]]",
    ),
    (
      "EstimatedDistribution[{0.2,0.5},RayleighDistribution[a]]",
      "RayleighDistribution[0.2692582403567252]",
    ),
    (
      "EstimatedDistribution[{-1,1,2},WeibullDistribution[a,b]]",
      "EstimatedDistribution[{-1, 1, 2}, WeibullDistribution[a, b]]",
    ),
    (
      "EstimatedDistribution[{0,1,2},WeibullDistribution[a,b]]",
      "EstimatedDistribution[{0, 1, 2}, WeibullDistribution[a, b]]",
    ),
    (
      "EstimatedDistribution[{0,1,1},WeibullDistribution[a,b]]",
      "EstimatedDistribution[{0, 1, 1}, WeibullDistribution[a, b]]",
    ),
    (
      "EstimatedDistribution[{-1,1,2},GammaDistribution[a,b]]",
      "EstimatedDistribution[{-1, 1, 2}, GammaDistribution[a, b]]",
    ),
    (
      "EstimatedDistribution[{0,1,2},GammaDistribution[a,b]]",
      "EstimatedDistribution[{0, 1, 2}, GammaDistribution[a, b]]",
    ),
    (
      "EstimatedDistribution[{0,1,1},GammaDistribution[a,b]]",
      "EstimatedDistribution[{0, 1, 1}, GammaDistribution[a, b]]",
    ),
    (
      "EstimatedDistribution[{-1,1,2},LogNormalDistribution[a,b]]",
      "EstimatedDistribution[{-1, 1, 2}, LogNormalDistribution[a, b]]",
    ),
    (
      "EstimatedDistribution[{0,1,2},LogNormalDistribution[a,b]]",
      "EstimatedDistribution[{0, 1, 2}, LogNormalDistribution[a, b]]",
    ),
    (
      "EstimatedDistribution[{0.5,1,1},LogNormalDistribution[a,b]]",
      "LogNormalDistribution[-0.23104906018664842, 0.32675271448951576]",
    ),
    (
      "EstimatedDistribution[{0.2,0.5},LogNormalDistribution[a,b]]",
      "LogNormalDistribution[-1.1512925464970227, 0.4581453659370775]",
    ),
    (
      "EstimatedDistribution[{0.5,1,1},ChiSquareDistribution[a]]",
      "ChiSquareDistribution[1.6361123739042993]",
    ),
    (
      "EstimatedDistribution[{1,1,2},ChiSquareDistribution[a]]",
      "ChiSquareDistribution[2.147413969836174]",
    ),
    (
      "EstimatedDistribution[{0,1,1},ChiSquareDistribution[a]]",
      "EstimatedDistribution[{0, 1, 1}, ChiSquareDistribution[a]]",
    ),
    (
      "EstimatedDistribution[{0.2,0.5},ChiSquareDistribution[a]]",
      "ChiSquareDistribution[1.0503159913636313]",
    ),
    (
      "EstimatedDistribution[{-1,1,2},InverseGammaDistribution[a,b]]",
      "EstimatedDistribution[{-1, 1, 2}, InverseGammaDistribution[a, b]]",
    ),
    (
      "EstimatedDistribution[{0,1,2},InverseGammaDistribution[a,b]]",
      "EstimatedDistribution[{0, 1, 2}, InverseGammaDistribution[a, b]]",
    ),
    (
      "EstimatedDistribution[{0,1,1},InverseGammaDistribution[a,b]]",
      "EstimatedDistribution[{0, 1, 1}, InverseGammaDistribution[a, b]]",
    ),
    (
      "EstimatedDistribution[{1,1,2},BetaDistribution[a,b]]",
      "EstimatedDistribution[{1, 1, 2}, BetaDistribution[a, b]]",
    ),
    (
      "EstimatedDistribution[{0,1,1},BetaDistribution[a,b]]",
      "EstimatedDistribution[{0, 1, 1}, BetaDistribution[a, b]]",
    ),
    (
      "EstimatedDistribution[{-1,1,2},LogSeriesDistribution[a]]",
      "EstimatedDistribution[{-1, 1, 2}, LogSeriesDistribution[a]]",
    ),
    (
      "EstimatedDistribution[{0,1,2},LogSeriesDistribution[a]]",
      "EstimatedDistribution[{0, 1, 2}, LogSeriesDistribution[a]]",
    ),
    (
      "EstimatedDistribution[{0.5,1,1},LogSeriesDistribution[a]]",
      "EstimatedDistribution[{0.5, 1, 1}, LogSeriesDistribution[a]]",
    ),
    (
      "EstimatedDistribution[{0,1,1},LogSeriesDistribution[a]]",
      "EstimatedDistribution[{0, 1, 1}, LogSeriesDistribution[a]]",
    ),
    (
      "EstimatedDistribution[{0.2,0.5},LogSeriesDistribution[a]]",
      "EstimatedDistribution[{0.2, 0.5}, LogSeriesDistribution[a]]",
    ),
    (
      "EstimatedDistribution[{-1,1,2},MaxwellDistribution[a]]",
      "EstimatedDistribution[{-1, 1, 2}, MaxwellDistribution[a]]",
    ),
    (
      "EstimatedDistribution[{0,1,2},MaxwellDistribution[a]]",
      "EstimatedDistribution[{0, 1, 2}, MaxwellDistribution[a]]",
    ),
    (
      "EstimatedDistribution[{0.5,1,1},MaxwellDistribution[a]]",
      "MaxwellDistribution[0.5]",
    ),
    (
      "EstimatedDistribution[{1,1,2},MaxwellDistribution[a]]",
      "MaxwellDistribution[0.816496580927726]",
    ),
    (
      "EstimatedDistribution[{0,1,1},MaxwellDistribution[a]]",
      "EstimatedDistribution[{0, 1, 1}, MaxwellDistribution[a]]",
    ),
    (
      "EstimatedDistribution[{-1,1,2},ChiDistribution[a]]",
      "EstimatedDistribution[{-1, 1, 2}, ChiDistribution[a]]",
    ),
    (
      "EstimatedDistribution[{0,1,2},ChiDistribution[a]]",
      "EstimatedDistribution[{0, 1, 2}, ChiDistribution[a]]",
    ),
    (
      "EstimatedDistribution[{1,1,2},ChiDistribution[a]]",
      "ChiDistribution[2.494004075556159]",
    ),
    (
      "EstimatedDistribution[{0,1,1},ChiDistribution[a]]",
      "EstimatedDistribution[{0, 1, 1}, ChiDistribution[a]]",
    ),
    (
      "EstimatedDistribution[{0.2,0.5},ChiDistribution[a]]",
      "ChiDistribution[0.6946988629997856]",
    ),
    (
      "EstimatedDistribution[{-1,1,2},ParetoDistribution[1,a]]",
      "EstimatedDistribution[{-1, 1, 2}, ParetoDistribution[1, a]]",
    ),
    (
      "EstimatedDistribution[{0.2,0.5},ParetoDistribution[1,a]]",
      "EstimatedDistribution[{0.2, 0.5}, ParetoDistribution[1, a]]",
    ),
    (
      "EstimatedDistribution[{-1,1,2},UniformDistribution[{a,b}]]",
      "UniformDistribution[{-1., 2.}]",
    ),
    (
      "EstimatedDistribution[{0,1,2},UniformDistribution[{a,b}]]",
      "UniformDistribution[{0., 2.}]",
    ),
    (
      "EstimatedDistribution[{0.5,1,1},UniformDistribution[{a,b}]]",
      "UniformDistribution[{0.5, 1.}]",
    ),
    (
      "EstimatedDistribution[{1,1,2},UniformDistribution[{a,b}]]",
      "UniformDistribution[{1., 2.}]",
    ),
    (
      "EstimatedDistribution[{0,1,1},UniformDistribution[{a,b}]]",
      "UniformDistribution[{0., 1.}]",
    ),
    (
      "EstimatedDistribution[{0.2,0.5},UniformDistribution[{a,b}]]",
      "UniformDistribution[{0.2, 0.5}]",
    ),
    (
      "EstimatedDistribution[{-1,1,2},DiscreteUniformDistribution[{a,b}]]",
      "DiscreteUniformDistribution[{-1, 2}]",
    ),
    (
      "EstimatedDistribution[{0,1,2},DiscreteUniformDistribution[{a,b}]]",
      "DiscreteUniformDistribution[{0, 2}]",
    ),
    (
      "EstimatedDistribution[{0.5,1,1},DiscreteUniformDistribution[{a,b}]]",
      "EstimatedDistribution[{0.5, 1, 1}, DiscreteUniformDistribution[{a, b}]]",
    ),
    (
      "EstimatedDistribution[{1,1,2},DiscreteUniformDistribution[{a,b}]]",
      "DiscreteUniformDistribution[{1, 2}]",
    ),
    (
      "EstimatedDistribution[{0,1,1},DiscreteUniformDistribution[{a,b}]]",
      "DiscreteUniformDistribution[{0, 1}]",
    ),
    (
      "EstimatedDistribution[{0.5,1,1},InverseGaussianDistribution[a,b]]",
      "InverseGaussianDistribution[0.8333333333333334, 7.499999999999997]",
    ),
    (
      "EstimatedDistribution[{1,1,2},InverseGaussianDistribution[a,b]]",
      "InverseGaussianDistribution[1.3333333333333333, 12.]",
    ),
    (
      "EstimatedDistribution[{0,1,1},InverseGaussianDistribution[a,b]]",
      "EstimatedDistribution[{0, 1, 1}, InverseGaussianDistribution[a, b]]",
    ),
    (
      "EstimatedDistribution[{0.2,0.5},InverseGaussianDistribution[a,b]]",
      "InverseGaussianDistribution[0.35, 1.5555555555555558]",
    ),
    (
      "EstimatedDistribution[{1,2,4},NormalDistribution[1,1]]",
      "NormalDistribution[1, 1]",
    ),
    (
      "FindDistributionParameters[{1,2,4},NormalDistribution[1,1]]",
      "{}",
    ),
    (
      "FindDistributionParameters[{1,2,4},DiscreteUniformDistribution[{a,b}]]",
      "{a -> 1, b -> 4}",
    ),
    (
      "EstimatedDistribution[{1,2,4},DiscreteUniformDistribution[{1,b}]]",
      "DiscreteUniformDistribution[{1, 4}]",
    ),
    (
      "EstimatedDistribution[{1,2,4},DiscreteUniformDistribution[{3,b}]]",
      "EstimatedDistribution[{1, 2, 4}, DiscreteUniformDistribution[{3, b}]]",
    ),
    (
      "EstimatedDistribution[{1,2,4},UniformDistribution[{0,b}]]",
      "UniformDistribution[{0, 4.}]",
    ),
    (
      "EstimatedDistribution[{1,2,4},UniformDistribution[{a,5}]]",
      "UniformDistribution[{1., 5}]",
    ),
    (
      "EstimatedDistribution[{1,2,4},UniformDistribution[{a,2}]]",
      "EstimatedDistribution[{1, 2, 4}, UniformDistribution[{a, 2}]]",
    ),
    (
      "EstimatedDistribution[{0,0,0},GeometricDistribution[a]]",
      "GeometricDistribution[1.]",
    ),
    (
      "EstimatedDistribution[{1,2,3},NormalDistribution[a,1]]",
      "NormalDistribution[2., 1]",
    ),
    (
      "EstimatedDistribution[{{1,2},{2,3}},NormalDistribution[a,b]]",
      "EstimatedDistribution[{{1, 2}, {2, 3}}, NormalDistribution[a, b]]",
    ),
  ]);
}

#[test]
fn non_symbol_variables() {
  check(&[
    ("CoefficientList[x^4+x^2+1,x^2]", "{1, 1, 1}"),
    (
      "CoefficientList[f[x]^2+f[x] y+2,{f[x],y}]",
      "{{2, 0}, {0, 1}, {1, 0}}",
    ),
    ("CoefficientList[f[x]+f[y],f[x]]", "{f[y], 1}"),
    ("CoefficientList[(1+f[x])^2,f[x]]", "{1, 2, 1}"),
    ("CoefficientList[Exp[x]^2+Exp[x],Exp[x]]", "{0, 1, 1}"),
    ("CoefficientList[1+a[1]+a[1]^3,a[1],2]", "{1, 1}"),
    ("CoefficientList[1+Sin[x]+x,x]", "{1 + Sin[x], 1}"),
    ("CoefficientList[x+Sqrt[x],Sqrt[x]]", "{0, 1, 1}"),
    ("Exponent[f[x]^2+f[x]+2,f[x]]", "2"),
    ("Coefficient[f[x]^2+3f[x]+2,f[x]]", "3"),
    ("Coefficient[f[x]^2+3f[x]+2,f[x],2]", "1"),
    ("PolynomialQuotient[f[x]^2-1,f[x]-1,f[x]]", "1 + f[x]"),
    ("PolynomialRemainder[f[x]^2+1,f[x]-1,f[x]]", "2"),
    (
      "PolynomialQuotientRemainder[f[x]^2+1,f[x]-1,f[x]]",
      "{1 + f[x], 2}",
    ),
    ("PolynomialGCD[f[x]^2-1,f[x]-1]", "-1 + f[x]"),
    ("PolynomialLCM[f[x]^2-1,f[x]-1]", "(-1 + f[x])*(1 + f[x])"),
    ("Resultant[f[x]^2-1,f[x]-2,f[x]]", "3"),
    ("Discriminant[f[x]^2-1,f[x]]", "4"),
    ("Collect[a f[x]+b f[x]+c,f[x]]", "c + (a + b)*f[x]"),
    ("Factor[f[x]^2-1]", "(-1 + f[x])*(1 + f[x])"),
    (
      "Together[1/f[x]+1/(f[x]+1)]",
      "(1 + 2*f[x])/(f[x]*(1 + f[x]))",
    ),
    (
      "Apart[1/(f[x]^2-1)]",
      "1/(2*(-1 + f[x])) - 1/(2*(1 + f[x]))",
    ),
    (
      "Apart[1/(f[x]^2-1),f[x]]",
      "1/(2*(-1 + f[x])) - 1/(2*(1 + f[x]))",
    ),
    ("Cancel[(f[x]^2-1)/(f[x]-1)]", "1 + f[x]"),
    ("FactorTermsList[2f[x]^2-2]", "{2, -1 + f[x]^2}"),
    (
      "FactorList[f[x]^2-1]",
      "{{1, 1}, {-1 + f[x], 1}, {1 + f[x], 1}}",
    ),
    (
      "FactorSquareFree[(f[x]-1)^2 (f[x]+2)]",
      "(-1 + f[x])^2*(2 + f[x])",
    ),
    (
      "Decompose[f[x]^4+f[x]^2+1,f[x]]",
      "{1 + f[x] + f[x]^2, f[x]^2}",
    ),
    ("Subresultants[f[x]^2-1,f[x]-2,f[x]]", "{3, 1}"),
    (
      "SubresultantPolynomials[f[x]^2-1,f[x]-2,f[x]]",
      "{3, -2 + f[x]}",
    ),
    ("MonomialList[f[x]^2+f[x] y+1]", "{y*f[x], f[x]^2, 1}"),
    (
      "MonomialList[f[x]^2+f[x] y+1,{f[x],y}]",
      "{f[x]^2, y*f[x], 1}",
    ),
    (
      "CoefficientRules[f[x]^2+f[x] y+1,{f[x],y}]",
      "{{2, 0} -> 1, {1, 1} -> 1, {0, 0} -> 1}",
    ),
    (
      "CoefficientRules[f[x]^2+f[x] y+1]",
      "{{1, 1} -> 1, {0, 2} -> 1, {0, 0} -> 1}",
    ),
    ("HornerForm[f[x]^2+3f[x]+1]", "1 + f[x]*(3 + f[x])"),
    ("HornerForm[f[x]^2+3f[x]+1,f[x]]", "1 + f[x]*(3 + f[x])"),
    (
      "PolynomialReduce[f[x]^2-1,{f[x]-1},{f[x]}]",
      "{{1 + f[x]}, 0}",
    ),
    (
      "PolynomialReduce[f[x]^2+g[x],{f[x]-1},{f[x],g[x]}]",
      "{{1 + f[x]}, 1 + g[x]}",
    ),
    (
      "GroebnerBasis[{f[x]^2-g[x],f[x]-1},{f[x],g[x]}]",
      "{-1 + g[x], -1 + f[x]}",
    ),
    ("PolynomialMod[5 f[x]^2+3,3]", "2*f[x]^2"),
    ("Solve[f[x]^2==4,f[x]]", "{{f[x] -> -2}, {f[x] -> 2}}"),
    (
      "Solve[{f[x]+g[x]==3,f[x]-g[x]==1},{f[x],g[x]}]",
      "{{f[x] -> 2, g[x] -> 1}}",
    ),
    ("Reduce[f[x]^2==4,f[x]]", "f[x] == -2 || f[x] == 2"),
    ("Eliminate[{f[x]+g[x]==3,f[x]-g[x]==1},g[x]]", "f[x] == 2"),
    (
      "NSolve[f[x]^2==2,f[x]]",
      "{{f[x] -> -1.4142135623730951}, {f[x] -> 1.414213562373095}}",
    ),
    ("Roots[f[x]^2==4,f[x]]", "f[x] == 2 || f[x] == -2"),
    (
      "SymmetricReduction[f[1]^2+f[2]^2,{f[1],f[2]}]",
      "{-2*f[1]*f[2] + (f[1] + f[2])^2, 0}",
    ),
    (
      "SymmetricReduction[a[1] a[2],{a[1],a[2]}]",
      "{a[1]*a[2], 0}",
    ),
    ("PolynomialQ[f[x]^2+1/f[x],f[x]]", "False"),
    ("IrreduciblePolynomialQ[f[x]^2+1]", "True"),
    ("SquareFreeQ[f[x]^2-1]", "True"),
    ("SquareFreeQ[(f[x]-1)^2,f[x]]", "False"),
    ("Variables[f[x]^2+Sin[y]+a[1]]", "{a[1], f[x], Sin[y]}"),
    ("D[f[x]^2+f[x],f[x]]", "1 + 2*f[x]"),
    ("Integrate[f[1]^2,f[1]]", "f[1]^3/3"),
    ("Integrate[f[x]^2,f[x]]", "f[x]^3/3"),
    ("Limit[f[1]^2,f[1]->2]", "4"),
    (
      "Series[Exp[a[1]],{a[1],0,2}]",
      "SeriesData[a[1], 0, {1, 1, 1/2}, 0, 3, 1]",
    ),
    ("Sum[a[1],{a[1],1,3}]", "6"),
    ("Minimize[a[1]^2-a[1],a[1]]", "{-1/4, {a[1] -> 1/2}}"),
    ("Maximize[-a[1]^2,a[1]]", "{0, {a[1] -> 0}}"),
    (
      "FindRoot[a[1]^2==2,{a[1],1}]",
      "{a[1] -> 1.4142135623730951}",
    ),
    ("LinearSolve[{{a[1]}},{2}]", "{2/a[1]}"),
    (
      "CoefficientArrays[{f[1]+2f[2]==3},{f[1],f[2]}]",
      "{SparseArray[Automatic, {1}, 0, {1, {{0, 1}, {{1}}}, {-3}}], SparseArray[Automatic, {1, 2}, 0, {1, {{0, 2}, {{1}, {2}}}, {1, 2}}]}",
    ),
    (
      "CoefficientArrays[f[1]^2+2f[2],{f[1],f[2]}]//Normal",
      "{0, {0, 2}, {{1, 0}, {0, 0}}}",
    ),
    (
      "InterpolatingPolynomial[{1,4,9},f[x]]",
      "1 + (-1 + f[x])*(1 + f[x])",
    ),
    (
      "CharacteristicPolynomial[{{1,2},{3,4}},f[x]]",
      "-2 - 5*f[x] + f[x]^2",
    ),
    ("MinimalPolynomial[Sqrt[2],f[x]]", "-2 + f[x]^2"),
    ("Cyclotomic[3,f[x]]", "1 + f[x] + f[x]^2"),
    ("LegendreP[2,f[x]]", "(-1 + 3*f[x]^2)/2"),
    ("CountRoots[f[x]^2-2,f[x]]", "2"),
    (
      "PolynomialExtendedGCD[f[1]^2-1,f[1]-1,f[1]]",
      "{-1 + f[1], {0, 1}}",
    ),
    ("TrigExpand[Sin[2a[1]]]", "2*Cos[a[1]]*Sin[a[1]]"),
    ("Eliminate[{x+y==3,x-y==1},y]", "x == 2"),
    ("Eliminate[{x+y==3,x-2y==1},y]", "3*x == 7"),
    ("Eliminate[{x+y==3,x==y},y]", "2*x == 3"),
    ("Eliminate[{x+y+z==3,x-y==1},y]", "4 - z == 2*x"),
  ]);
}

#[test]
fn order_of_calls_and_sums() {
  check(&[
    (
      "-2 f[1] f[2]+(f[1]+f[2])^2",
      "-2*f[1]*f[2] + (f[1] + f[2])^2",
    ),
    ("-2 x y+(x+y)^2", "-2*x*y + (x + y)^2"),
    ("f[x] (1+f[x])", "f[x]*(1 + f[x])"),
    (
      "(1+2f[x])/(f[x] (1+f[x]))",
      "(1 + 2*f[x])/(f[x]*(1 + f[x]))",
    ),
    ("f[x] (1+f[x])^2", "f[x]*(1 + f[x])^2"),
    ("f[x] (2+g[x])", "f[x]*(2 + g[x])"),
    ("g[x] (2+f[x])", "(2 + f[x])*g[x]"),
    ("x (1+f[x])", "x*(1 + f[x])"),
    ("f[x] (1+x)", "(1 + x)*f[x]"),
    ("f[x] (1+2f[x])", "f[x]*(1 + 2*f[x])"),
    ("f[x] (f[x]+y)", "f[x]*(y + f[x])"),
    ("f[x]^2 (1+f[x])", "f[x]^2*(1 + f[x])"),
    ("Sin[x] (1+Sin[x])", "Sin[x]*(1 + Sin[x])"),
    ("Sin[x] (1+Cos[x])", "(1 + Cos[x])*Sin[x]"),
    ("Cos[x] (1+Sin[x])", "Cos[x]*(1 + Sin[x])"),
    ("f[x] (1-f[x])", "(1 - f[x])*f[x]"),
    ("f[x]/(1+f[x])", "f[x]/(1 + f[x])"),
    ("f[a] (1+f[b])", "f[a]*(1 + f[b])"),
    ("f[b] (1+f[a])", "(1 + f[a])*f[b]"),
    ("f[x] (1+f[x]) (2+f[x])", "f[x]*(1 + f[x])*(2 + f[x])"),
    ("f[x] (f[x]+f[y])", "f[x]*(f[x] + f[y])"),
    ("f[y] (f[x]+f[y])", "f[y]*(f[x] + f[y])"),
    ("f[x] g[x]+(f[x]+g[x])^2", "f[x]*g[x] + (f[x] + g[x])^2"),
    ("f[1]+(f[1]+f[2])^2", "f[1] + (f[1] + f[2])^2"),
    ("f[2]+(f[1]+f[2])^2", "f[2] + (f[1] + f[2])^2"),
    ("f[3]+(f[1]+f[2])^2", "(f[1] + f[2])^2 + f[3]"),
    ("f[1]^2+(f[1]+f[2])", "f[1] + f[1]^2 + f[2]"),
    ("f[1]f[2]+(1+f[1])^2", "(1 + f[1])^2 + f[1]*f[2]"),
    ("f[1]f[2]+(1+f[2])^2", "f[1]*f[2] + (1 + f[2])^2"),
    ("f[1]f[2]+(1+f[3])^2", "f[1]*f[2] + (1 + f[3])^2"),
    ("f[2]f[3]+(1+f[1])^2", "(1 + f[1])^2 + f[2]*f[3]"),
    ("a f[1]+(1+f[1])^2", "a*f[1] + (1 + f[1])^2"),
    (
      "Sin[x]Cos[x]+(Sin[x]+Cos[x])^2",
      "Cos[x]*Sin[x] + (Cos[x] + Sin[x])^2",
    ),
    ("Sin[x]+(1+Sin[x])^2", "Sin[x] + (1 + Sin[x])^2"),
    ("Cos[x]+(1+Sin[x])^2", "Cos[x] + (1 + Sin[x])^2"),
    ("Sin[x]+(1+Cos[x])^2", "(1 + Cos[x])^2 + Sin[x]"),
    ("f[1]f[2]+(f[1]+f[2])^3", "f[1]*f[2] + (f[1] + f[2])^3"),
    ("f[1]f[2]+1/(f[1]+f[2])", "f[1]*f[2] + (f[1] + f[2])^(-1)"),
    ("f[1]^2 f[2]+(f[1]+f[2])^2", "f[1]^2*f[2] + (f[1] + f[2])^2"),
    ("Sin[x]-1/(1+Cos[x])", "-(1 + Cos[x])^(-1) + Sin[x]"),
    ("Tan[x]+1/(1+Sin[x])", "(1 + Sin[x])^(-1) + Tan[x]"),
    ("Sin[x]^2+(1+Cos[x])^2", "(1 + Cos[x])^2 + Sin[x]^2"),
    ("Sin[x]^2+(1+Sin[x])^2", "Sin[x]^2 + (1 + Sin[x])^2"),
    ("-3 Sin[x]+(1+Cos[x])^2", "(1 + Cos[x])^2 - 3*Sin[x]"),
    ("x Sin[x]+(1+Cos[x])^2", "(1 + Cos[x])^2 + x*Sin[x]"),
    ("y Cos[x]+(1+Sin[x])^2", "y*Cos[x] + (1 + Sin[x])^2"),
    ("Sec[x]^2+1/(1+Tan[x])^2", "Sec[x]^2 + (1 + Tan[x])^(-2)"),
    ("Log[x]+(1+Log[x])^2", "Log[x] + (1 + Log[x])^2"),
    ("Log[x]^3+(1+Log[x])^2", "Log[x]^3 + (1 + Log[x])^2"),
    ("Log[1+x]+(1+Log[x])^2", "(1 + Log[x])^2 + Log[1 + x]"),
    ("f[x]+(x+f[x])^2", "f[x] + (x + f[x])^2"),
    ("f[x]+(x+y)^2", "(x + y)^2 + f[x]"),
    ("f[x]+(1+x)^2", "(1 + x)^2 + f[x]"),
    ("f[x]+1/(1+x)", "(1 + x)^(-1) + f[x]"),
    ("Sin[x]+1/(1+x)", "(1 + x)^(-1) + Sin[x]"),
    ("x Sin[x]+1/(1+x)", "(1 + x)^(-1) + x*Sin[x]"),
    ("Sin[1+x]+(1+x)^2", "(1 + x)^2 + Sin[1 + x]"),
    ("x^2 Sin[x]+(x+Sin[x])^2", "x^2*Sin[x] + (x + Sin[x])^2"),
    ("1/(f[x] (1+f[x]))", "1/(f[x]*(1 + f[x]))"),
    ("1/(f[x]^2 (1+f[x]))", "1/(f[x]^2*(1 + f[x]))"),
    ("1/(f[x] (1+f[x])^2)", "1/(f[x]*(1 + f[x])^2)"),
    ("1/(g[x] (1+f[x]))", "1/((1 + f[x])*g[x])"),
    ("1/(f[x] (1+g[x]))", "1/(f[x]*(1 + g[x]))"),
    ("1/(Sin[x] (1+Sin[x]))", "Csc[x]/(1 + Sin[x])"),
    ("1/(Sin[x] (1+Cos[x]))", "Csc[x]/(1 + Cos[x])"),
    ("1/(Cos[x] (1+Sin[x]))", "Sec[x]/(1 + Sin[x])"),
    ("1/(Log[x] (1+Log[x]))", "1/(Log[x]*(1 + Log[x]))"),
    ("1/(f[x] (1+x))", "1/((1 + x)*f[x])"),
    ("1/(x (1+f[x]))", "1/(x*(1 + f[x]))"),
    ("(1+f[x])/f[x]", "(1 + f[x])/f[x]"),
    ("(1+f[x])^2/f[x]", "(1 + f[x])^2/f[x]"),
    ("x/(f[x] (1+f[x]))", "x/(f[x]*(1 + f[x]))"),
    ("1/(f[x] (1-f[x]))", "1/((1 - f[x])*f[x])"),
    ("1/(f[x] (a+f[x]))", "1/(f[x]*(a + f[x]))"),
    ("1/(f[x] (a+b))", "1/((a + b)*f[x])"),
    ("1/(f[x] (y+z))", "1/((y + z)*f[x])"),
    ("1/(Sqrt[1+f[x]] f[x])", "1/(f[x]*Sqrt[1 + f[x]])"),
    ("1/(f[x] (f[x]+f[y]))", "1/(f[x]*(f[x] + f[y]))"),
    ("1/(f[y] (f[x]+f[y]))", "1/(f[y]*(f[x] + f[y]))"),
    ("g[x]/(f[x] (1+f[x]))", "g[x]/(f[x]*(1 + f[x]))"),
    ("2/(f[x] (1+f[x]))", "2/(f[x]*(1 + f[x]))"),
    ("(1+x)/(f[x] (1+f[x]))", "(1 + x)/(f[x]*(1 + f[x]))"),
    ("1/(Log[x] (1+x))", "1/((1 + x)*Log[x])"),
    ("1/(Log[x] (1+x)^2)", "1/((1 + x)^2*Log[x])"),
    ("1/(Log[1+x] (1+x))", "1/((1 + x)*Log[1 + x])"),
    ("1/((1+x) Sin[x])", "Csc[x]/(1 + x)"),
    ("1/(Sin[x]^2 (1+Sin[x]))", "Csc[x]^2/(1 + Sin[x])"),
    ("1/(Sin[x] (1+Sin[x])^2)", "Csc[x]/(1 + Sin[x])^2"),
    ("1/(Sin[x] (1-Sin[x]))", "Csc[x]/(1 - Sin[x])"),
    ("1/(Sin[x] Sqrt[1+Sin[x]])", "Csc[x]/Sqrt[1 + Sin[x]]"),
    ("1/(f[x] Sqrt[1-f[x]])", "1/(Sqrt[1 - f[x]]*f[x])"),
    ("Cos[x]/(Sin[x] (1+Cos[x]))", "Cot[x]/(1 + Cos[x])"),
    ("Sin[x]/(1+Cos[x])", "Sin[x]/(1 + Cos[x])"),
    ("f[x]/(1+f[x])^2", "f[x]/(1 + f[x])^2"),
    ("f[x]/(1+g[x])^2", "f[x]/(1 + g[x])^2"),
    ("g[x]/(1+f[x])^2", "g[x]/(1 + f[x])^2"),
    ("g[x]/(1-f[x])", "g[x]/(1 - f[x])"),
    ("g[x]^2/(1-g[x])", "g[x]^2/(1 - g[x])"),
    ("f[x] g[x]/(1-f[x])", "(f[x]*g[x])/(1 - f[x])"),
    ("f[x]/Sqrt[1+f[x]]", "f[x]/Sqrt[1 + f[x]]"),
    ("g[x]/Sqrt[1+f[x]]", "g[x]/Sqrt[1 + f[x]]"),
    ("f[x]/Sqrt[1-g[x]]", "f[x]/Sqrt[1 - g[x]]"),
    ("Log[x]/(1+x)", "Log[x]/(1 + x)"),
    ("ArcTan[x]/(1+x^2)", "ArcTan[x]/(1 + x^2)"),
    ("(1+g[x])/f[x]", "(1 + g[x])/f[x]"),
    ("(1+g[x])^2/f[x]", "(1 + g[x])^2/f[x]"),
    ("(1+f[x])^2/g[x]", "(1 + f[x])^2/g[x]"),
    ("(1-f[x])/f[x]", "(1 - f[x])/f[x]"),
    ("(1-f[x])^2/f[x]", "(1 - f[x])^2/f[x]"),
  ]);
}

#[test]
fn algebraic_numbers() {
  check(&[
    (
      "AlgebraicNumber[2^(1/3),{1,2}]",
      "AlgebraicNumber[Root[-2 + #1^3 & , 1, 0], {1, 2, 0}]",
    ),
    (
      "AlgebraicNumber[2^(1/3),{0,0,1}]",
      "AlgebraicNumber[Root[-2 + #1^3 & , 1, 0], {0, 0, 1}]",
    ),
    ("AlgebraicNumber[Sqrt[2],{5,0}]", "5"),
    (
      "AlgebraicNumber[Sqrt[2]/3,{1,2}]",
      "AlgebraicNumber[Sqrt[2], {1, 2/3}]",
    ),
    (
      "AlgebraicNumber[1+Sqrt[2],{1,2}]",
      "AlgebraicNumber[1 + Sqrt[2], {1, 2}]",
    ),
    (
      "AlgebraicNumber[Sqrt[8],{1,2}]",
      "AlgebraicNumber[2*Sqrt[2], {1, 2}]",
    ),
    (
      "AlgebraicNumber[Sqrt[2]+Sqrt[3],{1,2}]",
      "AlgebraicNumber[Root[1 - 10*#1^2 + #1^4 & , 4, 0], {1, 2, 0, 0}]",
    ),
    ("AlgebraicNumber[I,{1,2}]", "AlgebraicNumber[I, {1, 2}]"),
    (
      "AlgebraicNumber[GoldenRatio,{1,2}]",
      "AlgebraicNumber[(1 + Sqrt[5])/2, {1, 2}]",
    ),
    (
      "AlgebraicNumber[Root[#^3-#-1&,1],{1,2}]",
      "AlgebraicNumber[Root[-1 - #1 + #1^3 & , 1, 0], {1, 2, 0}]",
    ),
    ("AlgebraicNumber[Sqrt[2],{x}]", "x"),
    ("AlgebraicNumber[1/2,{1,1}]", "3/2"),
    ("AlgebraicNumber[Sqrt[2],{Sqrt[2],1}]", "2*Sqrt[2]"),
    (
      "AlgebraicNumber[Sqrt[2],{1/2,1}]",
      "AlgebraicNumber[Sqrt[2], {1/2, 1}]",
    ),
    ("AlgebraicNumber[Pi,{1,1}]", "1 + Pi"),
    ("AlgebraicNumber[Sqrt[2],{I,1}]", "I + Sqrt[2]"),
    ("AlgebraicNumber[2,{1,1}]", "3"),
    ("AlgebraicNumber[Sqrt[2],{}]", "0"),
    ("AlgebraicNumber[Sqrt[2],{3}]", "3"),
    (
      "AlgebraicNumber[Sqrt[2],{1,2,3}]",
      "AlgebraicNumber[Sqrt[2], {7, 2}]",
    ),
    ("AlgebraicNumber[f[2],{1,2,3}]", "1 + 2*f[2] + 3*f[2]^2"),
    ("AlgebraicNumber[Sin[1],{1,2}]", "1 + 2*Sin[1]"),
    (
      "AlgebraicNumber[1/Sqrt[2],{1,2}]",
      "AlgebraicNumber[Sqrt[2], {1, 1}]",
    ),
    ("AlgebraicNumber[Sqrt[x],{1,2}]", "1 + 2*Sqrt[x]"),
    ("AlgebraicNumber[Sqrt[2],{x,1}]", "Sqrt[2] + x"),
    ("AlgebraicNumber[Sqrt[2],{1.5,2}]", "4.32842712474619"),
    ("AlgebraicNumber[2.5,{1,2}]", "6."),
    ("AlgebraicNumber[x,{1,2}]", "1 + 2*x"),
  ]);
}

#[test]
fn more_argument_edge_cases() {
  check(&[
    (
      "Cos[t]*(r*Cos[t]+r*Sin[t])^2",
      "Cos[t]*(r*Cos[t] + r*Sin[t])^2",
    ),
    (
      "Sin[t]*(r*Cos[t]+r*Sin[t])^2",
      "Sin[t]*(r*Cos[t] + r*Sin[t])^2",
    ),
    ("Cos[t]*(r*Cos[t]+r*Sin[t])", "Cos[t]*(r*Cos[t] + r*Sin[t])"),
    ("Sin[t]*(r*Cos[t]+r*Sin[t])", "Sin[t]*(r*Cos[t] + r*Sin[t])"),
    ("Cos[t]*(Cos[t]+Sin[t])^2", "Cos[t]*(Cos[t] + Sin[t])^2"),
    ("Cos[t]*(a+r*Sin[t])^2", "Cos[t]*(a + r*Sin[t])^2"),
    ("Cos[t]*(a+r*Sin[t])^3", "Cos[t]*(a + r*Sin[t])^3"),
    ("Cos[t]*Sqrt[a+r*Sin[t]]", "Cos[t]*Sqrt[a + r*Sin[t]]"),
    ("Cos[t]*(a+r*Cos[t])^2", "Cos[t]*(a + r*Cos[t])^2"),
    ("Sin[t]*(a+r*Cos[t])^2", "(a + r*Cos[t])^2*Sin[t]"),
    ("Sin[t]*(a+Cos[t])^2", "(a + Cos[t])^2*Sin[t]"),
    ("Sin[t]*(a+r)^2", "(a + r)^2*Sin[t]"),
    ("f[x]*(a+r*g[x])^2", "f[x]*(a + r*g[x])^2"),
    ("g[x]*(a+r*f[x])^2", "(a + r*f[x])^2*g[x]"),
    ("f[x]*(a+g[x])^2", "f[x]*(a + g[x])^2"),
    ("x*(a+r*y)^2", "x*(a + r*y)^2"),
    ("y*(a+r*x)^2", "(a + r*x)^2*y"),
    (
      "Cos[t]^2*(r*Cos[t]+r*Sin[t])^2",
      "Cos[t]^2*(r*Cos[t] + r*Sin[t])^2",
    ),
    (
      "Cos[t]*(r*Cos[t]+r*Sin[t])^(-1)",
      "Cos[t]/(r*Cos[t] + r*Sin[t])",
    ),
    ("r*(r*Cos[t]+r*Sin[t])^2", "r*(r*Cos[t] + r*Sin[t])^2"),
    (
      "Cos[t]*(z*Cos[t]+z*Sin[t])^2",
      "Cos[t]*(z*Cos[t] + z*Sin[t])^2",
    ),
    (
      "Cos[t]*(2*Cos[t]+2*Sin[t])^2",
      "Cos[t]*(2*Cos[t] + 2*Sin[t])^2",
    ),
    (
      "Cos[t]*(r*Cos[t]-r*Sin[t])^2",
      "Cos[t]*(r*Cos[t] - r*Sin[t])^2",
    ),
    (
      "Log[t]*(r*Cos[t]+r*Sin[t])^2",
      "Log[t]*(r*Cos[t] + r*Sin[t])^2",
    ),
    (
      "Tan[t]*(r*Cos[t]+r*Sin[t])^2",
      "(r*Cos[t] + r*Sin[t])^2*Tan[t]",
    ),
    ("Cos[t]*(r*f[t]+r*Sin[t])^2", "Cos[t]*(r*f[t] + r*Sin[t])^2"),
    ("SortBy[Infinity]", "SortBy[Infinity]"),
    ("SortBy[2.5]", "SortBy[2.5]"),
    ("SortBy[{1,2}]", "SortBy[{1, 2}]"),
    ("SortBy[\"a\"]", "SortBy[\"a\"]"),
    ("SortBy[Infinity,x]", "Infinity"),
    ("MaximalBy[Infinity]", "MaximalBy[Infinity]"),
    ("SelectFirst[Infinity]", "SelectFirst[Infinity]"),
    ("Map[Infinity]", "Map[Infinity]"),
    ("GroupBy[Infinity]", "GroupBy[Infinity]"),
    (
      "DeleteDuplicatesBy[Infinity]",
      "DeleteDuplicatesBy[Infinity]",
    ),
    ("JacobiND[Infinity,1]", "Infinity"),
    ("JacobiCN[Infinity,1]", "0"),
    ("JacobiDN[x,1]", "Sech[x]"),
    ("JacobiND[x,1]", "Cosh[x]"),
    ("JacobiSC[Infinity,1]", "Infinity"),
    ("JacobiNC[Infinity,1]", "Infinity"),
    ("JacobiDC[Infinity,1]", "1"),
    ("JacobiNS[Infinity,1]", "1"),
    ("JacobiCS[Infinity,1]", "0"),
    ("JacobiSD[Infinity,1]", "Infinity"),
    ("JacobiSN[Infinity,1]", "1"),
    ("JacobiSN[Infinity,0]", "Interval[{-1, 1}]"),
    ("JacobiSN[Infinity,1/2]", "JacobiSN[Infinity, 1/2]"),
    ("JacobiND[-Infinity,1]", "Infinity"),
    ("TrigReduce[{},{}]", "{}"),
    ("TrigExpand[Infinity,{}]", "Infinity"),
    ("TrigExpand[Sin[2x],{}]", "2*Cos[x]*Sin[x]"),
    ("Expand[(a+b)^2,{}]", "a^2 + 2*a*b + b^2"),
    ("Factor[x^2-1,{}]", "{}"),
    ("Simplify[Sin[x]^2+Cos[x]^2,{}]", "1"),
    ("TrigFactor[Sin[x]+Cos[x],{}]", "{}"),
    ("TrigToExp[Sin[x],{}]", "{}"),
    ("InterquartileRange[{{}}]", "InterquartileRange[{{}}]"),
    ("Quartiles[{{}}]", "Quartiles[{{}}]"),
    ("Median[{{}}]", "Median[{{}}]"),
    ("Mean[{{}}]", "{}"),
    ("MusicObjectQ[1,2]", "False"),
    ("MusicObjectQ[1]", "False"),
    ("Quantile[{{}},1/2]", "Quantile[{{}}, 1/2]"),
    ("Quartiles[{{},{}}]", "Quartiles[{{}, {}}]"),
    ("Median[{{},{}}]", "Median[{{}, {}}]"),
    ("MedianDeviation[{{}}]", "MedianDeviation[{{}}]"),
    ("QuartileDeviation[{{}}]", "QuartileDeviation[{{}}]"),
    ("TrimmedMean[{{}}]", "{}"),
    ("Total[{{}}]", "{}"),
    ("Cases[Infinity]", "Cases[Infinity]"),
    ("Cases[Infinity,1]", "{1}"),
    ("Cases[-Infinity,_Integer]", "{-1}"),
    ("Position[Infinity,1]", "{{1}}"),
    ("SortBy[Infinity][{2,1}]", "{1, 2}"),
    ("JacobiSN[Pi,0]", "0"),
    ("JacobiCN[Pi,0]", "-1"),
    ("JacobiSD[Pi/2,0]", "1"),
    ("JacobiSN[Log[2],1]", "3/5"),
    ("JacobiDN[I Pi/3,1]", "2"),
    ("JacobiCS[Pi/4,0]", "1"),
    (
      "AlgebraicNumber[Sqrt[2],None]",
      "AlgebraicNumber[Sqrt[2], None]",
    ),
    ("BoundaryMeshRegion[x]", "BoundaryMeshRegion[x]"),
    (
      "BoundaryMeshRegion[{{0,0}}]",
      "BoundaryMeshRegion[{{0, 0}}]",
    ),
    ("MeshRegion[x]", "MeshRegion[x]"),
    ("BubbleHistogram[\"abc\"]", "BubbleHistogram[\"abc\"]"),
    (
      "ListFourierSequenceTransform[None,w]",
      "ListFourierSequenceTransform[None, w]",
    ),
    (
      "ListFourierSequenceTransform[f[x],w]",
      "ListFourierSequenceTransform[f[x], w]",
    ),
    (
      "ButterworthFilterModel[2.5,s]",
      "TransferFunctionModel[{{{1.}}, {{((0.5 - 0.8660254037844386*I) + s)*((0.5 + 0.8660254037844386*I) + s)*(1. + s)}}}, s]",
    ),
    (
      "FindInstance[x>1,x,{1,2}]",
      "FindInstance[x > 1, x, {1, 2}]",
    ),
    ("FindRepeat[{1,1},None]", "FindRepeat[{1, 1}, None]"),
    ("FindRepeat[{1,1},f[x]]", "FindRepeat[{1, 1}, f[x]]"),
    (
      "FindRepeat[{1,1},<|\"a\"->1|>]",
      "FindRepeat[{1, 1}, <|\"a\" -> 1|>]",
    ),
    ("FindRepeat[{1,1},2]", "{1}"),
    ("FindRepeat[{1,1},All]", "FindRepeat[{1, 1}, All]"),
    ("FindRepeat[{1,1},Infinity]", "FindRepeat[{1, 1}, Infinity]"),
    (
      "LinearRecurrence[2.5,{1,1},3]",
      "LinearRecurrence[2.5, {1, 1}, 3]",
    ),
    ("MeshCells[x,1]", "MeshCells[x, 1]"),
    ("MeshCells[{1,2},1]", "MeshCells[{1, 2}, 1]"),
    ("MeshCoordinates[x]", "MeshCoordinates[x]"),
    ("RemoveAlphaChannel[None]", "RemoveAlphaChannel[None]"),
    ("RemoveAlphaChannel[f[x]]", "RemoveAlphaChannel[f[x]]"),
    (
      "RemoveAlphaChannel[<|\"a\"->1|>]",
      "RemoveAlphaChannel[<|\"a\" -> 1|>]",
    ),
    ("RemoveAlphaChannel[x->1]", "RemoveAlphaChannel[x -> 1]"),
    (
      "PreviousDate[{2020,1,1},\"Month\"]",
      "DateObject[{2019, 12}, \"Month\"]",
    ),
    ("TukeyLambdaDistribution[1]", "TukeyLambdaDistribution[1]"),
    (
      "TukeyLambdaDistribution[1,2,3]",
      "TukeyLambdaDistribution[1, 2, 3]",
    ),
    (
      "EstimatedDistribution[None,NormalDistribution[a,b]]",
      "EstimatedDistribution[None, NormalDistribution[a, b]]",
    ),
    (
      "EstimatedDistribution[{},NormalDistribution[a,b]]",
      "EstimatedDistribution[{}, NormalDistribution[a, b]]",
    ),
    (
      "NearestNeighborGraph[{1,2,3},None]",
      "NearestNeighborGraph[{1, 2, 3}, None]",
    ),
    (
      "NearestNeighborGraph[{1,2,3},-1]",
      "NearestNeighborGraph[{1, 2, 3}, -1]",
    ),
    (
      "NearestNeighborGraph[{1,2,3},0]",
      "NearestNeighborGraph[{1, 2, 3}, 0]",
    ),
    ("PolynomialExtendedGCD[2.5,x]", "{1, {0.4, 0}}"),
    ("CapsuleShape[]", "CapsuleShape[{{-1, 0, 0}, {1, 0, 0}}, 1]"),
    (
      "CapsuleShape[x]",
      "CapsuleShape[{{-1, 0, 0}, {1, 0, 0}}, x]",
    ),
    (
      "CapsuleShape[{{0,0,0},{0,0,1}},2]",
      "CapsuleShape[{{0, 0, 0}, {0, 0, 1}}, 2]",
    ),
    ("MusicObjectQ[1,2,3]", "False"),
    ("MusicObjectQ[]", "False"),
    ("SatisfiableQ[a&&b,{}]", "True"),
    ("SatisfiableQ[a||b,{a}]", "True"),
    ("SatisfiableQ[{a},{a}]", "SatisfiableQ[{a}, {a}]"),
    ("PrimitivePolynomialQ[x,2]", "False"),
    ("PrimitivePolynomialQ[x^2+x+1,2]", "True"),
    ("RadialityCentrality[x]", "RadialityCentrality[x]"),
    ("RadialityCentrality[{1->2,2->3}]", "{0.75, 0.5, 0.}"),
    ("PrimitivePolynomialQ[\"abc\",3]", "False"),
    ("PrimitivePolynomialQ[x^2+x+2,3]", "True"),
    ("PrimitivePolynomialQ[x/2,3]", "False"),
    ("PolynomialExtendedGCD[4,x]", "{1, {1/4, 0}}"),
    ("PolynomialExtendedGCD[x^2,2.5]", "{1, {0, 0.4}}"),
    ("PolynomialExtendedGCD[4,6]", "{1, {1/4, 0}}"),
    ("PolynomialExtendedGCD[2.5,1.5]", "{1, {0.4, 0}}"),
    ("PolynomialExtendedGCD[x^2,1,x]", "{1, {0, 1}}"),
    ("PolynomialExtendedGCD[\"a\",x,x]", "{1, {\"a\"^(-1), 0}}"),
    ("PolynomialExtendedGCD[0,0]", "{0, {0, 0}}"),
    ("PolynomialExtendedGCD[3,x,Modulus->7]", "{1, {5, 0}}"),
    ("SatisfiableQ[True,{}]", "True"),
    ("SatisfiableQ[a&&!a,{}]", "False"),
    ("SatisfiableQ[x,{}]", "True"),
    ("SatisfiableQ[3]", "True"),
    ("SatisfiableQ[a>2,{a}]", "SatisfiableQ[a > 2, {a}]"),
    ("SatisfiableQ[a,{1}]", "SatisfiableQ[a, {1}]"),
    ("SatisfiableQ[a&&3,{a}]", "SatisfiableQ[a && 3, {a}]"),
    ("TautologyQ[a||!a,{}]", "True"),
    ("TautologyQ[a&&b,{}]", "False"),
    ("TautologyQ[3]", "False"),
    ("NSolve[x==1,2.5]", "{{x -> 1.`2.5}}"),
    ("NSolve[x==1,1]", "{{x -> 1.`1.}}"),
    (
      "NSolve[x^2==2,2.5]",
      "{{x -> -1.4142135623730950488`2.5}, {x -> 1.4142135623730950488`2.5}}",
    ),
    (
      "NSolve[x^2==2]",
      "{{x -> -1.4142135623730951}, {x -> 1.414213562373095}}",
    ),
    (
      "LinearRecurrence[{1,1},x,3]",
      "LinearRecurrence[{1, 1}, x, 3]",
    ),
    (
      "LinearRecurrence[{1,1},2.5,3]",
      "LinearRecurrence[{1, 1}, 2.5, 3]",
    ),
    ("Expand[(a+b)^2,{x}]", "(a + b)^2"),
    ("Expand[(a+b)^2,{a}]", "(a + b)^2"),
    ("Expand[(a+b)^2 (1+x)^2,{x}]", "(a + b)^2*(1 + x)^2"),
    (
      "Expand[(a+b)^2 (1+x)^2,{}]",
      "a^2 + 2*a*b + b^2 + 2*a^2*x + 4*a*b*x + 2*b^2*x + a^2*x^2 + 2*a*b*x^2 + b^2*x^2",
    ),
    ("Expand[(a+b)^2 (1+x)^2,3]", "(a + b)^2*(1 + x)^2"),
    ("Expand[(a+b)^2 (1+x)^2,\"x\"]", "(a + b)^2*(1 + x)^2"),
    ("Expand[(a+b)^2,_]", "a^2 + 2*a*b + b^2"),
    ("ExpandAll[Sin[(a+b)^2],{}]", "Sin[a^2 + 2*a*b + b^2]"),
    ("ExpandAll[(a+b)^2,{}]", "a^2 + 2*a*b + b^2"),
    (
      "ButterworthFilterModel[{2,x},s]",
      "TransferFunctionModel[{{{x^2}}, {{(s + ((1 - I)*x)/Sqrt[2])*(s + ((1 + I)*x)/Sqrt[2])}}}, s]",
    ),
    (
      "ButterworthFilterModel[{2,2.5},s]",
      "TransferFunctionModel[{{{6.25}}, {{((1.7677669529663687 - 1.7677669529663687*I) + s)*((1.7677669529663687 + 1.7677669529663687*I) + s)}}}, s]",
    ),
    (
      "ButterworthFilterModel[1.2,s]",
      "TransferFunctionModel[{{{1.}}, {{((0.7071067811865475 - 0.7071067811865475*I) + s)*((0.7071067811865475 + 0.7071067811865475*I) + s)}}}, s]",
    ),
    (
      "ButterworthFilterModel[3/2,s]",
      "TransferFunctionModel[{{{1.}}, {{((0.7071067811865475 - 0.7071067811865475*I) + s)*((0.7071067811865475 + 0.7071067811865475*I) + s)}}}, s]",
    ),
    (
      "ButterworthFilterModel[3,s]",
      "TransferFunctionModel[{{{1.}}, {{((0.5 - 0.8660254037844386*I) + s)*((0.5 + 0.8660254037844386*I) + s)*(1. + s)}}}, s]",
    ),
    (
      "ButterworthFilterModel[I,s]",
      "ButterworthFilterModel[I, s]",
    ),
    ("FindRepeat[{1,1},{1}]", "{1}"),
    ("FindRepeat[{{1,1},{1,1}},{1,1}]", "{{1}}"),
    ("FindRepeat[{{1,2},{1,2}},{1,2}]", "{}"),
    ("FindRepeat[{1,1},{}]", "{1}"),
    ("FindRepeat[{1,2,1,2},3]", "{}"),
    (
      "EstimatedDistribution[{1,2,3},NormalDistribution[a,b]]",
      "NormalDistribution[2., 0.816496580927726]",
    ),
    ("BoundaryMeshRegion[1]", "BoundaryMeshRegion[1]"),
    ("InputForm[]", "InputForm[]"),
    ("FullForm[]", "FullForm[]"),
    ("FullForm[1,2]", "FullForm[1, 2]"),
    ("InputForm[1,2]", "InputForm[1, 2]"),
    ("Median[{{{}}}]", "Median[{{{}}}]"),
    (
      "CapsuleShape[x->1]",
      "CapsuleShape[{{-1, 0, 0}, {1, 0, 0}}, 1, x -> 1]",
    ),
    (
      "CapsuleShape[{{0,0,0},{1,1,1}}]",
      "CapsuleShape[{{0, 0, 0}, {1, 1, 1}}]",
    ),
    ("Sphere[x->1]", "Sphere[{0, 0, 0}, x -> 1]"),
    ("Disk[x->1]", "Disk[{0, 0}, x -> 1]"),
    ("Circle[x->1]", "Circle[x -> 1]"),
    ("Torus[x->1]", "Torus[{0, 0, 0}, {1/2, 1}, x -> 1]"),
    ("Cuboid[x->1]", "Cuboid[{0, 0, 0}, x -> 1]"),
    ("Rectangle[x->1]", "Rectangle[{0, 0}, x -> 1]"),
    ("Tetrahedron[x->1]", "Tetrahedron[x -> 1]"),
    ("Cone[x->1]", "Cone[{{0, 0, -1}, {0, 0, 1}}, x -> 1]"),
    (
      "StadiumShape[x->1]",
      "StadiumShape[{{-1, 0}, {1, 0}}, 1, x -> 1]",
    ),
    (
      "Prism[x->1]",
      "Prism[{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {0, 1, 1}}, x -> 1]",
    ),
    (
      "Pyramid[x->1]",
      "Pyramid[{{-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0}, {0, 0, 1}}, x -> 1]",
    ),
    (
      "Hexahedron[x->1]",
      "Hexahedron[{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}, x -> 1]",
    ),
    ("Parallelepiped[x->1]", "Parallelepiped[x -> 1]"),
    (
      "FilledTorus[x->1]",
      "FilledTorus[{0, 0, 0}, {1/2, 1}, x -> 1]",
    ),
    ("Tube[x->1]", "Tube[{{0, 0, -1}, {0, 0, 1}}, x -> 1]"),
    ("FindRepeat[{{1,2,1,2},{1,2,1,2}},{2,2}]", "{{1, 2}}"),
    (
      "FindRepeat[{{1,2,1,2},{1,3,1,3}},{1,2}]",
      "{{1, 2}, {1, 3}}",
    ),
    (
      "FindRepeat[{{{1,1},{1,1}},{{1,1},{1,1}}},{2,2,2}]",
      "{{{1}}}",
    ),
    ("FindRepeat[\"aa\",{}]", "\"a\""),
    ("PrimitivePolynomialQ[f[x]^2+f[x]+2,3]", "True"),
    ("PrimitivePolynomialQ[x+1/2,3]", "False"),
    ("PolynomialExtendedGCD[f[x],f[x]^2]", "{f[x], {1, 0}}"),
    ("PolynomialExtendedGCD[2.5,x,x]", "{1, {0.4, 0}}"),
    ("Quantile[{{{}}},1/2]", "Quantile[{{{}}}, 1/2]"),
    (
      "ButterworthFilterModel[Pi,s]",
      "TransferFunctionModel[{{{1.}}, {{((0.3826834323650898 - 0.9238795325112867*I) + s)*((0.3826834323650898 + 0.9238795325112867*I) + s)*((0.9238795325112867 - 0.3826834323650898*I) + s)*((0.9238795325112867 + 0.3826834323650898*I) + s)}}}, s]",
    ),
  ]);
}

#[test]
fn more_messages_for_bad_arguments() {
  check_messages(&[
    (
      "TransformedField[\"Cartesian\"->\"Polar\",x,{x,y,z}->{r,t,p}]",
      "TransformedField::bdmap: Cartesian -> Polar does not define a coordinate mapping in 3 dimensions.",
    ),
    (
      "TransformedField[\"Foo\"->\"Polar\",x,{x,y}->{r,t}]",
      "TransformedField::bdmap: Foo -> Polar does not define a coordinate mapping in 2 dimensions.",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",{1,2,3},{x,y}->{r,t}]",
      "TransformedField::ndimv: {1, 2, 3} has length 3 and is therefore not a vector in 2-dimensional space.",
    ),
    (
      "CoordinateTransformData[\"Polar\"->\"Cartesian\",\"InverseMapping\",{r,t}]",
      "CoordinateTransformData::notprop: InverseMapping is not a known property for CoordinateTransformData. Use CoordinateTransformData[\"Properties\"] for a list of properties.",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",x,{x,y}->{x,y}]",
      "TransformedField::repvars: Domain variables {x, y} and target variables {x, y} cannot have common names.",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",x,{x,x}->{r,t}]",
      "TransformedField::nocoord: {x, x} is not a nonempty list of valid variables.",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",x,{x,2}->{r,t}]",
      "TransformedField::nocoord: {x, 2} is not a nonempty list of valid variables.",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",x,{x,y}->{r}]",
      "TransformedField::idim: {x, y} and {r} must have the same length.",
    ),
    (
      "TransformedField[\"a\",r,{r,t}->{x,y}]",
      "TransformedField::bdmap: a does not define a coordinate mapping in 2 dimensions.",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",{{1,2,3},{4,5,6}},{x,y}->{r,t}]",
      "TransformedField::ndimt: {{1, 2, 3}, {4, 5, 6}} has dimensions {2, 3} and is therefore not a tensor in 2-dimensional space.",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",{{1,2},{4}},{x,y}->{r,t}]",
      "TensorRank::rect: Nonrectangular array encountered.",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",{{1,2},{3,4},{5,6}},{x,y}->{r,t}]",
      "TransformedField::ndimt: {{1, 2}, {3, 4}, {5, 6}} has dimensions {3, 2} and is therefore not a tensor in 2-dimensional space.",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",{},{x,y}->{r,t}]",
      "TransformedField::ndimv: {} has length 0 and is therefore not a vector in 2-dimensional space.",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",x,{}->{}]",
      "TransformedField::nocoord: {} is not a nonempty list of valid variables.",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",x,x->r]",
      "TransformedField::nocoord: x is not a nonempty list of valid variables.",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",x]",
      "TransformedField::argrx: TransformedField called with 2 arguments; 3 arguments are expected.",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\"]",
      "TransformedField::argr: TransformedField called with 1 argument; 3 arguments are expected.",
    ),
    (
      "KeySort[Infinity]",
      "KeySort::invrl: The argument Infinity is not a valid Association or a list of rules.",
    ),
    (
      "Variance[{{}}]",
      "Variance::shlen: The argument {{}} should have at least two elements.",
    ),
    (
      "StandardDeviation[{{}}]",
      "StandardDeviation::shlen: The argument {{}} should have at least two elements.",
    ),
    (
      "Skewness[{{}}]",
      "Skewness::shlen: The argument {{}} should have at least two elements.",
    ),
    (
      "Count[Infinity,x,y,z]",
      "Count::nonopt: Options expected (instead of z) beyond position 3 in Count[Infinity, x, y, z]. An option must be a rule or a list of rules.",
    ),
    (
      "SortBy[Infinity,f,g,h]",
      "SortBy::argb: SortBy called with 4 arguments; between 1 and 3 arguments are expected.",
    ),
    (
      "AlgebraicNumber[Sqrt[2],x]",
      "AlgebraicNumber::cfls: x is not a list of rational numbers.",
    ),
    (
      "AlgebraicNumber[Sqrt[2],2.5]",
      "AlgebraicNumber::cfls: 2.5 is not a list of rational numbers.",
    ),
    (
      "MeshRegion[]",
      "MeshRegion::argrx: MeshRegion called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "BubbleHistogram[x]",
      "BubbleHistogram::ldata: x is not a valid dataset or list of datasets.",
    ),
    (
      "BubbleHistogram[2.5]",
      "BubbleHistogram::ldata: 2.5 is not a valid dataset or list of datasets.",
    ),
    (
      "ListFourierSequenceTransform[x,w]",
      "ListFourierSequenceTransform::arg1: Expected a numeric array instead of x.",
    ),
    (
      "ListFourierSequenceTransform[2.5,w]",
      "ListFourierSequenceTransform::arg1: Expected a numeric array instead of 2.5.",
    ),
    (
      "ButterworthFilterModel[x,s]",
      "ButterworthFilterModel::spec: x is not a valid filter specification.",
    ),
    (
      "ButterworthFilterModel[\"abc\",s]",
      "ButterworthFilterModel::spec: abc is not a valid filter specification.",
    ),
    (
      "DSolveValue[y'[x]==1,y[x],2.5]",
      "DSolveValue::dsvar: The variable specification is not valid.",
    ),
    (
      "DSolveValue[y'[x]==1,y[x],\"abc\"]",
      "DSolveValue::dsvar: The variable specification is not valid.",
    ),
    (
      "FindInstance[x>1,x,z]",
      "FindInstance::bddom: Value z of the domain argument should be Complexes, Reals, Algebraics, Rationals, Integers, Primes, Booleans or Automatic.",
    ),
    (
      "FindInstance[x>1,x,2.5]",
      "FindInstance::bddom: Value 2.5 of the domain argument should be Complexes, Reals, Algebraics, Rationals, Integers, Primes, Booleans or Automatic.",
    ),
    (
      "FindRepeat[{1,1},x]",
      "FindRepeat::arg2: The second argument x to FindRepeat is expected to be a positive integer or a list of positive integers.",
    ),
    (
      "FindRepeat[{1,1},2.5]",
      "FindRepeat::arg2: The second argument 2.5 to FindRepeat is expected to be a positive integer or a list of positive integers.",
    ),
    (
      "FindRepeat[{1,1},{1,2}]",
      "FindRepeat::incl: The length of the repetition specification {1, 2} should be less than or equal to the array depth of {1, 1}.",
    ),
    (
      "FindRepeat[{1,1},x->1]",
      "FindRepeat::optx: Unknown option x in FindRepeat[{1, 1}, x -> 1].",
    ),
    (
      "LinearRecurrence[x]",
      "LinearRecurrence::rectt: Rectangular array expected at position 1 in LinearRecurrence[x].",
    ),
    (
      "LinearRecurrence[{1,2}]",
      "LinearRecurrence::argr: LinearRecurrence called with 1 argument; 3 arguments are expected.",
    ),
    (
      "LinearRecurrence[2.5]",
      "LinearRecurrence::rectt: Rectangular array expected at position 1 in LinearRecurrence[2.5].",
    ),
    (
      "MeshCells[2.5,1]",
      "MeshCells::meshreg: Valid MeshRegion or BoundaryMeshRegion object expected at position 1 of MeshCells[2.5, 1].",
    ),
    (
      "MeshCells[\"abc\",1]",
      "MeshCells::meshreg: Valid MeshRegion or BoundaryMeshRegion object expected at position 1 of MeshCells[abc, 1].",
    ),
    (
      "MeshCoordinates[2.5]",
      "MeshCoordinates::meshreg: Valid MeshRegion or BoundaryMeshRegion object expected at position 1 of MeshCoordinates[2.5].",
    ),
    (
      "MeshCoordinates[\"abc\"]",
      "MeshCoordinates::meshreg: Valid MeshRegion or BoundaryMeshRegion object expected at position 1 of MeshCoordinates[abc].",
    ),
    (
      "RemoveAlphaChannel[x]",
      "RemoveAlphaChannel::imginv: Expecting an image, a video, graphics or a color directive instead of x.",
    ),
    (
      "RemoveAlphaChannel[2.5]",
      "RemoveAlphaChannel::imginv: Expecting an image, a video, graphics or a color directive instead of 2.5.",
    ),
    (
      "PreviousDate[{2020,1,1},x]",
      "PreviousDate::ngran: x is not a recognized date granularity specification.",
    ),
    (
      "PreviousDate[{2020,1,1},2.5]",
      "PreviousDate::ngran: 2.5 is not a recognized date granularity specification.",
    ),
    (
      "NextDate[{2020,1,1},x]",
      "NextDate::ngran: x is not a recognized date granularity specification.",
    ),
    (
      "NextDate[{2020,1,1},2.5]",
      "NextDate::ngran: 2.5 is not a recognized date granularity specification.",
    ),
    (
      "TukeyLambdaDistribution[]",
      "TukeyLambdaDistribution::argt: TukeyLambdaDistribution called with 0 arguments; 1 or 3 arguments are expected.",
    ),
    (
      "TukeyLambdaDistribution[1,2]",
      "TukeyLambdaDistribution::argt: TukeyLambdaDistribution called with 2 arguments; 1 or 3 arguments are expected.",
    ),
    (
      "HorizontalGauge[3,{0,10},5]",
      "HorizontalGauge::nonopt: Options expected (instead of 5) beyond position 2 in HorizontalGauge[3, {0, 10}, 5]. An option must be a rule or a list of rules.",
    ),
    (
      "HorizontalGauge[3,{0,10},x]",
      "HorizontalGauge::nonopt: Options expected (instead of x) beyond position 2 in HorizontalGauge[3, {0, 10}, x]. An option must be a rule or a list of rules.",
    ),
    (
      "AngularGauge[3,{0,10},5]",
      "AngularGauge::nonopt: Options expected (instead of 5) beyond position 2 in AngularGauge[3, {0, 10}, 5]. An option must be a rule or a list of rules.",
    ),
    (
      "ThermometerGauge[3,{0,10},5]",
      "ThermometerGauge::nonopt: Options expected (instead of 5) beyond position 2 in ThermometerGauge[3, {0, 10}, 5]. An option must be a rule or a list of rules.",
    ),
    (
      "VerticalGauge[3,5]",
      "VerticalGauge::nonopt: Options expected (instead of 5) beyond position 2 in VerticalGauge[3, 5]. An option must be a rule or a list of rules.",
    ),
    (
      "VerticalGauge[3,x]",
      "VerticalGauge::nonopt: Options expected (instead of x) beyond position 2 in VerticalGauge[3, x]. An option must be a rule or a list of rules.",
    ),
    (
      "EstimatedDistribution[x,NormalDistribution[a,b]]",
      "EstimatedDistribution::insffdt: There is insufficient data to proceed with the computation. The data must contain at least 1 elements.",
    ),
    (
      "EstimatedDistribution[2.5,NormalDistribution[a,b]]",
      "EstimatedDistribution::insffdt: There is insufficient data to proceed with the computation. The data must contain at least 1 elements.",
    ),
    (
      "EstimatedDistribution[{1,\"b\"},NormalDistribution[a,b]]",
      "EstimatedDistribution::ntsprt: One or more data points are not in support of the process or distribution NormalDistribution[a, b].",
    ),
    (
      "NearestNeighborGraph[{1,2,3},x]",
      "NearestNeighborGraph::inv: The argument x in NearestNeighborGraph[{1, 2, 3}, x] is not a valid specification.",
    ),
    (
      "NearestNeighborGraph[{1,2,3},2.5]",
      "NearestNeighborGraph::inv: The argument 2.5 in NearestNeighborGraph[{1, 2, 3}, 2.5] is not a valid specification.",
    ),
    (
      "SolveValues[x==1,2.5]",
      "SolveValues::ivar: 2.5 is not a valid variable.",
    ),
    (
      "SolveValues[x==1,\"abc\"]",
      "SolveValues::ivar: abc is not a valid variable.",
    ),
    (
      "NSolveValues[x==1,2.5]",
      "NSolveValues::novars: No variables specified in NSolveValues.",
    ),
    (
      "NSolveValues[x==1,\"abc\"]",
      "NSolveValues::ivar: abc is not a valid variable.",
    ),
    (
      "NSolveValues[x==1,{1,2}]",
      "NSolveValues::ivar: 1 is not a valid variable.",
    ),
    (
      "Solve[x==1,2.5]",
      "Solve::ivar: 2.5 is not a valid variable.",
    ),
    (
      "PolynomialExtendedGCD[{1},x]",
      "PolynomialExtendedGCD::poly: {1} is not a polynomial.",
    ),
    (
      "PolynomialExtendedGCD[\"abc\",x]",
      "PolynomialExtendedGCD::nuniv: abc and x are not univariate polynomials in the same variable.",
    ),
    (
      "PolynomialExtendedGCD[y,x]",
      "PolynomialExtendedGCD::nuniv: y and x are not univariate polynomials in the same variable.",
    ),
    (
      "SatisfiableQ[a&&b,{a}]",
      "SatisfiableQ::boolv: a && b is not Boolean valued at {True}.",
    ),
    (
      "SatisfiableQ[a&&b,c]",
      "SatisfiableQ::boolv: a && b is not Boolean valued at {True}.",
    ),
    (
      "PrimitivePolynomialQ[x]",
      "PrimitivePolynomialQ::argrx: PrimitivePolynomialQ called with 1 arguments; 2 arguments are expected.",
    ),
    (
      "PrimitivePolynomialQ[2.5,3]",
      "PrimitivePolynomialQ::nup: 2.5 is not a univariate polynomial.",
    ),
    (
      "PrimitivePolynomialQ[x,y]",
      "PrimitivePolynomialQ::nprimemod: Modulus y is not prime.",
    ),
    (
      "RadialityCentrality[{{0,1},{1,0}}]",
      "RadialityCentrality::graph: A graph object is expected at position 1 in RadialityCentrality[{{0, 1}, {1, 0}}].",
    ),
    (
      "PrimitivePolynomialQ[x^2+x+2,4]",
      "PrimitivePolynomialQ::nprimemod: Modulus 4 is not prime.",
    ),
    (
      "PrimitivePolynomialQ[Sin[x],3]",
      "PrimitivePolynomialQ::var: Sin[x] is not a valid variable.",
    ),
    (
      "PrimitivePolynomialQ[1,2,3]",
      "PrimitivePolynomialQ::argrx: PrimitivePolynomialQ called with 3 arguments; 2 arguments are expected.",
    ),
    (
      "PolynomialExtendedGCD[x,{1}]",
      "PolynomialExtendedGCD::poly: {1} is not a polynomial.",
    ),
    (
      "PolynomialExtendedGCD[x]",
      "PolynomialExtendedGCD::argtu: PolynomialExtendedGCD called with 1 argument; 2 or 3 arguments are expected.",
    ),
    (
      "PolynomialExtendedGCD[x,y]",
      "PolynomialExtendedGCD::nuniv: x and y are not univariate polynomials in the same variable.",
    ),
    (
      "PolynomialExtendedGCD[Sin[x],x]",
      "PolynomialExtendedGCD::nuniv: Sin[x] and x are not univariate polynomials in the same variable.",
    ),
    (
      "PolynomialExtendedGCD[{1},x,x]",
      "PolynomialExtendedGCD::poly: {1} is not a polynomial.",
    ),
    (
      "SatisfiableQ[2.5,{a,b}]",
      "SatisfiableQ::boolv: 2.5 is not Boolean valued at {True, True}.",
    ),
    (
      "SatisfiableQ[3,x]",
      "SatisfiableQ::boolv: 3 is not Boolean valued at {True}.",
    ),
    (
      "TautologyQ[3,{a}]",
      "TautologyQ::boolv: !3 is not Boolean valued at {True}.",
    ),
    (
      "TautologyQ[a&&3,{a}]",
      "TautologyQ::boolv: !(a && 3) is not Boolean valued at {True}.",
    ),
    (
      "NSolveValues[x==1,1]",
      "NSolveValues::novars: No variables specified in NSolveValues.",
    ),
    (
      "NSolveValues[x==1,1/2]",
      "NSolveValues::novars: No variables specified in NSolveValues.",
    ),
    (
      "NSolveValues[x==1,\"a\"]",
      "NSolveValues::ivar: a is not a valid variable.",
    ),
    (
      "NSolveValues[x==1,{1}]",
      "NSolveValues::ivar: 1 is not a valid variable.",
    ),
    (
      "NSolve[x==1,\"a\"]",
      "NSolve::ivar: a is not a valid variable.",
    ),
    (
      "NSolve[x==1,{1}]",
      "NSolve::ivar: 1 is not a valid variable.",
    ),
    (
      "Solve[x==1,\"a\"]",
      "Solve::ivar: a is not a valid variable.",
    ),
    ("Solve[x==1,Pi]", "Solve::ivar: Pi is not a valid variable."),
    (
      "SolveValues[x==1,Pi]",
      "SolveValues::ivar: Pi is not a valid variable.",
    ),
    (
      "Reduce[x==1,2.5]",
      "Reduce::ivar: 2.5 is not a valid variable.",
    ),
    (
      "Reduce[x==1,\"a\"]",
      "Reduce::ivar: a is not a valid variable.",
    ),
    (
      "LinearRecurrence[{1,1},{1,1}]",
      "LinearRecurrence::argrx: LinearRecurrence called with 2 arguments; 3 arguments are expected.",
    ),
    (
      "LinearRecurrence[{1,1}]",
      "LinearRecurrence::argr: LinearRecurrence called with 1 argument; 3 arguments are expected.",
    ),
    (
      "LinearRecurrence[]",
      "LinearRecurrence::argrx: LinearRecurrence called with 0 arguments; 3 arguments are expected.",
    ),
    (
      "LinearRecurrence[x,y]",
      "LinearRecurrence::rectt: Rectangular array expected at position 1 in LinearRecurrence[x, y].",
    ),
    (
      "LinearRecurrence[1,2,3]",
      "LinearRecurrence::rectt: Rectangular array expected at position 1 in LinearRecurrence[1, 2, 3].",
    ),
    (
      "ButterworthFilterModel[x]",
      "ButterworthFilterModel::spec: x is not a valid filter specification.",
    ),
    (
      "ButterworthFilterModel[0,s]",
      "ButterworthFilterModel::spec: 0 is not a valid filter specification.",
    ),
    (
      "FindRepeat[\"abab\",{1,2}]",
      "FindRepeat::inclstr: The repetition specification {1, 2} should be a positive integer or a list of one positive integer for the string abab.",
    ),
    (
      "FindInstance[x>1,x,{2}]",
      "FindInstance::bddom: Value {2} of the domain argument should be Complexes, Reals, Algebraics, Rationals, Integers, Primes, Booleans or Automatic.",
    ),
    (
      "FindInstance[x>1,x,-1]",
      "FindInstance::bddom: Value -1 of the domain argument should be Complexes, Reals, Algebraics, Rationals, Integers, Primes, Booleans or Automatic.",
    ),
    (
      "FindInstance[x>1,x,Reals,{2}]",
      "FindInstance::intpm: Positive machine-sized integer expected at position 4 in FindInstance.",
    ),
    (
      "FindInstance[x>1,x,Integers,2.5]",
      "FindInstance::intpm: Positive machine-sized integer expected at position 4 in FindInstance.",
    ),
    (
      "EstimatedDistribution[{1,x},NormalDistribution[a,b]]",
      "EstimatedDistribution::ntsprt: One or more data points are not in support of the process or distribution NormalDistribution[a, b].",
    ),
    (
      "EstimatedDistribution[{-1,2},ExponentialDistribution[a]]",
      "EstimatedDistribution::ntsprt: One or more data points are not in support of the process or distribution ExponentialDistribution[a].",
    ),
    (
      "EstimatedDistribution[{1,2},x]",
      "EstimatedDistribution::ntdist: The value x is not a recognized distribution.",
    ),
    (
      "BubbleHistogram[{1,2,3}]",
      "BubbleHistogram::ldata: {1, 2, 3} is not a valid dataset or list of datasets.",
    ),
    (
      "Median[{{},{}},1]",
      "Median::argx: Median called with 2 arguments; 1 argument is expected.",
    ),
    (
      "Variance[{{},{}}]",
      "Variance::shlen: The argument {{}, {}} should have at least two elements.",
    ),
    (
      "NextDate[{2024,5,15},Weekday]",
      "NextDate::ngran: Weekday is not a recognized date granularity specification.",
    ),
    (
      "NextDate[{2024,5,15},Day]",
      "NextDate::ngran: Day is not a recognized date granularity specification.",
    ),
    (
      "PreviousDate[{2024,5,15},Weekday]",
      "PreviousDate::ngran: Weekday is not a recognized date granularity specification.",
    ),
    (
      "PreviousDate[{2024,5,15},Day]",
      "PreviousDate::ngran: Day is not a recognized date granularity specification.",
    ),
    (
      "EstimatedDistribution[{-1,1,2},PoissonDistribution[a]]",
      "EstimatedDistribution::ntsprt: One or more data points are not in support of the process or distribution PoissonDistribution[a].",
    ),
    (
      "EstimatedDistribution[{0.5,1,1},PoissonDistribution[a]]",
      "EstimatedDistribution::ntsprt: One or more data points are not in support of the process or distribution PoissonDistribution[a].",
    ),
    (
      "FindDistributionParameters[x,NormalDistribution[a,b]]",
      "FindDistributionParameters::insffdt: There is insufficient data to proceed with the computation. The data must contain at least 1 elements.",
    ),
    (
      "FindDistributionParameters[{},NormalDistribution[a,b]]",
      "FindDistributionParameters::insffdt: There is insufficient data to proceed with the computation. The data must contain at least 1 elements.",
    ),
    (
      "FindDistributionParameters[{1,x},NormalDistribution[a,b]]",
      "FindDistributionParameters::ntsprt: One or more data points are not in support of the process or distribution NormalDistribution[a, b].",
    ),
    (
      "FindDistributionParameters[{1.5},PoissonDistribution[a]]",
      "FindDistributionParameters::ntsprt: One or more data points are not in support of the process or distribution PoissonDistribution[a].",
    ),
    (
      "FindDistributionParameters[{1,2},f[x]]",
      "FindDistributionParameters::ntdist: The value f[x] is not a recognized distribution.",
    ),
    (
      "FindRepeat[{{1,2},{3}},{1,1}]",
      "FindRepeat::incl: The length of the repetition specification {1, 1} should be less than or equal to the array depth of {{1, 2}, {3}}.",
    ),
    (
      "FindRepeat[{},{1,1}]",
      "FindRepeat::incl: The length of the repetition specification {1, 1} should be less than or equal to the array depth of {}.",
    ),
    (
      "PrimitivePolynomialQ[x+0.5,3]",
      "PrimitivePolynomialQ::polyx: 0.5 + x is not a polynomial with exact coefficients.",
    ),
    (
      "PrimitivePolynomialQ[Sqrt[x],3]",
      "PrimitivePolynomialQ::nup: Sqrt[x] is not a univariate polynomial.",
    ),
    (
      "PolynomialExtendedGCD[x+y,x]",
      "PolynomialExtendedGCD::nuniv: x + y and x are not univariate polynomials in the same variable.",
    ),
    (
      "PolynomialExtendedGCD[Sqrt[x],x]",
      "PolynomialExtendedGCD::poly: Sqrt[x] is not a polynomial.",
    ),
    (
      "StandardDeviation[{{},{}}]",
      "StandardDeviation::shlen: The argument {{}, {}} should have at least two elements.",
    ),
    (
      "ButterworthFilterModel[{2,-1},s]",
      "ButterworthFilterModel::spec: {2, -1} is not a valid filter specification.",
    ),
    (
      "NextDate[\"Foo\"]",
      "NextDate::ngran: Foo is not a recognized date granularity specification.",
    ),
  ]);
}

#[test]
fn edge_lists_as_graphs() {
  check(&[
    ("AdjacencyList[{1<->2,2<->3,3<->1},1]", "{2, 3}"),
    ("AdjacencyList[{1->2,2->3},1]", "{2}"),
    ("AdjacencyList[{{1,2},{3,4}},1]", "{2}"),
    ("BetweennessCentrality[{1<->2,2<->3,3<->1}]", "{0., 0., 0.}"),
    ("BetweennessCentrality[{1->2,2->3}]", "{0., 1., 0.}"),
    ("BetweennessCentrality[{{1,2},{3,4}}]", "{0., 0., 0., 0.}"),
    (
      "ChromaticPolynomial[{1<->2,2<->3,3<->1},k]",
      "2*k - 3*k^2 + k^3",
    ),
    ("ChromaticPolynomial[{1->2,2->3},k]", "k - 2*k^2 + k^3"),
    ("ChromaticPolynomial[{{1,2},{3,4}},k]", "k^2 - 2*k^3 + k^4"),
    ("ClosenessCentrality[{1<->2,2<->3,3<->1}]", "{1., 1., 1.}"),
    (
      "ClosenessCentrality[{1->2,2->3}]",
      "{0.6666666666666666, 1., 0.}",
    ),
    ("ClosenessCentrality[{{1,2},{3,4}}]", "{1., 1., 1., 1.}"),
    ("ConnectedComponents[{1<->2,2<->3,3<->1}]", "{{1, 2, 3}}"),
    ("ConnectedComponents[{1->2,2->3}]", "{{3}, {2}, {1}}"),
    (
      "ConnectedGraphComponents[{1<->2,2<->3,3<->1}]",
      "{Graph[{1, 2, 3}, {UndirectedEdge[1, 2], UndirectedEdge[2, 3], UndirectedEdge[3, 1]}]}",
    ),
    (
      "ConnectedGraphComponents[{1->2,2->3}]",
      "{Graph[{3}, {}], Graph[{2}, {}], Graph[{1}, {}]}",
    ),
    ("DegreeCentrality[{1<->2,2<->3,3<->1}]", "{2, 2, 2}"),
    ("DegreeCentrality[{1->2,2->3}]", "{1, 2, 1}"),
    ("DegreeCentrality[{{1,2},{3,4}}]", "{1, 1, 1, 1}"),
    (
      "DirectedGraph[{1->2,2->3}]",
      "Graph[{1, 2, 3}, {DirectedEdge[1, 2], DirectedEdge[2, 3]}]",
    ),
    (
      "EccentricityCentrality[{1<->2,2<->3,3<->1}]",
      "{1., 1., 1.}",
    ),
    ("EccentricityCentrality[{1->2,2->3}]", "{0.5, 1., 0.}"),
    ("EccentricityCentrality[{{1,2},{3,4}}]", "{1., 1., 1., 1.}"),
    (
      "EdgeAdd[{1<->2,2<->3,3<->1},3<->4]",
      "Graph[{1, 2, 3, 4}, {UndirectedEdge[1, 2], UndirectedEdge[2, 3], UndirectedEdge[3, 1], UndirectedEdge[3, 4]}]",
    ),
    (
      "EdgeAdd[{1->2,2->3},3<->4]",
      "Graph[{1, 2, 3, 4}, {DirectedEdge[1, 2], DirectedEdge[2, 3], UndirectedEdge[3, 4]}]",
    ),
    (
      "EdgeAdd[{{1,2},{3,4}},3<->4]",
      "Graph[{1, 2, 3, 4}, {UndirectedEdge[1, 2], UndirectedEdge[3, 4], UndirectedEdge[3, 4]}]",
    ),
    (
      "EdgeBetweennessCentrality[{1<->2,2<->3,3<->1}]",
      "{2., 2., 2.}",
    ),
    ("EdgeBetweennessCentrality[{1->2,2->3}]", "{2., 2.}"),
    ("EdgeBetweennessCentrality[{{1,2},{3,4}}]", "{2., 2.}"),
    ("EdgeConnectivity[{1<->2,2<->3,3<->1}]", "2"),
    ("EdgeConnectivity[{1->2,2->3}]", "0"),
    ("EdgeConnectivity[{{1,2},{3,4}}]", "0"),
    ("EdgeCount[{1<->2,2<->3,3<->1}]", "3"),
    ("EdgeCount[{1->2,2->3}]", "2"),
    ("EdgeCount[{{1,2},{3,4}}]", "2"),
    (
      "EdgeDelete[{1<->2,2<->3,3<->1},1<->2]",
      "Graph[{1, 2, 3}, {UndirectedEdge[2, 3], UndirectedEdge[3, 1]}]",
    ),
    (
      "EdgeDelete[{{1,2},{3,4}},1<->2]",
      "Graph[{1, 2, 3, 4}, {UndirectedEdge[3, 4]}]",
    ),
    ("EdgeIndex[{1<->2,2<->3,3<->1},1<->2]", "1"),
    ("EdgeIndex[{{1,2},{3,4}},1<->2]", "1"),
    (
      "EdgeList[{1<->2,2<->3,3<->1}]",
      "{UndirectedEdge[1, 2], UndirectedEdge[2, 3], UndirectedEdge[3, 1]}",
    ),
    (
      "EdgeList[{1->2,2->3}]",
      "{DirectedEdge[1, 2], DirectedEdge[2, 3]}",
    ),
    (
      "EdgeList[{{1,2},{3,4}}]",
      "{UndirectedEdge[1, 2], UndirectedEdge[3, 4]}",
    ),
    ("EdgeRules[{1<->2,2<->3,3<->1}]", "{1 -> 2, 2 -> 3, 3 -> 1}"),
    ("EdgeRules[{1->2,2->3}]", "{1 -> 2, 2 -> 3}"),
    ("EdgeRules[{{1,2},{3,4}}]", "{1 -> 2, 3 -> 4}"),
    ("EdgeTags[{1<->2,2<->3,3<->1}]", "{}"),
    ("EdgeTags[{1->2,2->3}]", "{}"),
    ("EdgeTags[{{1,2},{3,4}}]", "{}"),
    ("EigenvectorCentrality[{1->2,2->3}]", "{0., 0., 0.}"),
    (
      "EigenvectorCentrality[{{1,2},{3,4}}]",
      "{0.25, 0.25, 0.25, 0.25}",
    ),
    ("FindClique[{1<->2,2<->3,3<->1}]", "{{1, 2, 3}}"),
    ("FindClique[{1->2,2->3}]", "{{1}}"),
    ("FindClique[{{1,2},{3,4}}]", "{{1, 2}}"),
    (
      "FindCycle[{1<->2,2<->3,3<->1}]",
      "{{UndirectedEdge[1, 2], UndirectedEdge[2, 3], UndirectedEdge[3, 1]}}",
    ),
    ("FindCycle[{1->2,2->3}]", "{}"),
    ("FindCycle[{{1,2},{3,4}}]", "{}"),
    (
      "FindEulerianCycle[{1<->2,2<->3,3<->1}]",
      "{{UndirectedEdge[1, 3], UndirectedEdge[3, 2], UndirectedEdge[2, 1]}}",
    ),
    ("FindEulerianCycle[{1->2,2->3}]", "{}"),
    ("FindEulerianCycle[{{1,2},{3,4}}]", "{}"),
    (
      "FindGraphIsomorphism[{1<->2,2<->3,3<->1},{4<->5,5<->6,6<->4}]",
      "{<|1 -> 4, 2 -> 5, 3 -> 6|>}",
    ),
    (
      "FindGraphIsomorphism[{1->2,2->3},{4<->5,5<->6,6<->4}]",
      "{}",
    ),
    (
      "FindGraphIsomorphism[{{1,2},{3,4}},{4<->5,5<->6,6<->4}]",
      "{}",
    ),
    (
      "FindHamiltonianCycle[{1<->2,2<->3,3<->1}]",
      "{{UndirectedEdge[1, 2], UndirectedEdge[2, 3], UndirectedEdge[3, 1]}}",
    ),
    ("FindHamiltonianCycle[{1->2,2->3}]", "{}"),
    ("FindHamiltonianCycle[{{1,2},{3,4}}]", "{}"),
    ("FindHamiltonianPath[{1<->2,2<->3,3<->1}]", "{1, 2, 3}"),
    ("FindHamiltonianPath[{1->2,2->3}]", "{1, 2, 3}"),
    ("FindHamiltonianPath[{{1,2},{3,4}}]", "{}"),
    (
      "FindIndependentEdgeSet[{1<->2,2<->3,3<->1}]",
      "{UndirectedEdge[1, 2]}",
    ),
    (
      "FindIndependentEdgeSet[{{1,2},{3,4}}]",
      "{UndirectedEdge[1, 2], UndirectedEdge[3, 4]}",
    ),
    ("FindIndependentVertexSet[{1<->2,2<->3,3<->1}]", "{{1}}"),
    ("FindIndependentVertexSet[{1->2,2->3}]", "{{1, 3}}"),
    ("FindIndependentVertexSet[{{1,2},{3,4}}]", "{{1, 3}}"),
    ("FindMinimumCostFlow[{1->2,2->3},1,3]", "2"),
    (
      "FindPostmanTour[{1<->2,2<->3,3<->1}]",
      "{{UndirectedEdge[1, 3], UndirectedEdge[3, 2], UndirectedEdge[2, 1]}}",
    ),
    ("FindPostmanTour[{1->2,2->3}]", "{}"),
    ("FindPostmanTour[{{1,2},{3,4}}]", "{}"),
    ("FindShortestPath[{1<->2,2<->3,3<->1},1,3]", "{1, 3}"),
    ("FindShortestPath[{1->2,2->3},1,3]", "{1, 2, 3}"),
    ("FindShortestPath[{{1,2},{3,4}},1,3]", "{}"),
    (
      "FindShortestTour[{1<->2,2<->3,3<->1}]",
      "FindShortestTour[{1 <-> 2, 2 <-> 3, 3 <-> 1}]",
    ),
    ("FindShortestTour[{{1,2},{3,4}}]", "{4*Sqrt[2], {1, 2, 1}}"),
    ("GlobalClusteringCoefficient[{1<->2,2<->3,3<->1}]", "1"),
    ("GlobalClusteringCoefficient[{1->2,2->3}]", "0"),
    ("GlobalClusteringCoefficient[{{1,2},{3,4}}]", "0"),
    ("GraphAssortativity[{1<->2,2<->3,3<->1}]", "0"),
    ("GraphAssortativity[{1->2,2->3}]", "0"),
    ("GraphAssortativity[{{1,2},{3,4}}]", "0"),
    ("GraphCenter[{1<->2,2<->3,3<->1}]", "{1, 2, 3}"),
    ("GraphCenter[{1->2,2->3}]", "{}"),
    ("GraphCenter[{{1,2},{3,4}}]", "{}"),
    ("GraphDensity[{1<->2,2<->3,3<->1}]", "1"),
    ("GraphDensity[{1->2,2->3}]", "1/3"),
    ("GraphDensity[{{1,2},{3,4}}]", "1/3"),
    ("GraphDiameter[{1<->2,2<->3,3<->1}]", "1"),
    ("GraphDiameter[{1->2,2->3}]", "Infinity"),
    ("GraphDiameter[{{1,2},{3,4}}]", "Infinity"),
    (
      "GraphDifference[{1<->2,2<->3,3<->1},{1<->2}]",
      "Graph[{1, 2, 3}, {UndirectedEdge[2, 3], UndirectedEdge[3, 1]}]",
    ),
    (
      "GraphDifference[{1->2,2->3},{1<->2}]",
      "Graph[{1, 2, 3}, {DirectedEdge[1, 2], DirectedEdge[2, 3]}]",
    ),
    (
      "GraphDifference[{{1,2},{3,4}},{1<->2}]",
      "Graph[{1, 2, 3, 4}, {UndirectedEdge[3, 4]}]",
    ),
    (
      "GraphDisjointUnion[{1->2,2->3},{4<->5}]",
      "Graph[{1, 2, 3, 4, 5}, {DirectedEdge[1, 2], DirectedEdge[2, 3], UndirectedEdge[4, 5]}]",
    ),
    (
      "GraphDisjointUnion[{{1,2},{3,4}},{4<->5}]",
      "Graph[{1, 2, 3, 4, 5, 6}, {UndirectedEdge[1, 2], UndirectedEdge[3, 4], UndirectedEdge[5, 6]}]",
    ),
    ("GraphDistance[{1<->2,2<->3,3<->1},1,3]", "1"),
    ("GraphDistance[{1->2,2->3},1,3]", "2"),
    ("GraphDistance[{{1,2},{3,4}},1,3]", "Infinity"),
    (
      "GraphDistanceMatrix[{1<->2,2<->3,3<->1}]",
      "{{0, 1, 1}, {1, 0, 1}, {1, 1, 0}}",
    ),
    (
      "GraphDistanceMatrix[{1->2,2->3}]",
      "{{0, 1, 2}, {Infinity, 0, 1}, {Infinity, Infinity, 0}}",
    ),
    (
      "GraphDistanceMatrix[{{1,2},{3,4}}]",
      "{{0, 1, Infinity, Infinity}, {1, 0, Infinity, Infinity}, {Infinity, Infinity, 0, 1}, {Infinity, Infinity, 1, 0}}",
    ),
    ("GraphHub[{1<->2,2<->3,3<->1}]", "{1, 2, 3}"),
    ("GraphHub[{1->2,2->3}]", "{2}"),
    ("GraphHub[{{1,2},{3,4}}]", "{1, 2, 3, 4}"),
    (
      "GraphIntersection[{1<->2,2<->3,3<->1},{1<->2}]",
      "Graph[{1, 2, 3}, {UndirectedEdge[1, 2]}]",
    ),
    (
      "GraphIntersection[{1->2,2->3},{1<->2}]",
      "Graph[{1, 2, 3}, {}]",
    ),
    (
      "GraphIntersection[{{1,2},{3,4}},{1<->2}]",
      "Graph[{1, 2, 3, 4}, {UndirectedEdge[1, 2]}]",
    ),
    ("GraphLinkEfficiency[{1<->2,2<->3,3<->1}]", "2/3"),
    ("GraphLinkEfficiency[{1->2,2->3}]", "-Infinity"),
    ("GraphLinkEfficiency[{{1,2},{3,4}}]", "-Infinity"),
    ("GraphPeriphery[{1<->2,2<->3,3<->1}]", "{1, 2, 3}"),
    ("GraphPeriphery[{1->2,2->3}]", "{}"),
    ("GraphPeriphery[{{1,2},{3,4}}]", "{}"),
    ("GraphRadius[{1<->2,2<->3,3<->1}]", "1"),
    ("GraphRadius[{1->2,2->3}]", "Infinity"),
    ("GraphRadius[{{1,2},{3,4}}]", "Infinity"),
    ("GraphReciprocity[{1<->2,2<->3,3<->1}]", "1"),
    ("GraphReciprocity[{1->2,2->3}]", "0"),
    ("GraphReciprocity[{{1,2},{3,4}}]", "1"),
    (
      "GraphUnion[{1->2,2->3},{4<->5}]",
      "Graph[{1, 2, 3, 4, 5}, {DirectedEdge[1, 2], DirectedEdge[2, 3], UndirectedEdge[4, 5]}]",
    ),
    (
      "GraphUnion[{{1,2},{3,4}},{4<->5}]",
      "Graph[{1, 2, 3, 4, 5}, {UndirectedEdge[1, 2], UndirectedEdge[3, 4], UndirectedEdge[4, 5]}]",
    ),
    (
      "IncidenceList[{1<->2,2<->3,3<->1},1]",
      "{UndirectedEdge[1, 2], UndirectedEdge[3, 1]}",
    ),
    ("IncidenceList[{1->2,2->3},1]", "{DirectedEdge[1, 2]}"),
    ("IncidenceList[{{1,2},{3,4}},1]", "{UndirectedEdge[1, 2]}"),
    (
      "IndexGraph[{1<->2,2<->3,3<->1}]",
      "Graph[{1, 2, 3}, {UndirectedEdge[1, 2], UndirectedEdge[2, 3], UndirectedEdge[3, 1]}]",
    ),
    (
      "IndexGraph[{1->2,2->3}]",
      "Graph[{1, 2, 3}, {DirectedEdge[1, 2], DirectedEdge[2, 3]}]",
    ),
    (
      "IndexGraph[{{1,2},{3,4}}]",
      "Graph[{1, 2, 3, 4}, {UndirectedEdge[1, 2], UndirectedEdge[3, 4]}]",
    ),
    ("KCoreComponents[{1<->2,2<->3,3<->1},1]", "{{1, 2, 3}}"),
    ("KCoreComponents[{1->2,2->3},1]", "{{1, 2, 3}}"),
    ("KCoreComponents[{{1,2},{3,4}},1]", "{{3, 4}, {1, 2}}"),
    (
      "KatzCentrality[{{1,2},{3,4}},0.1]",
      "{1.1111111111111112, 1.1111111111111112, 1.1111111111111112, 1.1111111111111112}",
    ),
    (
      "LineGraph[{1->2,2->3}]",
      "Graph[{1, 2}, {DirectedEdge[1, 2]}]",
    ),
    ("LineGraph[{{1,2},{3,4}}]", "Graph[{1, 2}, {}]"),
    (
      "LocalClusteringCoefficient[{1<->2,2<->3,3<->1}]",
      "{1, 1, 1}",
    ),
    ("LocalClusteringCoefficient[{1->2,2->3}]", "{0, 0, 0}"),
    ("LocalClusteringCoefficient[{{1,2},{3,4}}]", "{0, 0, 0, 0}"),
    ("MeanClusteringCoefficient[{1<->2,2<->3,3<->1}]", "1"),
    ("MeanClusteringCoefficient[{1->2,2->3}]", "0"),
    ("MeanClusteringCoefficient[{{1,2},{3,4}}]", "0"),
    ("MeanDegreeConnectivity[{1<->2,2<->3,3<->1}]", "{0, 0, 2}"),
    ("MeanDegreeConnectivity[{1->2,2->3}]", "{0, 2, 1}"),
    ("MeanDegreeConnectivity[{{1,2},{3,4}}]", "{0, 1}"),
    ("MeanGraphDistance[{1<->2,2<->3,3<->1}]", "1"),
    ("MeanGraphDistance[{1->2,2->3}]", "Infinity"),
    ("MeanGraphDistance[{{1,2},{3,4}}]", "Infinity"),
    ("MeanNeighborDegree[{1<->2,2<->3,3<->1}]", "{2, 2, 2}"),
    ("MeanNeighborDegree[{1->2,2->3}]", "{2, 1, 2}"),
    ("MeanNeighborDegree[{{1,2},{3,4}}]", "{1, 1, 1, 1}"),
    (
      "PageRankCentrality[{1<->2,2<->3,3<->1},0.1]",
      "{0.3333333333333333, 0.3333333333333333, 0.3333333333333333}",
    ),
    (
      "PageRankCentrality[{{1,2},{3,4}},0.1]",
      "{0.25, 0.25, 0.25, 0.25}",
    ),
    ("RadialityCentrality[{1<->2,2<->3,3<->1}]", "{1., 1., 1.}"),
    ("RadialityCentrality[{1->2,2->3}]", "{0.75, 0.5, 0.}"),
    (
      "RadialityCentrality[{{1,2},{3,4}}]",
      "{0.3333333333333333, 0.3333333333333333, 0.3333333333333333, 0.3333333333333333}",
    ),
    (
      "ReverseGraph[{1<->2,2<->3,3<->1}]",
      "Graph[{1, 2, 3}, {UndirectedEdge[1, 2], UndirectedEdge[2, 3], UndirectedEdge[3, 1]}]",
    ),
    (
      "ReverseGraph[{{1,2},{3,4}}]",
      "Graph[{1, 2, 3, 4}, {UndirectedEdge[1, 2], UndirectedEdge[3, 4]}]",
    ),
    (
      "SimpleGraph[{1<->2,2<->3,3<->1}]",
      "Graph[{1, 2, 3}, {UndirectedEdge[1, 2], UndirectedEdge[2, 3], UndirectedEdge[3, 1]}]",
    ),
    (
      "SimpleGraph[{1->2,2->3}]",
      "Graph[{1, 2, 3}, {DirectedEdge[1, 2], DirectedEdge[2, 3]}]",
    ),
    (
      "SimpleGraph[{{1,2},{3,4}}]",
      "Graph[{1, 2, 3, 4}, {UndirectedEdge[1, 2], UndirectedEdge[3, 4]}]",
    ),
    (
      "Subgraph[{1<->2,2<->3,3<->1},{1,2}]",
      "Graph[{1, 2}, {UndirectedEdge[1, 2]}]",
    ),
    (
      "Subgraph[{1->2,2->3},{1,2}]",
      "Graph[{1, 2}, {DirectedEdge[1, 2]}]",
    ),
    (
      "Subgraph[{{1,2},{3,4}},{1,2}]",
      "Graph[{1, 2}, {UndirectedEdge[1, 2]}]",
    ),
    (
      "TopologicalSort[{1<->2,2<->3,3<->1}]",
      "TopologicalSort[{1 <-> 2, 2 <-> 3, 3 <-> 1}]",
    ),
    ("TopologicalSort[{1->2,2->3}]", "{1, 2, 3}"),
    (
      "TopologicalSort[{{1,2},{3,4}}]",
      "TopologicalSort[{{1, 2}, {3, 4}}]",
    ),
    ("TuttePolynomial[{1<->2,2<->3,3<->1},{x,y}]", "x + x^2 + y"),
    ("TuttePolynomial[{1->2,2->3},{x,y}]", "x^2"),
    ("TuttePolynomial[{{1,2},{3,4}},{x,y}]", "x^2"),
    (
      "UndirectedGraph[{1<->2,2<->3,3<->1}]",
      "Graph[{1, 2, 3}, {UndirectedEdge[1, 2], UndirectedEdge[2, 3], UndirectedEdge[3, 1]}]",
    ),
    (
      "UndirectedGraph[{{1,2},{3,4}}]",
      "Graph[{1, 2, 3, 4}, {UndirectedEdge[1, 2], UndirectedEdge[3, 4]}]",
    ),
    (
      "VertexAdd[{1<->2,2<->3,3<->1},9]",
      "Graph[{1, 2, 3, 9}, {UndirectedEdge[1, 2], UndirectedEdge[2, 3], UndirectedEdge[3, 1]}]",
    ),
    (
      "VertexAdd[{1->2,2->3},9]",
      "Graph[{1, 2, 3, 9}, {DirectedEdge[1, 2], DirectedEdge[2, 3]}]",
    ),
    (
      "VertexAdd[{{1,2},{3,4}},9]",
      "Graph[{1, 2, 3, 4, 9}, {UndirectedEdge[1, 2], UndirectedEdge[3, 4]}]",
    ),
    ("VertexConnectivity[{1<->2,2<->3,3<->1}]", "2"),
    ("VertexConnectivity[{1->2,2->3}]", "0"),
    ("VertexConnectivity[{{1,2},{3,4}}]", "0"),
    ("VertexCount[{1<->2,2<->3,3<->1}]", "3"),
    ("VertexCount[{1->2,2->3}]", "3"),
    ("VertexCount[{{1,2},{3,4}}]", "4"),
    ("VertexDegree[{1<->2,2<->3,3<->1}]", "{2, 2, 2}"),
    ("VertexDegree[{1->2,2->3}]", "{1, 2, 1}"),
    ("VertexDegree[{{1,2},{3,4}}]", "{1, 1, 1, 1}"),
    (
      "VertexDelete[{1<->2,2<->3,3<->1},1]",
      "Graph[{2, 3}, {UndirectedEdge[2, 3]}]",
    ),
    (
      "VertexDelete[{1->2,2->3},1]",
      "Graph[{2, 3}, {DirectedEdge[2, 3]}]",
    ),
    (
      "VertexDelete[{{1,2},{3,4}},1]",
      "Graph[{2, 3, 4}, {UndirectedEdge[3, 4]}]",
    ),
    ("VertexInDegree[{1<->2,2<->3,3<->1}]", "{2, 2, 2}"),
    ("VertexInDegree[{1->2,2->3}]", "{0, 1, 1}"),
    ("VertexInDegree[{{1,2},{3,4}}]", "{1, 1, 1, 1}"),
    ("VertexList[{1<->2,2<->3,3<->1}]", "{1, 2, 3}"),
    ("VertexList[{1->2,2->3}]", "{1, 2, 3}"),
    ("VertexList[{{1,2},{3,4}}]", "{1, 2, 3, 4}"),
    ("VertexOutDegree[{1<->2,2<->3,3<->1}]", "{2, 2, 2}"),
    ("VertexOutDegree[{1->2,2->3}]", "{1, 1, 0}"),
    ("VertexOutDegree[{{1,2},{3,4}}]", "{1, 1, 1, 1}"),
    (
      "WeaklyConnectedComponents[{1<->2,2<->3,3<->1}]",
      "{{1, 2, 3}}",
    ),
    ("EdgeIndex[{1->2,2->3},1->2]", "1"),
    ("VertexIndex[{a->b,b->c},c]", "3"),
    (
      "FindShortestTour[{{1,2},{3,4},{5,1}}]",
      "{2*Sqrt[2] + Sqrt[13] + Sqrt[17], {1, 3, 2, 1}}",
    ),
    (
      "GraphUnion[{1->2},{2->3},{3->4}]",
      "Graph[{1, 2, 3, 4}, {DirectedEdge[1, 2], DirectedEdge[2, 3], DirectedEdge[3, 4]}]",
    ),
    ("GraphAssortativity[{1<->2,2<->3,3<->4}]", "-1/2"),
    ("FindClique[{1<->2,2<->3,3<->1,3<->4},2]", "{{3, 4}}"),
    ("GraphLinkEfficiency[{1<->2,2<->3,3<->4}]", "4/9"),
    ("VertexList[Graph[{{1,2},{3,4}}]]", "{1, 2, 3, 4}"),
    (
      "EdgeList[Graph[{{1,2},{3,4}}]]",
      "{UndirectedEdge[1, 2], UndirectedEdge[3, 4]}",
    ),
    ("EdgeList[{{1,2}}]", "{UndirectedEdge[1, 2]}"),
    ("VertexCount[{1->2,3<->4}]", "4"),
    (
      "VertexCount[{{1->2},{3,4}}]",
      "VertexCount[{{1 -> 2}, {3, 4}}]",
    ),
    (
      "VertexCount[{{1->2,\"a\"}}]",
      "VertexCount[{{1 -> 2, \"a\"}}]",
    ),
    (
      "VertexCount[{{1->2,\"a\"},{2->3,\"b\"}}]",
      "VertexCount[{{1 -> 2, \"a\"}, {2 -> 3, \"b\"}}]",
    ),
    ("VertexCount[{}]", "0"),
    ("GraphDensity[{Labeled[1->2,\"a\"]}]", "1/2"),
    ("VertexCount[{Labeled[1->2,\"a\"]}]", "2"),
    ("VertexCount[{DirectedEdge[1,2]}]", "2"),
    ("VertexCount[{1->2,1->2}]", "2"),
    ("EdgeCount[{1->2,1->2}]", "2"),
    ("EdgeCount[{{1,2},{1,2}}]", "2"),
  ]);
}

#[test]
fn directed_graphs() {
  check(&[
    (
      "EdgeList[GraphComplement[Graph[{1->2,2->3}]]]",
      "{DirectedEdge[1, 3], DirectedEdge[2, 1], DirectedEdge[3, 1], DirectedEdge[3, 2]}",
    ),
    (
      "VertexList[GraphComplement[Graph[{1->2,2->3}]]]",
      "{1, 2, 3}",
    ),
    (
      "EdgeList[GraphPower[Graph[{1->2,2->3}],2]]",
      "{DirectedEdge[1, 2], DirectedEdge[1, 3], DirectedEdge[2, 3]}",
    ),
    (
      "EdgeList[LineGraph[Graph[{1->2,2->3}]]]",
      "{DirectedEdge[1, 2]}",
    ),
    ("VertexList[LineGraph[Graph[{1->2,2->3}]]]", "{1, 2}"),
    ("FindClique[Graph[{1->2,2->3}]]", "{{1}}"),
    ("KCoreComponents[Graph[{1->2,2->3}],1]", "{{1, 2, 3}}"),
    ("KCoreComponents[Graph[{1->2,2->3}],2]", "{}"),
    ("KCoreComponents[Graph[{1->2,2->3}],1,\"In\"]", "{}"),
    ("KCoreComponents[Graph[{1->2,2->3}],1,\"Out\"]", "{}"),
    ("GraphAssortativity[Graph[{1->2,2->3}]]", "0"),
    ("GraphDensity[Graph[{1->2,2->3}]]", "1/3"),
    ("FindPostmanTour[Graph[{1->2,2->3}]]", "{}"),
    ("GraphLinkEfficiency[Graph[{1->2,2->3}]]", "-Infinity"),
    (
      "EdgeList[GraphDifference[Graph[{1->2,2->3}],Graph[{1<->2}]]]",
      "{DirectedEdge[1, 2], DirectedEdge[2, 3]}",
    ),
    (
      "EdgeList[GraphDifference[Graph[{1->2,2->3}],Graph[{1->2}]]]",
      "{DirectedEdge[2, 3]}",
    ),
    (
      "EdgeList[GraphIntersection[Graph[{1->2,2->3}],Graph[{1<->2}]]]",
      "{}",
    ),
    (
      "EdgeList[GraphUnion[Graph[{1->2,2->3}],Graph[{1<->2,2->1}]]]",
      "{DirectedEdge[1, 2], DirectedEdge[2, 1], DirectedEdge[2, 3], UndirectedEdge[1, 2]}",
    ),
    (
      "EdgeList[GraphComplement[Graph[{1->2,2->3,3->1}]]]",
      "{DirectedEdge[1, 3], DirectedEdge[2, 1], DirectedEdge[3, 2]}",
    ),
    (
      "VertexList[GraphComplement[Graph[{1->2,2->3,3->1}]]]",
      "{1, 2, 3}",
    ),
    (
      "EdgeList[GraphPower[Graph[{1->2,2->3,3->1}],2]]",
      "{DirectedEdge[1, 2], DirectedEdge[1, 3], DirectedEdge[2, 1], DirectedEdge[2, 3], DirectedEdge[3, 1], DirectedEdge[3, 2]}",
    ),
    (
      "EdgeList[LineGraph[Graph[{1->2,2->3,3->1}]]]",
      "{DirectedEdge[1, 2], DirectedEdge[2, 3], DirectedEdge[3, 1]}",
    ),
    (
      "VertexList[LineGraph[Graph[{1->2,2->3,3->1}]]]",
      "{1, 2, 3}",
    ),
    ("FindClique[Graph[{1->2,2->3,3->1}]]", "{{1}}"),
    ("KCoreComponents[Graph[{1->2,2->3,3->1}],1]", "{{1, 2, 3}}"),
    ("KCoreComponents[Graph[{1->2,2->3,3->1}],2]", "{{1, 2, 3}}"),
    (
      "KCoreComponents[Graph[{1->2,2->3,3->1}],1,\"In\"]",
      "{{1, 2, 3}}",
    ),
    (
      "KCoreComponents[Graph[{1->2,2->3,3->1}],1,\"Out\"]",
      "{{1, 2, 3}}",
    ),
    ("GraphAssortativity[Graph[{1->2,2->3,3->1}]]", "0"),
    ("GraphDensity[Graph[{1->2,2->3,3->1}]]", "1/2"),
    (
      "FindPostmanTour[Graph[{1->2,2->3,3->1}]]",
      "{{DirectedEdge[1, 2], DirectedEdge[2, 3], DirectedEdge[3, 1]}}",
    ),
    ("GraphLinkEfficiency[Graph[{1->2,2->3,3->1}]]", "1/2"),
    (
      "EdgeList[GraphDifference[Graph[{1->2,2->3,3->1}],Graph[{1<->2}]]]",
      "{DirectedEdge[1, 2], DirectedEdge[2, 3], DirectedEdge[3, 1]}",
    ),
    (
      "EdgeList[GraphDifference[Graph[{1->2,2->3,3->1}],Graph[{1->2}]]]",
      "{DirectedEdge[2, 3], DirectedEdge[3, 1]}",
    ),
    (
      "EdgeList[GraphIntersection[Graph[{1->2,2->3,3->1}],Graph[{1<->2}]]]",
      "{}",
    ),
    (
      "EdgeList[GraphUnion[Graph[{1->2,2->3,3->1}],Graph[{1<->2,2->1}]]]",
      "{DirectedEdge[1, 2], DirectedEdge[2, 1], DirectedEdge[2, 3], DirectedEdge[3, 1], UndirectedEdge[1, 2]}",
    ),
    (
      "EdgeList[GraphComplement[Graph[{1->2,2->1,2->3}]]]",
      "{DirectedEdge[1, 3], DirectedEdge[3, 1], DirectedEdge[3, 2]}",
    ),
    (
      "VertexList[GraphComplement[Graph[{1->2,2->1,2->3}]]]",
      "{1, 2, 3}",
    ),
    (
      "EdgeList[GraphPower[Graph[{1->2,2->1,2->3}],2]]",
      "{DirectedEdge[1, 2], DirectedEdge[1, 3], DirectedEdge[2, 1], DirectedEdge[2, 3]}",
    ),
    (
      "EdgeList[LineGraph[Graph[{1->2,2->1,2->3}]]]",
      "{DirectedEdge[1, 2], DirectedEdge[1, 3], DirectedEdge[2, 1]}",
    ),
    (
      "VertexList[LineGraph[Graph[{1->2,2->1,2->3}]]]",
      "{1, 2, 3}",
    ),
    ("FindClique[Graph[{1->2,2->1,2->3}]]", "{{1, 2}}"),
    ("KCoreComponents[Graph[{1->2,2->1,2->3}],1]", "{{1, 2, 3}}"),
    ("KCoreComponents[Graph[{1->2,2->1,2->3}],2]", "{}"),
    (
      "KCoreComponents[Graph[{1->2,2->1,2->3}],1,\"In\"]",
      "{{1, 2, 3}}",
    ),
    (
      "KCoreComponents[Graph[{1->2,2->1,2->3}],1,\"Out\"]",
      "{{1, 2}}",
    ),
    (
      "GraphAssortativity[Graph[{1->2,2->1,2->3}]]",
      "-1/2*Sqrt[3]",
    ),
    ("GraphDensity[Graph[{1->2,2->1,2->3}]]", "1/2"),
    ("FindPostmanTour[Graph[{1->2,2->1,2->3}]]", "{}"),
    ("GraphLinkEfficiency[Graph[{1->2,2->1,2->3}]]", "-Infinity"),
    (
      "EdgeList[GraphDifference[Graph[{1->2,2->1,2->3}],Graph[{1<->2}]]]",
      "{DirectedEdge[1, 2], DirectedEdge[2, 1], DirectedEdge[2, 3]}",
    ),
    (
      "EdgeList[GraphDifference[Graph[{1->2,2->1,2->3}],Graph[{1->2}]]]",
      "{DirectedEdge[2, 1], DirectedEdge[2, 3]}",
    ),
    (
      "EdgeList[GraphIntersection[Graph[{1->2,2->1,2->3}],Graph[{1<->2}]]]",
      "{}",
    ),
    (
      "EdgeList[GraphUnion[Graph[{1->2,2->1,2->3}],Graph[{1<->2,2->1}]]]",
      "{DirectedEdge[1, 2], DirectedEdge[2, 1], DirectedEdge[2, 3], UndirectedEdge[1, 2]}",
    ),
    (
      "EdgeList[GraphComplement[Graph[{1->2,1->3,1->4,2->3,3->4}]]]",
      "{DirectedEdge[2, 1], DirectedEdge[2, 4], DirectedEdge[3, 1], DirectedEdge[3, 2], DirectedEdge[4, 1], DirectedEdge[4, 2], DirectedEdge[4, 3]}",
    ),
    (
      "VertexList[GraphComplement[Graph[{1->2,1->3,1->4,2->3,3->4}]]]",
      "{1, 2, 3, 4}",
    ),
    (
      "EdgeList[GraphPower[Graph[{1->2,1->3,1->4,2->3,3->4}],2]]",
      "{DirectedEdge[1, 2], DirectedEdge[1, 3], DirectedEdge[1, 4], DirectedEdge[2, 3], DirectedEdge[2, 4], DirectedEdge[3, 4]}",
    ),
    (
      "VertexList[LineGraph[Graph[{1->2,1->3,1->4,2->3,3->4}]]]",
      "{1, 2, 3, 4, 5}",
    ),
    ("FindClique[Graph[{1->2,1->3,1->4,2->3,3->4}]]", "{{1}}"),
    (
      "KCoreComponents[Graph[{1->2,1->3,1->4,2->3,3->4}],1]",
      "{{1, 2, 3, 4}}",
    ),
    (
      "KCoreComponents[Graph[{1->2,1->3,1->4,2->3,3->4}],2]",
      "{{1, 2, 3, 4}}",
    ),
    (
      "KCoreComponents[Graph[{1->2,1->3,1->4,2->3,3->4}],1,\"In\"]",
      "{}",
    ),
    (
      "KCoreComponents[Graph[{1->2,1->3,1->4,2->3,3->4}],1,\"Out\"]",
      "{}",
    ),
    (
      "GraphAssortativity[Graph[{1->2,1->3,1->4,2->3,3->4}]]",
      "1/6",
    ),
    ("GraphDensity[Graph[{1->2,1->3,1->4,2->3,3->4}]]", "5/12"),
    ("FindPostmanTour[Graph[{1->2,1->3,1->4,2->3,3->4}]]", "{}"),
    (
      "GraphLinkEfficiency[Graph[{1->2,1->3,1->4,2->3,3->4}]]",
      "-Infinity",
    ),
    (
      "EdgeList[GraphDifference[Graph[{1->2,1->3,1->4,2->3,3->4}],Graph[{1<->2}]]]",
      "{DirectedEdge[1, 2], DirectedEdge[1, 3], DirectedEdge[1, 4], DirectedEdge[2, 3], DirectedEdge[3, 4]}",
    ),
    (
      "EdgeList[GraphDifference[Graph[{1->2,1->3,1->4,2->3,3->4}],Graph[{1->2}]]]",
      "{DirectedEdge[1, 3], DirectedEdge[1, 4], DirectedEdge[2, 3], DirectedEdge[3, 4]}",
    ),
    (
      "EdgeList[GraphIntersection[Graph[{1->2,1->3,1->4,2->3,3->4}],Graph[{1<->2}]]]",
      "{}",
    ),
    (
      "EdgeList[GraphUnion[Graph[{1->2,1->3,1->4,2->3,3->4}],Graph[{1<->2,2->1}]]]",
      "{DirectedEdge[1, 2], DirectedEdge[1, 3], DirectedEdge[1, 4], DirectedEdge[2, 1], DirectedEdge[2, 3], DirectedEdge[3, 4], UndirectedEdge[1, 2]}",
    ),
    (
      "EdgeList[GraphComplement[Graph[{a->b,b->a,b->c,c->b,a->c,c->a,c->d}]]]",
      "{DirectedEdge[a, d], DirectedEdge[b, d], DirectedEdge[d, a], DirectedEdge[d, b], DirectedEdge[d, c]}",
    ),
    (
      "VertexList[GraphComplement[Graph[{a->b,b->a,b->c,c->b,a->c,c->a,c->d}]]]",
      "{a, b, c, d}",
    ),
    (
      "EdgeList[GraphPower[Graph[{a->b,b->a,b->c,c->b,a->c,c->a,c->d}],2]]",
      "{DirectedEdge[a, b], DirectedEdge[a, c], DirectedEdge[a, d], DirectedEdge[b, a], DirectedEdge[b, c], DirectedEdge[b, d], DirectedEdge[c, a], DirectedEdge[c, b], DirectedEdge[c, d]}",
    ),
    (
      "VertexList[LineGraph[Graph[{a->b,b->a,b->c,c->b,a->c,c->a,c->d}]]]",
      "{1, 2, 3, 4, 5, 6, 7}",
    ),
    (
      "FindClique[Graph[{a->b,b->a,b->c,c->b,a->c,c->a,c->d}]]",
      "{{a, b, c}}",
    ),
    (
      "KCoreComponents[Graph[{a->b,b->a,b->c,c->b,a->c,c->a,c->d}],1]",
      "{{a, b, c, d}}",
    ),
    (
      "KCoreComponents[Graph[{a->b,b->a,b->c,c->b,a->c,c->a,c->d}],2]",
      "{{a, b, c}}",
    ),
    (
      "KCoreComponents[Graph[{a->b,b->a,b->c,c->b,a->c,c->a,c->d}],1,\"In\"]",
      "{{a, b, c, d}}",
    ),
    (
      "KCoreComponents[Graph[{a->b,b->a,b->c,c->b,a->c,c->a,c->d}],1,\"Out\"]",
      "{{a, b, c}}",
    ),
    (
      "GraphAssortativity[Graph[{a->b,b->a,b->c,c->b,a->c,c->a,c->d}]]",
      "-1/3*Sqrt[7/2]",
    ),
    (
      "GraphDensity[Graph[{a->b,b->a,b->c,c->b,a->c,c->a,c->d}]]",
      "7/12",
    ),
    (
      "FindPostmanTour[Graph[{a->b,b->a,b->c,c->b,a->c,c->a,c->d}]]",
      "{}",
    ),
    (
      "GraphLinkEfficiency[Graph[{a->b,b->a,b->c,c->b,a->c,c->a,c->d}]]",
      "-Infinity",
    ),
    (
      "EdgeList[GraphDifference[Graph[{a->b,b->a,b->c,c->b,a->c,c->a,c->d}],Graph[{1<->2}]]]",
      "{DirectedEdge[a, b], DirectedEdge[a, c], DirectedEdge[b, a], DirectedEdge[b, c], DirectedEdge[c, a], DirectedEdge[c, b], DirectedEdge[c, d]}",
    ),
    (
      "EdgeList[GraphDifference[Graph[{a->b,b->a,b->c,c->b,a->c,c->a,c->d}],Graph[{1->2}]]]",
      "{DirectedEdge[a, b], DirectedEdge[a, c], DirectedEdge[b, a], DirectedEdge[b, c], DirectedEdge[c, a], DirectedEdge[c, b], DirectedEdge[c, d]}",
    ),
    (
      "EdgeList[GraphIntersection[Graph[{a->b,b->a,b->c,c->b,a->c,c->a,c->d}],Graph[{1<->2}]]]",
      "{}",
    ),
    (
      "EdgeList[GraphUnion[Graph[{a->b,b->a,b->c,c->b,a->c,c->a,c->d}],Graph[{1<->2,2->1}]]]",
      "{DirectedEdge[2, 1], DirectedEdge[a, b], DirectedEdge[a, c], DirectedEdge[b, a], DirectedEdge[b, c], DirectedEdge[c, a], DirectedEdge[c, b], DirectedEdge[c, d], UndirectedEdge[1, 2]}",
    ),
    (
      "EdgeList[GraphComplement[Graph[{1->1,1->2}]]]",
      "{DirectedEdge[2, 1]}",
    ),
    ("VertexList[GraphComplement[Graph[{1->1,1->2}]]]", "{1, 2}"),
    (
      "EdgeList[GraphPower[Graph[{1->1,1->2}],2]]",
      "{DirectedEdge[1, 2]}",
    ),
    (
      "EdgeList[LineGraph[Graph[{1->1,1->2}]]]",
      "{DirectedEdge[1, 2]}",
    ),
    ("VertexList[LineGraph[Graph[{1->1,1->2}]]]", "{1, 2}"),
    ("FindClique[Graph[{1->1,1->2}]]", "{{1}}"),
    ("KCoreComponents[Graph[{1->1,1->2}],1]", "{{1, 2}}"),
    ("KCoreComponents[Graph[{1->1,1->2}],2]", "{}"),
    ("KCoreComponents[Graph[{1->1,1->2}],1,\"In\"]", "{}"),
    ("KCoreComponents[Graph[{1->1,1->2}],1,\"Out\"]", "{}"),
    ("GraphAssortativity[Graph[{1->1,1->2}]]", "0"),
    ("GraphDensity[Graph[{1->1,1->2}]]", "1/2"),
    ("FindPostmanTour[Graph[{1->1,1->2}]]", "{}"),
    ("GraphLinkEfficiency[Graph[{1->1,1->2}]]", "-Infinity"),
    (
      "EdgeList[GraphDifference[Graph[{1->1,1->2}],Graph[{1<->2}]]]",
      "{DirectedEdge[1, 1], DirectedEdge[1, 2]}",
    ),
    (
      "EdgeList[GraphDifference[Graph[{1->1,1->2}],Graph[{1->2}]]]",
      "{DirectedEdge[1, 1]}",
    ),
    (
      "EdgeList[GraphIntersection[Graph[{1->1,1->2}],Graph[{1<->2}]]]",
      "{}",
    ),
    (
      "EdgeList[GraphUnion[Graph[{1->1,1->2}],Graph[{1<->2,2->1}]]]",
      "{DirectedEdge[1, 1], DirectedEdge[1, 2], DirectedEdge[2, 1], UndirectedEdge[1, 2]}",
    ),
    (
      "EdgeList[GraphComplement[Graph[{1->2,2->3,3->4,4->1,1->3}]]]",
      "{DirectedEdge[1, 4], DirectedEdge[2, 1], DirectedEdge[2, 4], DirectedEdge[3, 1], DirectedEdge[3, 2], DirectedEdge[4, 2], DirectedEdge[4, 3]}",
    ),
    (
      "VertexList[GraphComplement[Graph[{1->2,2->3,3->4,4->1,1->3}]]]",
      "{1, 2, 3, 4}",
    ),
    (
      "EdgeList[GraphPower[Graph[{1->2,2->3,3->4,4->1,1->3}],2]]",
      "{DirectedEdge[1, 2], DirectedEdge[1, 3], DirectedEdge[1, 4], DirectedEdge[2, 3], DirectedEdge[2, 4], DirectedEdge[3, 1], DirectedEdge[3, 4], DirectedEdge[4, 1], DirectedEdge[4, 2], DirectedEdge[4, 3]}",
    ),
    (
      "EdgeList[LineGraph[Graph[{1->2,2->3,3->4,4->1,1->3}]]]",
      "{DirectedEdge[1, 2], DirectedEdge[2, 3], DirectedEdge[3, 4], DirectedEdge[4, 1], DirectedEdge[4, 5], DirectedEdge[5, 3]}",
    ),
    (
      "VertexList[LineGraph[Graph[{1->2,2->3,3->4,4->1,1->3}]]]",
      "{1, 2, 3, 4, 5}",
    ),
    ("FindClique[Graph[{1->2,2->3,3->4,4->1,1->3}]]", "{{1}}"),
    (
      "KCoreComponents[Graph[{1->2,2->3,3->4,4->1,1->3}],1]",
      "{{1, 2, 3, 4}}",
    ),
    (
      "KCoreComponents[Graph[{1->2,2->3,3->4,4->1,1->3}],2]",
      "{{1, 2, 3, 4}}",
    ),
    (
      "KCoreComponents[Graph[{1->2,2->3,3->4,4->1,1->3}],1,\"In\"]",
      "{{1, 2, 3, 4}}",
    ),
    (
      "KCoreComponents[Graph[{1->2,2->3,3->4,4->1,1->3}],1,\"Out\"]",
      "{{1, 2, 3, 4}}",
    ),
    (
      "GraphAssortativity[Graph[{1->2,2->3,3->4,4->1,1->3}]]",
      "-(1/Sqrt[6])",
    ),
    ("GraphDensity[Graph[{1->2,2->3,3->4,4->1,1->3}]]", "5/12"),
    (
      "GraphLinkEfficiency[Graph[{1->2,2->3,3->4,4->1,1->3}]]",
      "13/20",
    ),
    (
      "EdgeList[GraphDifference[Graph[{1->2,2->3,3->4,4->1,1->3}],Graph[{1<->2}]]]",
      "{DirectedEdge[1, 2], DirectedEdge[1, 3], DirectedEdge[2, 3], DirectedEdge[3, 4], DirectedEdge[4, 1]}",
    ),
    (
      "EdgeList[GraphDifference[Graph[{1->2,2->3,3->4,4->1,1->3}],Graph[{1->2}]]]",
      "{DirectedEdge[1, 3], DirectedEdge[2, 3], DirectedEdge[3, 4], DirectedEdge[4, 1]}",
    ),
    (
      "EdgeList[GraphIntersection[Graph[{1->2,2->3,3->4,4->1,1->3}],Graph[{1<->2}]]]",
      "{}",
    ),
    (
      "EdgeList[GraphUnion[Graph[{1->2,2->3,3->4,4->1,1->3}],Graph[{1<->2,2->1}]]]",
      "{DirectedEdge[1, 2], DirectedEdge[1, 3], DirectedEdge[2, 1], DirectedEdge[2, 3], DirectedEdge[3, 4], DirectedEdge[4, 1], UndirectedEdge[1, 2]}",
    ),
    ("GraphDensity[Graph[{Labeled[1->2,\"a\"]}]]", "1/2"),
    ("GraphDensity[Graph[{Labeled[1<->2,\"a\"],2<->3}]]", "2/3"),
    (
      "EdgeList[GraphDifference[Graph[{1<->2,2<->3}],Graph[{1->2}]]]",
      "{UndirectedEdge[1, 2], UndirectedEdge[2, 3]}",
    ),
    (
      "EdgeList[GraphDifference[Graph[{1<->2,2<->3}],Graph[{2<->1}]]]",
      "{UndirectedEdge[2, 3]}",
    ),
  ]);
}

#[test]
fn small_argument_edge_cases() {
  check(&[
    ("CountDistinctBy[<|\"a\"->1|>,0]", "1"),
    ("CountDistinctBy[<|\"a\"->1,\"b\"->-1,\"c\"->2|>,Abs]", "2"),
    ("CountDistinctBy[{1,-1,2},Abs]", "2"),
    ("CountDistinctBy[{},f]", "0"),
    ("CountDistinctBy[<||>,f]", "0"),
    ("CountDistinctBy[g[1,2,1],f]", "2"),
    ("CountDistinct[<|\"a\"->1,\"b\"->1|>]", "1"),
    ("Total[-3,{{}}]", "-3"),
    ("Total[x,{5}]", "Total[x, {5}]"),
    ("Total[{1,2},{{}}]", "3"),
    ("StringExtract[{},1]", "{}"),
    ("RegionIntersection[x,x]", "RegionIntersection[x, x]"),
    (
      "MusicTimeSignature[3,3]",
      "MusicTimeSignature[<|\"Numerator\" -> 3, \"Denominator\" -> 3|>]",
    ),
    ("MusicScale[]", "MusicScale[<||>]"),
    ("NSolve[{a,b}]", "{{a -> 0., b -> 0.}}"),
    ("Precedence[Plus]", "310."),
    ("Precedence[f]", "670."),
    ("Precedence[1]", "1000."),
    ("Precedence[\"Plus\"]", "1000."),
    ("BitGet[x,1,2]", "BitGet[x, 1, 2]"),
    ("BitSet[x,1,2]", "BitSet[x, 1, 2]"),
    ("BitGet[x]", "BitGet[x]"),
    ("AbelianGroup[{1}]", "CyclicGroup[1]"),
    ("AbelianGroup[{2,3}]", "AbelianGroup[{2, 3}]"),
    ("AbelianGroup[{x}]", "AbelianGroup[{x}]"),
    ("GroupOrder[AbelianGroup[{}]]", "1"),
    ("CompatibleUnitQ[x->1,{}]", "False"),
    ("CompatibleUnitQ[\"Meters\",{}]", "True"),
    ("CompatibleUnitQ[1,2]", "True"),
    ("CompatibleUnitQ[x,y]", "False"),
    ("CompatibleUnitQ[\"Meters\"]", "True"),
    ("CompatibleUnitQ[x->1,x->1]", "False"),
    ("CompatibleUnitQ[Quantity[1,\"Meters\"],\"Feet\"]", "True"),
    ("CompatibleUnitQ[Quantity[1,\"Meters\"],1]", "False"),
    ("CompatibleUnitQ[1,1]", "True"),
    ("GraphDensity[{1<->2,2<->3}]", "2/3"),
    ("Hyperplane[{1,\"b\"}]", "Hyperplane[{1, \"b\"}, 0]"),
    ("Hyperplane[{1,2}]", "Hyperplane[{1, 2}, 0]"),
    ("Hyperplane[{1,2},3]", "Hyperplane[{1, 2}, 3]"),
    ("Hyperplane[{1,2},{3,4}]", "Hyperplane[{1, 2}, {3, 4}]"),
    ("Hyperplane[x]", "Hyperplane[x]"),
    ("Hyperplane[{}]", "Hyperplane[{}]"),
    ("SymmetricDifference[]", "{}"),
    ("SymmetricDifference[{1,2}]", "{1, 2}"),
    ("SymmetricDifference[{2,1,1}]", "{1, 2}"),
    ("SymmetricDifference[f[1],f[2]]", "f[1, 2]"),
    ("UniqueElements[1/2]", "UniqueElements[1/2]"),
    ("UniqueElements[x]", "UniqueElements[x]"),
    ("UniqueElements[{{1,2},{2,3}}]", "{{1}, {3}}"),
    ("UniqueElements[f[1,2]]", "UniqueElements[f[1, 2]]"),
    ("UniqueElements[3]", "UniqueElements[3]"),
    ("UniqueElements[\"a\"]", "UniqueElements[\"a\"]"),
    ("UniqueElements[2.5]", "UniqueElements[2.5]"),
    ("UniqueElements[I]", "UniqueElements[I]"),
    (
      "NextPrime[<|\"a\"->1|>,-1]",
      "NextPrime[<|\"a\" -> 1|>, -1]",
    ),
    ("NextPrime[<|\"a\"->1|>]", "NextPrime[<|\"a\" -> 1|>]"),
    ("NextPrime[{1,2},-1]", "{-2, -2}"),
    ("NextPrime[10,{1,-1}]", "{11, 7}"),
    ("(x->1);;2", "(x -> 1) ;; 2"),
    ("2;;(x->1)", "2 ;; (x -> 1)"),
    ("Span[a&&b,c||d]", "(a && b) ;; (c || d)"),
    ("Span[f&,1]", "(f & ) ;; 1"),
    ("Lookup[{{a->1},{a->2}},a]", "{1, 2}"),
    ("Lookup[{x,y},a]", "Lookup[{x, y}, a]"),
    ("Lookup[5,a]", "Lookup[5, a]"),
    (
      "ToeplitzMatrix[x->1,{1,2,3}]",
      "ToeplitzMatrix[x -> 1, {1, 2, 3}]",
    ),
    ("ToeplitzMatrix[x->1]", "ToeplitzMatrix[x -> 1]"),
    ("ToeplitzMatrix[x,{1,2}]", "ToeplitzMatrix[x, {1, 2}]"),
    ("ToeplitzMatrix[{1,2},x]", "ToeplitzMatrix[{1, 2}, x]"),
    (
      "HankelMatrix[x->1,{1,2,3}]",
      "HankelMatrix[x -> 1, {1, 2, 3}]",
    ),
    ("MusicScale[<||>]", "MusicScale[<||>]"),
    ("MusicTimeSignature[]", "MusicTimeSignature[<||>]"),
    (
      "MusicTimeSignature[\"4/4\"]",
      "MusicTimeSignature[<|\"Numerator\" -> 4, \"Denominator\" -> 4|>]",
    ),
    (
      "MusicTimeSignature[{3,4}]",
      "MusicTimeSignature[<|\"Numerator\" -> 3, \"Denominator\" -> 4|>]",
    ),
    (
      "MusicTimeSignature[4]",
      "MusicTimeSignature[<|\"Numerator\" -> 4|>]",
    ),
    ("RegionIntersection[x]", "RegionIntersection[x]"),
    ("RegionUnion[x]", "RegionUnion[x]"),
    ("Cases[{1,2},_,{{}}]", "{1, 2}"),
    ("Position[{1,2},_,{{}}]", "{{0}, {1}, {2}, {}}"),
    ("Map[f,{1,2},{{}}]", "{f[1], f[2]}"),
    ("Count[{1,2},_,{{}}]", "2"),
    ("Apply[f,{{1},{2}},{{}}]", "f[{1}, {2}]"),
    ("Total[{1,2},{{},{}}]", "3"),
    ("ToeplitzMatrix[x]", "ToeplitzMatrix[x]"),
    (
      "ToeplitzMatrix[5]",
      "{{1, 2, 3, 4, 5}, {2, 1, 2, 3, 4}, {3, 2, 1, 2, 3}, {4, 3, 2, 1, 2}, {5, 4, 3, 2, 1}}",
    ),
    (
      "ToeplitzMatrix[\"a\",{1,2}]",
      "ToeplitzMatrix[\"a\", {1, 2}]",
    ),
    ("ToeplitzMatrix[f[1],{1,2}]", "ToeplitzMatrix[f[1], {1, 2}]"),
    ("HankelMatrix[x]", "HankelMatrix[x]"),
    ("HankelMatrix[{1,2},x]", "HankelMatrix[{1, 2}, x]"),
    ("OwnValues[\"Plus\"]", "{}"),
    ("Lookup[\"x\",a]", "Lookup[\"x\", a]"),
    ("Lookup[{\"x\"},a]", "Lookup[{\"x\"}, a]"),
    ("Lookup[{x,1},a]", "Lookup[{x, 1}, a]"),
    ("UniqueElements[{{1}}]", "{{1}}"),
    ("UniqueElements[{}]", "{}"),
    ("UniqueElements[\"abc\",f]", "UniqueElements[\"abc\", f]"),
    ("CompatibleUnitQ[1,\"Meters\"]", "False"),
    ("CompatibleUnitQ[x,x]", "False"),
    ("CompatibleUnitQ[f[1],f[1]]", "False"),
    ("CompatibleUnitQ[f[1]]", "False"),
    ("CompatibleUnitQ[x->1]", "False"),
    ("CompatibleUnitQ[{}]", "True"),
    ("CompatibleUnitQ[]", "True"),
    ("CompatibleUnitQ[{x}]", "False"),
    ("CompatibleUnitQ[\"Meters\",x]", "False"),
    ("CompatibleUnitQ[2.5]", "True"),
    ("CompatibleUnitQ[a+b,a+b]", "False"),
    ("CompatibleUnitQ[\"Meters\"^2,\"Feet\"^2]", "True"),
    ("AbelianGroup[{1,1}]", "AbelianGroup[{1, 1}]"),
    ("AbelianGroup[{2}]", "CyclicGroup[2]"),
    ("AbelianGroup[{2,1}]", "AbelianGroup[{2, 1}]"),
    ("AbelianGroup[{0}]", "CyclicGroup[0]"),
    ("AbelianGroup[2]", "AbelianGroup[2]"),
    ("AbelianGroup[{1,2,1}]", "AbelianGroup[{1, 2, 1}]"),
    ("Total[5]", "5"),
    ("Total[5,1]", "5"),
    (
      "MusicTimeSignature[3,8]",
      "MusicTimeSignature[<|\"Numerator\" -> 3, \"Denominator\" -> 8|>]",
    ),
    (
      "MusicTimeSignature[\"3/8\"]",
      "MusicTimeSignature[<|\"Numerator\" -> 3, \"Denominator\" -> 8|>]",
    ),
    ("MusicTimeSignature[{3}]", "MusicTimeSignature[{3}]"),
    ("MusicTimeSignature[{}]", "MusicTimeSignature[<||>]"),
    (
      "MusicTimeSignature[{1,2,3},4]",
      "MusicTimeSignature[{1, 2, 3}, 4]",
    ),
    ("MusicTimeSignature[1/2,4]", "MusicTimeSignature[1/2, 4]"),
    ("MusicTimeSignature[3,1/2]", "MusicTimeSignature[3, 1/2]"),
    ("MusicTimeSignature[3/4]", "MusicTimeSignature[3/4]"),
    (
      "MusicTimeSignature[{3,2},4]",
      "MusicTimeSignature[{3, 2}, 4]",
    ),
    (
      "MusicTimeSignature[<|\"Numerator\"->3|>]",
      "MusicTimeSignature[<|\"Numerator\" -> 3|>]",
    ),
    ("Hyperplane[{1,2}]//RegionQ", "True"),
    ("Hyperplane[{x,y}]", "Hyperplane[{x, y}, 0]"),
    ("Hyperplane[{0,0}]", "Hyperplane[{0, 0}]"),
    ("HalfSpace[{1,2}]", "HalfSpace[{1, 2}, 0]"),
    ("HalfPlane[{1,2}]", "HalfPlane[{1, 2}]"),
    ("StringExtract[{},2]", "{}"),
  ]);
}

#[test]
fn messages_for_small_argument_errors() {
  check_messages(&[
    (
      "VertexEccentricity[{1<->2,2<->3,3<->1}]",
      "VertexEccentricity::argr: VertexEccentricity called with 1 argument; 2 arguments are expected.",
    ),
    (
      "VertexEccentricity[{1->2,2->3}]",
      "VertexEccentricity::argr: VertexEccentricity called with 1 argument; 2 arguments are expected.",
    ),
    (
      "VertexIndex[{1<->2,2<->3,3<->1}]",
      "VertexIndex::argr: VertexIndex called with 1 argument; 2 arguments are expected.",
    ),
    (
      "VertexIndex[{1->2,2->3}]",
      "VertexIndex::argr: VertexIndex called with 1 argument; 2 arguments are expected.",
    ),
    (
      "VertexReplace[{1<->2,2<->3,3<->1}]",
      "VertexReplace::argmu: VertexReplace called with 1 argument; 2 or more arguments are expected.",
    ),
    (
      "VertexReplace[{1->2,2->3}]",
      "VertexReplace::argmu: VertexReplace called with 1 argument; 2 or more arguments are expected.",
    ),
    (
      "FindClique[{x,y}]",
      "FindClique::graph: A graph object is expected at position 1 in FindClique[{x, y}].",
    ),
    (
      "DirectedGraph[{{0,1},{1,0}}]",
      "DirectedGraph::graph: A graph object is expected at position 1 in DirectedGraph[{{0, 1}, {1, 0}}].",
    ),
    (
      "UndirectedGraph[{{0,1},{1,0}}]",
      "UndirectedGraph::graph: A graph object is expected at position 1 in UndirectedGraph[{{0, 1}, {1, 0}}].",
    ),
    (
      "EdgeList[{{1,2},{3,4},{5,6,7}}]",
      "EdgeList::graph: A graph object is expected at position 1 in EdgeList[{{1, 2}, {3, 4}, {5, 6, 7}}].",
    ),
    (
      "VertexCount[{{a,b}}]",
      "VertexCount::graph: A graph object is expected at position 1 in VertexCount[{{a, b}}].",
    ),
    (
      "VertexCount[{1,2}]",
      "VertexCount::graph: A graph object is expected at position 1 in VertexCount[{1, 2}].",
    ),
    (
      "GraphDensity[{x,y}]",
      "GraphDensity::graph: A graph object is expected at position 1 in GraphDensity[{x, y}].",
    ),
    (
      "GraphDensity[{1->2,x}]",
      "GraphDensity::graph: A graph object is expected at position 1 in GraphDensity[{1 -> 2, x}].",
    ),
    (
      "CountDistinctBy[5,f]",
      "CountDistinctBy::normal: Nonatomic expression expected at position 1 in CountDistinctBy[5, f].",
    ),
    (
      "CountDistinct[5]",
      "CountDistinct::normal: Nonatomic expression expected at position 1 in CountDistinct[5].",
    ),
    (
      "Total[3,\"a\"]",
      "Total::level: Level specification a is not of the form n, {n} or {m, n}.",
    ),
    (
      "StringExtract[{},{{1,2},{3,4}}]",
      "StringExtract::patt: {{1, 2}, {3, 4}} is not a valid extraction specification.",
    ),
    (
      "StringExtract[{},x]",
      "StringExtract::patt: x is not a valid extraction specification.",
    ),
    (
      "RegionIntersection[x->1,x->1]",
      "RegionIntersection::reg: x -> 1 is not a correctly specified region.",
    ),
    (
      "RegionIntersection[1,2]",
      "RegionIntersection::reg: 1 is not a correctly specified region.",
    ),
    (
      "RegionUnion[x->1,x->1]",
      "RegionUnion::reg: x -> 1 is not a correctly specified region.",
    ),
    (
      "RegionUnion[1,2]",
      "RegionUnion::reg: 1 is not a correctly specified region.",
    ),
    (
      "MusicTimeSignature[-3,3]",
      "MusicTimeSignature::pvinv2: -3 is not a valid value for the \"Numerator\" property.",
    ),
    (
      "MusicTimeSignature[3,-4]",
      "MusicTimeSignature::pvinv2: -4 is not a valid value for the \"Denominator\" property.",
    ),
    (
      "Solve[{{}},\"abc\"]",
      "Solve::ivar: abc is not a valid variable.",
    ),
    (
      "OwnValues[\"abc\",Infinity]",
      "OwnValues::sym: Argument abc at position 1 is expected to be a symbol or the name of an existing symbol.",
    ),
    (
      "OwnValues[\"abc\"]",
      "OwnValues::sym: Argument abc at position 1 is expected to be a symbol or the name of an existing symbol.",
    ),
    (
      "DownValues[\"abc\",1]",
      "DownValues::sym: Argument abc at position 1 is expected to be a symbol or the name of an existing symbol.",
    ),
    (
      "OwnValues[x,1]",
      "OwnValues::nonopt: Options expected (instead of 1) beyond position 1 in OwnValues[x, 1]. An option must be a rule or a list of rules.",
    ),
    (
      "OwnValues[1,2]",
      "OwnValues::sym: Argument 1 at position 1 is expected to be a symbol or the name of an existing symbol.",
    ),
    (
      "GraphDensity[{1,2}]",
      "GraphDensity::graph: A graph object is expected at position 1 in GraphDensity[{1, 2}].",
    ),
    (
      "SymmetricDifference[x]",
      "SymmetricDifference::notnorm: Argument x must be a nonatomic expression.",
    ),
    (
      "UniqueElements[{1,2}]",
      "UniqueElements::notnorm: Argument 1 must be a nonatomic expression.",
    ),
    (
      "TsallisQGaussianDistribution[]",
      "TsallisQGaussianDistribution::argrx: TsallisQGaussianDistribution called with 0 arguments; 3 arguments are expected.",
    ),
    (
      "TsallisQGaussianDistribution[1,2]",
      "TsallisQGaussianDistribution::argrx: TsallisQGaussianDistribution called with 2 arguments; 3 arguments are expected.",
    ),
    (
      "Lookup[{1,\"b\"},0]",
      "Lookup::invrl: The argument {1, b} is not a valid Association or a list of rules.",
    ),
    (
      "NumericalSort[\"abc\"]",
      "NumericalSort::normal: Nonatomic expression expected at position 1 in NumericalSort[abc].",
    ),
    (
      "NumericalSort[5]",
      "NumericalSort::normal: Nonatomic expression expected at position 1 in NumericalSort[5].",
    ),
    (
      "MusicTimeSignature[\"-4/4\"]",
      "MusicTimeSignature::args: MusicTimeSignature called with invalid parameters.",
    ),
    (
      "MusicTimeSignature[{-3,4}]",
      "MusicTimeSignature::pvinv2: {-3, 4} is not a valid value for the \"Numerator\" property.",
    ),
    (
      "MusicTimeSignature[2.5,4]",
      "MusicTimeSignature::pvinv2: 2.5 is not a valid value for the \"Numerator\" property.",
    ),
    (
      "RegionIntersection[]",
      "RegionIntersection::argm: RegionIntersection called with 0 arguments; 1 or more arguments are expected.",
    ),
    (
      "RegionUnion[]",
      "RegionUnion::argm: RegionUnion called with 0 arguments; 1 or more arguments are expected.",
    ),
    (
      "RegionUnion[1]",
      "RegionUnion::reg: 1 is not a correctly specified region.",
    ),
    (
      "Level[{1,2},{{}}]",
      "Level::level: Level specification {{}} is not of the form n, {n} or {m, n}.",
    ),
    (
      "ToeplitzMatrix[{}]",
      "ToeplitzMatrix::vector: Argument {} at position 1 is not a nonempty vector.",
    ),
    (
      "ToeplitzMatrix[{},{1}]",
      "ToeplitzMatrix::vector: Argument {} at position 1 is not a nonempty vector.",
    ),
    (
      "PrimeNu[4,1]",
      "PrimeNu::nonopt: Options expected (instead of 1) beyond position 2 in PrimeNu[4, 1]. An option must be a rule or a list of rules.",
    ),
    (
      "PrimeOmega[4,1,2]",
      "PrimeOmega::argt: PrimeOmega called with 3 arguments; 1 or 2 arguments are expected.",
    ),
    (
      "PrimePowerQ[4,1]",
      "PrimePowerQ::nonopt: Options expected (instead of 1) beyond position 1 in PrimePowerQ. An option must be a rule or a list of rules.",
    ),
    (
      "LiouvilleLambda[4,1]",
      "LiouvilleLambda::nonopt: Options expected (instead of 1) beyond position 2 in LiouvilleLambda[4, 1]. An option must be a rule or a list of rules.",
    ),
    (
      "MoebiusMu[4,1]",
      "MoebiusMu::argx: MoebiusMu called with 2 arguments; 1 argument is expected.",
    ),
    (
      "EulerPhi[4,1]",
      "EulerPhi::argx: EulerPhi called with 2 arguments; 1 argument is expected.",
    ),
    (
      "SubValues[\"abc\"]",
      "SubValues::sym: Argument abc at position 1 is expected to be a symbol or the name of an existing symbol.",
    ),
    (
      "UpValues[\"abc\"]",
      "UpValues::sym: Argument abc at position 1 is expected to be a symbol or the name of an existing symbol.",
    ),
    (
      "UpValues[1]",
      "UpValues::sym: Argument 1 at position 1 is expected to be a symbol or the name of an existing symbol.",
    ),
    (
      "OwnValues[1]",
      "OwnValues::sym: Argument 1 at position 1 is expected to be a symbol or the name of an existing symbol.",
    ),
    (
      "OwnValues[f[x]]",
      "OwnValues::sym: Argument f[x] at position 1 is expected to be a symbol or the name of an existing symbol.",
    ),
    (
      "DownValues[f[x]]",
      "DownValues::sym: Argument f[x] at position 1 is expected to be a symbol or the name of an existing symbol.",
    ),
    (
      "Lookup[{1,2},{a,b}]",
      "Lookup::invrl: The argument {1, 2} is not a valid Association or a list of rules.",
    ),
    (
      "UniqueElements[{{1,2},x}]",
      "UniqueElements::notnorm: Argument x must be a nonatomic expression.",
    ),
    (
      "UniqueElements[{x}]",
      "UniqueElements::notnorm: Argument x must be a nonatomic expression.",
    ),
    (
      "TriangularDistribution[1,2,3]",
      "TriangularDistribution::argt: TriangularDistribution called with 3 arguments; 1 or 2 arguments are expected.",
    ),
    (
      "TriangularDistribution[1,2,3,4]",
      "TriangularDistribution::argt: TriangularDistribution called with 4 arguments; 1 or 2 arguments are expected.",
    ),
    (
      "BetaDistribution[1]",
      "BetaDistribution::argr: BetaDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "TsallisQGaussianDistribution[1,2,3,4]",
      "TsallisQGaussianDistribution::argrx: TsallisQGaussianDistribution called with 4 arguments; 3 arguments are expected.",
    ),
    (
      "JohnsonDistribution[1]",
      "JohnsonDistribution::argtu: JohnsonDistribution called with 1 argument; 3 or 5 arguments are expected.",
    ),
    (
      "JohnsonDistribution[]",
      "JohnsonDistribution::argt: JohnsonDistribution called with 0 arguments; 3 or 5 arguments are expected.",
    ),
    (
      "JohnsonDistribution[1,2,3,4]",
      "JohnsonDistribution::argt: JohnsonDistribution called with 4 arguments; 3 or 5 arguments are expected.",
    ),
    (
      "Total[\"a\",2]",
      "Total::normal: Nonatomic expression expected at position 1 in Total[a, 2].",
    ),
    (
      "Total[5,2,3]",
      "Total::nonopt: Options expected (instead of 3) beyond position 2 in Total[5, 2, 3]. An option must be a rule or a list of rules.",
    ),
    (
      "MusicTimeSignature[\"foo\"]",
      "MusicTimeSignature::args: MusicTimeSignature called with invalid parameters.",
    ),
    (
      "MusicTimeSignature[x]",
      "MusicTimeSignature::pvinv2: x is not a valid value for the \"Numerator\" property.",
    ),
    (
      "MusicScale[\"Minor\",\"C4\"]",
      "MusicScale::passc: C4 is not a valid property association.",
    ),
    (
      "StringExtract[\"a\",2.5]",
      "StringExtract::patt: 2.5 is not a valid extraction specification.",
    ),
    (
      "StringExtract[x,y]",
      "StringExtract::strse: A string or list of strings is expected at position 1 in StringExtract[x, y].",
    ),
    (
      "StringExtract[{},2->3]",
      "StringExtract::patt: 2 -> 3 is not a valid extraction specification.",
    ),
    (
      "StringExtract[{1},2]",
      "StringExtract::strse: A string or list of strings is expected at position 1 in StringExtract[{1}, 2].",
    ),
  ]);
}

#[test]
fn span_operands_are_bracketed() {
  check(&[
    ("Span[a && b, c || d]", "(a && b) ;; (c || d)"),
    ("Span[x -> 1, 2]", "(x -> 1) ;; 2"),
    ("Span[a + b, -c, a == b]", "a + b ;; -c ;; (a == b)"),
    ("Hold[l[[(x -> 1) ;; 2]]]", "Hold[l[[(x -> 1) ;; 2]]]"),
  ]);
}

#[test]
fn lookup_in_a_list_that_is_no_table() {
  check(&[
    ("Quiet[Lookup[{<|p -> 1|>, 2}, p] === Hold[1]]", "False"),
    ("Lookup[{x, y}, p]", "Lookup[{x, y}, p]"),
    ("Lookup[{<|p -> 1|>, {p -> 2}}, p]", "{1, 2}"),
  ]);
  check_messages(&[(
    "Lookup[{q -> 1, 2}, q]",
    "Lookup::invrl: The argument {q -> 1, 2} is not a valid Association \
     or a list of rules.",
  )]);
}

#[test]
fn distribution_defaults_and_boxes() {
  check(&[
    (
      "PDF[UniformSumDistribution[2],x]",
      "Piecewise[{{0, x < 0}, {x, Inequality[0, LessEqual, x, Less, 1]}, {2 - x, 1 <= x <= 2}}, 0]",
    ),
    ("Mean[UniformSumDistribution[3]]", "3/2"),
    (
      "UniformSumDistribution[x]",
      "UniformSumDistribution[x, {0, 1}]",
    ),
    (
      "UniformSumDistribution[\"a\"]",
      "UniformSumDistribution[\"a\", {0, 1}]",
    ),
    (
      "UniformSumDistribution[2,{1,3}]",
      "UniformSumDistribution[2, {1, 3}]",
    ),
    (
      "UniformDistribution[3]",
      "UniformDistribution[{{0, 1}, {0, 1}, {0, 1}}]",
    ),
    ("UniformDistribution[0]", "UniformDistribution[0]"),
    ("UniformDistribution[x]", "UniformDistribution[x]"),
    ("UniformDistribution[-1]", "UniformDistribution[-1]"),
    ("UniformDistribution[1]", "UniformDistribution[{{0, 1}}]"),
    ("Mean[UniformDistribution[2]]", "{1/2, 1/2}"),
    (
      "SkewNormalDistribution[1]",
      "SkewNormalDistribution[0, 1, 1]",
    ),
    ("Mean[SkewNormalDistribution[1]]", "1/Sqrt[Pi]"),
    ("TriangularDistribution[]", "TriangularDistribution[{0, 1}]"),
    ("Mean[TriangularDistribution[]]", "1/2"),
    (
      "PDF[TriangularDistribution[],x]",
      "Piecewise[{{4*x, 0 <= x <= 1/2}, {4*(1 - x), Inequality[1/2, Less, x, LessEqual, 1]}}, 0]",
    ),
    (
      "TriangularDistribution[{1,2}]",
      "TriangularDistribution[{1, 2}]",
    ),
    ("Mean[TsallisQGaussianDistribution[1/2]]", "0"),
    ("FindMinimum[x^2,{x,0,1}]", "{0., {x -> 0.}}"),
    ("FindMinimum[(x-3)^2,{x,0,1}]", "{0., {x -> 3.}}"),
    ("AllSameBy[5,p]", "AllSameBy[5, p]"),
    ("AllSameBy[x,p]", "AllSameBy[x, p]"),
    ("AllSameBy[2.5,p]", "AllSameBy[2.5, p]"),
    ("AllSameBy[1+I,p]", "True"),
    ("AllTrue[1+I,p]", "True"),
    ("AnyTrue[a-b,p]", "p[a] || p[-b]"),
    ("AnyTrue[Infinity,p]", "p[1]"),
    ("AllSameBy[1/3,OddQ]", "True"),
    ("Mean[UniformDistribution[{{0,1},{2,5}}]]", "{1/2, 7/2}"),
    (
      "Variance[UniformDistribution[{{0,1},{2,5}}]]",
      "{1/12, 3/4}",
    ),
    (
      "StandardDeviation[UniformDistribution[{{0,1},{2,5}}]]",
      "{1/(2*Sqrt[3]), Sqrt[3]/2}",
    ),
    (
      "Covariance[UniformDistribution[{{0,1},{2,5}}]]",
      "{{1/12, 0}, {0, 3/4}}",
    ),
    (
      "Correlation[UniformDistribution[{{0,1},{2,5}}]]",
      "{{1, 0}, {0, 1}}",
    ),
    (
      "PDF[UniformDistribution[{{0,1},{2,5}}],{x,y}]",
      "Piecewise[{{1/3, x >= 0 && -2 + y >= 0 && 1 - x >= 0 && 5 - y >= 0}}, 0]",
    ),
    (
      "CDF[UniformDistribution[{{0,1},{2,5}}],{x,y}]",
      "Piecewise[{{(Min[1, x]*(-2 + Min[5, y]))/3, x >= 0 && -2 + y >= 0}}, 0]",
    ),
    ("PDF[UniformDistribution[{{0,1},{2,5}}],{1/2,3}]", "1/3"),
    (
      "PDF[UniformDistribution[2],{x,y}]",
      "Piecewise[{{1, x >= 0 && y >= 0 && 1 - x >= 0 && 1 - y >= 0}}, 0]",
    ),
    (
      "Median[UniformDistribution[{{0,1},{2,5}}]]",
      "Median[UniformDistribution[{{0, 1}, {2, 5}}]]",
    ),
    ("Skewness[UniformDistribution[{{0,1},{2,5}}]]", "{0, 0}"),
    ("Kurtosis[UniformDistribution[{{0,1},{2,5}}]]", "{9/5, 9/5}"),
    ("Moment[UniformDistribution[{{0,1},{2,5}}],{1,1}]", "7/4"),
    ("Mean[UniformDistribution[1]]", "{1/2}"),
    ("Variance[UniformSumDistribution[3]]", "1/4"),
    (
      "PDF[UniformSumDistribution[3],x]",
      "Piecewise[{{0, x < 0}, {x^2/2, Inequality[0, LessEqual, x, Less, 1]}, {(-3*(-1 + x)^2 + x^2)/2, Inequality[1, LessEqual, x, Less, 2]}, {(3 - x)^2/2, 2 <= x <= 3}}, 0]",
    ),
    (
      "CDF[UniformSumDistribution[2],x]",
      "Piecewise[{{0, x < 0}, {x^2/2, Inequality[0, LessEqual, x, Less, 1]}, {1 - (2 - x)^2/2, 1 <= x <= 2}}, 1]",
    ),
    ("Mean[UniformSumDistribution[3,{1,3}]]", "6"),
    ("Variance[UniformSumDistribution[3,{a,b}]]", "(-a + b)^2/4"),
    ("PDF[UniformSumDistribution[3],1/2]", "1/8"),
    (
      "Mean[ProductDistribution[UniformDistribution[{0,1}],UniformDistribution[{2,5}]]]",
      "{1/2, 7/2}",
    ),
    (
      "Covariance[ProductDistribution[NormalDistribution[0,s],ExponentialDistribution[3]]]",
      "{{s^2, 0}, {0, 1/9}}",
    ),
    (
      "Correlation[ProductDistribution[NormalDistribution[0,1],ExponentialDistribution[3]]]",
      "{{1, 0}, {0, 1}}",
    ),
    (
      "Moment[ProductDistribution[NormalDistribution[0,1],ExponentialDistribution[3]],{2,1}]",
      "1/3",
    ),
    (
      "Median[ProductDistribution[NormalDistribution[0,1],ExponentialDistribution[3]]]",
      "Median[ProductDistribution[NormalDistribution[0, 1], ExponentialDistribution[3]]]",
    ),
    (
      "PDF[UniformDistribution[{{a,b},{c,d}}],{x,y}]",
      "Piecewise[{{1/((-a + b)*(-c + d)), -a + x >= 0 && -c + y >= 0 && b - x >= 0 && d - y >= 0}}, 0]",
    ),
    (
      "PDF[UniformDistribution[{{0,1},{2,5}}],x]",
      "PDF[UniformDistribution[{{0, 1}, {2, 5}}], x]",
    ),
    ("PDF[UniformDistribution[{{0,1},{2,5}}],{3,3}]", "0"),
    ("CDF[UniformDistribution[{{0,1},{2,5}}],{1/2,3}]", "1/6"),
  ]);
}

#[test]
fn quantifiers_and_constant_objectives() {
  check(&[
    ("NoneTrue[x->1,p]", "Nor[p[x], p[1]]"),
    ("NoneTrue[g[1,2],p]", "Nor[p[1], p[2]]"),
    ("NoneTrue[x+y,p]", "Nor[p[x], p[y]]"),
    ("NoneTrue[5,p]", "True"),
    ("NoneTrue[x,p]", "True"),
    ("NoneTrue[\"a\",p]", "True"),
    ("NoneTrue[<|1->u,2->v|>,p]", "Nor[p[u], p[v]]"),
    ("NoneTrue[{},p]", "True"),
    ("NoneTrue[x->1,EvenQ]", "True"),
    ("NoneTrue[g[2,4],EvenQ]", "False"),
    ("NoneTrue[{{2,3},{4}},EvenQ,2]", "False"),
    ("NoneTrue[g[2,h[4]],EvenQ,2]", "False"),
    ("NoneTrue[1/2,p]", "True"),
    ("NoneTrue[2x,p]", "Nor[p[2], p[x]]"),
    ("NoneTrue[x^2,p]", "Nor[p[x], p[2]]"),
    ("AnyTrue[x->1,p]", "p[x] || p[1]"),
    ("AnyTrue[g[1,2],p]", "p[1] || p[2]"),
    ("AnyTrue[x+y,p]", "p[x] || p[y]"),
    ("AnyTrue[5,p]", "False"),
    ("AnyTrue[x,p]", "False"),
    ("AnyTrue[\"a\",p]", "False"),
    ("AnyTrue[<|1->u,2->v|>,p]", "p[u] || p[v]"),
    ("AnyTrue[{},p]", "False"),
    ("AnyTrue[x->1,EvenQ]", "False"),
    ("AnyTrue[g[2,4],EvenQ]", "True"),
    ("AnyTrue[{{2,3},{4}},EvenQ,2]", "True"),
    ("AnyTrue[g[2,h[4]],EvenQ,2]", "True"),
    ("AnyTrue[1/2,p]", "False"),
    ("AnyTrue[2x,p]", "p[2] || p[x]"),
    ("AnyTrue[x^2,p]", "p[x] || p[2]"),
    ("AllTrue[x->1,p]", "p[x] && p[1]"),
    ("AllTrue[g[1,2],p]", "p[1] && p[2]"),
    ("AllTrue[x+y,p]", "p[x] && p[y]"),
    ("AllTrue[5,p]", "True"),
    ("AllTrue[x,p]", "True"),
    ("AllTrue[\"a\",p]", "True"),
    ("AllTrue[<|1->u,2->v|>,p]", "p[u] && p[v]"),
    ("AllTrue[{},p]", "True"),
    ("AllTrue[x->1,EvenQ]", "False"),
    ("AllTrue[g[2,4],EvenQ]", "True"),
    ("AllTrue[{{2,3},{4}},EvenQ,2]", "False"),
    ("AllTrue[g[2,h[4]],EvenQ,2]", "True"),
    ("AllTrue[1/2,p]", "True"),
    ("AllTrue[2x,p]", "p[2] && p[x]"),
    ("AllTrue[x^2,p]", "p[x] && p[2]"),
    ("AllSameBy[x->1,p]", "False"),
    ("AllSameBy[g[1,2],p]", "False"),
    ("AllSameBy[x+y,p]", "False"),
    ("AllSameBy[\"a\",p]", "AllSameBy[\"a\", p]"),
    ("AllSameBy[<|1->u,2->v|>,p]", "False"),
    ("AllSameBy[{},p]", "True"),
    ("AllSameBy[x->1,EvenQ]", "True"),
    ("AllSameBy[g[2,4],EvenQ]", "True"),
    ("AllSameBy[1/2,p]", "False"),
    ("AllSameBy[2x,p]", "False"),
    ("AllSameBy[x^2,p]", "False"),
    ("FindMaximum[{3,x>0},x]", "{3., {x -> 0.}}"),
    ("FindMinimum[{3,x>0},x]", "{3., {x -> 0.}}"),
    ("FindMinValue[{3,x>0},x]", "3."),
    ("FindMaxValue[{3,x>0},x]", "3."),
    ("FindArgMin[{3,x>0},x]", "{0.}"),
    ("FindArgMax[{3,x>0},x]", "{0.}"),
    ("StirlingS2[-1,a]", "StirlingS2[-1, a]"),
    ("StirlingS1[-1,a]", "StirlingS1[-1, a]"),
    ("StirlingS2[a,-1]", "StirlingS2[a, -1]"),
    ("StirlingS1[a,-1]", "StirlingS1[a, -1]"),
    ("StirlingS2[a,b]", "StirlingS2[a, b]"),
    ("StirlingS1[a,b]", "StirlingS1[a, b]"),
    ("StirlingS2[a,2]", "StirlingS2[a, 2]"),
    ("StirlingS1[a,2]", "StirlingS1[a, 2]"),
    ("StirlingS2[x,x]", "StirlingS2[x, x]"),
    ("StirlingS1[x,x]", "StirlingS1[x, x]"),
    ("NormalDistribution[]", "NormalDistribution[0, 1]"),
    ("NormalDistribution[2,3]", "NormalDistribution[2, 3]"),
    ("BinomialDistribution[2,3]", "BinomialDistribution[2, 3]"),
    ("UniformDistribution[]", "UniformDistribution[{0, 1}]"),
    (
      "UniformDistribution[2]",
      "UniformDistribution[{{0, 1}, {0, 1}}]",
    ),
    ("ExponentialDistribution[2]", "ExponentialDistribution[2]"),
    (
      "TransformedDistribution[2,3]",
      "TransformedDistribution[2, 3]",
    ),
    ("PoissonDistribution[2]", "PoissonDistribution[2]"),
    (
      "ProbabilityDistribution[2,3]",
      "ProbabilityDistribution[2, 3]",
    ),
    ("GammaDistribution[2,3]", "GammaDistribution[2, 3]"),
    ("StudentTDistribution[2]", "StudentTDistribution[2]"),
    ("StudentTDistribution[2,3]", "StudentTDistribution[2, 3]"),
    (
      "MultinormalDistribution[2,3]",
      "MultinormalDistribution[2, 3]",
    ),
    ("BinormalDistribution[2]", "BinormalDistribution[2]"),
    ("BinormalDistribution[2,3]", "BinormalDistribution[2, 3]"),
    ("BetaDistribution[2,3]", "BetaDistribution[2, 3]"),
    ("LogNormalDistribution[2,3]", "LogNormalDistribution[2, 3]"),
    ("ChiSquareDistribution[2]", "ChiSquareDistribution[2]"),
    ("ParetoDistribution[2,3]", "ParetoDistribution[2, 3]"),
    ("BernoulliDistribution[2]", "BernoulliDistribution[2]"),
    ("WeibullDistribution[2,3]", "WeibullDistribution[2, 3]"),
    ("MixtureDistribution[2,3]", "MixtureDistribution[2, 3]"),
    (
      "HypoexponentialDistribution[2]",
      "HypoexponentialDistribution[2]",
    ),
    ("GeometricDistribution[2]", "GeometricDistribution[2]"),
    (
      "ParameterMixtureDistribution[2,3]",
      "ParameterMixtureDistribution[2, 3]",
    ),
    ("CauchyDistribution[]", "CauchyDistribution[0, 1]"),
    ("CauchyDistribution[2,3]", "CauchyDistribution[2, 3]"),
    ("TruncatedDistribution[2,3]", "TruncatedDistribution[2, 3]"),
    (
      "DiscreteUniformDistribution[2]",
      "DiscreteUniformDistribution[2]",
    ),
    ("ProductDistribution[2]", "ProductDistribution[2]"),
    ("ProductDistribution[2,3]", "ProductDistribution[2, 3]"),
    ("DirichletDistribution[2]", "DirichletDistribution[2]"),
    (
      "BernoulliGraphDistribution[2,3]",
      "BernoulliGraphDistribution[2, 3]",
    ),
    ("FRatioDistribution[2,3]", "FRatioDistribution[2, 3]"),
    ("LaplaceDistribution[]", "LaplaceDistribution[0, 1]"),
    ("LaplaceDistribution[2,3]", "LaplaceDistribution[2, 3]"),
    ("RayleighDistribution[2]", "RayleighDistribution[2]"),
    (
      "MultinomialDistribution[2,3]",
      "MultinomialDistribution[2, 3]",
    ),
    (
      "NegativeBinomialDistribution[2,3]",
      "NegativeBinomialDistribution[2, 3]",
    ),
    ("OrderDistribution[2,3]", "OrderDistribution[2, 3]"),
    ("DegreeGraphDistribution[2]", "DegreeGraphDistribution[2]"),
    (
      "DegreeGraphDistribution[2,3]",
      "DegreeGraphDistribution[2, 3]",
    ),
    (
      "NoncentralStudentTDistribution[2,3]",
      "NoncentralStudentTDistribution[2, 3]",
    ),
    ("ErlangDistribution[2,3]", "ErlangDistribution[2, 3]"),
    (
      "SkewNormalDistribution[2]",
      "SkewNormalDistribution[0, 1, 2]",
    ),
    ("GumbelDistribution[]", "GumbelDistribution[0, 1]"),
    ("GumbelDistribution[2,3]", "GumbelDistribution[2, 3]"),
    ("ZipfDistribution[2]", "ZipfDistribution[2]"),
    ("ZipfDistribution[2,3]", "ZipfDistribution[2, 3]"),
    (
      "MultivariateTDistribution[2,3]",
      "MultivariateTDistribution[2, 3]",
    ),
    ("BatesDistribution[2]", "BatesDistribution[2]"),
    ("BatesDistribution[2,3]", "BatesDistribution[2, 3]"),
    (
      "ReliabilityDistribution[2,3]",
      "ReliabilityDistribution[2, 3]",
    ),
    ("HalfNormalDistribution[2]", "HalfNormalDistribution[2]"),
    (
      "MatrixPropertyDistribution[]",
      "MatrixPropertyDistribution[]",
    ),
    (
      "MatrixPropertyDistribution[2]",
      "MatrixPropertyDistribution[2]",
    ),
    (
      "MatrixPropertyDistribution[2,3]",
      "MatrixPropertyDistribution[2, 3]",
    ),
    ("ChiDistribution[2]", "ChiDistribution[2]"),
    ("StableDistribution[2]", "StableDistribution[1, 2, 0, 0, 1]"),
    (
      "StableDistribution[2,3]",
      "StableDistribution[1, 2, 3, 0, 1]",
    ),
    ("CensoredDistribution[2,3]", "CensoredDistribution[2, 3]"),
    (
      "InverseGammaDistribution[2,3]",
      "InverseGammaDistribution[2, 3]",
    ),
    ("LogisticDistribution[]", "LogisticDistribution[0, 1]"),
    ("LogisticDistribution[2,3]", "LogisticDistribution[2, 3]"),
    (
      "GraphPropertyDistribution[2,3]",
      "GraphPropertyDistribution[2, 3]",
    ),
    (
      "InverseChiSquareDistribution[2]",
      "InverseChiSquareDistribution[2]",
    ),
    (
      "InverseChiSquareDistribution[2,3]",
      "InverseChiSquareDistribution[2, 3]",
    ),
    (
      "ExtremeValueDistribution[]",
      "ExtremeValueDistribution[0, 1]",
    ),
    (
      "ExtremeValueDistribution[2,3]",
      "ExtremeValueDistribution[2, 3]",
    ),
    ("FrechetDistribution[2,3]", "FrechetDistribution[2, 3]"),
    (
      "InverseGaussianDistribution[2,3]",
      "InverseGaussianDistribution[2, 3]",
    ),
    (
      "WattsStrogatzGraphDistribution[2,3]",
      "WattsStrogatzGraphDistribution[2, 3]",
    ),
    (
      "GompertzMakehamDistribution[2,3]",
      "GompertzMakehamDistribution[2, 3]",
    ),
    (
      "MultivariatePoissonDistribution[2,3]",
      "MultivariatePoissonDistribution[2, 3]",
    ),
    (
      "BarabasiAlbertGraphDistribution[2,3]",
      "BarabasiAlbertGraphDistribution[2, 3]",
    ),
    (
      "MultivariateHypergeometricDistribution[2,3]",
      "MultivariateHypergeometricDistribution[2, 3]",
    ),
    (
      "SpatialGraphDistribution[2,3]",
      "SpatialGraphDistribution[2, 3]",
    ),
    ("ArcSinDistribution[]", "ArcSinDistribution[{0, 1}]"),
    ("ArcSinDistribution[2]", "ArcSinDistribution[2]"),
    (
      "UniformGraphDistribution[2,3]",
      "UniformGraphDistribution[2, 3]",
    ),
    ("StationaryDistribution[2]", "StationaryDistribution[2]"),
    (
      "StationaryDistribution[2,3]",
      "StationaryDistribution[2, 3]",
    ),
    ("SliceDistribution[2,3]", "SliceDistribution[2, 3]"),
    ("RiceDistribution[2,3]", "RiceDistribution[2, 3]"),
    ("PascalDistribution[2,3]", "PascalDistribution[2, 3]"),
    ("FailureDistribution[2,3]", "FailureDistribution[2, 3]"),
    (
      "UniformSumDistribution[2]",
      "UniformSumDistribution[2, {0, 1}]",
    ),
    (
      "UniformSumDistribution[2,3]",
      "UniformSumDistribution[2, 3]",
    ),
    (
      "ExponentialPowerDistribution[2]",
      "ExponentialPowerDistribution[2, 0, 1]",
    ),
    ("BetaPrimeDistribution[2,3]", "BetaPrimeDistribution[2, 3]"),
    (
      "NoncentralChiSquareDistribution[2,3]",
      "NoncentralChiSquareDistribution[2, 3]",
    ),
    ("MinStableDistribution[2,3]", "MinStableDistribution[2, 3]"),
    ("MaxStableDistribution[2,3]", "MaxStableDistribution[2, 3]"),
    ("StandbyDistribution[2,3]", "StandbyDistribution[2, 3]"),
    ("WishartMatrixDistribution[]", "WishartMatrixDistribution[]"),
    (
      "WishartMatrixDistribution[2]",
      "WishartMatrixDistribution[2]",
    ),
    (
      "WishartMatrixDistribution[2,3]",
      "WishartMatrixDistribution[2, 3]",
    ),
    ("MaxwellDistribution[2]", "MaxwellDistribution[2]"),
    ("PERTDistribution[2,3]", "PERTDistribution[2, 3]"),
    (
      "NegativeMultinomialDistribution[2,3]",
      "NegativeMultinomialDistribution[2, 3]",
    ),
    ("PowerDistribution[2,3]", "PowerDistribution[2, 3]"),
    ("CoxianDistribution[2,3]", "CoxianDistribution[2, 3]"),
    (
      "WignerSemicircleDistribution[2]",
      "WignerSemicircleDistribution[2]",
    ),
    (
      "WignerSemicircleDistribution[2,3]",
      "WignerSemicircleDistribution[2, 3]",
    ),
    (
      "PolyaAeppliDistribution[2,3]",
      "PolyaAeppliDistribution[2, 3]",
    ),
    ("NakagamiDistribution[2,3]", "NakagamiDistribution[2, 3]"),
    ("LevyDistribution[2,3]", "LevyDistribution[2, 3]"),
    ("TukeyLambdaDistribution[2]", "TukeyLambdaDistribution[2]"),
    (
      "GaussianUnitaryMatrixDistribution[]",
      "GaussianUnitaryMatrixDistribution[]",
    ),
    (
      "GaussianUnitaryMatrixDistribution[2]",
      "GaussianUnitaryMatrixDistribution[1, 2]",
    ),
    (
      "GaussianUnitaryMatrixDistribution[2,3]",
      "GaussianUnitaryMatrixDistribution[2, 3]",
    ),
    (
      "HotellingTSquareDistribution[2,3]",
      "HotellingTSquareDistribution[2, 3]",
    ),
    ("LogSeriesDistribution[2]", "LogSeriesDistribution[2]"),
    (
      "HyperexponentialDistribution[2,3]",
      "HyperexponentialDistribution[2, 3]",
    ),
    (
      "TsallisQGaussianDistribution[2]",
      "TsallisQGaussianDistribution[0, 1, 2]",
    ),
    ("VonMisesDistribution[2,3]", "VonMisesDistribution[2, 3]"),
    ("DataDistribution[]", "DataDistribution[]"),
    ("DataDistribution[2]", "DataDistribution[2]"),
    ("DataDistribution[2,3]", "DataDistribution[2, 3]"),
    (
      "KumaraswamyDistribution[2,3]",
      "KumaraswamyDistribution[2, 3]",
    ),
    (
      "LogLogisticDistribution[2,3]",
      "LogLogisticDistribution[2, 3]",
    ),
    (
      "CompoundPoissonDistribution[2,3]",
      "CompoundPoissonDistribution[2, 3]",
    ),
    (
      "GaussianOrthogonalMatrixDistribution[]",
      "GaussianOrthogonalMatrixDistribution[]",
    ),
    (
      "GaussianOrthogonalMatrixDistribution[2]",
      "GaussianOrthogonalMatrixDistribution[1, 2]",
    ),
    (
      "GaussianOrthogonalMatrixDistribution[2,3]",
      "GaussianOrthogonalMatrixDistribution[2, 3]",
    ),
    ("HoytDistribution[2,3]", "HoytDistribution[2, 3]"),
    (
      "PoissonConsulDistribution[2,3]",
      "PoissonConsulDistribution[2, 3]",
    ),
    ("SechDistribution[]", "SechDistribution[0, 1]"),
    ("SechDistribution[2,3]", "SechDistribution[2, 3]"),
    (
      "BirnbaumSaundersDistribution[2,3]",
      "BirnbaumSaundersDistribution[2, 3]",
    ),
    (
      "BorelTannerDistribution[2,3]",
      "BorelTannerDistribution[2, 3]",
    ),
    ("SuzukiDistribution[2,3]", "SuzukiDistribution[2, 3]"),
    (
      "BenktanderWeibullDistribution[2,3]",
      "BenktanderWeibullDistribution[2, 3]",
    ),
    ("MoyalDistribution[]", "MoyalDistribution[0, 1]"),
    ("MoyalDistribution[2,3]", "MoyalDistribution[2, 3]"),
    (
      "BenktanderGibratDistribution[2,3]",
      "BenktanderGibratDistribution[2, 3]",
    ),
    ("LandauDistribution[]", "LandauDistribution[0, 1]"),
    ("LandauDistribution[2,3]", "LandauDistribution[2, 3]"),
    ("KDistribution[2,3]", "KDistribution[2, 3]"),
    ("SkellamDistribution[2,3]", "SkellamDistribution[2, 3]"),
    ("LindleyDistribution[2]", "LindleyDistribution[2]"),
    ("WaringYuleDistribution[2]", "WaringYuleDistribution[2]"),
    (
      "WaringYuleDistribution[2,3]",
      "WaringYuleDistribution[2, 3]",
    ),
    ("BenfordDistribution[2]", "BenfordDistribution[2]"),
    (
      "MarchenkoPasturDistribution[2]",
      "MarchenkoPasturDistribution[2, 1]",
    ),
    (
      "MarchenkoPasturDistribution[2,3]",
      "MarchenkoPasturDistribution[2, 3]",
    ),
    ("FisherZDistribution[2,3]", "FisherZDistribution[2, 3]"),
    ("AllSameBy[I,p]", "False"),
    ("AllSameBy[1+I,Sign]", "True"),
    ("AllSameBy[1+2I,p]", "False"),
    ("AllSameBy[2/3,p]", "False"),
    ("AllSameBy[\"abc\",p]", "AllSameBy[\"abc\", p]"),
    ("AllSameBy[f[],p]", "True"),
    (
      "FindMinimum[a,{{x,0,1},{y,2,3}}]",
      "FindMinimum[a, {{x, 0, 1}, {y, 2, 3}}]",
    ),
  ]);
}

#[test]
fn messages_for_distributions_and_searches() {
  check_messages(&[
    (
      "FindMaximum[3,{x,1}]",
      "FindMaximum::fmgz: Encountered a gradient that is effectively zero. The result returned may not be a maximum; it may be a minimum or a saddle point.",
    ),
    (
      "FindMaximum[3,x]",
      "FindMaximum::fmgz: Encountered a gradient that is effectively zero. The result returned may not be a maximum; it may be a minimum or a saddle point.",
    ),
    (
      "FindMinimum[3,{x,1}]",
      "FindMinimum::fmgz: Encountered a gradient that is effectively zero. The result returned may not be a minimum; it may be a maximum or a saddle point.",
    ),
    (
      "FindMinimum[3,x]",
      "FindMinimum::fmgz: Encountered a gradient that is effectively zero. The result returned may not be a minimum; it may be a maximum or a saddle point.",
    ),
    (
      "FindArgMin[3,{x,1}]",
      "FindArgMin::fmgz: Encountered a gradient that is effectively zero. The result returned may not be a minimum; it may be a maximum or a saddle point.",
    ),
    (
      "FindArgMin[3,x]",
      "FindArgMin::fmgz: Encountered a gradient that is effectively zero. The result returned may not be a minimum; it may be a maximum or a saddle point.",
    ),
    (
      "FindArgMax[3,{x,1}]",
      "FindArgMax::fmgz: Encountered a gradient that is effectively zero. The result returned may not be a maximum; it may be a minimum or a saddle point.",
    ),
    (
      "FindArgMax[3,x]",
      "FindArgMax::fmgz: Encountered a gradient that is effectively zero. The result returned may not be a maximum; it may be a minimum or a saddle point.",
    ),
    (
      "StirlingS2[-1,2]",
      "StirlingS2::intnm: Non-negative machine-sized integer expected at position 1 in StirlingS2[-1, 2].",
    ),
    (
      "StirlingS1[-1,2]",
      "StirlingS1::intnm: Non-negative machine-sized integer expected at position 1 in StirlingS1[-1, 2].",
    ),
    (
      "StirlingS2[2,-1]",
      "StirlingS2::intnm: Non-negative machine-sized integer expected at position 2 in StirlingS2[2, -1].",
    ),
    (
      "StirlingS1[2,-1]",
      "StirlingS1::intnm: Non-negative machine-sized integer expected at position 2 in StirlingS1[2, -1].",
    ),
    (
      "NormalDistribution[2]",
      "NormalDistribution::argr: NormalDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "BinomialDistribution[]",
      "BinomialDistribution::argrx: BinomialDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "BinomialDistribution[2]",
      "BinomialDistribution::argr: BinomialDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "UniformDistribution[2,3]",
      "UniformDistribution::argx: UniformDistribution called with 2 arguments; 1 argument is expected.",
    ),
    (
      "ExponentialDistribution[]",
      "ExponentialDistribution::argx: ExponentialDistribution called with 0 arguments; 1 argument is expected.",
    ),
    (
      "ExponentialDistribution[2,3]",
      "ExponentialDistribution::argx: ExponentialDistribution called with 2 arguments; 1 argument is expected.",
    ),
    (
      "TransformedDistribution[]",
      "TransformedDistribution::argrx: TransformedDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "TransformedDistribution[2]",
      "TransformedDistribution::argr: TransformedDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "PoissonDistribution[]",
      "PoissonDistribution::argx: PoissonDistribution called with 0 arguments; 1 argument is expected.",
    ),
    (
      "PoissonDistribution[2,3]",
      "PoissonDistribution::argx: PoissonDistribution called with 2 arguments; 1 argument is expected.",
    ),
    (
      "ProbabilityDistribution[]",
      "ProbabilityDistribution::argm: ProbabilityDistribution called with 0 arguments; 2 or more arguments are expected.",
    ),
    (
      "ProbabilityDistribution[2]",
      "ProbabilityDistribution::argmu: ProbabilityDistribution called with 1 argument; 2 or more arguments are expected.",
    ),
    (
      "GammaDistribution[]",
      "GammaDistribution::argb: GammaDistribution called with 0 arguments; between 2 and 4 arguments are expected.",
    ),
    (
      "GammaDistribution[2]",
      "GammaDistribution::argbu: GammaDistribution called with 1 argument; between 2 and 4 arguments are expected.",
    ),
    (
      "StudentTDistribution[]",
      "StudentTDistribution::argb: StudentTDistribution called with 0 arguments; between 1 and 3 arguments are expected.",
    ),
    (
      "MultinormalDistribution[]",
      "MultinormalDistribution::argrx: MultinormalDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "MultinormalDistribution[2]",
      "MultinormalDistribution::argr: MultinormalDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "BinormalDistribution[]",
      "BinormalDistribution::argb: BinormalDistribution called with 0 arguments; between 1 and 3 arguments are expected.",
    ),
    (
      "BetaDistribution[]",
      "BetaDistribution::argrx: BetaDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "BetaDistribution[2]",
      "BetaDistribution::argr: BetaDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "EstimatedDistribution[]",
      "EstimatedDistribution::argt: EstimatedDistribution called with 0 arguments; 2 or 3 arguments are expected.",
    ),
    (
      "EstimatedDistribution[2]",
      "EstimatedDistribution::argtu: EstimatedDistribution called with 1 argument; 2 or 3 arguments are expected.",
    ),
    (
      "LogNormalDistribution[]",
      "LogNormalDistribution::argrx: LogNormalDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "LogNormalDistribution[2]",
      "LogNormalDistribution::argr: LogNormalDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "EmpiricalDistribution[]",
      "EmpiricalDistribution::argx: EmpiricalDistribution called with 0 arguments; 1 argument is expected.",
    ),
    (
      "EmpiricalDistribution[2,3]",
      "EmpiricalDistribution::argx: EmpiricalDistribution called with 2 arguments; 1 argument is expected.",
    ),
    (
      "ChiSquareDistribution[]",
      "ChiSquareDistribution::argx: ChiSquareDistribution called with 0 arguments; 1 argument is expected.",
    ),
    (
      "ChiSquareDistribution[2,3]",
      "ChiSquareDistribution::argx: ChiSquareDistribution called with 2 arguments; 1 argument is expected.",
    ),
    (
      "SmoothKernelDistribution[]",
      "SmoothKernelDistribution::argb: SmoothKernelDistribution called with 0 arguments; between 1 and 3 arguments are expected.",
    ),
    (
      "ParetoDistribution[]",
      "ParetoDistribution::argb: ParetoDistribution called with 0 arguments; between 2 and 4 arguments are expected.",
    ),
    (
      "ParetoDistribution[2]",
      "ParetoDistribution::argbu: ParetoDistribution called with 1 argument; between 2 and 4 arguments are expected.",
    ),
    (
      "BernoulliDistribution[]",
      "BernoulliDistribution::argx: BernoulliDistribution called with 0 arguments; 1 argument is expected.",
    ),
    (
      "BernoulliDistribution[2,3]",
      "BernoulliDistribution::argx: BernoulliDistribution called with 2 arguments; 1 argument is expected.",
    ),
    (
      "WeibullDistribution[]",
      "WeibullDistribution::argt: WeibullDistribution called with 0 arguments; 2 or 3 arguments are expected.",
    ),
    (
      "WeibullDistribution[2]",
      "WeibullDistribution::argtu: WeibullDistribution called with 1 argument; 2 or 3 arguments are expected.",
    ),
    (
      "MixtureDistribution[]",
      "MixtureDistribution::argm: MixtureDistribution called with 0 arguments; 2 or more arguments are expected.",
    ),
    (
      "MixtureDistribution[2]",
      "MixtureDistribution::argmu: MixtureDistribution called with 1 argument; 2 or more arguments are expected.",
    ),
    (
      "HypoexponentialDistribution[]",
      "HypoexponentialDistribution::argx: HypoexponentialDistribution called with 0 arguments; 1 argument is expected.",
    ),
    (
      "HypoexponentialDistribution[2,3]",
      "HypoexponentialDistribution::argx: HypoexponentialDistribution called with 2 arguments; 1 argument is expected.",
    ),
    (
      "GeometricDistribution[]",
      "GeometricDistribution::argx: GeometricDistribution called with 0 arguments; 1 argument is expected.",
    ),
    (
      "GeometricDistribution[2,3]",
      "GeometricDistribution::argx: GeometricDistribution called with 2 arguments; 1 argument is expected.",
    ),
    (
      "ParameterMixtureDistribution[]",
      "ParameterMixtureDistribution::argrx: ParameterMixtureDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "ParameterMixtureDistribution[2]",
      "ParameterMixtureDistribution::argr: ParameterMixtureDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "CauchyDistribution[2]",
      "CauchyDistribution::argr: CauchyDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "TruncatedDistribution[]",
      "TruncatedDistribution::argm: TruncatedDistribution called with 0 arguments; 2 or more arguments are expected.",
    ),
    (
      "TruncatedDistribution[2]",
      "TruncatedDistribution::argmu: TruncatedDistribution called with 1 argument; 2 or more arguments are expected.",
    ),
    (
      "DiscreteUniformDistribution[]",
      "DiscreteUniformDistribution::argx: DiscreteUniformDistribution called with 0 arguments; 1 argument is expected.",
    ),
    (
      "DiscreteUniformDistribution[2,3]",
      "DiscreteUniformDistribution::argx: DiscreteUniformDistribution called with 2 arguments; 1 argument is expected.",
    ),
    (
      "ProductDistribution[]",
      "ProductDistribution::argm: ProductDistribution called with 0 arguments; 1 or more arguments are expected.",
    ),
    (
      "DirichletDistribution[]",
      "DirichletDistribution::argx: DirichletDistribution called with 0 arguments; 1 argument is expected.",
    ),
    (
      "DirichletDistribution[2,3]",
      "DirichletDistribution::argx: DirichletDistribution called with 2 arguments; 1 argument is expected.",
    ),
    (
      "BernoulliGraphDistribution[]",
      "BernoulliGraphDistribution::argrx: BernoulliGraphDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "BernoulliGraphDistribution[2]",
      "BernoulliGraphDistribution::argr: BernoulliGraphDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "HistogramDistribution[]",
      "HistogramDistribution::argt: HistogramDistribution called with 0 arguments; 1 or 2 arguments are expected.",
    ),
    (
      "HistogramDistribution[2]",
      "HistogramDistribution::invldd: The input data HistogramDistribution[2] should be a vector or a matrix of real numbers or a valid TemporalData object.",
    ),
    (
      "HistogramDistribution[2,3]",
      "HistogramDistribution::invldd: The input data HistogramDistribution[2] should be a vector or a matrix of real numbers or a valid TemporalData object.",
    ),
    (
      "FRatioDistribution[]",
      "FRatioDistribution::argrx: FRatioDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "FRatioDistribution[2]",
      "FRatioDistribution::argr: FRatioDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "LaplaceDistribution[2]",
      "LaplaceDistribution::argr: LaplaceDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "RayleighDistribution[]",
      "RayleighDistribution::argx: RayleighDistribution called with 0 arguments; 1 argument is expected.",
    ),
    (
      "RayleighDistribution[2,3]",
      "RayleighDistribution::argx: RayleighDistribution called with 2 arguments; 1 argument is expected.",
    ),
    (
      "TriangularDistribution[2]",
      "TriangularDistribution::arg1: The first argument 2 is expected to be a list of length 2.",
    ),
    (
      "TriangularDistribution[2,3]",
      "TriangularDistribution::arg1: The first argument 2 is expected to be a list of length 2.",
    ),
    (
      "BeckmannDistribution[]",
      "BeckmannDistribution::argt: BeckmannDistribution called with 0 arguments; 4 or 5 arguments are expected.",
    ),
    (
      "BeckmannDistribution[2]",
      "BeckmannDistribution::argtu: BeckmannDistribution called with 1 argument; 4 or 5 arguments are expected.",
    ),
    (
      "BeckmannDistribution[2,3]",
      "BeckmannDistribution::argt: BeckmannDistribution called with 2 arguments; 4 or 5 arguments are expected.",
    ),
    (
      "MultinomialDistribution[]",
      "MultinomialDistribution::argrx: MultinomialDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "MultinomialDistribution[2]",
      "MultinomialDistribution::argr: MultinomialDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "NegativeBinomialDistribution[]",
      "NegativeBinomialDistribution::argrx: NegativeBinomialDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "NegativeBinomialDistribution[2]",
      "NegativeBinomialDistribution::argr: NegativeBinomialDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "OrderDistribution[]",
      "OrderDistribution::argrx: OrderDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "OrderDistribution[2]",
      "OrderDistribution::argr: OrderDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "DegreeGraphDistribution[]",
      "DegreeGraphDistribution::argt: DegreeGraphDistribution called with 0 arguments; 1 or 2 arguments are expected.",
    ),
    (
      "NoncentralStudentTDistribution[]",
      "NoncentralStudentTDistribution::argrx: NoncentralStudentTDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "NoncentralStudentTDistribution[2]",
      "NoncentralStudentTDistribution::argr: NoncentralStudentTDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "PearsonDistribution[]",
      "PearsonDistribution::argt: PearsonDistribution called with 0 arguments; 5 or 6 arguments are expected.",
    ),
    (
      "PearsonDistribution[2]",
      "PearsonDistribution::argtu: PearsonDistribution called with 1 argument; 5 or 6 arguments are expected.",
    ),
    (
      "PearsonDistribution[2,3]",
      "PearsonDistribution::argt: PearsonDistribution called with 2 arguments; 5 or 6 arguments are expected.",
    ),
    (
      "ErlangDistribution[]",
      "ErlangDistribution::argrx: ErlangDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "ErlangDistribution[2]",
      "ErlangDistribution::argr: ErlangDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "SkewNormalDistribution[]",
      "SkewNormalDistribution::argrx: SkewNormalDistribution called with 0 arguments; 3 arguments are expected.",
    ),
    (
      "SkewNormalDistribution[2,3]",
      "SkewNormalDistribution::argrx: SkewNormalDistribution called with 2 arguments; 3 arguments are expected.",
    ),
    (
      "GumbelDistribution[2]",
      "GumbelDistribution::argr: GumbelDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "HypergeometricDistribution[]",
      "HypergeometricDistribution::argrx: HypergeometricDistribution called with 0 arguments; 3 arguments are expected.",
    ),
    (
      "HypergeometricDistribution[2]",
      "HypergeometricDistribution::argr: HypergeometricDistribution called with 1 argument; 3 arguments are expected.",
    ),
    (
      "HypergeometricDistribution[2,3]",
      "HypergeometricDistribution::argrx: HypergeometricDistribution called with 2 arguments; 3 arguments are expected.",
    ),
    (
      "ZipfDistribution[]",
      "ZipfDistribution::argt: ZipfDistribution called with 0 arguments; 1 or 2 arguments are expected.",
    ),
    (
      "MultivariateTDistribution[]",
      "MultivariateTDistribution::argt: MultivariateTDistribution called with 0 arguments; 2 or 3 arguments are expected.",
    ),
    (
      "MultivariateTDistribution[2]",
      "MultivariateTDistribution::argtu: MultivariateTDistribution called with 1 argument; 2 or 3 arguments are expected.",
    ),
    (
      "BatesDistribution[]",
      "BatesDistribution::argt: BatesDistribution called with 0 arguments; 1 or 2 arguments are expected.",
    ),
    (
      "ReliabilityDistribution[]",
      "ReliabilityDistribution::argrx: ReliabilityDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "ReliabilityDistribution[2]",
      "ReliabilityDistribution::argr: ReliabilityDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "KernelMixtureDistribution[]",
      "KernelMixtureDistribution::argb: KernelMixtureDistribution called with 0 arguments; between 1 and 3 arguments are expected.",
    ),
    (
      "KernelMixtureDistribution[2]",
      "KernelMixtureDistribution::invldgd: The input data KernelMixtureDistribution[2] should be a vector, a matrix or a valid TemporalData object.",
    ),
    (
      "KernelMixtureDistribution[2,3]",
      "KernelMixtureDistribution::invldgd: The input data KernelMixtureDistribution[2] should be a vector, a matrix or a valid TemporalData object.",
    ),
    (
      "HalfNormalDistribution[]",
      "HalfNormalDistribution::argx: HalfNormalDistribution called with 0 arguments; 1 argument is expected.",
    ),
    (
      "HalfNormalDistribution[2,3]",
      "HalfNormalDistribution::argx: HalfNormalDistribution called with 2 arguments; 1 argument is expected.",
    ),
    (
      "ChiDistribution[]",
      "ChiDistribution::argx: ChiDistribution called with 0 arguments; 1 argument is expected.",
    ),
    (
      "ChiDistribution[2,3]",
      "ChiDistribution::argx: ChiDistribution called with 2 arguments; 1 argument is expected.",
    ),
    (
      "StableDistribution[]",
      "StableDistribution::argrx: StableDistribution called with 0 arguments; 5 arguments are expected.",
    ),
    (
      "CensoredDistribution[]",
      "CensoredDistribution::argm: CensoredDistribution called with 0 arguments; 2 or more arguments are expected.",
    ),
    (
      "CensoredDistribution[2]",
      "CensoredDistribution::argmu: CensoredDistribution called with 1 argument; 2 or more arguments are expected.",
    ),
    (
      "InverseGammaDistribution[]",
      "InverseGammaDistribution::argt: InverseGammaDistribution called with 0 arguments; 2 or 4 arguments are expected.",
    ),
    (
      "InverseGammaDistribution[2]",
      "InverseGammaDistribution::argtu: InverseGammaDistribution called with 1 argument; 2 or 4 arguments are expected.",
    ),
    (
      "LogisticDistribution[2]",
      "LogisticDistribution::argr: LogisticDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "GraphPropertyDistribution[]",
      "GraphPropertyDistribution::argrx: GraphPropertyDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "GraphPropertyDistribution[2]",
      "GraphPropertyDistribution::argr: GraphPropertyDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "InverseChiSquareDistribution[]",
      "InverseChiSquareDistribution::argt: InverseChiSquareDistribution called with 0 arguments; 1 or 2 arguments are expected.",
    ),
    (
      "ExtremeValueDistribution[2]",
      "ExtremeValueDistribution::argr: ExtremeValueDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "FrechetDistribution[]",
      "FrechetDistribution::argt: FrechetDistribution called with 0 arguments; 2 or 3 arguments are expected.",
    ),
    (
      "FrechetDistribution[2]",
      "FrechetDistribution::argtu: FrechetDistribution called with 1 argument; 2 or 3 arguments are expected.",
    ),
    (
      "InverseGaussianDistribution[]",
      "InverseGaussianDistribution::argt: InverseGaussianDistribution called with 0 arguments; 2 or 3 arguments are expected.",
    ),
    (
      "InverseGaussianDistribution[2]",
      "InverseGaussianDistribution::argtu: InverseGaussianDistribution called with 1 argument; 2 or 3 arguments are expected.",
    ),
    (
      "WattsStrogatzGraphDistribution[]",
      "WattsStrogatzGraphDistribution::argt: WattsStrogatzGraphDistribution called with 0 arguments; 2 or 3 arguments are expected.",
    ),
    (
      "WattsStrogatzGraphDistribution[2]",
      "WattsStrogatzGraphDistribution::argtu: WattsStrogatzGraphDistribution called with 1 argument; 2 or 3 arguments are expected.",
    ),
    (
      "GompertzMakehamDistribution[]",
      "GompertzMakehamDistribution::argt: GompertzMakehamDistribution called with 0 arguments; 2 or 4 arguments are expected.",
    ),
    (
      "GompertzMakehamDistribution[2]",
      "GompertzMakehamDistribution::argtu: GompertzMakehamDistribution called with 1 argument; 2 or 4 arguments are expected.",
    ),
    (
      "MultivariatePoissonDistribution[]",
      "MultivariatePoissonDistribution::argrx: MultivariatePoissonDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "MultivariatePoissonDistribution[2]",
      "MultivariatePoissonDistribution::argr: MultivariatePoissonDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "BarabasiAlbertGraphDistribution[]",
      "BarabasiAlbertGraphDistribution::argrx: BarabasiAlbertGraphDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "BarabasiAlbertGraphDistribution[2]",
      "BarabasiAlbertGraphDistribution::argr: BarabasiAlbertGraphDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "HyperbolicDistribution[]",
      "HyperbolicDistribution::argt: HyperbolicDistribution called with 0 arguments; 4 or 5 arguments are expected.",
    ),
    (
      "HyperbolicDistribution[2]",
      "HyperbolicDistribution::argtu: HyperbolicDistribution called with 1 argument; 4 or 5 arguments are expected.",
    ),
    (
      "HyperbolicDistribution[2,3]",
      "HyperbolicDistribution::argt: HyperbolicDistribution called with 2 arguments; 4 or 5 arguments are expected.",
    ),
    (
      "MultivariateHypergeometricDistribution[]",
      "MultivariateHypergeometricDistribution::argrx: MultivariateHypergeometricDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "MultivariateHypergeometricDistribution[2]",
      "MultivariateHypergeometricDistribution::argr: MultivariateHypergeometricDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "SpatialGraphDistribution[]",
      "SpatialGraphDistribution::argt: SpatialGraphDistribution called with 0 arguments; 2 or 3 arguments are expected.",
    ),
    (
      "SpatialGraphDistribution[2]",
      "SpatialGraphDistribution::argtu: SpatialGraphDistribution called with 1 argument; 2 or 3 arguments are expected.",
    ),
    (
      "ArcSinDistribution[2,3]",
      "ArcSinDistribution::argx: ArcSinDistribution called with 2 arguments; 1 argument is expected.",
    ),
    (
      "NoncentralFRatioDistribution[]",
      "NoncentralFRatioDistribution::argt: NoncentralFRatioDistribution called with 0 arguments; 3 or 4 arguments are expected.",
    ),
    (
      "NoncentralFRatioDistribution[2]",
      "NoncentralFRatioDistribution::argtu: NoncentralFRatioDistribution called with 1 argument; 3 or 4 arguments are expected.",
    ),
    (
      "NoncentralFRatioDistribution[2,3]",
      "NoncentralFRatioDistribution::argt: NoncentralFRatioDistribution called with 2 arguments; 3 or 4 arguments are expected.",
    ),
    (
      "JohnsonDistribution[]",
      "JohnsonDistribution::argt: JohnsonDistribution called with 0 arguments; 3 or 5 arguments are expected.",
    ),
    (
      "JohnsonDistribution[2]",
      "JohnsonDistribution::argtu: JohnsonDistribution called with 1 argument; 3 or 5 arguments are expected.",
    ),
    (
      "JohnsonDistribution[2,3]",
      "JohnsonDistribution::argt: JohnsonDistribution called with 2 arguments; 3 or 5 arguments are expected.",
    ),
    (
      "QuantityDistribution[]",
      "QuantityDistribution::argrx: QuantityDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "QuantityDistribution[2]",
      "QuantityDistribution::argr: QuantityDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "UniformGraphDistribution[]",
      "UniformGraphDistribution::argrx: UniformGraphDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "UniformGraphDistribution[2]",
      "UniformGraphDistribution::argr: UniformGraphDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "StationaryDistribution[]",
      "StationaryDistribution::argm: StationaryDistribution called with 0 arguments; 1 or more arguments are expected.",
    ),
    (
      "SliceDistribution[]",
      "SliceDistribution::argm: SliceDistribution called with 0 arguments; 2 or more arguments are expected.",
    ),
    (
      "SliceDistribution[2]",
      "SliceDistribution::argmu: SliceDistribution called with 1 argument; 2 or more arguments are expected.",
    ),
    (
      "RiceDistribution[]",
      "RiceDistribution::argt: RiceDistribution called with 0 arguments; 2 or 3 arguments are expected.",
    ),
    (
      "RiceDistribution[2]",
      "RiceDistribution::argtu: RiceDistribution called with 1 argument; 2 or 3 arguments are expected.",
    ),
    (
      "PascalDistribution[]",
      "PascalDistribution::argrx: PascalDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "PascalDistribution[2]",
      "PascalDistribution::argr: PascalDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "DagumDistribution[]",
      "DagumDistribution::argrx: DagumDistribution called with 0 arguments; 3 arguments are expected.",
    ),
    (
      "DagumDistribution[2]",
      "DagumDistribution::argr: DagumDistribution called with 1 argument; 3 arguments are expected.",
    ),
    (
      "DagumDistribution[2,3]",
      "DagumDistribution::argrx: DagumDistribution called with 2 arguments; 3 arguments are expected.",
    ),
    (
      "FailureDistribution[]",
      "FailureDistribution::argrx: FailureDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "FailureDistribution[2]",
      "FailureDistribution::argr: FailureDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "FirstPassageTimeDistribution[]",
      "FirstPassageTimeDistribution::argrx: FirstPassageTimeDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "FirstPassageTimeDistribution[2]",
      "FirstPassageTimeDistribution::argr: FirstPassageTimeDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "UniformSumDistribution[]",
      "UniformSumDistribution::argt: UniformSumDistribution called with 0 arguments; 1 or 2 arguments are expected.",
    ),
    (
      "BetaBinomialDistribution[]",
      "BetaBinomialDistribution::argrx: BetaBinomialDistribution called with 0 arguments; 3 arguments are expected.",
    ),
    (
      "BetaBinomialDistribution[2]",
      "BetaBinomialDistribution::argr: BetaBinomialDistribution called with 1 argument; 3 arguments are expected.",
    ),
    (
      "BetaBinomialDistribution[2,3]",
      "BetaBinomialDistribution::argrx: BetaBinomialDistribution called with 2 arguments; 3 arguments are expected.",
    ),
    (
      "ExponentialPowerDistribution[]",
      "ExponentialPowerDistribution::argrx: ExponentialPowerDistribution called with 0 arguments; 3 arguments are expected.",
    ),
    (
      "ExponentialPowerDistribution[2,3]",
      "ExponentialPowerDistribution::argrx: ExponentialPowerDistribution called with 2 arguments; 3 arguments are expected.",
    ),
    (
      "BetaPrimeDistribution[]",
      "BetaPrimeDistribution::argb: BetaPrimeDistribution called with 0 arguments; between 2 and 4 arguments are expected.",
    ),
    (
      "BetaPrimeDistribution[2]",
      "BetaPrimeDistribution::argbu: BetaPrimeDistribution called with 1 argument; between 2 and 4 arguments are expected.",
    ),
    (
      "NoncentralChiSquareDistribution[]",
      "NoncentralChiSquareDistribution::argrx: NoncentralChiSquareDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "NoncentralChiSquareDistribution[2]",
      "NoncentralChiSquareDistribution::argr: NoncentralChiSquareDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "MinStableDistribution[]",
      "MinStableDistribution::argt: MinStableDistribution called with 0 arguments; 2 or 3 arguments are expected.",
    ),
    (
      "MinStableDistribution[2]",
      "MinStableDistribution::argtu: MinStableDistribution called with 1 argument; 2 or 3 arguments are expected.",
    ),
    (
      "MaxStableDistribution[]",
      "MaxStableDistribution::argt: MaxStableDistribution called with 0 arguments; 2 or 3 arguments are expected.",
    ),
    (
      "MaxStableDistribution[2]",
      "MaxStableDistribution::argtu: MaxStableDistribution called with 1 argument; 2 or 3 arguments are expected.",
    ),
    (
      "StandbyDistribution[]",
      "StandbyDistribution::argt: StandbyDistribution called with 0 arguments; 2 or 3 arguments are expected.",
    ),
    (
      "StandbyDistribution[2]",
      "StandbyDistribution::argtu: StandbyDistribution called with 1 argument; 2 or 3 arguments are expected.",
    ),
    (
      "MaxwellDistribution[]",
      "MaxwellDistribution::argx: MaxwellDistribution called with 0 arguments; 1 argument is expected.",
    ),
    (
      "MaxwellDistribution[2,3]",
      "MaxwellDistribution::argx: MaxwellDistribution called with 2 arguments; 1 argument is expected.",
    ),
    (
      "PERTDistribution[]",
      "PERTDistribution::argt: PERTDistribution called with 0 arguments; 2 or 3 arguments are expected.",
    ),
    (
      "PERTDistribution[2]",
      "PERTDistribution::argtu: PERTDistribution called with 1 argument; 2 or 3 arguments are expected.",
    ),
    (
      "NegativeMultinomialDistribution[]",
      "NegativeMultinomialDistribution::argrx: NegativeMultinomialDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "NegativeMultinomialDistribution[2]",
      "NegativeMultinomialDistribution::argr: NegativeMultinomialDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "PowerDistribution[]",
      "PowerDistribution::argrx: PowerDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "PowerDistribution[2]",
      "PowerDistribution::argr: PowerDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "CoxianDistribution[]",
      "CoxianDistribution::argrx: CoxianDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "CoxianDistribution[2]",
      "CoxianDistribution::argr: CoxianDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "WignerSemicircleDistribution[]",
      "WignerSemicircleDistribution::argt: WignerSemicircleDistribution called with 0 arguments; 1 or 2 arguments are expected.",
    ),
    (
      "PolyaAeppliDistribution[]",
      "PolyaAeppliDistribution::argrx: PolyaAeppliDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "PolyaAeppliDistribution[2]",
      "PolyaAeppliDistribution::argr: PolyaAeppliDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "SinghMaddalaDistribution[]",
      "SinghMaddalaDistribution::argrx: SinghMaddalaDistribution called with 0 arguments; 3 arguments are expected.",
    ),
    (
      "SinghMaddalaDistribution[2]",
      "SinghMaddalaDistribution::argr: SinghMaddalaDistribution called with 1 argument; 3 arguments are expected.",
    ),
    (
      "SinghMaddalaDistribution[2,3]",
      "SinghMaddalaDistribution::argrx: SinghMaddalaDistribution called with 2 arguments; 3 arguments are expected.",
    ),
    (
      "PriceGraphDistribution[]",
      "PriceGraphDistribution::argrx: PriceGraphDistribution called with 0 arguments; 3 arguments are expected.",
    ),
    (
      "PriceGraphDistribution[2]",
      "PriceGraphDistribution::argr: PriceGraphDistribution called with 1 argument; 3 arguments are expected.",
    ),
    (
      "PriceGraphDistribution[2,3]",
      "PriceGraphDistribution::argrx: PriceGraphDistribution called with 2 arguments; 3 arguments are expected.",
    ),
    (
      "NakagamiDistribution[]",
      "NakagamiDistribution::argrx: NakagamiDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "NakagamiDistribution[2]",
      "NakagamiDistribution::argr: NakagamiDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "VarianceGammaDistribution[]",
      "VarianceGammaDistribution::argrx: VarianceGammaDistribution called with 0 arguments; 4 arguments are expected.",
    ),
    (
      "VarianceGammaDistribution[2]",
      "VarianceGammaDistribution::argr: VarianceGammaDistribution called with 1 argument; 4 arguments are expected.",
    ),
    (
      "VarianceGammaDistribution[2,3]",
      "VarianceGammaDistribution::argrx: VarianceGammaDistribution called with 2 arguments; 4 arguments are expected.",
    ),
    (
      "LevyDistribution[]",
      "LevyDistribution::argrx: LevyDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "LevyDistribution[2]",
      "LevyDistribution::argr: LevyDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "TukeyLambdaDistribution[]",
      "TukeyLambdaDistribution::argt: TukeyLambdaDistribution called with 0 arguments; 1 or 3 arguments are expected.",
    ),
    (
      "TukeyLambdaDistribution[2,3]",
      "TukeyLambdaDistribution::argt: TukeyLambdaDistribution called with 2 arguments; 1 or 3 arguments are expected.",
    ),
    (
      "MeixnerDistribution[]",
      "MeixnerDistribution::argrx: MeixnerDistribution called with 0 arguments; 4 arguments are expected.",
    ),
    (
      "MeixnerDistribution[2]",
      "MeixnerDistribution::argr: MeixnerDistribution called with 1 argument; 4 arguments are expected.",
    ),
    (
      "MeixnerDistribution[2,3]",
      "MeixnerDistribution::argrx: MeixnerDistribution called with 2 arguments; 4 arguments are expected.",
    ),
    (
      "HotellingTSquareDistribution[]",
      "HotellingTSquareDistribution::argrx: HotellingTSquareDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "HotellingTSquareDistribution[2]",
      "HotellingTSquareDistribution::argr: HotellingTSquareDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "LogSeriesDistribution[]",
      "LogSeriesDistribution::argx: LogSeriesDistribution called with 0 arguments; 1 argument is expected.",
    ),
    (
      "LogSeriesDistribution[2,3]",
      "LogSeriesDistribution::argx: LogSeriesDistribution called with 2 arguments; 1 argument is expected.",
    ),
    (
      "ExpGammaDistribution[]",
      "ExpGammaDistribution::argrx: ExpGammaDistribution called with 0 arguments; 3 arguments are expected.",
    ),
    (
      "ExpGammaDistribution[2]",
      "ExpGammaDistribution::argr: ExpGammaDistribution called with 1 argument; 3 arguments are expected.",
    ),
    (
      "ExpGammaDistribution[2,3]",
      "ExpGammaDistribution::argrx: ExpGammaDistribution called with 2 arguments; 3 arguments are expected.",
    ),
    (
      "HyperexponentialDistribution[]",
      "HyperexponentialDistribution::argrx: HyperexponentialDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "HyperexponentialDistribution[2]",
      "HyperexponentialDistribution::argr: HyperexponentialDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "BeniniDistribution[]",
      "BeniniDistribution::argrx: BeniniDistribution called with 0 arguments; 3 arguments are expected.",
    ),
    (
      "BeniniDistribution[2]",
      "BeniniDistribution::argr: BeniniDistribution called with 1 argument; 3 arguments are expected.",
    ),
    (
      "BeniniDistribution[2,3]",
      "BeniniDistribution::argrx: BeniniDistribution called with 2 arguments; 3 arguments are expected.",
    ),
    (
      "TsallisQGaussianDistribution[]",
      "TsallisQGaussianDistribution::argrx: TsallisQGaussianDistribution called with 0 arguments; 3 arguments are expected.",
    ),
    (
      "TsallisQGaussianDistribution[2,3]",
      "TsallisQGaussianDistribution::argrx: TsallisQGaussianDistribution called with 2 arguments; 3 arguments are expected.",
    ),
    (
      "VonMisesDistribution[]",
      "VonMisesDistribution::argrx: VonMisesDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "VonMisesDistribution[2]",
      "VonMisesDistribution::argr: VonMisesDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "KumaraswamyDistribution[]",
      "KumaraswamyDistribution::argrx: KumaraswamyDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "KumaraswamyDistribution[2]",
      "KumaraswamyDistribution::argr: KumaraswamyDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "LogLogisticDistribution[]",
      "LogLogisticDistribution::argrx: LogLogisticDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "LogLogisticDistribution[2]",
      "LogLogisticDistribution::argr: LogLogisticDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "CompoundPoissonDistribution[]",
      "CompoundPoissonDistribution::argrx: CompoundPoissonDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "CompoundPoissonDistribution[2]",
      "CompoundPoissonDistribution::argr: CompoundPoissonDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "HoytDistribution[]",
      "HoytDistribution::argrx: HoytDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "HoytDistribution[2]",
      "HoytDistribution::argr: HoytDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "LogGammaDistribution[]",
      "LogGammaDistribution::argrx: LogGammaDistribution called with 0 arguments; 3 arguments are expected.",
    ),
    (
      "LogGammaDistribution[2]",
      "LogGammaDistribution::argr: LogGammaDistribution called with 1 argument; 3 arguments are expected.",
    ),
    (
      "LogGammaDistribution[2,3]",
      "LogGammaDistribution::argrx: LogGammaDistribution called with 2 arguments; 3 arguments are expected.",
    ),
    (
      "PoissonConsulDistribution[]",
      "PoissonConsulDistribution::argrx: PoissonConsulDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "PoissonConsulDistribution[2]",
      "PoissonConsulDistribution::argr: PoissonConsulDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "SechDistribution[2]",
      "SechDistribution::argr: SechDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "WakebyDistribution[]",
      "WakebyDistribution::argrx: WakebyDistribution called with 0 arguments; 5 arguments are expected.",
    ),
    (
      "WakebyDistribution[2]",
      "WakebyDistribution::argr: WakebyDistribution called with 1 argument; 5 arguments are expected.",
    ),
    (
      "WakebyDistribution[2,3]",
      "WakebyDistribution::argrx: WakebyDistribution called with 2 arguments; 5 arguments are expected.",
    ),
    (
      "BirnbaumSaundersDistribution[]",
      "BirnbaumSaundersDistribution::argrx: BirnbaumSaundersDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "BirnbaumSaundersDistribution[2]",
      "BirnbaumSaundersDistribution::argr: BirnbaumSaundersDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "BorelTannerDistribution[]",
      "BorelTannerDistribution::argrx: BorelTannerDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "BorelTannerDistribution[2]",
      "BorelTannerDistribution::argr: BorelTannerDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "NoncentralBetaDistribution[]",
      "NoncentralBetaDistribution::argrx: NoncentralBetaDistribution called with 0 arguments; 3 arguments are expected.",
    ),
    (
      "NoncentralBetaDistribution[2]",
      "NoncentralBetaDistribution::argr: NoncentralBetaDistribution called with 1 argument; 3 arguments are expected.",
    ),
    (
      "NoncentralBetaDistribution[2,3]",
      "NoncentralBetaDistribution::argrx: NoncentralBetaDistribution called with 2 arguments; 3 arguments are expected.",
    ),
    (
      "SuzukiDistribution[]",
      "SuzukiDistribution::argrx: SuzukiDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "SuzukiDistribution[2]",
      "SuzukiDistribution::argr: SuzukiDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "BenktanderWeibullDistribution[]",
      "BenktanderWeibullDistribution::argrx: BenktanderWeibullDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "BenktanderWeibullDistribution[2]",
      "BenktanderWeibullDistribution::argr: BenktanderWeibullDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "MoyalDistribution[2]",
      "MoyalDistribution::argr: MoyalDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "BenktanderGibratDistribution[]",
      "BenktanderGibratDistribution::argrx: BenktanderGibratDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "BenktanderGibratDistribution[2]",
      "BenktanderGibratDistribution::argr: BenktanderGibratDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "DavisDistribution[]",
      "DavisDistribution::argrx: DavisDistribution called with 0 arguments; 3 arguments are expected.",
    ),
    (
      "DavisDistribution[2]",
      "DavisDistribution::argr: DavisDistribution called with 1 argument; 3 arguments are expected.",
    ),
    (
      "DavisDistribution[2,3]",
      "DavisDistribution::argrx: DavisDistribution called with 2 arguments; 3 arguments are expected.",
    ),
    (
      "KDistribution[]",
      "KDistribution::argrx: KDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "KDistribution[2]",
      "KDistribution::argr: KDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "SkellamDistribution[]",
      "SkellamDistribution::argrx: SkellamDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "SkellamDistribution[2]",
      "SkellamDistribution::argr: SkellamDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "LindleyDistribution[]",
      "LindleyDistribution::argx: LindleyDistribution called with 0 arguments; 1 argument is expected.",
    ),
    (
      "LindleyDistribution[2,3]",
      "LindleyDistribution::argx: LindleyDistribution called with 2 arguments; 1 argument is expected.",
    ),
    (
      "WaringYuleDistribution[]",
      "WaringYuleDistribution::argt: WaringYuleDistribution called with 0 arguments; 1 or 2 arguments are expected.",
    ),
    (
      "BenfordDistribution[]",
      "BenfordDistribution::argx: BenfordDistribution called with 0 arguments; 1 argument is expected.",
    ),
    (
      "BenfordDistribution[2,3]",
      "BenfordDistribution::argx: BenfordDistribution called with 2 arguments; 1 argument is expected.",
    ),
    (
      "MarchenkoPasturDistribution[]",
      "MarchenkoPasturDistribution::argt: MarchenkoPasturDistribution called with 0 arguments; 1 or 2 arguments are expected.",
    ),
    (
      "BetaNegativeBinomialDistribution[]",
      "BetaNegativeBinomialDistribution::argrx: BetaNegativeBinomialDistribution called with 0 arguments; 3 arguments are expected.",
    ),
    (
      "BetaNegativeBinomialDistribution[2]",
      "BetaNegativeBinomialDistribution::argr: BetaNegativeBinomialDistribution called with 1 argument; 3 arguments are expected.",
    ),
    (
      "BetaNegativeBinomialDistribution[2,3]",
      "BetaNegativeBinomialDistribution::argrx: BetaNegativeBinomialDistribution called with 2 arguments; 3 arguments are expected.",
    ),
    (
      "FisherZDistribution[]",
      "FisherZDistribution::argrx: FisherZDistribution called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "FisherZDistribution[2]",
      "FisherZDistribution::argr: FisherZDistribution called with 1 argument; 2 arguments are expected.",
    ),
    (
      "CategoricalDistribution[]",
      "CategoricalDistribution::argt: CategoricalDistribution called with 0 arguments; 1 or 2 arguments are expected.",
    ),
    (
      "CategoricalDistribution[2]",
      "CategoricalDistribution::mlwrgdomain: Invalid domain definition 2. Domain for a categorical variable should be a list of elements. Domain for a categorical  vector should be a list of lists of elements.",
    ),
  ]);
}

#[test]
fn elliptic_integrals_of_the_third_kind() {
  check(&[
    ("EllipticPi[0.5,0.3]", "2.4612553522724223"),
    ("EllipticPi[-3.,0.9]", "1.0837422223440127"),
    ("EllipticPi[0.3,1.]", "ComplexInfinity"),
    ("EllipticPi[2.,1]", "ComplexInfinity"),
    ("EllipticPi[3.,3.]", "ComplexInfinity"),
    ("EllipticPi[2.5,-10.]", "0.34734156320233545"),
    ("EllipticPi[0.99,-10.]", "5.175720107271248"),
    ("EllipticPi[0.5,1.,0.3]", "1.2391080217058432"),
    ("EllipticPi[0.5,2.,0.3]", "3.420786285249283"),
    ("EllipticPi[0.5,-5.,0.3]", "-8.04974270868599"),
    ("EllipticPi[0.5,10.,0.3]", "15.385697182237994"),
    ("EllipticPi[2.5,0.5,0.3]", "0.6705932507082722"),
    ("EllipticPi[2.5,1.,0.3]", "0.4361037802879424"),
    ("EllipticPi[2.5,2.,0.3]", "-0.4964320660933664"),
    ("EllipticPi[2.5,-1.,0.3]", "-0.4361037802879424"),
    ("EllipticPi[2.5,5.,0.3]", "-0.5940217004921169"),
    ("EllipticPi[0.5,0.5,3.]", "0.6229771051164207"),
    ("EllipticPi[5.,0.5,3.]", "0.8469758520611422"),
    ("EllipticPi[1.,1.,0.5]", "1.731991542023527"),
    ("EllipticPi[1.,2.,0.5]", "ComplexInfinity"),
    ("EllipticPi[1.,0.5,0.5]", "0.5585511042209251"),
    ("EllipticPi[0.5,1.,1.]", "1.4830998734200773"),
    ("EllipticPi[0.5,2.,1.]", "ComplexInfinity"),
    ("EllipticPi[2.5,1.,1.]", "0.21200660683155165"),
    ("EllipticPi[1/2,1/3]", "EllipticPi[1/2, 1/3]"),
    ("N[EllipticPi[1/2,1/3]]", "2.4952460470776345"),
    ("EllipticPi[n,Pi/2,m]", "EllipticPi[n, m]"),
    ("EllipticPi[n,-x,m]", "-EllipticPi[n, x, m]"),
    ("EllipticPi[n,n]", "EllipticPi[n, n]"),
    (
      "EllipticPi[n,0]",
      "Piecewise[{{Pi/(2*Sqrt[1 - n]), -Pi < Arg[1 - n] < Pi && n != 1}, {ComplexInfinity, n == 1}}, 0]",
    ),
    ("EllipticPi[n,x,0]", "EllipticPi[n, x, 0]"),
    (
      "EllipticPi[n,x,n]",
      "Piecewise[{{(EllipticE[x, n] - (n*Cos[x]*Sin[x])/Sqrt[1 - n*Sin[x]^2])/(1 - n), -Pi < Arg[1 - n] < Pi && n != 1}, {(Log[Sec[x]*(1 + Sin[x])] + Sec[x]*Tan[x])/2, n == 1 && (-1/2*Pi < Re[x] < Pi/2 || (Re[x] == -1/2*Pi && Im[x] > 0) || (Re[x] == Pi/2 && Im[x] < 0))}, {(EllipticE[x, n] - (n*Cos[x]*Sin[x])/Sqrt[1 - n*Sin[x]^2])/(1 - n), Im[n] == 0 && Re[n] > 1 && (-1/2*Pi < Re[x] < Pi/2 || (Re[x] == -1/2*Pi && Im[x] > 0) || (Re[x] == Pi/2 && Im[x] < 0)) && Arg[-1 + n*Sin[x]^2] != 0}}, ComplexInfinity]",
    ),
    (
      "EllipticPi[1,x,m]",
      "Piecewise[{{EllipticF[x, m] + (-EllipticE[x, m] + Sqrt[1 - m*Sin[x]^2]*Tan[x])/(1 - m), -Pi < Arg[1 - m] < Pi && m != 1 && (-1/2*Pi < Re[x] < Pi/2 || (Re[x] == -1/2*Pi && Im[x] > 0) || (Re[x] == Pi/2 && Im[x] < 0))}, {(Log[Sec[x]*(1 + Sin[x])] + Sec[x]*Tan[x])/2, m == 1 && (-1/2*Pi < Re[x] < Pi/2 || (Re[x] == -1/2*Pi && Im[x] > 0) || (Re[x] == Pi/2 && Im[x] < 0))}, {EllipticF[x, m] + (-EllipticE[x, m] + Sqrt[1 - m*Sin[x]^2]*Tan[x])/(1 - m), Im[m] == 0 && Re[m] > 1 && (-1/2*Pi < Re[x] < Pi/2 || (Re[x] == -1/2*Pi && Im[x] > 0) || (Re[x] == Pi/2 && Im[x] < 0)) && Arg[-1 + m*Sin[x]^2] != 0}}, ComplexInfinity]",
    ),
    ("EllipticPi[1,m]", "ComplexInfinity"),
    ("EllipticPi[n,1]", "ComplexInfinity"),
    ("EllipticPi[2,1]", "ComplexInfinity"),
    ("EllipticPi[1/2,1]", "ComplexInfinity"),
    ("EllipticPi[Infinity,m]", "0"),
    ("EllipticPi[n,Infinity]", "0"),
    ("EllipticPi[1.,0.5]", "ComplexInfinity"),
    ("CarlsonRJ[1.,2.,3.,0.]", "Indeterminate"),
    (
      "CarlsonRJ[1.,2.,-3.,1.]",
      "0.2705689979534272 - 0.7260633912373224*I",
    ),
    ("CarlsonRJ[1,2,3,-1]", "CarlsonRJ[1, 2, 3, -1]"),
    ("CarlsonRC[1.,-2.]", "0.38017299815047323"),
    ("CarlsonRC[0.,-2.]", "0."),
    ("EllipticPi[1/2,0]", "Pi/Sqrt[2]"),
    ("EllipticPi[2,0]", "0"),
    ("EllipticPi[-3,0]", "Pi/4"),
    (
      "EllipticPi[a+b,0]",
      "Piecewise[{{Pi/(2*Sqrt[1 - a - b]), -Pi < Arg[1 - a - b] < Pi && a + b != 1}, {ComplexInfinity, a + b == 1}}, 0]",
    ),
    ("EllipticPi[0.5,0]", "2.221441469079183"),
    ("EllipticPi[2.5,0]", "0."),
    ("EllipticPi[1/2,1/2]", "EllipticPi[1/2, 1/2]"),
    ("EllipticPi[2,2]", "EllipticPi[2, 2]"),
    ("EllipticPi[n,x,1]", "EllipticPi[n, x, 1]"),
    ("EllipticPi[n,Pi,m]", "2*EllipticPi[n, m]"),
    ("EllipticPi[n,3 Pi/2,m]", "3*EllipticPi[n, m]"),
    ("EllipticPi[n,-Pi/2,m]", "-EllipticPi[n, m]"),
    ("EllipticPi[1/2,Pi/2,1/3]", "EllipticPi[1/2, 1/3]"),
    ("EllipticPi[Infinity,x,m]", "EllipticPi[Infinity, x, m]"),
    ("EllipticPi[n,x,Infinity]", "EllipticPi[n, x, Infinity]"),
    ("EllipticPi[n,Infinity,m]", "EllipticPi[n, Infinity, m]"),
    ("EllipticPi[-Infinity,m]", "0"),
    ("EllipticPi[ComplexInfinity,m]", "0"),
    ("EllipticPi[1,0,m]", "0"),
    (
      "EllipticPi[1,1,1/2]",
      "EllipticF[1, 1/2] + 2*(-EllipticE[1, 1/2] + Sqrt[1 - Sin[1]^2/2]*Tan[1])",
    ),
    (
      "EllipticPi[1,1,1]",
      "(Log[Sec[1]*(1 + Sin[1])] + Sec[1]*Tan[1])/2",
    ),
    (
      "EllipticPi[1/2,1,1/2]",
      "2*(EllipticE[1, 1/2] - (Cos[1]*Sin[1])/(2*Sqrt[1 - Sin[1]^2/2]))",
    ),
    (
      "EllipticPi[1.,x,m]",
      "Piecewise[{{EllipticF[x, m] + (-EllipticE[x, m] + Sqrt[1 - m*Sin[x]^2]*Tan[x])/(1 - m), -Pi < Arg[1 - m] < Pi && m != 1 && (-1/2*Pi < Re[x] < Pi/2 || (Re[x] == -1/2*Pi && Im[x] > 0) || (Re[x] == Pi/2 && Im[x] < 0))}, {(Log[Sec[x]*(1 + Sin[x])] + Sec[x]*Tan[x])/2, m == 1 && (-1/2*Pi < Re[x] < Pi/2 || (Re[x] == -1/2*Pi && Im[x] > 0) || (Re[x] == Pi/2 && Im[x] < 0))}, {EllipticF[x, m] + (-EllipticE[x, m] + Sqrt[1 - m*Sin[x]^2]*Tan[x])/(1 - m), Im[m] == 0 && Re[m] > 1 && (-1/2*Pi < Re[x] < Pi/2 || (Re[x] == -1/2*Pi && Im[x] > 0) || (Re[x] == Pi/2 && Im[x] < 0)) && Arg[-1 + m*Sin[x]^2] != 0}}, ComplexInfinity]",
    ),
    ("EllipticPi[n,x,1.]", "EllipticPi[n, x, 1.]"),
    ("EllipticPi[n,1.]", "ComplexInfinity"),
    ("EllipticPi[-1,1]", "ComplexInfinity"),
    ("EllipticPi[1,1]", "ComplexInfinity"),
    ("EllipticPi[1,0]", "ComplexInfinity"),
    ("EllipticPi[0,1]", "ComplexInfinity"),
    ("EllipticPi[x,y,0]", "EllipticPi[x, y, 0]"),
    ("EllipticPi[0.5,3.1,0.9]", "7.975258589207779"),
    ("EllipticPi[0.5,1.5,0.99]", "4.847462325774389"),
    ("EllipticPi[100.,1.5,0.99]", "-0.02035860863727819"),
    ("EllipticPi[-100.,-20.]", "0.12577872654235275"),
    (
      "EllipticPi[0.4,-4.+I]",
      "1.231078894603778 + 0.07967122403225865*I",
    ),
    (
      "EllipticPi[1/2,2,1/2]",
      "2*(EllipticE[2, 1/2] - (Cos[2]*Sin[2])/(2*Sqrt[1 - Sin[2]^2/2]))",
    ),
    ("EllipticPi[1,2,1/2]", "ComplexInfinity"),
    (
      "EllipticPi[2,1/3,2]",
      "-EllipticE[1/3, 2] + (2*Cos[1/3]*Sin[1/3])/Sqrt[1 - 2*Sin[1/3]^2]",
    ),
    ("EllipticPi[2,1,2]", "ComplexInfinity"),
    (
      "EllipticPi[1,Pi/4,1/2]",
      "2*(Sqrt[3]/2 - EllipticE[Pi/4, 1/2]) + EllipticF[Pi/4, 1/2]",
    ),
    (
      "EllipticPi[1,Pi/4,m]",
      "Piecewise[{{(Sqrt[1 - m/2] - EllipticE[Pi/4, m])/(1 - m) + EllipticF[Pi/4, m], -Pi < Arg[1 - m] < Pi && m != 1}, {(Sqrt[2] + Log[Sqrt[2]*(1 + 1/Sqrt[2])])/2, m == 1}, {(Sqrt[1 - m/2] - EllipticE[Pi/4, m])/(1 - m) + EllipticF[Pi/4, m], Im[m] == 0 && Re[m] > 1 && Arg[-1 + m/2] != 0}}, ComplexInfinity]",
    ),
    ("EllipticPi[1/2,Pi/2,0]", "Pi/Sqrt[2]"),
    ("EllipticPi[1,Pi/2,m]", "ComplexInfinity"),
    (
      "EllipticPi[1,x,1]",
      "Piecewise[{{(Log[Sec[x]*(1 + Sin[x])] + Sec[x]*Tan[x])/2, -1/2*Pi < Re[x] < Pi/2 || (Re[x] == -1/2*Pi && Im[x] > 0) || (Re[x] == Pi/2 && Im[x] < 0)}}, ComplexInfinity]",
    ),
    (
      "EllipticPi[1,x,0]",
      "Piecewise[{{Tan[x], -1/2*Pi < Re[x] < Pi/2 || (Re[x] == Pi/2 && Im[x] < 0) || (Re[x] == -1/2*Pi && Im[x] > 0)}}, ComplexInfinity]",
    ),
    ("EllipticPi[1,1,0]", "Tan[1]"),
    (
      "EllipticPi[1,I,m]",
      "Piecewise[{{EllipticF[I, m] + (-EllipticE[I, m] + I*Sqrt[1 + m*Sinh[1]^2]*Tanh[1])/(1 - m), -Pi < Arg[1 - m] < Pi && m != 1}, {(Log[Sech[1]*(1 + I*Sinh[1])] + I*Sech[1]*Tanh[1])/2, m == 1}, {EllipticF[I, m] + (-EllipticE[I, m] + I*Sqrt[1 + m*Sinh[1]^2]*Tanh[1])/(1 - m), Im[m] == 0 && Re[m] > 1 && Arg[-1 - m*Sinh[1]^2] != 0}}, ComplexInfinity]",
    ),
    (
      "EllipticPi[1,x+y,1/2]",
      "Piecewise[{{EllipticF[x + y, 1/2] + 2*(-EllipticE[x + y, 1/2] + Sqrt[1 - Sin[x + y]^2/2]*Tan[x + y]), -1/2*Pi < Re[x + y] < Pi/2 || (Re[x + y] == -1/2*Pi && Im[x + y] > 0) || (Re[x + y] == Pi/2 && Im[x + y] < 0)}}, ComplexInfinity]",
    ),
  ]);
}

#[test]
fn elliptic_integral_values() {
  // (Last digits differ.)
  for (code, expected) in [
    (
      "EllipticPi[1.5,3.]",
      "1.440630976974622 - 0.6065674466713321*I",
    ),
    (
      "EllipticPi[4.,3.]",
      "-0.16330792654836324 + 1.347811768544829*I",
    ),
    (
      "EllipticPi[20.,3.]",
      "-0.027339773246401734 + 0.12242504467383429*I",
    ),
    (
      "EllipticPi[0.5,1.,3.]",
      "1.1016952838057328 - 0.9501456447260211*I",
    ),
    (
      "EllipticPi[-1.5,1.2,3.]",
      "0.8090875345761269 - 0.5143594998777415*I",
    ),
    (
      "EllipticPi[0.5,2.,3.]",
      "1.1016952838057328 - 2.35618118324565*I",
    ),
    (
      "EllipticPi[1.5,1.,3.]",
      "1.440630976974622 - 2.3629880060897417*I",
    ),
    (
      "EllipticPi[5.,1.,3.]",
      "-0.12449696592699327 + 0.6758029513269362*I",
    ),
    ("EllipticPi[5.,1.,-3.]", "0.27826682918034906"),
    (
      "EllipticPi[0.5,1.+I,0.3]",
      "0.40703215028590173 + 1.2866196303305748*I",
    ),
    (
      "EllipticPi[0.5+I,0.3]",
      "1.3530331145295953 + 0.8841558700472353*I",
    ),
    (
      "EllipticPi[0.5+I,1.,0.3]",
      "1.0198722461713443 + 0.34854861821006816*I",
    ),
    (
      "EllipticPi[0.5,0.3+I]",
      "2.0359774509247615 + 0.6019864627239386*I",
    ),
    (
      "EllipticPi[2.5,0.3+I]",
      "0.12173231758234324 - 0.2919592417509508*I",
    ),
    (
      "EllipticPi[2.5,3.-I]",
      "1.3699498872978229 + 0.41668868993559527*I",
    ),
    (
      "EllipticPi[0.5,1.,0.3+I]",
      "1.163456706426886 + 0.1864928596037241*I",
    ),
    ("CarlsonRJ[1.,2.,3.,-1.]", "-0.09324045243867608"),
    ("CarlsonRJ[0.,2.,3.,-1.]", "-0.873288980253352"),
    ("CarlsonRJ[2.,2.,2.,-5.]", "-0.20642907569705468"),
    (
      "CarlsonRJ[1.,2.,3.,1.+I]",
      "0.4278099241235635 - 0.20771995541673519*I",
    ),
    (
      "CarlsonRJ[1.,2.+I,3.,1.]",
      "0.5358833138451463 - 0.08429865786660361*I",
    ),
    (
      "CarlsonRC[-1.,2.]",
      "0.9068996821171089 - 0.38017299815047306*I",
    ),
    (
      "CarlsonRC[1.+I,2.]",
      "0.7519773565861121 - 0.08962496312451734*I",
    ),
    ("CarlsonRJ[0.3,0.2,0.1,0.4]", "7.584662876718982"),
    ("CarlsonRJ[3.,2.,1.,-0.5]", "0.20722001115872152"),
    ("EllipticPi[0.999,1.5,0.2]", "14.640030304933887"),
    ("EllipticPi[-100.,1.5,-7.]", "0.13756925024980307"),
    (
      "EllipticPi[1.2,1.3,1.1]",
      "-5.370705020251918 + 4.85616229774084*I",
    ),
    (
      "EllipticPi[1.05,1.3,1.1]",
      "17.590098005462966 - 12.781054986631355*I",
    ),
    (
      "EllipticPi[1.05,4.,1.1]",
      "36.63490386668659 - 1.5331576651703507*I",
    ),
    (
      "EllipticPi[1.05,-4.,1.1]",
      "-36.63490386668659 + 1.5331576651703507*I",
    ),
    (
      "EllipticPi[-0.5,-4.,2.1]",
      "-3.383876534833861 + 2.2581477098449096*I",
    ),
    (
      "EllipticPi[I,2.]",
      "1.798761921875125 - 0.5555274441407522*I",
    ),
    (
      "EllipticPi[-2.+I,-3.]",
      "0.6624239566824547 + 0.08960508343148985*I",
    ),
    (
      "EllipticPi[-2.+I,2.,-3.]",
      "0.7314805273875405 + 0.11210748940188517*I",
    ),
    (
      "EllipticPi[-2.+I,2.+3I,-3.+I]",
      "0.5853909449740194 + 0.24583055685558788*I",
    ),
    (
      "EllipticPi[0.2-3I,1.4,4.+I]",
      "1.0614030385235265 + 0.03303940027320729*I",
    ),
    (
      "EllipticPi[5.-3I,4.+I]",
      "0.9668505994563188 - 0.8984143532890171*I",
    ),
    (
      "EllipticPi[0.4,4.+I]",
      "0.9881266201800178 + 1.2608088181721773*I",
    ),
    (
      "EllipticPi[1.4,-4.-I]",
      "0.42766274712630103 + 0.008611597454206912*I",
    ),
    ("EllipticPi[0.3,1.1 I,0.4]", "0. + 0.8990207517479089*I"),
    ("EllipticPi[0.3,1.1 I,2.4]", "0. + 0.7384713789271282*I"),
    ("EllipticPi[3.,1.1 I,0.4]", "0. + 0.5716192523537764*I"),
    (
      "EllipticPi[3.+I,2.4,0.4]",
      "-0.4224540348606479 + 1.5176408374092976*I",
    ),
    (
      "CarlsonRF[1.,2.,-3.]",
      "0.7422062367111933 - 0.5499964467091226*I",
    ),
    (
      "CarlsonRF[1.,2.,3.+I]",
      "0.7194232678257978 - 0.04685837157471072*I",
    ),
    (
      "CarlsonRD[1.,2.,-3.]",
      "-0.49943754161740134 - 0.014687402283697661*I",
    ),
    (
      "CarlsonRD[1.,2.+I,3.]",
      "0.2803811598159146 - 0.03917326231462634*I",
    ),
    (
      "CarlsonRD[1.,-2.,3.]",
      "0.2536554588670974 - 0.3435168220752829*I",
    ),
    (
      "CarlsonRG[1.,2.,-3.]",
      "0.5514824503245477 + 0.4657043872121463*I",
    ),
    (
      "CarlsonRG[1.,2.,3.+I]",
      "1.4080398247172072 + 0.1083261935491263*I",
    ),
    ("CarlsonRF[-1.,-2.,-3.]", "0. - 0.7269459354689082*I"),
    (
      "CarlsonRJ[-1.,-2.,-3.,1.]",
      "-0.9619123726213984 - 0.09324045243867647*I",
    ),
    (
      "CarlsonRC[2.,1.+I]",
      "0.7777859692044738 - 0.19832484993428767*I",
    ),
    (
      "CarlsonRC[0.,1.+I]",
      "1.2203312255379457 - 0.5054777442051973*I",
    ),
  ] {
    assert_eq!(
      interpret(&format!("Abs[{code} - ({expected})] < 10^-12")).unwrap(),
      "True",
      "{code}"
    );
  }
}

#[test]
fn partitions_dates_and_subset_positions() {
  check(&[
    ("KroneckerDelta[a,b,c]", "KroneckerDelta[a, b, c]"),
    ("KroneckerDelta[c,a,1]", "KroneckerDelta[1, a, c]"),
    ("KroneckerDelta[1,2,x]", "0"),
    ("KroneckerDelta[x,x,y]", "KroneckerDelta[x, x, y]"),
    ("KroneckerDelta[{1,2},1]", "KroneckerDelta[1, {1, 2}]"),
    ("KroneckerDelta[{},1]", "KroneckerDelta[1, {}]"),
    ("KroneckerDelta[\"a\",\"b\"]", "0"),
    ("KroneckerDelta[None,1]", "KroneckerDelta[1, None]"),
    ("KroneckerDelta[{1},{1},2]", "KroneckerDelta[2, {1}, {1}]"),
    ("SubsetPosition[{a,b,c},{b,c},1]", "{{2, 3}}"),
    ("SubsetPosition[{a,b,a,b},{a,b},2]", "{{1, 2}, {1, 4}}"),
    ("SubsetPosition[{a,b},{c},1]", "{}"),
    (
      "MaxDate[<|\"a\"->DateObject[{2020,1,1}],\"b\"->DateObject[{2021,1,1}]|>]",
      "DateObject[{2021, 1, 1}, \"Day\"]",
    ),
    ("MinDate[{3,1,2}]", "1"),
    ("MaxDate[{3,1,2}]", "3"),
    ("MinDate[<|\"a\"->3,\"b\"->1|>]", "1"),
    ("Derivative[f]", "Derivative[f]"),
    ("Derivative[1,0]", "Derivative[1, 0]"),
    ("Enclose[5,f]", "5"),
    ("Enclose[5,f,g]", "5"),
    ("Enclose[a,b,c]", "a"),
    ("RamanujanTauL[2+I]", "RamanujanTauL[2 + I]"),
    ("ConnesWindow[0,2]", "1"),
    ("ConnesWindow[1/4,2]", "225/256"),
    ("ConnesWindow[x,a]", "ConnesWindow[x, a]"),
    ("ConnesWindow[1/2]", "0"),
    ("ConnesWindow[1,2]", "0"),
    ("ConnesWindow[0.3,2]", "0.8281000000000001"),
    ("DatePlus[{2020,1,1},1]", "{2020, 1, 2}"),
    ("DatePlus[2.5,1]", "86402.5"),
    ("IntegerPartitions[1/2]", "{}"),
    ("LatticeReduce[x]", "LatticeReduce[x]"),
    ("NorlundB[x,2]", "NorlundB[x, 2]"),
    ("NorlundB[3,x]", "x^2/8 - x^3/8"),
    ("NorlundB[2,x,y]", "-1/12*x + x^2/4 - x*y + y^2"),
    ("DeleteDuplicatesBy[f[1,2,1],EvenQ]", "f[1, 2]"),
    ("DeleteDuplicatesBy[x^2,f]", "x^2"),
    ("KroneckerDelta[1,{1,2}]", "KroneckerDelta[1, {1, 2}]"),
    ("KroneckerDelta[{1,2},{1,2}]", "1"),
    ("KroneckerDelta[{1,2},{1,3}]", "0"),
    ("KroneckerDelta[{1,2},{1}]", "0"),
    ("KroneckerDelta[{1,2},x]", "KroneckerDelta[x, {1, 2}]"),
    ("KroneckerDelta[2,3,{1}]", "0"),
    ("KroneckerDelta[{x},{y}]", "KroneckerDelta[{x}, {y}]"),
    (
      "KroneckerDelta[{1,{2}},{1,2}]",
      "KroneckerDelta[{1, 2}, {1, {2}}]",
    ),
    ("KroneckerDelta[{},{}]", "1"),
    ("KroneckerDelta[{}]", "KroneckerDelta[{}]"),
    (
      "KroneckerDelta[{1,2},\"a\"]",
      "KroneckerDelta[\"a\", {1, 2}]",
    ),
    (
      "KroneckerDelta[{1,2},{3,4},5]",
      "KroneckerDelta[5, {1, 2}, {3, 4}]",
    ),
    ("DiscreteDelta[{1,2}]", "DiscreteDelta[{1, 2}]"),
    ("DiscreteDelta[{0}]", "DiscreteDelta[{0}]"),
    (
      "MaxDate[<|\"a\"->\"2020-01-01\",\"b\"->\"2021-01-01\"|>]",
      "\"2021-01-01\"",
    ),
    (
      "MinDate[<|\"a\"->{2020,1,1},\"b\"->{2021,1,1}|>]",
      "{2020, 1, 1}",
    ),
    ("MaxDate[{{2020,1,1},{2021,1,1}}]", "{2021, 1, 1}"),
    ("SubsetPosition[{a,b,a,b},{a,b},0]", "{}"),
    (
      "SubsetPosition[{a,b,a,b},{a,b},Infinity]",
      "{{1, 2}, {1, 4}, {3, 2}, {3, 4}}",
    ),
    (
      "SubsetPosition[{a,b,a,b},{a,b},3]",
      "{{1, 2}, {1, 4}, {3, 2}}",
    ),
    (
      "SubsetPosition[{a,b,a,b},{a,b},1,Overlaps->False]",
      "{{1, 2}}",
    ),
    (
      "SubsetPosition[{1,2,3,4},{_?EvenQ,_?OddQ},3]",
      "{{2, 1}, {2, 3}, {4, 1}}",
    ),
    (
      "SubsetPosition[{1,2,3,4},{_,_},4]",
      "{{1, 2}, {1, 3}, {1, 4}, {2, 3}}",
    ),
    ("IntegerPartitions[1/2,2]", "{}"),
    (
      "IntegerPartitions[1/2,All,{1/4,1/6}]",
      "{{1/6, 1/6, 1/6}, {1/4, 1/4}}",
    ),
    ("IntegerPartitions[-1/2]", "{}"),
    ("IntegerPartitions[{3,4}]", "IntegerPartitions[{3, 4}]"),
    ("IntegerPartitions[3.]", "IntegerPartitions[3.]"),
    ("IntegerPartitions[Pi,2]", "IntegerPartitions[Pi, 2]"),
    (
      "LatticeReduce[{{1/2,1/3},{1,2}}]",
      "{{1/2, 1/3}, {-1/2, 1}}",
    ),
    ("LatticeReduce[{{1,2},{2,4}}]", "{{1, 2}}"),
    ("LatticeReduce[{{}}]", "LatticeReduce[{{}}]"),
    ("LatticeReduce[{{0,0},{0,0}}]", "{}"),
    ("LatticeReduce[\"a\"]", "LatticeReduce[\"a\"]"),
    ("NorlundB[\"a\",2]", "NorlundB[\"a\", 2]"),
    ("NorlundB[f[x],2]", "NorlundB[f[x], 2]"),
    ("NorlundB[Pi,3]", "NorlundB[Pi, 3]"),
    ("NorlundB[2,2.5]", "1.3541666666666667"),
    ("NorlundB[2,1/2]", "1/48"),
    ("Derivative[1,2][f]", "Derivative[1, 2][f]"),
    ("DeleteDuplicatesBy[a+b,f]", "a + b"),
    ("DeleteDuplicatesBy[a b c,1&]", "a"),
    ("DatePlus[0,1]", "86400"),
    ("DatePlus[100,{2,\"Month\"}]", "5097700"),
    ("DatePlus[1/2,1]", "172801/2"),
    ("FrobeniusNumber[{2,x}]", "FrobeniusNumber[{2, x}]"),
    ("FrobeniusNumber[{2.5}]", "FrobeniusNumber[{2.5}]"),
    ("TakeDrop[{1,2,3},2.5]", "TakeDrop[{1, 2, 3}, 2.5]"),
    ("PermutationList[{2,1}]", "{2, 1}"),
    ("Drop[\"abc\",1]", "Drop[\"abc\", 1]"),
    ("SurfaceArea[x]", "SurfaceArea[x]"),
    (
      "KernelMixtureDistribution[f[x]]",
      "KernelMixtureDistribution[f[x]]",
    ),
    (
      "SmoothKernelDistribution[{1,\"b\"}]",
      "SmoothKernelDistribution[{1, \"b\"}]",
    ),
    ("CircularArcThrough[f[x]]", "CircularArcThrough[f[x]]"),
    ("FindThreshold[{x,1}]", "FindThreshold[{x, 1}]"),
    ("FindThreshold[f[x]]", "FindThreshold[f[x]]"),
    ("PeakDetect[{}]", "{}"),
    ("PeakDetect[\"a\"]", "PeakDetect[\"a\"]"),
    ("PeakDetect[f[x]]", "PeakDetect[f[x]]"),
    ("PermutationList[{}]", "{}"),
    ("FrobeniusNumber[2.5]", "FrobeniusNumber[2.5]"),
    (
      "SurfaceArea[{{1,2},{3,4}}]",
      "SurfaceArea[{{1, 2}, {3, 4}}]",
    ),
    ("RegionEqual[x,y]", "RegionEqual[x, y]"),
    ("BoundedRegionQ[1]", "False"),
    ("BoundedRegionQ[{1,2}]", "False"),
    ("LyapunovSolve[x,{{1}}]", "LyapunovSolve[x, {{1}}]"),
    ("Simplify[x,x]", "True"),
    ("Simplify[{x,y},x]", "{True, y}"),
    ("Simplify[!x,x]", "False"),
    ("Simplify[x&&y,x]", "y"),
    ("Simplify[f[x],x]", "f[True]"),
    ("Simplify[y,x]", "y"),
    ("FullSimplify[x||y,x]", "True"),
    ("Refine[x,x]", "True"),
    (
      "SubsetPosition[{1,2,3,4},{_?EvenQ,_?OddQ}]",
      "{{2, 1}, {2, 3}, {4, 1}, {4, 3}}",
    ),
    (
      "SubsetPosition[{1,2,3,4},{_?OddQ,_?EvenQ}]",
      "{{1, 2}, {1, 4}, {3, 2}, {3, 4}}",
    ),
    ("SubsetPosition[{3,1,2},{2,1}]", "{{3, 2}}"),
    (
      "SubsetCases[{1,2,3,4},{_?EvenQ,_?OddQ}]",
      "{{2, 1}, {4, 3}}",
    ),
    ("IntegerPartitions[6,All,{3,2}]", "{{2, 2, 2}, {3, 3}}"),
    (
      "IntegerPartitions[1,All,{1/2,1/3}]",
      "{{1/3, 1/3, 1/3}, {1/2, 1/2}}",
    ),
    (
      "IntegerPartitions[1,All,{1/2,1/3,1/6}]",
      "{{1/6, 1/6, 1/6, 1/6, 1/6, 1/6}, {1/6, 1/6, 1/6, 1/6, 1/3}, {1/6, 1/6, 1/6, 1/2}, {1/6, 1/6, 1/3, 1/3}, {1/6, 1/3, 1/2}, {1/3, 1/3, 1/3}, {1/2, 1/2}}",
    ),
    (
      "IntegerPartitions[3/2,All,{1/2,1}]",
      "{{1, 1/2}, {1/2, 1/2, 1/2}}",
    ),
    (
      "IntegerPartitions[5/2,2,{1/2,1,3/2,2}]",
      "{{2, 1/2}, {3/2, 1}}",
    ),
    (
      "IntegerPartitions[1/2,3,{1/6,1/4}]",
      "{{1/4, 1/4}, {1/6, 1/6, 1/6}}",
    ),
    (
      "IntegerPartitions[1,All,{1/6,1/4}]",
      "{{1/4, 1/4, 1/4, 1/4}, {1/4, 1/4, 1/6, 1/6, 1/6}, {1/6, 1/6, 1/6, 1/6, 1/6, 1/6}}",
    ),
    ("LatticeReduce[\"b\"]", "LatticeReduce[\"b\"]"),
    ("LatticeReduce[f[x]]", "LatticeReduce[f[x]]"),
    ("DatePlus[\"2020-01-01\",2]", "\"Fri 3 Jan 2020 00:00:00\""),
    ("DatePlus[0,{1,\"Year\"}]", "31536000"),
    ("DatePlus[2.5,{1,\"Hour\"}]", "3602.5"),
    ("DatePlus[-5,1]", "86395"),
    ("DatePlus[f[x],1]", "DatePlus[f[x], 1]"),
    ("Drop[f[],None]", "f[]"),
    ("Drop[x,UpTo[2]]", "Drop[x, UpTo[2]]"),
    ("RamanujanTauL[I]", "RamanujanTauL[I]"),
    ("RamanujanTauL[1/2]", "RamanujanTauL[1/2]"),
    ("RamanujanTauL[6]", "RamanujanTauL[6]"),
    ("BoundedRegionQ[x]", "False"),
    ("BoundedRegionQ[\"a\"]", "False"),
    ("BoundedRegionQ[f[x]]", "False"),
    ("BoundedRegionQ[{{1,2},{3,4}}]", "False"),
    ("RegionQ[1]", "False"),
    ("DeleteDuplicatesBy[a+b+c,1&]", "a"),
    ("DeleteDuplicatesBy[a*b*c,1&]", "a"),
    ("DeleteDuplicatesBy[Sin[x],f]", "Sin[x]"),
    ("DeleteDuplicatesBy[a==b,1&]", "True"),
    ("DeleteDuplicatesBy[{1,2,3},OddQ]", "{1, 2}"),
    ("TakeDrop[{1,2,3},{}]", "{{}, {1, 2, 3}}"),
    ("TakeDrop[{1,2,3},1/2]", "TakeDrop[{1, 2, 3}, 1/2]"),
    (
      "IntegerPartitions[10,All,{5,2,1}]",
      "{{1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 2}, {1, 1, 1, 1, 1, 1, 2, 2}, {1, 1, 1, 1, 1, 5}, {1, 1, 1, 1, 2, 2, 2}, {1, 1, 1, 2, 5}, {1, 1, 2, 2, 2, 2}, {1, 2, 2, 5}, {2, 2, 2, 2, 2}, {5, 5}}",
    ),
    (
      "IntegerPartitions[10,All,{2,5,1}]",
      "{{1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 2}, {1, 1, 1, 1, 1, 1, 2, 2}, {1, 1, 1, 1, 1, 5}, {1, 1, 1, 1, 2, 2, 2}, {1, 1, 1, 5, 2}, {1, 1, 2, 2, 2, 2}, {1, 5, 2, 2}, {5, 5}, {2, 2, 2, 2, 2}}",
    ),
    ("IntegerPartitions[10,3,{2,5,1,3}]", "{{3, 5, 2}, {5, 5}}"),
    ("IntegerPartitions[10,{3},{2,5,1,3}]", "{{3, 5, 2}}"),
    (
      "IntegerPartitions[10,All,{2,5,1},3]",
      "{{1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 2}, {1, 1, 1, 1, 1, 1, 2, 2}}",
    ),
    (
      "IntegerPartitions[10,All,{2,5,2,1}]",
      "{{1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 2}, {1, 1, 1, 1, 1, 1, 1, 1, 2}, {1, 1, 1, 1, 1, 1, 2, 2}, {1, 1, 1, 1, 1, 1, 2, 2}, {1, 1, 1, 1, 1, 1, 2, 2}, {1, 1, 1, 1, 1, 5}, {1, 1, 1, 1, 2, 2, 2}, {1, 1, 1, 1, 2, 2, 2}, {1, 1, 1, 1, 2, 2, 2}, {1, 1, 1, 1, 2, 2, 2}, {1, 1, 1, 2, 5}, {1, 1, 1, 5, 2}, {1, 1, 2, 2, 2, 2}, {1, 1, 2, 2, 2, 2}, {1, 1, 2, 2, 2, 2}, {1, 1, 2, 2, 2, 2}, {1, 1, 2, 2, 2, 2}, {1, 2, 2, 5}, {1, 2, 5, 2}, {1, 5, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {5, 5}, {2, 2, 2, 2, 2}}",
    ),
    (
      "IntegerPartitions[5,4,{3,-1,2}]",
      "{{2, 2, 2, -1}, {2, 3}, {-1, 3, 3}}",
    ),
    (
      "IntegerPartitions[5,4,{-1,2,3}]",
      "{{3, 3, -1}, {3, 2}, {2, 2, 2, -1}}",
    ),
    (
      "IntegerPartitions[5,4,{0,5,1}]",
      "{{5, 0, 0, 0}, {5, 0, 0}, {5, 0}, {5}}",
    ),
    (
      "IntegerPartitions[10,{2,4,2},{2,5,1}]",
      "{{1, 5, 2, 2}, {5, 5}}",
    ),
    (
      "IntegerPartitions[10,All,{2,5,1},-3]",
      "{{1, 5, 2, 2}, {5, 5}, {2, 2, 2, 2, 2}}",
    ),
  ]);
}

#[test]
fn messages_for_regions_and_data() {
  check_messages(&[
    (
      "SubsetPosition[{a,b,a,b},{a,b},{2}]",
      "SubsetPosition::innf: Non-negative integer or Infinity expected at position 3 in SubsetPosition[{a, b, a, b}, {a, b}, {2}].",
    ),
    (
      "MaxDate[{}]",
      "MaxDate::arg: Argument {} is not a list of date specifications or a recognized data structure with dates.",
    ),
    (
      "MaxDate[{x,1}]",
      "MaxDate::arg: Argument {x, 1} is not a list of date specifications or a recognized data structure with dates.",
    ),
    (
      "DatePlus[x,1]",
      "DatePlus::date: Expression x cannot be interpreted as a date specification.",
    ),
    (
      "IntegerPartitions[x]",
      "IntegerPartitions::rat: Position 1 of IntegerPartitions[x] must be a rational number.",
    ),
    (
      "IntegerPartitions[2.5]",
      "IntegerPartitions::rat: Position 1 of IntegerPartitions[2.5] must be a rational number.",
    ),
    (
      "LatticeReduce[{}]",
      "LatticeReduce::matrix: Argument {} at position 1 is not a nonempty rectangular matrix.",
    ),
    (
      "LatticeReduce[{{1,2},{3}}]",
      "LatticeReduce::matrix: Argument {{1, 2}, {3}} at position 1 is not a nonempty rectangular matrix.",
    ),
    (
      "LatticeReduce[{{a,b},{c,d}}]",
      "LatticeReduce::latm: The matrix contains an entry that is not rational.",
    ),
    (
      "NorlundB[-1,2]",
      "NorlundB::intnm: Non-negative machine-sized integer expected at position 1 in NorlundB[-1, 2].",
    ),
    (
      "DeleteDuplicatesBy[2.5,f]",
      "DeleteDuplicatesBy::normal: Nonatomic expression expected at position 1 in DeleteDuplicatesBy[2.5, f].",
    ),
    (
      "DeleteDuplicatesBy[x,f]",
      "DeleteDuplicatesBy::normal: Nonatomic expression expected at position 1 in DeleteDuplicatesBy[x, f].",
    ),
    (
      "DeleteDuplicatesBy[x->1,EvenQ]",
      "Rule::argr: Rule called with 1 argument; 2 arguments are expected.",
    ),
    (
      "MinDate[<||>]",
      "MinDate::arg: Argument {} is not a list of date specifications or a recognized data structure with dates.",
    ),
    (
      "MaxDate[{\"2020-01-01\",\"x\"}]",
      "MaxDate::arg: Argument {2020-01-01, x} is not a list of date specifications or a recognized data structure with dates.",
    ),
    (
      "MaxDate[{f[x]}]",
      "MaxDate::arg: Argument {f[x]} is not a list of date specifications or a recognized data structure with dates.",
    ),
    (
      "SubsetPosition[{a,b,a,b},{a,b},-1]",
      "SubsetPosition::innf: Non-negative integer or Infinity expected at position 3 in SubsetPosition[{a, b, a, b}, {a, b}, -1].",
    ),
    (
      "SubsetPosition[{a,b,a,b},{a,b},x]",
      "SubsetPosition::innf: Non-negative integer or Infinity expected at position 3 in SubsetPosition[{a, b, a, b}, {a, b}, x].",
    ),
    (
      "SubsetPosition[x,{a,b}]",
      "SubsetPosition::list: List expected at position 1 in SubsetPosition[x, {a, b}].",
    ),
    (
      "SubsetPosition[f[a,b],{a,b}]",
      "SubsetPosition::list: List expected at position 1 in SubsetPosition[f[a, b], {a, b}].",
    ),
    (
      "IntegerPartitions[x,2]",
      "IntegerPartitions::rat: Position 1 of IntegerPartitions[x, 2] must be a rational number.",
    ),
    (
      "IntegerPartitions[I]",
      "IntegerPartitions::rat: Position 1 of IntegerPartitions[I] must be a rational number.",
    ),
    (
      "LatticeReduce[{{1.5,2},{1,2}}]",
      "LatticeReduce::latm: The matrix contains an entry that is not rational.",
    ),
    (
      "LatticeReduce[{x,y}]",
      "LatticeReduce::matrix: Argument {x, y} at position 1 is not a nonempty rectangular matrix.",
    ),
    (
      "NorlundB[I,2]",
      "NorlundB::intnm: Non-negative machine-sized integer expected at position 1 in NorlundB[I, 2].",
    ),
    (
      "NorlundB[-1,2,x]",
      "NorlundB::intnm: Non-negative machine-sized integer expected at position 1 in NorlundB[-1, 2, x].",
    ),
    (
      "DeleteDuplicatesBy[1+I,f]",
      "DeleteDuplicatesBy::normal: Nonatomic expression expected at position 1 in DeleteDuplicatesBy[1 + I, f].",
    ),
    (
      "DatePlus[{},1]",
      "DatePlus::date: Expression {} cannot be interpreted as a date specification.",
    ),
    (
      "DatePlus[{x},1]",
      "DatePlus::date: Expression {x} cannot be interpreted as a date specification.",
    ),
    (
      "CompressedData[x]",
      "CompressedData::string: String expected at position 1 in CompressedData[x].",
    ),
    (
      "CompressedData[\"abc\"]",
      "CompressedData::corrupt: Compressed data \"abc\" is corrupt and does not represent an expression.",
    ),
    (
      "FrobeniusNumber[x]",
      "FrobeniusNumber::coef: The first argument x of FrobeniusNumber should be a nonempty list of positive integers.",
    ),
    (
      "FrobeniusNumber[{}]",
      "FrobeniusNumber::coef: The first argument {} of FrobeniusNumber should be a nonempty list of positive integers.",
    ),
    (
      "TakeDrop[{1,2,3},x]",
      "TakeDrop::seqs: Sequence specification (+n, -n, {+n}, {-n}, {m, n} or {m, n, s}) expected at position 2 in TakeDrop[{1, 2, 3}, x].",
    ),
    (
      "TakeDrop[{1,2,3},I]",
      "TakeDrop::seqs: Sequence specification (+n, -n, {+n}, {-n}, {m, n} or {m, n, s}) expected at position 2 in TakeDrop[{1, 2, 3}, I].",
    ),
    (
      "TakeDrop[{1,2,3},5]",
      "TakeDrop::iseq: Invalid sequence specification 5 for an expression of length 3.",
    ),
    (
      "PermutationList[x]",
      "PermutationList::perm: x is not a valid permutation.",
    ),
    (
      "PermutationList[{1,1}]",
      "PermutationList::permlist: Invalid permutation list {1, 1}.",
    ),
    (
      "PermutationList[Cycles[{{1,2}}],1]",
      "PermutationList::lowlen: Required length 1 is smaller than maximum 2 of support of Cycles[{{1, 2}}].",
    ),
    (
      "Drop[5,1]",
      "Drop::drop: Cannot drop positions 1 through 1 in 5.",
    ),
    (
      "Drop[x,None]",
      "Drop::drop: Cannot drop positions 1 through 0 in x.",
    ),
    (
      "CircularArcThrough[x]",
      "CircularArcThrough::spec: x is not a valid CircularArcThrough specification.",
    ),
    (
      "TreeExpression[x]",
      "TreeExpression::tree: Tree expected at position 1 in TreeExpression[x].",
    ),
    (
      "TreeExpression[{1,2}]",
      "TreeExpression::tree: Tree expected at position 1 in TreeExpression[{1, 2}].",
    ),
    (
      "SurfaceArea[{1,2}]",
      "SurfaceArea::reg: {1, 2} is not a correctly specified region.",
    ),
    (
      "Volume[10]",
      "Volume::reg: 10 is not a correctly specified region.",
    ),
    (
      "Area[10]",
      "Area::reg: 10 is not a correctly specified region.",
    ),
    (
      "ArcLength[10]",
      "ArcLength::reg: 10 is not a correctly specified region.",
    ),
    (
      "RegionMeasure[10]",
      "RegionMeasure::reg: 10 is not a correctly specified region.",
    ),
    (
      "EmpiricalDistribution[x]",
      "EmpiricalDistribution::invldgd: The input data EmpiricalDistribution[x] should be a vector, a matrix or a valid TemporalData object.",
    ),
    (
      "EmpiricalDistribution[f[x]]",
      "EmpiricalDistribution::invldgd: The input data EmpiricalDistribution[f[x]] should be a vector, a matrix or a valid TemporalData object.",
    ),
    (
      "KernelMixtureDistribution[x]",
      "KernelMixtureDistribution::invldgd: The input data KernelMixtureDistribution[x] should be a vector, a matrix or a valid TemporalData object.",
    ),
    (
      "KernelMixtureDistribution[3]",
      "KernelMixtureDistribution::invldgd: The input data KernelMixtureDistribution[3] should be a vector, a matrix or a valid TemporalData object.",
    ),
    (
      "SmoothKernelDistribution[\"a\"]",
      "SmoothKernelDistribution::invldd: The input data SmoothKernelDistribution[a] should be a vector or a matrix of real numbers or a valid TemporalData object.",
    ),
    (
      "SmoothKernelDistribution[{}]",
      "SmoothKernelDistribution::invldd: The input data SmoothKernelDistribution[{}] should be a vector or a matrix of real numbers or a valid TemporalData object.",
    ),
    (
      "CircularArcThrough[1]",
      "CircularArcThrough::spec: 1 is not a valid CircularArcThrough specification.",
    ),
    (
      "CircularArcThrough[{{0,0}}]",
      "CircularArcThrough::indep: CircularArcThrough does not exist for {{0, 0}}.",
    ),
    (
      "FindThreshold[x]",
      "FindThreshold::arg1: The specified argument x should be either an image or an array of machine-sized numbers.",
    ),
    (
      "FindThreshold[\"a\"]",
      "FindThreshold::arg1: The specified argument a should be either an image or an array of machine-sized numbers.",
    ),
    (
      "PeakDetect[x]",
      "PeakDetect::arg: The argument x at position 1 is not a consistent list of real values.",
    ),
    (
      "PeakDetect[1]",
      "PeakDetect::arg: The argument 1 at position 1 is not a consistent list of real values.",
    ),
    (
      "KendallTauTest[x]",
      "KendallTauTest::argtu: KendallTauTest called with 1 argument; 2 or 3 arguments are expected.",
    ),
    (
      "KendallTauTest[1]",
      "KendallTauTest::argtu: KendallTauTest called with 1 argument; 2 or 3 arguments are expected.",
    ),
    (
      "PermutationList[\"a\"]",
      "PermutationList::perm: a is not a valid permutation.",
    ),
    (
      "PermutationList[5]",
      "PermutationList::perm: 5 is not a valid permutation.",
    ),
    (
      "PermutationList[{1,3}]",
      "PermutationList::permlist: Invalid permutation list {1, 3}.",
    ),
    (
      "FrobeniusNumber[\"a\"]",
      "FrobeniusNumber::coef: The first argument a of FrobeniusNumber should be a nonempty list of positive integers.",
    ),
    (
      "FrobeniusNumber[-1]",
      "FrobeniusNumber::coef: The first argument -1 of FrobeniusNumber should be a nonempty list of positive integers.",
    ),
    (
      "SurfaceArea[\"a\"]",
      "SurfaceArea::reg: a is not a correctly specified region.",
    ),
    (
      "Volume[{1,2}]",
      "Volume::reg: {1, 2} is not a correctly specified region.",
    ),
    (
      "Volume[\"a\"]",
      "Volume::reg: a is not a correctly specified region.",
    ),
    (
      "Area[{1,2}]",
      "Area::reg: {1, 2} is not a correctly specified region.",
    ),
    (
      "Area[\"a\"]",
      "Area::reg: a is not a correctly specified region.",
    ),
    (
      "ArcLength[{1,2}]",
      "ArcLength::reg: {1, 2} is not a correctly specified region.",
    ),
    (
      "RegionMeasure[{1,2}]",
      "RegionMeasure::reg: {1, 2} is not a correctly specified region.",
    ),
    (
      "RegionMeasure[\"a\"]",
      "RegionMeasure::reg: a is not a correctly specified region.",
    ),
    (
      "RegionMember[1,{1,2}]",
      "RegionMember::reg: 1 is not a correctly specified region.",
    ),
    (
      "RegionEqual[1,2]",
      "RegionEqual::reg: 1 is not a correctly specified region.",
    ),
    (
      "RegionEqual[Disk[],2]",
      "RegionEqual::reg: 2 is not a correctly specified region.",
    ),
    (
      "RegionWithin[1,2]",
      "RegionWithin::reg: 1 is not a correctly specified region.",
    ),
    (
      "RegionDisjoint[1,2]",
      "RegionDisjoint::reg: 1 is not a correctly specified region.",
    ),
    (
      "RegionBoundary[1]",
      "RegionBoundary::reg: 1 is not a correctly specified region.",
    ),
    (
      "RegionBoundary[{1,2}]",
      "RegionBoundary::reg: {1, 2} is not a correctly specified region.",
    ),
    (
      "RegionCentroid[1]",
      "RegionCentroid::reg: 1 is not a correctly specified region.",
    ),
    (
      "RegionCentroid[{1,2}]",
      "RegionCentroid::reg: {1, 2} is not a correctly specified region.",
    ),
    (
      "RegionDimension[1]",
      "RegionDimension::reg: 1 is not a correctly specified region.",
    ),
    (
      "RegionBounds[1]",
      "RegionBounds::reg: 1 is not a correctly specified region.",
    ),
    (
      "RegionBounds[{1,2}]",
      "RegionBounds::reg: {1, 2} is not a correctly specified region.",
    ),
    (
      "RegionSymmetricDifference[1,2]",
      "RegionSymmetricDifference::reg: 1 is not a correctly specified region.",
    ),
    (
      "RegionUnion[1,2]",
      "RegionUnion::reg: 1 is not a correctly specified region.",
    ),
    (
      "RegionIntersection[1,2]",
      "RegionIntersection::reg: 1 is not a correctly specified region.",
    ),
    (
      "RegionDifference[1,2]",
      "RegionDifference::reg: 1 is not a correctly specified region.",
    ),
    (
      "BoundaryDiscretizeRegion[1]",
      "BoundaryDiscretizeRegion::regp: A correctly specified region expected at position 1 of BoundaryDiscretizeRegion[1].",
    ),
    (
      "BoundaryDiscretizeRegion[{1,2}]",
      "BoundaryDiscretizeRegion::regp: A correctly specified region expected at position 1 of BoundaryDiscretizeRegion[{1, 2}].",
    ),
    (
      "DiscretizeRegion[1]",
      "DiscretizeRegion::regp: A correctly specified region expected at position 1 of DiscretizeRegion[1].",
    ),
    (
      "DiscretizeRegion[{1,2}]",
      "DiscretizeRegion::regp: A correctly specified region expected at position 1 of DiscretizeRegion[{1, 2}].",
    ),
    (
      "RegionNearest[1,{1,2}]",
      "RegionNearest::regp: A correctly specified region expected at position 1 of RegionNearest[1, {1, 2}].",
    ),
    (
      "RegionConvert[1,\"Implicit\"]",
      "RegionConvert::reg: 1 is not a correctly specified region.",
    ),
    (
      "RegionMoment[1,{1,2}]",
      "RegionMoment::reg: 1 is not a correctly specified region.",
    ),
    (
      "MomentOfInertia[1]",
      "MomentOfInertia::reg: 1 is not a correctly specified region.",
    ),
    (
      "Perimeter[1]",
      "Perimeter::reg: 1 is not a correctly specified region.",
    ),
    (
      "Perimeter[{1,2}]",
      "Perimeter::reg: {1, 2} is not a correctly specified region.",
    ),
    (
      "TriangulateMesh[1]",
      "TriangulateMesh::reg: TriangulateMesh[1] is not a correctly specified region.",
    ),
    (
      "Drop[5,None]",
      "Drop::drop: Cannot drop positions 1 through 0 in 5.",
    ),
    (
      "Drop[\"abc\",None]",
      "Drop::drop: Cannot drop positions 1 through 0 in abc.",
    ),
    (
      "Take[5,None]",
      "Take::take: Cannot take positions 1 through 0 in 5.",
    ),
    (
      "Take[\"abc\",1]",
      "Take::take: Cannot take positions 1 through 1 in abc.",
    ),
    (
      "LyapunovSolve[{1,2,3},x]",
      "LyapunovSolve::matsq: Argument {1, 2, 3} at position 1 is not a nonempty square matrix.",
    ),
    (
      "LyapunovSolve[5,{{1}}]",
      "LyapunovSolve::matsq: Argument 5 at position 1 is not a nonempty square matrix.",
    ),
    (
      "CompressedData[x,1]",
      "CompressedData::string: String expected at position 1 in CompressedData[x, 1].",
    ),
    (
      "CompressedData[\"a\",1]",
      "CompressedData::corrupt: Compressed data \"a\" is corrupt and does not represent an expression.",
    ),
    (
      "Simplify[{x,0,1},0]",
      "Simplify::bass: 0 is not a well-formed assumption.",
    ),
    (
      "FrobeniusNumber[y]",
      "FrobeniusNumber::coef: The first argument y of FrobeniusNumber should be a nonempty list of positive integers.",
    ),
    (
      "LatticeReduce[2]",
      "LatticeReduce::matrix: Argument 2 at position 1 is not a nonempty rectangular matrix.",
    ),
    (
      "SmoothKernelDistribution[g[x]]",
      "SmoothKernelDistribution::invldd: The input data SmoothKernelDistribution[g[x]] should be a vector or a matrix of real numbers or a valid TemporalData object.",
    ),
    (
      "EmpiricalDistribution[g[x]]",
      "EmpiricalDistribution::invldgd: The input data EmpiricalDistribution[g[x]] should be a vector, a matrix or a valid TemporalData object.",
    ),
    (
      "DatePlus[I,1]",
      "DatePlus::date: Expression I cannot be interpreted as a date specification.",
    ),
    (
      "Drop[\"abc\",2]",
      "Drop::drop: Cannot drop positions 1 through 2 in abc.",
    ),
    (
      "Take[\"abc\",None]",
      "Take::take: Cannot take positions 1 through 0 in abc.",
    ),
    (
      "Drop[x,{1,2}]",
      "Drop::drop: Cannot drop positions 1 through 2 in x.",
    ),
    (
      "CompressedData[3,2]",
      "CompressedData::string: String expected at position 1 in CompressedData[3, 2].",
    ),
    (
      "TakeDrop[{1,2,3},{1,2,3,4}]",
      "TakeDrop::seqs: Sequence specification (+n, -n, {+n}, {-n}, {m, n} or {m, n, s}) expected at position 2 in TakeDrop[{1, 2, 3}, {1, 2, 3, 4}].",
    ),
    (
      "TakeDrop[{1,2,3},{x}]",
      "TakeDrop::seqs: Sequence specification (+n, -n, {+n}, {-n}, {m, n} or {m, n, s}) expected at position 2 in TakeDrop[{1, 2, 3}, {x}].",
    ),
  ]);
}

#[test]
fn polynomials_colors_and_permutations() {
  check(&[
    ("PolynomialQ[{a,b}]", "False"),
    ("PolynomialQ[{a,b},a]", "False"),
    ("PolynomialQ[x]", "True"),
    ("PolynomialQ[x^2+1]", "True"),
    ("PolynomialQ[x^2,x]", "True"),
    ("PolynomialQ[\"a\"]", "True"),
    ("PolynomialQ[\"a\",x]", "True"),
    ("PolynomialQ[x->1,x]", "False"),
    ("PolynomialQ[x->1]", "True"),
    ("PolynomialQ[x==1,x]", "False"),
    ("PolynomialQ[True,x]", "True"),
    ("PolynomialQ[f[x],x]", "False"),
    ("PolynomialQ[f[x]]", "True"),
    ("PolynomialQ[Sin[x]]", "True"),
    ("PolynomialQ[Sqrt[x]]", "True"),
    ("PolynomialQ[1/x]", "False"),
    ("PolynomialQ[x^n,x]", "False"),
    ("PolynomialQ[x^a+y,{x,y}]", "False"),
    ("PolynomialQ[Infinity,x]", "True"),
    ("PolynomialQ[2.5]", "True"),
    ("ExtendedGCD[3]", "{3, {1}}"),
    ("ExtendedGCD[-3]", "{3, {-1}}"),
    ("ExtendedGCD[0]", "{0, {0}}"),
    ("ExtendedGCD[4,6]", "{2, {-1, 1}}"),
    ("ExtendedGCD[4,6,9]", "{1, {4, -4, 1}}"),
    ("ExtendedGCD[-4,6]", "{2, {1, 1}}"),
    ("ExtendedGCD[0,0]", "{0, {0, 0}}"),
    ("ExtendedGCD[{4,6},9]", "{{1, {-2, 1}}, {3, {-1, 1}}}"),
    ("ExtendedGCD[]", "{0, {}}"),
    ("ExtendedGCD[x]", "ExtendedGCD[x]"),
    ("SurvivalFunction[3,x]", "SurvivalFunction[3, x]"),
    ("SurvivalFunction[x,2]", "SurvivalFunction[x, 2]"),
    (
      "SurvivalFunction[NormalDistribution[],x]",
      "Erfc[x/Sqrt[2]]/2",
    ),
    ("HazardFunction[3,x]", "HazardFunction[3, x]"),
    (
      "InverseSurvivalFunction[3,1/2]",
      "InverseSurvivalFunction[3, 1/2]",
    ),
    ("CDF[3,x]", "CDF[3, x]"),
    ("PDF[3,x]", "PDF[3, x]"),
    ("SquareFreeQ[12,x]", "True"),
    ("SquareFreeQ[x^2,{x,1}]", "False"),
    ("SquareFreeQ[-1]", "True"),
    ("SquareFreeQ[0]", "False"),
    ("SquareFreeQ[1]", "True"),
    ("SquareFreeQ[4,{}]", "SquareFreeQ[4, {}]"),
    ("SquareFreeQ[1/4]", "False"),
    ("SquareFreeQ[x^2 y,y]", "True"),
    ("HornerForm[3]", "3"),
    ("HornerForm[I]", "I"),
    ("HornerForm[3,x]", "3"),
    ("HornerForm[I,x]", "I"),
    ("HornerForm[a,x,y]", "a"),
    ("HornerForm[3,2]", "3"),
    ("HornerForm[1/2,1/2,x]", "1/2"),
    ("DifferenceDelta[5]", "5"),
    ("DifferenceDelta[x]", "x"),
    ("DifferenceDelta[f[x]]", "f[x]"),
    ("DifferenceDelta[Infinity,x]", "0"),
    ("DifferenceQuotient[5]", "5"),
    ("DiscreteShift[5]", "5"),
    ("DiscreteRatio[5]", "5"),
    ("BesselK[1/2,x]", "Sqrt[Pi/2]/(E^x*Sqrt[x])"),
    ("BesselK[2.,x]", "BesselK[2., x]"),
    ("SphericalBesselJ[2.,x]", "SphericalBesselJ[2., x]"),
    ("Root[x,1]", "0"),
    ("Root[x^2-2,1]", "-Sqrt[2]"),
    ("Root[f,1]", "0"),
    ("GaussianWindow[3]", "0"),
    ("GaussianWindow[1/4]", "E^(-25/72)"),
    ("GaussianWindow[1/4,x]", "GaussianWindow[1/4, x]"),
    ("GaussianWindow[x,1]", "GaussianWindow[x, 1]"),
    ("GaussianWindow[\"a\",1]", "GaussianWindow[\"a\", 1]"),
    ("HannWindow[3]", "0"),
    ("HannWindow[3,1]", "0"),
    ("KaiserWindow[-3]", "0"),
    ("TukeyWindow[2,x]", "TukeyWindow[2, x]"),
    ("CauchyWindow[2,x]", "0"),
    ("PoissonWindow[2,x]", "0"),
    ("DirichletWindow[2]", "0"),
    ("BartlettWindow[2]", "0"),
    ("BlackmanWindow[-2]", "0"),
    ("ToeplitzMatrix[a,b]", "ToeplitzMatrix[a, b]"),
    ("ToeplitzMatrix[a,2]", "ToeplitzMatrix[a, 2]"),
    ("ToeplitzMatrix[a,{1,2}]", "ToeplitzMatrix[a, {1, 2}]"),
    ("ToeplitzMatrix[\"a\",{1}]", "ToeplitzMatrix[\"a\", {1}]"),
    ("CirclePoints[3,0]", "{}"),
    ("CirclePoints[Infinity]", "CirclePoints[Infinity]"),
    ("CirclePoints[x,2]", "{{x, 0}, {-x, 0}}"),
    ("CirclePoints[0]", "{}"),
    (
      "CirclePoints[2.5]",
      "{{0.9510565162951535, -0.3090169943749474}, {-0.587785252292473, 0.8090169943749475}}",
    ),
    ("LinearSolve[x]", "LinearSolve[x]"),
    ("LinearSolve[\"a\"]", "LinearSolve[\"a\"]"),
    (
      "WeightedAdjacencyGraph[{{1,2}}]",
      "WeightedAdjacencyGraph[{{1, 2}}]",
    ),
    ("Interpolation[{1,2,3,4,5}][2.5]", "2.5"),
    ("PolynomialMod[{}]", "{}"),
    (
      "Lighter[{Red,1},Infinity]",
      "Lighter[{RGBColor[1, 0, 0], 1}, Infinity]",
    ),
    ("Lighter[Red,x]", "Lighter[RGBColor[1, 0, 0], x]"),
    ("Lighter[Red,2]", "RGBColor[1, 1, 1]"),
    ("Permute[{a,b},{2,1}]", "{b, a}"),
    ("Permute[{a,b,c},Cycles[{{1,3}}]]", "{c, b, a}"),
    ("Permute[{},{}]", "{}"),
    ("Permute[{a,b},3]", "Permute[{a, b}, 3]"),
    ("CoefficientList[x^2,\"a\"]", "{x^2}"),
    ("CoefficientList[5,x]", "{5}"),
    ("CoefficientList[x,x+1]", "{x}"),
    ("CoefficientList[f[y],f[y]]", "{0, 1}"),
    ("CoefficientList[x,{}]", "x"),
    ("Region[f]", "Region[f]"),
    ("Hyperplane[{{1,2},{3,4}}]", "Hyperplane[{{1, 2}, {3, 4}}]"),
    ("Hyperplane[{1,2}]", "Hyperplane[{1, 2}, 0]"),
    ("Hyperplane[3]", "Hyperplane[3]"),
    ("Lighter[Red,-1]", "RGBColor[1, 0, 0]"),
    ("Lighter[Blue,3/2]", "RGBColor[1, 1, 1]"),
    ("Darker[Red,2]", "RGBColor[0, 0, 0]"),
    ("Darker[Red,-1]", "RGBColor[1, 0, 0]"),
    ("Darker[Gray,3/2]", "RGBColor[0, 0, 0]"),
    ("Lighter[GrayLevel[0.5],2]", "RGBColor[1, 1, 1]"),
    ("ExtendedGCD[\"a\"]", "ExtendedGCD[\"a\"]"),
    ("ExtendedGCD[\"a\",2]", "ExtendedGCD[\"a\", 2]"),
    ("ExtendedGCD[{4,6}]", "{{4, {1}}, {6, {1}}}"),
    ("ExtendedGCD[I]", "{1, {-I}}"),
    (
      "ExtendedGCD[10^30]",
      "{1000000000000000000000000000000, {1}}",
    ),
    ("CirclePoints[{1,2},3,0]", "{}"),
    ("CirclePoints[{1,2},0]", "{}"),
    ("CirclePoints[x,0]", "{}"),
    ("DifferenceDelta[{a,b}]", "{a, b}"),
    ("DifferenceDelta[Infinity,n]", "0"),
    ("DifferenceDelta[Infinity,{n,2}]", "0"),
    ("DifferenceDelta[ComplexInfinity,n]", "0"),
    ("DifferenceDelta[Indeterminate,n]", "0"),
    ("DiscreteShift[f[x]]", "f[x]"),
    ("DiscreteRatio[f[x]]", "f[x]"),
    ("DiscreteRatio[Infinity,n]", "1"),
    ("DifferenceQuotient[f[x]]", "f[x]"),
    ("CoefficientList[x^2+1,\"a\"]", "{1 + x^2}"),
    ("CoefficientList[a+x,2 x]", "{a + x}"),
    ("CoefficientList[x^2 y,x y]", "{x^2*y}"),
    ("CoefficientList[(x+1)^2+3,x+1]", "{4 + 2*x + x^2}"),
    ("CoefficientList[Sin[x]^2+Sin[x],Sin[x]]", "{0, 1, 1}"),
    ("CoefficientList[Sqrt[x],x]", "{Sqrt[x]}"),
    ("CoefficientList[x^a,x]", "{x^a}"),
    ("CoefficientList[{x,x^2},x]", "{{0, 1}, {0, 0, 1}}"),
    ("CoefficientList[x+y,{x,y+1}]", "{{y}, {1}}"),
    ("CoefficientList[x^2,x^2]", "{0, 1}"),
    ("CoefficientList[x^4+x^2,x^2]", "{0, 1, 1}"),
    ("CoefficientList[0,x]", "{}"),
    ("CoefficientList[0,{x,y}]", "{}"),
    ("CoefficientList[0,{}]", "0"),
    ("CoefficientList[\"a\",x]", "{\"a\"}"),
    ("PolynomialQ[x^(1/3)]", "True"),
    ("PolynomialQ[x^a]", "True"),
    ("PolynomialQ[{1,2}]", "False"),
    ("PolynomialQ[{x},x]", "False"),
    ("PolynomialQ[x==1]", "True"),
    ("PolynomialQ[x+Sin[x]]", "True"),
    ("PolynomialQ[f[x]+x]", "True"),
    ("PolynomialQ[1/x+1]", "False"),
    ("PolynomialQ[1/f[x]]", "False"),
    ("PolynomialQ[Exp[x]]", "True"),
    ("PolynomialQ[2^x]", "True"),
    ("PolynomialQ[x&]", "True"),
    ("PolynomialQ[!x]", "True"),
    ("PolynomialQ[Infinity]", "True"),
    ("PolynomialQ[Indeterminate]", "False"),
    ("PolynomialQ[x&&y]", "True"),
    ("PolynomialQ[x+{1,2}]", "False"),
    ("PolynomialQ[Sqrt[x]+y,{x,y}]", "False"),
    ("PolynomialQ[Sqrt[x]+y,y]", "True"),
    ("PolynomialQ[Sqrt[x]/y]", "False"),
    ("PolynomialQ[f[1/x]]", "True"),
    ("PolynomialQ[Sin[1/x]]", "True"),
    ("Permute[{a,b},{1}]", "{a, b}"),
    ("Permute[{a,b,c},{2,1}]", "{b, a, c}"),
    ("Permute[{a,b},{1,2,3}]", "{a, b}"),
    ("Permute[{a,b},x]", "Permute[{a, b}, x]"),
    ("Permute[{a,b},\"a\"]", "Permute[{a, b}, \"a\"]"),
    ("Permute[{},{1}]", "{}"),
    ("HornerForm[1/2,3]", "1/2"),
    ("HornerForm[2.5,3]", "2.5"),
    ("HornerForm[\"a\",3]", "\"a\""),
    ("HornerForm[x,3]", "x"),
    ("HornerForm[x^2,x,3]", "x^2"),
    ("HornerForm[Pi,2]", "Pi"),
    ("Root[x^3-x-1,1]", "Root[-1 - #1 + #1^3 & , 1, 0]"),
    ("Root[x^3-x-1,x,1]", "Root[-1 - #1 + #1^3 & , 1, 0]"),
    ("Root[\"a\",1]", "0"),
    ("Root[Sin[x],1]", "0"),
    ("Hyperplane[{0,0}]", "Hyperplane[{0, 0}]"),
    ("Hyperplane[{a,b}]", "Hyperplane[{a, b}, 0]"),
    ("Hyperplane[{1.5,2}]", "Hyperplane[{1.5, 2}, 0]"),
    ("Hyperplane[{}]", "Hyperplane[{}]"),
    ("Hyperplane[x]", "Hyperplane[x]"),
    ("Hyperplane[{1,2},3]", "Hyperplane[{1, 2}, 3]"),
    ("Hyperplane[{1,2},{3,4}]", "Hyperplane[{1, 2}, {3, 4}]"),
    ("Hyperplane[\"a\"]", "Hyperplane[\"a\"]"),
    ("PolynomialMod[{{}}]", "{{}}"),
    ("PolynomialMod[{x},3]", "{x}"),
    ("SurvivalFunction[\"a\",1]", "SurvivalFunction[\"a\", 1]"),
    ("SurvivalFunction[f[1],x]", "SurvivalFunction[f[1], x]"),
    ("SurvivalFunction[{1,2},x]", "SurvivalFunction[{1, 2}, x]"),
    ("HazardFunction[x,2]", "HazardFunction[x, 2]"),
    ("HazardFunction[f[1],2]", "HazardFunction[f[1], 2]"),
    ("InverseCDF[3,1/2]", "InverseCDF[3, 1/2]"),
    (
      "Interpolation[{1,2,4,8},InterpolationOrder->2][5/2]",
      "11/4",
    ),
    ("Interpolation[{1,4,9,16}][5/2]", "25/4"),
    (
      "Interpolation[{a,b,c},InterpolationOrder->1][3/2]",
      "(a - b)/2 + b",
    ),
    ("PolynomialQ[1/Sqrt[x]]", "False"),
    ("PolynomialQ[2^(-x)]", "False"),
    ("PolynomialQ[1/Pi]", "False"),
    ("PolynomialQ[Pi^(-2)]", "False"),
    ("PolynomialQ[1/(1+Sqrt[2])]", "True"),
    ("PolynomialQ[x^(-a)]", "False"),
    ("PolynomialQ[f[{1}]]", "True"),
    ("PolynomialQ[1/2^x]", "False"),
    ("PolynomialQ[a/2]", "True"),
    ("PolynomialQ[x/Pi]", "False"),
    ("PolynomialQ[ComplexInfinity]", "True"),
    ("PolynomialQ[1/E]", "False"),
    ("PolynomialQ[Exp[-x]]", "False"),
    ("PolynomialQ[(x+1/x)^2]", "False"),
    ("PolynomialQ[x^(1/y)]", "True"),
    ("PolynomialQ[x^2.5]", "True"),
    ("PolynomialQ[x^(-2.5)]", "False"),
    ("PolynomialQ[{}]", "False"),
    ("PolynomialQ[{x}^2]", "False"),
    ("PolynomialQ[Sin[2]^(-1)]", "True"),
    ("PolynomialQ[x[1]/x[2]]", "False"),
    ("PolynomialQ[\"a\"/\"b\"]", "False"),
    ("PolynomialQ[I/x]", "False"),
    ("PolynomialQ[1/I]", "True"),
    ("PolynomialQ[1/(2^x+1)]", "False"),
    ("CoefficientList[0,{x}]", "{}"),
    ("CoefficientList[1,{x,y}]", "{{1}}"),
    ("CoefficientList[1,{}]", "1"),
    ("CoefficientList[a+b,f[x]]", "{a + b}"),
    ("CoefficientList[a+b x^2+x^4,x^2]", "{a, b, 1}"),
    ("CoefficientList[2^x+4^x,2^x]", "{0, 1, 1}"),
    ("CoefficientList[Exp[x]+Exp[2x],Exp[x]]", "{0, 1, 1}"),
    ("CoefficientList[Sqrt[x]+x,Sqrt[x]]", "{0, 1, 1}"),
    ("CoefficientList[1/x+1,1/x]", "{1, 1}"),
    ("CoefficientList[a+b x,\"x\"]", "{a + b*x}"),
    ("CoefficientList[\"x\"+1,\"x\"]", "{1, 1}"),
    ("CoefficientList[x,True]", "{x}"),
    ("CoefficientList[x,Pi]", "{x}"),
    ("CoefficientList[Pi+Pi^2,Pi]", "{0, 1, 1}"),
    ("CoefficientList[x,x==1]", "{x}"),
    ("CoefficientList[x y,{x y,x}]", "{{0, y}}"),
    ("CoefficientList[x,Infinity]", "{x}"),
    ("ExtendedGCD[4+2I,6]", "{2, {1 + I, -I}}"),
    ("ExtendedGCD[4+2I]", "{4 + 2*I, {1}}"),
    ("ExtendedGCD[-1-I]", "{1 + I, {-1}}"),
    ("ExtendedGCD[-2I]", "{2, {I}}"),
    ("ExtendedGCD[Pi]", "ExtendedGCD[Pi]"),
    ("ExtendedGCD[Pi,2]", "ExtendedGCD[Pi, 2]"),
    ("ExtendedGCD[True,2]", "ExtendedGCD[True, 2]"),
    ("Permute[{a,b,c},{1}]", "{a, b, c}"),
    ("Permute[{a,b,c},{3,1,2}]", "{b, c, a}"),
    ("Permute[{a,b,c},{}]", "{a, b, c}"),
    ("Permute[a+b,{2,1}]", "a + b"),
    ("Permute[{a,b},5]", "Permute[{a, b}, 5]"),
    (
      "Permute[{a,b},Cycles[{{1,x}}]]",
      "Permute[{a, b}, Cycles[{{1, x}}]]",
    ),
    ("Permute[{a,b},Cycles[x]]", "Permute[{a, b}, Cycles[x]]"),
    ("Permute[\"ab\",{2,1}]", "Permute[\"ab\", {2, 1}]"),
    ("Permute[3,Cycles[{{1,2}}]]", "Permute[3, Cycles[{{1, 2}}]]"),
    ("DifferenceDelta[f[Infinity],x]", "0"),
    ("DifferenceDelta[x+Infinity,x]", "0"),
    ("DifferenceDelta[-Infinity,x]", "0"),
    ("DifferenceDelta[Infinity a,x]", "0"),
    ("DifferenceQuotient[Infinity,{x,h}]", "0"),
    ("DiscreteRatio[0,n]", "1"),
    ("DiscreteRatio[ComplexInfinity,n]", "1"),
    ("DiscreteRatio[5,n]", "1"),
    ("Darker[Red,x]", "Darker[RGBColor[1, 0, 0], x]"),
    (
      "Darker[Red,Infinity]",
      "Darker[RGBColor[1, 0, 0], Infinity]",
    ),
    ("Lighter[Red,1/2]", "RGBColor[1, 1/2, 1/2]"),
    ("Lighter[Red,1]", "RGBColor[1, 1, 1]"),
    ("Lighter[Red,0]", "RGBColor[1, 0, 0]"),
    ("Darker[Red,1]", "RGBColor[0, 0, 0]"),
    ("Darker[Red,0]", "RGBColor[1, 0, 0]"),
    ("Lighter[Red,Pi]", "RGBColor[1, 1, 1]"),
    ("Lighter[Red,Pi/4]", "RGBColor[1, Pi/4, Pi/4]"),
    (
      "Lighter[Red,-Infinity]",
      "Lighter[RGBColor[1, 0, 0], -Infinity]",
    ),
    ("Darker[RGBColor[1,0,0,1/2],3]", "RGBColor[0, 0, 0, 1/2]"),
    ("Darker[Hue[0.3],2]", "RGBColor[0, 0, 0]"),
    ("Darker[CMYKColor[1,0,0,0],2]", "RGBColor[0, 0, 0]"),
    ("Root[f[x],1]", "0"),
    ("Root[f[x]^2-2,1]", "-Sqrt[2]"),
    ("Root[True,1]", "0"),
    ("Root[Pi,1]", "Root[Pi, 1]"),
    ("Root[Cos[x],1]", "0"),
    ("Root[Log[x]-1,1]", "1"),
    (
      "Lighter[RGBColor[0.12345,0.2,1/7]]",
      "RGBColor[0.4156333333333333, 0.4666666666666667, 3/7]",
    ),
    (
      "Lighter[RGBColor[0.12345,0.2,1/7],0.3]",
      "RGBColor[0.38641499999999995, 0.44, 0.4]",
    ),
    (
      "Darker[RGBColor[0.12345,0.2,1/7]]",
      "RGBColor[0.08230000000000001, 0.13333333333333336, 2/21]",
    ),
    (
      "Darker[RGBColor[0.12345,0.2,1/7],1/4]",
      "RGBColor[0.0925875, 0.15000000000000002, 3/28]",
    ),
    (
      "Lighter[Hue[0.3]]",
      "RGBColor[0.4666666666666668, 1., 0.3333333333333333]",
    ),
    (
      "Darker[Hue[0.3],1/2]",
      "RGBColor[0.10000000000000009, 0.5, 0.]",
    ),
    (
      "Lighter[CMYKColor[0.1,0.2,0.3,0.4]]",
      "RGBColor[0.6933333333333334, 0.6533333333333333, 0.6133333333333333]",
    ),
    (
      "Darker[CMYKColor[1,0,0,0]]",
      "RGBColor[0., 0.6666666666666667, 0.6666666666666667]",
    ),
    (
      "Lighter[GrayLevel[0.3]]",
      "RGBColor[0.5333333333333333, 0.5333333333333333, 0.5333333333333333]",
    ),
    (
      "Lighter[GrayLevel[1/3]]",
      "RGBColor[0.5555555555555556, 0.5555555555555556, 0.5555555555555556]",
    ),
    ("Darker[GrayLevel[0.3,0.5]]", "RGBColor[0.2, 0.2, 0.2, 0.5]"),
    (
      "Lighter[GrayLevel[1/3,1/2],1/2]",
      "RGBColor[0.6666666666666667, 0.6666666666666667, 0.6666666666666667, 1/2]",
    ),
    ("Lighter[RGBColor[1,0,0,1/2]]", "RGBColor[1, 1/3, 1/3, 1/2]"),
    (
      "Darker[RGBColor[1,0,0,0.3],0.2]",
      "RGBColor[0.8, 0., 0., 0.3]",
    ),
    ("Lighter[Orange,1/4]", "RGBColor[1, 0.625, 1/4]"),
    ("Darker[Orange]", "RGBColor[2/3, 0.33333333333333337, 0]"),
    (
      "Lighter[Brown]",
      "RGBColor[0.7333333333333333, 0.6, 0.4666666666666667]",
    ),
    ("Darker[Pink,0.4]", "RGBColor[0.6, 0.3, 0.3]"),
    (
      "Lighter[{Red,Blue}]",
      "{RGBColor[1, 1/3, 1/3], RGBColor[1/3, 1/3, 1]}",
    ),
    ("Lighter[White]", "RGBColor[1., 1., 1.]"),
    ("Darker[Black]", "RGBColor[0., 0., 0.]"),
    (
      "Darker[Hue[1/3,1/2,1/2]]",
      "RGBColor[0.16666666666666669, 0.33333333333333337, 0.16666666666666669]",
    ),
    (
      "Lighter[Hue[0.6,0.5,0.7,0.4]]",
      "RGBColor[0.5666666666666667, 0.66, 0.7999999999999999, 0.4]",
    ),
    (
      "Blend[{RGBColor[0.12345,0.2,1/7],RGBColor[1,1,1]},1/3]",
      "RGBColor[0.4156333333333333, 0.4666666666666667, 3/7]",
    ),
    (
      "Blend[{Hue[0.3],RGBColor[0,0,0]},1/2]",
      "RGBColor[0.10000000000000009, 0.5, 0.]",
    ),
    ("Darker[Red,Pi/4]", "RGBColor[1 - Pi/4, 0, 0]"),
    ("Darker[Red,Sqrt[2]/2]", "RGBColor[1 - 1/Sqrt[2], 0, 0]"),
    ("Lighter[Opacity[0.5,Red]]", "RGBColor[1, 1/3, 1/3, 0.5]"),
    ("ExtendedGCD[7+3I,5]", "{1, {-1 - I, 1 + 2*I}}"),
    ("ExtendedGCD[5,7+3I]", "{1, {1 + 2*I, -1 - I}}"),
    ("ExtendedGCD[11+7I,4-9I]", "{1, {-3 + 5*I, 6 + 5*I}}"),
    ("ExtendedGCD[4-9I,11+7I]", "{1, {6 + 5*I, -3 + 5*I}}"),
    ("ExtendedGCD[3+4I,12+5I]", "{1, {-7 - 2*I, 2 + 2*I}}"),
    ("ExtendedGCD[10+15I,20-5I]", "{5, {-2 - I, 2*I}}"),
    ("ExtendedGCD[1+I,1-I]", "{1 + I, {0, I}}"),
    ("ExtendedGCD[2+I,3+I,5I]", "{1, {-1, 1, 0}}"),
    ("ExtendedGCD[100+37I,45-81I]", "{1, {23 + 22*I, 21 - 30*I}}"),
    ("ExtendedGCD[45-81I,100+37I]", "{1, {21 - 30*I, 23 + 22*I}}"),
    ("ExtendedGCD[6I,4]", "{2, {I, 2}}"),
    ("ExtendedGCD[4,6I]", "{2, {2, I}}"),
    ("ExtendedGCD[0,I]", "{1, {0, -I}}"),
    ("ExtendedGCD[I,0]", "{1, {-I, 0}}"),
    ("ExtendedGCD[0,3+I]", "{3 + I, {0, 1}}"),
    ("ExtendedGCD[13,2+3I]", "{2 + 3*I, {0, 1}}"),
    ("ExtendedGCD[-7+2I,9-I]", "{1, {-3 + 2*I, -2 + 2*I}}"),
    (
      "Blend[{RGBColor[0.12345,0.2,1/7],RGBColor[0,0,0]},1/3]",
      "RGBColor[0.08230000000000001, 0.13333333333333336, 2/21]",
    ),
    (
      "Blend[{RGBColor[0.2,0.7,0.9],RGBColor[0.1,0.3,0.4]},1/3]",
      "RGBColor[0.16666666666666669, 0.5666666666666667, 0.7333333333333334]",
    ),
    (
      "Blend[{RGBColor[0.2,0.7,0.9],RGBColor[0.1,0.3,0.4]},2/7]",
      "RGBColor[0.17142857142857143, 0.5857142857142856, 0.7571428571428571]",
    ),
    (
      "Darker[RGBColor[0.2,0.7,0.9],1/3]",
      "RGBColor[0.13333333333333336, 0.4666666666666667, 0.6000000000000001]",
    ),
    (
      "Darker[RGBColor[0.2,0.7,0.9],2/7]",
      "RGBColor[0.14285714285714288, 0.5, 0.6428571428571429]",
    ),
    (
      "Darker[RGBColor[0.21,0.77,0.93]]",
      "RGBColor[0.14, 0.5133333333333334, 0.6200000000000001]",
    ),
    (
      "Darker[RGBColor[0.21,0.77,0.93],2/7]",
      "RGBColor[0.15, 0.55, 0.6642857142857144]",
    ),
    (
      "Lighter[RGBColor[0.21,0.77,0.93]]",
      "RGBColor[0.4733333333333333, 0.8466666666666667, 0.9533333333333334]",
    ),
    (
      "Lighter[RGBColor[0.21,0.77,0.93],2/7]",
      "RGBColor[0.4357142857142857, 0.8357142857142857, 0.9500000000000001]",
    ),
    (
      "Lighter[RGBColor[0.21,0.77,0.93],0.35]",
      "RGBColor[0.4865, 0.8505, 0.9545]",
    ),
    (
      "Darker[RGBColor[0.21,0.77,0.93],0.35]",
      "RGBColor[0.1365, 0.5005000000000001, 0.6045]",
    ),
    (
      "Blend[{RGBColor[0.21,0.77,0.93],RGBColor[0,0,0]},2/7]",
      "RGBColor[0.15, 0.55, 0.6642857142857144]",
    ),
    (
      "Blend[{RGBColor[0.21,0.77,0.93],RGBColor[0,0,0]},0.35]",
      "RGBColor[0.1365, 0.5005000000000001, 0.6045]",
    ),
    (
      "Blend[{RGBColor[0.21,0.77,0.93],RGBColor[0,0,0]}]",
      "RGBColor[0.105, 0.385, 0.465]",
    ),
    ("Blend[{Red,Blue},0.3]", "RGBColor[0.7, 0., 0.3]"),
    ("Blend[{Red,Green,Blue},1/3]", "RGBColor[1/3, 2/3, 0]"),
    (
      "Blend[{RGBColor[0.2,0.7,0.9],RGBColor[0.1,0.3,0.4],RGBColor[0.5,0.6,0.7]},0.3]",
      "RGBColor[0.14, 0.45999999999999996, 0.6000000000000001]",
    ),
    ("Lighter[Red,0.]", "RGBColor[1., 0., 0.]"),
    ("Lighter[Red,1.]", "RGBColor[1., 1., 1.]"),
    ("Lighter[Red,1.5]", "RGBColor[1, 1, 1]"),
    ("Darker[Red,-0.5]", "RGBColor[1, 0, 0]"),
    ("PolynomialQ[1/(1+Pi)]", "False"),
    ("PolynomialQ[1/Sqrt[Pi]]", "False"),
    ("PolynomialQ[1/Log[2]]", "False"),
    ("PolynomialQ[1/EulerGamma]", "False"),
    ("PolynomialQ[1/(x+Pi)]", "False"),
    ("PolynomialQ[1/(2 Pi)]", "False"),
    ("PolynomialQ[1/Sqrt[2]]", "True"),
    ("PolynomialQ[Pi^(-1/2)]", "False"),
    ("PolynomialQ[2^(-1/2)]", "True"),
    ("PolynomialQ[(1+Sqrt[2])^(-2)]", "True"),
    ("PolynomialQ[x/Sqrt[2]]", "True"),
    ("PolynomialQ[1/Pi,x]", "True"),
    ("DiscreteRatio[a,n]", "1"),
    ("DiscreteRatio[0,{n,2}]", "1"),
    ("DiscreteShift[x,3]", "DiscreteShift[x, 3]"),
    (
      "DifferenceQuotient[x,{3,h}]",
      "DifferenceQuotient[x, {3, h}]",
    ),
    ("DifferenceQuotient[5,x]", "DifferenceQuotient[5, x]"),
    ("LinearSolve[f[1]]", "LinearSolve[f[1]]"),
    ("Mod[{}]", "{}"),
    ("Cycles[x]", "Cycles[x]"),
    ("Cycles[{{1,x}}]", "Cycles[{{1, x}}]"),
    ("Cycles[{{3,1,2},{5,4}}]", "Cycles[{{1, 2, 3}, {4, 5}}]"),
    ("Cycles[{{1}}]", "Cycles[{}]"),
    ("Cycles[{{}}]", "Cycles[{}]"),
    ("Cycles[{}]", "Cycles[{}]"),
    ("Cycles[5]", "Cycles[5]"),
    ("Lighter[1,Infinity]", "Lighter[1, Infinity]"),
    ("Lighter[\"a\",Infinity]", "Lighter[\"a\", Infinity]"),
    ("Lighter[Red,\"a\"]", "Lighter[RGBColor[1, 0, 0], \"a\"]"),
    ("Permute[Plus[a,b,c],{2,3,1}]", "a + b + c"),
    ("Permute[g[a,b,c],{2,3,1}]", "g[c, a, b]"),
  ]);
}

#[test]
fn messages_for_permutations_and_variables() {
  check_messages(&[
    (
      "ExtendedGCD[2.5]",
      "ExtendedGCD::exact: Argument 2.5 in ExtendedGCD[2.5] is not an exact number.",
    ),
    (
      "SquareFreeQ[5,1]",
      "SquareFreeQ::nonopt: Options expected (instead of 1) beyond position 1 in SquareFreeQ[5, 1]. An option must be a rule or a list of rules.",
    ),
    (
      "DifferenceDelta[]",
      "DifferenceDelta::argm: DifferenceDelta called with 0 arguments; 1 or more arguments are expected.",
    ),
    (
      "Root[x,3]",
      "Root::deg: x has fewer than 3 root(s) as a polynomial in x.",
    ),
    (
      "Root[a x+1,1]",
      "Root::nup: 1 + a x is not a univariate polynomial.",
    ),
    ("Root[5,1]", "Root::nup: 5 is not a univariate polynomial."),
    (
      "ToeplitzMatrix[{1,2},2]",
      "ToeplitzMatrix::vector: Argument 2 at position 2 is not a nonempty vector.",
    ),
    (
      "CirclePoints[-1]",
      "CirclePoints::noneg: Argument -1 should be a real non-negative number.",
    ),
    (
      "LinearSolve[3]",
      "LinearSolve::matrix: Argument 3 at position 1 is not a nonempty rectangular matrix.",
    ),
    (
      "LinearSolve[{1,2}]",
      "LinearSolve::matrix: Argument {1, 2} at position 1 is not a nonempty rectangular matrix.",
    ),
    (
      "WeightedAdjacencyGraph[{}]",
      "WeightedAdjacencyGraph::matsq: Argument {} at position 1 is not a nonempty square matrix.",
    ),
    (
      "WeightedAdjacencyGraph[{1,2}]",
      "WeightedAdjacencyGraph::matsq: Argument {1, 2} at position 1 is not a nonempty square matrix.",
    ),
    (
      "PolynomialMod[3]",
      "PolynomialMod::argr: PolynomialMod called with 1 argument; 2 arguments are expected.",
    ),
    (
      "PolynomialMod[]",
      "PolynomialMod::argrx: PolynomialMod called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "Lighter[1]",
      "Lighter::arg: 1 should be a valid color directive, an image, a video or a list of them.",
    ),
    (
      "Lighter[\"a\",1/2]",
      "Lighter::arg: a should be a valid color directive, an image, a video or a list of them.",
    ),
    (
      "Permute[{a,b},{{1,2}}]",
      "Permute::perm: {{1, 2}} is not a valid permutation.",
    ),
    (
      "Permute[{a,b},{1,1}]",
      "Permute::permlist: Invalid permutation list {1, 1}.",
    ),
    (
      "Permute[x,{1}]",
      "Permute::normal: Nonatomic expression expected at position 1 in Permute[x, {1}].",
    ),
    (
      "CoefficientList[x,0]",
      "CoefficientList::ivar: 0 is not a valid variable.",
    ),
    (
      "CoefficientList[x+y,{x,1}]",
      "CoefficientList::ivar: 1 is not a valid variable.",
    ),
    (
      "RegionUnion[1,Disk[]]",
      "RegionUnion::reg: 1 is not a correctly specified region.",
    ),
    (
      "ExtendedGCD[4,2.5]",
      "ExtendedGCD::exact: Argument 2.5 in ExtendedGCD[4, 2.5] is not an exact number.",
    ),
    (
      "CirclePoints[-2]",
      "CirclePoints::noneg: Argument -2 should be a real non-negative number.",
    ),
    (
      "CoefficientList[x,1]",
      "CoefficientList::ivar: 1 is not a valid variable.",
    ),
    (
      "Permute[{a,b},{1,3}]",
      "Permute::permlist: Invalid permutation list {1, 3}.",
    ),
    (
      "Permute[{a,b},{0,1}]",
      "Permute::permlist: Invalid permutation list {0, 1}.",
    ),
    (
      "Permute[{a,b},{x,1}]",
      "Permute::perm: {x, 1} is not a valid permutation.",
    ),
    (
      "Permute[{a,b},{1.,2}]",
      "Permute::perm: {1., 2} is not a valid permutation.",
    ),
    (
      "Permute[{a,b},Cycles[{{1,5}}]]",
      "Permute::lowlen: Required length 2 is smaller than maximum 5 of support of Cycles[{{1, 5}}].",
    ),
    (
      "Permute[{a,b},Cycles[{{1,1}}]]",
      "Cycles::reppoint: Cycles[{{1, 1}}] contains repeated integers.",
    ),
    (
      "Permute[5,{1}]",
      "Permute::normal: Nonatomic expression expected at position 1 in Permute[5, {1}].",
    ),
    (
      "HornerForm[{1,2},x]",
      "HornerForm::poly: {1, 2} is not a polynomial.",
    ),
    ("Root[x^2-2,0]", "Root::rnum: 0 is not a valid root number."),
    (
      "Root[x^2-2,-1]",
      "Root::rnum: -1 is not a valid root number.",
    ),
    (
      "Root[a+b,1]",
      "Root::nup: a + b is not a univariate polynomial.",
    ),
    (
      "Root[{1,2},1]",
      "Root::plst: {1, 2} is not a pair of nonempty lists of equal length.",
    ),
    ("Root[2,2]", "Root::nup: 2 is not a univariate polynomial."),
    (
      "PolynomialMod[{3}]",
      "PolynomialMod::argr: PolynomialMod called with 1 argument; 2 arguments are expected.",
    ),
    (
      "PolynomialMod[x]",
      "PolynomialMod::argr: PolynomialMod called with 1 argument; 2 arguments are expected.",
    ),
    (
      "WeightedAdjacencyGraph[{{}}]",
      "WeightedAdjacencyGraph::matsq: Argument {{}} at position 1 is not a nonempty square matrix.",
    ),
    (
      "WeightedAdjacencyGraph[{{1,2},{3}}]",
      "WeightedAdjacencyGraph::matsq: Argument {{1, 2}, {3}} at position 1 is not a nonempty square matrix.",
    ),
    (
      "WeightedAdjacencyGraph[\"a\"]",
      "WeightedAdjacencyGraph::matsq: Argument a at position 1 is not a nonempty square matrix.",
    ),
    (
      "CoefficientList[x,I]",
      "CoefficientList::ivar: I is not a valid variable.",
    ),
    (
      "ExtendedGCD[x,2.5]",
      "ExtendedGCD::exact: Argument 2.5 in ExtendedGCD[x, 2.5] is not an exact number.",
    ),
    (
      "ExtendedGCD[2.5,x]",
      "ExtendedGCD::exact: Argument 2.5 in ExtendedGCD[2.5, x] is not an exact number.",
    ),
    (
      "Permute[{a,b},{3,2,1}]",
      "Permute::lowlen: Required length 2 is smaller than maximum 3 of support of {3, 2, 1}.",
    ),
    (
      "Permute[{a,b},{1,3,2}]",
      "Permute::lowlen: Required length 2 is smaller than maximum 3 of support of {1, 3, 2}.",
    ),
    (
      "Permute[x,{1.}]",
      "Permute::normal: Nonatomic expression expected at position 1 in Permute[x, {1.}].",
    ),
    (
      "Permute[{a,b},Cycles[{{0,1}}]]",
      "Cycles::pospoint: Cycles[{{0, 1}}] contains integers that are not positive.",
    ),
    (
      "Permute[{a,b},Cycles[{1,2}]]",
      "Cycles::intpoint: Cycles[{1, 2}] is expected to contain a list of lists of integers.",
    ),
    (
      "Root[x y,1]",
      "Root::nup: x y is not a univariate polynomial.",
    ),
    (
      "Root[{1,2},3]",
      "Root::plst: {1, 2} is not a pair of nonempty lists of equal length.",
    ),
    (
      "Blend[{Red,White},x]",
      "Blend::argl: x should be a real number or a list of non-negative numbers that has the same length as {RGBColor[1, 0, 0], GrayLevel[1]}.",
    ),
    (
      "Lighter[Directive[Red,Blue]]",
      "Lighter::arg: Directive[RGBColor[1, 0, 0], RGBColor[0, 0, 1]] should be a valid color directive, an image, a video or a list of them.",
    ),
    (
      "LinearSolve[{}]",
      "LinearSolve::matrix: Argument {} at position 1 is not a nonempty rectangular matrix.",
    ),
    (
      "LinearSolve[{{1,2},{3}}]",
      "LinearSolve::matrix: Argument {{1, 2}, {3}} at position 1 is not a nonempty rectangular matrix.",
    ),
    (
      "StringLength[{\"a\"},2]",
      "StringLength::argx: StringLength called with 2 arguments; 1 argument is expected.",
    ),
    (
      "Cycles[{{1,1}}]",
      "Cycles::reppoint: Cycles[{{1, 1}}] contains repeated integers.",
    ),
    (
      "Cycles[{{0,1}}]",
      "Cycles::pospoint: Cycles[{{0, 1}}] contains integers that are not positive.",
    ),
    (
      "Cycles[{1,2}]",
      "Cycles::intpoint: Cycles[{1, 2}] is expected to contain a list of lists of integers.",
    ),
    (
      "Cycles[{{1,2},{2,3}}]",
      "Cycles::reppoint: Cycles[{{1, 2}, {2, 3}}] contains repeated integers.",
    ),
    (
      "Cycles[{{1.,2}}]",
      "Cycles::intpoint: Cycles[{{1., 2}}] is expected to contain a list of lists of integers.",
    ),
    (
      "Cycles[1,2]",
      "Cycles::argx: Cycles called with 2 arguments; 1 argument is expected.",
    ),
    (
      "Cycles[]",
      "Cycles::argx: Cycles called with 0 arguments; 1 argument is expected.",
    ),
    (
      "Cycles[{{-1,2}}]",
      "Cycles::pospoint: Cycles[{{-1, 2}}] contains integers that are not positive.",
    ),
    (
      "Lighter[{1},2]",
      "Lighter::arg: {1} should be a valid color directive, an image, a video or a list of them.",
    ),
    (
      "Lighter[{1}]",
      "Lighter::arg: {1} should be a valid color directive, an image, a video or a list of them.",
    ),
    (
      "PermutationOrder[Cycles[{{1,1}}]]",
      "Cycles::reppoint: Cycles[{{1, 1}}] contains repeated integers.",
    ),
  ]);
}

#[test]
fn root_sums_and_orders_of_powers() {
  check(&[
    ("DuplicateFreeQ[f[1,1]]", "False"),
    ("DuplicateFreeQ[a+b]", "True"),
    ("Split[f[1,1,2]]", "f[f[1, 1], f[2]]"),
    ("Length[Infinity]", "1"),
    ("Head[Infinity]", "DirectedInfinity"),
    ("Reverse[Infinity]", "Infinity"),
    ("First[Infinity]", "1"),
    ("Rest[Infinity]", "ComplexInfinity"),
    ("Sort[Infinity]", "Infinity"),
    ("Union[Infinity]", "Infinity"),
    ("RotateLeft[Infinity]", "Infinity"),
    ("Select[Infinity,True&]", "Infinity"),
    ("Apply[f,Infinity]", "f[1]"),
    ("Map[f,Infinity]", "DirectedInfinity[f[1]]"),
    ("Level[Infinity,{1}]", "{1}"),
    ("Level[Infinity,{0,2}]", "{1, Infinity}"),
    ("Depth[Infinity]", "2"),
    ("LeafCount[Infinity]", "2"),
    ("SphericalBesselJ[1/2,0]", "0"),
    ("SphericalBesselJ[0,0]", "1"),
    ("SphericalBesselJ[1,0]", "0"),
    ("SphericalBesselJ[-1,0]", "SphericalBesselJ[-1, 0]"),
    ("SphericalBesselY[0,0]", "ComplexInfinity"),
    ("SphericalBesselY[1/2,0]", "ComplexInfinity"),
    ("BesselJ[1/2,0]", "0"),
    ("BesselJ[-1/2,0]", "ComplexInfinity"),
    ("BesselY[1/2,0]", "ComplexInfinity"),
    ("BesselI[1/2,0]", "0"),
    ("BesselK[0,0]", "Infinity"),
    ("SphericalHankelH1[0,0]", "ComplexInfinity"),
    ("StruveH[0,0]", "0"),
    ("StruveH[-1,0]", "StruveH[-1, 0]"),
    ("StruveL[1/2,0]", "0"),
    ("AiryAi[0]", "1/(3^(2/3)*Gamma[2/3])"),
    ("AiryBiPrime[0]", "3^(1/6)/Gamma[1/3]"),
    ("KelvinBer[0,0]", "1"),
    ("KelvinKer[0,0]", "Infinity"),
    (
      "BooleanTable[{x,y}]",
      "{{True, True}, {True, False}, {False, True}, {False, False}}",
    ),
    ("BooleanTable[x&&y]", "{True, False, False, False}"),
    (
      "BooleanTable[{x&&y,x||y},{x,y}]",
      "{{True, True}, {False, True}, {False, True}, {False, False}}",
    ),
    (
      "BooleanTable[Xor[a,b,c],{a,b,c}]",
      "{True, False, False, True, False, True, True, False}",
    ),
    (
      "QuantityUnit[{1,Quantity[2,\"Seconds\"]}]",
      "{\"DimensionlessUnit\", \"Seconds\"}",
    ),
    ("QuantityUnit[x]", "QuantityUnit[x]"),
    (
      "UnitConvert[Quantity[1,\"Miles\"],\"Kilometers\"]",
      "Quantity[25146/15625, \"Kilometers\"]",
    ),
    (
      "UnitConvert[Quantity[100,\"DegreesFahrenheit\"],\"DegreesCelsius\"]",
      "Quantity[340/9, \"DegreesCelsius\"]",
    ),
    (
      "UnitConvert[Quantity[1,\"Hours\"]+Quantity[30,\"Minutes\"],\"Seconds\"]",
      "Quantity[5400, \"Seconds\"]",
    ),
    (
      "Quantity[5,\"Meters\"]/Quantity[2,\"Seconds\"]",
      "Quantity[5/2, \"Meters\"/\"Seconds\"]",
    ),
    (
      "Quantity[1,\"Kilograms\"]*Quantity[9.8,\"Meters\"/\"Seconds\"^2]",
      "Quantity[9.8, (\"Kilograms\"*\"Meters\")/\"Seconds\"^2]",
    ),
    ("RootSum[#^2-2&,Log]", "I*Pi + Log[2]"),
    ("RootSum[#^3-#-1&,#^2&]", "2"),
    ("RootSum[#^2+1&,1/(x-#)&]", "(-I + x)^(-1) + (I + x)^(-1)"),
    ("RootSum[#^3+a #+b&,#^2&]", "-2*a"),
    ("RootSum[#^2-3#+2&,f]", "RootSum[#1^2 - 3*#1 + 2 & , f]"),
    ("RootSum[#^5-#-1&,1/#&]", "-1"),
    ("Correlation[{1,2,3},{4,5,7}]", "(3*Sqrt[3/7])/2"),
    (
      "Covariance[{{1,2},{3,5},{4,4}}]",
      "{{7/3, 11/6}, {11/6, 7/3}}",
    ),
    (
      "Correlation[{{1,2},{3,5},{4,4}}]",
      "{{1, 11/14}, {11/14, 1}}",
    ),
    ("Div[{x,y^2,z^3},{x,y,z}]", "1 + 2*y + 3*z^2"),
    ("Div[{r,0,0},{r,t,p},\"Spherical\"]", "3"),
    ("Curl[{y,-x,0},{x,y,z}]", "{0, 0, -2}"),
    ("Curl[{y,-x},{x,y}]", "-2"),
    ("Laplacian[x^2 y^3,{x,y}]", "6*x^2*y + 2*y^3"),
    ("Laplacian[r^2,{r,t},\"Polar\"]", "4"),
    ("Grad[r^2 Sin[t],{r,t},\"Polar\"]", "{2*r*Sin[t], r*Cos[t]}"),
    ("Grad[x y z,{x,y,z}]", "{y*z, x*z, x*y}"),
    (
      "Minors[{{1,2,3},{4,5,6},{7,8,10}}]",
      "{{-3, -6, -3}, {-6, -11, -4}, {-3, -2, 2}}",
    ),
    (
      "Minors[{{1,2,3},{4,5,6},{7,8,10}},1]",
      "{{1, 2, 3}, {4, 5, 6}, {7, 8, 10}}",
    ),
    ("Minors[{{a,b},{c,d}},2]", "{{-(b*c) + a*d}}"),
    (
      "NRoots[x^3-2x+1==0,x]",
      "x == -1.618033988749895 || x == 0.6180339887498949 || x == 1.",
    ),
    ("NRoots[x^2+1==0,x]", "x == 0. - 1.*I || x == 0. + 1.*I"),
    ("Roots[x^2-3x+2==0,x]", "x == 1 || x == 2"),
    (
      "Roots[x^3==1,x]",
      "x == 1 || x == (-1)^(2/3) || x == -(-1)^(1/3)",
    ),
    (
      "Roots[a x^2+b x+c==0,x]",
      "x == (-b - Sqrt[b^2 - 4*a*c])/(2*a) || x == (-b + Sqrt[b^2 - 4*a*c])/(2*a)",
    ),
    ("OperatorApplied[f][x][y]", "f[y, x]"),
    ("OperatorApplied[f,3][x][y][z]", "f[x, y, z]"),
    ("OperatorApplied[f,{2,3,1}][x][y][z]", "f[y, z, x]"),
    ("CurryApplied[f,3][x][y][z]", "f[x, y, z]"),
    ("CurryApplied[f,{3,1,2}][x][y][z]", "f[z, x, y]"),
    (
      "MidDate[{DateObject[{2020,1,1}],DateObject[{2020,1,3}]}]",
      "DateObject[{2020, 1, 2, 12, 0, 0}, \"Instant\", \"Gregorian\", 0.]",
    ),
    (
      "IntervalIntersection[Interval[{1,3}],Interval[{2,5}]]",
      "Interval[{2, 3}]",
    ),
    (
      "IntervalUnion[Interval[{1,3}],Interval[{2,5}],Interval[{7,8}]]",
      "Interval[{1, 5}, {7, 8}]",
    ),
    (
      "IntervalIntersection[Interval[{1,2}],Interval[{3,4}]]",
      "Interval[]",
    ),
    (
      "IntervalMemberQ[Interval[{1,3}],{0,2,3}]",
      "{False, True, True}",
    ),
    ("Interval[{1,3}]*Interval[{-2,1}]", "Interval[{-6, 3}]"),
    ("Interval[{1,3}]^2", "Interval[{1, 9}]"),
    ("Interval[{-2,3}]^2", "Interval[{0, 9}]"),
    (
      "1/Interval[{-1,2}]",
      "Interval[{-Infinity, -1}, {1/2, Infinity}]",
    ),
    ("Sin[Interval[{0,Pi}]]", "Interval[{0, 1}]"),
    ("Exp[Interval[{0,1}]]", "Interval[{1, E}]"),
    ("Interval[{1,2}]<Interval[{3,4}]", "True"),
    ("Max[Interval[{1,2}],3/2]", "2"),
    ("Abs[Interval[{-3,2}]]", "Interval[{0, 3}]"),
    ("Log[Interval[{1,E}]]", "Interval[{0, 1}]"),
    ("Sqrt[Interval[{4,9}]]", "Interval[{2, 3}]"),
    ("Interval[{3,1}]", "Interval[{1, 3}]"),
    ("Interval[{1,2},{2,3}]", "Interval[{1, 3}]"),
    ("Floor[Interval[{1.2,3.7}]]", "Interval[{1, 3}]"),
    ("BesselJ[3/2,0]", "0"),
    ("BesselJ[-3/2,0]", "ComplexInfinity"),
    ("BesselJ[1/3,0]", "0"),
    ("BesselJ[-1/3,0]", "ComplexInfinity"),
    ("BesselJ[2,0]", "0"),
    ("BesselJ[-2,0]", "0"),
    ("BesselJ[n,0]", "BesselJ[n, 0]"),
    ("BesselJ[Pi,0]", "BesselJ[Pi, 0]"),
    ("BesselJ[I,0]", "Indeterminate"),
    ("BesselJ[1+I,0]", "0"),
    ("BesselJ[-1+I,0]", "ComplexInfinity"),
    ("BesselJ[1/2,0.]", "0."),
    ("BesselJ[0.5,0]", "0."),
    ("BesselJ[-0.5,0]", "ComplexInfinity"),
    ("BesselY[1/3,0]", "ComplexInfinity"),
    ("BesselY[2,0]", "ComplexInfinity"),
    ("BesselY[-1/2,0]", "ComplexInfinity"),
    ("BesselY[-1/3,0]", "ComplexInfinity"),
    ("BesselY[-3/2,0]", "ComplexInfinity"),
    ("BesselY[n,0]", "BesselY[n, 0]"),
    ("BesselY[I,0]", "Indeterminate"),
    ("BesselI[-1/2,0]", "ComplexInfinity"),
    ("BesselI[1/3,0]", "0"),
    ("BesselI[-1/3,0]", "ComplexInfinity"),
    ("BesselI[-2,0]", "0"),
    ("BesselI[n,0]", "BesselI[n, 0]"),
    ("BesselK[1/2,0]", "ComplexInfinity"),
    ("BesselK[-1/2,0]", "ComplexInfinity"),
    ("BesselK[2,0]", "ComplexInfinity"),
    ("BesselK[n,0]", "BesselK[n, 0]"),
    ("BesselK[I,0]", "Indeterminate"),
    ("SphericalBesselJ[3/2,0]", "0"),
    ("SphericalBesselJ[-1/2,0]", "SphericalBesselJ[-1/2, 0]"),
    ("SphericalBesselJ[-3/2,0]", "SphericalBesselJ[-3/2, 0]"),
    ("SphericalBesselJ[-2,0]", "SphericalBesselJ[-2, 0]"),
    ("SphericalBesselJ[2,0]", "0"),
    ("SphericalBesselJ[n,0]", "SphericalBesselJ[n, 0]"),
    ("SphericalBesselY[2,0]", "ComplexInfinity"),
    ("SphericalBesselY[-1,0]", "ComplexInfinity"),
    ("SphericalBesselY[-1/2,0]", "ComplexInfinity"),
    ("SphericalBesselY[n,0]", "ComplexInfinity"),
    ("SphericalHankelH1[1,0]", "ComplexInfinity"),
    ("SphericalHankelH2[1/2,0]", "ComplexInfinity"),
    ("HankelH1[0,0]", "ComplexInfinity"),
    ("HankelH1[1/2,0]", "ComplexInfinity"),
    ("HankelH2[1,0]", "ComplexInfinity"),
    ("StruveH[1/2,0]", "0"),
    ("StruveH[-1/2,0]", "0"),
    ("StruveH[-2,0]", "StruveH[-2, 0]"),
    ("StruveH[1,0]", "0"),
    ("StruveH[n,0]", "StruveH[n, 0]"),
    ("StruveL[-1/2,0]", "0"),
    ("StruveL[-1,0]", "StruveL[-1, 0]"),
    ("StruveL[-2,0]", "StruveL[-2, 0]"),
    ("StruveL[1,0]", "0"),
    ("StruveL[3/2,0]", "0"),
    ("WeberE[0,0]", "0"),
    ("WeberE[1/2,0]", "2/Pi"),
    ("AngerJ[0,0]", "1"),
    ("AngerJ[1/2,0]", "2/Pi"),
    ("KelvinBer[1/2,0]", "0"),
    ("KelvinBei[1/2,0]", "0"),
    ("KelvinBer[1,0]", "0"),
    ("KelvinKer[1,0]", "ComplexInfinity"),
    ("KelvinKei[0,0]", "-1/4*Pi"),
    ("BesselJZero[0,0]", "BesselJZero[0, 0]"),
    ("BesselI[0,Infinity]", "BesselI[0, Infinity]"),
    ("BesselK[1/2,Infinity]", "0"),
    ("RootSum[#^2-2&,#&]", "0"),
    ("RootSum[#^2-2&,Exp]", "E^(-Sqrt[2]) + E^Sqrt[2]"),
    ("RootSum[#^2-2&,Sin]", "0"),
    ("RootSum[#^2-2&,#^3&]", "0"),
    ("RootSum[#^2+#+1&,1/#&]", "-(-1)^(1/3) + (-1)^(2/3)"),
    (
      "RootSum[#^3-2&,Log[x-#]&]",
      "RootSum[-2 + #1^3 & , Log[x - #1] & ]",
    ),
    ("RootSum[#^3-2&,Log]", "Log[2]"),
    (
      "RootSum[#^3-#-1&,Exp]",
      "RootSum[-1 - #1 + #1^3 & , E^#1 & ]",
    ),
    ("RootSum[#^3-#-1&,1/#&]", "-1"),
    ("RootSum[#^3-#-1&,1/(x-#)&]", "(-1 + 3*x^2)/(-1 - x + x^3)"),
    ("RootSum[#^3-#-1&,1/(1-#)&]", "-2"),
    ("RootSum[#^3-#-1&,(#^2+1)/(#+2)&]", "13/7"),
    (
      "RootSum[a #^2+b #+c&,#&]",
      "(-b - Sqrt[b^2 - 4*a*c])/(2*a) + (-b + Sqrt[b^2 - 4*a*c])/(2*a)",
    ),
    (
      "RootSum[a #^2+b #+c&,Log[x-#]/#&]",
      "(2*a*Log[-1/2*(-b - Sqrt[b^2 - 4*a*c])/a + x])/(-b - Sqrt[b^2 - 4*a*c]) + (2*a*Log[-1/2*(-b + Sqrt[b^2 - 4*a*c])/a + x])/(-b + Sqrt[b^2 - 4*a*c])",
    ),
    ("RootSum[#^4+a&,#^4&]", "-4*a"),
    ("RootSum[#^3-#-1&,f]", "RootSum[#1^3 - #1 - 1 & , f]"),
    ("RootSum[#^3-#-1&,a #+b&]", "3*b"),
    ("RootSum[#^3-#-1&,x&]", "3*x"),
    ("RootSum[#-3&,f]", "RootSum[#1 - 3 & , f]"),
    (
      "RootSum[(#-1)(#-2)(#-3)&,f]",
      "RootSum[(#1 - 1)*(#1 - 2)*(#1 - 3) & , f]",
    ),
    ("RootSum[(#-1)^2&,f]", "RootSum[(#1 - 1)^2 & , f]"),
    (
      "RootSum[(#^2-2)(#-1)&,f]",
      "RootSum[(#1^2 - 2)*(#1 - 1) & , f]",
    ),
    ("RootSum[5&,f]", "RootSum[5 & , f]"),
    ("RootSum[#^3-#-1&,#^2+Log[#]&]", "2"),
    ("RootSum[#^3-#-1&,x #^2&]", "2*x"),
    (
      "RootSum[#^3-#-1&,Log[x-#]/(3#^2-1)&]",
      "RootSum[-1 - #1 + #1^3 & , Log[x - #1]/(-1 + 3*#1^2) & ]",
    ),
    (
      "RootSum[1+#^4&,Log[x-#]/#^3&]",
      "RootSum[1 + #1^4 & , Log[x - #1]/#1^3 & ]",
    ),
    (
      "D[RootSum[#^3-#-1&,Log[x-#]&],x]",
      "(-1 + 3*x^2)/(-1 - x + x^3)",
    ),
    ("N[RootSum[#^3-#-1&,Exp]]", "4.633619721327364"),
    ("RootSum[#^2-2&,1/(1+#^2)&]", "2/3"),
    ("RootSum[#^2+1&,Log]", "0"),
    ("RootSum[#^2+1&,Log[x-#]&]", "Log[-I + x] + Log[I + x]"),
    ("RootSum[#^2-2&,x^#&]", "x^(-Sqrt[2]) + x^Sqrt[2]"),
    ("RootSum[(#-1)(#-2)(#-3)&,Exp]", "E + E^2 + E^3"),
    ("RootSum[(#^2-2)(#-1)&,Exp]", "E + E^(-Sqrt[2]) + E^Sqrt[2]"),
    ("RootSum[#^3-1&,Exp]", "RootSum[-1 + #1^3 & , E^#1 & ]"),
    ("RootSum[#^3-8&,Exp]", "RootSum[-8 + #1^3 & , E^#1 & ]"),
    ("RootSum[#^4-4&,Exp]", "RootSum[-4 + #1^4 & , E^#1 & ]"),
    (
      "RootSum[#^4-5#^2+6&,Exp]",
      "RootSum[6 - 5*#1^2 + #1^4 & , E^#1 & ]",
    ),
    ("RootSum[#^3-#&,Exp]", "1 + E^(-1) + E"),
    ("RootSum[#^4+1&,Exp]", "RootSum[1 + #1^4 & , E^#1 & ]"),
    (
      "RootSum[(#^3-2)(#-1)&,Exp]",
      "E + RootSum[-2 + #1^3 & , E^#1 & ]",
    ),
    ("RootSum[(#-1)^2&,Exp]", "2*E"),
    (
      "RootSum[(#^3-2)^2&,Exp]",
      "2*RootSum[-2 + #1^3 & , E^#1 & ]",
    ),
    (
      "RootSum[2#^3-2#-2&,Exp]",
      "RootSum[-1 - #1 + #1^3 & , E^#1 & ]",
    ),
    (
      "RootSum[#^3/2-#-1&,Exp]",
      "RootSum[-2 - 2*#1 + #1^3 & , E^#1 & ]",
    ),
    (
      "RootSum[-#^3+#+1&,Exp]",
      "RootSum[-1 - #1 + #1^3 & , E^#1 & ]",
    ),
    (
      "RootSum[#^3-#-1&,2Exp[#]&]",
      "2*RootSum[-1 - #1 + #1^3 & , E^#1 & ]",
    ),
    (
      "RootSum[#^3-#-1&,Exp[#]+Sin[#]&]",
      "RootSum[-1 - #1 + #1^3 & , E^#1 + Sin[#1] & ]",
    ),
    (
      "RootSum[#^3-#-1&,Exp[#]+#^2&]",
      "RootSum[-1 - #1 + #1^3 & , E^#1 + #1^2 & ]",
    ),
    (
      "RootSum[#^3-#-1&,x Exp[#]&]",
      "x*RootSum[-1 - #1 + #1^3 & , E^#1 & ]",
    ),
    (
      "RootSum[#^3-#-1&,x Exp[#]+1&]",
      "3 + x*RootSum[-1 - #1 + #1^3 & , E^#1 & ]",
    ),
    (
      "RootSum[#^3-#-1&,Sin]",
      "RootSum[-1 - #1 + #1^3 & , Sin[#1] & ]",
    ),
    ("RootSum[#^3-#-1&,Log[1+#]&]", "0"),
    ("RootSum[#^3-#-1&,Log[2#]&]", "Log[8]"),
    (
      "RootSum[#^3-#-1&,Log[#^2]&]",
      "RootSum[-1 - #1 + #1^3 & , Log[#1^2] & ]",
    ),
    (
      "RootSum[#^3-#-1&,# Log[#]&]",
      "RootSum[-1 - #1 + #1^3 & , Log[#1]*#1 & ]",
    ),
    ("RootSum[#^3-#-1&,1/(#+a)&]", "(-1 + 3*a^2)/(1 - a + a^3)"),
    (
      "RootSum[#^3-#-1&,1/(x-#)^2&]",
      "(1 + 6*x + 3*x^4)/(-1 - x + x^3)^2",
    ),
    (
      "RootSum[#^3-#-1&,x/(1+x #)&]",
      "(x*(3 - x^2))/(1 - x^2 + x^3)",
    ),
    ("RootSum[#^3-#-1&,1/(3#^2-1)&]", "0"),
    ("RootSum[#^3-#-1&,#/(3#^2-1)&]", "0"),
    ("RootSum[#^3-a&,1/#&]", "0"),
    ("RootSum[#^3-a&,1/(x-#)&]", "(3*x^2)/(-a + x^3)"),
    ("RootSum[#^3+a #+b&,1/#^2&]", "a^2/b^2"),
    ("RootSum[#^3+a #+b&,#^3+c #&]", "-3*b"),
    ("RootSum[a #^3+b #^2+c #+d&,#^2&]", "(b^2 - 2*a*c)/a^2"),
    ("RootSum[a #^3+b #^2+c #+d&,#&]", "-(b/a)"),
    ("RootSum[a #^3+b #^2+c #+d&,1/#&]", "-(c/d)"),
    ("RootSum[#^5-#-1&,#^5&]", "5"),
    ("RootSum[#^5-#-1&,1/(1+#^2)&]", "0"),
    ("RootSum[#^2-a&,f]", "RootSum[#1^2 - a & , f]"),
    ("RootSum[#^2-a&,Exp]", "E^(-Sqrt[a]) + E^Sqrt[a]"),
    (
      "RootSum[#^2-a&,1/(x-#)&]",
      "(-Sqrt[a] + x)^(-1) + (Sqrt[a] + x)^(-1)",
    ),
    (
      "RootSum[#^2-2&,1/(x-#)&]",
      "(-Sqrt[2] + x)^(-1) + (Sqrt[2] + x)^(-1)",
    ),
    ("RootSum[a #-b&,f]", "RootSum[a*#1 - b & , f]"),
    ("RootSum[a #-b&,Exp]", "E^(b/a)"),
    (
      "RootSum[#^3-#-1&,Function[t,Exp[t]]]",
      "RootSum[-1 - #1 + #1^3 & , E^#1 & ]",
    ),
    ("RootSum[Function[t,t^3-t-1],Function[t,t^2]]", "2"),
    (
      "RootSum[#^3-#-1&,Sqrt]",
      "RootSum[-1 - #1 + #1^3 & , Sqrt[#1] & ]",
    ),
    ("RootSum[#^3-#-1&,3&]", "9"),
    ("RootSum[#^3-#-1&,3]", "RootSum[#1^3 - #1 - 1 & , 3]"),
    ("RootSum[#^3-#-1&,x]", "RootSum[#1^3 - #1 - 1 & , x]"),
    ("RootSum[0&,f]", "RootSum[0 & , f]"),
    ("RootSum[5&,Exp]", "0"),
  ]);
}

#[test]
fn root_sums_and_orders_of_powers_2() {
  check(&[
    ("RootSum[#1+#2&,f]", "RootSum[#1 + #2 & , f]"),
    ("RootSum[x&,f]", "RootSum[x & , f]"),
    (
      "D[RootSum[#^3-#-1&,Exp[x #]&],x]",
      "RootSum[-1 - #1 + #1^3 & , E^(x*#1)*#1 & ]",
    ),
    (
      "D[RootSum[#^3-x&,Exp[#]&],x]",
      "RootSum[x - #1^3 & , E^#1/#1^2 & ]/3",
    ),
    ("N[RootSum[#^3-#-1&,Sin]]", "-0.4596896983741785"),
    ("RootSum[#^3-#-1&,Exp]+1.", "5.633619721327364"),
    (
      "Normal[RootSum[#^3-#-1&,Exp]]",
      "E^Root[-1 - #1 + #1^3 & , 1, 0] + E^Root[-1 - #1 + #1^3 & , 2, 0] + E^Root[-1 - #1 + #1^3 & , 3, 0]",
    ),
    (
      "Normal[RootSum[#^3-2&,Log[x-#]&]]",
      "Log[(-2)^(1/3) + x] + Log[-2^(1/3) + x] + Log[-((-1)^(2/3)*2^(1/3)) + x]",
    ),
    ("RootSum[#^3-#-1.&,Exp]", "4.633619721327364"),
    ("RootSum[#^2-2.&,Exp]", "4.356367113217141"),
    ("RootSum[#^3-#-I&,#^2&]", "2"),
    ("RootSum[#^3-Sqrt[2]&,#^3&]", "3*Sqrt[2]"),
    (
      "Integrate[1/(x^3-x-1),x]",
      "RootSum[-1 - #1 + #1^3 & , Log[x - #1]/(-1 + 3*#1^2) & ]",
    ),
    (
      "ToRadicals[RootSum[#^3-2&,Exp]]",
      "E^(-(-2)^(1/3)) + E^2^(1/3) + E^((-1)^(2/3)*2^(1/3))",
    ),
    (
      "RootSum[#^3-6#^2+11#-6&,Exp]",
      "RootSum[-6 + 11*#1 - 6*#1^2 + #1^3 & , E^#1 & ]",
    ),
    ("RootSum[#^4-#^2&,Exp]", "2 + E^(-1) + E"),
    (
      "RootSum[#^5-#^2&,Exp]",
      "2 + RootSum[-1 + #1^3 & , E^#1 & ]",
    ),
    (
      "RootSum[(#^3-1)(#-1)&,Exp]",
      "2*E + E^(-(-1)^(1/3)) + E^(-1)^(2/3)",
    ),
    (
      "RootSum[(#^3-1)(#^3-2)&,Exp]",
      "RootSum[-2 + #1^3 & , E^#1 & ] + RootSum[-1 + #1^3 & , E^#1 & ]",
    ),
    (
      "RootSum[(#^3-2)(#^2-3)&,Sin]",
      "RootSum[-2 + #1^3 & , Sin[#1] & ]",
    ),
    ("RootSum[a(#^3-2)&,Exp]", "RootSum[-2 + #1^3 & , E^#1 & ]"),
    ("RootSum[#^3-a&,Exp]", "RootSum[a - #1^3 & , E^#1 & ]"),
    ("RootSum[a #^3-b&,Exp]", "RootSum[b - a*#1^3 & , E^#1 & ]"),
    ("RootSum[-#^3+a&,Exp]", "RootSum[a - #1^3 & , E^#1 & ]"),
    (
      "RootSum[b #^3+a #+1&,Exp]",
      "RootSum[1 + a*#1 + b*#1^3 & , E^#1 & ]",
    ),
    ("RootSum[#^4+2#^3+#^2&,Exp]", "2 + 2/E"),
    ("RootSum[#^3-#+1&,Log]", "I*Pi"),
    ("RootSum[#^3+3#+5&,Log]", "I*Pi + Log[5]"),
    ("RootSum[#^4+#+7&,Log]", "Log[7]"),
    ("RootSum[#^3-#-1&,Log[#-5]&]", "I*Pi + Log[119]"),
    ("RootSum[#^3-#-1&,Log[5-#]&]", "Log[119]"),
    ("RootSum[#^3-#-1&,Log[2#+3]&]", "Log[23]"),
    ("RootSum[#^3-#-1&,Log[-#]&]", "I*Pi"),
    (
      "RootSum[#^3-#-1&,Log[1+#^2]&]",
      "RootSum[-1 - #1 + #1^3 & , Log[1 + #1^2] & ]",
    ),
    (
      "RootSum[#^3-#-1&,Log[a #]&]",
      "RootSum[-1 - #1 + #1^3 & , Log[a*#1] & ]",
    ),
    ("RootSum[#^3-a&,Log]", "RootSum[a - #1^3 & , Log[#1] & ]"),
    ("RootSum[#^3-#-1&,3Log[#]&]", "0"),
    ("RootSum[#^3-#-1&,x Log[#]&]", "0"),
    (
      "RootSum[#^3-#-1&,Log[#]+Exp[#]&]",
      "RootSum[-1 - #1 + #1^3 & , E^#1 & ]",
    ),
    (
      "RootSum[#^3-#-1&,Exp[#]+x&]",
      "3*x + RootSum[-1 - #1 + #1^3 & , E^#1 & ]",
    ),
    (
      "RootSum[#^3-#-1&,Exp[#]+x+#&]",
      "3*x + RootSum[-1 - #1 + #1^3 & , E^#1 + #1 & ]",
    ),
    (
      "RootSum[#^3-#-1&,2Exp[#]+2 #&]",
      "2*RootSum[-1 - #1 + #1^3 & , E^#1 + #1 & ]",
    ),
    (
      "RootSum[#^3-#-1&,x Exp[#]+x Sin[#]&]",
      "x*RootSum[-1 - #1 + #1^3 & , E^#1 + Sin[#1] & ]",
    ),
    (
      "RootSum[#^3-#-1&,Sqrt[2]Exp[#]&]",
      "Sqrt[2]*RootSum[-1 - #1 + #1^3 & , E^#1 & ]",
    ),
    (
      "RootSum[#^3-#-1&,Exp[#]/3&]",
      "RootSum[-1 - #1 + #1^3 & , E^#1 & ]/3",
    ),
    (
      "RootSum[#^3-#-1&,-Exp[#]&]",
      "-RootSum[-1 - #1 + #1^3 & , E^#1 & ]",
    ),
    (
      "RootSum[#^3-#-1&,(1+x)Exp[#]&]",
      "(1 + x)*RootSum[-1 - #1 + #1^3 & , E^#1 & ]",
    ),
    ("RootSum[#^3-#-1&,(1+x)#^2&]", "2*(1 + x)"),
    ("RootSum[#^3-#-1&,a #^2+b&]", "2*a + 3*b"),
    (
      "RootSum[#^3-#-1&,a/(x-#)&]",
      "(a*(-1 + 3*x^2))/(-1 - x + x^3)",
    ),
    (
      "RootSum[#^3-#-1&,1/(x^2-#^2)&]",
      "(1 - 4*x^2 + 3*x^4)/(-1 + x^2 - 2*x^4 + x^6)",
    ),
    (
      "RootSum[#^3-#-1&,(x+#)/(x-#)&]",
      "(3 + x + 3*x^3)/(-1 - x + x^3)",
    ),
    (
      "RootSum[#^3-#-1&,1/(x-#)+1/#&]",
      "(x*(1 + 3*x - x^2))/(-1 - x + x^3)",
    ),
    ("RootSum[#^3-#-1&,1/(#^3-#-1)&]", "ComplexInfinity"),
    ("RootSum[#^3-#-1&,Sin[1]#^2&]", "2*Sin[1]"),
    (
      "RootSum[#^3-#-1&,#^a&]",
      "RootSum[-1 - #1 + #1^3 & , #1^a & ]",
    ),
    (
      "RootSum[#^3-#-1&,g[#]&]",
      "RootSum[#1^3 - #1 - 1 & , g[#1] & ]",
    ),
    ("RootSum[#^2-2&,g[#]&]", "RootSum[#1^2 - 2 & , g[#1] & ]"),
    ("RootSum[#^3-#-1&,g[2]&]", "3*g[2]"),
    (
      "RootSum[#^3-#-1&,Sin[#]^2+Cos[#]^2&]",
      "RootSum[-1 - #1 + #1^3 & , Cos[#1]^2 + Sin[#1]^2 & ]",
    ),
    (
      "RootSum[#^3-#-1&,Identity]",
      "RootSum[#1^3 - #1 - 1 & , Identity]",
    ),
    ("RootSum[#^3-#-1&,Minus]", "0"),
    ("RootSum[#^3-#-1&,Plus]", "0"),
    (
      "RootSum[#^3-#-1&,Abs]",
      "RootSum[-1 - #1 + #1^3 & , Abs[#1] & ]",
    ),
    ("RootSum[#^3-#-1&,{#,#^2}&]", "{0, 2}"),
    (
      "D[RootSum[#^3-#-1&,Exp[x #]&],{x,2}]",
      "RootSum[-1 - #1 + #1^3 & , E^(x*#1)*#1^2 & ]",
    ),
    (
      "D[RootSum[#^3-#-1&,Log[x-#]/(3#^2-1)&],x]",
      "(-1 - x + x^3)^(-1)",
    ),
    (
      "D[RootSum[#^3-#-1&,Log[x-#]/#&],x]",
      "(1 + 3*x - x^2)/(-1 - x + x^3)",
    ),
    (
      "D[RootSum[#^3-#-1&,Sin[x-#]&],x]",
      "RootSum[-1 - #1 + #1^3 & , Cos[x - #1] & ]",
    ),
    ("D[RootSum[#^3-#-1&,Exp],x]", "0"),
    (
      "D[RootSum[#^3-#-x&,Sin],x]",
      "RootSum[x + #1 - #1^3 & , Cos[#1]/(-1 + 3*#1^2) & ]",
    ),
    (
      "Normal[RootSum[#^3-#-1&,Sin[x #]&]]",
      "Sin[x*Root[-1 - #1 + #1^3 & , 1, 0]] + Sin[x*Root[-1 - #1 + #1^3 & , 2, 0]] + Sin[x*Root[-1 - #1 + #1^3 & , 3, 0]]",
    ),
    (
      "Normal[RootSum[#^4+1&,Exp]]",
      "E^(-(-1)^(1/4)) + E^(-1)^(1/4) + E^(-(-1)^(3/4)) + E^(-1)^(3/4)",
    ),
    (
      "Normal[RootSum[#^3-a&,Exp]]",
      "E^a^(1/3) + E^(-((-1)^(1/3)*a^(1/3))) + E^((-1)^(2/3)*a^(1/3))",
    ),
    (
      "Normal[RootSum[#^5-#-1&,Log[x-#]&]]",
      "Log[x - Root[-1 - #1 + #1^5 & , 1, 0]] + Log[x - Root[-1 - #1 + #1^5 & , 2, 0]] + Log[x - Root[-1 - #1 + #1^5 & , 3, 0]] + Log[x - Root[-1 - #1 + #1^5 & , 4, 0]] + Log[x - Root[-1 - #1 + #1^5 & , 5, 0]]",
    ),
    (
      "N[RootSum[#^5-#-1&,Sin[#]/#&],25]",
      "5.03334423163214774877563931901654784498`25.",
    ),
    (
      "ToRadicals[RootSum[#^4+1&,Exp]]",
      "E^(-(-1)^(1/4)) + E^(-1)^(1/4) + E^(-(-1)^(3/4)) + E^(-1)^(3/4)",
    ),
    (
      "Series[RootSum[#^3-#-1&,Exp[x #]&],{x,0,2}]",
      "SeriesData[x, 0, {3, 0, 1}, 0, 3, 1]",
    ),
    ("RootSum[#^3-#-1&,Exp[x #]&]/.x->0", "3"),
    ("RootSum[#^3-#-1&,Exp[x #]&]/.x->1.", "4.633619721327364"),
    (
      "FullForm[RootSum[#^3-#-1&,Exp]]",
      "FullForm[RootSum[-1 - #1 + #1^3 & , E^#1 & ]]",
    ),
    (
      "FactorSquareFreeList[x^3-x]",
      "{{1, 1}, {x, 1}, {-1 + x^2, 1}}",
    ),
    (
      "FactorSquareFreeList[x^5-x^2]",
      "{{1, 1}, {x, 2}, {-1 + x^3, 1}}",
    ),
    (
      "FactorSquareFreeList[(x^3-1)(x-1)]",
      "{{1, 1}, {-1 + x, 2}, {1 + x + x^2, 1}}",
    ),
    (
      "FactorSquareFreeList[(x^3-1)(x^3-2)]",
      "{{1, 1}, {-2 + x^3, 1}, {-1 + x^3, 1}}",
    ),
    (
      "FactorSquareFreeList[(x-1)(x-2)(x-3)]",
      "{{1, 1}, {-3 + x, 1}, {-2 + x, 1}, {-1 + x, 1}}",
    ),
    (
      "FactorSquareFreeList[x^4+2x^3+x^2]",
      "{{1, 1}, {x, 2}, {1 + x, 2}}",
    ),
    (
      "FactorSquareFreeList[a(x^3-2)]",
      "{{1, 1}, {a, 1}, {-2 + x^3, 1}}",
    ),
    ("FactorSquareFreeList[x^3-a]", "{{-1, 1}, {a - x^3, 1}}"),
    ("FactorSquareFreeList[a x^3-b]", "{{-1, 1}, {b - a*x^3, 1}}"),
    (
      "FactorSquareFreeList[b x^3+a x+1]",
      "{{1, 1}, {1 + a*x + b*x^3, 1}}",
    ),
    (
      "FactorSquareFreeList[x^3/2-x-1]",
      "{{2, -1}, {-2 - 2*x + x^3, 1}}",
    ),
    (
      "FactorSquareFreeList[2x^3-2x-2]",
      "{{2, 1}, {-1 - x + x^3, 1}}",
    ),
    (
      "FactorSquareFreeList[-x^3+x+1]",
      "{{-1, 1}, {-1 - x + x^3, 1}}",
    ),
    (
      "FactorSquareFree[(1+6x+3x^4)/Expand[(-1-x+x^3)^2]]",
      "(1 + 6*x + 3*x^4)/(-1 - x + x^3)^2",
    ),
    (
      "FactorSquareFree[(1-4x^2+3x^4)/(-1+x^2-2x^4+x^6)]",
      "(1 - 4*x^2 + 3*x^4)/(-1 + x^2 - 2*x^4 + x^6)",
    ),
    (
      "FactorSquareFree[(3x-x^3)/(1-x^2+x^3)]",
      "-((x*(-3 + x^2))/(1 - x^2 + x^3))",
    ),
    ("FactorSquareFree[2+2x]", "2*(1 + x)"),
    ("FactorSquareFree[x^3-a]", "-a + x^3"),
    ("FactorSquareFree[a x^3-b]", "-b + a*x^3"),
    ("FactorSquareFree[x^4-x^2]", "x^2*(-1 + x^2)"),
    ("FactorSquareFree[(x+y)^2(x-y)]", "(x - y)*(x + y)^2"),
    ("FactorSquareFree[x^2-1/4]", "(-1 + 4*x^2)/4"),
    ("FactorSquareFree[6x^2-6]", "6*(-1 + x^2)"),
    ("FactorSquareFree[1-x^2]", "1 - x^2"),
    ("FactorList[x^3/2-x-1]", "{{2, -1}, {-2 - 2*x + x^3, 1}}"),
    ("FactorList[5x/3-5]", "{{3, -1}, {5, 1}, {-3 + x, 1}}"),
    (
      "FactorList[(x+1)/(x-2)^2]",
      "{{1, 1}, {-2 + x, -2}, {1 + x, 1}}",
    ),
    (
      "FactorSquareFreeList[5x/3-5]",
      "{{3, -1}, {5, 1}, {-3 + x, 1}}",
    ),
    (
      "FactorSquareFreeList[(x+1)/(x-2)^2]",
      "{{1, 1}, {-2 + x, -2}, {1 + x, 1}}",
    ),
    ("FactorSquareFreeList[x/3-y/2]", "{{6, -1}, {2*x - 3*y, 1}}"),
    (
      "FactorSquareFreeList[3/(x^2-1)]",
      "{{3, 1}, {-1 + x^2, -1}}",
    ),
    ("FactorSquareFree[(x+1)/(x-2)^2]", "(1 + x)/(-2 + x)^2"),
    ("FactorSquareFree[x/3-y/2]", "(2*x - 3*y)/6"),
    ("FactorSquareFree[1/x+1]", "(1 + x)/x"),
    ("FactorSquareFree[1/x+1/y]", "(x + y)/(x*y)"),
    ("FactorSquareFree[x/(x^2-2x+1)]", "x/(-1 + x)^2"),
    ("FactorSquareFree[1/2]", "1/2"),
    ("FactorSquareFree[a/b]", "a/b"),
    ("FactorSquareFree[(x/2+1)^2]", "(2 + x)^2/4"),
    (
      "FactorList[(x-2)/(x+1)^2]",
      "{{1, 1}, {-2 + x, 1}, {1 + x, -2}}",
    ),
    (
      "FactorList[(x-2)(x+3)/(x+1)^2/(x-5)]",
      "{{1, 1}, {-5 + x, -1}, {-2 + x, 1}, {1 + x, -2}, {3 + x, 1}}",
    ),
    (
      "FactorList[(x+3)/(x+1)]",
      "{{1, 1}, {1 + x, -1}, {3 + x, 1}}",
    ),
    (
      "FactorList[(x+1)/(x+3)]",
      "{{1, 1}, {1 + x, 1}, {3 + x, -1}}",
    ),
    (
      "FactorList[2/3(x+1)/(x+3)]",
      "{{2, 1}, {3, -1}, {1 + x, 1}, {3 + x, -1}}",
    ),
    (
      "FactorList[-2/3(x+1)/(x+3)]",
      "{{-2, 1}, {3, -1}, {1 + x, 1}, {3 + x, -1}}",
    ),
    ("FactorList[1/(x+3)]", "{{1, 1}, {3 + x, -1}}"),
    ("FactorList[y/x]", "{{1, 1}, {x, -1}, {y, 1}}"),
    ("FactorList[x/y]", "{{1, 1}, {x, 1}, {y, -1}}"),
    ("FactorList[x/(3y)]", "{{3, -1}, {x, 1}, {y, -1}}"),
    ("FactorList[1/3]", "{{3, -1}}"),
    ("FactorList[-2/3]", "{{-2, 1}, {3, -1}}"),
    (
      "FactorSquareFreeList[(x-2)/(x+1)^2]",
      "{{1, 1}, {-2 + x, 1}, {1 + x, -2}}",
    ),
    ("FactorSquareFreeList[y/x]", "{{1, 1}, {x, -1}, {y, 1}}"),
    (
      "FactorSquareFreeList[2/3(x+1)/(x+3)]",
      "{{2, 1}, {3, -1}, {1 + x, 1}, {3 + x, -1}}",
    ),
    (
      "FactorSquareFreeList[(x^3-1)/(3x^2-3)]",
      "{{3, -1}, {1 + x, -1}, {1 + x + x^2, 1}}",
    ),
    ("FactorSquareFreeList[1/3]", "{{3, -1}}"),
    ("FactorSquareFreeList[x^2/4-1]", "{{4, -1}, {-4 + x^2, 1}}"),
    (
      "FactorSquareFreeList[x^2/4-y^2]",
      "{{4, -1}, {x^2 - 4*y^2, 1}}",
    ),
    ("E+E^(-Sqrt[2])", "E + E^(-Sqrt[2])"),
    ("E^2+E^(-Sqrt[2])", "E^2 + E^(-Sqrt[2])"),
    ("E+E^(-1)", "E^(-1) + E"),
    ("E+E^(-2)", "E^(-2) + E"),
    ("E+E^Sqrt[2]", "E + E^Sqrt[2]"),
    ("E+E^(-x)", "E + E^(-x)"),
    ("E^2+E^x", "E^2 + E^x"),
    ("E+E^x", "E + E^x"),
    ("E^(-2)+E^x", "E^(-2) + E^x"),
    ("2+2^Sqrt[2]", "2 + 2^Sqrt[2]"),
    ("Pi+Pi^(-Sqrt[2])", "Pi + Pi^(-Sqrt[2])"),
    ("Pi+Pi^Sqrt[2]", "Pi + Pi^Sqrt[2]"),
    ("x+x^(-Sqrt[2])", "x + x^(-Sqrt[2])"),
    ("x+x^(-1)", "x^(-1) + x"),
    ("x^2+x^(-Sqrt[2])+x", "x + x^2 + x^(-Sqrt[2])"),
    ("x+x^a+x^(-a)", "x + x^(-a) + x^a"),
    ("E+E^(1/2)+E^(-1/2)", "1/Sqrt[E] + Sqrt[E] + E"),
    ("E+E^Pi+E^(-Pi)", "E + E^(-Pi) + E^Pi"),
    ("StruveH[1/3,0]", "0"),
    ("StruveH[-2/3,0]", "0"),
    ("StruveH[-4/3,0]", "StruveH[-4/3, 0]"),
    ("SphericalBesselJ[-1/3,0]", "SphericalBesselJ[-1/3, 0]"),
    ("SphericalBesselJ[1/3,0]", "0"),
    ("BesselJ[Sqrt[2],0]", "BesselJ[Sqrt[2], 0]"),
    ("BesselJ[-Sqrt[2],0]", "BesselJ[-Sqrt[2], 0]"),
    ("BesselK[Pi,0]", "BesselK[Pi, 0]"),
    ("BesselY[0.5,0]", "ComplexInfinity"),
    ("BesselK[0.5,0]", "ComplexInfinity"),
    ("BesselI[-0.5,0]", "ComplexInfinity"),
    ("BesselY[1/2,0.]", "ComplexInfinity"),
    (
      "Normal[RootSum[#^4-#-1&,Exp]]",
      "E^Root[-1 - #1 + #1^4 & , 1, 0] + E^Root[-1 - #1 + #1^4 & , 2, 0] + E^Root[-1 - #1 + #1^4 & , 3, 0] + E^Root[-1 - #1 + #1^4 & , 4, 0]",
    ),
    ("NumericQ[RootSum[#^3-#-1&,Exp]]", "True"),
    ("NumericQ[RootSum[#^3-#-1&,Exp[x #]&]]", "False"),
    ("1.+Root[#^3-#-1&,1]", "2.3247179572447463"),
    ("2. RootSum[#^3-#-1&,Exp]", "9.267239442654729"),
    ("Sort[{x,x^(-Sqrt[2])}]", "{x, x^(-Sqrt[2])}"),
    ("Sort[{x^2,x^(-Sqrt[2])}]", "{x^2, x^(-Sqrt[2])}"),
    ("Sort[{x^2,x^Sqrt[2]}]", "{x^2, x^Sqrt[2]}"),
    ("Sort[{x^2,x^(Sqrt[2]/2)}]", "{x^2, x^(1/Sqrt[2])}"),
    ("Sort[{x^2,x^(-Sqrt[2]/2)}]", "{x^2, x^(-(1/Sqrt[2]))}"),
    ("Sort[{x^2,x^Pi}]", "{x^2, x^Pi}"),
    ("Sort[{x^2,x^(-Pi)}]", "{x^2, x^(-Pi)}"),
    ("Sort[{x,x^(1+Sqrt[2])}]", "{x, x^(1 + Sqrt[2])}"),
    ("Sort[{x,x^(-1-Sqrt[2])}]", "{x, x^(-1 - Sqrt[2])}"),
    ("Sort[{x,x^(-a)}]", "{x, x^(-a)}"),
    ("Sort[{x^2,x^(2a)}]", "{x^2, x^(2*a)}"),
    ("Sort[{x^2,x^(-2a)}]", "{x^2, x^(-2*a)}"),
    ("Sort[{x^(1/2),x^(-Sqrt[2])}]", "{Sqrt[x], x^(-Sqrt[2])}"),
    ("x^(-Sqrt[2]) x^y+x", "x + x^(-Sqrt[2] + y)"),
    (
      "Sort[{x^Sqrt[3],x^(-Sqrt[2])}]",
      "{x^(-Sqrt[2]), x^Sqrt[3]}",
    ),
    ("Sort[{x^a,x^(-Sqrt[2])}]", "{x^(-Sqrt[2]), x^a}"),
    ("x^a+x^(-Sqrt[2])", "x^(-Sqrt[2]) + x^a"),
    ("x^a+x^(-2)", "x^(-2) + x^a"),
    ("2^(-Sqrt[2])+2^Sqrt[2]", "2^(-Sqrt[2]) + 2^Sqrt[2]"),
    ("BesselY[Pi,0]", "BesselY[Pi, 0]"),
    ("BesselI[Pi,0]", "BesselI[Pi, 0]"),
    ("BesselY[Sqrt[2],0]", "BesselY[Sqrt[2], 0]"),
    ("SphericalBesselJ[Sqrt[2],0]", "0"),
    ("RootSum[#^3-#-1&,Exp[2. #]&]", "14.375549006420645"),
    ("RootSum[#^3-#-1&,x+2. #&]", "(0. + 0.*I) + 3*x"),
    (
      "RootSum[#^3-#-1.&,Log[x-#]&]",
      "Log[-1.324717957244746 + x] + Log[(0.662358978622373 - 0.5622795120623012*I) + x] + Log[(0.662358978622373 + 0.5622795120623012*I) + x]",
    ),
    (
      "Sort[{RootSum[#^3-1&,Exp],RootSum[#^3-2&,Exp]}]",
      "{RootSum[-2 + #1^3 & , E^#1 & ], RootSum[-1 + #1^3 & , E^#1 & ]}",
    ),
    ("Sort[{f[-1+x^3],f[-2+x^3]}]", "{f[-2 + x^3], f[-1 + x^3]}"),
    (
      "Sort[{f[-1+x^3&],f[-2+x^3&]}]",
      "{f[-2 + x^3 & ], f[-1 + x^3 & ]}",
    ),
    ("Sort[{-1+#&,-2+#&}]", "{-2 + #1 & , -1 + #1 & }"),
    ("Sort[{f[2+x],f[1+x]}]", "{f[1 + x], f[2 + x]}"),
    ("f[-1+x]+f[-2+x]", "f[-2 + x] + f[-1 + x]"),
    ("f[g[-1+x]]+f[g[-2+x]]", "f[g[-2 + x]] + f[g[-1 + x]]"),
    (
      "Root[#^5-#-1&,1]+Root[#^5-#-2&,1]",
      "Root[-2 - #1 + #1^5 & , 1, 0] + Root[-1 - #1 + #1^5 & , 1, 0]",
    ),
    ("f[#^2&]+f[#&]", "f[#1 & ] + f[#1^2 & ]"),
    ("f[Sin[#]&]+f[Cos[#]&]", "f[Cos[#1] & ] + f[Sin[#1] & ]"),
    ("f[-1+x,2]+f[-2+x,1]", "f[-2 + x, 1] + f[-1 + x, 2]"),
    ("x #^3-#", "-#1 + x*#1^3"),
    ("x #^3-#2+#", "#1 + x*#1^3 - #2"),
    ("a #+#^2", "a*#1 + #1^2"),
    ("f[x]^2 y - f[x]", "-f[x] + y*f[x]^2"),
    (
      "D[RootSum[#^3-x #-1&,Exp],x]",
      "RootSum[1 + x*#1 - #1^3 & , (E^#1*#1)/(-x + 3*#1^2) & ]",
    ),
    ("D[RootSum[#^3-a&,Log[x-#]&],x]", "(3*x^2)/(-a + x^3)"),
    (
      "Integrate[1/(x^3+x+1),x]",
      "RootSum[1 + #1 + #1^3 & , Log[x - #1]/(1 + 3*#1^2) & ]",
    ),
    (
      "Integrate[1/(x^4+x+1),x]",
      "RootSum[1 + #1 + #1^4 & , Log[x - #1]/(1 + 4*#1^3) & ]",
    ),
    (
      "Integrate[x^2/(x^4+x+1),x]",
      "RootSum[1 + #1 + #1^4 & , (Log[x - #1]*#1^2)/(1 + 4*#1^3) & ]",
    ),
    ("D[Integrate[1/(x^3+x+1),x],x]", "(1 + x + x^3)^(-1)"),
    ("D[Integrate[1/(x^5-x+1),x],x]", "(1 - x + x^5)^(-1)"),
    (
      "Integrate[1/(x^3+x+1),{x,0,1}]",
      "RootSum[1 + #1 + #1^3 & , Log[1 - #1]/(1 + 3*#1^2) & ] - RootSum[1 + #1 + #1^3 & , Log[-#1]/(1 + 3*#1^2) & ]",
    ),
    (
      "Simplify[D[Integrate[(x+1)/(x^4+x+1),x],x]]",
      "(1 + x)/(1 + x + x^4)",
    ),
    ("RootSum[#^2+#+1&,#^3&]", "2"),
    ("RootSum[#^4+a #^2+b&,#^2&]", "-2*a"),
    ("RootSum[#^3+p #+q&,(#+1)^2&]", "3 - 2*p"),
    ("RootSum[#^3-2&,1/(#^2+#+1)&]", "-3"),
    (
      "RootSum[#^4-10#^2+1&,Sqrt[#]&]",
      "RootSum[1 - 10*#1^2 + #1^4 & , Sqrt[#1] & ]",
    ),
    ("RootSum[#^6-1&,Exp]", "RootSum[-1 + #1^6 & , E^#1 & ]"),
    ("RootSum[#^3+#+1&,Tan]//N", "-0.5997880977781292"),
    ("Limit[RootSum[#^3-#-1&,Exp[x #]&],x->0]", "3"),
    ("RootSum[#^3-#-1&,Function[x,x^4]]", "2"),
    ("RootSum[#^3-#-1&,Cos[a #]&]/.a->0", "3"),
    (
      "Series[RootSum[#^3-#-1&,Sin[x #]&],{x,0,5}]",
      "SeriesData[x, 0, {-1/2, 0, 1/24}, 3, 6, 1]",
    ),
    ("RootSum[#^3-#-1&,Exp]/RootSum[#^3-#-1&,Exp]", "1"),
    ("RootSum[#^3-#-1&,Exp]>4", "True"),
    ("Floor[RootSum[#^3-#-1&,Exp]]", "4"),
    (
      "Re[RootSum[#^3-#-1&,Exp]]",
      "RootSum[-1 - #1 + #1^3 & , E^#1 & ]",
    ),
    (
      "Conjugate[RootSum[#^3-#-1&,Exp]]",
      "RootSum[-1 - #1 + #1^3 & , E^#1 & ]",
    ),
    ("x #-#", "-#1 + x*#1"),
    ("x #^3+#", "#1 + x*#1^3"),
    ("x #-#^2", "x*#1 - #1^2"),
    ("x #-#^3", "x*#1 - #1^3"),
    ("x #^2 y-#", "-#1 + x*y*#1^2"),
    ("x #1+#2", "x*#1 + #2"),
    ("x #2+#1", "#1 + x*#2"),
    ("x y #1+a #1", "a*#1 + x*y*#1"),
    ("b #1+a #1", "a*#1 + b*#1"),
    ("a[1] #1+#1", "#1 + a[1]*#1"),
  ]);
}

#[test]
fn root_sums_and_orders_of_powers_3() {
  check(&[
    ("Sin[x] #1+#1^2", "Sin[x]*#1 + #1^2"),
    ("x #^3-#1^2", "-#1^2 + x*#1^3"),
    ("E^# #+#", "#1 + E^#1*#1"),
    ("a f[1]+f[1]^2", "a*f[1] + f[1]^2"),
    ("Sin[x] f[1]+f[1]^2", "f[1]^2 + f[1]*Sin[x]"),
    ("x f[1]^3-f[2]", "x*f[1]^3 - f[2]"),
    ("x f[1]-f[1]^2", "x*f[1] - f[1]^2"),
    ("x f[1]-f[1]^3", "x*f[1] - f[1]^3"),
    ("E^f[1] f[1]+f[1]", "f[1] + E^f[1]*f[1]"),
    ("E^f[1]+f[1]", "E^f[1] + f[1]"),
    ("a g[x]+g[x]^2", "a*g[x] + g[x]^2"),
    ("a y+y^2", "a*y + y^2"),
    ("a Sin[x]+Sin[x]^2", "a*Sin[x] + Sin[x]^2"),
    ("z Sin[x]+Sin[x]^2", "z*Sin[x] + Sin[x]^2"),
    ("z f[1]+f[1]^2", "z*f[1] + f[1]^2"),
    ("a b f[1]+f[1]^2", "a*b*f[1] + f[1]^2"),
    ("a b f[1]^2+f[1]^3", "a*b*f[1]^2 + f[1]^3"),
    ("2 a f[1]+3 f[1]^2", "2*a*f[1] + 3*f[1]^2"),
    ("a Sin[x]^2+Sin[x]^3", "a*Sin[x]^2 + Sin[x]^3"),
    (
      "a Sin[x]^2+Sin[x]^3+Cos[x]",
      "Cos[x] + a*Sin[x]^2 + Sin[x]^3",
    ),
    (
      "a f[1]+f[1]^2+f[1]^3+b f[1]^3",
      "a*f[1] + f[1]^2 + f[1]^3 + b*f[1]^3",
    ),
    ("a f[1]+1/f[1]", "f[1]^(-1) + a*f[1]"),
    ("a/f[1]+f[1]", "a/f[1] + f[1]"),
    ("a/f[1]+f[1]^2", "a/f[1] + f[1]^2"),
    ("a/f[1]^2+1/f[1]", "a/f[1]^2 + f[1]^(-1)"),
    ("a Sqrt[f[1]]+f[1]", "a*Sqrt[f[1]] + f[1]"),
    ("a f[1]+Sqrt[f[1]]", "Sqrt[f[1]] + a*f[1]"),
    ("a f[1]^n+f[1]^2", "f[1]^2 + a*f[1]^n"),
    ("a f[1]^n+f[1]", "f[1] + a*f[1]^n"),
    ("#1 #2+#1+#2", "#1 + #2 + #1*#2"),
    ("#1^2+#2^2+2#1 #2", "#1^2 + 2*#1*#2 + #2^2"),
    ("c+(a+b)#1+#1^3", "c + (a + b)*#1 + #1^3"),
    ("1-#^2+a #", "1 + a*#1 - #1^2"),
    ("f[#]+#", "f[#1] + #1"),
    ("x+#", "x + #1"),
    ("x^2+#", "x^2 + #1"),
    ("#+y^3+x #", "y^3 + #1 + x*#1"),
    ("Sin[#]+#", "Sin[#1] + #1"),
    ("Sin[#]+#^2+1", "1 + Sin[#1] + #1^2"),
    ("Exp[#]+#^2+1", "1 + E^#1 + #1^2"),
    ("Sqrt[#]+#+1/#", "#1^(-1) + Sqrt[#1] + #1"),
    ("#1-#2 #1^2", "#1 - #1^2*#2"),
    ("(1+#)^2+#", "#1 + (1 + #1)^2"),
    ("a b #+c d #^2-e", "-e + a*b*#1 + c*d*#1^2"),
    ("Sqrt[f[1]]+f[1]", "Sqrt[f[1]] + f[1]"),
    ("f[1]^(1/3)+f[1]", "f[1]^(1/3) + f[1]"),
    ("f[1]^(1/3)+f[1]^2", "f[1]^(1/3) + f[1]^2"),
    ("Sqrt[f[1]]+f[1]+1/f[1]", "f[1]^(-1) + Sqrt[f[1]] + f[1]"),
    ("Sqrt[x[1]]+x[2]", "Sqrt[x[1]] + x[2]"),
    ("Sqrt[x[2]]+x[1]", "x[1] + Sqrt[x[2]]"),
    ("Sqrt[f[x]]+f[x]", "Sqrt[f[x]] + f[x]"),
    ("Sqrt[Sin[x]]+Sin[x]", "Sqrt[Sin[x]] + Sin[x]"),
    ("f[1]^(3/2)+f[1]", "f[1] + f[1]^(3/2)"),
    (
      "f[1]^(3/2)+f[1]^2+f[1]+Sqrt[f[1]]",
      "Sqrt[f[1]] + f[1] + f[1]^(3/2) + f[1]^2",
    ),
    ("f[1]^2.5+f[1]^3+f[1]", "f[1] + f[1]^2.5 + f[1]^3"),
    ("f[1]^a+f[1]", "f[1] + f[1]^a"),
    ("2 Sqrt[f[1]]+f[1]", "2*Sqrt[f[1]] + f[1]"),
    ("x^(1/Sqrt[2])", "x^(1/Sqrt[2])"),
    ("x^(2^(-1/3))", "x^2^(-1/3)"),
    ("x^(1/Pi)", "x^Pi^(-1)"),
    ("x^(1/Sqrt[y])", "x^(1/Sqrt[y])"),
    ("E^(1/Sqrt[2])", "E^(1/Sqrt[2])"),
    ("2^(1/Sqrt[2])", "2^(1/Sqrt[2])"),
    ("(1/Sqrt[2])^x", "2^(-1/2*x)"),
    ("(1/Sqrt[y])^x", "y^(-1/2*x)"),
    ("x^Sqrt[2]", "x^Sqrt[2]"),
    ("x^(1/Sqrt[2])*y", "x^(1/Sqrt[2])*y"),
    ("1/x^(1/Sqrt[2])", "x^(-(1/Sqrt[2]))"),
    ("f[x]^(1/Sqrt[y])", "f[x]^(1/Sqrt[y])"),
    ("x^(1/(2 Sqrt[y]))", "x^(1/(2*Sqrt[y]))"),
    ("x^y^(-1/2)", "x^(1/Sqrt[y])"),
    ("{x^(1/Sqrt[2])}", "{x^(1/Sqrt[2])}"),
    ("Sin[x]^(1/Sqrt[2])", "Sin[x]^(1/Sqrt[2])"),
  ]);
}

#[test]
fn messages_for_root_sums() {
  check_messages(&[
    (
      "Tally[Infinity]",
      "Tally::listrp: List, SparseArray object or structured array expected at position 1 in Tally[Infinity].",
    ),
    (
      "Gather[Infinity]",
      "Gather::list: List expected at position 1 in Gather[Infinity].",
    ),
    (
      "RootSum[Sin[#]&,f]",
      "RootSum::poly: Sin[#1] &  is not a polynomial.",
    ),
    (
      "RootSum[x,f]",
      "RootSum::upfn: x is not a univariate pure function.",
    ),
    (
      "RootSum[-1,f]",
      "RootSum::upfn: -1 is not a univariate pure function.",
    ),
    (
      "RootSum[\"a\",f]",
      "RootSum::upfn: a is not a univariate pure function.",
    ),
    (
      "RootSum[]",
      "RootSum::argrx: RootSum called with 0 arguments; 2 arguments are expected.",
    ),
    (
      "RootSum[#&]",
      "RootSum::argrx: RootSum called with 1 arguments; 2 arguments are expected.",
    ),
  ]);
}

#[test]
fn infinite_sums_and_associations() {
  check(&[
    (
      "Sum[1/(n^2+n+1),{n,1,Infinity}]",
      "((-I)*(PolyGamma[0, 1 + (-1)^(1/3)] - PolyGamma[0, 1 - (-1)^(2/3)]))/Sqrt[3]",
    ),
    (
      "Sum[1/(n^2+n+3),{n,0,Infinity}]",
      "(Pi*Tanh[(Sqrt[11]*Pi)/2])/Sqrt[11]",
    ),
    (
      "Sum[1/(n^2+2),{n,0,Infinity}]",
      "(1 + Sqrt[2]*Pi*Coth[Sqrt[2]*Pi])/4",
    ),
    (
      "Sum[1/(n^2+2),{n,1,Infinity}]",
      "(-1 + Sqrt[2]*Pi*Coth[Sqrt[2]*Pi])/4",
    ),
    (
      "Sum[1/(n^2+a^2),{n,1,Infinity}]",
      "(-1 + a*Pi*Coth[a*Pi])/(2*a^2)",
    ),
    (
      "Sum[1/(n^2+a),{n,1,Infinity}]",
      "(-1 + Sqrt[a]*Pi*Coth[Sqrt[a]*Pi])/(2*a)",
    ),
    (
      "Sum[1/(n^2-2),{n,0,Infinity}]",
      "(-1 - Sqrt[2]*Pi*Cot[Sqrt[2]*Pi])/4",
    ),
    ("Sum[1/(n^2+2n+2),{n,0,Infinity}]", "(-1 + Pi*Coth[Pi])/2"),
    (
      "Sum[1/(n^2+2n+5),{n,0,Infinity}]",
      "(-1 + 2*Pi*Coth[2*Pi])/8",
    ),
    ("Sum[1/(4n^2+1),{n,0,Infinity}]", "(2 + Pi*Coth[Pi/2])/4"),
    (
      "Sum[1/(n^2+1)^2,{n,0,Infinity}]",
      "(2 + Pi*Coth[Pi] + Pi^2*Csch[Pi]^2)/4",
    ),
    (
      "Sum[1/(n^2+1)^2,{n,1,Infinity}]",
      "(-2 + Pi*Coth[Pi] + Pi^2*Csch[Pi]^2)/4",
    ),
    ("Sum[n/(n^4+4),{n,1,Infinity}]", "3/8"),
    ("Sum[n/(n^4+n^2+1),{n,1,Infinity}]", "1/2"),
    (
      "Sum[1/(n^4+1),{n,0,Infinity}]",
      "(2 + (-1)^(1/4)*Pi*Cot[(-1)^(1/4)*Pi] + (-1)^(3/4)*Pi*Cot[(-1)^(3/4)*Pi])/4",
    ),
    (
      "Sum[1/(n^4+1),{n,1,Infinity}]",
      "(-2 + (-1)^(1/4)*Pi*Cot[(-1)^(1/4)*Pi] + (-1)^(3/4)*Pi*Cot[(-1)^(3/4)*Pi])/4",
    ),
    (
      "Sum[1/(n^4+n^2+1),{n,1,Infinity}]",
      "-1/2*RootSum[3 + 6*#1 + 7*#1^2 + 4*#1^3 + #1^4 & , PolyGamma[0, -#1]/(3 + 7*#1 + 6*#1^2 + 2*#1^3) & ]",
    ),
    (
      "Sum[1/(n^3+1),{n,0,Infinity}]",
      "-1/3*RootSum[1 + #1^3 & , PolyGamma[0, -#1]/#1^2 & ]",
    ),
    (
      "Sum[1/(n^3+1),{n,1,Infinity}]",
      "-1/3*RootSum[2 + 3*#1 + 3*#1^2 + #1^3 & , PolyGamma[0, -#1]/(1 + 2*#1 + #1^2) & ]",
    ),
    (
      "Sum[1/(n^3-1),{n,2,Infinity}]",
      "-1/3*RootSum[7 + 12*#1 + 6*#1^2 + #1^3 & , PolyGamma[0, -#1]/(4 + 4*#1 + #1^2) & ]",
    ),
    (
      "Sum[1/(n(n^2+1)),{n,1,Infinity}]",
      "(2*EulerGamma + PolyGamma[0, 1 - I] + PolyGamma[0, 1 + I])/2",
    ),
    ("Sum[1/(n^2(n+1)),{n,1,Infinity}]", "-1 + Pi^2/6"),
    (
      "Sum[1/(n^3(n+1)),{n,1,Infinity}]",
      "(6 - Pi^2 + 6*Zeta[3])/6",
    ),
    (
      "Sum[1/(n^2(n+1)^2(n+2)^2),{n,1,Infinity}]",
      "-39/16 + Pi^2/4",
    ),
    ("Sum[1/((2n+1)(2n+3)),{n,0,Infinity}]", "1/2"),
    ("Sum[1/((2n+1)^2),{n,0,Infinity}]", "Pi^2/8"),
    ("Sum[1/((2n+1)^3),{n,0,Infinity}]", "(7*Zeta[3])/8"),
    ("Sum[1/((3n+1)(3n+2)),{n,0,Infinity}]", "Pi/(3*Sqrt[3])"),
    ("Sum[1/((4n+1)(4n+3)),{n,0,Infinity}]", "Pi/8"),
    ("Sum[1/(n(2n+1)),{n,1,Infinity}]", "2 - 2*Log[2]"),
    (
      "Sum[1/(n(n+a)),{n,1,Infinity}]",
      "(EulerGamma + PolyGamma[0, 1 + a])/a",
    ),
    (
      "Sum[1/((n+a)(n+b)),{n,0,Infinity}]",
      "(PolyGamma[0, a] - PolyGamma[0, b])/(a - b)",
    ),
    ("Sum[1/(n+a)^2,{n,0,Infinity}]", "PolyGamma[1, a]"),
    ("Sum[1/(n+1/3)^2,{n,0,Infinity}]", "PolyGamma[1, 1/3]"),
    ("Sum[1/(n+1/4)^2,{n,0,Infinity}]", "8*Catalan + Pi^2"),
    (
      "Sum[1/(n^3+n+1),{n,1,Infinity}]",
      "-RootSum[3 + 4*#1 + 3*#1^2 + #1^3 & , PolyGamma[0, -#1]/(4 + 6*#1 + 3*#1^2) & ]",
    ),
    (
      "Sum[n/(n^3+n+1),{n,1,Infinity}]",
      "-RootSum[3 + 4*#1 + 3*#1^2 + #1^3 & , (PolyGamma[0, -#1] + PolyGamma[0, -#1]*#1)/(4 + 6*#1 + 3*#1^2) & ]",
    ),
    (
      "Sum[1/(n^5+n+1),{n,0,Infinity}]",
      "-RootSum[1 + #1 + #1^5 & , PolyGamma[0, -#1]/(1 + 5*#1^4) & ]",
    ),
    ("Sum[(2n+1)/(n^2(n+1)^2),{n,1,Infinity}]", "1"),
    ("Sum[1/(n^2+1),{n,2,Infinity}]", "(-2 + Pi*Coth[Pi])/2"),
    ("Sum[1/(n^2+1),{n,-Infinity,Infinity}]", "Pi*Coth[Pi]"),
    ("Sum[1/(n^4+4),{n,0,Infinity}]", "(1 + Pi*Coth[Pi])/8"),
    ("Sum[1/(n^4+4),{n,-Infinity,Infinity}]", "(Pi*Coth[Pi])/4"),
    (
      "Sum[1/(n^4+3n^2+2),{n,1,Infinity}]",
      "(-1 + 2*Pi*Coth[Pi] - Sqrt[2]*Pi*Coth[Sqrt[2]*Pi])/4",
    ),
    (
      "Sum[n^2/(n^4+1),{n,1,Infinity}]",
      "((-1)^(3/4)*Pi*Cot[(-1)^(1/4)*Pi] + (-1)^(1/4)*Pi*Cot[(-1)^(3/4)*Pi])/4",
    ),
    ("Sum[n^2/(n^4+4),{n,1,Infinity}]", "(Pi*Coth[Pi])/4"),
    (
      "Sum[(-1)^n/(3n+2),{n,0,Infinity}]",
      "Pi/(3*Sqrt[3]) - Log[2]/3",
    ),
    (
      "Sum[(-1)^n/(4n+1),{n,0,Infinity}]",
      "(Pi + 2*Log[1 + Sqrt[2]])/(4*Sqrt[2])",
    ),
    ("Sum[(-1)^n/(n+1),{n,0,Infinity}]", "Log[2]"),
    ("Sum[(-1)^n/(n+2),{n,0,Infinity}]", "1 - Log[2]"),
    ("Sum[(-1)^n/(n+1/2),{n,0,Infinity}]", "Pi/2"),
    (
      "Sum[(-1)^n/(n+a),{n,0,Infinity}]",
      "HurwitzLerchPhi[-1, 1, a]",
    ),
    (
      "Sum[(-1)^n/(3n+1)^2,{n,0,Infinity}]",
      "(Zeta[2, 1/6] - Zeta[2, 2/3])/36",
    ),
    ("Sum[(-1)^n/(n^2+1),{n,0,Infinity}]", "(1 + Pi*Csch[Pi])/2"),
    ("Sum[(-1)^n/(n^2+1),{n,1,Infinity}]", "(-1 + Pi*Csch[Pi])/2"),
    (
      "Sum[(-1)^n/(n^2+a^2),{n,1,Infinity}]",
      "(-1 + a*Pi*Csch[a*Pi])/(2*a^2)",
    ),
    ("Sum[(-1)^n/(n(n+1)),{n,1,Infinity}]", "1 - 2*Log[2]"),
    ("Sum[(-1)^n/(n(n+1)(n+2)),{n,1,Infinity}]", "5/4 - 2*Log[2]"),
    ("Sum[(-1)^n/(4n^2-1),{n,1,Infinity}]", "(2 - Pi)/4"),
    ("Sum[(-1)^n/(n(2n+1)),{n,1,Infinity}]", "2 - Pi/2 - Log[2]"),
    (
      "Sum[(-1)^n/(n^2(n+1)),{n,1,Infinity}]",
      "-1 - Pi^2/12 + 2*Log[2]",
    ),
    ("Sum[(-1)^(n+1)/n,{n,1,Infinity}]", "Log[2]"),
    (
      "Sum[(-1)^(n+1)/(3n-2),{n,1,Infinity}]",
      "(Sqrt[3]*Pi + 3*Log[2])/9",
    ),
    (
      "Sum[(-1)^n/(3n+1),{n,2,Infinity}]",
      "(-27 + 4*Sqrt[3]*Pi + 12*Log[2])/36",
    ),
    (
      "Sum[Cos[n x]/n,{n,1,Infinity}]",
      "(-Log[1 - E^(I*x)] - Log[(-1 + E^(I*x))/E^(I*x)])/2",
    ),
    (
      "Sum[Sin[n x]/n,{n,1,Infinity}]",
      "(I/2)*(Log[1 - E^(I*x)] - Log[(-1 + E^(I*x))/E^(I*x)])",
    ),
    (
      "Sum[Sin[n x]/n^2,{n,1,Infinity}]",
      "(I/2)*(PolyLog[2, E^((-I)*x)] - PolyLog[2, E^(I*x)])",
    ),
    (
      "Sum[Sin[n x]/n^3,{n,1,Infinity}]",
      "(I/2)*(PolyLog[3, E^((-I)*x)] - PolyLog[3, E^(I*x)])",
    ),
    (
      "Sum[Cos[n x]/n^3,{n,1,Infinity}]",
      "(PolyLog[3, E^((-I)*x)] + PolyLog[3, E^(I*x)])/2",
    ),
    (
      "Sum[Cos[n x]/n^4,{n,1,Infinity}]",
      "(PolyLog[4, E^((-I)*x)] + PolyLog[4, E^(I*x)])/2",
    ),
    (
      "Sum[Cos[n]/n^2,{n,1,Infinity}]",
      "(PolyLog[2, E^(-I)] + PolyLog[2, E^I])/2",
    ),
    ("Sum[Sin[n]/n,{n,1,Infinity}]", "(-1 + Pi)/2"),
    (
      "Sum[Sin[2n x]/n,{n,1,Infinity}]",
      "(I/2)*(Log[1 - E^((2*I)*x)] - Log[(-1 + E^((2*I)*x))/E^((2*I)*x)])",
    ),
    (
      "Sum[(-1)^n Cos[n x]/n^2,{n,1,Infinity}]",
      "(PolyLog[2, -E^((-I)*x)] + PolyLog[2, -E^(I*x)])/2",
    ),
    ("Sum[1/(2n)!,{n,0,Infinity}]", "Cosh[1]"),
    ("Sum[1/(2n+1)!,{n,0,Infinity}]", "Sinh[1]"),
    ("Sum[x^n/n!^2,{n,0,Infinity}]", "BesselI[0, 2*Sqrt[x]]"),
    ("Sum[(-1)^n/(2n)!,{n,0,Infinity}]", "Cos[1]"),
    ("Sum[(-1)^n x^(2n)/(2n)!,{n,0,Infinity}]", "Cos[x]"),
    ("Sum[n^3/n!,{n,0,Infinity}]", "5*E"),
    (
      "Sum[1/2^(2^n),{n,0,Infinity}]",
      "Sum[2^(-2^n), {n, 0, Infinity}]",
    ),
    ("Sum[1/n^(3/2),{n,1,Infinity}]", "Zeta[3/2]"),
    (
      "Sum[1/(n^4+2),{n,1,Infinity}]",
      "(-2 + (-2)^(1/4)*Pi*Cot[(-2)^(1/4)*Pi] + (-1)^(3/4)*2^(1/4)*Pi*Cot[(-1)^(3/4)*2^(1/4)*Pi])/8",
    ),
    (
      "Sum[1/(2n^2+n+1),{n,0,Infinity}]",
      "(I*(PolyGamma[0, 1/4 - (I/4)*Sqrt[7]] - PolyGamma[0, 1/4 + (I/4)*Sqrt[7]]))/Sqrt[7]",
    ),
    (
      "Sum[1/(n^2+n/2+1),{n,0,Infinity}]",
      "((2*I)*(PolyGamma[0, 1/4 - (I/4)*Sqrt[15]] - PolyGamma[0, 1/4 + (I/4)*Sqrt[15]]))/Sqrt[15]",
    ),
    (
      "Sum[1/(n(n^2+2)),{n,1,Infinity}]",
      "(2*EulerGamma + PolyGamma[0, 1 - I*Sqrt[2]] + PolyGamma[0, 1 + I*Sqrt[2]])/4",
    ),
    (
      "Sum[1/(n^2(n^2+1)),{n,1,Infinity}]",
      "(3 + Pi^2 - 3*Pi*Coth[Pi])/6",
    ),
    (
      "Sum[1/(n^2+3n+1),{n,0,Infinity}]",
      "(5 + Sqrt[5]*Pi*Tan[(Sqrt[5]*Pi)/2])/5",
    ),
    (
      "Sum[1/(n^2+n-1),{n,1,Infinity}]",
      "(5 + Sqrt[5]*Pi*Tan[(Sqrt[5]*Pi)/2])/5",
    ),
    (
      "Sum[1/(n^2+n+2),{n,0,Infinity}]",
      "(Pi*Tanh[(Sqrt[7]*Pi)/2])/Sqrt[7]",
    ),
    (
      "Sum[1/(n^2+n+2),{n,1,Infinity}]",
      "(-7 + 2*Sqrt[7]*Pi*Tanh[(Sqrt[7]*Pi)/2])/14",
    ),
    (
      "Sum[1/(n^2+3n+4),{n,0,Infinity}]",
      "(-7 + 2*Sqrt[7]*Pi*Tanh[(Sqrt[7]*Pi)/2])/14",
    ),
    (
      "Sum[1/(n^2+3n+5),{n,1,Infinity}]",
      "(-88 + 15*Sqrt[11]*Pi*Tanh[(Sqrt[11]*Pi)/2])/165",
    ),
    (
      "Sum[1/(n^2-n+1),{n,1,Infinity}]",
      "(I*(PolyGamma[0, 1 - (-1)^(1/3)] - PolyGamma[0, 1 + (-1)^(2/3)]))/Sqrt[3]",
    ),
    ("Sum[1/(n^2+n+1/2),{n,0,Infinity}]", "Pi*Tanh[Pi/2]"),
    ("Sum[1/(2n^2+2n+1),{n,0,Infinity}]", "(Pi*Tanh[Pi/2])/2"),
    (
      "Sum[1/(n^2+n+a),{n,0,Infinity}]",
      "(Pi*Tan[(Sqrt[1 - 4*a]*Pi)/2])/Sqrt[1 - 4*a]",
    ),
    (
      "Sum[1/(n^2+4)^2,{n,1,Infinity}]",
      "(-1 + Pi*Coth[2*Pi] + 2*Pi^2*Csch[2*Pi]^2)/32",
    ),
    (
      "Sum[1/(n^2+2)^2,{n,0,Infinity}]",
      "(2 + Sqrt[2]*Pi*Coth[Sqrt[2]*Pi] + 2*Pi^2*Csch[Sqrt[2]*Pi]^2)/16",
    ),
    (
      "Sum[1/(n^2+a^2)^2,{n,1,Infinity}]",
      "(-2 + a*Pi*Coth[a*Pi] + a^2*Pi^2*Csch[a*Pi]^2)/(4*a^4)",
    ),
    (
      "Sum[1/(n^3+2),{n,1,Infinity}]",
      "-1/3*RootSum[3 + 3*#1 + 3*#1^2 + #1^3 & , PolyGamma[0, -#1]/(1 + 2*#1 + #1^2) & ]",
    ),
    (
      "Sum[(n+1)/(n^3+2),{n,1,Infinity}]",
      "-1/3*RootSum[3 + 3*#1 + 3*#1^2 + #1^3 & , (2*PolyGamma[0, -#1] + PolyGamma[0, -#1]*#1)/(1 + 2*#1 + #1^2) & ]",
    ),
    (
      "Sum[n/(n^4+1),{n,1,Infinity}]",
      "-1/4*RootSum[2 + 4*#1 + 6*#1^2 + 4*#1^3 + #1^4 & , PolyGamma[0, -#1]/(1 + 2*#1 + #1^2) & ]",
    ),
    ("Sum[1/(n^2-1/4),{n,1,Infinity}]", "2"),
    ("Sum[1/(9n^2-1),{n,1,Infinity}]", "(9 - Sqrt[3]*Pi)/18"),
    ("Sum[1/(16n^2-1),{n,1,Infinity}]", "(4 - Pi)/8"),
    (
      "Sum[1/(n^2-1/9)^2,{n,1,Infinity}]",
      "(3*(-54 + 3*Sqrt[3]*Pi + 4*Pi^2))/4",
    ),
    ("Sum[1/(n(n+1)^2),{n,1,Infinity}]", "2 - Pi^2/6"),
    (
      "Sum[1/(n(n+1)^3),{n,1,Infinity}]",
      "(18 - Pi^2 - 6*Zeta[3])/6",
    ),
    ("Sum[1/(n^2(n+2)),{n,1,Infinity}]", "(-9 + 2*Pi^2)/24"),
    ("Sum[1/(n^3(n+1)^3),{n,1,Infinity}]", "10 - Pi^2"),
    (
      "Sum[1/(n^4(n+1)),{n,1,Infinity}]",
      "(-90 + 15*Pi^2 + Pi^4 - 90*Zeta[3])/90",
    ),
    (
      "Sum[1/((n+1)^2(n+3)^2),{n,0,Infinity}]",
      "(-33 + 4*Pi^2)/48",
    ),
    ("Sum[(n^2+1)/(n^4+n^2),{n,1,Infinity}]", "Pi^2/6"),
    ("Sum[1/(n(9n^2-1)),{n,1,Infinity}]", "(3*(-1 + Log[3]))/2"),
    ("Sum[1/(n(n+1)(2n+1)),{n,1,Infinity}]", "3 - 4*Log[2]"),
    (
      "Sum[1/((n+a)^2(n+b)),{n,0,Infinity}]",
      "(PolyGamma[0, a] - PolyGamma[0, b] - a*PolyGamma[1, a] + b*PolyGamma[1, a])/(a - b)^2",
    ),
    ("Sum[1/((n+a)(n+a+1)),{n,0,Infinity}]", "a^(-1)"),
    ("Sum[1/(n+a)^3,{n,0,Infinity}]", "-1/2*PolyGamma[2, a]"),
    ("Sum[1/(n+a)^2,{n,1,Infinity}]", "PolyGamma[1, 1 + a]"),
    ("Sum[1/(a n+b)^2,{n,0,Infinity}]", "PolyGamma[1, b/a]/a^2"),
    (
      "Sum[x/((n+x)n),{n,1,Infinity}]",
      "EulerGamma + PolyGamma[0, 1 + x]",
    ),
    (
      "Sum[1/n-1/(n+x),{n,1,Infinity}]",
      "EulerGamma + PolyGamma[0, 1 + x]",
    ),
    (
      "Sum[1/(n^2-a^2),{n,1,Infinity}]",
      "(1 - a*Pi*Cot[a*Pi])/(2*a^2)",
    ),
    (
      "Sum[(-1)^n/(4n+3),{n,0,Infinity}]",
      "(Pi + 2*Log[-1 + Sqrt[2]])/(4*Sqrt[2])",
    ),
    (
      "Sum[(-1)^n/((n+a)(n+b)),{n,0,Infinity}]",
      "(-HurwitzLerchPhi[-1, 1, a] + HurwitzLerchPhi[-1, 1, b])/(a - b)",
    ),
    (
      "Sum[1/(n^2+3n+3),{n,0,Infinity}]",
      "(-3 + Sqrt[3]*Pi*Tanh[(Sqrt[3]*Pi)/2])/3",
    ),
    (
      "Sum[1/(n^4+1),{n,-Infinity,Infinity}]",
      "((-1)^(1/4)*Pi*Cot[(-1)^(1/4)*Pi] + (-1)^(3/4)*Pi*Cot[(-1)^(3/4)*Pi])/2",
    ),
    (
      "Sum[1/((n^2+1)(n^2+2)),{n,-Infinity,Infinity}]",
      "(2*Pi*Coth[Pi] - Sqrt[2]*Pi*Coth[Sqrt[2]*Pi])/2",
    ),
    ("Sum[1/(n^2-1/4),{n,-Infinity,Infinity}]", "0"),
    ("Sum[1/(3n+1)^2,{n,-Infinity,Infinity}]", "(4*Pi^2)/27"),
    ("Sum[1/(2n+1)^2,{n,-Infinity,Infinity}]", "Pi^2/4"),
    ("Sum[1/(n+a)^2,{n,-Infinity,Infinity}]", "Pi^2*Csc[a*Pi]^2"),
    (
      "Sum[1/(n^2+n+3),{n,-Infinity,Infinity}]",
      "(2*Pi*Tanh[(Sqrt[11]*Pi)/2])/Sqrt[11]",
    ),
    ("Sum[1/(3n+2)^2,{n,0,Infinity}]", "PolyGamma[1, 2/3]/9"),
    ("Sum[1/(6n+1)^2+1/(6n+5)^2,{n,0,Infinity}]", "Pi^2/9"),
    (
      "Sum[1/(n^2-n+2),{n,1,Infinity}]",
      "(Pi*Tanh[(Sqrt[7]*Pi)/2])/Sqrt[7]",
    ),
    (
      "Sum[1/((n+a)(n+a+1)(n+a+2)),{n,0,Infinity}]",
      "1/(2*a*(1 + a))",
    ),
    (
      "Sum[1/((n+a)^2(n+a+1)^2),{n,0,Infinity}]",
      "(-1 - 2*a + 2*a^2*PolyGamma[1, a])/a^2",
    ),
    ("Sum[1/(3n+1)^2,{n,1,Infinity}]", "PolyGamma[1, 4/3]/9"),
    (
      "Sum[1/(n+a)-1/(n+b),{n,-Infinity,Infinity}]",
      "Pi*Cot[a*Pi] - Pi*Cot[b*Pi]",
    ),
    (
      "Sum[1/(n^2-a^2),{n,-Infinity,Infinity}]",
      "-((Pi*Cot[a*Pi])/a)",
    ),
    (
      "Sum[1/((3n+1)(3n+2)),{n,-Infinity,Infinity}]",
      "(2*Pi)/(3*Sqrt[3])",
    ),
    ("PolyGamma[1,1]", "Pi^2/6"),
    ("PolyGamma[1,3]", "-5/4 + Pi^2/6"),
    ("PolyGamma[2,2]", "PolyGamma[2, 2]"),
    ("PolyGamma[1,1/2]", "Pi^2/2"),
    ("PolyGamma[1,3/2]", "-4 + Pi^2/2"),
    ("PolyGamma[1,1/4]", "PolyGamma[1, 1/4]"),
    ("PolyGamma[1,5/4]", "PolyGamma[1, 5/4]"),
    ("PolyGamma[1,1/3]", "PolyGamma[1, 1/3]"),
    ("PolyGamma[2,1/2]", "PolyGamma[2, 1/2]"),
    ("PolyGamma[3,1]", "Pi^4/15"),
    ("PolyGamma[0,1/3]", "PolyGamma[0, 1/3]"),
    ("PolyGamma[0,3/2]", "PolyGamma[0, 3/2]"),
    ("PolyGamma[0,1]", "-EulerGamma"),
    ("PolyGamma[0,a+1]", "PolyGamma[0, 1 + a]"),
    ("(-2)^(1/4)", "(-2)^(1/4)"),
    ("I (-2)^(1/4)", "I*(-2)^(1/4)"),
    (
      "Solve[n^2+n+1==0,n]",
      "{{n -> -(-1)^(1/3)}, {n -> (-1)^(2/3)}}",
    ),
    (
      "Solve[n^2-n+1==0,n]",
      "{{n -> (-1)^(1/3)}, {n -> -(-1)^(2/3)}}",
    ),
    ("Zeta[2,1/6]", "Zeta[2, 1/6]"),
    ("Sum[1/(2n+1)^2,{n,0,Infinity}]", "Pi^2/8"),
    ("Sum[1/(2n+1)^4,{n,0,Infinity}]", "Pi^4/96"),
    ("Sum[1/(3n+1)^2,{n,0,Infinity}]", "PolyGamma[1, 1/3]/9"),
    ("Sum[1/(4n+1)^2,{n,0,Infinity}]", "(8*Catalan + Pi^2)/16"),
    ("Sum[1/n^2,{n,3,Infinity}]", "-5/4 + Pi^2/6"),
    ("Sum[1/n^3,{n,2,Infinity}]", "-1 + Zeta[3]"),
    ("Sum[1/(n+2)^2,{n,0,Infinity}]", "-1 + Pi^2/6"),
    ("Sum[1/n^(3/2),{n,2,Infinity}]", "-1 + Zeta[3/2]"),
    ("Sum[1/(n+1)^(3/2),{n,0,Infinity}]", "Zeta[3/2]"),
    ("Sum[2/n^(5/2),{n,1,Infinity}]", "2*Zeta[5/2]"),
    ("Sum[1/n^Pi,{n,1,Infinity}]", "Zeta[Pi]"),
    ("Sum[1/n^s,{n,1,Infinity}]", "Zeta[s]"),
    (
      "Sum[(-1)^n/n^(3/2),{n,1,Infinity}]",
      "((-2 + Sqrt[2])*Zeta[3/2])/2",
    ),
    (
      "Sum[(-1)^n/Sqrt[n],{n,1,Infinity}]",
      "(-1 + Sqrt[2])*Zeta[1/2]",
    ),
    ("Sum[(-1)^n/n^2,{n,2,Infinity}]", "1 - Pi^2/12"),
    ("Sum[(-1)^n/n,{n,2,Infinity}]", "1 - Log[2]"),
    ("Sum[(-1)^n/(n+1)^2,{n,0,Infinity}]", "Pi^2/12"),
    ("Sum[(-1)^n/(2n+1),{n,1,Infinity}]", "(-4 + Pi)/4"),
    ("Sum[(-1)^n/(2n+1)^2,{n,0,Infinity}]", "Catalan"),
    ("Sum[(-1)^n/(2n+3),{n,0,Infinity}]", "1 - Pi/4"),
    ("Sum[(-1)^n (2n+1)/(n(n+1)),{n,1,Infinity}]", "-1"),
    (
      "Sum[(-1)^n/(n+a)^2,{n,0,Infinity}]",
      "(HurwitzZeta[2, a/2] - HurwitzZeta[2, (1 + a)/2])/4",
    ),
    ("CoefficientList[(-1)^n (2n+1),n]", "{(-1)^n, 2*(-1)^n}"),
    ("CoefficientList[a^n (2n+1),n]", "{a^n, 2*a^n}"),
    ("CoefficientList[2^n n,n]", "{0, 2^n}"),
    ("Sum[(-1)^n (2n+1),{n,1,m}]", "-1 + (-1)^m*(1 + m)"),
    (
      "Apart[(-1)^n (2n+1)/(n(n+1)),n]",
      "(-1)^n/n + (-1)^n/(1 + n)",
    ),
    ("Apart[2^n/(n(n+1)),n]", "2^n/n - 2^n/(1 + n)"),
    (
      "Apart[2^n (n-1)/(n(n+1)),n]",
      "-(2^n/n) + 2^(1 + n)/(1 + n)",
    ),
    ("Apart[x^n/(n(n+1)),n]", "x^n/n - x^n/(1 + n)"),
    ("Apart[Sin[n]/(n(n+1)),n]", "Sin[n]/n - Sin[n]/(1 + n)"),
    (
      "Apart[Sin[n] n/((n+1)(n+2)),n]",
      "-(Sin[n]/(1 + n)) + (2*Sin[n])/(2 + n)",
    ),
    ("Apart[E^n/(n^2-1),n]", "E^n/(2*(-1 + n)) - E^n/(2*(1 + n))"),
    ("Apart[E^x/(x(x+1)),x]", "E^x/x - E^x/(1 + x)"),
    ("Apart[Log[x]/(x(x+1)),x]", "Log[x]/x - Log[x]/(1 + x)"),
    ("Apart[Sqrt[x]/(x(x+1)),x]", "1/Sqrt[x] - Sqrt[x]/(1 + x)"),
    (
      "Apart[Sqrt[x]/((x+2)(x+1)),x]",
      "Sqrt[x]/(1 + x) - Sqrt[x]/(2 + x)",
    ),
    ("Apart[f[x]/(x(x+1)),x]", "f[x]/x - f[x]/(1 + x)"),
    ("Apart[1/(Sin[x](x+1)x),x]", "Csc[x]/x - Csc[x]/(1 + x)"),
    ("Apart[n!/(n(n+1)),n]", "n!/n - n!/(1 + n)"),
    ("Apart[(-1)^n/(n^2-1)]", "(-1)^n/((-1 + n)*(1 + n))"),
    (
      "Apart[(-1)^n (2n+1)/(n(n+1))]",
      "((-1)^n*(1 + 2*n))/(n*(1 + n))",
    ),
    ("Apart[E^x/(x(x+1))]", "E^x/(x*(1 + x))"),
    (
      "Apart[a^2/((a-b)(a+b)) Sin[a],a]",
      "Sin[a] + (b*Sin[a])/(2*(a - b)) - (b*Sin[a])/(2*(a + b))",
    ),
    (
      "Apart[2^x x^2/(x^2-1),x]",
      "2^x + 2^(-1 + x)/(-1 + x) - 2^(-1 + x)/(1 + x)",
    ),
    ("HurwitzLerchPhi[-1,1,a]", "HurwitzLerchPhi[-1, 1, a]"),
    (
      "HurwitzLerchPhi[-1,2,a]",
      "HurwitzZeta[2, a/2]/4 - HurwitzZeta[2, (1 + a)/2]/4",
    ),
    ("HurwitzLerchPhi[1,1,a]", "HurwitzLerchPhi[1, 1, a]"),
    ("HurwitzLerchPhi[1,2,a]", "HurwitzZeta[2, a]"),
    ("HurwitzLerchPhi[1,s,a]", "HurwitzLerchPhi[1, s, a]"),
    (
      "HurwitzLerchPhi[-1,s,a]",
      "HurwitzZeta[s, a/2]/2^s - HurwitzZeta[s, (1 + a)/2]/2^s",
    ),
    ("HurwitzLerchPhi[-1,1,1]", "Log[2]"),
    ("HurwitzLerchPhi[-1,1,2]", "1 - Log[2]"),
    ("HurwitzLerchPhi[-1,2,1]", "Pi^2/12"),
    ("HurwitzLerchPhi[-1,2,1/2]", "4*Catalan"),
    ("HurwitzLerchPhi[-1,1,1/2]", "Pi/2"),
    ("HurwitzLerchPhi[z,1,a]", "HurwitzLerchPhi[z, 1, a]"),
    ("HurwitzLerchPhi[z,s,1]", "PolyLog[s, z]/z"),
    ("HurwitzLerchPhi[z,0,a]", "(1 - z)^(-1)"),
    ("HurwitzLerchPhi[0,s,a]", "a^(-s)"),
    (
      "HurwitzLerchPhi[z,-1,a]",
      "a + ((1 + a)*z - a*z^2)/(1 - z)^2",
    ),
    ("HurwitzLerchPhi[1/2,1,1]", "2*Log[2]"),
    ("HurwitzLerchPhi[-1,1,0.5]", "1.5707963267948966"),
    ("HurwitzLerchPhi[-1,1,1/3]", "(Sqrt[3]*Pi + 3*Log[2])/3"),
    ("LerchPhi[-1,1,a]", "LerchPhi[-1, 1, a]"),
    ("LerchPhi[1,1,a]", "LerchPhi[1, 1, a]"),
    ("LerchPhi[-1,1,1/2]", "Pi/2"),
    ("LerchPhi[-1,2,1/2]", "4*Catalan"),
    ("HurwitzLerchPhi[-1,0,a]", "1/2"),
    (
      "HurwitzLerchPhi[-1,-1,a]",
      "2*HurwitzZeta[-1, a/2] - 2*HurwitzZeta[-1, (1 + a)/2]",
    ),
    (
      "HurwitzLerchPhi[-1,3,a]",
      "HurwitzZeta[3, a/2]/8 - HurwitzZeta[3, (1 + a)/2]/8",
    ),
    ("Sum[1/(n^2+1),{n,0,Infinity}]", "(1 + Pi*Coth[Pi])/2"),
    (
      "Sum[1/(n^2+n+1),{n,0,Infinity}]",
      "((-I)*(PolyGamma[0, (-1)^(1/3)] - PolyGamma[0, -(-1)^(2/3)]))/Sqrt[3]",
    ),
    ("Sum[1/(n(n+1)(n+2)),{n,1,Infinity}]", "1/4"),
    ("Sum[(-1)^n/(2n+1),{n,0,Infinity}]", "Pi/4"),
    (
      "Sum[(-1)^n/(3n+1),{n,0,Infinity}]",
      "Pi/(3*Sqrt[3]) + Log[2]/3",
    ),
    ("Sum[x^n/n,{n,1,Infinity}]", "-Log[1 - x]"),
    ("Sum[n^2 x^n,{n,0,Infinity}]", "-((x*(1 + x))/(-1 + x)^3)"),
    ("Sum[Binomial[n,k]^2,{k,0,n}]", "Binomial[2*n, n]"),
    ("Sum[k Binomial[n,k],{k,0,n}]", "2^(-1 + n)*n"),
    ("Sum[1/n^2,{n,1,m}]", "HarmonicNumber[m, 2]"),
    ("Sum[1/(4n^2-1),{n,1,Infinity}]", "1/2"),
    (
      "Sum[Cos[n x]/n^2,{n,1,Infinity}]",
      "(PolyLog[2, E^((-I)*x)] + PolyLog[2, E^(I*x)])/2",
    ),
    ("Sum[1/(n^4+4),{n,1,Infinity}]", "(-1 + Pi*Coth[Pi])/8"),
    ("Sum[(-1)^n/n^3,{n,1,Infinity}]", "(-3*Zeta[3])/4"),
    ("Sum[2^n/n!,{n,0,Infinity}]", "E^2"),
    ("Sum[n/2^n,{n,1,Infinity}]", "2"),
    ("Product[1-1/n^2,{n,2,Infinity}]", "1/2"),
  ]);
}

#[test]
fn infinite_sums_and_associations_2() {
  check(&[
    ("Product[1+1/n^2,{n,1,Infinity}]", "Sinh[Pi]/Pi"),
    ("Product[(n^2-1)/(n^2+1),{n,2,Infinity}]", "Pi*Csch[Pi]"),
    ("Product[k,{k,1,n}]", "n!"),
    ("Product[2k-1,{k,1,n}]", "(2^n*Gamma[1/2 + n])/Sqrt[Pi]"),
    ("Product[1-x^k,{k,1,3}]", "(1 - x)*(1 - x^2)*(1 - x^3)"),
    ("Limit[(1+1/n)^n,n->Infinity]", "E"),
    ("Limit[(Sin[x]-x)/x^3,x->0]", "-1/6"),
    ("Limit[x Log[x],x->0]", "0"),
    ("Limit[x^x,x->0]", "1"),
    ("Limit[(a^x-1)/x,x->0]", "Log[a]"),
    ("Limit[Abs[x]/x,x->0]", "Indeterminate"),
    ("Limit[Abs[x]/x,x->0,Direction->\"FromBelow\"]", "-1"),
    ("Limit[n!^(1/n)/n,n->Infinity]", "E^(-1)"),
    ("Limit[Sin[1/x],x->0]", "Indeterminate"),
    ("Limit[(x^n-1)/(x-1),x->1]", "n"),
    ("Limit[Gamma[x] x,x->0]", "1"),
    ("Limit[Sqrt[x^2+x]-x,x->Infinity]", "1/2"),
    ("Limit[ArcTan[x],x->-Infinity]", "-1/2*Pi"),
    ("Limit[Tan[x],x->Pi/2]", "Indeterminate"),
    (
      "Series[Exp[Sin[x]],{x,0,5}]",
      "SeriesData[x, 0, {1, 1, 1/2, 0, -1/8, -1/15}, 0, 6, 1]",
    ),
    (
      "Series[Log[Cos[x]],{x,0,6}]",
      "SeriesData[x, 0, {-1/2, 0, -1/12, 0, -1/45}, 2, 7, 1]",
    ),
    (
      "Series[1/Sin[x],{x,0,4}]",
      "SeriesData[x, 0, {1, 0, 1/6, 0, 7/360}, -1, 5, 1]",
    ),
    (
      "Series[Sqrt[1+x],{x,0,4}]",
      "SeriesData[x, 0, {1, 1/2, -1/8, 1/16, -5/128}, 0, 5, 1]",
    ),
    (
      "Series[Gamma[x],{x,0,1}]",
      "SeriesData[x, 0, {1, -EulerGamma, (6*EulerGamma^2 + Pi^2)/12}, -1, 2, 1]",
    ),
    (
      "Series[x^x,{x,0,2}]",
      "SeriesData[x, 0, {1, Log[x], Log[x]^2/2}, 0, 3, 1]",
    ),
    (
      "Series[ArcTan[x],{x,Infinity,4}]",
      "SeriesData[x, Infinity, {Pi/2, -1, 0, 1/3}, 0, 5, 1]",
    ),
    (
      "Series[(1+1/x)^x,{x,Infinity,2}]",
      "SeriesData[x, Infinity, {E, -1/2*E, (11*E)/24}, 0, 3, 1]",
    ),
    (
      "Series[BesselJ[0,x],{x,0,4}]",
      "SeriesData[x, 0, {1, 0, -1/4, 0, 1/64}, 0, 5, 1]",
    ),
    (
      "Series[Tan[x],{x,Pi/2,2}]",
      "SeriesData[x, Pi/2, {-1, 0, 1/3}, -1, 3, 1]",
    ),
    ("Mean[NormalDistribution[m,s]]", "m"),
    ("Variance[GammaDistribution[a,b]]", "a*b^2"),
    (
      "CDF[ExponentialDistribution[l],x]",
      "Piecewise[{{1 - E^(-(l*x)), x >= 0}}, 0]",
    ),
    (
      "Quantile[NormalDistribution[],3/4]",
      "Sqrt[2]*InverseErfc[1/2]",
    ),
    (
      "PDF[BinomialDistribution[n,p],k]",
      "Piecewise[{{(1 - p)^(-k + n)*p^k*Binomial[n, k], 0 <= k <= n}}, 0]",
    ),
    ("Skewness[PoissonDistribution[l]]", "1/Sqrt[l]"),
    ("Kurtosis[UniformDistribution[{0,1}]]", "9/5"),
    ("Moment[NormalDistribution[],4]", "3"),
    (
      "CharacteristicFunction[NormalDistribution[m,s],t]",
      "E^(I*m*t - (s^2*t^2)/2)",
    ),
    (
      "MomentGeneratingFunction[ExponentialDistribution[l],t]",
      "l/(l - t)",
    ),
    (
      "Expectation[x^2,Distributed[x,PoissonDistribution[l]]]",
      "l + l^2",
    ),
    (
      "Probability[x>1,Distributed[x,ExponentialDistribution[2]]]",
      "E^(-2)",
    ),
    (
      "Probability[x^2<1,Distributed[x,NormalDistribution[]]]",
      "(Erfc[-(1/Sqrt[2])] - Erfc[1/Sqrt[2]])/2",
    ),
    ("Median[WeibullDistribution[a,b]]", "b*Log[2]^a^(-1)"),
    ("Correlation[{1,2,3,4},{2,4,5,9}]", "11/Sqrt[130]"),
    ("Covariance[{{1,2},{3,4},{5,7}}]", "{{4, 5}, {5, 19/3}}"),
    ("Quantile[{1,2,3,4,5},{1/4,1/2}]", "{2, 3}"),
    ("Quartiles[{1,2,3,4,5,6,7}]", "{9/4, 4, 23/4}"),
    ("InterquartileRange[{1,3,4,8,9}]", "23/4"),
    ("MeanDeviation[{1,2,3,10}]", "3"),
    ("MedianDeviation[{1,2,3,10}]", "1"),
    ("TrimmedMean[{1,2,3,4,100},1/5]", "3"),
    ("WinsorizedMean[{1,2,3,4,100},1/5]", "3"),
    ("GeometricMean[{a,b,c}]", "(a*b*c)^(1/3)"),
    ("HarmonicMean[{1,2,3}]", "18/11"),
    ("RootMeanSquare[{1,2,3}]", "Sqrt[14/3]"),
    ("CentralMoment[{1,2,3,4},3]", "0"),
    (
      "Standardize[{1,2,3,4}]",
      "{(-3*Sqrt[3/5])/2, -1/2*Sqrt[3/5], Sqrt[3/5]/2, (3*Sqrt[3/5])/2}",
    ),
    ("Commonest[{a,b,b,c,c}]", "{b, c}"),
    ("Tally[{a,b,a,c,b}]", "{{a, 2}, {b, 2}, {c, 1}}"),
    ("BinCounts[{1,2,2.5,3,7},{0,8,2}]", "{1, 3, 0, 1}"),
    ("HistogramList[{1,2,2,3,5,8}]", "{{0, 5, 10}, {4, 2}}"),
    (
      "MovingAverage[{a,b,c,d},2]",
      "{(a + b)/2, (b + c)/2, (c + d)/2}",
    ),
    (
      "ExponentialMovingAverage[{1,2,3,4},1/2]",
      "{1, 3/2, 9/4, 25/8}",
    ),
    ("Accumulate[{a,b,c}]", "{a, a + b, a + b + c}"),
    ("Differences[{1,4,9,16},2]", "{2, 2}"),
    ("CDF[BinomialDistribution[5,1/2],2]", "1/2"),
    (
      "Mean[ProductDistribution[NormalDistribution[1,1],ExponentialDistribution[2]]]",
      "{1, 1/2}",
    ),
    (
      "PDF[MixtureDistribution[{1,2},{NormalDistribution[],NormalDistribution[1,2]}],x]",
      "1/(3*E^((-1 + x)^2/8)*Sqrt[2*Pi]) + 1/(3*E^(x^2/2)*Sqrt[2*Pi])",
    ),
    ("Entropy[{a,b,b,c}]", "-1/2*Log[2] + Log[4]"),
    ("Entropy[2,{1,1,2,3}]", "3/2"),
    (
      "SurvivalFunction[WeibullDistribution[a,b],x]",
      "Piecewise[{{E^(-(x/b)^a), x > 0}}, 1]",
    ),
    (
      "HazardFunction[ExponentialDistribution[l],x]",
      "Piecewise[{{l, x >= 0}}, 0]",
    ),
    ("KeySelect[<|1->a,2->b|>,EvenQ]", "<|2 -> b|>"),
    (
      "GroupBy[{1,2,3,4,5},OddQ]",
      "<|True -> {1, 3, 5}, False -> {2, 4}|>",
    ),
    (
      "GroupBy[{{a,1},{b,2},{a,3}},First->Last,Total]",
      "<|a -> 4, b -> 2|>",
    ),
    (
      "GroupBy[{{a,x,1},{a,y,2},{b,x,3}},{First,#[[2]]&}]",
      "<|a -> <|x -> {{a, x, 1}}, y -> {{a, y, 2}}|>, b -> <|x -> {{b, x, 3}}|>|>",
    ),
    ("CountsBy[{1,2,3,4},EvenQ]", "<|False -> 2, True -> 2|>"),
    ("AssociationMap[f,{a,b}]", "<|a -> f[a], b -> f[b]|>"),
    ("AssociationThread[{a,b},{1,2}]", "<|a -> 1, b -> 2|>"),
    ("SortBy[<|a->3,b->1|>,Identity]", "<|b -> 1, a -> 3|>"),
    ("Sort[<|a->3,b->1|>]", "<|b -> 1, a -> 3|>"),
    ("KeySort[<|c->3,b->1|>]", "<|b -> 1, c -> 3|>"),
    ("KeySortBy[<|2->a,-3->b|>,Abs]", "<|2 -> a, -3 -> b|>"),
    (
      "Transpose[<|a-><|x->1|>,b-><|x->2|>|>]",
      "<|x -> <|a -> 1, b -> 2|>|>",
    ),
    ("PositionIndex[{a,b,a}]", "<|a -> {1, 3}, b -> {2}|>"),
    ("Query[All,\"a\"][{<|\"a\"->1|>,<|\"a\"->2|>}]", "{1, 2}"),
    ("Query[Total,\"a\"][{<|\"a\"->1|>,<|\"a\"->2|>}]", "3"),
    ("MinimalBy[<|a->3,b->1|>,Identity]", "<|b -> 1|>"),
    ("Normal[<|a-><|b->1|>|>]", "{a -> <|b -> 1|>}"),
  ]);
}

#[test]
fn messages_for_sums_and_associations() {
  check_messages(&[(
    "Sum[1/n,{n,1,Infinity}]",
    "Sum::div: Sum does not converge.",
  )]);
}

#[test]
fn power_series_and_normal_forms() {
  check(&[
    (
      "Sum[(-1)^(n+1)/(n Binomial[2n,n]),{n,1,Infinity}]",
      "(2*ArcSinh[1/2])/Sqrt[5]",
    ),
    ("Sum[(-1)^n (Zeta[n]-1),{n,2,Infinity}]", "1/2"),
    (
      "Sum[(-1)^n (x/2)^(2n)/n!^2,{n,0,Infinity}]",
      "BesselJ[0, x]",
    ),
    (
      "Sum[(-1)^n (x/2)^(2n+1)/(n!(n+1)!),{n,0,Infinity}]",
      "BesselJ[1, x]",
    ),
    ("Sum[(-1)^n Binomial[a,n] x^n,{n,0,Infinity}]", "(1 - x)^a"),
    (
      "Sum[(-1)^n Cos[n x]/n!,{n,0,Infinity}]",
      "Cos[Sin[x]]/E^Cos[x]",
    ),
    (
      "Sum[(-1)^n Cos[n]/2^n,{n,0,Infinity}]",
      "(2*(2 + Cos[1]))/(5 + 4*Cos[1])",
    ),
    ("Sum[(-1)^n Fibonacci[n]/2^n,{n,0,Infinity}]", "-2/5"),
    (
      "Sum[(-1)^n HarmonicNumber[n]/2^n,{n,1,Infinity}]",
      "(-2*Log[3/2])/3",
    ),
    (
      "Sum[(-1)^n HarmonicNumber[n]/n,{n,1,Infinity}]",
      "-1/12*Pi^2 + Log[2]^2/2",
    ),
    (
      "Sum[(-1)^n n!/(2n)!,{n,0,Infinity}]",
      "(2*E^(1/4) - Sqrt[Pi]*Erfi[1/2])/(2*E^(1/4))",
    ),
    (
      "Sum[(-1)^n n!/(2n+1)!,{n,0,Infinity}]",
      "(Sqrt[Pi]*Erfi[1/2])/E^(1/4)",
    ),
    ("Sum[(-1)^n x^(2n)/(2n+1),{n,0,Infinity}]", "ArcTan[x]/x"),
    ("Sum[(-1)^n x^(2n+1)/(2n+1),{n,0,Infinity}]", "ArcTan[x]"),
    (
      "Sum[(-1)^n x^(2n+1)/(2n+1),{n,1,Infinity}]",
      "-x + ArcTan[x]",
    ),
    (
      "Sum[(-1)^n x^(2n+1)/(n!(2n+1)),{n,0,Infinity}]",
      "(Sqrt[Pi]*Erf[x])/2",
    ),
    (
      "Sum[(-1)^n x^n/(n!(n+1)!),{n,0,Infinity}]",
      "BesselJ[1, 2*Sqrt[x]]/Sqrt[x]",
    ),
    (
      "Sum[(-1)^n/(2^n (2n+1)),{n,0,Infinity}]",
      "Sqrt[2]*ArcTan[1/Sqrt[2]]",
    ),
    ("Sum[(-1)^n/(3^n (2n+1)),{n,0,Infinity}]", "Pi/(2*Sqrt[3])"),
    (
      "Sum[(-1)^n/(3n)!,{n,0,Infinity}]",
      "(1 + 2*E^(3/2)*Cos[Sqrt[3]/2])/(3*E)",
    ),
    ("Sum[(-1)^n/(4^n (2n+1)),{n,0,Infinity}]", "2*ArcTan[1/2]"),
    (
      "Sum[(-1)^n/(4n)!,{n,0,Infinity}]",
      "Cos[1/Sqrt[2]]*Cosh[1/Sqrt[2]]",
    ),
    (
      "Sum[(-1)^n/(n n!),{n,1,Infinity}]",
      "-EulerGamma + ExpIntegralEi[-1]",
    ),
    (
      "Sum[(-1)^n/(n!(2n+1)),{n,0,Infinity}]",
      "(Sqrt[Pi]*Erf[1])/2",
    ),
    ("Sum[(-1)^n/(n!(n+1)!),{n,0,Infinity}]", "BesselJ[1, 2]"),
    ("Sum[(-1)^n/(n!(n+1)),{n,0,Infinity}]", "(-1 + E)/E"),
    ("Sum[(-1)^n/n!^2,{n,0,Infinity}]", "BesselJ[0, 2]"),
    ("Sum[(1/2)^(2n+1)/(2n+1),{n,0,Infinity}]", "ArcTanh[1/2]"),
    ("Sum[(2n)!/(n!^2 8^n),{n,0,Infinity}]", "Sqrt[2]"),
    ("Sum[(2n)!/n!^2 x^n,{n,0,Infinity}]", "1/Sqrt[1 - 4*x]"),
    ("Sum[(2n-1)!!/(2n)!! x^n,{n,0,Infinity}]", "1/Sqrt[1 - x]"),
    ("Sum[(2n-1)!!/(2n)!!/2^n,{n,0,Infinity}]", "Sqrt[2]"),
    ("Sum[(Zeta[2n]-1)/n,{n,1,Infinity}]", "Log[2]"),
    ("Sum[(x/2)^(2n)/n!^2,{n,0,Infinity}]", "BesselI[0, x]"),
    ("Sum[1/(2^n n),{n,1,Infinity}]", "Log[2]"),
    ("Sum[1/(2n)!!,{n,0,Infinity}]", "Sqrt[E]"),
    ("Sum[1/(2n)!!,{n,1,Infinity}]", "-1 + Sqrt[E]"),
    (
      "Sum[1/(2n+1)!!,{n,0,Infinity}]",
      "Sqrt[(E*Pi)/2]*Erf[1/Sqrt[2]]",
    ),
    (
      "Sum[1/(2n-1)!!,{n,1,Infinity}]",
      "Sqrt[(E*Pi)/2]*Erf[1/Sqrt[2]]",
    ),
    ("Sum[1/(3^n n^2),{n,1,Infinity}]", "PolyLog[2, 1/3]"),
    (
      "Sum[1/(3n)!,{n,0,Infinity}]",
      "(E^(3/2) + 2*Cos[Sqrt[3]/2])/(3*Sqrt[E])",
    ),
    (
      "Sum[1/(3n)!,{n,1,Infinity}]",
      "(-3*Sqrt[E] + E^(3/2) + 2*Cos[Sqrt[3]/2])/(3*Sqrt[E])",
    ),
    ("Sum[1/(4^n (2n+1)),{n,0,Infinity}]", "2*ArcTanh[1/2]"),
    ("Sum[1/(4n)!,{n,0,Infinity}]", "(Cos[1] + Cosh[1])/2"),
    ("Sum[1/(4n+1)!,{n,0,Infinity}]", "(Sin[1] + Sinh[1])/2"),
    ("Sum[1/(4n+2)!,{n,0,Infinity}]", "(-Cos[1] + Cosh[1])/2"),
    ("Sum[1/(4n+3)!,{n,0,Infinity}]", "(-Sin[1] + Sinh[1])/2"),
    (
      "Sum[1/(5n)!,{n,0,Infinity}]",
      "HypergeometricPFQ[{}, {1/5, 2/5, 3/5, 4/5}, 1/3125]",
    ),
    (
      "Sum[1/(Sqrt[n](n+1)),{n,1,Infinity}]",
      "Sum[1/(Sqrt[n]*(1 + n)), {n, 1, Infinity}]",
    ),
    (
      "Sum[1/(n (n+1)!),{n,1,Infinity}]",
      "2 - E - EulerGamma + ExpIntegralEi[1]",
    ),
    ("Sum[1/(n Binomial[2n,n]),{n,1,Infinity}]", "Pi/(3*Sqrt[3])"),
    (
      "Sum[1/(n n!),{n,1,Infinity}]",
      "-EulerGamma + ExpIntegralEi[1]",
    ),
    ("Sum[1/(n!(2n+1)),{n,0,Infinity}]", "(Sqrt[Pi]*Erfi[1])/2"),
    ("Sum[1/(n!(n+1)!),{n,0,Infinity}]", "BesselI[1, 2]"),
    ("Sum[1/(n!(n+1)),{n,0,Infinity}]", "-1 + E"),
    ("Sum[1/(n!(n+2)!),{n,0,Infinity}]", "BesselI[2, 2]"),
    ("Sum[1/(n!(n+2)),{n,0,Infinity}]", "1"),
    ("Sum[1/(n!(n+3)),{n,0,Infinity}]", "-2 + E"),
    ("Sum[1/(n!(n+a)),{n,0,Infinity}]", "Gamma[a, 0, -1]/(-1)^a"),
    ("Sum[1/(n!(n+k)!),{n,0,Infinity}]", "BesselI[k, 2]"),
    ("Sum[1/(n+2)!,{n,0,Infinity}]", "-2 + E"),
    ("Sum[1/(n^2 Binomial[2n,n]),{n,1,Infinity}]", "Pi^2/18"),
    (
      "Sum[1/Binomial[2n,n],{n,0,Infinity}]",
      "(2*(18 + Sqrt[3]*Pi))/27",
    ),
    (
      "Sum[1/Binomial[2n,n],{n,1,Infinity}]",
      "(9 + 2*Sqrt[3]*Pi)/27",
    ),
    ("Sum[1/Binomial[n+2,2],{n,0,Infinity}]", "2"),
    (
      "Sum[1/Binomial[n+k,k],{n,0,Infinity}]",
      "(Gamma[-1 + k]*Gamma[1 + k])/Gamma[k]^2",
    ),
    ("Sum[1/Binomial[n,2],{n,2,Infinity}]", "2"),
    ("Sum[1/Binomial[n,3],{n,3,Infinity}]", "3/2"),
    ("Sum[1/Sqrt[n+1]-1/Sqrt[n+2],{n,1,Infinity}]", "1/Sqrt[2]"),
    ("Sum[1/Sqrt[n]-1/Sqrt[n+1],{n,1,Infinity}]", "1"),
    ("Sum[1/n!^2,{n,0,Infinity}]", "BesselI[0, 2]"),
    (
      "Sum[1/n!^3,{n,0,Infinity}]",
      "HypergeometricPFQ[{}, {1, 1}, 1]",
    ),
    ("Sum[1/n-1/(n+1),{n,1,Infinity}]", "1"),
    ("Sum[2^(-n)-2^(-n-1),{n,0,Infinity}]", "1"),
    (
      "Sum[2^PrimeNu[n]/n^2,{n,1,Infinity}]",
      "Sum[2^PrimeNu[n]/n^2, {n, 1, Infinity}]",
    ),
    ("Sum[2^n n!^2/(2n+1)!,{n,0,Infinity}]", "Pi/2"),
    ("Sum[2^n/(n Binomial[2n,n]),{n,1,Infinity}]", "Pi/2"),
    ("Sum[2^n/(n^2 Binomial[2n,n]),{n,1,Infinity}]", "Pi^2/8"),
    ("Sum[2^n/Binomial[2n,n],{n,0,Infinity}]", "(4 + Pi)/2"),
    ("Sum[2^n/n!^2,{n,0,Infinity}]", "BesselI[0, 2*Sqrt[2]]"),
    (
      "Sum[3^n/Binomial[2n,n],{n,0,Infinity}]",
      "(4*(3 + Sqrt[3]*Pi))/3",
    ),
    ("Sum[Abs[MoebiusMu[n]]/n^2,{n,1,Infinity}]", "15/Pi^2"),
    ("Sum[ArcTan[1/(2n^2)],{n,1,Infinity}]", "Pi/4"),
    ("Sum[ArcTan[1/(n^2+n+1)],{n,0,Infinity}]", "Pi/2"),
    ("Sum[ArcTan[1/(n^2+n+1)],{n,1,Infinity}]", "Pi/4"),
    ("Sum[ArcTan[2/n^2],{n,1,Infinity}]", "(3*Pi)/4"),
    ("Sum[ArcTan[n+1]-ArcTan[n],{n,0,Infinity}]", "Pi/2"),
    ("Sum[BernoulliB[n] x^n/n!,{n,0,Infinity}]", "x/(-1 + E^x)"),
    ("Sum[Binomial[-1/2,n] x^n,{n,0,Infinity}]", "1/Sqrt[1 + x]"),
    ("Sum[Binomial[1/2,n] x^n,{n,0,Infinity}]", "Sqrt[1 + x]"),
    ("Sum[Binomial[1/2,n],{n,0,Infinity}]", "Sqrt[2]"),
    ("Sum[Binomial[1/2,n]/2^n,{n,0,Infinity}]", "Sqrt[3/2]"),
    ("Sum[Binomial[1/3,n] x^n,{n,0,Infinity}]", "(1 + x)^(1/3)"),
    (
      "Sum[Binomial[2n,n] n x^n,{n,0,Infinity}]",
      "(2*x)/(1 - 4*x)^(3/2)",
    ),
    (
      "Sum[Binomial[2n,n] n^2 x^n,{n,0,Infinity}]",
      "(2*x*(1 + 2*x))/(1 - 4*x)^(5/2)",
    ),
    (
      "Sum[Binomial[2n,n] x^(2n),{n,0,Infinity}]",
      "1/Sqrt[1 - 4*x^2]",
    ),
    (
      "Sum[Binomial[2n,n] x^(2n+1)/(4^n (2n+1)),{n,0,Infinity}]",
      "ArcSin[x]",
    ),
    ("Sum[Binomial[2n,n] x^n,{n,0,Infinity}]", "1/Sqrt[1 - 4*x]"),
    (
      "Sum[Binomial[2n,n] x^n,{n,1,Infinity}]",
      "(1 - Sqrt[1 - 4*x])/Sqrt[1 - 4*x]",
    ),
    (
      "Sum[Binomial[2n,n] x^n/(2n+1),{n,0,Infinity}]",
      "ArcSin[2*Sqrt[x]]/(2*Sqrt[x])",
    ),
    (
      "Sum[Binomial[2n,n] x^n/(n+1),{n,0,Infinity}]",
      "(1 - Sqrt[1 - 4*x])/(2*x)",
    ),
    ("Sum[Binomial[2n,n]/(4^n (2n+1)),{n,0,Infinity}]", "Pi/2"),
    ("Sum[Binomial[2n,n]/5^n,{n,0,Infinity}]", "Sqrt[5]"),
    ("Sum[Binomial[2n,n]/8^n,{n,0,Infinity}]", "Sqrt[2]"),
    (
      "Sum[Binomial[2n,n]^2/16^n x^n,{n,0,Infinity}]",
      "(2*EllipticK[x])/Pi",
    ),
    ("Sum[Binomial[a,n] x^n,{n,0,Infinity}]", "(1 + x)^a"),
    ("Sum[Binomial[a,n],{n,0,Infinity}]", "2^a"),
    ("Sum[Binomial[n+2,2] x^n,{n,0,Infinity}]", "-(-1 + x)^(-3)"),
    ("Sum[Binomial[n+3,3] x^n,{n,0,Infinity}]", "(-1 + x)^(-4)"),
    ("Sum[Binomial[n+3,3]/2^n,{n,0,Infinity}]", "16"),
    ("Sum[Binomial[n+k,k]/2^n,{n,0,Infinity}]", "2^(1 + k)"),
    ("Sum[Binomial[n+k-1,n] x^n,{n,0,Infinity}]", "(1 - x)^(-k)"),
    (
      "Sum[Binomial[n,k] x^n,{n,0,Infinity}]",
      "Binomial[0, k]*Hypergeometric2F1[1, 1, 1 - k, x]",
    ),
    (
      "Sum[CatalanNumber[n] x^n,{n,0,Infinity}]",
      "2/(1 + Sqrt[1 - 4*x])",
    ),
    ("Sum[CatalanNumber[n]/4^n,{n,0,Infinity}]", "2"),
    (
      "Sum[CatalanNumber[n]/5^n,{n,0,Infinity}]",
      "(5 - Sqrt[5])/2",
    ),
    (
      "Sum[ChebyshevT[n,y] x^n,{n,0,Infinity}]",
      "(1 - x*y)/(1 + x^2 - 2*x*y)",
    ),
    ("Sum[Cos[n Pi/2]/n!,{n,0,Infinity}]", "Cos[1]"),
    ("Sum[Cos[n Pi/3]/2^n,{n,0,Infinity}]", "1"),
    ("Sum[Cos[n Pi]/n!,{n,0,Infinity}]", "E^(-1)"),
    (
      "Sum[Cos[n x] r^n,{n,0,Infinity}]",
      "(-2*E^(I*x) + r + E^((2*I)*x)*r)/(2*(E^(I*x) - r)*(-1 + E^(I*x)*r))",
    ),
    (
      "Sum[Cos[n x] r^n/n,{n,1,Infinity}]",
      "(-Log[(E^(I*x) - r)/E^(I*x)] - Log[1 - E^(I*x)*r])/2",
    ),
    (
      "Sum[Cos[n x]/2^n,{n,0,Infinity}]",
      "(1 - 4*E^(I*x) + E^((2*I)*x))/((-2 + E^(I*x))*(-1 + 2*E^(I*x)))",
    ),
    ("Sum[Cos[n x]/n!,{n,0,Infinity}]", "E^Cos[x]*Cos[Sin[x]]"),
    (
      "Sum[Cos[n] x^n,{n,0,Infinity}]",
      "(-2*E^I + x + E^(2*I)*x)/(2*(E^I - x)*(-1 + E^I*x))",
    ),
    (
      "Sum[Cos[n]/n^2,{n,1,Infinity}]",
      "(PolyLog[2, E^(-I)] + PolyLog[2, E^I])/2",
    ),
    ("Sum[DivisorSigma[0,n]/n^2,{n,1,Infinity}]", "Pi^4/36"),
    ("Sum[DivisorSigma[0,n]/n^s,{n,1,Infinity}]", "Zeta[s]^2"),
    ("Sum[DivisorSigma[0,n]^2/n^2,{n,1,Infinity}]", "(5*Pi^4)/72"),
    (
      "Sum[DivisorSigma[1,n]/n^2,{n,1,Infinity}]",
      "Sum[DivisorSigma[1, n]/n^2, {n, 1, Infinity}]",
    ),
    (
      "Sum[DivisorSigma[1,n]/n^4,{n,1,Infinity}]",
      "(Pi^4*Zeta[3])/90",
    ),
    ("Sum[DivisorSigma[2,n]/n^4,{n,1,Infinity}]", "Pi^6/540"),
    (
      "Sum[DivisorSigma[k,n]/n^s,{n,1,Infinity}]",
      "Zeta[s]*Zeta[-k + s]",
    ),
    ("Sum[E^(-n x),{n,1,Infinity}]", "(-1 + E^x)^(-1)"),
    ("Sum[E^(1/n)-E^(1/(n+1)),{n,1,Infinity}]", "-1 + E"),
    (
      "Sum[EulerPhi[n]/n^2,{n,1,Infinity}]",
      "Sum[EulerPhi[n]/n^2, {n, 1, Infinity}]",
    ),
    ("Sum[EulerPhi[n]/n^3,{n,1,Infinity}]", "Pi^2/(6*Zeta[3])"),
    (
      "Sum[EulerPhi[n]/n^s,{n,1,Infinity}]",
      "Zeta[-1 + s]/Zeta[s]",
    ),
    ("Sum[Fibonacci[2n]/3^n,{n,0,Infinity}]", "3"),
    (
      "Sum[Fibonacci[n] x^n,{n,0,Infinity}]",
      "-(x/(-1 + x + x^2))",
    ),
    (
      "Sum[Fibonacci[n] x^n,{n,1,Infinity}]",
      "-(x/(-1 + x + x^2))",
    ),
    ("Sum[Fibonacci[n]/10^n,{n,1,Infinity}]", "10/89"),
    ("Sum[Fibonacci[n]/2^n,{n,0,Infinity}]", "2"),
    ("Sum[Fibonacci[n]/3^n,{n,2,Infinity}]", "4/15"),
    (
      "Sum[HarmonicNumber[n,2] x^n,{n,1,Infinity}]",
      "PolyLog[2, x]/(1 - x)",
    ),
    (
      "Sum[HarmonicNumber[n,2]/2^n,{n,1,Infinity}]",
      "2*(Pi^2/12 - Log[2]^2/2)",
    ),
    (
      "Sum[HarmonicNumber[n] x^n,{n,0,Infinity}]",
      "Log[1 - x]/(-1 + x)",
    ),
    (
      "Sum[HarmonicNumber[n] x^n,{n,1,Infinity}]",
      "Log[1 - x]/(-1 + x)",
    ),
    (
      "Sum[HarmonicNumber[n] x^n/n,{n,1,Infinity}]",
      "Log[1 - x]^2/2 + PolyLog[2, x]",
    ),
    ("Sum[HarmonicNumber[n]/(n 2^n),{n,1,Infinity}]", "Pi^2/12"),
    (
      "Sum[HarmonicNumber[n]/3^n,{n,1,Infinity}]",
      "(3*Log[3/2])/2",
    ),
    (
      "Sum[HarmonicNumber[n]/4^n,{n,0,Infinity}]",
      "(4*Log[4/3])/3",
    ),
    (
      "Sum[HarmonicNumber[n]/n!,{n,1,Infinity}]",
      "E*(EulerGamma - ExpIntegralEi[-1])",
    ),
    ("Sum[HarmonicNumber[n]/n^3,{n,1,Infinity}]", "Pi^4/72"),
    (
      "Sum[HarmonicNumber[n]/n^4,{n,1,Infinity}]",
      "-1/6*(Pi^2*Zeta[3]) + 3*Zeta[5]",
    ),
    (
      "Sum[HarmonicNumber[n]/n^5,{n,1,Infinity}]",
      "(Pi^6 - 270*Zeta[3]^2)/540",
    ),
    (
      "Sum[HermiteH[n,y] x^n/n!,{n,0,Infinity}]",
      "E^(-x^2 + 2*x*y)",
    ),
    (
      "Sum[LaguerreL[n,y] x^n,{n,0,Infinity}]",
      "E^(y/(1 - x^(-1)))/((-1 + x^(-1))*x)",
    ),
    (
      "Sum[LegendreP[n,y] x^n,{n,0,Infinity}]",
      "1/Sqrt[1 + x^2 - 2*x*y]",
    ),
    ("Sum[LiouvilleLambda[n]/n^2,{n,1,Infinity}]", "Pi^2/15"),
    (
      "Sum[LiouvilleLambda[n]/n^3,{n,1,Infinity}]",
      "Pi^6/(945*Zeta[3])",
    ),
    (
      "Sum[LiouvilleLambda[n]/n^s,{n,1,Infinity}]",
      "Zeta[2*s]/Zeta[s]",
    ),
    ("Sum[Log[(n+1)^2/(n(n+2))],{n,1,Infinity}]", "Log[2]"),
    ("Sum[Log[1+1/(n(n+2))],{n,1,Infinity}]", "Log[2]"),
    ("Sum[Log[1-1/(4n^2)],{n,1,Infinity}]", "Log[2] - Log[Pi]"),
    ("Sum[Log[1-1/n^2],{n,2,Infinity}]", "-Log[2]"),
    (
      "Sum[Log[n]/n^2,{n,1,Infinity}]",
      "-1/6*(Pi^2*(EulerGamma + Log[2] - 12*Log[Glaisher] + Log[Pi]))",
    ),
    ("Sum[Log[n]/n^s,{n,1,Infinity}]", "-Derivative[1][Zeta][s]"),
    ("Sum[Log[n]^2/n^2,{n,1,Infinity}]", "Derivative[2][Zeta][2]"),
    (
      "Sum[LucasL[n] x^n,{n,0,Infinity}]",
      "(-2 + x)/(-1 + x + x^2)",
    ),
    ("Sum[LucasL[n]/3^n,{n,0,Infinity}]", "3"),
    (
      "Sum[MangoldtLambda[n]/n^2,{n,1,Infinity}]",
      "Sum[MangoldtLambda[n]/n^2, {n, 1, Infinity}]",
    ),
    (
      "Sum[MangoldtLambda[n]/n^s,{n,1,Infinity}]",
      "-(Derivative[1][Zeta][s]/Zeta[s])",
    ),
    ("Sum[MoebiusMu[n]/n,{n,1,Infinity}]", "0"),
    ("Sum[MoebiusMu[n]/n^2,{n,1,Infinity}]", "6/Pi^2"),
    ("Sum[MoebiusMu[n]/n^3,{n,1,Infinity}]", "Zeta[3]^(-1)"),
    ("Sum[MoebiusMu[n]/n^s,{n,1,Infinity}]", "Zeta[s]^(-1)"),
    ("Sum[MoebiusMu[n]^2/n^2,{n,1,Infinity}]", "15/Pi^2"),
    (
      "Sum[MoebiusMu[n]^2/n^s,{n,1,Infinity}]",
      "Zeta[s]/Zeta[2*s]",
    ),
    (
      "Sum[Pochhammer[1/2,n] x^n/n!,{n,0,Infinity}]",
      "1/Sqrt[1 - x]",
    ),
    ("Sum[Pochhammer[a,n] x^n/n!,{n,0,Infinity}]", "(1 - x)^(-a)"),
    ("Sum[Pochhammer[a,n]/(2^n n!),{n,0,Infinity}]", "2^a"),
    (
      "Sum[PrimePi[n]/2^n,{n,1,Infinity}]",
      "Sum[PrimePi[n]/2^n, {n, 1, Infinity}]",
    ),
    ("Sum[Sin[n Pi/2]/2^n,{n,0,Infinity}]", "2/5"),
    (
      "Sum[Sin[n x] r^n,{n,0,Infinity}]",
      "((I/2)*(-1 + E^((2*I)*x))*r)/((E^(I*x) - r)*(-1 + E^(I*x)*r))",
    ),
    (
      "Sum[Sin[n x] r^n/n!,{n,0,Infinity}]",
      "E^(r*Cos[x])*Sin[r*Sin[x]]",
    ),
    (
      "Sum[Sin[n x] r^n/n,{n,1,Infinity}]",
      "(-1/2*I)*(Log[(E^(I*x) - r)/E^(I*x)] - Log[1 - E^(I*x)*r])",
    ),
    (
      "Sum[Sin[n x]/2^n,{n,0,Infinity}]",
      "(I*(-1 + E^((2*I)*x)))/((-2 + E^(I*x))*(-1 + 2*E^(I*x)))",
    ),
    ("Sum[Sin[n x]/n!,{n,0,Infinity}]", "E^Cos[x]*Sin[Sin[x]]"),
    (
      "Sum[Sin[n] x^n,{n,0,Infinity}]",
      "((I/2)*(-1 + E^(2*I))*x)/((E^I - x)*(-1 + E^I*x))",
    ),
    (
      "Sum[Sin[n]/2^n,{n,0,Infinity}]",
      "(2*Sin[1])/(5 - 4*Cos[1])",
    ),
    (
      "Sum[SquaresR[2,n]/n^2,{n,1,Infinity}]",
      "Sum[SquaresR[2, n]/n^2, {n, 1, Infinity}]",
    ),
    ("Sum[Zeta[2n+1]-1,{n,1,Infinity}]", "1/4"),
    (
      "Sum[Zeta[2n] x^(2n),{n,1,Infinity}]",
      "(1 - Pi*x*Cot[Pi*x])/2",
    ),
    ("Sum[Zeta[2n]-1,{n,1,Infinity}]", "3/4"),
    ("Sum[Zeta[2n]/4^n,{n,1,Infinity}]", "1/2"),
    ("Sum[Zeta[n]-1,{n,2,Infinity}]", "1"),
    ("Sum[Zeta[n]/2^n,{n,2,Infinity}]", "Log[2]"),
    (
      "Sum[f[n+1]-f[n],{n,1,Infinity}]",
      "Sum[-f[n] + f[1 + n], {n, 1, Infinity}]",
    ),
    ("Sum[n Fibonacci[n]/3^n,{n,0,Infinity}]", "6/5"),
    (
      "Sum[n!/(2n)!,{n,0,Infinity}]",
      "(2 + E^(1/4)*Sqrt[Pi]*Erf[1/2])/2",
    ),
    (
      "Sum[n!/(2n+1)!,{n,0,Infinity}]",
      "E^(1/4)*Sqrt[Pi]*Erf[1/2]",
    ),
    (
      "Sum[n!^2 x^n/(2n)!,{n,0,Infinity}]",
      "(-4*(Sqrt[4 - x] + Sqrt[x]*ArcSin[Sqrt[x]/2]))/(Sqrt[4 - x]*(-4 + x))",
    ),
    ("Sum[n!^2/(2n)!,{n,1,Infinity}]", "(9 + 2*Sqrt[3]*Pi)/27"),
    ("Sum[n!^2/(2n+1)!,{n,0,Infinity}]", "(2*Pi)/(3*Sqrt[3])"),
    ("Sum[n/(n+1)!,{n,0,Infinity}]", "1"),
    ("Sum[n/n!^2,{n,0,Infinity}]", "BesselI[1, 2]"),
    ("Sum[n^2/(n+1)!,{n,0,Infinity}]", "-1 + E"),
    ("Sum[x^(2n)/(2n),{n,1,Infinity}]", "-1/2*Log[1 - x^2]"),
    ("Sum[x^(2n)/(2n+1),{n,0,Infinity}]", "ArcTanh[x]/x"),
    ("Sum[x^(2n)/n!^2,{n,0,Infinity}]", "BesselI[0, 2*x]"),
    ("Sum[x^(2n+1)/(2n+1),{n,0,Infinity}]", "ArcTanh[x]"),
    ("Sum[x^(2n+1)/(2n+1),{n,1,Infinity}]", "-x + ArcTanh[x]"),
    (
      "Sum[x^(2n+1)/(2n+1)^2,{n,0,Infinity}]",
      "(x*LerchPhi[x^2, 2, 1/2])/4",
    ),
    ("Sum[x^(2n-1)/(2n-1),{n,1,Infinity}]", "ArcTanh[x]"),
    (
      "Sum[x^(3n)/(3n+1),{n,0,Infinity}]",
      "Hypergeometric2F1[1/3, 1, 4/3, x^3]",
    ),
    ("Sum[x^(4n)/(4n)!,{n,0,Infinity}]", "(Cos[x] + Cosh[x])/2"),
    (
      "Sum[x^(4n)/(4n+1),{n,0,Infinity}]",
      "Hypergeometric2F1[1/4, 1, 5/4, x^4]",
    ),
    (
      "Sum[x^(4n+1)/(4n+1),{n,0,Infinity}]",
      "x*Hypergeometric2F1[1/4, 1, 5/4, x^4]",
    ),
    (
      "Sum[x^n n!/(2n)!,{n,0,Infinity}]",
      "(2 + E^(x/4)*Sqrt[Pi]*Sqrt[x]*Erf[Sqrt[x]/2])/2",
    ),
    (
      "Sum[x^n n!/(2n+1)!,{n,0,Infinity}]",
      "(E^(x/4)*Sqrt[Pi]*Erf[Sqrt[x]/2])/Sqrt[x]",
    ),
    (
      "Sum[x^n/((2n+1)(2n+2)),{n,0,Infinity}]",
      "(2*Sqrt[x]*ArcTanh[Sqrt[x]] + Log[1 - x])/(2*x)",
    ),
    ("Sum[x^n/(2n)!!,{n,0,Infinity}]", "E^(x/2)"),
    (
      "Sum[x^n/(2n+1)!!,{n,0,Infinity}]",
      "(E^(x/2)*Sqrt[Pi/2]*Erf[Sqrt[x]/Sqrt[2]])/Sqrt[x]",
    ),
    ("Sum[x^n/(2n+1),{n,0,Infinity}]", "ArcTanh[Sqrt[x]]/Sqrt[x]"),
    ("Sum[x^n/(2n+1)^2,{n,0,Infinity}]", "LerchPhi[x, 2, 1/2]/4"),
    (
      "Sum[x^n/(2n+3),{n,0,Infinity}]",
      "(-Sqrt[x] + ArcTanh[Sqrt[x]])/x^(3/2)",
    ),
    (
      "Sum[x^n/(3n)!,{n,0,Infinity}]",
      "(E^((3*x^(1/3))/2) + 2*Cos[(Sqrt[3]*x^(1/3))/2])/(3*E^(x^(1/3)/2))",
    ),
    (
      "Sum[x^n/(3n+1),{n,0,Infinity}]",
      "Hypergeometric2F1[1/3, 1, 4/3, x]",
    ),
    (
      "Sum[x^n/(n Binomial[2n,n]),{n,1,Infinity}]",
      "(2*Sqrt[x]*ArcSin[Sqrt[x]/2])/Sqrt[4 - x]",
    ),
    (
      "Sum[x^n/(n n!),{n,1,Infinity}]",
      "-EulerGamma - Gamma[0, -x] - Log[-x]",
    ),
    (
      "Sum[x^n/(n!(n+1)!),{n,0,Infinity}]",
      "BesselI[1, 2*Sqrt[x]]/Sqrt[x]",
    ),
    ("Sum[x^n/(n!(n+1)),{n,0,Infinity}]", "(-1 + E^x)/x"),
    (
      "Sum[x^n/(n!(n+2)!),{n,0,Infinity}]",
      "BesselI[2, 2*Sqrt[x]]/x",
    ),
    (
      "Sum[x^n/(n!(n+2)),{n,0,Infinity}]",
      "(1 + E^x*(-1 + x))/x^2",
    ),
    (
      "Sum[x^n/(n!(n+a)),{n,0,Infinity}]",
      "Gamma[a, 0, -x]/(-x)^a",
    ),
    (
      "Sum[x^n/(n(n+1)),{n,1,Infinity}]",
      "(x + Log[1 - x] - x*Log[1 - x])/x",
    ),
    ("Sum[x^n/(n+1),{n,0,Infinity}]", "-(Log[1 - x]/x)"),
    ("Sum[x^n/(n+1)^2,{n,0,Infinity}]", "PolyLog[2, x]/x"),
    ("Sum[x^n/(n+2),{n,0,Infinity}]", "(-x - Log[1 - x])/x^2"),
    (
      "Sum[x^n/(n+2)^2,{n,0,Infinity}]",
      "(-x + PolyLog[2, x])/x^2",
    ),
    ("Sum[x^n/(n+a),{n,0,Infinity}]", "HurwitzLerchPhi[x, 1, a]"),
    (
      "Sum[x^n/(n+a)^2,{n,0,Infinity}]",
      "HurwitzLerchPhi[x, 2, a]",
    ),
    (
      "Sum[x^n/(n+a)^s,{n,0,Infinity}]",
      "HurwitzLerchPhi[x, s, a]",
    ),
    (
      "Sum[x^n/(n^2 Binomial[2n,n]),{n,1,Infinity}]",
      "2*ArcSin[Sqrt[x]/2]^2",
    ),
    (
      "Sum[x^n/Binomial[2n,n],{n,0,Infinity}]",
      "(-4*(Sqrt[4 - x] + Sqrt[x]*ArcSin[Sqrt[x]/2]))/(Sqrt[4 - x]*(-4 + x))",
    ),
    ("Sum[x^n/n!^2,{n,0,Infinity}]", "BesselI[0, 2*Sqrt[x]]"),
    ("Sum[x^n/n^2,{n,1,Infinity}]", "PolyLog[2, x]"),
    ("Sum[x^n/n^3,{n,1,Infinity}]", "PolyLog[3, x]"),
    ("Sum[x^n/n^s,{n,1,Infinity}]", "PolyLog[s, x]"),
  ]);
}

#[test]
fn power_series_and_normal_forms_2() {
  check(&[
    (
      "GeneratingFunction[Fibonacci[n],n,x]",
      "-(x/(-1 + x + x^2))",
    ),
    (
      "GeneratingFunction[LucasL[n],n,x]",
      "(-2 + x)/(-1 + x + x^2)",
    ),
    (
      "GeneratingFunction[HarmonicNumber[n],n,x]",
      "Log[1 - x]/(-1 + x)",
    ),
    (
      "GeneratingFunction[CatalanNumber[n],n,x]",
      "2/(1 + Sqrt[1 - 4*x])",
    ),
    ("GeneratingFunction[Binomial[2n,n],n,x]", "1/Sqrt[1 - 4*x]"),
    ("GeneratingFunction[Binomial[a,n],n,x]", "(1 + x)^a"),
    (
      "GeneratingFunction[1/(2n+1),n,x]",
      "ArcTanh[Sqrt[x]]/Sqrt[x]",
    ),
    ("GeneratingFunction[1/(n+1),n,x]", "-(Log[1 - x]/x)"),
    ("GeneratingFunction[1/(n+1)^2,n,x]", "PolyLog[2, x]/x"),
    (
      "GeneratingFunction[1/(n+a),n,x]",
      "HurwitzLerchPhi[x, 1, a]",
    ),
    ("GeneratingFunction[1/n!^2,n,x]", "BesselI[0, 2*Sqrt[x]]"),
    ("GeneratingFunction[1/(n!(n+1)),n,x]", "(-1 + E^x)/x"),
    ("GeneratingFunction[1/(n+1)!,n,x]", "(-1 + E^x)/x"),
    ("GeneratingFunction[1/(2n)!,n,x]", "Cosh[Sqrt[x]]"),
    ("GeneratingFunction[1/(2n+1)!,n,x]", "Sinh[Sqrt[x]]/Sqrt[x]"),
    (
      "GeneratingFunction[Cos[n y],n,x]",
      "(1 - x*Cos[y])/(1 + x^2 - 2*x*Cos[y])",
    ),
    (
      "GeneratingFunction[Sin[n y],n,x]",
      "(x*Sin[y])/(1 + x^2 - 2*x*Cos[y])",
    ),
    ("GeneratingFunction[Pochhammer[a,n]/n!,n,x]", "(1 - x)^(-a)"),
    (
      "GeneratingFunction[n Fibonacci[n],n,x]",
      "(x*(1 + x^2))/(-1 + x + x^2)^2",
    ),
    ("GeneratingFunction[n^2,n,x]", "(-x - x^2)/(-1 + x)^3"),
    ("GeneratingFunction[2^n,n,x]", "(1 - 2*x)^(-1)"),
    (
      "GeneratingFunction[LegendreP[n,y],n,x]",
      "1/Sqrt[1 + x^2 - 2*x*y]",
    ),
    (
      "GeneratingFunction[ChebyshevT[n,y],n,x]",
      "(1 - x*y)/(1 + x^2 - 2*x*y)",
    ),
    (
      "GeneratingFunction[ChebyshevU[n,y],n,x]",
      "(1 + x^2 - 2*x*y)^(-1)",
    ),
    (
      "GeneratingFunction[LaguerreL[n,y],n,x]",
      "E^((x*y)/(-1 + x))/(1 - x)",
    ),
    (
      "ExponentialGeneratingFunction[HermiteH[n,y],n,x]",
      "E^(-x^2 + 2*x*y)",
    ),
    ("DirichletTransform[MoebiusMu[n],n,2]", "6/Pi^2"),
    ("DirichletTransform[EulerPhi[n],n,3]", "Pi^2/(6*Zeta[3])"),
    ("DirichletTransform[DivisorSigma[0,n],n,2]", "Pi^4/36"),
    ("DirichletTransform[LiouvilleLambda[n],n,2]", "Pi^2/15"),
    (
      "DirichletTransform[MangoldtLambda[n],n,2]",
      "DirichletTransform[MangoldtLambda[n], n, 2]",
    ),
    ("1/Zeta[2]", "6/Pi^2"),
    ("Zeta[2]/Zeta[4]", "15/Pi^2"),
    ("Zeta[2]^2", "Pi^4/36"),
    ("Zeta[2]^2/Zeta[4]", "5/2"),
    ("Log[2]^2/2 + PolyLog[2,1/2]", "Pi^2/12"),
    ("x + PolyLog[2,1/2]", "Pi^2/12 + x - Log[2]^2/2"),
    ("2 PolyLog[2,1/2]", "2*(Pi^2/12 - Log[2]^2/2)"),
    ("PolyLog[2,1/2]^2", "(Pi^2/12 - Log[2]^2/2)^2"),
    (
      "PolyLog[3,1/2]",
      "(-2*Pi^2*Log[2] + 4*Log[2]^3 + 21*Zeta[3])/24",
    ),
    (
      "HypergeometricPFQ[{},{1,1},1]",
      "HypergeometricPFQ[{}, {1, 1}, 1]",
    ),
    (
      "HypergeometricPFQ[{},{1,1},2]",
      "HypergeometricPFQ[{}, {1, 1}, 2]",
    ),
    (
      "HypergeometricPFQ[{1/2},{1,1},1]",
      "HypergeometricPFQ[{1/2}, {1, 1}, 1]",
    ),
    ("HypergeometricPFQ[{1,2},{3},1/2]", "4*(-1 + 2*Log[2])"),
    ("HypergeometricPFQ[{1,1,1},{3/2,2},1/4]", "Pi^2/9"),
    ("HypergeometricPFQ[{},{},x]", "E^x"),
    ("HypergeometricPFQ[{a},{},x]", "(1 - x)^(-a)"),
    (
      "HypergeometricPFQ[{a},{b},x]",
      "HypergeometricPFQ[{a}, {b}, x]",
    ),
    (
      "HypergeometricPFQ[{},{b},x]",
      "x^(1/2 - b/2)*BesselI[-1 + b, 2*Sqrt[x]]*Gamma[b]",
    ),
    (
      "HypergeometricPFQ[{a,b},{c},x]",
      "HypergeometricPFQ[{a, b}, {c}, x]",
    ),
    ("Hypergeometric2F1[1/2,1,3/2,x]", "ArcTanh[Sqrt[x]]/Sqrt[x]"),
    (
      "Hypergeometric2F1[1/2,1/2,3/2,x]",
      "ArcSin[Sqrt[x]]/Sqrt[x]",
    ),
    ("Hypergeometric2F1[1/2,1/2,1,x]", "(2*EllipticK[x])/Pi"),
    ("Hypergeometric2F1[1,1,2,x]", "-(Log[1 - x]/x)"),
    (
      "Hypergeometric2F1[1,1,3/2,x]",
      "ArcSin[Sqrt[x]]/(Sqrt[1 - x]*Sqrt[x])",
    ),
    ("Hypergeometric2F1[1/2,1,2,x]", "(-2*(-1 + Sqrt[1 - x]))/x"),
    ("Hypergeometric2F1[a,b,b,x]", "(1 - x)^(-a)"),
    ("Hypergeometric2F1[1,2,3,x]", "(-2*(x + Log[1 - x]))/x^2"),
    (
      "Hypergeometric2F1[a,b,c,1]",
      "Hypergeometric2F1[a, b, c, 1]",
    ),
    (
      "Hypergeometric1F1[1,3/2,x]",
      "(E^x*Sqrt[Pi]*Erf[Sqrt[x]])/(2*Sqrt[x])",
    ),
    (
      "Hypergeometric1F1[1/2,3/2,x]",
      "(Sqrt[Pi]*Erfi[Sqrt[x]])/(2*Sqrt[x])",
    ),
    ("Hypergeometric1F1[1,2,x]", "(-1 + E^x)/x"),
    ("Hypergeometric1F1[a,a,x]", "E^x"),
    ("Hypergeometric1F1[2,1,x]", "E^x*(1 + x)"),
    ("Hypergeometric0F1[1/2,x]", "Cosh[2*Sqrt[x]]"),
    ("Hypergeometric0F1[3/2,x]", "Sinh[2*Sqrt[x]]/(2*Sqrt[x])"),
    ("Hypergeometric0F1[1,x]", "Hypergeometric0F1[1, x]"),
    ("Hypergeometric0F1[b,x]", "Hypergeometric0F1[b, x]"),
    ("EllipticK[1/2]", "EllipticK[1/2]"),
    ("EllipticE[1/2]", "EllipticE[1/2]"),
    ("EllipticK[-1]", "EllipticK[-1]"),
    ("BesselI[1,2 I x]", "BesselI[1, (2*I)*x]"),
    ("BesselI[0,I x]", "BesselI[0, I*x]"),
    ("BesselJ[0,I x]", "BesselJ[0, I*x]"),
    ("BesselJ[1,I x]", "BesselJ[1, I*x]"),
    ("BesselI[1/2,I x]", "(I*Sqrt[2/Pi]*Sin[x])/Sqrt[I*x]"),
    ("Sum[Zeta[k],{k,2,3}]", "Pi^2/6 + Zeta[3]"),
    ("DirichletEta[2]/Zeta[2]", "1/2"),
    (
      "Table[Zeta[2k]/Zeta[2k+2],{k,1,3}]",
      "{15/Pi^2, 21/(2*Pi^2), 10/Pi^2}",
    ),
    ("Zeta[2][[1]]", "1/6"),
    ("MatchQ[Zeta[2],Times[_Rational,_]]", "True"),
    ("EllipticK[0]^2", "Pi^2/4"),
    ("1/EllipticE[0]", "2/Pi"),
    ("ArcSin[1/2]^2", "Pi^2/36"),
    ("ArcSin[1/2][[1]]", "1/6"),
    ("LegendreP[2,x]^2", "(-1 + 3*x^2)^2/4"),
    ("x+LegendreP[2,y]", "x + (-1 + 3*y^2)/2"),
    ("LegendreP[2,x][[1]]", "1/2"),
    ("PolyLog[2,1]^2", "Pi^4/36"),
    ("1/PolyGamma[1,1]", "6/Pi^2"),
    ("x+Zeta[2,3]", "-5/4 + Pi^2/6 + x"),
    ("x+HurwitzZeta[2,3]", "-5/4 + Pi^2/6 + x"),
    ("LegendreQ[1,1/2]", "-1 + (Log[3/2]/2 + Log[2]/2)/2"),
    ("HarmonicNumber[1/2]^2", "HarmonicNumber[1/2]^2"),
    ("PolyGamma[0,1/2]", "PolyGamma[0, 1/2]"),
    (
      "LegendreQ[2,x]",
      "(-3*x)/2 + ((-1 + 3*x^2)*(-1/2*Log[1 - x] + Log[1 + x]/2))/2",
    ),
    ("BesselJ[1/2,x]", "(Sqrt[2/Pi]*Sin[x])/Sqrt[x]"),
    (
      "BesselJ[3/2,x]",
      "(Sqrt[2/Pi]*(-Cos[x] + Sin[x]/x))/Sqrt[x]",
    ),
    ("BesselK[3/2,x]", "(Sqrt[Pi/2]*(1 + x^(-1)))/(E^x*Sqrt[x])"),
    ("Hypergeometric1F1[2,1,y]^2", "E^(2*y)*(1 + y)^2"),
    ("Hypergeometric2F1[1,1,2,x]^2", "Log[1 - x]^2/x^2"),
    ("ArcTan[1]^2", "Pi^2/16"),
    ("ArcCos[1/2]^2", "Pi^2/9"),
    ("Sin[Pi/12]^2", "(-1 + Sqrt[3])^2/8"),
    ("Cos[Pi/8]", "Cos[Pi/8]"),
    ("Log[Sqrt[2]]^2", "Log[2]^2/4"),
    ("GegenbauerC[2,a,x]", "-a + 2*a*(1 + a)*x^2"),
    ("LaguerreL[2,x]^2", "(2 - 4*x + x^2)^2/4"),
    ("HermiteH[2,x]^2", "(-2 + 4*x^2)^2"),
    ("Zeta[-3,2]^2", "14161/14400"),
    ("Hypergeometric2F1[1/2,1,3/2,1/4]", "2*ArcTanh[1/2]"),
    ("Hypergeometric2F1[1/2,1,3/2,1/9]", "3*ArcTanh[1/3]"),
    ("Hypergeometric2F1[1/2,1,3/2,-x]", "ArcTan[Sqrt[x]]/Sqrt[x]"),
    ("Hypergeometric2F1[1/2,1,3/2,x^2]", "ArcTanh[x]/x"),
    ("Hypergeometric2F1[1/2,1,3/2,-x^2]", "ArcTan[x]/x"),
    ("Hypergeometric2F1[1,1/2,3/2,x]", "ArcTanh[Sqrt[x]]/Sqrt[x]"),
    ("Hypergeometric2F1[1/2,1,3/2,-1]", "Pi/4"),
    ("Hypergeometric2F1[1/2,1/2,3/2,x^2]", "ArcSin[x]/x"),
    ("Hypergeometric2F1[1/2,1/2,3/2,1/4]", "Pi/3"),
    (
      "Hypergeometric2F1[1/2,1/2,3/2,-x]",
      "ArcSinh[Sqrt[x]]/Sqrt[x]",
    ),
    ("Hypergeometric2F1[1/2,1/2,1,x^2]", "(2*EllipticK[x^2])/Pi"),
    ("Hypergeometric2F1[-1/2,1/2,1,x]", "(2*EllipticE[x])/Pi"),
    ("Hypergeometric2F1[1,1,3/2,1/4]", "(2*Pi)/(3*Sqrt[3])"),
    (
      "Hypergeometric2F1[1,1,1/2,x]",
      "-((1 + (Sqrt[x]*ArcSin[Sqrt[x]])/Sqrt[1 - x])/(-1 + x))",
    ),
    ("Hypergeometric2F1[1,1,1/2,1/4]", "(2*(18 + Sqrt[3]*Pi))/27"),
    ("Hypergeometric2F1[1/2,1,2,1/4]", "-4*(-2 + Sqrt[3])"),
    (
      "Hypergeometric2F1[1/2,1/2,2,x]",
      "Hypergeometric2F1[1/2, 1/2, 2, x]",
    ),
    (
      "Hypergeometric2F1[1,1,3/2,x^2]",
      "ArcSin[x]/(x*Sqrt[1 - x^2])",
    ),
    (
      "Hypergeometric1F1[1,1/2,x]",
      "1 + E^x*Sqrt[Pi]*Sqrt[x]*Erf[Sqrt[x]]",
    ),
    (
      "Hypergeometric1F1[1,3/2,x^2]",
      "(E^x^2*Sqrt[Pi]*Erf[x])/(2*x)",
    ),
    (
      "Hypergeometric1F1[1,3/2,-x]",
      "(Sqrt[Pi]*Erfi[Sqrt[x]])/(2*E^x*Sqrt[x])",
    ),
    (
      "Hypergeometric1F1[1/2,3/2,-x]",
      "(Sqrt[Pi]*Erf[Sqrt[x]])/(2*Sqrt[x])",
    ),
    ("Hypergeometric1F1[1/2,3/2,x^2]", "(Sqrt[Pi]*Erfi[x])/(2*x)"),
    ("Hypergeometric1F1[1/2,3/2,-x^2]", "(Sqrt[Pi]*Erf[x])/(2*x)"),
    ("Hypergeometric1F1[1/2,3/2,1]", "(Sqrt[Pi]*Erfi[1])/2"),
    ("Hypergeometric1F1[1,3/2,1]", "(E*Sqrt[Pi]*Erf[1])/2"),
    ("Hypergeometric1F1[1/2,1/2,x]", "E^x"),
    ("Hypergeometric1F1[1/2,1,x]", "E^(x/2)*BesselI[0, x/2]"),
    ("Hypergeometric1F1[1,3,x]", "(2*(-1 + E^x - x))/x^2"),
    ("Hypergeometric1F1[2,3,x]", "(2*(1 - E^x + E^x*x))/x^2"),
    ("Hypergeometric0F1[1/2,x^2]", "Cosh[2*x]"),
    ("Hypergeometric0F1[1/2,-x]", "Cos[2*Sqrt[x]]"),
    ("Hypergeometric0F1[1/2,-x^2]", "Cos[2*x]"),
    ("Hypergeometric0F1[3/2,-x^2]", "Sin[2*x]/(2*x)"),
    ("Hypergeometric0F1[3/2,x^2]", "Sinh[2*x]/(2*x)"),
    ("Hypergeometric0F1[1,1]", "Hypergeometric0F1[1, 1]"),
    ("Hypergeometric0F1[2,1]", "Hypergeometric0F1[2, 1]"),
    ("Hypergeometric0F1[1,-1]", "Hypergeometric0F1[1, -1]"),
    ("Hypergeometric0F1[2,x]", "Hypergeometric0F1[2, x]"),
    (
      "HypergeometricPFQ[{1,1,1},{3/2,2},x]",
      "ArcSin[Sqrt[x]]^2/x",
    ),
    ("HypergeometricPFQ[{1,1,1},{2,2},x]", "PolyLog[2, x]/x"),
    (
      "HypergeometricPFQ[{1,1},{2,2},1]",
      "-EulerGamma + ExpIntegralEi[1]",
    ),
    (
      "HypergeometricPFQ[{},{1/3,2/3},1/27]",
      "(E + (2*Cos[Sqrt[3]/2])/Sqrt[E])/3",
    ),
    (
      "HypergeometricPFQ[{},{1/3,2/3},x]",
      "(E^(3*x^(1/3)) + (2*Cos[(3*Sqrt[3]*x^(1/3))/2])/E^((3*x^(1/3))/2))/3",
    ),
    (
      "HypergeometricPFQ[{1/2},{3/2,3/2},x]",
      "SinhIntegral[2*Sqrt[x]]/(2*Sqrt[x])",
    ),
    ("HypergeometricPFQ[{1/2},{1/2},x]", "E^x"),
    (
      "HypergeometricPFQ[{a,1},{1,b},x]",
      "HypergeometricPFQ[{a}, {b}, x]",
    ),
    (
      "HypergeometricPFQ[{1/2,1},{3/2},x]",
      "ArcTanh[Sqrt[x]]/Sqrt[x]",
    ),
    (
      "HypergeometricPFQ[{a},{b},1]",
      "HypergeometricPFQ[{a}, {b}, 1]",
    ),
    ("HypergeometricPFQ[{1,1,1},{2,2},1]", "Pi^2/6"),
    ("HypergeometricPFQ[{1,2,3},{3,4},1/2]", "-6*(-3 + 4*Log[2])"),
  ]);
}

#[test]
fn integrals_of_waves() {
  check(&[
    ("Integrate[Cos[x]/(1+x^2),{x,-Infinity,Infinity}]", "Pi/E"),
    ("Integrate[Cos[x]/(1+x^2),{x,0,Infinity}]", "Pi/(2*E)"),
    (
      "Integrate[Cos[a x]/(1+x^2),{x,-Infinity,Infinity},Assumptions->a>0]",
      "Pi/E^a",
    ),
    ("Integrate[Cos[2x]/(4+x^2),{x,0,Infinity}]", "Pi/(4*E^4)"),
    ("Integrate[x Sin[x]/(1+x^2),{x,0,Infinity}]", "Pi/(2*E)"),
    ("Integrate[x Sin[x]/(1+x^2),{x,-Infinity,Infinity}]", "Pi/E"),
    ("Integrate[Cos[x]/(1+x^2)^2,{x,-Infinity,Infinity}]", "Pi/E"),
    (
      "Integrate[Cos[x]/(1+x^4),{x,-Infinity,Infinity}]",
      "(Pi*(Cos[1/Sqrt[2]] + Sin[1/Sqrt[2]]))/(Sqrt[2]*E^(1/Sqrt[2]))",
    ),
    (
      "Integrate[Cos[x]/(x^2+2x+2),{x,-Infinity,Infinity}]",
      "(Pi*Cos[1])/E",
    ),
    (
      "Integrate[Sin[x]/(x^2+2x+2),{x,-Infinity,Infinity}]",
      "-((Pi*Sin[1])/E)",
    ),
    (
      "Integrate[Sin[x]/(x(1+x^2)),{x,0,Infinity}]",
      "((-1 + E)*Pi)/(2*E)",
    ),
    ("Integrate[Sin[x]/x,{x,0,Infinity}]", "Pi/2"),
    (
      "Integrate[Sin[a x]/x,{x,0,Infinity},Assumptions->a>0]",
      "Pi/2",
    ),
    ("Integrate[Sin[x]^3/x,{x,0,Infinity}]", "Pi/4"),
    ("Integrate[Sin[x]^3/x^3,{x,0,Infinity}]", "(3*Pi)/8"),
    ("Integrate[Sin[x]^4/x^4,{x,0,Infinity}]", "Pi/3"),
    ("Integrate[Sin[x]^4/x^2,{x,0,Infinity}]", "Pi/4"),
    ("Integrate[(1-Cos[x])/x^2,{x,0,Infinity}]", "Pi/2"),
    ("Integrate[Sin[x]Cos[x]/x,{x,0,Infinity}]", "Pi/4"),
    ("Integrate[Sin[x]Sin[2x]/x^2,{x,0,Infinity}]", "Pi/2"),
    ("Integrate[Sin[x^2],{x,0,Infinity}]", "Sqrt[Pi/2]/2"),
    ("Integrate[Cos[x^2],{x,-Infinity,Infinity}]", "Sqrt[Pi/2]"),
    ("Integrate[Sin[x]/Sqrt[x],{x,0,Infinity}]", "Sqrt[Pi/2]"),
    ("Integrate[Cos[x]/Sqrt[x],{x,0,Infinity}]", "Sqrt[Pi/2]"),
    ("Integrate[1/Cosh[x],{x,-Infinity,Infinity}]", "Pi"),
    ("Integrate[1/Cosh[x]^2,{x,0,Infinity}]", "1"),
    ("Integrate[1/(2+Cos[x]),{x,0,2Pi}]", "(2*Pi)/Sqrt[3]"),
    (
      "Integrate[1/(a+Cos[x]),{x,0,2Pi},Assumptions->a>1]",
      "(2*Pi)/Sqrt[-1 + a^2]",
    ),
    ("Integrate[1/(2+Cos[x])^2,{x,0,2Pi}]", "(4*Pi)/(3*Sqrt[3])"),
    ("Integrate[Cos[x]/(5-4Cos[x]),{x,0,2Pi}]", "Pi/3"),
    ("Integrate[Cos[2x]/(5-4Cos[x]),{x,0,Pi}]", "Pi/12"),
    ("Integrate[Cos[Sin[x]],{x,0,Pi}]", "Pi*BesselJ[0, 1]"),
    ("Integrate[Sin[x]^6,{x,0,Pi/2}]", "(5*Pi)/32"),
    (
      "Integrate[1/(a+Cos[x]),{x,0,Pi},Assumptions->a>1]",
      "Pi/Sqrt[-1 + a^2]",
    ),
    (
      "Integrate[1/(a+b Cos[x]),{x,0,Pi},Assumptions->a>b>0]",
      "Pi/Sqrt[a^2 - b^2]",
    ),
    (
      "Integrate[1/(a+b Cos[x]),{x,0,2Pi},Assumptions->a>b>0]",
      "(2*Pi)/Sqrt[a^2 - b^2]",
    ),
    (
      "Integrate[1/(a+Sin[x]),{x,0,2Pi},Assumptions->a>1]",
      "(2*Pi)/Sqrt[-1 + a^2]",
    ),
    (
      "Integrate[1/(1+a Cos[x]),{x,0,2Pi},Assumptions->0<a<1]",
      "(2*Pi)/Sqrt[1 - a^2]",
    ),
    (
      "Integrate[1/(a+Cos[x])^2,{x,0,2Pi},Assumptions->a>1]",
      "(2*a*Pi)/(-1 + a^2)^(3/2)",
    ),
    (
      "Integrate[Cos[x]/(1-2a Cos[x]+a^2),{x,0,2Pi},Assumptions->0<a<1]",
      "(-2*a*Pi)/(-1 + a^2)",
    ),
    (
      "Integrate[Cos[x]/(a+Cos[x]),{x,0,2Pi},Assumptions->a>1]",
      "(2 - (2*a)/Sqrt[-1 + a^2])*Pi",
    ),
    (
      "Integrate[1/(a+Cos[x]^2),{x,0,Pi},Assumptions->a>0]",
      "Pi/Sqrt[a*(1 + a)]",
    ),
    (
      "Integrate[1/(a+Sin[x]^2),{x,0,Pi/2},Assumptions->a>0]",
      "Pi/(2*Sqrt[a*(1 + a)])",
    ),
    (
      "Integrate[Log[a+Cos[x]],{x,0,Pi},Assumptions->a>1]",
      "Pi*Log[(a + Sqrt[-1 + a^2])/2]",
    ),
    (
      "Integrate[Log[2+Cos[x]],{x,0,Pi}]",
      "Pi*Log[(2 + Sqrt[3])/2]",
    ),
    ("Integrate[1/(2+Cos[x]+Sin[x]),{x,0,2Pi}]", "Sqrt[2]*Pi"),
    ("Integrate[1/(3+2Cos[x]+Sin[x]),{x,0,2Pi}]", "Pi"),
    ("Integrate[Cos[3x]/(5-4Cos[x]),{x,0,2Pi}]", "Pi/12"),
    ("Integrate[Sin[x]^2/(5+4Cos[x]),{x,0,2Pi}]", "Pi/4"),
    ("Integrate[Cos[x]^2/(5+3Sin[x]),{x,0,2Pi}]", "(2*Pi)/9"),
    ("Integrate[1/(1+Sin[x]^2),{x,0,2Pi}]", "Sqrt[2]*Pi"),
    (
      "Integrate[Cos[3x]/(1+x^2),{x,-Infinity,Infinity}]",
      "Pi/E^3",
    ),
    (
      "Integrate[Cos[x]/(2+x^2),{x,-Infinity,Infinity}]",
      "Pi/(Sqrt[2]*E^Sqrt[2])",
    ),
    (
      "Integrate[Cos[x]/(9+4x^2),{x,0,Infinity}]",
      "Pi/(12*E^(3/2))",
    ),
    (
      "Integrate[Cos[x]/(1+x^2)^3,{x,-Infinity,Infinity}]",
      "(7*Pi)/(8*E)",
    ),
    (
      "Integrate[Cos[x]/((1+x^2)(4+x^2)),{x,-Infinity,Infinity}]",
      "((-1 + 2*E)*Pi)/(6*E^2)",
    ),
    ("Integrate[x Sin[x]/(4+x^2)^2,{x,0,Infinity}]", "Pi/(8*E^2)"),
    ("Integrate[x^3 Sin[x]/(1+x^2)^2,{x,0,Infinity}]", "Pi/(4*E)"),
    ("Integrate[x^2 Cos[x]/(1+x^2)^2,{x,0,Infinity}]", "0"),
    (
      "Integrate[x Sin[x]/(1+x^4),{x,-Infinity,Infinity}]",
      "(Pi*Sin[1/Sqrt[2]])/E^(1/Sqrt[2])",
    ),
    (
      "Integrate[Cos[x]/(4+x^4),{x,-Infinity,Infinity}]",
      "(Pi*(Cos[1] + Sin[1]))/(4*E)",
    ),
    (
      "Integrate[(1+x)Cos[x]/(1+x^2),{x,-Infinity,Infinity}]",
      "Pi/E",
    ),
    (
      "Integrate[Sin[x]^2/(1+x^2),{x,-Infinity,Infinity}]",
      "(Pi*Sinh[1])/E",
    ),
    (
      "Integrate[Sin[x]^2/(1+x^2),{x,0,Infinity}]",
      "(Pi*Sinh[1])/(2*E)",
    ),
    (
      "Integrate[Sin[x]^2/(x^2(1+x^2)),{x,0,Infinity}]",
      "((1 + E^(-2))*Pi)/4",
    ),
    (
      "Integrate[Sin[x]/(x(4+x^2)),{x,0,Infinity}]",
      "(Pi*Sinh[1])/(4*E)",
    ),
    (
      "Integrate[Sin[x]/(x(1+x^2)^2),{x,0,Infinity}]",
      "((-3 + 2*E)*Pi)/(4*E)",
    ),
    (
      "Integrate[(1-Cos[x])/(x^2(1+x^2)),{x,0,Infinity}]",
      "Pi/(2*E)",
    ),
    ("Integrate[Sin[Pi x]/(x(1-x^2)),{x,0,Infinity}]", "Pi"),
    (
      "Integrate[Cos[a x]/(b^2+x^2),{x,0,Infinity},Assumptions->a>0&&b>0]",
      "Pi/(2*b*E^(a*b))",
    ),
    (
      "Integrate[x Sin[a x]/(b^2+x^2),{x,0,Infinity},Assumptions->a>0&&b>0]",
      "Pi/(2*E^(a*b))",
    ),
    (
      "Integrate[Cos[a x]/(1+x^2)^2,{x,-Infinity,Infinity},Assumptions->a>0]",
      "((1 + a)*Pi)/(2*E^a)",
    ),
    (
      "Integrate[Cos[x]/(a^2+x^2),{x,-Infinity,Infinity},Assumptions->a>0]",
      "Pi/(a*E^a)",
    ),
    (
      "Integrate[Cos[x-1]/(1+x^2),{x,-Infinity,Infinity}]",
      "(Pi*Cos[1])/E",
    ),
    (
      "Integrate[Cos[x]Cos[2x]/(1+x^2),{x,-Infinity,Infinity}]",
      "((1 + E^2)*Pi)/(2*E^3)",
    ),
    ("Integrate[E^(I x)/(1+x^2),{x,-Infinity,Infinity}]", "Pi/E"),
    (
      "Integrate[E^(I a x)/(1+x^2),{x,-Infinity,Infinity},Assumptions->a>0]",
      "Pi/E^a",
    ),
    ("Integrate[Sin[x]/(1+x^2),{x,-Infinity,Infinity}]", "0"),
    (
      "Integrate[Cos[a x]/(1+x^2),{x,0,Infinity}]",
      "ConditionalExpression[Pi/(2*E^Abs[a]), Element[a, Reals]]",
    ),
    (
      "Integrate[Cos[a x]/(1+x^2),{x,0,Infinity},Assumptions->Element[a,Reals]]",
      "Pi/(2*E^Abs[a])",
    ),
    ("Integrate[Sin[x]^5/x,{x,0,Infinity}]", "(3*Pi)/16"),
    ("Integrate[Sin[x]^5/x^5,{x,0,Infinity}]", "(115*Pi)/384"),
    ("Integrate[Sin[x]^5/x^3,{x,0,Infinity}]", "(5*Pi)/32"),
    ("Integrate[Sin[x]^6/x^6,{x,0,Infinity}]", "(11*Pi)/40"),
    ("Integrate[Sin[x]^3/x^2,{x,0,Infinity}]", "(3*Log[3])/4"),
    ("Integrate[(x-Sin[x])/x^3,{x,0,Infinity}]", "Pi/4"),
    ("Integrate[(1-Cos[x])^2/x^4,{x,0,Infinity}]", "Pi/6"),
    ("Integrate[(1-Cos[2x])/x^2,{x,0,Infinity}]", "Pi"),
    (
      "Integrate[(1-Cos[a x])/x^2,{x,0,Infinity},Assumptions->a>0]",
      "(a*Pi)/2",
    ),
    ("Integrate[Sin[x]Cos[2x]/x,{x,0,Infinity}]", "0"),
    ("Integrate[Sin[2x]Cos[x]/x,{x,0,Infinity}]", "Pi/2"),
    ("Integrate[Sin[x]Sin[2x]/x,{x,0,Infinity}]", "Log[3]/2"),
    ("Integrate[Sin[x]^2/x^2,{x,-Infinity,Infinity}]", "Pi"),
    ("Integrate[Sin[x]^4/x^4,{x,-Infinity,Infinity}]", "(2*Pi)/3"),
    ("Integrate[Sin[x]^2 Cos[x]/x^2,{x,0,Infinity}]", "Pi/4"),
    (
      "Integrate[Cos[x]/(16+x^4),{x,-Infinity,Infinity}]",
      "(Pi*(Cos[Sqrt[2]] + Sin[Sqrt[2]]))/(8*Sqrt[2]*E^Sqrt[2])",
    ),
    (
      "Integrate[Cos[2x]/(1+x^4),{x,0,Infinity}]",
      "(Pi*(Cos[Sqrt[2]] + Sin[Sqrt[2]]))/(2*Sqrt[2]*E^Sqrt[2])",
    ),
    (
      "Integrate[Cos[x]/(x^4+5x^2+4),{x,0,Infinity}]",
      "((-1 + 2*E)*Pi)/(12*E^2)",
    ),
    ("Integrate[Sin[x]/x,{x,-Infinity,Infinity}]", "Pi"),
    (
      "Integrate[Cos[Pi x]/(1-4x^2),{x,-Infinity,Infinity}]",
      "Pi/2",
    ),
    (
      "Integrate[c Cos[x]/(1+x^2),{x,-Infinity,Infinity}]",
      "(c*Pi)/E",
    ),
    (
      "Integrate[Cos[x+b]/(1+x^2),{x,-Infinity,Infinity}]",
      "(Pi*Cos[b])/E",
    ),
    (
      "Integrate[Sin[a x]^2/x^2,{x,0,Infinity},Assumptions->a>0]",
      "(a*Pi)/2",
    ),
    (
      "Integrate[Sin[a x]Cos[b x]/x,{x,0,Infinity},Assumptions->a>b>0]",
      "Pi/2",
    ),
    (
      "Integrate[Sin[a x]Sin[b x]/x^2,{x,0,Infinity},Assumptions->a>b>0]",
      "(b*Pi)/2",
    ),
    (
      "Integrate[Cos[x]/(a^2+x^2)^2,{x,-Infinity,Infinity},Assumptions->a>0]",
      "((1 + a)*Pi)/(2*a^3*E^a)",
    ),
    ("Integrate[Sinc[x]^3,{x,0,Infinity}]", "(3*Pi)/8"),
    ("Integrate[Sinc[x]^4,{x,-Infinity,Infinity}]", "(2*Pi)/3"),
    ("Integrate[Sinc[x]Sinc[x/3],{x,0,Infinity}]", "Pi/2"),
    (
      "Integrate[Sinc[x]Sinc[x/3]Sinc[x/5],{x,0,Infinity}]",
      "Pi/2",
    ),
    ("Integrate[1/(5+3Cos[x]),{x,0,Pi}]", "Pi/4"),
    ("Integrate[1/(5-3Cos[x])^2,{x,0,2Pi}]", "(5*Pi)/32"),
    ("Integrate[1/(5+4Cos[2x]),{x,0,Pi/2}]", "Pi/6"),
    ("Integrate[Cos[x]/(2+Cos[2x]),{x,0,2Pi}]", "0"),
    ("Integrate[Sin[x]/(2+Cos[x]),{x,0,2Pi}]", "0"),
    (
      "Integrate[Sin[x]^2/(a+b Cos[x]),{x,0,2Pi},Assumptions->a>b>0]",
      "(2*(a - Sqrt[a^2 - b^2])*Pi)/b^2",
    ),
    (
      "Integrate[1/(a+b Cos[x])^2,{x,0,2Pi},Assumptions->a>b>0]",
      "(2*a*Pi)/(a^2 - b^2)^(3/2)",
    ),
    (
      "Integrate[1/(a+b Cos[x])^3,{x,0,2Pi},Assumptions->a>b>0]",
      "((2*a^2 + b^2)*Pi)/(a^2 - b^2)^(5/2)",
    ),
    (
      "Integrate[Cos[2x]/(1-2a Cos[x]+a^2),{x,0,Pi},Assumptions->0<a<1]",
      "-((a^2*Pi)/(-1 + a^2))",
    ),
    (
      "Integrate[1/(a+Cos[x]),{x,-Pi,Pi},Assumptions->a>1]",
      "(2*Pi)/Sqrt[-1 + a^2]",
    ),
    (
      "Integrate[1/(a+Cos[x]),{x,0,2Pi},Assumptions->a<-1]",
      "(-2*Pi)/Sqrt[-1 + a^2]",
    ),
    (
      "Integrate[Log[a^2-2a Cos[x]+1],{x,0,Pi},Assumptions->a>1]",
      "2*Pi*Log[a]",
    ),
    (
      "Integrate[Log[a^2-2a Cos[x]+1],{x,0,Pi},Assumptions->0<a<1]",
      "0",
    ),
    (
      "Integrate[a/(1+a^2 x^2),{x,0,2},Assumptions->a>0]",
      "ArcTan[2*a]",
    ),
    ("Integrate[a Sin[x],{x,0,2Pi}]", "0"),
    ("Integrate[a Tan[x/2],{x,0,1}]", "-2*a*Log[Cos[1/2]]"),
  ]);
}

#[test]
fn messages_for_integrals_of_waves() {
  check_messages(&[]);
}

#[test]
fn integrals_and_quotients() {
  check(&[
    (
      "Integrate[(1+x)Cos[x]/(1+x^2),{x,-Infinity,Infinity}]",
      "Pi/E",
    ),
    ("Integrate[(1-Cos[2x])/x^2,{x,0,Infinity}]", "Pi"),
    (
      "Integrate[(1-Cos[a x])/x^2,{x,0,Infinity},Assumptions->a>0]",
      "(a*Pi)/2",
    ),
    (
      "Integrate[(1-Cos[x])/(x^2(1+x^2)),{x,0,Infinity}]",
      "Pi/(2*E)",
    ),
    ("Integrate[(1-Cos[x])/x^2,{x,0,Infinity}]", "Pi/2"),
    ("Integrate[(1-Cos[x])^2/x^4,{x,0,Infinity}]", "Pi/6"),
    ("Integrate[(1-E^(-x))^2/x^2,{x,0,Infinity}]", "Log[4]"),
    ("Integrate[(1-E^(-x^2))/x^2,{x,0,Infinity}]", "Sqrt[Pi]"),
    (
      "Integrate[(ArcTan[2x]-ArcTan[x])/x,{x,0,Infinity}]",
      "(Pi*Log[2])/2",
    ),
    (
      "Integrate[(Cos[a x]-Cos[b x])/x,{x,0,Infinity},Assumptions->a>0&&b>0]",
      "-Log[a/b]",
    ),
    ("Integrate[(Cos[x]-Cos[2x])/x,{x,0,Infinity}]", "Log[2]"),
    (
      "Integrate[(E^(-a x)-E^(-b x))/x,{x,0,Infinity},Assumptions->a>0&&b>0]",
      "-Log[a/b]",
    ),
    ("Integrate[(E^(-x)-Cos[x])/x,{x,0,Infinity}]", "0"),
    ("Integrate[(E^(-x)-E^(-2x))/x,{x,0,Infinity}]", "Log[2]"),
    ("Integrate[(Sqrt[x]-1)/Log[x],{x,0,1}]", "Log[3/2]"),
    ("Integrate[(x-1)/Log[x],{x,0,1}]", "Log[2]"),
    ("Integrate[(x-1)^2/Log[x]^2,{x,0,1}]", "Log[27/16]"),
    ("Integrate[(x-Sin[x])/x^3,{x,0,Infinity}]", "Pi/4"),
    ("Integrate[(x^2-1)/Log[x],{x,0,1}]", "Log[3]"),
    ("Integrate[(x^3-x)/Log[x],{x,0,1}]", "Log[2]"),
    (
      "Integrate[(x^a-1)/Log[x],{x,0,1},Assumptions->a>0]",
      "Log[1 + a]",
    ),
    ("Integrate[1/(1+E^x),{x,0,Infinity}]", "Log[2]"),
    ("Integrate[1/(1+Sin[x]^2),{x,0,2Pi}]", "Sqrt[2]*Pi"),
    (
      "Integrate[1/(1+Tan[x]^Pi),{x,0,Pi/2}]",
      "Integrate[(1 + Tan[x]^Pi)^(-1), {x, 0, Pi/2}]",
    ),
    (
      "Integrate[1/(1+a Cos[x]),{x,0,2Pi},Assumptions->0<a<1]",
      "(2*Pi)/Sqrt[1 - a^2]",
    ),
    ("Integrate[1/(1+x^3),{x,0,Infinity}]", "(2*Pi)/(3*Sqrt[3])"),
    ("Integrate[1/(1+x^6),{x,0,Infinity}]", "Pi/3"),
    ("Integrate[1/(2+Cos[x]),{x,0,2Pi}]", "(2*Pi)/Sqrt[3]"),
    ("Integrate[1/(2+Cos[x])^2,{x,0,2Pi}]", "(4*Pi)/(3*Sqrt[3])"),
    ("Integrate[1/(2+Cos[x]+Sin[x]),{x,0,2Pi}]", "Sqrt[2]*Pi"),
    ("Integrate[1/(3+2Cos[x]+Sin[x]),{x,0,2Pi}]", "Pi"),
    ("Integrate[1/(Sqrt[x](1+x)),{x,0,Infinity}]", "Pi"),
    (
      "Integrate[1/(a+Cos[x]),{x,0,2Pi},Assumptions->a>1]",
      "(2*Pi)/Sqrt[-1 + a^2]",
    ),
    (
      "Integrate[1/(a+Cos[x]),{x,0,Pi},Assumptions->a>1]",
      "Pi/Sqrt[-1 + a^2]",
    ),
    (
      "Integrate[1/(a+Cos[x])^2,{x,0,2Pi},Assumptions->a>1]",
      "(2*a*Pi)/(-1 + a^2)^(3/2)",
    ),
    (
      "Integrate[1/(a+Cos[x]^2),{x,0,Pi},Assumptions->a>0]",
      "Pi/Sqrt[a*(1 + a)]",
    ),
    (
      "Integrate[1/(a+Sin[x]),{x,0,2Pi},Assumptions->a>1]",
      "(2*Pi)/Sqrt[-1 + a^2]",
    ),
    (
      "Integrate[1/(a+Sin[x]^2),{x,0,Pi/2},Assumptions->a>0]",
      "Pi/(2*Sqrt[a*(1 + a)])",
    ),
    (
      "Integrate[1/(a+b Cos[x]),{x,0,2Pi},Assumptions->a>b>0]",
      "(2*Pi)/Sqrt[a^2 - b^2]",
    ),
    (
      "Integrate[1/(a+b Cos[x]),{x,0,Pi},Assumptions->a>b>0]",
      "Pi/Sqrt[a^2 - b^2]",
    ),
    ("Integrate[1/(x^2+1)^3,{x,-Infinity,Infinity}]", "(3*Pi)/8"),
    ("Integrate[1/Cosh[x],{x,-Infinity,Infinity}]", "Pi"),
    ("Integrate[1/Cosh[x]^2,{x,0,Infinity}]", "1"),
    ("Integrate[1/Sqrt[Log[1/x]],{x,0,1}]", "Sqrt[Pi]"),
    ("Integrate[ArcSin[x]^2,{x,0,1}]", "(-8 + Pi^2)/4"),
    ("Integrate[ArcTan[x],{x,0,1}]", "(Pi - Log[4])/4"),
    ("Integrate[ArcTan[x]/(1+x^2),{x,0,Infinity}]", "Pi^2/8"),
    ("Integrate[ArcTan[x]/x,{x,0,1}]", "Catalan"),
    ("Integrate[ArcTan[x]/x^2,{x,1,Infinity}]", "(Pi + Log[4])/4"),
    ("Integrate[ArcTan[x]Log[x]/x,{x,0,1}]", "-1/32*Pi^3"),
    ("Integrate[ArcTan[x^2]/x,{x,0,1}]", "Catalan/2"),
    ("Integrate[ArcTanh[x]/x,{x,0,1}]", "Pi^2/8"),
    ("Integrate[BesselJ[0,x],{x,0,Infinity}]", "1"),
    ("Integrate[BesselJ[1,x]/x,{x,0,Infinity}]", "1"),
    ("Integrate[BesselK[0,x],{x,0,Infinity}]", "Pi/2"),
    ("Integrate[CosIntegral[x],{x,0,Infinity}]", "0"),
    ("Integrate[Cos[2x]/(4+x^2),{x,0,Infinity}]", "Pi/(4*E^4)"),
    ("Integrate[Cos[2x]/(5-4Cos[x]),{x,0,Pi}]", "Pi/12"),
    (
      "Integrate[Cos[2x]/Cosh[x],{x,0,Infinity}]",
      "(Pi*Sech[Pi])/2",
    ),
    (
      "Integrate[Cos[3x]/(1+x^2),{x,-Infinity,Infinity}]",
      "Pi/E^3",
    ),
    ("Integrate[Cos[3x]/(5-4Cos[x]),{x,0,2Pi}]", "Pi/12"),
    ("Integrate[Cos[Sin[x]],{x,0,Pi}]", "Pi*BesselJ[0, 1]"),
    (
      "Integrate[Cos[a x]/(1+x^2),{x,-Infinity,Infinity},Assumptions->a>0]",
      "Pi/E^a",
    ),
    (
      "Integrate[Cos[a x]/(1+x^2),{x,0,Infinity},Assumptions->Element[a,Reals]]",
      "Pi/(2*E^Abs[a])",
    ),
    (
      "Integrate[Cos[a x]/(1+x^2),{x,0,Infinity}]",
      "ConditionalExpression[Pi/(2*E^Abs[a]), Element[a, Reals]]",
    ),
    (
      "Integrate[Cos[a x]/(1+x^2)^2,{x,-Infinity,Infinity},Assumptions->a>0]",
      "((1 + a)*Pi)/(2*E^a)",
    ),
    (
      "Integrate[Cos[a x]/(b^2+x^2),{x,0,Infinity},Assumptions->a>0&&b>0]",
      "Pi/(2*b*E^(a*b))",
    ),
    (
      "Integrate[Cos[a x]/Cosh[x],{x,0,Infinity},Assumptions->a>0]",
      "(Pi*Sech[(a*Pi)/2])/2",
    ),
    (
      "Integrate[Cos[x-1]/(1+x^2),{x,-Infinity,Infinity}]",
      "(Pi*Cos[1])/E",
    ),
    (
      "Integrate[Cos[x]/((1+x^2)(4+x^2)),{x,-Infinity,Infinity}]",
      "((-1 + 2*E)*Pi)/(6*E^2)",
    ),
    ("Integrate[Cos[x]/(1+x^2),{x,-Infinity,Infinity}]", "Pi/E"),
    ("Integrate[Cos[x]/(1+x^2),{x,0,Infinity}]", "Pi/(2*E)"),
    ("Integrate[Cos[x]/(1+x^2)^2,{x,-Infinity,Infinity}]", "Pi/E"),
    (
      "Integrate[Cos[x]/(1+x^2)^3,{x,-Infinity,Infinity}]",
      "(7*Pi)/(8*E)",
    ),
    (
      "Integrate[Cos[x]/(1+x^4),{x,-Infinity,Infinity}]",
      "(Pi*(Cos[1/Sqrt[2]] + Sin[1/Sqrt[2]]))/(Sqrt[2]*E^(1/Sqrt[2]))",
    ),
    (
      "Integrate[Cos[x]/(1-2a Cos[x]+a^2),{x,0,2Pi},Assumptions->0<a<1]",
      "(-2*a*Pi)/(-1 + a^2)",
    ),
    (
      "Integrate[Cos[x]/(2+x^2),{x,-Infinity,Infinity}]",
      "Pi/(Sqrt[2]*E^Sqrt[2])",
    ),
    (
      "Integrate[Cos[x]/(4+x^4),{x,-Infinity,Infinity}]",
      "(Pi*(Cos[1] + Sin[1]))/(4*E)",
    ),
    ("Integrate[Cos[x]/(5-4Cos[x]),{x,0,2Pi}]", "Pi/3"),
    (
      "Integrate[Cos[x]/(9+4x^2),{x,0,Infinity}]",
      "Pi/(12*E^(3/2))",
    ),
  ]);
}

#[test]
fn integrals_and_quotients_2() {
  check(&[
    (
      "Integrate[Cos[x]/(a+Cos[x]),{x,0,2Pi},Assumptions->a>1]",
      "(2 - (2*a)/Sqrt[-1 + a^2])*Pi",
    ),
    (
      "Integrate[Cos[x]/(a^2+x^2),{x,-Infinity,Infinity},Assumptions->a>0]",
      "Pi/(a*E^a)",
    ),
    (
      "Integrate[Cos[x]/(x^2+2x+2),{x,-Infinity,Infinity}]",
      "(Pi*Cos[1])/E",
    ),
    ("Integrate[Cos[x]/Sqrt[x],{x,0,Infinity}]", "Sqrt[Pi/2]"),
    (
      "Integrate[Cos[x]Cos[2x]/(1+x^2),{x,-Infinity,Infinity}]",
      "((1 + E^2)*Pi)/(2*E^3)",
    ),
    ("Integrate[Cos[x]^10,{x,0,2Pi}]", "(63*Pi)/128"),
    ("Integrate[Cos[x]^2/(5+3Sin[x]),{x,0,2Pi}]", "(2*Pi)/9"),
    ("Integrate[Cos[x^2],{x,-Infinity,Infinity}]", "Sqrt[Pi/2]"),
    (
      "Integrate[E^(-2x)Log[x],{x,0,Infinity}]",
      "(-EulerGamma - Log[2])/2",
    ),
    ("Integrate[E^(-2x)Sin[x]/x,{x,0,Infinity}]", "ArcTan[1/2]"),
    (
      "Integrate[E^(-a x)Log[x],{x,0,Infinity},Assumptions->a>0]",
      "-((EulerGamma + Log[a])/a)",
    ),
    (
      "Integrate[E^(-a x)Sin[x]/x,{x,0,Infinity},Assumptions->a>0]",
      "ArcTan[a^(-1)]",
    ),
    ("Integrate[E^(-x)(1-Cos[x])/x,{x,0,Infinity}]", "Log[2]/2"),
    ("Integrate[E^(-x)/Sqrt[x],{x,0,Infinity}]", "Sqrt[Pi]"),
    ("Integrate[E^(-x)BesselJ[0,x],{x,0,Infinity}]", "1/Sqrt[2]"),
    ("Integrate[E^(-x)Cos[x],{x,0,Infinity}]", "1/2"),
    ("Integrate[E^(-x)Log[x],{x,0,Infinity}]", "-EulerGamma"),
    (
      "Integrate[E^(-x)Log[x]/Sqrt[x],{x,0,Infinity}]",
      "-(Sqrt[Pi]*(EulerGamma + Log[4]))",
    ),
    (
      "Integrate[E^(-x)Log[x]^2,{x,0,Infinity}]",
      "EulerGamma^2 + Pi^2/6",
    ),
    (
      "Integrate[E^(-x)Log[x]^3,{x,0,Infinity}]",
      "-EulerGamma^3 - (EulerGamma*Pi^2)/2 - 2*Zeta[3]",
    ),
    ("Integrate[E^(-x)Sin[2x]/x,{x,0,Infinity}]", "ArcTan[2]"),
    ("Integrate[E^(-x)Sin[x]/x,{x,0,Infinity}]", "Pi/4"),
    ("Integrate[E^(-x)Sin[x]^2/x,{x,0,Infinity}]", "Log[5]/4"),
    (
      "Integrate[E^(-x)Sin[x]^2/x^2,{x,0,Infinity}]",
      "ArcTan[2] - Log[5]/4",
    ),
    (
      "Integrate[E^(-x^2)Cos[2 a x],{x,0,Infinity}]",
      "Sqrt[Pi]/(2*E^a^2)",
    ),
    (
      "Integrate[E^(-x^2)Cos[x],{x,-Infinity,Infinity}]",
      "Sqrt[Pi]/E^(1/4)",
    ),
    (
      "Integrate[E^(-x^2)Log[x],{x,0,Infinity}]",
      "-1/4*(Sqrt[Pi]*(EulerGamma + Log[4]))",
    ),
    (
      "Integrate[E^(-x^2-1/x^2),{x,0,Infinity}]",
      "Sqrt[Pi]/(2*E^2)",
    ),
    (
      "Integrate[E^(I a x)/(1+x^2),{x,-Infinity,Infinity},Assumptions->a>0]",
      "Pi/E^a",
    ),
    ("Integrate[E^(I x)/(1+x^2),{x,-Infinity,Infinity}]", "Pi/E"),
    ("Integrate[E^Cos[x],{x,0,2Pi}]", "2*Pi*BesselI[0, 1]"),
    ("Integrate[EllipticE[x],{x,0,1}]", "4/3"),
    ("Integrate[EllipticE[x^2],{x,0,1}]", "1/2 + Catalan"),
    ("Integrate[EllipticK[x],{x,0,1}]", "2"),
    ("Integrate[EllipticK[x]/Sqrt[x],{x,0,1}]", "4*Catalan"),
    ("Integrate[EllipticK[x^2],{x,0,1}]", "2*Catalan"),
    ("Integrate[Erfc[x],{x,0,Infinity}]", "1/Sqrt[Pi]"),
    ("Integrate[Log[(1+x)/(1-x)]/x,{x,0,1}]", "Pi^2/4"),
    ("Integrate[Log[1+Cos[x]],{x,0,Pi}]", "-(Pi*Log[2])"),
    ("Integrate[Log[1+E^(-x)],{x,0,Infinity}]", "Pi^2/12"),
    ("Integrate[Log[1+x],{x,0,1}]", "-1 + 2*Log[2]"),
    ("Integrate[Log[1+x]/x^2,{x,1,2}]", "3*Log[2] - (3*Log[3])/2"),
    ("Integrate[Log[1+x]Log[x]/x,{x,0,1}]", "(-3*Zeta[3])/4"),
    ("Integrate[Log[1+x]^2/x,{x,0,1}]", "Zeta[3]/4"),
    ("Integrate[Log[1+x^2]/x,{x,0,1}]", "Pi^2/24"),
    ("Integrate[Log[1+x^2]/x^2,{x,0,Infinity}]", "Pi"),
    ("Integrate[Log[1+x^3]/x,{x,0,1}]", "Pi^2/36"),
    ("Integrate[Log[1-Cos[x]],{x,0,Pi}]", "-(Pi*Log[2])"),
    ("Integrate[Log[1-E^(-x)],{x,0,Infinity}]", "-1/6*Pi^2"),
    ("Integrate[Log[1-x]/x,{x,0,1}]", "-1/6*Pi^2"),
    ("Integrate[Log[1-x]/x^(1/2),{x,0,1}]", "-4 + Log[16]"),
    ("Integrate[Log[1-x]Log[x]^2/x,{x,0,1}]", "-1/45*Pi^4"),
    ("Integrate[Log[1-x]^2,{x,0,1}]", "2"),
    ("Integrate[Log[1-x]^2/x,{x,0,1}]", "2*Zeta[3]"),
    ("Integrate[Log[1-x^2]/x,{x,0,1}]", "-1/12*Pi^2"),
    ("Integrate[Log[1/x]^(1/2),{x,0,1}]", "Sqrt[Pi]/2"),
    (
      "Integrate[Log[2+Cos[x]],{x,0,Pi}]",
      "Pi*Log[(2 + Sqrt[3])/2]",
    ),
    ("Integrate[Log[Cos[x]],{x,0,Pi/2}]", "-1/2*(Pi*Log[2])"),
    ("Integrate[Log[Log[1/x]],{x,0,1}]", "-EulerGamma"),
    ("Integrate[Log[Sin[x]],{x,0,Pi}]", "-(Pi*Log[2])"),
    ("Integrate[Log[Tanh[x]],{x,0,Infinity}]", "-1/8*Pi^2"),
    (
      "Integrate[Log[a+Cos[x]],{x,0,Pi},Assumptions->a>1]",
      "Pi*Log[(a + Sqrt[-1 + a^2])/2]",
    ),
    (
      "Integrate[Log[x] Log[1+x],{x,0,1}]",
      "2 - Pi^2/12 - 2*Log[2]",
    ),
    ("Integrate[Log[x] Log[1-x],{x,0,1}]", "2 - Pi^2/6"),
    ("Integrate[Log[x] Log[1-x]/x,{x,0,1}]", "Zeta[3]"),
    (
      "Integrate[Log[x]/((1+x)(4+x)),{x,0,Infinity}]",
      "(2*Log[2]^2)/3",
    ),
    (
      "Integrate[Log[x]/(1+4x^2),{x,0,Infinity}]",
      "-1/4*(Pi*Log[2])",
    ),
    ("Integrate[Log[x]/(1+x),{x,0,1}]", "-1/12*Pi^2"),
    ("Integrate[Log[x]/(1+x)^2,{x,0,1}]", "-Log[2]"),
    ("Integrate[Log[x]/(1+x)^2,{x,0,Infinity}]", "0"),
    ("Integrate[Log[x]/(1+x^2),{x,0,1}]", "-Catalan"),
    ("Integrate[Log[x]/(1+x^2),{x,0,Infinity}]", "0"),
    ("Integrate[Log[x]/(1+x^2)^2,{x,0,Infinity}]", "-1/4*Pi"),
    ("Integrate[Log[x]/(1+x^3),{x,0,Infinity}]", "(-2*Pi^2)/27"),
    ("Integrate[Log[x]/(1-x),{x,0,1}]", "-1/6*Pi^2"),
    ("Integrate[Log[x]/(1-x^2),{x,0,1}]", "-1/8*Pi^2"),
    ("Integrate[Log[x]/(4+x^2),{x,0,Infinity}]", "(Pi*Log[2])/4"),
    ("Integrate[Log[x]/(9+x^2),{x,0,Infinity}]", "(Pi*Log[3])/6"),
    ("Integrate[Log[x]/(Sqrt[x](1+x)),{x,0,1}]", "-4*Catalan"),
    ("Integrate[Log[x]/(Sqrt[x](1-x)),{x,0,1}]", "-1/2*Pi^2"),
  ]);
}

#[test]
fn integrals_and_quotients_3() {
  check(&[
    (
      "Integrate[Log[x]/(a^2+x^2),{x,0,Infinity},Assumptions->a>0]",
      "(Pi*Log[a])/(2*a)",
    ),
    ("Integrate[Log[x]/(x^2+x+1),{x,0,Infinity}]", "0"),
    ("Integrate[Log[x]/(x^2-1),{x,0,Infinity}]", "Pi^2/4"),
    ("Integrate[Log[x]/Sqrt[x],{x,0,1}]", "-4"),
    ("Integrate[Log[x]Log[Log[1/x]],{x,0,1}]", "-1 + EulerGamma"),
    ("Integrate[Log[x]^2/(1+x),{x,0,1}]", "(3*Zeta[3])/2"),
    ("Integrate[Log[x]^2/(1+x)^2,{x,0,1}]", "Pi^2/6"),
    ("Integrate[Log[x]^2/(1+x)^2,{x,0,Infinity}]", "Pi^2/3"),
    ("Integrate[Log[x]^2/(1+x^2),{x,0,Infinity}]", "Pi^3/8"),
    ("Integrate[Log[x]^2/(1-x),{x,0,1}]", "2*Zeta[3]"),
    ("Integrate[Log[x]^3,{x,0,1}]", "-6"),
    ("Integrate[Log[x]^3/(1+x),{x,0,1}]", "(-7*Pi^4)/120"),
    ("Integrate[Log[x]^4/(1+x^2),{x,0,Infinity}]", "(5*Pi^5)/32"),
    ("Integrate[PolyLog[2,-x],{x,0,1}]", "-1 - Pi^2/12 + Log[4]"),
    ("Integrate[PolyLog[2,x],{x,0,1}]", "-1 + Pi^2/6"),
    ("Integrate[PolyLog[2,x]/x,{x,0,1}]", "Zeta[3]"),
    ("Integrate[PolyLog[2,x]Log[x],{x,0,1}]", "3 - Pi^2/3"),
    ("Integrate[PolyLog[3,x],{x,0,1}]", "1 - Pi^2/6 + Zeta[3]"),
    ("Integrate[Sin[2x]Cos[x]/x,{x,0,Infinity}]", "Pi/2"),
    ("Integrate[Sin[Pi x]/(x(1-x^2)),{x,0,Infinity}]", "Pi"),
    (
      "Integrate[Sin[a x]/Sinh[x],{x,0,Infinity},Assumptions->a>0]",
      "(Pi*Tanh[(a*Pi)/2])/2",
    ),
    (
      "Integrate[Sin[a x]/x,{x,0,Infinity},Assumptions->a>0]",
      "Pi/2",
    ),
    ("Integrate[Sin[x]/(1+x^2),{x,-Infinity,Infinity}]", "0"),
    (
      "Integrate[Sin[x]/(E^(2Pi x)-1),{x,0,Infinity}]",
      "(-2 + Coth[1/2])/4",
    ),
    (
      "Integrate[Sin[x]/(E^x+1),{x,0,Infinity}]",
      "(1 - Pi*Csch[Pi])/2",
    ),
    (
      "Integrate[Sin[x]/(E^x-1),{x,0,Infinity}]",
      "(-1 + Pi*Coth[Pi])/2",
    ),
    (
      "Integrate[Sin[x]/(x(1+x^2)),{x,0,Infinity}]",
      "((-1 + E)*Pi)/(2*E)",
    ),
    (
      "Integrate[Sin[x]/(x(1+x^2)^2),{x,0,Infinity}]",
      "((-3 + 2*E)*Pi)/(4*E)",
    ),
    (
      "Integrate[Sin[x]/(x(4+x^2)),{x,0,Infinity}]",
      "(Pi*Sinh[1])/(4*E)",
    ),
    (
      "Integrate[Sin[x]/(x^2+2x+2),{x,-Infinity,Infinity}]",
      "-((Pi*Sin[1])/E)",
    ),
    (
      "Integrate[Sin[x]/Sinh[x],{x,0,Infinity}]",
      "(Pi*Tanh[Pi/2])/2",
    ),
    ("Integrate[Sin[x]/Sqrt[x],{x,0,Infinity}]", "Sqrt[Pi/2]"),
    ("Integrate[Sin[x]/x,{x,0,Infinity}]", "Pi/2"),
    ("Integrate[Sin[x]Cos[2x]/x,{x,0,Infinity}]", "0"),
    ("Integrate[Sin[x]Cos[x]/x,{x,0,Infinity}]", "Pi/4"),
    ("Integrate[Sin[x]Log[Sin[x]],{x,0,Pi/2}]", "-1 + Log[2]"),
    ("Integrate[Sin[x]Sin[2x]/x,{x,0,Infinity}]", "Log[3]/2"),
    ("Integrate[Sin[x]Sin[2x]/x^2,{x,0,Infinity}]", "Pi/2"),
    (
      "Integrate[Sin[x]^(3/2)Cos[x]^(1/2),{x,0,Pi/2}]",
      "Pi/(4*Sqrt[2])",
    ),
    ("Integrate[Sin[x]^2 Cos[x]/x^2,{x,0,Infinity}]", "Pi/4"),
    (
      "Integrate[Sin[x]^2/(1+x^2),{x,-Infinity,Infinity}]",
      "(Pi*Sinh[1])/E",
    ),
    (
      "Integrate[Sin[x]^2/(1+x^2),{x,0,Infinity}]",
      "(Pi*Sinh[1])/(2*E)",
    ),
    ("Integrate[Sin[x]^2/(5+4Cos[x]),{x,0,2Pi}]", "Pi/4"),
    (
      "Integrate[Sin[x]^2/(x^2(1+x^2)),{x,0,Infinity}]",
      "((1 + E^(-2))*Pi)/4",
    ),
    ("Integrate[Sin[x]^2/x^2,{x,-Infinity,Infinity}]", "Pi"),
    ("Integrate[Sin[x]^3/x,{x,0,Infinity}]", "Pi/4"),
    ("Integrate[Sin[x]^3/x^2,{x,0,Infinity}]", "(3*Log[3])/4"),
    ("Integrate[Sin[x]^3/x^3,{x,0,Infinity}]", "(3*Pi)/8"),
    ("Integrate[Sin[x]^4 Cos[x]^4,{x,0,2Pi}]", "(3*Pi)/64"),
    ("Integrate[Sin[x]^4/x^2,{x,0,Infinity}]", "Pi/4"),
    ("Integrate[Sin[x]^4/x^4,{x,-Infinity,Infinity}]", "(2*Pi)/3"),
    ("Integrate[Sin[x]^4/x^4,{x,0,Infinity}]", "Pi/3"),
    ("Integrate[Sin[x]^5/x,{x,0,Infinity}]", "(3*Pi)/16"),
    ("Integrate[Sin[x]^5/x^3,{x,0,Infinity}]", "(5*Pi)/32"),
    ("Integrate[Sin[x]^5/x^5,{x,0,Infinity}]", "(115*Pi)/384"),
    ("Integrate[Sin[x]^6,{x,0,Pi/2}]", "(5*Pi)/32"),
    ("Integrate[Sin[x]^6/x^6,{x,0,Infinity}]", "(11*Pi)/40"),
    ("Integrate[Sin[x]^7,{x,0,Pi}]", "32/35"),
    (
      "Integrate[Sin[x]^a,{x,0,Pi/2},Assumptions->a>0]",
      "(Sqrt[Pi]*Gamma[(1 + a)/2])/(2*Gamma[1 + a/2])",
    ),
    ("Integrate[Sin[x^2],{x,0,Infinity}]", "Sqrt[Pi/2]/2"),
    ("Integrate[Sqrt[x(1-x)],{x,0,1}]", "Pi/8"),
    ("Integrate[Sqrt[x] Log[x],{x,0,1}]", "-4/9"),
    ("Integrate[Sqrt[x]/(1+x^2),{x,0,Infinity}]", "Pi/Sqrt[2]"),
    (
      "Integrate[Sqrt[x]/(E^x-1),{x,0,Infinity}]",
      "(Sqrt[Pi]*Zeta[3/2])/2",
    ),
    (
      "Integrate[Sqrt[x]E^(-x)Log[x],{x,0,Infinity}]",
      "-1/2*(Sqrt[Pi]*(-2 + EulerGamma + Log[4]))",
    ),
    ("Integrate[Tan[x]^(1/3),{x,0,Pi/2}]", "Pi/Sqrt[3]"),
    ("Integrate[x ArcSin[x],{x,0,1}]", "Pi/8"),
    ("Integrate[x ArcTan[x],{x,0,1}]", "(-2 + Pi)/4"),
    ("Integrate[x BesselK[0,x],{x,0,Infinity}]", "1"),
    ("Integrate[x E^(-x)/(1+E^(-x)),{x,0,Infinity}]", "Pi^2/12"),
    ("Integrate[x E^(-x)/(1-E^(-x)),{x,0,Infinity}]", "Pi^2/6"),
    ("Integrate[x E^(-x)/Sinh[x],{x,0,Infinity}]", "Pi^2/12"),
    ("Integrate[x E^(-x)Log[x],{x,0,Infinity}]", "1 - EulerGamma"),
    ("Integrate[x E^(-x)Sin[x],{x,0,Infinity}]", "1/2"),
    ("Integrate[x E^x,{x,0,1}]", "1"),
    ("Integrate[x E^x/(E^x+1)^2,{x,0,Infinity}]", "Log[2]"),
    ("Integrate[x Log[1-E^(-x)],{x,0,Infinity}]", "-Zeta[3]"),
    ("Integrate[x Log[1-x]Log[x],{x,0,1}]", "1 - Pi^2/12"),
    ("Integrate[x Log[x]/(1+x),{x,0,1}]", "-1 + Pi^2/12"),
    ("Integrate[x Log[x]/(1+x^2),{x,0,1}]", "-1/48*Pi^2"),
  ]);
}

#[test]
fn integrals_and_quotients_4() {
  check(&[
    ("Integrate[x Log[x]/(1+x^3),{x,0,Infinity}]", "(2*Pi^2)/27"),
    ("Integrate[x Log[x]/(1-x^2),{x,0,1}]", "-1/24*Pi^2"),
    ("Integrate[x PolyLog[2,x],{x,0,1}]", "-3/8 + Pi^2/12"),
    (
      "Integrate[x Sin[a x]/(b^2+x^2),{x,0,Infinity},Assumptions->a>0&&b>0]",
      "Pi/(2*E^(a*b))",
    ),
    ("Integrate[x Sin[x],{x,0,Pi}]", "Pi"),
    ("Integrate[x Sin[x]/(1+x^2),{x,-Infinity,Infinity}]", "Pi/E"),
    ("Integrate[x Sin[x]/(1+x^2),{x,0,Infinity}]", "Pi/(2*E)"),
    (
      "Integrate[x Sin[x]/(1+x^4),{x,-Infinity,Infinity}]",
      "(Pi*Sin[1/Sqrt[2]])/E^(1/Sqrt[2])",
    ),
    ("Integrate[x Sin[x]/(4+x^2)^2,{x,0,Infinity}]", "Pi/(8*E^2)"),
    ("Integrate[x/(1+Cos[x]),{x,0,Pi/2}]", "Pi/2 - Log[2]"),
    ("Integrate[x/(1+Sin[x]),{x,0,Pi}]", "Pi"),
    ("Integrate[x/(1+x^3),{x,0,Infinity}]", "(2*Pi)/(3*Sqrt[3])"),
    ("Integrate[x/(E^(2x)+1),{x,0,Infinity}]", "Pi^2/48"),
    ("Integrate[x/(E^(2x)-1),{x,0,Infinity}]", "Pi^2/24"),
    ("Integrate[x/(E^x+1),{x,0,Infinity}]", "Pi^2/12"),
    ("Integrate[x/Cosh[x],{x,0,Infinity}]", "2*Catalan"),
    ("Integrate[x/Cosh[x]^2,{x,0,Infinity}]", "Log[2]"),
    ("Integrate[x/Sinh[x],{x,0,Infinity}]", "Pi^2/4"),
    ("Integrate[x^2 ArcTan[x],{x,0,1}]", "(-2 + Pi + Log[4])/12"),
    ("Integrate[x^2 Cos[x]/(1+x^2)^2,{x,0,Infinity}]", "0"),
    (
      "Integrate[x^2 E^(-x^2)Log[x],{x,0,Infinity}]",
      "-1/8*(Sqrt[Pi]*(-2 + EulerGamma + Log[4]))",
    ),
    ("Integrate[x^2 E^x Sin[x],{x,0,1}]", "1/2"),
    ("Integrate[x^2 E^x/(E^x+1)^2,{x,0,Infinity}]", "Pi^2/6"),
    ("Integrate[x^2 E^x/(E^x-1)^2,{x,0,Infinity}]", "Pi^2/3"),
    ("Integrate[x^2 Log[x],{x,0,1}]", "-1/9"),
    ("Integrate[x^2 Log[x]/(1+x^2),{x,0,1}]", "-1 + Catalan"),
    ("Integrate[x^2/(1+x^2),{x,0,1}]", "1 - Pi/4"),
    ("Integrate[x^2/(E^x+1),{x,0,Infinity}]", "(3*Zeta[3])/2"),
    ("Integrate[x^2/(E^x-1),{x,0,Infinity}]", "2*Zeta[3]"),
    (
      "Integrate[x^2/(x^4+x^2+1),{x,-Infinity,Infinity}]",
      "Pi/Sqrt[3]",
    ),
    ("Integrate[x^2/Cosh[x]^2,{x,0,Infinity}]", "Pi^2/12"),
    ("Integrate[x^2/Sinh[x]^2,{x,0,Infinity}]", "Pi^2/6"),
    ("Integrate[x^3 Sin[x]/(1+x^2)^2,{x,0,Infinity}]", "Pi/(4*E)"),
    ("Integrate[x^3(1-x)^4,{x,0,1}]", "1/280"),
    ("Integrate[x^3/(E^x+1),{x,0,Infinity}]", "(7*Pi^4)/120"),
    ("Integrate[x^4 E^x/(E^x-1)^2,{x,0,Infinity}]", "(4*Pi^4)/15"),
    ("Integrate[x^x,{x,0,1}]", "Integrate[x^x, {x, 0, 1}]"),
    (
      "Integrate[x^2 Log[x]^3/(1+x),{x,0,1}]",
      "45/8 - (7*Pi^4)/120",
    ),
  ]);
}

// Split from `integrals_and_quotients_4` so each test stays well within the
// per-test timeout: the logarithmic integrals below are slow.
#[test]
fn integrals_and_quotients_8() {
  check(&[
    ("Integrate[(1-x)Log[x]/(1+x),{x,0,1}]", "1 - Pi^2/6"),
    (
      "Integrate[Log[x]^2/(1+x+x^2),{x,0,Infinity}]",
      "(16*Pi^3)/(81*Sqrt[3])",
    ),
    (
      "Integrate[Log[x]^2/(x^2+4),{x,0,Infinity}]",
      "(Pi^3 + 4*Pi*Log[2]^2)/16",
    ),
    ("Integrate[Log[x]^3/(x^2+1),{x,0,Infinity}]", "0"),
    ("Integrate[Log[x]/(x+2)^2,{x,0,Infinity}]", "Log[2]/2"),
    (
      "Integrate[Log[x]/(x+2)^3,{x,0,Infinity}]",
      "(-1 + Log[2])/8",
    ),
    ("Integrate[Log[x]^2/(x+1)^3,{x,0,Infinity}]", "Pi^2/6"),
    (
      "Integrate[Log[x]/(a+x)^2,{x,0,Infinity},Assumptions->a>0]",
      "Log[a]/a",
    ),
    (
      "Integrate[Log[x]/((x+1)(x+2)),{x,0,Infinity}]",
      "Log[2]^2/2",
    ),
    (
      "Integrate[Log[x]/((x+1)(x^2+1)),{x,0,Infinity}]",
      "-1/16*Pi^2",
    ),
    (
      "Integrate[x E^(-x^2)Log[x],{x,0,Infinity}]",
      "-1/4*EulerGamma",
    ),
    ("Integrate[x^3/(E^(2x)-1),{x,0,Infinity}]", "Pi^4/240"),
    (
      "Integrate[x^3/(E^(a x)-1),{x,0,Infinity},Assumptions->a>0]",
      "Pi^4/(15*a^4)",
    ),
    ("Integrate[x/(E^x-1)^2 E^x x,{x,0,Infinity}]", "Pi^2/3"),
    ("Integrate[1/(E^x+E^(-x)),{x,0,Infinity}]", "Pi/4"),
    (
      "Integrate[x Tanh[x]E^(-x),{x,0,Infinity}]",
      "-1 + 2*Catalan",
    ),
    ("Integrate[x(1-Tanh[x]),{x,0,Infinity}]", "Pi^2/24"),
    ("Integrate[1-Tanh[x],{x,0,Infinity}]", "Log[2]"),
    ("Integrate[x(Coth[x]-1),{x,0,Infinity}]", "Pi^2/12"),
    ("Integrate[Sech[x]^3,{x,0,Infinity}]", "Pi/4"),
    (
      "Integrate[Sin[x]/(E^(2x)-1),{x,0,Infinity}]",
      "(-2 + Pi*Coth[Pi/2])/4",
    ),
    (
      "Integrate[Sin[2x]/(E^x-1),{x,0,Infinity}]",
      "(-1 + 2*Pi*Coth[2*Pi])/4",
    ),
    ("Integrate[(Cos[x]-E^(-x))/x,{x,0,Infinity}]", "0"),
    ("Integrate[(E^(-x)-E^(-3x))/x,{x,0,Infinity}]", "Log[3]"),
    (
      "Integrate[(E^(-x)-E^(-3x))^2/x^2,{x,0,Infinity}]",
      "Log[729/256]",
    ),
    (
      "Integrate[(1-Cos[x])E^(-x)/x^2,{x,0,Infinity}]",
      "(Pi - Log[4])/4",
    ),
    (
      "Integrate[Sin[x]Sin[2x]E^(-x)/x,{x,0,Infinity}]",
      "Log[5]/4",
    ),
    ("Integrate[(Sin[x]-x Cos[x])/x^3,{x,0,Infinity}]", "Pi/4"),
    ("Integrate[(Sin[x]-x Cos[x])^2/x^4,{x,0,Infinity}]", "Pi/6"),
    ("Integrate[(Sin[2x]-2Sin[x])/x^2,{x,0,Infinity}]", "-Log[4]"),
    ("Integrate[(x^2-x)/Log[x],{x,0,1}]", "Log[3/2]"),
    ("Integrate[(x^3-3x+2)/Log[x]^2,{x,0,1}]", "Log[4]"),
    (
      "Integrate[(x^a-x^b)/Log[x],{x,0,1},Assumptions->a>0&&b>0]",
      "Log[(1 + a)/(1 + b)]",
    ),
    ("Integrate[x^2/Sqrt[Log[1/x]],{x,0,1}]", "Sqrt[Pi/3]"),
    ("Integrate[Sqrt[-Log[x]],{x,0,1}]", "Sqrt[Pi]/2"),
    ("Integrate[(-Log[x])^(3/2),{x,0,1}]", "(3*Sqrt[Pi])/4"),
    ("Integrate[Log[-Log[x]],{x,0,1}]", "-EulerGamma"),
  ]);
}

// Split from `integrals_and_quotients_8` for the same reason.
#[test]
fn integrals_and_quotients_9() {
  check(&[
    (
      "Integrate[Log[1+x^2]Log[x],{x,0,1}]",
      "4 - 2*Catalan - Pi/2 - Log[2]",
    ),
    ("Integrate[Log[1-x^2]Log[x]/x,{x,0,1}]", "Zeta[3]/4"),
    ("Integrate[Log[1+Sqrt[x]],{x,0,1}]", "1/2"),
    (
      "Integrate[x ArcTan[x]Log[x],{x,0,1}]",
      "(6 - 4*Catalan - Pi)/8",
    ),
    ("Integrate[ArcTanh[x]Log[x],{x,0,1}]", "Pi^2/24 - Log[2]"),
  ]);
}

// On its own: it takes several seconds, and together with the integrals above
// it ran into the time limit of a test.
#[test]
fn integral_of_a_logarithm_over_a_linear_quotient() {
  check(&[("Integrate[(1-x)Log[x]/(1+x),{x,0,1}]", "1 - Pi^2/6")]);
}

#[test]
fn integrals_and_quotients_5() {
  check(&[
    ("Integrate[ArcTanh[x],{x,0,1}]", "Log[2]"),
    ("Integrate[x EllipticK[x],{x,0,1}]", "10/9"),
    ("Integrate[EllipticE[x]/Sqrt[x],{x,0,1}]", "1 + 2*Catalan"),
    ("Integrate[PolyLog[2,x^2],{x,0,1}]", "-4 + Pi^2/6 + Log[16]"),
    ("Integrate[Log[x](1-x)^3,{x,0,1}]", "-25/48"),
    ("Integrate[Tan[x]^(1/2),{x,0,Pi/2}]", "Pi/Sqrt[2]"),
    (
      "Integrate[Sin[x]^(5/2)Cos[x]^(3/2),{x,0,Pi/2}]",
      "(3*Pi)/(32*Sqrt[2])",
    ),
    ("Integrate[Log[Coth[x]],{x,0,Infinity}]", "Pi^2/8"),
    (
      "Integrate[x Log[Tanh[x]],{x,0,Infinity}]",
      "(-7*Zeta[3])/16",
    ),
    ("Integrate[Log[1+E^(-2x)],{x,0,Infinity}]", "Pi^2/24"),
    (
      "Integrate[(ArcTan[3x]-ArcTan[x])/x,{x,0,Infinity}]",
      "(Pi*Log[3])/2",
    ),
    (
      "Integrate[(ArcTan[a x]-ArcTan[b x])/x,{x,0,Infinity},Assumptions->a>0&&b>0]",
      "(Pi*Log[a/b])/2",
    ),
    ("Integrate[(Tanh[2x]-Tanh[x])/x,{x,0,Infinity}]", "Log[2]"),
    ("Integrate[1/(1+x^2),{x,0,1}]", "Pi/4"),
    ("Integrate[x^2/(1+x^2)^2,{x,0,1}]", "(-2 + Pi)/8"),
    (
      "Integrate[(1+E^(-x))/x,{x,0,Infinity}]",
      "Integrate[(1 + E^(-x))/x, {x, 0, Infinity}]",
    ),
    (
      "Integrate[Cos[x]E^(-x)/x,{x,0,Infinity}]",
      "Integrate[Cos[x]/(E^x*x), {x, 0, Infinity}]",
    ),
    ("Integrate[x/(E^x-E^(-x)),{x,0,Infinity}]", "Pi^2/8"),
    ("PolyGamma[0,1/2]", "PolyGamma[0, 1/2]"),
    ("PolyGamma[2,1]", "PolyGamma[2, 1]"),
    ("PolyGamma[0,3/2]", "PolyGamma[0, 3/2]"),
    ("PolyGamma[1,1/2]", "Pi^2/2"),
    ("FunctionExpand[PolyGamma[0,1/2]]", "-EulerGamma - Log[4]"),
    (
      "FunctionExpand[PolyGamma[0,3/2]]",
      "2 - EulerGamma - Log[4]",
    ),
    ("FunctionExpand[PolyGamma[2,1]]", "-2*Zeta[3]"),
    (
      "Sum[(-1)^k/((k+1)^2+1),{k,0,Infinity}]",
      "(1 - Pi*Csch[Pi])/2",
    ),
    (
      "Sum[(-1)^k (2k+1)/((2k+1)^2+1),{k,0,Infinity}]",
      "(Pi*Sech[Pi/2])/4",
    ),
    (
      "Sum[(-1)^k (2k+1)/((2k+1)^2+a^2),{k,0,Infinity}]",
      "(Pi*Sech[(a*Pi)/2])/4",
    ),
    ("Sum[(-1)^k/(k^2+1),{k,1,Infinity}]", "(-1 + Pi*Csch[Pi])/2"),
    (
      "Sum[(-1)^k HarmonicNumber[k]/k^2,{k,1,Infinity}]",
      "(-5*Zeta[3])/8",
    ),
    ("Sum[HarmonicNumber[k]/k^2,{k,1,Infinity}]", "2*Zeta[3]"),
    (
      "Sum[(-1)^k/(3k+1)^2,{k,0,Infinity}]",
      "(Zeta[2, 1/6] - Zeta[2, 2/3])/36",
    ),
    ("Simplify[(-6+Pi^2)/6]", "(-6 + Pi^2)/6"),
    ("Simplify[-1+Pi^2/6]", "(-6 + Pi^2)/6"),
    (
      "Simplify[(-EulerGamma-Log[a])/a]",
      "-((EulerGamma + Log[a])/a)",
    ),
    ("Simplify[(-a-b)/c]", "-((a + b)/c)"),
    ("Simplify[-a-b]", "-a - b"),
    ("Simplify[(-a-b)c]", "-((a + b)*c)"),
    ("Simplify[Pi/4-Log[2]/2]", "(Pi - Log[4])/4"),
    ("Simplify[-2+Pi^2/4]", "(-8 + Pi^2)/4"),
    ("Simplify[Log[a]-Log[b],a>0&&b>0]", "Log[a/b]"),
    ("Simplify[Log[b]-Log[a],a>0&&b>0]", "Log[b/a]"),
    ("Simplify[Pi-Pi Log[2]]", "Pi - Pi*Log[2]"),
    ("Simplify[(-1/2+Log[2]/2)/3+Pi/12]", "(-2 + Pi + Log[4])/12"),
    ("Simplify[2 Log[2]]", "Log[4]"),
    ("Simplify[2 Log[2]/3]", "(2*Log[2])/3"),
    ("Simplify[1+2 Log[2]]", "1 + Log[4]"),
    ("Simplify[(1+2 Log[2])/5]", "(1 + Log[4])/5"),
    ("Simplify[Pi Log[2]/2]", "(Pi*Log[2])/2"),
    ("Simplify[Pi-2 Log[3]]", "Pi - Log[9]"),
    ("Simplify[Pi+3 Log[2]+2Log[3]]", "Pi + Log[72]"),
    ("Simplify[Log[2]+Log[3]]", "Log[6]"),
    ("Simplify[Pi+Log[2]+Log[3]]", "Pi + Log[6]"),
    ("Simplify[Log[2]-Log[3]]", "-Log[3/2]"),
    ("Simplify[Pi+Log[2]-Log[3]]", "Pi - Log[3/2]"),
    ("Simplify[a+2 Log[2]]", "a + Log[4]"),
    ("Simplify[a 2 Log[2]]", "a*Log[4]"),
    ("Simplify[(a-2 Log[2])/b]", "(a - Log[4])/b"),
    ("Simplify[10 Log[2]+x]", "x + Log[1024]"),
    ("Simplify[20 Log[2]+Pi]", "Pi + 20*Log[2]"),
    ("Simplify[100 Log[2]+Pi]", "Pi + 100*Log[2]"),
    ("Simplify[Pi+2 Log[10]]", "Pi + Log[100]"),
    ("Simplify[Log[4]]", "Log[4]"),
    ("Simplify[Log[4]+Log[2]]", "Log[8]"),
    ("Simplify[Pi^2-6 Log[2]^2]", "Pi^2 - 6*Log[2]^2"),
    ("Simplify[Pi(1-2 Log[2])]", "Pi - Pi*Log[4]"),
    ("Simplify[Pi/4 (1-2 Log[2])+1]", "(4 + Pi - Pi*Log[4])/4"),
    ("Simplify[(-a-b)/(c+d)]", "-((a + b)/(c + d))"),
    ("Simplify[(-a-b c)/d]", "-((a + b*c)/d)"),
    ("Simplify[(-1-x)/y]", "-((1 + x)/y)"),
    ("Simplify[(-1-x)/(1-x)]", "(1 + x)/(-1 + x)"),
    ("Simplify[(-1-x)/2]", "(-1 - x)/2"),
    ("Simplify[(-a-b)/2]", "(-a - b)/2"),
    ("Simplify[(-Pi-Log[2])/2]", "(-Pi - Log[2])/2"),
    ("Simplify[(-Pi-a)/E]", "-((a + Pi)/E)"),
    ("Simplify[(-a-b)/Sqrt[c]]", "(-a - b)/Sqrt[c]"),
    ("Simplify[E^(-x)(-a-b)]", "-((a + b)/E^x)"),
    ("Simplify[(-1-Sin[x])/x]", "-((1 + Sin[x])/x)"),
    ("Simplify[(-2-2x)/y]", "(-2*(1 + x))/y"),
    ("Simplify[(-a-b)/(3c)]", "-1/3*(a + b)/c"),
  ]);
}

#[test]
fn integrals_and_quotients_6() {
  check(&[
    ("Simplify[-(a/c)-b/c]", "-((a + b)/c)"),
    ("FullSimplify[(-a-b)/c]", "-((a + b)/c)"),
    ("FullSimplify[2Log[2]+Pi]", "Pi + Log[4]"),
    ("Together[-(a/c)-b/c]", "(-a - b)/c"),
    ("Factor[-(a/c)-b/c]", "-((a + b)/c)"),
    ("Simplify[Log[a]+Log[b],a>0&&b>0]", "Log[a*b]"),
    ("Simplify[2Log[a],a>0]", "2*Log[a]"),
    ("Simplify[Log[a]+2Log[b],a>0&&b>0]", "Log[a] + 2*Log[b]"),
    ("Simplify[x+Log[a]-Log[b],a>0&&b>0]", "x + Log[a] - Log[b]"),
    (
      "Simplify[Log[a]-Log[b]+Log[c],a>0&&b>0&&c>0]",
      "Log[(a*c)/b]",
    ),
    ("Simplify[Log[2]+Log[a],a>0]", "Log[2*a]"),
    ("Simplify[Log[a]-Log[2],a>0]", "Log[a/2]"),
    ("Simplify[2 Log[2]+Log[a],a>0]", "Log[4*a]"),
    ("Factor[(-1-x)/y]", "-((1 + x)/y)"),
    ("Factor[(-a-b)/c]", "-((a + b)/c)"),
    ("Factor[(a-b)/c]", "(a - b)/c"),
    ("Factor[(b-a)/c]", "-((a - b)/c)"),
    ("Factor[(1-x)/y]", "-((-1 + x)/y)"),
    ("Factor[(-1-x^2)/y]", "-((1 + x^2)/y)"),
    ("Factor[(1-x^2)/y]", "-(((-1 + x)*(1 + x))/y)"),
    ("Factor[(-a-b)/2]", "(-a - b)/2"),
    ("Factor[(-a-b)/(2c)]", "-1/2*(a + b)/c"),
    ("Factor[(-x-x^2)/y]", "-((x*(1 + x))/y)"),
    ("Factor[(-a-b)/(c+d)]", "-((a + b)/(c + d))"),
    ("Factor[(-1-Sin[x])/x]", "-((1 + Sin[x])/x)"),
    ("Factor[-a-b]", "-a - b"),
    ("Factor[(-1-x)/(y-1)]", "-((1 + x)/(-1 + y))"),
    ("Factor[(-1-x)/(1-y)]", "(1 + x)/(-1 + y)"),
    ("Factor[(1+x)/(-1-y)]", "-((1 + x)/(1 + y))"),
    ("Factor[(-1-x)/x]", "-((1 + x)/x)"),
    ("Factor[(-1-x)/x^2]", "-((1 + x)/x^2)"),
    ("Factor[-1-1/x]", "-((1 + x)/x)"),
    ("Factor[(1-a)/c]", "-((-1 + a)/c)"),
    ("Factor[(1-2a)/c]", "-((-1 + 2*a)/c)"),
    ("Factor[(-3-2a)/c]", "-((3 + 2*a)/c)"),
    ("Factor[(-3+2a-a^2)/c]", "-((3 - 2*a + a^2)/c)"),
    ("Factor[(3+2a-a^2)/c]", "-(((-3 + a)*(1 + a))/c)"),
    ("Simplify[(b-a)/c]", "(-a + b)/c"),
    ("Simplify[(a-b)/c]", "(a - b)/c"),
    ("Simplify[(1-a)/c]", "(1 - a)/c"),
    ("Simplify[(-a+b-c)/d]", "-((a - b + c)/d)"),
    ("Simplify[(-a-b+c)/d]", "-((a + b - c)/d)"),
    ("Simplify[(-a+b+c)/d]", "(-a + b + c)/d"),
    ("Simplify[(-1-Sqrt[2])/x]", "-((1 + Sqrt[2])/x)"),
    ("Simplify[(-1-Sqrt[x])/y]", "-((1 + Sqrt[x])/y)"),
    ("Simplify[(-Log[2]-Pi)/x]", "-((Pi + Log[2])/x)"),
    ("Simplify[(-1-E^x)/x]", "-((1 + E^x)/x)"),
    ("Simplify[(-1-x)/(1+x+y)]", "-((1 + x)/(1 + x + y))"),
    ("Simplify[(-1-x)/(1-y)]", "(1 + x)/(-1 + y)"),
    ("Simplify[(1-Sin[x])/x]", "(1 - Sin[x])/x"),
    ("Simplify[(-Sin[x]-Cos[x])/x]", "-((Cos[x] + Sin[x])/x)"),
    ("Simplify[(-f[x]-g[x])/h[x]]", "-((f[x] + g[x])/h[x])"),
    ("Simplify[(-a-b)/(c d)]", "-((a + b)/(c*d))"),
    ("Simplify[(-a-b)/(c^2-d^2)]", "-((a + b)/(c^2 - d^2))"),
    ("Simplify[(-a-b)^2/c]", "(a + b)^2/c"),
    ("Simplify[(-a-b)^3/c]", "-((a + b)^3/c)"),
    ("Simplify[x(-a-b)/c]", "-(((a + b)*x)/c)"),
    ("Simplify[2(-a-b)/c]", "(-2*(a + b))/c"),
    ("Simplify[(-a-b)/c^2]", "-((a + b)/c^2)"),
    ("Simplify[(-2a-2b)/c]", "(-2*(a + b))/c"),
    (
      "FunctionExpand[PolyGamma[0,5/2]]",
      "8/3 - EulerGamma - Log[4]",
    ),
    (
      "FunctionExpand[PolyGamma[0,1/3]]",
      "-EulerGamma - Pi/(2*Sqrt[3]) - (3*Log[3])/2",
    ),
    (
      "FunctionExpand[PolyGamma[0,1/4]]",
      "-EulerGamma - Pi/2 - Log[8]",
    ),
    (
      "FunctionExpand[PolyGamma[0,-1/2]]",
      "2 - EulerGamma - Log[4]",
    ),
    ("FunctionExpand[PolyGamma[2,3]]", "2*(9/8 - Zeta[3])"),
    ("FunctionExpand[PolyGamma[4,1]]", "-24*Zeta[5]"),
    ("FunctionExpand[PolyGamma[2,1/2]]", "-14*Zeta[3]"),
    ("FunctionExpand[PolyGamma[1,1/4]]", "8*Catalan + Pi^2"),
    ("FunctionExpand[PolyGamma[1,3/4]]", "-8*Catalan + Pi^2"),
    ("FunctionExpand[PolyGamma[1,5/2]]", "-40/9 + Pi^2/2"),
    ("FunctionExpand[PolyGamma[3,1/2]]", "Pi^4"),
    (
      "FunctionExpand[PolyGamma[0,2/3]]",
      "-EulerGamma + Pi/(2*Sqrt[3]) - (3*Log[3])/2",
    ),
    (
      "FunctionExpand[PolyGamma[0,1/6]]",
      "-EulerGamma - (Sqrt[3]*Pi)/2 - (3*Log[3])/2 - Log[4]",
    ),
    ("FunctionExpand[PolyGamma[0,1+x]]", "PolyGamma[0, 1 + x]"),
    ("FunctionExpand[PolyGamma[1,1+x]]", "PolyGamma[1, 1 + x]"),
    ("FunctionExpand[Zeta[2,1/4]]", "8*Catalan + Pi^2"),
    ("FunctionExpand[Zeta[2,1/3]]", "PolyGamma[1, 1/3]"),
    ("FunctionExpand[Zeta[3,1/2]]", "7*Zeta[3]"),
    ("FullSimplify[PolyGamma[0,1/2]]", "PolyGamma[0, 1/2]"),
    ("FullSimplify[PolyGamma[2,1]]", "PolyGamma[2, 1]"),
  ]);
}

#[test]
fn integrals_and_quotients_7() {
  check(&[
    ("PolyGamma[3,1]", "Pi^4/15"),
    ("PolyGamma[1,3]", "-5/4 + Pi^2/6"),
    ("PolyGamma[0,5]", "25/12 - EulerGamma"),
    ("PolyGamma[2,3]", "PolyGamma[2, 3]"),
    (
      "Simplify[(2*E^t - 2*Cos[2*t] - Sin[2*t])/(10*E^t)]",
      "(2*E^t - 2*Cos[2*t] - Sin[2*t])/(10*E^t)",
    ),
    (
      "Simplify[1/5 - Cos[2 t]/(5 E^t) - Sin[2 t]/(10 E^t)]",
      "(2*E^t - 2*Cos[2*t] - Sin[2*t])/(10*E^t)",
    ),
    ("Simplify[(1-E^x-x)/E^x]", "-((-1 + E^x + x)/E^x)"),
    ("Simplify[(-E^x-x)/E^x]", "-1 - x/E^x"),
    ("Simplify[(-1-Cos[x]-x)/E^x]", "-((1 + x + Cos[x])/E^x)"),
    ("Simplify[(-1-Cos[x]-x)/x]", "-((1 + x + Cos[x])/x)"),
    ("Simplify[(-1-E^x-x)/x^2]", "-((1 + E^x + x)/x^2)"),
    ("Simplify[(a - b - c)/(10 d)]", "-1/10*(-a + b + c)/d"),
    (
      "Simplify[(-E^x-Cos[x])/E^(2x)]",
      "-((E^x + Cos[x])/E^(2*x))",
    ),
    ("Factor[(-E^x-Cos[x])/E^(2x)]", "-((E^x + Cos[x])/E^(2*x))"),
    ("Factor[(1-x)/(3-x)]", "(-1 + x)/(-3 + x)"),
    ("Factor[(1-x)(2-y)/z]", "((-1 + x)*(-2 + y))/z"),
    ("Simplify[(1-E^x-x)/(10E^x)]", "-1/10*(-1 + E^x + x)/E^x"),
    ("Simplify[(2E^x-2x-y)/(10z)]", "-1/10*(-2*E^x + 2*x + y)/z"),
    ("Simplify[(2E^x-2x-y)/z]", "-((-2*E^x + 2*x + y)/z)"),
    ("Simplify[(2a-2x-y)/(10a)]", "-1/10*(-2*a + 2*x + y)/a"),
    ("Simplify[(2a-2x-y)/a]", "-((-2*a + 2*x + y)/a)"),
    ("Simplify[(a-x-y)/(10a)]", "-1/10*(-a + x + y)/a"),
    ("Simplify[(a-x-y)/a]", "-((-a + x + y)/a)"),
    (
      "Simplify[(E^t-Cos[t]-Sin[t])/(10E^t)]",
      "(E^t - Cos[t] - Sin[t])/(10*E^t)",
    ),
    (
      "Simplify[(E^t-Cos[t]-Sin[t])/E^t]",
      "(E^t - Cos[t] - Sin[t])/E^t",
    ),
    (
      "Simplify[(E^t-2Cos[t]-Sin[t])/E^t]",
      "(E^t - 2*Cos[t] - Sin[t])/E^t",
    ),
    (
      "Simplify[(1-2Cos[t]-Sin[t])/E^t]",
      "-((-1 + 2*Cos[t] + Sin[t])/E^t)",
    ),
    (
      "Simplify[(1-2Cos[t]-Sin[t])/(3E^t)]",
      "-1/3*(-1 + 2*Cos[t] + Sin[t])/E^t",
    ),
  ]);
}

#[test]
fn messages_for_integrals_and_quotients() {
  check_messages(&[]);
}

#[test]
fn recurrences_and_transforms() {
  check(&[
    (
      "RSolve[a[n+1]==n a[n],a[n],n]",
      "{{a[n] -> C[1]*Pochhammer[1, -1 + n]}}",
    ),
    (
      "RSolve[a[n+1]==(n+1) a[n],a[n],n]",
      "{{a[n] -> C[1]*Pochhammer[1, n]}}",
    ),
    (
      "RSolve[{a[n+1]==(n+1) a[n],a[0]==1},a[n],n]",
      "{{a[n] -> Pochhammer[1, n]}}",
    ),
    (
      "RSolve[{a[n]==n a[n-1],a[0]==1},a[n],n]",
      "{{a[n] -> Pochhammer[1, n]}}",
    ),
    (
      "RSolve[a[n+1]==a[n]/n,a[n],n]",
      "{{a[n] -> C[1]/Pochhammer[1, -1 + n]}}",
    ),
    (
      "RSolve[a[n+1]==(n+1)/(n+2) a[n],a[n],n]",
      "{{a[n] -> C[1]/(1 + n)}}",
    ),
    (
      "RSolve[a[n+1]==2(n+1) a[n],a[n],n]",
      "{{a[n] -> 2^n*C[1]*Pochhammer[1, n]}}",
    ),
    (
      "RSolve[a[n+1]-a[n]==n^2,a[n],n]",
      "{{a[n] -> (n*(1 - 3*n + 2*n^2))/6 + C[1]}}",
    ),
    (
      "RSolve[a[n+1]-a[n]==n,a[n],n]",
      "{{a[n] -> ((-1 + n)*n)/2 + C[1]}}",
    ),
    (
      "RSolve[{a[n+1]-a[n]==n,a[0]==0},a[n],n]",
      "{{a[n] -> ((-1 + n)*n)/2}}",
    ),
    (
      "RSolve[{a[n+1]==a[n]+n^2,a[1]==1},a[n],n]",
      "{{a[n] -> (6 + n - 3*n^2 + 2*n^3)/6}}",
    ),
    (
      "RSolve[{a[n]==a[n-1]+n,a[0]==1},a[n],n]",
      "{{a[n] -> (2 + n + n^2)/2}}",
    ),
    (
      "RSolve[a[n+1]-a[n]==2^n,a[n],n]",
      "{{a[n] -> -1 + 2^n + C[1]}}",
    ),
    (
      "RSolve[a[n+1]-2a[n]==2^n,a[n],n]",
      "{{a[n] -> 2^(-1 + n)*n + 2^(-1 + n)*C[1]}}",
    ),
    (
      "RSolve[a[n+1]-2a[n]==3^n,a[n],n]",
      "{{a[n] -> 2^n*(-1 + (3/2)^n) + 2^(-1 + n)*C[1]}}",
    ),
    (
      "RSolve[a[n+1]-2a[n]==n,a[n],n]",
      "{{a[n] -> 2^n*(1 - (1 + n)/2^n) + 2^(-1 + n)*C[1]}}",
    ),
    (
      "RSolve[{a[n+1]-2a[n]==n,a[0]==1},a[n],n]",
      "{{a[n] -> -1 + 2^(1 + n) - n}}",
    ),
    (
      "RSolve[a[n+1]-a[n]==1/n,a[n],n]",
      "{{a[n] -> EulerGamma + C[1] + PolyGamma[0, n]}}",
    ),
    (
      "RSolve[a[n+1]==r a[n]+b,a[n],n]",
      "{{a[n] -> (b*r^n*(1 - r^(-n)))/(-1 + r) + r^(-1 + n)*C[1]}}",
    ),
    (
      "RSolve[a[n+2]-a[n+1]-6a[n]==0,a[n],n]",
      "{{a[n] -> (-2)^n*C[1] + 3^n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]-4a[n+1]+4a[n]==0,a[n],n]",
      "{{a[n] -> 2^n*C[1] + 2^n*n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]+a[n]==0,a[n],n]",
      "{{a[n] -> I^n*C[1] + (-I)^n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]-2a[n+1]+2a[n]==0,a[n],n]",
      "{{a[n] -> (1 - I)^n*C[1] + (1 + I)^n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]-a[n]==1,a[n],n]",
      "{{a[n] -> n/2 + C[1] + (-1)^n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]-3a[n+1]+2a[n]==n,a[n],n]",
      "{{a[n] -> -1/2*(n*(1 + n)) + C[1] + 2^n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]-3a[n+1]+2a[n]==3^n,a[n],n]",
      "{{a[n] -> 3^n/2 + C[1] + 2^n*C[2]}}",
    ),
    (
      "RSolve[{a[n]==5a[n-1]-6a[n-2],a[0]==0,a[1]==1},a[n],n]",
      "{{a[n] -> -2^n + 3^n}}",
    ),
    (
      "RSolve[{a[n]==3a[n-1]-2a[n-2],a[0]==1,a[1]==3},a[n],n]",
      "{{a[n] -> -1 + 2^(1 + n)}}",
    ),
    (
      "RSolve[{a[n+2]==2a[n+1]+a[n],a[0]==0,a[1]==1},a[n],n]",
      "{{a[n] -> -1/2*((1 - Sqrt[2])^n - (1 + Sqrt[2])^n)/Sqrt[2]}}",
    ),
    (
      "RSolve[{a[n+2]==a[n+1]+2a[n],a[0]==1,a[1]==1},a[n],n]",
      "{{a[n] -> ((-1)^n + 2^(1 + n))/3}}",
    ),
    (
      "RSolve[a[n+1]==n a[n],a,n]",
      "{{a -> Function[{n}, C[1]*Pochhammer[1, -1 + n]]}}",
    ),
    (
      "RSolve[a[n+1]-a[n]==n^2,a,n]",
      "{{a -> Function[{n}, (n*(1 - 3*n + 2*n^2))/6 + C[1]]}}",
    ),
    (
      "RSolveValue[a[n+1]-a[n]==n^2,a[n],n]",
      "(n*(1 - 3*n + 2*n^2))/6 + C[1]",
    ),
    ("RSolve[(n+1)a[n+1]==n a[n],a[n],n]", "{{a[n] -> C[1]/n}}"),
    (
      "RSolve[{a[n+1]==(2n+1)a[n],a[0]==1},a[n],n]",
      "{{a[n] -> 2^(-1 + n)*Pochhammer[3/2, -1 + n]}}",
    ),
    (
      "RSolve[a[n+1]==a[n]+Sin[n],a[n],n]",
      "{{a[n] -> C[1] + (Cot[1/2] - Cos[n]*Cot[1/2] - Sin[n])/2}}",
    ),
    (
      "RSolve[a[n+1]==x^n a[n],a[n],n]",
      "{{a[n] -> x^(((-1 + n)*n)/2)*C[1]}}",
    ),
    (
      "RSolve[a[n+1]==3n a[n],a[n],n]",
      "{{a[n] -> 3^(-1 + n)*C[1]*Pochhammer[1, -1 + n]}}",
    ),
    (
      "RSolve[a[n+1]==(n+2) a[n],a[n],n]",
      "{{a[n] -> C[1]*Pochhammer[1, 1 + n]}}",
    ),
    (
      "RSolve[a[n+1]==(n+3) a[n],a[n],n]",
      "{{a[n] -> C[1]*Pochhammer[1, 2 + n]}}",
    ),
    (
      "RSolve[a[n+1]==(n-1) a[n],a[n],n]",
      "{{a[n] -> C[1]*Pochhammer[1, -2 + n]}}",
    ),
    (
      "RSolve[a[n+1]==(2n+1) a[n],a[n],n]",
      "{{a[n] -> 2^(-1 + n)*C[1]*Pochhammer[3/2, -1 + n]}}",
    ),
    (
      "RSolve[a[n+1]==(2n+3) a[n],a[n],n]",
      "{{a[n] -> 2^(-1 + n)*C[1]*Pochhammer[5/2, -1 + n]}}",
    ),
    (
      "RSolve[a[n+1]==(n+1/2) a[n],a[n],n]",
      "{{a[n] -> C[1]*Pochhammer[3/2, -1 + n]}}",
    ),
    (
      "RSolve[a[n+1]==(n+c) a[n],a[n],n]",
      "{{a[n] -> C[1]*Pochhammer[1 + c, -1 + n]}}",
    ),
    (
      "RSolve[a[n+1]==n^2 a[n],a[n],n]",
      "{{a[n] -> C[1]*Pochhammer[1, -1 + n]^2}}",
    ),
    (
      "RSolve[a[n+1]==(n+1)^2 a[n],a[n],n]",
      "{{a[n] -> C[1]*Pochhammer[1, n]^2}}",
    ),
    (
      "RSolve[a[n+1]==n(n+1) a[n],a[n],n]",
      "{{a[n] -> C[1]*Pochhammer[1, -1 + n]*Pochhammer[2, -1 + n]}}",
    ),
    (
      "RSolve[a[n+1]==-n a[n],a[n],n]",
      "{{a[n] -> (-1)^(-1 + n)*C[1]*Pochhammer[1, -1 + n]}}",
    ),
    (
      "RSolve[a[n+1]==a[n]/(n+1),a[n],n]",
      "{{a[n] -> C[1]/Pochhammer[2, -1 + n]}}",
    ),
    (
      "RSolve[a[n+1]==2a[n]/(n+1),a[n],n]",
      "{{a[n] -> (2^(-1 + n)*C[1])/Pochhammer[2, -1 + n]}}",
    ),
    ("RSolve[a[n+1]==n/(n+1) a[n],a[n],n]", "{{a[n] -> C[1]/n}}"),
    ("RSolve[a[n+1]==(n+1)/n a[n],a[n],n]", "{{a[n] -> n*C[1]}}"),
    (
      "RSolve[a[n+1]==n/(n+2) a[n],a[n],n]",
      "{{a[n] -> C[1]/(n*(1 + n))}}",
    ),
    (
      "RSolve[a[n+1]==(2n+1)/(n+1) a[n],a[n],n]",
      "{{a[n] -> (2^(-1 + n)*C[1]*Pochhammer[3/2, -1 + n])/Pochhammer[2, -1 + n]}}",
    ),
    (
      "RSolve[a[n+1]==2(2n+1)/(n+2) a[n],a[n],n]",
      "{{a[n] -> (4^(-1 + n)*C[1]*Pochhammer[3/2, -1 + n])/Pochhammer[3, -1 + n]}}",
    ),
    (
      "RSolve[{a[n+1]==2(2n+1)/(n+2) a[n],a[0]==1},a[n],n]",
      "{{a[n] -> (4^(-1 + n)*Pochhammer[3/2, -1 + n])/Pochhammer[3, -1 + n]}}",
    ),
    (
      "RSolve[{a[n+1]==n a[n],a[1]==1},a[n],n]",
      "{{a[n] -> Pochhammer[1, -1 + n]}}",
    ),
    (
      "RSolve[{a[n+1]==2(n+1) a[n],a[0]==1},a[n],n]",
      "{{a[n] -> 2^n*Pochhammer[1, n]}}",
    ),
    (
      "RSolve[{a[n+1]==a[n]/(n+1),a[0]==1},a[n],n]",
      "{{a[n] -> Pochhammer[2, -1 + n]^(-1)}}",
    ),
    (
      "RSolve[{a[n+1]==(n+1)/(n+2) a[n],a[0]==1},a[n],n]",
      "{{a[n] -> (1 + n)^(-1)}}",
    ),
    (
      "RSolve[a[n]==n a[n-1],a[n],n]",
      "{{a[n] -> C[1]*Pochhammer[1, n]}}",
    ),
    (
      "RSolve[a[n]==2n a[n-1],a[n],n]",
      "{{a[n] -> 2^n*C[1]*Pochhammer[1, n]}}",
    ),
    (
      "RSolve[a[n+1]==2^n a[n],a[n],n]",
      "{{a[n] -> 2^(((-1 + n)*n)/2)*C[1]}}",
    ),
    (
      "RSolve[{a[n+1]==2^n a[n],a[0]==1},a[n],n]",
      "{{a[n] -> 2^(((-1 + n)*n)/2)}}",
    ),
    ("RSolve[a[n+1]==a[n]+2n+1,a[n],n]", "{{a[n] -> n^2 + C[1]}}"),
    (
      "RSolve[a[n+1]==a[n]+n 2^n,a[n],n]",
      "{{a[n] -> 2 + 2^n*(-2 + n) + C[1]}}",
    ),
    (
      "RSolve[a[n+1]==a[n]+3^n,a[n],n]",
      "{{a[n] -> (-1 + 3^n)/2 + C[1]}}",
    ),
    (
      "RSolve[a[n+1]==a[n]+1/n^2,a[n],n]",
      "{{a[n] -> Pi^2/6 + C[1] - PolyGamma[1, n]}}",
    ),
    (
      "RSolve[a[n+1]==a[n]+1/(n+1),a[n],n]",
      "{{a[n] -> EulerGamma + C[1] + PolyGamma[0, 1 + n]}}",
    ),
    (
      "RSolve[a[n+1]==a[n]+Cos[n],a[n],n]",
      "{{a[n] -> C[1] + (1 - Cos[n] + Cot[1/2]*Sin[n])/2}}",
    ),
    (
      "RSolve[a[n+1]==a[n]+x^n,a[n],n]",
      "{{a[n] -> (-1 + x^n)/(-1 + x) + C[1]}}",
    ),
    (
      "RSolve[a[n+1]==a[n]+(-1)^n,a[n],n]",
      "{{a[n] -> (1 - (-1)^n)/2 + C[1]}}",
    ),
    (
      "RSolve[a[n]==2a[n-1]+n,a[n],n]",
      "{{a[n] -> 2^n*(2 - (2 + n)/2^n) + 2^(-1 + n)*C[1]}}",
    ),
    (
      "RSolve[a[n]==2a[n-1]+2^n,a[n],n]",
      "{{a[n] -> 2^n*n + 2^(-1 + n)*C[1]}}",
    ),
    (
      "RSolve[a[n+1]==3a[n]+2^n,a[n],n]",
      "{{a[n] -> 3^n*(1 - (2/3)^n) + 3^(-1 + n)*C[1]}}",
    ),
    (
      "RSolve[a[n+1]==3a[n]+n 2^n,a[n],n]",
      "{{a[n] -> 3^n*(2 - (2/3)^n*(2 + n)) + 3^(-1 + n)*C[1]}}",
    ),
    (
      "RSolve[{a[n+1]==2a[n]+3^n,a[0]==1},a[n],n]",
      "{{a[n] -> 3^n}}",
    ),
    (
      "RSolve[{a[n+1]==2a[n]+2^n,a[0]==1},a[n],n]",
      "{{a[n] -> 2^(-1 + n)*(2 + n)}}",
    ),
    (
      "RSolve[{a[n+1]==a[n]+2^n,a[0]==0},a[n],n]",
      "{{a[n] -> -1 + 2^n}}",
    ),
  ]);
}

#[test]
fn recurrences_and_transforms_2() {
  check(&[
    (
      "RSolve[{a[n+1]==a[n]+2^n,a[0]==1},a[n],n]",
      "{{a[n] -> 2^n}}",
    ),
    (
      "RSolve[{a[n]==2a[n-1]+n,a[0]==0},a[n],n]",
      "{{a[n] -> -2 + 2^(1 + n) - n}}",
    ),
    (
      "RSolve[{a[n]==2a[n-1]+n,a[1]==1},a[n],n]",
      "{{a[n] -> -2 + 2^(1 + n) - n}}",
    ),
    (
      "RSolve[{a[n+1]==a[n]+1/(n(n+1)),a[1]==0},a[n],n]",
      "{{a[n] -> (-1 + n)/n}}",
    ),
    (
      "RSolve[{a[n+1]==a[n]+1/n,a[1]==0},a[n],n]",
      "{{a[n] -> EulerGamma + PolyGamma[0, n]}}",
    ),
    (
      "RSolve[{a[n+1]==a[n]+2n+1,a[0]==0},a[n],n]",
      "{{a[n] -> n^2}}",
    ),
    (
      "RSolve[{a[n+1]==3a[n]+n,a[0]==c},a[n],n]",
      "{{a[n] -> (-1 + 3^n + 4*3^n*c - 2*n)/4}}",
    ),
    (
      "RSolve[a[n+1]==n a[n]+n!,a[n],n]",
      "{{a[n] -> n*Pochhammer[1, -1 + n] + C[1]*Pochhammer[1, -1 + n]}}",
    ),
    (
      "RSolve[(n+1)a[n+1]==n a[n]+1,a[n],n]",
      "{{a[n] -> 1 + C[1]/n}}",
    ),
    (
      "RSolve[n a[n+1]==(n+1) a[n]+n,a[n],n]",
      "{{a[n] -> n*C[1] + n*(EulerGamma + PolyGamma[0, 1 + n])}}",
    ),
    (
      "RSolve[a[n+2]-3a[n+1]+2a[n]==1,a[n],n]",
      "{{a[n] -> -n + C[1] + 2^n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]-3a[n+1]+2a[n]==2^n,a[n],n]",
      "{{a[n] -> 2^(-1 + n)*(-2 + n) + C[1] + 2^n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]-3a[n+1]+2a[n]==n^2,a[n],n]",
      "{{a[n] -> -1/6*(n*(13 + 3*n + 2*n^2)) + C[1] + 2^n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]-5a[n+1]+6a[n]==n,a[n],n]",
      "{{a[n] -> (3 + 2*n)/4 + 2^n*C[1] + 3^n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]-5a[n+1]+6a[n]==1,a[n],n]",
      "{{a[n] -> 1/2 + 2^n*C[1] + 3^n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]-5a[n+1]+6a[n]==4^n,a[n],n]",
      "{{a[n] -> 2^(-1 + 2*n) + 2^n*C[1] + 3^n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]-5a[n+1]+6a[n]==2^n,a[n],n]",
      "{{a[n] -> -(2^(-1 + n)*(2 + n)) + 2^n*C[1] + 3^n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]-2a[n+1]+a[n]==1,a[n],n]",
      "{{a[n] -> n^2/2 + C[1] + n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]-2a[n+1]+a[n]==n,a[n],n]",
      "{{a[n] -> ((-3 + n)*n^2)/6 + C[1] + n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]-4a[n+1]+4a[n]==2^n,a[n],n]",
      "{{a[n] -> 2^(-3 + n)*(-1 + n)*n + 2^n*C[1] + 2^n*n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]-4a[n+1]+4a[n]==n,a[n],n]",
      "{{a[n] -> 2 + n + 2^n*C[1] + 2^n*n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]-a[n]==n,a[n],n]",
      "{{a[n] -> ((-2 + n)*n)/4 + C[1] + (-1)^n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]+a[n]==1,a[n],n]",
      "{{a[n] -> 1/2 + I^n*C[1] + (-I)^n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]-a[n+1]-a[n]==1,a[n],n]",
      "{{a[n] -> -1 + C[1]*Fibonacci[n] + C[2]*LucasL[n]}}",
    ),
    (
      "RSolve[{a[n+2]-3a[n+1]+2a[n]==1,a[0]==0,a[1]==1},a[n],n]",
      "{{a[n] -> -2 + 2^(1 + n) - n}}",
    ),
    (
      "RSolve[{a[n+2]-5a[n+1]+6a[n]==n,a[0]==0,a[1]==1},a[n],n]",
      "{{a[n] -> (3 - 2^(3 + n) + 5*3^n + 2*n)/4}}",
    ),
    (
      "RSolve[{a[n+2]-2a[n+1]+a[n]==1,a[0]==0,a[1]==0},a[n],n]",
      "{{a[n] -> (-n + n^2)/2}}",
    ),
    (
      "RSolve[{a[n]==a[n-1]+a[n-2]+1,a[0]==0,a[1]==1},a[n],n]",
      "{{a[n] -> (-2 + 3*Fibonacci[n] + LucasL[n])/2}}",
    ),
    (
      "RSolve[{a[n+2]-a[n]==n,a[0]==0,a[1]==0},a[n],n]",
      "{{a[n] -> (1 - (-1)^n - 4*n + 2*n^2)/8}}",
    ),
    (
      "RSolve[{a[n]==4a[n-1]-4a[n-2],a[0]==1,a[1]==4},a[n],n]",
      "{{a[n] -> 2^n*(1 + n)}}",
    ),
    (
      "RSolve[{a[n]==6a[n-1]-9a[n-2],a[0]==1,a[1]==6},a[n],n]",
      "{{a[n] -> 3^n*(1 + n)}}",
    ),
    (
      "RSolve[{a[n]==7a[n-1]-10a[n-2],a[0]==2,a[1]==1},a[n],n]",
      "{{a[n] -> 3*2^n - 5^n}}",
    ),
    (
      "RSolve[{a[n+2]==-a[n],a[0]==1,a[1]==0},a[n],n]",
      "{{a[n] -> ((-I)^n + I^n)/2}}",
    ),
    (
      "RSolve[{a[n+2]==4a[n],a[0]==1,a[1]==1},a[n],n]",
      "{{a[n] -> 2^(-2 + n)*(3 + (-1)^n)}}",
    ),
    (
      "RSolve[{a[n+2]==2a[n+1]-2a[n],a[0]==0,a[1]==1},a[n],n]",
      "{{a[n] -> (I/2)*((1 - I)^n - (1 + I)^n)}}",
    ),
    (
      "RSolve[{a[n+2]==4a[n+1]-a[n],a[0]==0,a[1]==1},a[n],n]",
      "{{a[n] -> -1/2*((2 - Sqrt[3])^n - (2 + Sqrt[3])^n)/Sqrt[3]}}",
    ),
    (
      "RSolve[{a[n+3]==6a[n+2]-11a[n+1]+6a[n],a[0]==0,a[1]==1,a[2]==2},a[n],n]",
      "{{a[n] -> (-3 + 2^(2 + n) - 3^n)/2}}",
    ),
    (
      "RSolve[{a[n+1]==3a[n],a[0]==2},a[n],n]",
      "{{a[n] -> 2*3^n}}",
    ),
    (
      "RSolve[{a[n+1]==3a[n],a[0]==3},a[n],n]",
      "{{a[n] -> 3^(1 + n)}}",
    ),
    (
      "RSolve[{a[n+1]==3a[n],a[1]==1},a[n],n]",
      "{{a[n] -> 3^(-1 + n)}}",
    ),
    (
      "RSolve[{a[n+1]==2a[n],a[0]==1/2},a[n],n]",
      "{{a[n] -> 2^(-1 + n)}}",
    ),
    (
      "RSolve[{a[n+1]==4a[n],a[0]==2},a[n],n]",
      "{{a[n] -> 2^(1 + 2*n)}}",
    ),
    (
      "RSolve[{a[n+1]==a[n]/2,a[0]==4},a[n],n]",
      "{{a[n] -> 2^(2 - n)}}",
    ),
    (
      "RSolve[{a[n]==3a[n-1]-2a[n-2],a[0]==2,a[1]==6},a[n],n]",
      "{{a[n] -> 2*(-1 + 2^(1 + n))}}",
    ),
    (
      "RSolve[{a[n]==5a[n-1]-6a[n-2],a[0]==1,a[1]==0},a[n],n]",
      "{{a[n] -> 3*2^n - 2*3^n}}",
    ),
    (
      "RSolve[{a[n]==5a[n-1]-6a[n-2],a[0]==0,a[1]==2},a[n],n]",
      "{{a[n] -> -2*(2^n - 3^n)}}",
    ),
    (
      "RSolve[{a[n]==5a[n-1]-6a[n-2],a[0]==0,a[1]==6},a[n],n]",
      "{{a[n] -> -6*(2^n - 3^n)}}",
    ),
    (
      "RSolve[a[n+2]-4a[n]==0,a[n],n]",
      "{{a[n] -> 2^n*C[1] + (-2)^n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]+3a[n+1]+2a[n]==0,a[n],n]",
      "{{a[n] -> (-2)^n*C[1] + (-1)^n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]+a[n+1]-6a[n]==0,a[n],n]",
      "{{a[n] -> (-3)^n*C[1] + 2^n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]-9a[n]==0,a[n],n]",
      "{{a[n] -> 3^n*C[1] + (-3)^n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]+4a[n]==0,a[n],n]",
      "{{a[n] -> (2*I)^n*C[1] + (-2*I)^n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]-2a[n]==0,a[n],n]",
      "{{a[n] -> 2^(n/2)*C[1] + (-1)^n*2^(n/2)*C[2]}}",
    ),
    (
      "RSolve[a[n+2]+a[n+1]+a[n]==0,a[n],n]",
      "{{a[n] -> (-1/2 - (I/2)*Sqrt[3])^n*C[1] + (-1/2 + (I/2)*Sqrt[3])^n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]-2a[n+1]-a[n]==0,a[n],n]",
      "{{a[n] -> (1 - Sqrt[2])^n*C[1] + (1 + Sqrt[2])^n*C[2]}}",
    ),
    (
      "RSolve[a[n+2]-2a[n+1]+5a[n]==0,a[n],n]",
      "{{a[n] -> (1 - 2*I)^n*C[1] + (1 + 2*I)^n*C[2]}}",
    ),
    (
      "RSolve[a[n+3]-a[n]==0,a[n],n]",
      "{{a[n] -> C[1] + (-1/2 + (I/2)*Sqrt[3])^n*C[2] + (-1/2 - (I/2)*Sqrt[3])^n*C[3]}}",
    ),
    (
      "RSolve[a[n+3]-2a[n+2]-a[n+1]+2a[n]==0,a[n],n]",
      "{{a[n] -> (-1)^n*C[1] + C[2] + 2^n*C[3]}}",
    ),
    (
      "RSolve[a[n+4]-a[n]==0,a[n],n]",
      "{{a[n] -> C[1] + I^n*C[2] + (-1)^n*C[3] + (-I)^n*C[4]}}",
    ),
    (
      "RSolve[2a[n+2]-3a[n+1]+a[n]==0,a[n],n]",
      "{{a[n] -> C[1]/2^n + C[2]}}",
    ),
    (
      "RSolve[4a[n+2]-a[n]==0,a[n],n]",
      "{{a[n] -> C[1]/2^n + (-1/2)^n*C[2]}}",
    ),
    (
      "RSolve[a[n+3]-3a[n+2]+3a[n+1]-a[n]==0,a[n],n]",
      "{{a[n] -> C[1] + n*C[2] + n^2*C[3]}}",
    ),
    (
      "RSolve[a[n+3]-4a[n+2]+5a[n+1]-2a[n]==0,a[n],n]",
      "{{a[n] -> C[1] + n*C[2] + 2^n*C[3]}}",
    ),
    ("LaplaceTransform[Log[t],t,s]", "-((EulerGamma + Log[s])/s)"),
    (
      "LaplaceTransform[t Log[t],t,s]",
      "(1 - EulerGamma - Log[s])/s^2",
    ),
    (
      "LaplaceTransform[t^2 Log[t],t,s]",
      "(3 - 2*EulerGamma - 2*Log[s])/s^3",
    ),
    (
      "LaplaceTransform[Log[t]/Sqrt[t],t,s]",
      "-((Sqrt[Pi]*(EulerGamma + Log[4] + Log[s]))/Sqrt[s])",
    ),
    ("LaplaceTransform[Erf[t],t,s]", "(E^(s^2/4)*Erfc[s/2])/s"),
    ("LaplaceTransform[Erf[Sqrt[t]],t,s]", "1/(s*Sqrt[1 + s])"),
    (
      "LaplaceTransform[E^(-t^2),t,s]",
      "(E^(s^2/4)*Sqrt[Pi]*Erfc[s/2])/2",
    ),
    ("LaplaceTransform[1/(1+t),t,s]", "-(E^s*ExpIntegralEi[-s])"),
    (
      "LaplaceTransform[E^(-1/t),t,s]",
      "(2*BesselK[1, 2*Sqrt[s]])/Sqrt[s]",
    ),
    (
      "LaplaceTransform[Sin[Sqrt[t]],t,s]",
      "Sqrt[Pi]/(2*E^(1/(4*s))*s^(3/2))",
    ),
    (
      "LaplaceTransform[Erfc[t],t,s]",
      "(1 - E^(s^2/4)*Erfc[s/2])/s",
    ),
    (
      "LaplaceTransform[E^(-1/t)/Sqrt[t],t,s]",
      "Sqrt[Pi]/(E^(2*Sqrt[s])*Sqrt[s])",
    ),
    (
      "LaplaceTransform[Sqrt[t] E^(-t),t,s]",
      "Sqrt[Pi]/(2*(1 + s)^(3/2))",
    ),
    (
      "LaplaceTransform[Log[1+t],t,s]",
      "-((E^s*ExpIntegralEi[-s])/s)",
    ),
    ("LaplaceTransform[SinIntegral[t],t,s]", "ArcCot[s]/s"),
    (
      "LaplaceTransform[BesselJ[0,Sqrt[t]],t,s]",
      "1/(E^(1/(4*s))*s)",
    ),
    ("LaplaceTransform[t BesselJ[0,t],t,s]", "s/(1 + s^2)^(3/2)"),
  ]);
}

#[test]
fn recurrences_and_transforms_3() {
  check(&[
    ("LaplaceTransform[ExpIntegralEi[-t],t,s]", "-(Log[1 + s]/s)"),
    (
      "LaplaceTransform[1/Sqrt[1+t],t,s]",
      "(E^s*Sqrt[Pi]*Erfc[Sqrt[s]])/Sqrt[s]",
    ),
    ("LaplaceTransform[Min[t,1],t,s]", "(-1 + E^s)/(E^s*s^2)"),
    ("LaplaceTransform[Mod[t,1],t,s]", "(1 - s/(-1 + E^s))/s^2"),
    ("LaplaceTransform[Sin[t]Sinh[t],t,s]", "(2*s)/(4 + s^4)"),
    ("LaplaceTransform[Cosh[t]Cos[t],t,s]", "s^3/(4 + s^4)"),
    ("LaplaceTransform[t Sinh[t],t,s]", "(2*s)/(-1 + s^2)^2"),
    (
      "LaplaceTransform[t^2 E^(-t) Sin[t],t,s]",
      "(2*(2 + 6*s + 3*s^2))/(2 + 2*s + s^2)^3",
    ),
    (
      "LaplaceTransform[Sin[t+1],t,s]",
      "(Cos[1] + s*Sin[1])/(1 + s^2)",
    ),
    (
      "LaplaceTransform[Cos[2t-c],t,s]",
      "(s*Cos[c] + 2*Sin[c])/(4 + s^2)",
    ),
    ("LaplaceTransform[Sinh[t]/t,t,s]", "ArcTanh[s^(-1)]"),
    (
      "LaplaceTransform[Sin[a t]^2,t,s]",
      "(2*a^2)/(4*a^2*s + s^3)",
    ),
    (
      "LaplaceTransform[Cos[t]^4,t,s]",
      "(24 + 16*s^2 + s^4)/(64*s + 20*s^3 + s^5)",
    ),
    (
      "LaplaceTransform[t Sin[t]^2,t,s]",
      "(2*(4 + 3*s^2))/(s^2*(4 + s^2)^2)",
    ),
    (
      "LaplaceTransform[t Cos[a t],t,s]",
      "(-a^2 + s^2)/(a^2 + s^2)^2",
    ),
    (
      "LaplaceTransform[t^n E^(-t),t,s]",
      "(1 + s)^(-1 - n)*Gamma[1 + n]",
    ),
    ("LaplaceTransform[t Sin[a t],t,s]", "(2*a*s)/(a^2 + s^2)^2"),
    (
      "LaplaceTransform[(Cos[a t]-Cos[b t])/t,t,s]",
      "Log[(b^2 + s^2)/(a^2 + s^2)]/2",
    ),
    (
      "LaplaceTransform[(E^(-a t)-E^(-b t))/t,t,s]",
      "-Log[a + s] + Log[b + s]",
    ),
    (
      "LaplaceTransform[Sin[t]/t E^(-t),t,s]",
      "ArcTan[(1 + s)^(-1)]",
    ),
    (
      "LaplaceTransform[Sin[t]^3/t,t,s]",
      "(3*ArcTan[s^(-1)] - ArcTan[3/s])/4",
    ),
    ("LaplaceTransform[(1-E^(-t))/t,t,s]", "Log[1 + s^(-1)]"),
    ("LaplaceTransform[Sinh[t]Cosh[t],t,s]", "(-4 + s^2)^(-1)"),
    (
      "LaplaceTransform[LaguerreL[2,t],t,s]",
      "(2/s^3 - 4/s^2 + 2/s)/2",
    ),
    (
      "LaplaceTransform[Hypergeometric1F1[1,2,t],t,s]",
      "Log[s/(-1 + s)]",
    ),
    ("LaplaceTransform[t^(3/2),t,s]", "(3*Sqrt[Pi])/(4*s^(5/2))"),
    (
      "LaplaceTransform[t^2 Sinh[t],t,s]",
      "(2*(1 + 3*s^2))/(-1 + s^2)^3",
    ),
    (
      "LaplaceTransform[E^(-2t) t Cos[3t],t,s]",
      "(-5 + 4*s + s^2)/(13 + 4*s + s^2)^2",
    ),
    (
      "LaplaceTransform[HeavisideTheta[t-1] Sin[t],t,s]",
      "(Cos[1] + s*Sin[1])/(E^s*(1 + s^2))",
    ),
    (
      "LaplaceTransform[E^(-a t) Sin[b t],t,s]",
      "b/(b^2 + (a + s)^2)",
    ),
    (
      "LaplaceTransform[Sin[t]^2 E^(-t),t,s]",
      "2/(5 + 7*s + 3*s^2 + s^3)",
    ),
    (
      "LaplaceTransform[Cos[t]Cos[2t]Cos[3t],t,s]",
      "(576 + 392*s^2 + 42*s^4 + s^6)/(2304*s + 784*s^3 + 56*s^5 + s^7)",
    ),
    (
      "InverseLaplaceTransform[1/(s^2+4)^2,s,t]",
      "(-2*t*Cos[2*t] + Sin[2*t])/16",
    ),
    (
      "InverseLaplaceTransform[1/(s^2+1)^2,s,t]",
      "(-(t*Cos[t]) + Sin[t])/2",
    ),
    ("InverseLaplaceTransform[s/(s^2+1)^2,s,t]", "(t*Sin[t])/2"),
    (
      "InverseLaplaceTransform[s^2/(s^2+1)^2,s,t]",
      "(t*Cos[t] + Sin[t])/2",
    ),
    (
      "InverseLaplaceTransform[1/(s^2+a^2)^2,s,t]",
      "(-(a*t*Cos[a*t]) + Sin[a*t])/(2*a^3)",
    ),
    (
      "InverseLaplaceTransform[1/Sqrt[s],s,t]",
      "1/(Sqrt[Pi]*Sqrt[t])",
    ),
    (
      "InverseLaplaceTransform[1/Sqrt[s^2+1],s,t]",
      "BesselJ[0, t]",
    ),
    (
      "InverseLaplaceTransform[1/(Sqrt[s](s-1)),s,t]",
      "E^t*Erf[Sqrt[t]]",
    ),
    ("InverseLaplaceTransform[Log[1+1/s],s,t]", "(1 - E^(-t))/t"),
    ("InverseLaplaceTransform[ArcTan[1/s],s,t]", "Sin[t]/t"),
    (
      "InverseLaplaceTransform[E^(-Sqrt[s]),s,t]",
      "1/(2*E^(1/(4*t))*Sqrt[Pi]*t^(3/2))",
    ),
    (
      "InverseLaplaceTransform[E^(-s)/(s^2+1),s,t]",
      "-(HeavisideTheta[-1 + t]*Sin[1 - t])",
    ),
    (
      "InverseLaplaceTransform[s/(s-1),s,t]",
      "E^t + DiracDelta[t]",
    ),
    (
      "InverseLaplaceTransform[1/(s+a)^n,s,t]",
      "t^(-1 + n)/(E^(a*t)*Gamma[n])",
    ),
    ("LaplaceTransform[Sin[a t]/t,t,s]", "ArcTan[a/s]"),
    ("LaplaceTransform[(1-Cos[t])/t,t,s]", "Log[1 + s^(-2)]/2"),
    (
      "LaplaceTransform[(E^(-t)-E^(-2t))/t,t,s]",
      "Log[(2 + s)/(1 + s)]",
    ),
    ("LaplaceTransform[Sin[t]^2/t,t,s]", "Log[1 + 4/s^2]/4"),
    ("LaplaceTransform[Cos[t]^2,t,s]", "(2 + s^2)/(4*s + s^3)"),
    ("LaplaceTransform[Sin[t]^2,t,s]", "2/(4*s + s^3)"),
    ("LaplaceTransform[Sin[t]^3,t,s]", "6/(9 + 10*s^2 + s^4)"),
    ("LaplaceTransform[Sin[t]Cos[t],t,s]", "(4 + s^2)^(-1)"),
    (
      "LaplaceTransform[Sin[t]Cos[2t],t,s]",
      "(-3 + s^2)/(9 + 10*s^2 + s^4)",
    ),
    ("LaplaceTransform[t Sin[t],t,s]", "(2*s)/(1 + s^2)^2"),
    (
      "LaplaceTransform[t^2 Cos[3t],t,s]",
      "(2*s*(-27 + s^2))/(9 + s^2)^3",
    ),
    ("LaplaceTransform[Sqrt[t],t,s]", "Sqrt[Pi]/(2*s^(3/2))"),
    ("LaplaceTransform[BesselJ[0,t],t,s]", "1/Sqrt[1 + s^2]"),
    ("LaplaceTransform[Floor[t],t,s]", "1/((-1 + E^s)*s)"),
    ("LaplaceTransform[t^n,t,s]", "s^(-1 - n)*Gamma[1 + n]"),
    (
      "LaplaceTransform[y'[t],t,s]",
      "s*LaplaceTransform[y[t], t, s] - y[0]",
    ),
    (
      "LaplaceTransform[y''[t]+y[t],t,s]",
      "LaplaceTransform[y[t], t, s] + s^2*LaplaceTransform[y[t], t, s] - s*y[0] - Derivative[1][y][0]",
    ),
    ("LaplaceTransform[DiracDelta[t-1],t,s]", "E^(-s)"),
    ("InverseZTransform[z/(z-2)^2,z,n]", "2^(-1 + n)*n"),
    ("InverseZTransform[z^2/(z-2)^2,z,n]", "2^n*(1 + n)"),
    ("InverseZTransform[z/(z-2)^3,z,n]", "2^(-3 + n)*(-1 + n)*n"),
    ("InverseZTransform[z^2/(z-1)^2,z,n]", "1 + n"),
    ("InverseZTransform[z/(z-1)^3,z,n]", "((-1 + n)*n)/2"),
    ("InverseZTransform[z^3/(z-1)^3,z,n]", "(2 + 3*n + n^2)/2"),
    ("InverseZTransform[1/(z-1),z,n]", "UnitStep[-1 + n]"),
    (
      "InverseZTransform[1/(z-2)^2,z,n]",
      "2^(-2 + n)*(-1 + n)*UnitStep[-1 + n]",
    ),
    (
      "InverseZTransform[1/(z-1)^2,z,n]",
      "(-1 + n)*UnitStep[-1 + n]",
    ),
    ("InverseZTransform[z/(z-a)^2,z,n]", "a^(-1 + n)*n"),
    ("InverseZTransform[z/(z-a),z,n]", "a^n"),
    (
      "InverseZTransform[1/(z-a),z,n]",
      "a^(-1 + n)*UnitStep[-1 + n]",
    ),
    ("InverseZTransform[z/((z-1)(z-2)),z,n]", "-1 + 2^n"),
    ("InverseZTransform[z^2/((z-1)(z-2)),z,n]", "-1 + 2^(1 + n)"),
    ("InverseZTransform[z/((z-2)(z-3)),z,n]", "-2^n + 3^n"),
    (
      "InverseZTransform[z/((z-1/2)(z-1/3)),z,n]",
      "6*(2^(-n) - 3^(-n))",
    ),
  ]);
}

#[test]
fn recurrences_and_transforms_4() {
  check(&[
    ("InverseZTransform[z/(z^2-1),z,n]", "(1 - (-1)^n)/2"),
    ("InverseZTransform[z^2/(z^2-1),z,n]", "(1 + (-1)^n)/2"),
    ("InverseZTransform[z/(z+1),z,n]", "(-1)^n"),
    ("InverseZTransform[z/(z^2-3z+2),z,n]", "-1 + 2^n"),
    ("InverseZTransform[z/(z^2-5z+6),z,n]", "-2^n + 3^n"),
    ("InverseZTransform[(2z^2-3z)/(z^2-3z+2),z,n]", "1 + 2^n"),
    ("InverseZTransform[z/((z-1)^2(z-2)),z,n]", "-1 + 2^n - n"),
    (
      "InverseZTransform[z/((z-a)(z-b)),z,n]",
      "(a^n - b^n)/(a - b)",
    ),
    ("InverseZTransform[1/z,z,n]", "KroneckerDelta[1 - n]"),
    ("InverseZTransform[1/z^2,z,n]", "KroneckerDelta[2 - n]"),
    ("InverseZTransform[3z/(z-2),z,n]", "3*2^n"),
    ("InverseZTransform[z/(2z-1),z,n]", "2^(-1 - n)"),
    ("InverseZTransform[Log[z/(z-1)],z,n]", "UnitStep[-1 + n]/n"),
    (
      "InverseZTransform[Log[1+1/z],z,n]",
      "-(((-1)^n*UnitStep[-1 + n])/n)",
    ),
    ("InverseZTransform[z(z+1)/(z-1)^3,z,n]", "n^2"),
    ("InverseZTransform[z/(z-1/2)^2,z,n]", "2^(1 - n)*n"),
    ("InverseZTransform[z^2/((z-1)(z-1/2)),z,n]", "2 - 2^(-n)"),
    ("ZTransform[n 2^n,n,z]", "(2*z)/(-2 + z)^2"),
    ("ZTransform[1/n!,n,z]", "E^z^(-1)"),
    (
      "ZTransform[Cos[n],n,z]",
      "(z*(z - Cos[1]))/(1 + z^2 - 2*z*Cos[1])",
    ),
    ("ZTransform[n^3,n,z]", "(z*(1 + 4*z + z^2))/(-1 + z)^4"),
    ("ZTransform[1/(n+1),n,z]", "-(z*Log[1 - z^(-1)])"),
    ("ZTransform[UnitStep[n-2],n,z]", "1/((-1 + z)*z)"),
    (
      "ZTransform[a^n Sin[b n],n,z]",
      "(a*z*Sin[b])/(a^2 + z^2 - 2*a*z*Cos[b])",
    ),
    ("ZTransform[n^2 2^n,n,z]", "(2*z*(2 + z))/(-2 + z)^3"),
    ("ZTransform[n a^n,n,z]", "(a*z)/(a - z)^2"),
    ("ZTransform[(-1)^n,n,z]", "z/(1 + z)"),
    ("ZTransform[n(n-1),n,z]", "(2*z)/(-1 + z)^3"),
    ("ZTransform[Binomial[n,2],n,z]", "z/(-1 + z)^3"),
    ("ZTransform[2^n/n!,n,z]", "E^(2/z)"),
    ("ZTransform[Sin[n Pi/2],n,z]", "z/(1 + z^2)"),
    ("ZTransform[DiscreteDelta[n],n,z]", "1"),
    ("ZTransform[DiscreteDelta[n-3],n,z]", "z^(-3)"),
    ("ZTransform[KroneckerDelta[n],n,z]", "1"),
    ("ZTransform[UnitStep[n-1],n,z]", "(-1 + z)^(-1)"),
    ("ZTransform[UnitStep[n-1] 2^n,n,z]", "2/(-2 + z)"),
    ("ZTransform[n UnitStep[n-1],n,z]", "z/(-1 + z)^2"),
    ("ZTransform[Fibonacci[n],n,z]", "z/(-1 - z + z^2)"),
    ("ZTransform[E^(-n),n,z]", "(E*z)/(-1 + E*z)"),
    ("ZTransform[a^n/n!,n,z]", "E^(a/z)"),
    ("ZTransform[(1/2)^n,n,z]", "(2*z)/(-1 + 2*z)"),
    (
      "ZTransform[Cosh[n],n,z]",
      "(z*(z - Cosh[1]))/(1 + z^2 - 2*z*Cosh[1])",
    ),
    (
      "ZTransform[2^n+3^n,n,z]",
      "(z*(-5 + 2*z))/((-3 + z)*(-2 + z))",
    ),
    (
      "ZTransform[a[n+1],n,z]",
      "-(z*a[0]) + z*ZTransform[a[n], n, z]",
    ),
    (
      "ZTransform[a[n+2],n,z]",
      "-(z^2*a[0]) - z*a[1] + z^2*ZTransform[a[n], n, z]",
    ),
    ("ZTransform[a[n-1],n,z]", "a[-1] + ZTransform[a[n], n, z]/z"),
    (
      "ZTransform[1/(2n+1),n,z]",
      "ArcTanh[Sqrt[z^(-1)]]/Sqrt[z^(-1)]",
    ),
    (
      "ZTransform[HarmonicNumber[n],n,z]",
      "Log[1 - z^(-1)]/(-1 + z^(-1))",
    ),
    ("ZTransform[1/(2n)!,n,z]", "Cosh[Sqrt[z^(-1)]]"),
    ("ZTransform[2^(n+1),n,z]", "(2*z)/(-2 + z)"),
    ("ZTransform[(n+1)(n+2)/2,n,z]", "z^3/(-1 + z)^3"),
    (
      "Limit[ExpIntegralEi[-t]-ExpIntegralEi[-3t],t->0]",
      "-Log[3]",
    ),
    (
      "Limit[Log[t]/s-Log[t+s t]/s,t->0,Direction->\"FromAbove\"]",
      "-(Log[1 + s]/s)",
    ),
    (
      "Limit[Gamma[0,t]-Gamma[0,s t],t->0,Direction->\"FromAbove\"]",
      "Log[s]",
    ),
    (
      "Limit[Log[Sin[2t]]-Log[t],t->0,Direction->\"FromAbove\"]",
      "Log[2]",
    ),
    (
      "Limit[Log[-t]-Log[t],t->0,Direction->\"FromAbove\"]",
      "I*Pi",
    ),
    ("Limit[ExpIntegralEi[t]-Log[t],t->0]", "Indeterminate"),
    (
      "Integrate[ExpIntegralEi[-t] E^(-s t),{t,0,Infinity},Assumptions->s>0]",
      "-(Log[1 + s]/s)",
    ),
    (
      "Integrate[ExpIntegralEi[-t] E^(-2 t),{t,0,Infinity}]",
      "-1/2*Log[3]",
    ),
    (
      "RSolve[a[n] == a[n+1] + n, a[n], n]",
      "{{a[n] -> -1/2*((-1 + n)*n) + C[1]}}",
    ),
    (
      "RSolve[{a[n] == a[n+1] + n, a[0]==0}, a[n], n]",
      "{{a[n] -> -1/2*((-1 + n)*n)}}",
    ),
    (
      "RSolve[{a[n] == a[n+1] + n, a[0]==1}, a[n], n]",
      "{{a[n] -> (2 + n - n^2)/2}}",
    ),
    ("Solve[Sqrt[x+3]+Sqrt[x-2]==5,x]", "{{x -> 6}}"),
    (
      "Solve[x^4-5x^2+4==0,x]",
      "{{x -> -2}, {x -> -1}, {x -> 1}, {x -> 2}}",
    ),
    (
      "Solve[{x+y==3,x y==2},{x,y}]",
      "{{x -> 1, y -> 2}, {x -> 2, y -> 1}}",
    ),
    ("Solve[Log[x]+Log[x-1]==Log[2],x]", "{{x -> 2}}"),
    (
      "Solve[2^x==8,x]",
      "{{x -> ConditionalExpression[((2*I)*Pi*C[1])/Log[2] + Log[8]/Log[2], Element[C[1], Integers]]}}",
    ),
    (
      "Solve[Sin[x]==1/2&&0<x<2Pi,x]",
      "{{x -> Pi/6}, {x -> (5*Pi)/6}}",
    ),
    ("Reduce[x^2-3x+2>0,x]", "x < 1 || x > 2"),
    (
      "Reduce[Abs[x-1]<2,x,Reals]",
      "Inequality[-1, Less, x, Less, 3]",
    ),
    (
      "Reduce[x^2+y^2==25&&x>0&&y>0,{x,y},Integers]",
      "(x == 3 && y == 4) || (x == 4 && y == 3)",
    ),
    ("Reduce[(x-1)/(x+2)>=0,x]", "x < -2 || x >= 1"),
    (
      "Reduce[a x==b,x]",
      "(b == 0 && a == 0) || (a != 0 && x == b/a)",
    ),
    (
      "FindInstance[x^2+y^2==13&&x>0&&y>0,{x,y},Integers]",
      "{{x -> 2, y -> 3}}",
    ),
    (
      "FindInstance[x^2-2y^2==1&&x>1&&y>0,{x,y},Integers]",
      "{{x -> 3, y -> 2}}",
    ),
    ("Minimize[x^2+2x+3,x]", "{2, {x -> -1}}"),
    (
      "Minimize[{x+y,x^2+y^2<=1},{x,y}]",
      "{-Sqrt[2], {x -> -(1/Sqrt[2]), y -> -(1/Sqrt[2])}}",
    ),
    ("Maximize[{x y,x+y==10},{x,y}]", "{25, {x -> 5, y -> 5}}"),
    ("Minimize[{x^2+y^2,x+2y>=5},{x,y}]", "{5, {x -> 1, y -> 2}}"),
    ("MinValue[x^4-3x^2+2,x]", "-1/4"),
  ]);
}

#[test]
fn recurrences_and_transforms_5() {
  check(&[
    ("ArgMin[x^2-4x,x]", "2"),
    ("LinearProgramming[{1,1},{{1,2}},{3}]", "{0, 3/2}"),
    ("FindRoot[Cos[x]==x,{x,1}]", "{x -> 0.7390851332151607}"),
    (
      "RSolve[a[n+1]==2a[n]+1,a[n],n]",
      "{{a[n] -> 2^n*(1 - 2^(-n)) + 2^(-1 + n)*C[1]}}",
    ),
    (
      "RSolve[{a[n+2]==a[n+1]+a[n],a[0]==0,a[1]==1},a[n],n]",
      "{{a[n] -> Fibonacci[n]}}",
    ),
    (
      "DSolve[y'[x]+y[x]==x,y[x],x]",
      "{{y[x] -> -1 + x + C[1]/E^x}}",
    ),
    (
      "DSolve[{y'[x]==y[x]^2,y[0]==1},y[x],x]",
      "{{y[x] -> (1 - x)^(-1)}}",
    ),
    (
      "DSolve[y''[x]+y[x]==Tan[x],y[x],x]",
      "{{y[x] -> -(ArcTanh[Sin[x]]*Cos[x]) + C[1]*Cos[x] + C[2]*Sin[x]}}",
    ),
    (
      "DSolve[x y'[x]==y[x]+x^2,y[x],x]",
      "{{y[x] -> x^2 + x*C[1]}}",
    ),
    (
      "DSolve[x^2 y''[x]+x y'[x]-y[x]==0,y[x],x]",
      "{{y[x] -> C[1]/x + x*C[2]}}",
    ),
    (
      "DSolve[{x'[t]==y[t],y'[t]==-x[t]},{x[t],y[t]},t]",
      "{{x[t] -> C[1]*Cos[t] + C[2]*Sin[t], y[t] -> C[2]*Cos[t] - C[1]*Sin[t]}}",
    ),
    (
      "DSolve[y''[x]==y'[x]^2,y[x],x]",
      "{{y[x] -> C[2] - Log[x + C[1]]}}",
    ),
    (
      "DSolve[D[u[x,t],t]==D[u[x,t],x],u[x,t],{x,t}]",
      "{{u[x, t] -> C[1][t + x]}}",
    ),
    (
      "Series[Exp[Sin[x]],{x,0,5}]",
      "SeriesData[x, 0, {1, 1, 1/2, 0, -1/8, -1/15}, 0, 6, 1]",
    ),
    (
      "Series[Log[Cos[x]],{x,0,6}]",
      "SeriesData[x, 0, {-1/2, 0, -1/12, 0, -1/45}, 2, 7, 1]",
    ),
    (
      "Series[1/(1-x-x^2),{x,0,6}]",
      "SeriesData[x, 0, {1, 1, 2, 3, 5, 8, 13}, 0, 7, 1]",
    ),
    (
      "Series[Sqrt[1+x],{x,Infinity,3}]",
      "SeriesData[x, Infinity, {1, 0, 1/2, 0, -1/8, 0, 1/16}, -1, 7, 2]",
    ),
    (
      "Series[Gamma[x],{x,0,2}]",
      "SeriesData[x, 0, {1, -EulerGamma, (6*EulerGamma^2 + Pi^2)/12, (-2*EulerGamma^3 - EulerGamma*Pi^2 + 2*PolyGamma[2, 1])/12}, -1, 3, 1]",
    ),
    (
      "Series[Tan[x],{x,Pi/2,3}]",
      "SeriesData[x, Pi/2, {-1, 0, 1/3, 0, 1/45}, -1, 4, 1]",
    ),
    (
      "Series[x^x,{x,0,3}]",
      "SeriesData[x, 0, {1, Log[x], Log[x]^2/2, Log[x]^3/6}, 0, 4, 1]",
    ),
    (
      "Series[Zeta[s],{s,1,2}]",
      "SeriesData[s, 1, {1, EulerGamma, -StieltjesGamma[1], StieltjesGamma[2]/2}, -1, 3, 1]",
    ),
    (
      "Normal[Series[ArcTan[x],{x,Infinity,5}]]",
      "Pi/2 - 1/(5*x^5) + 1/(3*x^3) - x^(-1)",
    ),
    (
      "SeriesCoefficient[1/(1-x)^2,{x,0,n}]",
      "Piecewise[{{1 + n, n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[Exp[2x],{x,0,n}]",
      "Piecewise[{{2^n/n!, n >= 0}}, 0]",
    ),
    ("Residue[1/(z^2+1),{z,I}]", "-1/2*I"),
    ("Residue[Gamma[z],{z,-2}]", "1/2"),
    ("Residue[Exp[1/z],{z,0}]", "1"),
    ("Limit[(1+a/x)^x,x->Infinity]", "E^a"),
    ("Limit[(Sin[x]-x)/x^3,x->0]", "-1/6"),
    ("Limit[x^2 Log[x],x->0]", "0"),
    ("Limit[(3^x+5^x)^(1/x),x->Infinity]", "5"),
    ("Limit[Sin[x]/x,x->Infinity]", "0"),
    ("Limit[(x^x-1)/(x-1),x->1]", "1"),
    ("Limit[Gamma[x+1/2]/Gamma[x]/Sqrt[x],x->Infinity]", "1"),
    ("LaplaceTransform[t^2 E^(-3t),t,s]", "2/(3 + s)^3"),
    ("LaplaceTransform[HeavisideTheta[t-2],t,s]", "1/(E^(2*s)*s)"),
    (
      "InverseLaplaceTransform[1/(s(s+1)^2),s,t]",
      "(-1 + E^t - t)/E^t",
    ),
    (
      "InverseLaplaceTransform[E^(-2s)/s^2,s,t]",
      "(-2 + t)*HeavisideTheta[-2 + t]",
    ),
    ("FourierTransform[E^(-t^2),t,w]", "1/(Sqrt[2]*E^(w^2/4))"),
    ("FourierTransform[1/(1+t^2),t,w]", "Sqrt[Pi/2]/E^Abs[w]"),
    ("FourierTransform[UnitBox[t],t,w]", "Sinc[w/2]/Sqrt[2*Pi]"),
    (
      "InverseFourierTransform[E^(-w^2),w,t]",
      "1/(Sqrt[2]*E^(t^2/4))",
    ),
    (
      "FourierSeries[x,x,3]",
      "I/E^(I*x) - I*E^(I*x) - (I/2)/E^((2*I)*x) + (I/2)*E^((2*I)*x) + (I/3)/E^((3*I)*x) - (I/3)*E^((3*I)*x)",
    ),
    ("FourierSinCoefficient[x,x,n]", "(-2*(-1)^n)/n"),
    (
      "FourierTrigSeries[x^2,x,3]",
      "Pi^2/3 + 4*(-Cos[x] + Cos[2*x]/4 - Cos[3*x]/9)",
    ),
    ("ZTransform[n^2,n,z]", "(z*(1 + z))/(-1 + z)^3"),
    ("ZTransform[2^n,n,z]", "z/(-2 + z)"),
    ("InverseZTransform[z/(z-1),z,n]", "1"),
    ("MellinTransform[E^(-x),x,s]", "Gamma[s]"),
    ("MellinTransform[1/(1+x),x,s]", "Pi*Csc[Pi*s]"),
    ("Convolve[E^(-x^2),E^(-x^2),x,y]", "Sqrt[Pi/2]/E^(y^2/2)"),
    ("Convolve[UnitBox[x],UnitBox[x],x,y]", "UnitTriangle[y]"),
  ]);
}

#[test]
fn messages_for_recurrences_and_transforms() {
  check_messages(&[]);
}

#[test]
fn antiderivatives_and_order() {
  check(&[
    (
      "Integrate[x^2 Sin[x],x]",
      "-((-2 + x^2)*Cos[x]) + 2*x*Sin[x]",
    ),
    (
      "Integrate[Sec[x]^3,x]",
      "ArcTanh[Sin[x]]/2 + (Sec[x]*Tan[x])/2",
    ),
    (
      "Integrate[Tan[x]^4,x]",
      "ArcTan[Tan[x]] - Tan[x] + Tan[x]^3/3",
    ),
    ("Integrate[1/(x^2-1),x]", "Log[1 - x]/2 - Log[1 + x]/2"),
    (
      "Integrate[1/(x^4+1),x]",
      "(-2*ArcTan[1 - Sqrt[2]*x] + 2*ArcTan[1 + Sqrt[2]*x] - Log[1 - Sqrt[2]*x + x^2] + Log[1 + Sqrt[2]*x + x^2])/(4*Sqrt[2])",
    ),
    (
      "Integrate[1/(x^3+1),x]",
      "ArcTan[(-1 + 2*x)/Sqrt[3]]/Sqrt[3] + Log[1 + x]/3 - Log[1 - x + x^2]/6",
    ),
    (
      "Integrate[x/(x^2+2x+5),x]",
      "-1/2*ArcTan[(1 + x)/2] + Log[5 + 2*x + x^2]/2",
    ),
    (
      "Integrate[Sqrt[1-x^2],x]",
      "(x*Sqrt[1 - x^2] + ArcSin[x])/2",
    ),
    (
      "Integrate[Sqrt[x^2+1],x]",
      "(x*Sqrt[1 + x^2] + ArcSinh[x])/2",
    ),
    (
      "Integrate[Sqrt[x^2-1],x]",
      "(x*Sqrt[-1 + x^2])/2 - ArcTanh[x/Sqrt[-1 + x^2]]/2",
    ),
    ("Integrate[1/Sqrt[x^2+4],x]", "Log[x + Sqrt[4 + x^2]]"),
    (
      "Integrate[x^2 Sqrt[1+x^2],x]",
      "(Sqrt[1 + x^2]*(x + 2*x^3))/8 - ArcTanh[x/Sqrt[1 + x^2]]/8",
    ),
    ("Integrate[1/(x Sqrt[x^2-1]),x]", "ArcTan[Sqrt[-1 + x^2]]"),
    ("Integrate[1/(x^2 Sqrt[1+x^2]),x]", "-(Sqrt[1 + x^2]/x)"),
    (
      "Integrate[Sqrt[x]/(1+x),x]",
      "2*Sqrt[x] - 2*ArcTan[Sqrt[x]]",
    ),
    ("Integrate[Log[x]^2,x]", "x*(2 - 2*Log[x] + Log[x]^2)"),
    (
      "Integrate[x Log[x+1],x]",
      "(-((-2 + x)*x) + 2*(-1 + x^2)*Log[1 + x])/4",
    ),
    ("Integrate[Log[x]/x^2,x]", "(-1 - Log[x])/x"),
    (
      "Integrate[Log[x^2+1],x]",
      "-2*x + 2*ArcTan[x] + x*Log[1 + x^2]",
    ),
    ("Integrate[ArcTan[x],x]", "x*ArcTan[x] - Log[1 + x^2]/2"),
    ("Integrate[x ArcTan[x],x]", "(-x + (1 + x^2)*ArcTan[x])/2"),
    ("Integrate[ArcSin[x],x]", "Sqrt[1 - x^2] + x*ArcSin[x]"),
    (
      "Integrate[ArcSin[x]^2,x]",
      "-2*x + 2*Sqrt[1 - x^2]*ArcSin[x] + x*ArcSin[x]^2",
    ),
    (
      "Integrate[x ArcSin[x],x]",
      "(x*Sqrt[1 - x^2] + (-1 + 2*x^2)*ArcSin[x])/4",
    ),
    ("Integrate[E^x Sin[x],x]", "(E^x*(-Cos[x] + Sin[x]))/2"),
    (
      "Integrate[E^(2x)Cos[3x],x]",
      "(E^(2*x)*(2*Cos[3*x] + 3*Sin[3*x]))/13",
    ),
    ("Integrate[E^(-x^2),x]", "(Sqrt[Pi]*Erf[x])/2"),
    (
      "Integrate[x^2 E^(-x^2),x]",
      "-1/2*x/E^x^2 + (Sqrt[Pi]*Erf[x])/4",
    ),
    ("Integrate[Sin[x]/x,x]", "SinIntegral[x]"),
    ("Integrate[Cos[x]/x^2,x]", "-(Cos[x]/x) - SinIntegral[x]"),
    ("Integrate[Sin[x^2],x]", "Sqrt[Pi/2]*FresnelS[Sqrt[2/Pi]*x]"),
    ("Integrate[E^x/x,x]", "ExpIntegralEi[x]"),
    ("Integrate[1/Log[x],x]", "LogIntegral[x]"),
    ("Integrate[Log[Log[x]],x]", "x*Log[Log[x]] - LogIntegral[x]"),
    (
      "Integrate[Sin[Log[x]],x]",
      "-1/2*(x*Cos[Log[x]]) + (x*Sin[Log[x]])/2",
    ),
    ("Integrate[E^x/(1+E^(2x)),x]", "ArcTan[E^x]"),
    (
      "Integrate[1/(1+Sin[x]),x]",
      "(2*Sin[x/2])/(Cos[x/2] + Sin[x/2])",
    ),
    (
      "Integrate[1/(2+Cos[x]),x]",
      "(2*ArcTan[Tan[x/2]/Sqrt[3]])/Sqrt[3]",
    ),
    ("Integrate[Sin[x]^2 Cos[x]^2,x]", "x/8 - Sin[4*x]/32"),
    ("Integrate[Sin[x]^3,x]", "(-3*Cos[x])/4 + Cos[3*x]/12"),
    (
      "Integrate[Sin[x]^4,x]",
      "(3*x)/8 - Sin[2*x]/4 + Sin[4*x]/32",
    ),
    ("Integrate[Sin[3x]Cos[2x],x]", "-1/2*Cos[x] - Cos[5*x]/10"),
    ("Integrate[Csc[x],x]", "-ArcTanh[Cos[x]]"),
    ("Integrate[Sec[x],x]", "ArcCoth[Sin[x]]"),
    ("Integrate[Cot[x]^2,x]", "-ArcTan[Tan[x]] - Cot[x]"),
    ("Integrate[Tanh[x],x]", "Log[Cosh[x]]"),
    ("Integrate[Sinh[x]^2,x]", "-1/2*x + Sinh[2*x]/4"),
    ("Integrate[Sech[x],x]", "-ArcCot[Sinh[x]]"),
    ("Integrate[x Sinh[x],x]", "x*Cosh[x] - Sinh[x]"),
    (
      "Integrate[Sqrt[1+Sin[x]],x]",
      "(2*(-Cos[x/2] + Sin[x/2])*Sqrt[1 + Sin[x]])/(Cos[x/2] + Sin[x/2])",
    ),
    (
      "Integrate[Sqrt[1-Cos[x]],x]",
      "-2*Sqrt[1 - Cos[x]]*Cot[x/2]",
    ),
    ("Integrate[x/Sqrt[1+x],x]", "(2*(-2 + x)*Sqrt[1 + x])/3"),
    ("Integrate[1/(x(1+x^2)),x]", "Log[x] - Log[1 + x^2]/2"),
    (
      "Integrate[(x^2+1)/(x^4+1),x]",
      "(-ArcTan[1 - Sqrt[2]*x] + ArcTan[1 + Sqrt[2]*x])/Sqrt[2]",
    ),
    (
      "Integrate[(2x+3)/(x^2+x+1),x]",
      "(4*ArcTan[(1 + 2*x)/Sqrt[3]])/Sqrt[3] + Log[1 + x + x^2]",
    ),
    ("Integrate[x^x(1+Log[x]),x]", "x^x"),
    ("Integrate[2^x x,x]", "(2^x*(-1 + x*Log[2]))/Log[2]^2"),
    ("Integrate[a^x,x]", "a^x/Log[a]"),
    ("Integrate[x^n,x]", "x^(1 + n)/(1 + n)"),
    ("Integrate[(a x+b)^n,x]", "(b + a*x)^(1 + n)/(a*(1 + n))"),
    (
      "Integrate[1/(a x^2+b),x]",
      "ArcTan[(Sqrt[a]*x)/Sqrt[b]]/(Sqrt[a]*Sqrt[b])",
    ),
    ("Integrate[1/(a^2+b^2 x^2),x]", "ArcTan[(b*x)/a]/(a*b)"),
    (
      "Integrate[1/(a x^2+b x+c),x]",
      "(2*ArcTan[(b + 2*a*x)/Sqrt[-b^2 + 4*a*c]])/Sqrt[-b^2 + 4*a*c]",
    ),
    ("Integrate[Sqrt[a x+b],x]", "(2*(b + a*x)^(3/2))/(3*a)"),
    (
      "Integrate[Sqrt[a^2-x^2],x]",
      "(x*Sqrt[a^2 - x^2])/2 + (a^2*ArcTan[x/Sqrt[a^2 - x^2]])/2",
    ),
    ("Integrate[1/Sqrt[a^2+x^2],x]", "Log[x + Sqrt[a^2 + x^2]]"),
    (
      "Integrate[E^(a x)Cos[b x],x]",
      "(E^(a*x)*(a*Cos[b*x] + b*Sin[b*x]))/(a^2 + b^2)",
    ),
    (
      "Integrate[Sin[a x]Sin[b x],x]",
      "Sin[(a - b)*x]/(2*(a - b)) - Sin[(a + b)*x]/(2*(a + b))",
    ),
    ("Integrate[x Cos[a x],x]", "Cos[a*x]/a^2 + (x*Sin[a*x])/a"),
    ("Integrate[Cos[x]^n Sin[x],x]", "-(Cos[x]^(1 + n)/(1 + n))"),
    ("Integrate[BesselJ[1,x],x]", "-BesselJ[0, x]"),
    (
      "Integrate[x BesselJ[0,x],x]",
      "(x^2*Hypergeometric0F1Regularized[2, -1/4*x^2])/2",
    ),
    ("Integrate[Erf[x],x]", "1/(E^x^2*Sqrt[Pi]) + x*Erf[x]"),
    (
      "Integrate[x Erf[x],x]",
      "((2*x)/(E^x^2*Sqrt[Pi]) + (-1 + 2*x^2)*Erf[x])/4",
    ),
    ("Integrate[ExpIntegralEi[x],x]", "-E^x + x*ExpIntegralEi[x]"),
    ("Integrate[SinIntegral[x],x]", "Cos[x] + x*SinIntegral[x]"),
    ("Integrate[LogGamma[x],x]", "PolyGamma[-2, x]"),
    ("Integrate[PolyGamma[0,x],x]", "LogGamma[x]"),
    ("Integrate[Zeta[2,x],x]", "PolyGamma[0, x]"),
    (
      "Integrate[Gamma[2,x],x]",
      "(-2 - 2*x - x^2)/E^x + x*Gamma[2, x]",
    ),
  ]);
}

#[test]
fn antiderivatives_and_order_2() {
  check(&[
    (
      "Integrate[EllipticK[x],x]",
      "2*EllipticE[x] - 2*EllipticK[x] + 2*x*EllipticK[x]",
    ),
    ("Integrate[Abs[x],x]", "Integrate[Abs[x], x]"),
    ("Integrate[Sign[x],x]", "Integrate[Sign[x], x]"),
    ("Integrate[UnitStep[x-1],x]", "(-1 + x)*UnitStep[-1 + x]"),
    ("Integrate[Floor[x],x]", "Integrate[Floor[x], x]"),
    (
      "Integrate[Max[x,1],x]",
      "Piecewise[{{x, x <= 1}}, 1/2 + x^2/2]",
    ),
    (
      "Integrate[Piecewise[{{x,x<1},{1,True}}],x]",
      "Piecewise[{{x^2/2, x <= 1}}, -1/2 + x]",
    ),
    ("Integrate[f'[x],x]", "f[x]"),
    ("Integrate[f[x]f'[x],x]", "f[x]^2/2"),
    ("Integrate[f'[x]/f[x],x]", "Log[f[x]]"),
    ("Integrate[x f'[x]+f[x],x]", "x*f[x]"),
    ("Integrate[E^Sin[x]Cos[x],x]", "E^Sin[x]"),
    ("Integrate[Cos[x]/(1+Sin[x]^2),x]", "ArcTan[Sin[x]]"),
    ("Integrate[x^3 E^(x^2),x]", "(E^x^2*(-1 + x^2))/2"),
    ("Integrate[x/(1+x^4),x]", "ArcTan[x^2]/2"),
    ("Integrate[Log[x]/(x(1+Log[x]^2)),x]", "Log[1 + Log[x]^2]/2"),
    ("Integrate[1/(x Log[x]),x]", "Log[Log[x]]"),
    (
      "Integrate[ArcTan[Sqrt[x]],x]",
      "-Sqrt[x] + (1 + x)*ArcTan[Sqrt[x]]",
    ),
    ("Integrate[E^Sqrt[x],x]", "2*E^Sqrt[x]*(-1 + Sqrt[x])"),
    (
      "Integrate[Sin[Sqrt[x]],x]",
      "-2*Sqrt[x]*Cos[Sqrt[x]] + 2*Sin[Sqrt[x]]",
    ),
    (
      "Integrate[Log[x+Sqrt[1+x^2]],x]",
      "-Sqrt[1 + x^2] + x*Log[x + Sqrt[1 + x^2]]",
    ),
    (
      "Integrate[Log[x]/(1+x),x]",
      "Log[x]*Log[1 + x] + PolyLog[2, -x]",
    ),
    ("Integrate[Log[1+x]/x,x]", "-PolyLog[2, -x]"),
    (
      "Integrate[Log[x]/(1-x),x]",
      "-(Log[1 - x]*Log[x]) - PolyLog[2, x]",
    ),
    (
      "Integrate[Log[x]Log[1+x],x]",
      "2*x - Log[1 + x] - x*Log[1 + x] + Log[x]*(-x + (1 + x)*Log[1 + x]) + PolyLog[2, -x]",
    ),
    (
      "Integrate[x/(E^x-1),x]",
      "x*Log[1 - E^(-x)] - PolyLog[2, E^(-x)]",
    ),
    (
      "Integrate[x Tan[x],x]",
      "(I/2)*x^2 - x*Log[1 + E^((2*I)*x)] + (I/2)*PolyLog[2, -E^((2*I)*x)]",
    ),
    ("Integrate[x Sec[x]^2,x]", "Log[Cos[x]] + x*Tan[x]"),
    (
      "Integrate[x^2/(1+E^x),x]",
      "-(x^2*Log[1 + E^(-x)]) + 2*x*PolyLog[2, -E^(-x)] + 2*PolyLog[3, -E^(-x)]",
    ),
    (
      "Integrate[Sqrt[1+x^3],x]",
      "x*Hypergeometric2F1[-1/2, 1/3, 4/3, -x^3]",
    ),
    ("Integrate[1/Sqrt[1-x^4],x]", "EllipticF[ArcSin[x], -1]"),
    ("Integrate[Sqrt[Sin[x]],x]", "-2*EllipticE[(Pi/2 - x)/2, 2]"),
    ("Integrate[1/Sqrt[1-k^2 Sin[x]^2],x]", "EllipticF[x, k^2]"),
    (
      "Integrate[(1+x^2)^(1/3),x]",
      "x*Hypergeometric2F1[-1/3, 1/2, 3/2, -x^2]",
    ),
    (
      "Integrate[x^(1/3)(1-x)^(1/2),x]",
      "(3*x^(4/3)*Hypergeometric2F1[-1/2, 4/3, 7/3, x])/4",
    ),
    (
      "Integrate[Sin[x]/(1+x),x]",
      "-(CosIntegral[1 + x]*Sin[1]) + Cos[1]*SinIntegral[1 + x]",
    ),
    (
      "Integrate[E^x/(1+x)^2,x]",
      "-(E^x/(1 + x)) + ExpIntegralEi[1 + x]/E",
    ),
    ("Integrate[x E^x/(1+x)^2,x]", "E^x/(1 + x)"),
    (
      "Integrate[Cos[x]Cosh[x],x]",
      "(Cosh[x]*Sin[x])/2 + (Cos[x]*Sinh[x])/2",
    ),
    (
      "Integrate[x^2 E^(-a x^2),x]",
      "-1/2*x/(a*E^(a*x^2)) + (Sqrt[Pi]*Erf[Sqrt[a]*x])/(4*a^(3/2))",
    ),
    (
      "Integrate[x^2 E^(x^2),x]",
      "(E^x^2*x)/2 - (Sqrt[Pi]*Erfi[x])/4",
    ),
    (
      "Integrate[x^2 E^(-x^2/2),x]",
      "-(x/E^(x^2/2)) + Sqrt[Pi/2]*Erf[x/Sqrt[2]]",
    ),
    (
      "Integrate[x^2 Erf[x],x]",
      "(1 + x^2 + E^x^2*Sqrt[Pi]*x^3*Erf[x])/(3*E^x^2*Sqrt[Pi])",
    ),
    (
      "Integrate[x^3 Erf[x],x]",
      "((3*x)/(8*Sqrt[Pi]) + x^3/(4*Sqrt[Pi]))/E^x^2 - (3*Erf[x])/16 + (x^4*Erf[x])/4",
    ),
    (
      "Integrate[E^x Erf[x],x]",
      "E^(1/4)*Erf[1/2 - x] + E^x*Erf[x]",
    ),
    (
      "Integrate[x Erf[a x],x]",
      "((2*x)/(a*E^(a^2*x^2)*Sqrt[Pi]) + (-a^(-2) + 2*x^2)*Erf[a*x])/4",
    ),
    (
      "Integrate[x Erfc[x],x]",
      "(Erf[x] + 2*x*(-(1/(E^x^2*Sqrt[Pi])) + x*Erfc[x]))/4",
    ),
    (
      "Integrate[x Erfi[x],x]",
      "((-2*E^x^2*x)/Sqrt[Pi] + Erfi[x] + 2*x^2*Erfi[x])/4",
    ),
    (
      "Integrate[Erf[x]^2,x]",
      "(2*Erf[x])/(E^x^2*Sqrt[Pi]) + x*Erf[x]^2 - Sqrt[2/Pi]*Erf[Sqrt[2]*x]",
    ),
    ("Integrate[E^(-x^2) Erf[x],x]", "(Sqrt[Pi]*Erf[x]^2)/4"),
    ("Integrate[Sqrt[1+Cos[x]],x]", "2*Sqrt[1 + Cos[x]]*Tan[x/2]"),
    (
      "Integrate[Sqrt[1-Sin[x]],x]",
      "(2*(Cos[x/2] + Sin[x/2])*Sqrt[1 - Sin[x]])/(Cos[x/2] - Sin[x/2])",
    ),
    ("Integrate[Sqrt[1+Cos[2x]],x]", "Sqrt[1 + Cos[2*x]]*Tan[x]"),
    (
      "Integrate[1/(x^2+4)^2,x]",
      "x/(8*(4 + x^2)) + ArcTan[x/2]/16",
    ),
    (
      "Integrate[x^2/(x^2+1)^2,x]",
      "-1/2*x/(1 + x^2) + ArcTan[x]/2",
    ),
    (
      "Integrate[1/(x^2+a^2)^2,x]",
      "((a*x)/(a^2 + x^2) + ArcTan[x/a])/(2*a^3)",
    ),
    (
      "Integrate[1/(x(x^2+1)^2),x]",
      "1/(2*(1 + x^2)) + Log[x] - Log[1 + x^2]/2",
    ),
    ("Integrate[1/((x-1)(x-2)),x]", "-Log[1 - x] + Log[2 - x]"),
    (
      "Integrate[1/((x-1)(x+2)(x-3)),x]",
      "-1/6*Log[1 - x] + Log[3 - x]/10 + Log[2 + x]/15",
    ),
    (
      "Integrate[x/((x-1)(x-2)(x-3)),x]",
      "Log[1 - x]/2 - 2*Log[2 - x] + (3*Log[3 - x])/2",
    ),
    (
      "Integrate[1/(x(x-1)(x-2)),x]",
      "-Log[1 - x] + Log[2 - x]/2 + Log[x]/2",
    ),
    ("Integrate[x^2/(x^3+1),x]", "Log[1 + x^3]/3"),
    ("Integrate[x^3/(x^4-1),x]", "Log[-1 + x^4]/4"),
    (
      "Integrate[1/(x^3-8),x]",
      "-1/4*ArcTan[(1 + x)/Sqrt[3]]/Sqrt[3] + Log[2 - x]/12 - Log[4 + 2*x + x^2]/24",
    ),
    (
      "Integrate[1/(x^4-1),x]",
      "-1/2*ArcTan[x] + Log[1 - x]/4 - Log[1 + x]/4",
    ),
    (
      "Integrate[1/(x^4+4),x]",
      "-1/8*ArcTan[1 - x] + ArcTan[1 + x]/8 - Log[2 - 2*x + x^2]/16 + Log[2 + 2*x + x^2]/16",
    ),
    (
      "Integrate[x^2/(x^4+1),x]",
      "(-2*ArcTan[1 - Sqrt[2]*x] + 2*ArcTan[1 + Sqrt[2]*x] + Log[1 - Sqrt[2]*x + x^2] - Log[1 + Sqrt[2]*x + x^2])/(4*Sqrt[2])",
    ),
    (
      "Integrate[x/(a x^2+b x+c),x]",
      "((-2*b*ArcTan[(b + 2*a*x)/Sqrt[-b^2 + 4*a*c]])/Sqrt[-b^2 + 4*a*c] + Log[c + x*(b + a*x)])/(2*a)",
    ),
    (
      "Integrate[1/(x^2+b x+c),x]",
      "(2*ArcTan[(b + 2*x)/Sqrt[-b^2 + 4*c]])/Sqrt[-b^2 + 4*c]",
    ),
    ("Integrate[1/(a x+b)^2,x]", "-(1/(a*(b + a*x)))"),
    (
      "Integrate[1/(x Sqrt[a x+b]),x]",
      "(-2*ArcTanh[Sqrt[b + a*x]/Sqrt[b]])/Sqrt[b]",
    ),
    (
      "Integrate[x^2 PolyLog[2,x],x]",
      "(-(x*(6 + 3*x + 2*x^2)) + 6*(-1 + x^3)*Log[1 - x] + 18*x^3*PolyLog[2, x])/54",
    ),
    (
      "Integrate[PolyLog[3,x],x]",
      "x + Log[1 - x] - x*Log[1 - x] - x*PolyLog[2, x] + x*PolyLog[3, x]",
    ),
    ("Integrate[PolyLog[2,x]/x,x]", "PolyLog[3, x]"),
    (
      "Integrate[x PolyLog[2,x],x]",
      "(-(x*(2 + x)) + 2*(-1 + x^2)*Log[1 - x] + 4*x^2*PolyLog[2, x])/8",
    ),
    ("Integrate[LogGamma[2x],x]", "PolyGamma[-2, 2*x]/2"),
    ("Integrate[Zeta[3,x],x]", "-1/2*Zeta[2, x]"),
    ("Integrate[PolyGamma[1,x],x]", "PolyGamma[0, x]"),
    ("Integrate[PolyGamma[x],x]", "LogGamma[x]"),
    ("Integrate[Gamma[0,x],x]", "-E^(-x) + x*Gamma[0, x]"),
  ]);
}

#[test]
fn antiderivatives_and_order_3() {
  check(&[
    (
      "Integrate[Gamma[3,x],x]",
      "(-6 - 6*x - 3*x^2 - x^3)/E^x + x*Gamma[3, x]",
    ),
    ("Integrate[Gamma[a,x],x]", "x*Gamma[a, x] - Gamma[1 + a, x]"),
    (
      "Integrate[x Gamma[0,x],x]",
      "(-1/2 - x/2)/E^x + (x^2*Gamma[0, x])/2",
    ),
    (
      "Integrate[EllipticE[x],x]",
      "(2*EllipticE[x])/3 + (2*x*EllipticE[x])/3 - (2*EllipticK[x])/3 + (2*x*EllipticK[x])/3",
    ),
    ("Integrate[f[x]+x f'[x],x]", "x*f[x]"),
    ("Integrate[f[x]g'[x]+f'[x]g[x],x]", "f[x]*g[x]"),
    (
      "Integrate[f'[x]g[x],x]",
      "Integrate[g[x]*Derivative[1][f][x], x]",
    ),
    ("Integrate[x f''[x],x]", "-f[x] + x*Derivative[1][f][x]"),
    ("Integrate[f'[x^2] x,x]", "f[x^2]/2"),
    ("Integrate[f'[x]Cos[f[x]],x]", "Sin[f[x]]"),
    ("Integrate[E^x(f[x]+f'[x]),x]", "E^x*f[x]"),
    (
      "Integrate[x f'[x],x]",
      "Integrate[x*Derivative[1][f][x], x]",
    ),
    (
      "Integrate[Log[x+Sqrt[x^2-1]],x]",
      "-Sqrt[-1 + x^2] + x*Log[x + Sqrt[-1 + x^2]]",
    ),
    (
      "Integrate[Log[x-Sqrt[1+x^2]],x]",
      "Sqrt[1 + x^2] + x*Log[x - Sqrt[1 + x^2]]",
    ),
    ("Integrate[ArcSinh[x],x]", "-Sqrt[1 + x^2] + x*ArcSinh[x]"),
    (
      "Integrate[ArcCosh[x],x]",
      "-(Sqrt[-1 + x]*Sqrt[1 + x]) + x*ArcCosh[x]",
    ),
    ("Integrate[ArcTanh[x],x]", "x*ArcTanh[x] + Log[1 - x^2]/2"),
    ("Integrate[ArcCot[x],x]", "x*ArcCot[x] + Log[1 + x^2]/2"),
    (
      "Integrate[x^2 ArcTan[x],x]",
      "(-x^2 + 2*x^3*ArcTan[x] + Log[1 + x^2])/6",
    ),
    (
      "Integrate[ArcTan[x]/x,x]",
      "(I/2)*PolyLog[2, (-I)*x] - (I/2)*PolyLog[2, I*x]",
    ),
    (
      "Integrate[ArcTan[x]/x^2,x]",
      "-(ArcTan[x]/x) + Log[x] - Log[1 + x^2]/2",
    ),
    ("Integrate[ArcTan[x]/(1+x^2),x]", "ArcTan[x]^2/2"),
    (
      "Integrate[ArcTan[x]^2,x]",
      "(-I)*ArcTan[x]^2 + x*ArcTan[x]^2 + 2*ArcTan[x]*Log[1 + E^((2*I)*ArcTan[x])] - I*PolyLog[2, -E^((2*I)*ArcTan[x])]",
    ),
    ("Integrate[Log[x]^2/x,x]", "Log[x]^3/3"),
    (
      "Integrate[Log[x]^3,x]",
      "x*(-6 + 6*Log[x] - 3*Log[x]^2 + Log[x]^3)",
    ),
    (
      "Integrate[x^2 Log[x]^2,x]",
      "(x^3*(2 - 6*Log[x] + 9*Log[x]^2))/27",
    ),
    (
      "Integrate[Log[1-x]Log[x],x]",
      "-(x*(-2 + Log[x])) + (-1 + x)*Log[1 - x]*(-1 + Log[x]) - PolyLog[2, x]",
    ),
    (
      "Integrate[Log[1+x]^2,x]",
      "2*x - 2*(1 + x)*Log[1 + x] + (1 + x)*Log[1 + x]^2",
    ),
    (
      "Integrate[Log[1+x]^2/x,x]",
      "Log[-x]*Log[1 + x]^2 + 2*Log[1 + x]*PolyLog[2, 1 + x] - 2*PolyLog[3, 1 + x]",
    ),
    (
      "Integrate[Log[x]^2/(1+x),x]",
      "Log[x]^2*Log[1 + x] + 2*Log[x]*PolyLog[2, -x] - 2*PolyLog[3, -x]",
    ),
    (
      "Integrate[Log[x]/(1+x^2),x]",
      "(I/2)*(Log[1 - I*x]*Log[x] - Log[1 + I*x]*Log[x] - PolyLog[2, (-I)*x] + PolyLog[2, I*x])",
    ),
    ("Integrate[Log[1+x^2]/x,x]", "-1/2*PolyLog[2, -x^2]"),
    (
      "Integrate[Log[1-x^2],x]",
      "-2*x + 2*ArcTanh[x] + x*Log[1 - x^2]",
    ),
    (
      "Integrate[x/(E^x+1),x]",
      "-(x*Log[1 + E^(-x)]) + PolyLog[2, -E^(-x)]",
    ),
    (
      "Integrate[x^2/(E^x-1),x]",
      "x^2*Log[1 - E^(-x)] - 2*x*PolyLog[2, E^(-x)] - 2*PolyLog[3, E^(-x)]",
    ),
    (
      "Integrate[x^3/(E^x-1),x]",
      "x^3*Log[1 - E^(-x)] - 3*x^2*PolyLog[2, E^(-x)] - 6*x*PolyLog[3, E^(-x)] - 6*PolyLog[4, E^(-x)]",
    ),
    (
      "Integrate[x E^x/(1+E^x),x]",
      "x*Log[1 + E^x] + PolyLog[2, -E^x]",
    ),
    ("Integrate[1/(E^x+E^(-x)),x]", "ArcTan[E^x]"),
    ("Integrate[E^(2x)/(1+E^x),x]", "E^x - Log[1 + E^x]"),
    ("Integrate[Log[1+E^x],x]", "-PolyLog[2, -E^x]"),
    ("Integrate[Log[1-E^x],x]", "-PolyLog[2, E^x]"),
    (
      "Integrate[x Cot[x],x]",
      "x*Log[1 - E^((2*I)*x)] - (I/2)*(x^2 + PolyLog[2, E^((2*I)*x)])",
    ),
    (
      "Integrate[x^2 Tan[x],x]",
      "(I/3)*x^3 - x^2*Log[1 + E^((2*I)*x)] + I*x*PolyLog[2, -E^((2*I)*x)] - PolyLog[3, -E^((2*I)*x)]/2",
    ),
    (
      "Integrate[x Csc[x],x]",
      "x*(Log[1 - E^(I*x)] - Log[1 + E^(I*x)]) + I*(PolyLog[2, -E^(I*x)] - PolyLog[2, E^(I*x)])",
    ),
    (
      "Integrate[x Tanh[x],x]",
      "x^2/2 + x*Log[1 + E^(-2*x)] - PolyLog[2, -E^(-2*x)]/2",
    ),
    (
      "Integrate[Log[Sin[x]],x]",
      "-(x*Log[1 - E^((2*I)*x)]) + x*Log[Sin[x]] + (I/2)*(x^2 + PolyLog[2, E^((2*I)*x)])",
    ),
    (
      "Integrate[Log[Cos[x]],x]",
      "(I/2)*x^2 - x*Log[1 + E^((2*I)*x)] + x*Log[Cos[x]] + (I/2)*PolyLog[2, -E^((2*I)*x)]",
    ),
    (
      "Integrate[1/Sqrt[1+x^3],x]",
      "x*Hypergeometric2F1[1/3, 1/2, 4/3, -x^3]",
    ),
    (
      "Integrate[1/Sqrt[1+x^4],x]",
      "-((-1)^(1/4)*EllipticF[I*ArcSinh[(-1)^(1/4)*x], -1])",
    ),
    (
      "Integrate[Sqrt[1-x^4],x]",
      "(x - x^5 + 2*Sqrt[1 - x^4]*EllipticF[ArcSin[x], -1])/(3*Sqrt[1 - x^4])",
    ),
    (
      "Integrate[Sqrt[1+x^4],x]",
      "(x + x^5 - 2*(-1)^(1/4)*Sqrt[1 + x^4]*EllipticF[I*ArcSinh[(-1)^(1/4)*x], -1])/(3*Sqrt[1 + x^4])",
    ),
    (
      "Integrate[x^2/Sqrt[1-x^4],x]",
      "(x^3*Hypergeometric2F1[1/2, 3/4, 7/4, x^4])/3",
    ),
    (
      "Integrate[(1+x^3)^(1/3),x]",
      "x*Hypergeometric2F1[-1/3, 1/3, 4/3, -x^3]",
    ),
    (
      "Integrate[(1+x^3)^(-1/3),x]",
      "ArcTan[(Sqrt[3]*x)/(x + 2*(1 + x^3)^(1/3))]/Sqrt[3] - Log[-x + (1 + x^3)^(1/3)]/3 + Log[x^2 + x*(1 + x^3)^(1/3) + (1 + x^3)^(2/3)]/6",
    ),
    (
      "Integrate[x (1+x^3)^(1/2),x]",
      "(x^2*Hypergeometric2F1[-1/2, 2/3, 5/3, -x^3])/2",
    ),
    ("Integrate[x^2 (1+x^3)^(1/2),x]", "(2*(1 + x^3)^(3/2))/9"),
    (
      "Integrate[(1-x^2)^(1/3),x]",
      "x*Hypergeometric2F1[-1/3, 1/2, 3/2, x^2]",
    ),
    (
      "Integrate[(1+x^2)^(3/2),x]",
      "(x*Sqrt[1 + x^2]*(5 + 2*x^2))/8 + (3*ArcTanh[x/Sqrt[1 + x^2]])/8",
    ),
    (
      "Integrate[(a+b x^n)^p,x]",
      "(x*(a + b*x^n)^p*Hypergeometric2F1[n^(-1), -p, 1 + n^(-1), -((b*x^n)/a)])/(1 + (b*x^n)/a)^p",
    ),
    (
      "Integrate[1/(1+x^n),x]",
      "x*Hypergeometric2F1[1, n^(-1), 1 + n^(-1), -x^n]",
    ),
    (
      "Integrate[x^m/(1+x^n),x]",
      "(x^(1 + m)*Hypergeometric2F1[1, (1 + m)/n, 1 + (1 + m)/n, -x^n])/(1 + m)",
    ),
    ("Integrate[Sqrt[Cos[x]],x]", "2*EllipticE[x/2, 2]"),
    (
      "Integrate[1/Sqrt[Sin[x]],x]",
      "-2*EllipticF[(Pi/2 - x)/2, 2]",
    ),
    (
      "Integrate[Sin[x]^(3/2),x]",
      "(-2*(EllipticF[(Pi - 2*x)/4, 2] + Cos[x]*Sqrt[Sin[x]]))/3",
    ),
    (
      "Integrate[Sin[x]^(1/3),x]",
      "(3*Sqrt[Cos[x]^2]*Hypergeometric2F1[1/2, 2/3, 5/3, Sin[x]^2]*Sec[x]*Sin[x]^(4/3))/4",
    ),
    (
      "Integrate[Sin[x]^n,x]",
      "(Sqrt[Cos[x]^2]*Hypergeometric2F1[1/2, (1 + n)/2, (3 + n)/2, Sin[x]^2]*Sec[x]*Sin[x]^(1 + n))/(1 + n)",
    ),
    (
      "Integrate[Cos[x]^n,x]",
      "-((Cos[x]^(1 + n)*Csc[x]*Hypergeometric2F1[1/2, (1 + n)/2, (3 + n)/2, Cos[x]^2]*Sqrt[Sin[x]^2])/(1 + n))",
    ),
    (
      "Integrate[Tan[x]^n,x]",
      "(Hypergeometric2F1[1, (1 + n)/2, (3 + n)/2, -Tan[x]^2]*Tan[x]^(1 + n))/(1 + n)",
    ),
    ("Integrate[Sqrt[1-k^2 Sin[x]^2],x]", "EllipticE[x, k^2]"),
    ("Integrate[Sqrt[1+Sin[x]^2],x]", "EllipticE[x, -1]"),
    ("Integrate[Sqrt[Sin[x]]Cos[x],x]", "(2*Sin[x]^(3/2))/3"),
    ("Integrate[Tan[x]^2 Sec[x]^2,x]", "Tan[x]^3/3"),
    (
      "Integrate[Sec[x]^5,x]",
      "(3*ArcTanh[Sin[x]])/8 + (3*Sec[x]*Tan[x])/8 + (Sec[x]^3*Tan[x])/4",
    ),
    ("Integrate[Tan[x]^3,x]", "Log[Cos[x]] + Sec[x]^2/2"),
    ("Integrate[Cot[x]Csc[x],x]", "-Csc[x]"),
    ("Integrate[Tan[x] Sec[x]^3,x]", "Sec[x]^3/3"),
    (
      "Integrate[1/Sqrt[Tan[x]],x]",
      "(-2*ArcTan[1 - Sqrt[2]*Sqrt[Tan[x]]] + 2*ArcTan[1 + Sqrt[2]*Sqrt[Tan[x]]] - Log[1 - Sqrt[2]*Sqrt[Tan[x]] + Tan[x]] + Log[1 + Sqrt[2]*Sqrt[Tan[x]] + Tan[x]])/(2*Sqrt[2])",
    ),
    (
      "Integrate[1/(1+Sqrt[x]),x]",
      "2*Sqrt[x] - 2*Log[1 + Sqrt[x]]",
    ),
    (
      "Integrate[x E^x Cos[x],x]",
      "(E^x*(x*Cos[x] + (-1 + x)*Sin[x]))/2",
    ),
    (
      "Integrate[x^4 E^(-a x^2),x]",
      "-1/4*(x*(3 + 2*a*x^2))/(a^2*E^(a*x^2)) + (3*Sqrt[Pi]*Erf[Sqrt[a]*x])/(8*a^(5/2))",
    ),
  ]);
}

#[test]
fn antiderivatives_and_order_4() {
  check(&[
    (
      "Integrate[x^4 E^(-2x^2),x]",
      "((-4*x*(3 + 4*x^2))/E^(2*x^2) + 3*Sqrt[2*Pi]*Erf[Sqrt[2]*x])/64",
    ),
    (
      "Integrate[x^6 E^(-x^2),x]",
      "-1/8*(x*(15 + 10*x^2 + 4*x^4))/E^x^2 + (15*Sqrt[Pi]*Erf[x])/16",
    ),
    (
      "Integrate[x^2 E^(-2x^2),x]",
      "((-4*x)/E^(2*x^2) + Sqrt[2*Pi]*Erf[Sqrt[2]*x])/16",
    ),
    (
      "Integrate[x^2 E^(-3x^2),x]",
      "((-6*x)/E^(3*x^2) + Sqrt[3*Pi]*Erf[Sqrt[3]*x])/36",
    ),
    (
      "Integrate[x^2 E^(2x^2),x]",
      "(E^(2*x^2)*x)/4 - (Sqrt[Pi/2]*Erfi[Sqrt[2]*x])/8",
    ),
    (
      "Integrate[x^2 E^(-x^2/4),x]",
      "(-2*x)/E^(x^2/4) + 2*Sqrt[Pi]*Erf[x/2]",
    ),
    (
      "Integrate[x^4 E^(-x^2/2),x]",
      "-((x*(3 + x^2))/E^(x^2/2)) + 3*Sqrt[Pi/2]*Erf[x/Sqrt[2]]",
    ),
    (
      "Integrate[x^2 E^(a x^2),x]",
      "(E^(a*x^2)*x)/(2*a) - (Sqrt[Pi]*Erfi[Sqrt[a]*x])/(4*a^(3/2))",
    ),
    (
      "Integrate[E^(-x^2)(1+x^2),x]",
      "-1/2*x/E^x^2 + (3*Sqrt[Pi]*Erf[x])/4",
    ),
    (
      "Integrate[x^4 Erf[x],x]",
      "(2 + 2*x^2 + x^4 + E^x^2*Sqrt[Pi]*x^5*Erf[x])/(5*E^x^2*Sqrt[Pi])",
    ),
    (
      "Integrate[x Erf[2x],x]",
      "((4*x)/(E^(4*x^2)*Sqrt[Pi]) + (-1 + 8*x^2)*Erf[2*x])/16",
    ),
    (
      "Integrate[x^2 Erf[2x],x]",
      "((1 + 4*x^2)/(E^(4*x^2)*Sqrt[Pi]) + 8*x^3*Erf[2*x])/24",
    ),
    (
      "Integrate[x^2 Erfc[x],x]",
      "(-1/3*1/Sqrt[Pi] - x^2/(3*Sqrt[Pi]))/E^x^2 + (x^3*Erfc[x])/3",
    ),
    (
      "Integrate[Erf[a x],x]",
      "1/(a*E^(a^2*x^2)*Sqrt[Pi]) + x*Erf[a*x]",
    ),
    (
      "Integrate[Erf[2x+1],x]",
      "1/(2*E^(1 + 2*x)^2*Sqrt[Pi]) + (1/2 + x)*Erf[1 + 2*x]",
    ),
    ("Integrate[Erfc[x],x]", "-(1/(E^x^2*Sqrt[Pi])) + x*Erfc[x]"),
    ("Integrate[Erfi[x],x]", "-(E^x^2/Sqrt[Pi]) + x*Erfi[x]"),
    (
      "Integrate[(2+x^3)^(1/3),x]",
      "2^(1/3)*x*Hypergeometric2F1[-1/3, 1/3, 4/3, -1/2*x^3]",
    ),
    (
      "Integrate[Sqrt[4+x^3],x]",
      "2*x*Hypergeometric2F1[-1/2, 1/3, 4/3, -1/4*x^3]",
    ),
    (
      "Integrate[Sqrt[2-3x^3],x]",
      "Sqrt[2]*x*Hypergeometric2F1[-1/2, 1/3, 4/3, (3*x^3)/2]",
    ),
    (
      "Integrate[1/Sqrt[1+2x^3],x]",
      "x*Hypergeometric2F1[1/3, 1/2, 4/3, -2*x^3]",
    ),
    (
      "Integrate[1/Sqrt[x^3-1],x]",
      "(x*Sqrt[1 - x^3]*Hypergeometric2F1[1/3, 1/2, 4/3, x^3])/Sqrt[-1 + x^3]",
    ),
    (
      "Integrate[Sqrt[a+b x^3],x]",
      "(x*Sqrt[a + b*x^3]*Hypergeometric2F1[-1/2, 1/3, 4/3, -((b*x^3)/a)])/Sqrt[1 + (b*x^3)/a]",
    ),
    (
      "Integrate[x^m Sqrt[1+x^3],x]",
      "(x^(1 + m)*Hypergeometric2F1[-1/2, (1 + m)/3, 1 + (1 + m)/3, -x^3])/(1 + m)",
    ),
    (
      "Integrate[x^m (1+x^2)^p,x]",
      "(x^(1 + m)*Hypergeometric2F1[(1 + m)/2, -p, 1 + (1 + m)/2, -x^2])/(1 + m)",
    ),
    (
      "Integrate[(1+x^2)^p,x]",
      "x*Hypergeometric2F1[1/2, -p, 3/2, -x^2]",
    ),
    (
      "Integrate[(1-x)^p x^q,x]",
      "(x^(1 + q)*Hypergeometric2F1[-p, 1 + q, 2 + q, x])/(1 + q)",
    ),
    (
      "Integrate[x^m (a+b x)^p,x]",
      "(x^(1 + m)*(a + b*x)^p*Hypergeometric2F1[1 + m, -p, 2 + m, -((b*x)/a)])/((1 + m)*(1 + (b*x)/a)^p)",
    ),
    (
      "Integrate[x^(1/2)(1-x)^(1/3),x]",
      "(2*x^(3/2)*Hypergeometric2F1[-1/3, 3/2, 5/2, x])/3",
    ),
    (
      "Integrate[x^(-1/3)(1+x)^(1/2),x]",
      "(3*x^(2/3)*Hypergeometric2F1[-1/2, 2/3, 5/3, -x])/2",
    ),
    (
      "Integrate[x^2(1+x^4)^(1/3),x]",
      "(x^3*Hypergeometric2F1[-1/3, 3/4, 7/4, -x^4])/3",
    ),
    (
      "Integrate[1/(1+x^2)^(1/3),x]",
      "x*Hypergeometric2F1[1/3, 1/2, 3/2, -x^2]",
    ),
    (
      "Integrate[(1+x^2)^(4/3),x]",
      "x*Hypergeometric2F1[-4/3, 1/2, 3/2, -x^2]",
    ),
    (
      "Integrate[(1+x^3)^(4/3),x]",
      "x*Hypergeometric2F1[-4/3, 1/3, 4/3, -x^3]",
    ),
    (
      "Integrate[Sqrt[1+x^5],x]",
      "x*Hypergeometric2F1[-1/2, 1/5, 6/5, -x^5]",
    ),
    (
      "Integrate[Sqrt[1+x^6],x]",
      "x*Hypergeometric2F1[-1/2, 1/6, 7/6, -x^6]",
    ),
    (
      "Integrate[1/Sqrt[1+x^6],x]",
      "x*Hypergeometric2F1[1/6, 1/2, 7/6, -x^6]",
    ),
    (
      "Integrate[1/Sqrt[1-x^6],x]",
      "x*Hypergeometric2F1[1/6, 1/2, 7/6, x^6]",
    ),
    (
      "Integrate[1/(1-x^n),x]",
      "x*Hypergeometric2F1[1, n^(-1), 1 + n^(-1), x^n]",
    ),
    (
      "Integrate[1/(a+b x^n),x]",
      "(x*Hypergeometric2F1[1, n^(-1), 1 + n^(-1), -((b*x^n)/a)])/a",
    ),
    (
      "Integrate[1/Sqrt[1+x^n],x]",
      "x*Hypergeometric2F1[1/2, n^(-1), 1 + n^(-1), -x^n]",
    ),
    (
      "Integrate[1/(1+x^n)^2,x]",
      "x*Hypergeometric2F1[2, n^(-1), 1 + n^(-1), -x^n]",
    ),
    (
      "Integrate[1/Sqrt[1-4x^4],x]",
      "EllipticF[ArcSin[Sqrt[2]*x], -1]/Sqrt[2]",
    ),
    (
      "Integrate[1/Sqrt[4-x^4],x]",
      "EllipticF[ArcSin[x/Sqrt[2]], -1]/Sqrt[2]",
    ),
    (
      "Integrate[1/Sqrt[x^4-1],x]",
      "(Sqrt[1 - x^4]*EllipticF[ArcSin[x], -1])/Sqrt[-1 + x^4]",
    ),
    (
      "Integrate[1/Sqrt[1-2x^4],x]",
      "EllipticF[ArcSin[2^(1/4)*x], -1]/2^(1/4)",
    ),
    (
      "Integrate[Sqrt[1+Cos[3x]],x]",
      "(2*Sqrt[1 + Cos[3*x]]*Tan[(3*x)/2])/3",
    ),
    (
      "Integrate[Sqrt[1-Cos[2x]],x]",
      "-(Sqrt[1 - Cos[2*x]]*Cot[x])",
    ),
    (
      "Integrate[Sqrt[1+Sin[2x]],x]",
      "((-Cos[x] + Sin[x])*Sqrt[1 + Sin[2*x]])/(Cos[x] + Sin[x])",
    ),
    (
      "Integrate[Sqrt[2+2Cos[x]],x]",
      "2*Sqrt[2 + 2*Cos[x]]*Tan[x/2]",
    ),
    (
      "Integrate[1/Sqrt[1+Cos[x]],x]",
      "(2*ArcCoth[Sin[x/2]]*Cos[x/2])/Sqrt[1 + Cos[x]]",
    ),
    (
      "Integrate[1/Sqrt[1-Cos[x]],x]",
      "(-2*ArcTanh[Cos[x/2]]*Sin[x/2])/Sqrt[1 - Cos[x]]",
    ),
    (
      "Integrate[Sqrt[a+b Cos[x]],x]",
      "(2*Sqrt[a + b*Cos[x]]*EllipticE[x/2, (2*b)/(a + b)])/Sqrt[(a + b*Cos[x])/(a + b)]",
    ),
    (
      "Integrate[Sqrt[2+Cos[x]],x]",
      "2*Sqrt[3]*EllipticE[x/2, 2/3]",
    ),
    (
      "Integrate[1/Sqrt[2+Cos[x]],x]",
      "(2*EllipticF[x/2, 2/3])/Sqrt[3]",
    ),
    (
      "Integrate[Sqrt[2+Sin[x]],x]",
      "-2*Sqrt[3]*EllipticE[(Pi - 2*x)/4, 2/3]",
    ),
    (
      "Integrate[Sqrt[Sin[2x]],x]",
      "-EllipticE[(Pi/2 - 2*x)/2, 2]",
    ),
    ("Integrate[Sqrt[Cos[3x]],x]", "(2*EllipticE[(3*x)/2, 2])/3"),
    ("Integrate[1/Sqrt[Cos[x]],x]", "2*EllipticF[x/2, 2]"),
    (
      "Integrate[Cos[x]^(3/2),x]",
      "(2*(EllipticF[x/2, 2] + Sqrt[Cos[x]]*Sin[x]))/3",
    ),
    (
      "Integrate[Sin[x]^(5/2),x]",
      "(-2*(3*EllipticE[(Pi - 2*x)/4, 2] + Cos[x]*Sin[x]^(3/2)))/5",
    ),
    (
      "Integrate[Cos[x]^(5/2),x]",
      "(2*(3*EllipticE[x/2, 2] + Cos[x]^(3/2)*Sin[x]))/5",
    ),
    (
      "Integrate[Sin[x]^(-3/2),x]",
      "2*EllipticE[(Pi - 2*x)/4, 2] - (2*Cos[x])/Sqrt[Sin[x]]",
    ),
    (
      "Integrate[Cos[x]^(1/3),x]",
      "(-3*Cos[x]^(4/3)*Csc[x]*Hypergeometric2F1[1/2, 2/3, 5/3, Cos[x]^2]*Sqrt[Sin[x]^2])/4",
    ),
    (
      "Integrate[Cos[2x]^n,x]",
      "-1/2*(Cos[2*x]^(1 + n)*Csc[2*x]*Hypergeometric2F1[1/2, (1 + n)/2, (3 + n)/2, Cos[2*x]^2]*Sqrt[Sin[2*x]^2])/(1 + n)",
    ),
    (
      "Integrate[Sin[a x]^n,x]",
      "(Sqrt[Cos[a*x]^2]*Hypergeometric2F1[1/2, (1 + n)/2, (3 + n)/2, Sin[a*x]^2]*Sec[a*x]*Sin[a*x]^(1 + n))/(a*(1 + n))",
    ),
    (
      "Integrate[Sec[x]^n,x]",
      "(Csc[x]*Hypergeometric2F1[1/2, n/2, (2 + n)/2, Sec[x]^2]*Sec[x]^(-1 + n)*Sqrt[-Tan[x]^2])/n",
    ),
    (
      "Integrate[Sinh[x]^n,x]",
      "(Sqrt[Cosh[x]^2]*Hypergeometric2F1[1/2, (1 + n)/2, (3 + n)/2, -Sinh[x]^2]*Sech[x]*Sinh[x]^(1 + n))/(1 + n)",
    ),
    ("Integrate[Sqrt[1-m Sin[x]^2],x]", "EllipticE[x, m]"),
    ("Integrate[Sqrt[1-Sin[x]^2/2],x]", "EllipticE[x, 1/2]"),
    ("Integrate[1/Sqrt[1-Sin[x]^2/2],x]", "EllipticF[x, 1/2]"),
    ("Integrate[Sqrt[1+Cos[x]^2],x]", "Sqrt[2]*EllipticE[x, 1/2]"),
    ("Integrate[Sqrt[4-Sin[x]^2],x]", "2*EllipticE[x, 1/4]"),
    ("Integrate[1/Sqrt[1+Sin[x]^2],x]", "EllipticF[x, -1]"),
    (
      "Integrate[x/(E^(2x)-1),x]",
      "(x*Log[1 - E^(-2*x)])/2 - PolyLog[2, E^(-2*x)]/4",
    ),
    (
      "Integrate[x/(1-E^x),x]",
      "-(x*Log[1 - E^(-x)]) + PolyLog[2, E^(-x)]",
    ),
    (
      "Integrate[x/(2+E^x),x]",
      "-1/2*(x*Log[1 + 2/E^x]) + PolyLog[2, -2/E^x]/2",
    ),
    (
      "Integrate[x^3/(E^x+1),x]",
      "-(x^3*Log[1 + E^(-x)]) + 3*x^2*PolyLog[2, -E^(-x)] + 6*x*PolyLog[3, -E^(-x)] + 6*PolyLog[4, -E^(-x)]",
    ),
    (
      "Integrate[x^2/(E^(2x)+1),x]",
      "-1/2*(x^2*Log[1 + E^(-2*x)]) + (x*PolyLog[2, -E^(-2*x)])/2 + PolyLog[3, -E^(-2*x)]/4",
    ),
    (
      "Integrate[x E^x/(E^x-1),x]",
      "x*Log[1 - E^x] + PolyLog[2, E^x]",
    ),
  ]);
}

#[test]
fn antiderivatives_and_order_5() {
  check(&[
    (
      "Integrate[x E^x/(1+E^x)^2,x]",
      "x - x/(1 + E^x) - Log[1 + E^x]",
    ),
    (
      "Integrate[x Coth[x],x]",
      "-1/2*x^2 + x*Log[1 - E^(2*x)] + PolyLog[2, E^(2*x)]/2",
    ),
    (
      "Integrate[x Csch[x],x]",
      "x*(Log[1 - E^x] - Log[1 + E^x]) - PolyLog[2, -E^x] + PolyLog[2, E^x]",
    ),
    (
      "Integrate[x Sech[x],x]",
      "I*(x*(Log[1 - I*E^x] - Log[1 + I*E^x]) - PolyLog[2, (-I)*E^x] + PolyLog[2, I*E^x])",
    ),
    (
      "Integrate[x Sec[x],x]",
      "(-2*I)*x*ArcTan[E^(I*x)] + I*PolyLog[2, (-I)*E^(I*x)] - I*PolyLog[2, I*E^(I*x)]",
    ),
    (
      "Integrate[x^2 Cot[x],x]",
      "(-1/24*I)*Pi^3 + (I/3)*x^3 + x^2*Log[1 - E^((-2*I)*x)] + I*x*PolyLog[2, E^((-2*I)*x)] + PolyLog[3, E^((-2*I)*x)]/2",
    ),
    (
      "Integrate[x^2 Sec[x]^2,x]",
      "(-I)*x^2 + 2*x*Log[1 + E^((2*I)*x)] - I*PolyLog[2, -E^((2*I)*x)] + x^2*Tan[x]",
    ),
    ("Integrate[x Csc[x]^2,x]", "-(x*Cot[x]) + Log[Sin[x]]"),
    (
      "Integrate[x^2 Sech[x]^2,x]",
      "PolyLog[2, -E^(-2*x)] + x*(-x - 2*Log[1 + E^(-2*x)] + x*Tanh[x])",
    ),
    ("Integrate[x Sech[x]^2,x]", "-Log[Cosh[x]] + x*Tanh[x]"),
    (
      "Integrate[x Tan[2x],x]",
      "(I/2)*x^2 - (x*Log[1 + E^((4*I)*x)])/2 + (I/8)*PolyLog[2, -E^((4*I)*x)]",
    ),
    (
      "Integrate[Log[Tan[x]],x]",
      "(-1/2*I)*Log[(-I)*(I - Tan[x])]*Log[Tan[x]] + (I/2)*Log[Tan[x]]*Log[(-I)*(I + Tan[x])] - (I/2)*PolyLog[2, (-I)*Tan[x]] + (I/2)*PolyLog[2, I*Tan[x]]",
    ),
    (
      "Integrate[Log[2 Sin[x]],x]",
      "-(x*Log[1 - E^((2*I)*x)]) + x*Log[2*Sin[x]] + (I/2)*(x^2 + PolyLog[2, E^((2*I)*x)])",
    ),
    (
      "Integrate[Log[Sinh[x]],x]",
      "-1/2*x^2 - x*Log[1 - E^(-2*x)] + x*Log[Sinh[x]] + PolyLog[2, E^(-2*x)]/2",
    ),
    (
      "Integrate[Log[1+Cos[x]],x]",
      "(I/2)*x^2 - 2*x*Log[1 + E^(I*x)] + x*Log[1 + Cos[x]] + (2*I)*PolyLog[2, -E^(I*x)]",
    ),
    (
      "Integrate[ArcTan[2x]/x,x]",
      "(I/2)*PolyLog[2, (-2*I)*x] - (I/2)*PolyLog[2, (2*I)*x]",
    ),
    (
      "Integrate[ArcTanh[x]/x,x]",
      "(-PolyLog[2, -x] + PolyLog[2, x])/2",
    ),
    (
      "Integrate[ArcSin[x]/x,x]",
      "ArcSin[x]*Log[1 - E^((2*I)*ArcSin[x])] - (I/2)*(ArcSin[x]^2 + PolyLog[2, E^((2*I)*ArcSin[x])])",
    ),
    (
      "Integrate[ArcSinh[x]/x,x]",
      "-1/2*ArcSinh[x]^2 + ArcSinh[x]*Log[1 - E^(2*ArcSinh[x])] + PolyLog[2, E^(2*ArcSinh[x])]/2",
    ),
    (
      "Integrate[ArcCot[x]/x,x]",
      "(-1/2*I)*PolyLog[2, (-I)/x] + (I/2)*PolyLog[2, I/x]",
    ),
    (
      "Integrate[Log[x]/(4+x^2),x]",
      "(I/4)*(Log[1 - (I/2)*x]*Log[x] - Log[1 + (I/2)*x]*Log[x] - PolyLog[2, (-1/2*I)*x] + PolyLog[2, (I/2)*x])",
    ),
    (
      "Integrate[Log[x]/(1-x^2),x]",
      "(-(Log[1 - x]*Log[x]) + Log[x]*Log[1 + x] + PolyLog[2, -x] - PolyLog[2, x])/2",
    ),
    (
      "Integrate[Log[x]/(x(1+x)),x]",
      "Log[x]^2/2 - Log[x]*Log[1 + x] - PolyLog[2, -x]",
    ),
    (
      "Integrate[Log[1-x]^2/x,x]",
      "Log[1 - x]^2*Log[x] + 2*Log[1 - x]*PolyLog[2, 1 - x] - 2*PolyLog[3, 1 - x]",
    ),
    (
      "Integrate[Log[x]^2/(1-x),x]",
      "-(Log[1 - x]*Log[x]^2) - 2*Log[x]*PolyLog[2, x] + 2*PolyLog[3, x]",
    ),
    (
      "Integrate[Log[x]^2/(1+x)^2,x]",
      "Log[x]*((x*Log[x])/(1 + x) - 2*Log[1 + x]) - 2*PolyLog[2, -x]",
    ),
    (
      "Integrate[Log[x]Log[1-x]/x,x]",
      "-(Log[x]*PolyLog[2, x]) + PolyLog[3, x]",
    ),
    (
      "Integrate[Log[1+x]Log[x]/x,x]",
      "-(Log[x]*PolyLog[2, -x]) + PolyLog[3, -x]",
    ),
    (
      "Integrate[Log[x]^2 Log[1+x],x]",
      "-6*x + 4*x*Log[x] - x*Log[x]^2 + 2*Log[1 + x] + 2*x*Log[1 + x] - 2*Log[x]*Log[1 + x] - 2*x*Log[x]*Log[1 + x] + Log[x]^2*Log[1 + x] + x*Log[x]^2*Log[1 + x] + 2*(-1 + Log[x])*PolyLog[2, -x] - 2*PolyLog[3, -x]",
    ),
    (
      "Integrate[x Log[x]Log[1+x],x]",
      "(-3*x + x^2 + Log[1 + x] - x^2*Log[1 + x] + Log[x]*(-((-2 + x)*x) + 2*(-1 + x^2)*Log[1 + x]) - 2*PolyLog[2, -x])/4",
    ),
    (
      "Integrate[ArcSin[x]^3,x]",
      "-6*Sqrt[1 - x^2] - 6*x*ArcSin[x] + 3*Sqrt[1 - x^2]*ArcSin[x]^2 + x*ArcSin[x]^3",
    ),
    (
      "Integrate[x ArcTan[x]^2,x]",
      "(-2*x*ArcTan[x] + (1 + x^2)*ArcTan[x]^2 + Log[1 + x^2])/2",
    ),
    ("Integrate[Log[Log[x]]/x,x]", "-Log[x] + Log[x]*Log[Log[x]]"),
    ("Integrate[Log[x]^n/x,x]", "Log[x]^(1 + n)/(1 + n)"),
    (
      "Integrate[Sqrt[Log[x]],x]",
      "-1/2*(Sqrt[Pi]*Erfi[Sqrt[Log[x]]]) + x*Sqrt[Log[x]]",
    ),
    ("Integrate[Sqrt[Log[x]]/x,x]", "(2*Log[x]^(3/2))/3"),
    ("Integrate[x^x,x]", "Integrate[x^x, x]"),
    ("Integrate[Sin[x]^x,x]", "Integrate[Sin[x]^x, x]"),
    ("Integrate[Log[Sin[x]],{x,0,Pi}]", "-(Pi*Log[2])"),
    ("Integrate[Log[1+Cos[x]],{x,0,Pi}]", "-(Pi*Log[2])"),
    ("Integrate[Sqrt[1+Cos[x]],{x,0,Pi}]", "2*Sqrt[2]"),
    ("Integrate[Sqrt[1+Cos[x]],{x,0,2Pi}]", "4*Sqrt[2]"),
    ("Integrate[Sqrt[1-Cos[x]],{x,0,2Pi}]", "4*Sqrt[2]"),
    ("Integrate[Sqrt[1-Cos[x]],{x,0,4Pi}]", "8*Sqrt[2]"),
    ("Integrate[Sqrt[1+Sin[x]],{x,0,2Pi}]", "4*Sqrt[2]"),
    ("Integrate[Sqrt[1+Sin[x]],{x,0,Pi}]", "4"),
    ("Integrate[Sqrt[1-Sin[x]],{x,0,Pi}]", "4*(-1 + Sqrt[2])"),
    (
      "Integrate[Sqrt[Sin[x]],{x,0,Pi}]",
      "2*Sqrt[2/Pi]*Gamma[3/4]^2",
    ),
    (
      "Integrate[Sqrt[Sin[x]],{x,0,Pi/2}]",
      "Sqrt[2/Pi]*Gamma[3/4]^2",
    ),
    ("Integrate[Sqrt[Cos[x]],{x,0,Pi/3}]", "2*EllipticE[Pi/6, 2]"),
    (
      "Integrate[Sqrt[2+Cos[x]],{x,0,2Pi}]",
      "4*Sqrt[3]*EllipticE[2/3]",
    ),
    (
      "Integrate[Sqrt[2+Cos[x]],{x,0,Pi}]",
      "2*Sqrt[3]*EllipticE[2/3]",
    ),
    (
      "Integrate[1/Sqrt[2+Cos[x]],{x,0,Pi}]",
      "(2*EllipticK[2/3])/Sqrt[3]",
    ),
    ("Integrate[Sqrt[1+Sin[x]^2],{x,0,Pi/2}]", "EllipticE[-1]"),
    (
      "Integrate[Sqrt[1+Cos[x]^2],{x,0,Pi}]",
      "2*Sqrt[2]*EllipticE[1/2]",
    ),
    (
      "Integrate[Sqrt[1+Cos[x]^2],{x,0,2Pi}]",
      "4*Sqrt[2]*EllipticE[1/2]",
    ),
    ("Integrate[1/Sqrt[1+Sin[x]^2],{x,0,Pi/2}]", "EllipticK[-1]"),
    ("Integrate[Sqrt[1-Sin[x]^2/4],{x,0,Pi/2}]", "EllipticE[1/4]"),
    ("Integrate[Sqrt[4-Sin[x]^2],{x,0,1}]", "2*EllipticE[1, 1/4]"),
    ("Integrate[1/Sqrt[1-x^4],{x,0,1/2}]", "EllipticF[Pi/6, -1]"),
    (
      "Integrate[1/Sqrt[1+x^4],{x,0,1}]",
      "-((-1)^(1/4)*EllipticF[I*ArcSinh[(-1)^(1/4)], -1])",
    ),
    (
      "Integrate[Sqrt[1+x^3],{x,0,1}]",
      "Hypergeometric2F1[-1/2, 1/3, 4/3, -1]",
    ),
    (
      "Integrate[Sqrt[1+x^3],{x,0,2}]",
      "2*Hypergeometric2F1[-1/2, 1/3, 4/3, -8]",
    ),
    (
      "Integrate[Sqrt[1+x^3],{x,-1,1}]",
      "(Sqrt[Pi]*Gamma[4/3])/(2*Gamma[11/6]) + Hypergeometric2F1[-1/2, 1/3, 4/3, -1]",
    ),
    (
      "Integrate[1/Sqrt[1+x^3],{x,0,1}]",
      "Hypergeometric2F1[1/3, 1/2, 4/3, -1]",
    ),
    (
      "Integrate[(1+x^2)^(1/3),{x,0,1}]",
      "Hypergeometric2F1[-1/3, 1/2, 3/2, -1]",
    ),
    (
      "Integrate[(1+x^3)^(-1/3),{x,0,1}]",
      "(2*Sqrt[3]*ArcTan[Sqrt[3]/(1 + 2*2^(1/3))] - 2*Log[-1 + 2^(1/3)] + Log[1 + 2^(1/3) + 2^(2/3)])/6",
    ),
    ("Integrate[x Erf[x],{x,0,1}]", "(2/(E*Sqrt[Pi]) + Erf[1])/4"),
    ("Integrate[x Erfc[x],{x,0,Infinity}]", "1/4"),
    ("Integrate[x^2 Erfc[x],{x,0,Infinity}]", "1/(3*Sqrt[Pi])"),
    (
      "Integrate[Erf[x]^2,{x,0,1}]",
      "(2*Erf[1])/(E*Sqrt[Pi]) + Erf[1]^2 - Sqrt[2/Pi]*Erf[Sqrt[2]]",
    ),
    (
      "Integrate[x^2 E^(-a x^2),{x,0,1}]",
      "-1/2*1/(a*E^a) + (Sqrt[Pi]*Erf[Sqrt[a]])/(4*a^(3/2))",
    ),
    ("Integrate[PolyLog[2,x],{x,0,1}]", "-1 + Pi^2/6"),
    ("Integrate[PolyLog[3,x],{x,0,1}]", "1 - Pi^2/6 + Zeta[3]"),
    ("Integrate[x PolyLog[2,x],{x,0,1}]", "-3/8 + Pi^2/12"),
    ("Integrate[Gamma[0,x],{x,0,Infinity}]", "1"),
    ("Integrate[Gamma[2,x],{x,0,1}]", "2 - 3/E"),
    ("Integrate[LogGamma[x],{x,0,1}]", "Log[2*Pi]/2"),
    ("Integrate[LogGamma[x],{x,1,2}]", "(-2 + Log[2*Pi])/2"),
    ("Integrate[EllipticK[x],{x,0,1}]", "2"),
  ]);
}

#[test]
fn antiderivatives_and_order_6() {
  check(&[
    ("Integrate[EllipticE[x],{x,0,1}]", "4/3"),
    (
      "Integrate[x E^x/(1+E^x),{x,0,1}]",
      "Pi^2/12 + Log[1 + E] + PolyLog[2, -E]",
    ),
    ("Integrate[x E^x/(1+E^x)^2,{x,0,Infinity}]", "Log[2]"),
    ("Integrate[x Csch[x],{x,0,Infinity}]", "Pi^2/4"),
    ("Integrate[x Sech[x],{x,0,Infinity}]", "2*Catalan"),
    ("Integrate[x^2 Sech[x]^2,{x,0,Infinity}]", "Pi^2/12"),
    ("Integrate[ArcTan[x]/x,{x,0,1}]", "Catalan"),
    ("Integrate[ArcTanh[x]/x,{x,0,1}]", "Pi^2/8"),
    (
      "Integrate[x ArcTan[x]^2,{x,0,1}]",
      "(-4*Pi + Pi^2 + Log[256])/16",
    ),
    (
      "Integrate[Log[x]Log[1+x],{x,0,1}]",
      "2 - Pi^2/12 - 2*Log[2]",
    ),
    ("Integrate[Log[x]Log[1-x],{x,0,1}]", "2 - Pi^2/6"),
    ("Integrate[Log[1+x]^2/x,{x,0,1}]", "Zeta[3]/4"),
    ("Integrate[Log[x]^2/(1+x),{x,0,1}]", "(3*Zeta[3])/2"),
    ("Integrate[Log[x]/(1+x^2),{x,0,1}]", "-Catalan"),
    ("Integrate[Log[x]/(1-x^2),{x,0,1}]", "-1/8*Pi^2"),
    ("Integrate[Log[x]^2/(1+x)^2,{x,0,1}]", "Pi^2/6"),
    (
      "Integrate[Log[x+Sqrt[x^2-1]],{x,1,2}]",
      "-Sqrt[3] + 2*Log[2 + Sqrt[3]]",
    ),
    (
      "Integrate[Sin[x]^(1/3),{x,0,Pi/2}]",
      "(3*Sqrt[Pi]*Gamma[5/3])/(4*Gamma[7/6])",
    ),
    (
      "Integrate[Sin[x]^(1/3),{x,0,Pi}]",
      "(3*Sqrt[Pi]*Gamma[5/3])/(2*Gamma[7/6])",
    ),
    (
      "Integrate[Sin[x]^(3/2),{x,0,Pi}]",
      "(2*Sqrt[2]*EllipticK[1/2])/3",
    ),
    (
      "Integrate[Cos[x]^(3/2),{x,0,1}]",
      "(2*(EllipticF[1/2, 2] + Sqrt[Cos[1]]*Sin[1]))/3",
    ),
    ("Integrate[Tan[x]^(1/3),{x,0,Pi/2}]", "Pi/Sqrt[3]"),
    ("Integrate[Zeta[2,x],{x,1,2}]", "1"),
    (
      "Integrate[f'[x],{x,0,1}]",
      "Integrate[Derivative[1][f][x], {x, 0, 1}]",
    ),
    (
      "Integrate[x f'[x]+f[x],{x,0,1}]",
      "Integrate[f[x] + x*Derivative[1][f][x], {x, 0, 1}]",
    ),
    (
      "Integrate[Sin[x]^(2/3),{x,0,Pi/2}]",
      "(3*Sqrt[Pi]*Gamma[11/6])/(5*Gamma[4/3])",
    ),
    (
      "Integrate[Sin[x]^(-1/2),{x,0,Pi/2}]",
      "Sqrt[2]*EllipticK[1/2]",
    ),
    (
      "Integrate[Sin[x]^(3/2),{x,0,Pi/2}]",
      "(Sqrt[2]*EllipticK[1/2])/3",
    ),
    (
      "Integrate[Cos[x]^(1/3),{x,0,Pi/2}]",
      "(3*Sqrt[Pi]*Gamma[5/3])/(4*Gamma[7/6])",
    ),
    (
      "Integrate[Cos[x]^(1/2),{x,0,Pi/2}]",
      "Sqrt[2/Pi]*Gamma[3/4]^2",
    ),
    (
      "Integrate[Cos[x]^(3/2),{x,0,Pi/2}]",
      "(Sqrt[2]*EllipticK[1/2])/3",
    ),
    (
      "Integrate[Sin[x]^(-1/2),{x,0,Pi}]",
      "2*Sqrt[2]*EllipticK[1/2]",
    ),
    (
      "Integrate[Sin[x]^(1/3),{x,0,1}]",
      "(3*Hypergeometric2F1[1/2, 2/3, 5/3, Sin[1]^2]*Sin[1]^(4/3))/4",
    ),
    ("NIntegrate[a t,{t,0,0}]", "0."),
    ("NIntegrate[a t,{t,1,1}]", "0."),
    ("NIntegrate[f[t],{t,1,1}]", "0."),
    ("NIntegrate[1/t,{t,0,0}]", "0."),
    ("NIntegrate[LogGamma[t],{t,0,0}]", "0."),
    ("NIntegrate[LogGamma[t],{t,2,2}]", "0."),
    ("NIntegrate[1/t,{t,Infinity,Infinity}]", "0."),
    ("Sqrt[Cos[x]^2] g[x]", "Sqrt[Cos[x]^2]*g[x]"),
    ("Sqrt[Cos[x]^2] Gamma[x]", "Sqrt[Cos[x]^2]*Gamma[x]"),
    (
      "Sqrt[Cos[x]^2] Csc[x] Gamma[x]",
      "Sqrt[Cos[x]^2]*Csc[x]*Gamma[x]",
    ),
    ("Sqrt[Cos[x]^2] Dot[x]", "x*Sqrt[Cos[x]^2]"),
    ("Sqrt[Cos[x]^2] Cot[x]", "Sqrt[Cos[x]^2]*Cot[x]"),
    ("Sqrt[Sin[x]^2] Cos[x]", "Cos[x]*Sqrt[Sin[x]^2]"),
    ("Sqrt[Sin[x]^2] Tan[x]", "Sqrt[Sin[x]^2]*Tan[x]"),
    (
      "Sqrt[Sin[x]^2] Csc[x] Hold[x]",
      "Csc[x]*Hold[x]*Sqrt[Sin[x]^2]",
    ),
    ("Sqrt[g[x]^2] f[x] h[x]", "f[x]*Sqrt[g[x]^2]*h[x]"),
    ("Sqrt[g[x]^3] f[x] h[x]", "f[x]*Sqrt[g[x]^3]*h[x]"),
    ("(g[x]^2)^p f[x] h[x]", "f[x]*(g[x]^2)^p*h[x]"),
    ("x (a+b x^n)^p", "x*(a + b*x^n)^p"),
    ("x (a+b x^2)^p", "x*(a + b*x^2)^p"),
    ("x (a+b x)^p", "x*(a + b*x)^p"),
    ("x (a+x^n)^p", "x*(a + x^n)^p"),
    ("y (a+b x^n)^p", "(a + b*x^n)^p*y"),
    ("x (a+b x^n)", "x*(a + b*x^n)"),
    ("x^2 (a+b x^n)^p", "x^2*(a + b*x^n)^p"),
    ("x Sqrt[a+b x^n]", "x*Sqrt[a + b*x^n]"),
    ("x (a+b x^n)^2", "x*(a + b*x^n)^2"),
    ("x (1+x^n)^p", "x*(1 + x^n)^p"),
    ("c (a+b x^n)^p", "c*(a + b*x^n)^p"),
    ("x (a+b y^n)", "x*(a + b*y^n)"),
    ("x (a+x^x)", "x*(a + x^x)"),
    (
      "x (Log[a]-Log[b])+I (PolyLog[2,a]-PolyLog[2,b])",
      "x*(Log[a] - Log[b]) + I*(PolyLog[2, a] - PolyLog[2, b])",
    ),
    (
      "x (f[a]-f[b])+I (g[a]-g[b])",
      "x*(f[a] - f[b]) + I*(g[a] - g[b])",
    ),
    (
      "x (f[a]+f[b])+2 (g[a]+g[b])",
      "x*(f[a] + f[b]) + 2*(g[a] + g[b])",
    ),
    ("x (a+b)+I (c+d)", "I*(c + d) + (a + b)*x"),
    ("x (c+d)+I (a+b)", "I*(a + b) + (c + d)*x"),
    ("x (a+b)+2 (c+d)", "2*(c + d) + (a + b)*x"),
    ("x f[a]+I (g[a]+g[b])", "x*f[a] + I*(g[a] + g[b])"),
    (
      "-2 x ArcTan[x]+(1+x^2) ArcTan[x]^2",
      "-2*x*ArcTan[x] + (1 + x^2)*ArcTan[x]^2",
    ),
    ("x f[x]+(1+x^2) f[x]^2", "x*f[x] + (1 + x^2)*f[x]^2"),
    ("x f[x]+(1+x) f[x]^2", "x*f[x] + (1 + x)*f[x]^2"),
    ("x f[x]+(1+x) f[x]", "x*f[x] + (1 + x)*f[x]"),
    ("x y+(1+x) y^2", "x*y + (1 + x)*y^2"),
    ("x y+(1+x^2) y^2", "x*y + (1 + x^2)*y^2"),
    ("x y+(1+x^2) y", "x*y + (1 + x^2)*y"),
    ("f[x] x^2+(1+x^2) f[x]^2", "x^2*f[x] + (1 + x^2)*f[x]^2"),
    ("2 x f[x]+(1+x^2) f[x]", "2*x*f[x] + (1 + x^2)*f[x]"),
  ]);
}

#[test]
fn antiderivatives_and_order_7() {
  check(&[
    (
      "(1+x^2) f[x]^2+Log[1+x^2]",
      "(1 + x^2)*f[x]^2 + Log[1 + x^2]",
    ),
    ("-2 f[x]+(1+x^2) f[x]^2", "-2*f[x] + (1 + x^2)*f[x]^2"),
    ("Order[Sqrt[Cos[x]^2], g[x]]", "1"),
    ("Order[Sqrt[Cos[x]^2], Cos[x]]", "-1"),
    ("Order[Sqrt[Cos[x]^2], Cos[x]^3]", "-1"),
    ("Order[Sqrt[Cos[x]^2], Abs[x]]", "-1"),
    ("Order[Sqrt[f[x]^2], x]", "-1"),
    ("Order[Sqrt[f[x]^2], f[y]]", "1"),
    ("Order[Sqrt[f[x]^2], x^2]", "-1"),
    ("Order[x, (a+b x^n)^p]", "1"),
    ("Order[x, (a+b x^2)^p]", "1"),
    ("Order[x^2, (a+b x^n)^p]", "1"),
    ("Order[x, (1+x^n)^p]", "1"),
    ("Order[x,(a+b x)^p]", "1"),
    ("Order[y, (a+b x^n)^p]", "-1"),
    ("Order[b, (a+b x^n)^p]", "1"),
    ("Order[n, (a+b x^n)^p]", "1"),
    ("Order[x (f[a]-f[b]), I (g[a]-g[b])]", "1"),
    ("Order[x (f[a]-f[b]), I (g[a]+g[b])]", "1"),
    ("Order[x (f[a]-f[b]), 2 I (g[a]+g[b])]", "1"),
    ("Order[y (g[a]-g[b]), I (f[a]+f[b])]", "-1"),
    ("Order[I (g[a]+g[b]), (g[a]+g[b])]", "1"),
    ("Order[I g[a], f[a]]", "-1"),
    ("Order[I g[a], h[a]]", "1"),
    ("Order[I x, y]", "1"),
    ("Order[I (a+b), c]", "1"),
    ("Order[x f[x], (1+x^2) f[x]^2]", "1"),
    ("Order[x f[x], (1+x) f[x]^2]", "1"),
    ("Order[x^2 f[x], (1+x) f[x]^2]", "1"),
    ("Order[y f[x], (1+x) f[x]^2]", "1"),
    ("Order[x f[x]^3, (1+x) f[x]^2]", "-1"),
    ("Order[x f[x]^2, (1+x) f[x]^2]", "1"),
    ("Order[x f[x]^2, (1+x) f[x]]", "-1"),
    ("Order[x g[x], (1+x) f[x]^2]", "-1"),
    ("Order[x f[y], (1+x) f[x]^2]", "-1"),
    ("x f[x]^3+(1+x) f[x]^2", "(1 + x)*f[x]^2 + x*f[x]^3"),
    ("x f[x]^2+(1+x) f[x]", "(1 + x)*f[x] + x*f[x]^2"),
    ("y f[x]+(1+x) f[x]^2", "y*f[x] + (1 + x)*f[x]^2"),
    ("f[x]+(1+x) f[x]^2", "f[x] + (1 + x)*f[x]^2"),
    ("f[x]/x+(1+x) f[x]^2", "f[x]/x + (1 + x)*f[x]^2"),
    ("x Log[x]+(1-x) Log[x]^2", "x*Log[x] + (1 - x)*Log[x]^2"),
    ("x f[x]+(a+b)f[x]^2", "x*f[x] + (a + b)*f[x]^2"),
    ("x f[x]^2+(a+b)f[x]", "(a + b)*f[x] + x*f[x]^2"),
    ("Order[Sqrt[f[x]^2], a]", "-1"),
    ("Order[Sqrt[f[x]^2], z]", "-1"),
    ("Order[Sqrt[f[x]^2], f[x]]", "-1"),
    ("Order[Sqrt[f[x]^2], f[x]^2]", "-1"),
    ("Order[Sqrt[f[x]^2], f[x]^3]", "-1"),
    ("Order[Sqrt[f[x]^2], g[x]]", "1"),
    ("Order[Sqrt[f[x]^2], e[x]]", "-1"),
    ("Order[Sqrt[f[x]^2], 1+x]", "-1"),
    ("Order[Sqrt[f[x]^2], a x]", "-1"),
    ("Order[Sqrt[f[x]^2], f[x]+x]", "1"),
    ("Order[Sqrt[f[x]^2], x g[x]]", "1"),
    ("Order[Sqrt[f[x]^2], x f[x]]", "-1"),
    ("Order[Sqrt[f[x]^2], {x}]", "1"),
    ("Order[Sqrt[x^2], x]", "-1"),
    ("Order[Sqrt[x^2], y]", "1"),
    ("Order[Sqrt[x^2], a]", "-1"),
    ("Order[Sqrt[x^2], x^3]", "-1"),
    ("Order[Sqrt[x^2], f[x]]", "1"),
    ("Order[(x^2)^p, x]", "-1"),
    ("Order[(x^2)^p, x^p]", "-1"),
    ("Order[(f[x]^2)^p, f[x]]", "-1"),
    ("Order[(f[x]^2)^p, x]", "-1"),
    ("Order[(f[x]^2)^p, a[x]]", "-1"),
    ("Order[(f[x]^2)^p, f[x]^p]", "-1"),
    ("Order[(f[x]^2)^p, f[x]^q]", "-1"),
    ("Order[(f[x]^2)^p, y]", "-1"),
    ("Order[1/Sqrt[f[x]^2], x]", "-1"),
    ("Order[1/Sqrt[f[x]^2], f[x]]", "-1"),
    ("Order[(a+b)^2,a]", "-1"),
    ("Order[(a+b)^2,b]", "-1"),
    ("Order[(a+b)^2,c]", "1"),
    ("Order[(a+b)^p,b]", "-1"),
    ("Order[(a+b)^p,b^2]", "-1"),
    ("Order[(a+b)^p,b^p]", "-1"),
    ("Order[(a+b)^p,b^3]", "-1"),
    ("Order[(a+b x)^p,x^2]", "-1"),
    ("Order[(a+b x)^p,x]", "-1"),
  ]);
}

#[test]
fn antiderivatives_and_order_8() {
  check(&[
    ("Order[(a+b x^n)^p,x^3]", "-1"),
    ("Order[(a+b x^n)^p,x^n]", "-1"),
    ("Order[(a+b x^n)^p,x^(1+n)]", "-1"),
    ("Order[(a+x^n)^p,x^2]", "-1"),
    ("Order[(a+x^n)^p,x^m]", "-1"),
    ("Order[(a+x^n),x^2]", "-1"),
    ("Order[(a+x^n),x]", "-1"),
    ("Order[(a+b x^n),x^2]", "-1"),
    ("Order[(a+b x^n),x]", "-1"),
    ("Order[(a+b x^2),x^3]", "-1"),
    ("Order[(a+b x^2),x]", "-1"),
    ("Order[(a+x^2),x^3]", "-1"),
    ("Order[(a+x^2),x]", "-1"),
    ("Order[(a+x^2)^p,x^3]", "-1"),
    ("Order[I x, x]", "1"),
    ("Order[I x, 2 x]", "1"),
    ("Order[x, I a]", "-1"),
    ("Order[x, I y]", "1"),
    ("Order[x y, I y]", "-1"),
    ("Order[x y, I x]", "-1"),
    ("Order[x y, 2 x]", "-1"),
    ("Order[x y, 2 y]", "-1"),
    ("Order[x f[a], I g[a]]", "1"),
    ("Order[x f[a], I f[a]]", "-1"),
    ("Order[x (a+b), I (a+b)]", "-1"),
    ("Order[x (a+b), I (c+d)]", "-1"),
    ("Order[x (c+d), I (a+b)]", "-1"),
    ("Order[x (c+d), 2 (a+b)]", "-1"),
    ("Order[x (f[a]+f[b]), 2 (g[a]+g[b])]", "1"),
    ("Order[x (f[a]+f[b]), (1+I) (g[a]+g[b])]", "1"),
    ("Order[x (f[a]+f[b]), Sqrt[2] (g[a]+g[b])]", "1"),
    ("Order[x (f[a]+f[b]), Pi (g[a]+g[b])]", "1"),
    ("Order[Sqrt[2] (g[a]+g[b]),x (f[a]+f[b])]", "-1"),
    ("EllipticE[Pi/2,m]", "EllipticE[m]"),
    ("EllipticE[Pi,m]", "2*EllipticE[m]"),
    ("EllipticE[2Pi,1/3]", "4*EllipticE[1/3]"),
    ("EllipticE[-Pi/2,m]", "-EllipticE[m]"),
    ("EllipticE[3Pi/2,m]", "3*EllipticE[m]"),
    ("EllipticE[Pi/3,m]", "EllipticE[Pi/3, m]"),
    ("EllipticE[0,m]", "0"),
    ("EllipticE[x,0]", "x"),
    ("EllipticE[x,1]", "EllipticE[x, 1]"),
    ("EllipticF[Pi/2,m]", "EllipticK[m]"),
    ("EllipticF[Pi,m]", "2*EllipticK[m]"),
    ("EllipticF[2Pi,1/3]", "4*EllipticK[1/3]"),
    ("EllipticF[-Pi/2,m]", "-EllipticK[m]"),
    ("EllipticF[3Pi/2,m]", "3*EllipticK[m]"),
    ("EllipticF[0,m]", "0"),
    ("EllipticF[x,0]", "x"),
    ("EllipticF[x,1]", "EllipticF[x, 1]"),
    ("EllipticF[-x,m]", "-EllipticF[x, m]"),
    ("EllipticE[-x,m]", "-EllipticE[x, m]"),
    ("EllipticF[-2x,m]", "-EllipticF[2*x, m]"),
    ("EllipticE[x+Pi,m]", "EllipticE[Pi + x, m]"),
    ("EllipticF[Pi/4,2]", "EllipticF[Pi/4, 2]"),
    ("EllipticE[Pi/4,2]", "EllipticE[Pi/4, 2]"),
    ("EllipticK[1/2]", "EllipticK[1/2]"),
    ("EllipticE[1/2]", "EllipticE[1/2]"),
    ("EllipticK[-1]", "EllipticK[-1]"),
    ("EllipticE[-1]", "EllipticE[-1]"),
    ("EllipticK[0]", "Pi/2"),
    ("EllipticK[1]", "ComplexInfinity"),
    ("EllipticE[0]", "Pi/2"),
    ("EllipticE[1]", "1"),
    ("PolyGamma[-2,1]", "PolyGamma[-2, 1]"),
    ("PolyGamma[-2,0]", "0"),
    ("PolyGamma[-2,2]", "PolyGamma[-2, 2]"),
    ("PolyGamma[-2,3]", "PolyGamma[-2, 3]"),
    ("PolyGamma[-2,1/2]", "PolyGamma[-2, 1/2]"),
    ("PolyGamma[-2,x]", "PolyGamma[-2, x]"),
    ("PolyGamma[-1,x]", "LogGamma[x]"),
    ("PolyGamma[-3,1]", "PolyGamma[-3, 1]"),
    ("D[PolyGamma[-2,x],x]", "LogGamma[x]"),
    ("D[PolyGamma[-2,2x],x]", "2*LogGamma[2*x]"),
    ("D[EllipticF[x,m],x]", "1/Sqrt[1 - m*Sin[x]^2]"),
    ("D[EllipticE[x,m],x]", "Sqrt[1 - m*Sin[x]^2]"),
    ("D[EllipticE[2x,m],x]", "2*Sqrt[1 - m*Sin[2*x]^2]"),
    (
      "D[EllipticF[x,m],m]",
      "-1/2*EllipticE[x, m]/((-1 + m)*m) - EllipticF[x, m]/(2*m) + Sin[2*x]/(4*(-1 + m)*Sqrt[1 - m*Sin[x]^2])",
    ),
    (
      "D[EllipticE[x,m],m]",
      "(EllipticE[x, m] - EllipticF[x, m])/(2*m)",
    ),
    (
      "D[Hypergeometric2F1[a,b,c,x],x]",
      "(a*b*Hypergeometric2F1[1 + a, 1 + b, 1 + c, x])/c",
    ),
  ]);
}

#[test]
fn antiderivatives_and_order_9() {
  check(&[
    ("N[PolyGamma[-2,3]]", "1.1431099607339084"),
    ("N[EllipticF[1/3,-1]]", "0.32757149953082954"),
    (
      "Series[EllipticE[x,m],{x,0,4}]",
      "SeriesData[x, 0, {1, 0, -1/6*m}, 1, 5, 1]",
    ),
    ("PolyGamma[-1,0]", "Infinity"),
    ("PolyGamma[-3,0]", "0"),
    ("PolyGamma[-1,-1]", "Infinity"),
    ("PolyGamma[-2,-1]", "PolyGamma[-2, -1]"),
    ("PolyGamma[-3,-1]", "PolyGamma[-3, -1]"),
    ("PolyGamma[-1,1/2]", "Log[Pi]/2"),
    ("PolyGamma[-3,1/2]", "PolyGamma[-3, 1/2]"),
    ("PolyGamma[-1,1]", "0"),
    ("PolyGamma[-1,2]", "0"),
    ("PolyGamma[-3,2]", "PolyGamma[-3, 2]"),
    ("Order[EulerGamma, -1+Log[2 Pi]]", "1"),
    ("Order[EulerGamma, 1+Log[2 Pi]]", "1"),
    ("Order[EulerGamma, Log[2 Pi]]", "1"),
    ("Order[EulerGamma, -1+Log[x]]", "1"),
    ("Order[EulerGamma, -1+f[x]]", "1"),
    ("Order[EulerGamma, 1+f[x]]", "1"),
    ("Order[x, -1+f[x]]", "1"),
    ("Order[x, -1+Log[x]]", "1"),
    ("Order[x, -1+Log[2]]", "1"),
    ("Order[Pi^2, -1+Log[2]]", "1"),
    ("Order[Pi^2, -Cos[x]-Cos[3x]/9]", "1"),
    ("Order[Pi^2, 4(-Cos[x]+Cos[2x]/4-Cos[3x]/9)]", "1"),
    ("Order[Pi^2/3, 4(-Cos[x]+Cos[2x]/4-Cos[3x]/9)]", "1"),
    ("Order[y^2, 4(-Cos[x]+Cos[2x]/4-Cos[3x]/9)]", "1"),
    ("Order[y^2, Cos[x]-Cos[3x]]", "1"),
    ("Order[Pi, -1+Pi]", "-1"),
    ("Order[f[x], -1+f[x]]", "-1"),
    ("Order[g[x], -1+f[x]]", "-1"),
    ("Order[a[x], -1+f[x]]", "1"),
    (
      "EulerGamma+(-1+Log[2Pi])/2",
      "EulerGamma + (-1 + Log[2*Pi])/2",
    ),
    (
      "EulerGamma+(1+Log[2Pi])/2",
      "EulerGamma + (1 + Log[2*Pi])/2",
    ),
    ("EulerGamma+(-1+Log[x])/2", "EulerGamma + (-1 + Log[x])/2"),
    ("x+(-1+Log[2Pi])/2", "x + (-1 + Log[2*Pi])/2"),
    ("x+(-1+Log[x])/2", "x + (-1 + Log[x])/2"),
    ("Pi+(-1+Log[2])/2", "Pi + (-1 + Log[2])/2"),
    ("Pi+(-1+Log[x])/2", "Pi + (-1 + Log[x])/2"),
    (
      "Pi^2/3+4(-Cos[x]+Cos[2x]/4-Cos[3x]/9)",
      "Pi^2/3 + 4*(-Cos[x] + Cos[2*x]/4 - Cos[3*x]/9)",
    ),
    ("Pi+(Cos[x]-Cos[3x])/2", "Pi + (Cos[x] - Cos[3*x])/2"),
    (
      "Integrate[1/(1+Tan[x]^Pi),{x,0,Pi/2}]",
      "Integrate[(1 + Tan[x]^Pi)^(-1), {x, 0, Pi/2}]",
    ),
    (
      "Sort[{<||>,Sqrt[2],Pi,2x,x,x^2,2 Sqrt[2],Sqrt[2]x,E^2,2^x,Infinity,I,1+Sqrt[2],\"a\"}]",
      "{I, Sqrt[2], 2*Sqrt[2], 2^x, 1 + Sqrt[2], <||>, \"a\", E^2, Pi, x, 2*x, Sqrt[2]*x, x^2, Infinity}",
    ),
    ("Order[<||>,2^x]", "-1"),
    ("Order[<||>,2^(1/3)]", "-1"),
    ("Order[<||>,2 Sqrt[2]]", "-1"),
    ("Order[<||>,1+Sqrt[2]]", "-1"),
    ("Order[<||>,Sqrt[2]+Sqrt[3]]", "-1"),
    ("Order[<||>,Sqrt[2]Sqrt[3+Sqrt[5]]]", "-1"),
    ("Order[<||>,3+4I]", "-1"),
    ("Order[<||>,Infinity]", "1"),
    ("Order[<||>,Sqrt[2]x]", "1"),
  ]);
}

#[test]
fn messages_for_antiderivatives_and_order() {
  check_messages(&[]);
}

#[test]
fn knapsacks_units_and_quantiles() {
  check(&[
    ("DayCount[{2024,1,1},{2024,1,31},Monday]", "4"),
    ("DayCount[{2024,1,31},{2024,1,1},\"Weekday\"]", "22"),
    ("DayCount[{2024,1,1},{2024,12,31},Sunday]", "52"),
    ("DayCount[{2024,1,1},{2024,1,31},\"Sunday\"]", "4"),
    (
      "DayRange[{2024,1,1},{2024,1,10},\"Weekday\"]",
      "{DateObject[{2024, 1, 1}, \"Day\"], DateObject[{2024, 1, 2}, \"Day\"], DateObject[{2024, 1, 3}, \"Day\"], DateObject[{2024, 1, 4}, \"Day\"], DateObject[{2024, 1, 5}, \"Day\"], DateObject[{2024, 1, 8}, \"Day\"], DateObject[{2024, 1, 9}, \"Day\"], DateObject[{2024, 1, 10}, \"Day\"]}",
    ),
    (
      "DayRange[{2024,1,1},{2024,1,20},Monday]",
      "{DateObject[{2024, 1, 1}, \"Day\"], DateObject[{2024, 1, 8}, \"Day\"], DateObject[{2024, 1, 15}, \"Day\"]}",
    ),
    (
      "DayRange[{2024,1,1},{2024,1,10},\"Weekend\"]",
      "{DateObject[{2024, 1, 6}, \"Day\"], DateObject[{2024, 1, 7}, \"Day\"]}",
    ),
    ("UnixTime[{1970,1,2},TimeZone->0]", "86400"),
    ("UnixTime[{2000,1,1},TimeZone->2]", "946677600"),
    ("UnixTime[\"2000-01-01\",TimeZone->0]", "946684800"),
    ("AbsoluteTime[{2000,1,1},TimeZone->0]", "3155673600"),
    ("JulianDate[{2000,1,1}]", "2.4515445*^6"),
    (
      "UnitSimplify[Quantity[1,\"Kilograms\"*\"Meters\"/\"Seconds\"^2]]",
      "Quantity[1, \"Newtons\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Newtons\"*\"Meters\"]]",
      "Quantity[1, \"Joules\"]",
    ),
    (
      "UnitSimplify[Quantity[5,\"Joules\"/\"Seconds\"]]",
      "Quantity[5, \"Watts\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Volts\"*\"Amperes\"]]",
      "Quantity[1, \"Watts\"]",
    ),
    (
      "UnitSimplify[Quantity[2,\"Meters\"*\"Meters\"]]",
      "Quantity[2, \"Meters\"^2]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Meters\"]]",
      "Quantity[1, \"Meters\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Newtons\"/\"Meters\"^2]]",
      "Quantity[1, \"Pascals\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Volts\"/\"Amperes\"]]",
      "Quantity[1, \"Ohms\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Coulombs\"/\"Seconds\"]]",
      "Quantity[1, \"Amperes\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Kilograms\"*\"Meters\"^2/\"Seconds\"^2]]",
      "Quantity[1, \"Joules\"]",
    ),
    ("UnitSimplify[Quantity[3,\"Hours\"/\"Minutes\"]]", "180"),
    ("UnitSimplify[3]", "3"),
    (
      "UnitConvert[Quantity[90,\"Minutes\"],MixedUnit[{\"Hours\",\"Minutes\"}]]",
      "Quantity[MixedMagnitude[{1, 30}], MixedUnit[{\"Hours\", \"Minutes\"}]]",
    ),
    (
      "UnitConvert[Quantity[1000,\"Seconds\"],MixedUnit[{\"Minutes\",\"Seconds\"}]]",
      "Quantity[MixedMagnitude[{16, 40}], MixedUnit[{\"Minutes\", \"Seconds\"}]]",
    ),
    (
      "UnitConvert[Quantity[1.75,\"Meters\"],MixedUnit[{\"Feet\",\"Inches\"}]]",
      "Quantity[MixedMagnitude[{5, 8.897637795275593}], MixedUnit[{\"Feet\", \"Inches\"}]]",
    ),
    (
      "UnitConvert[Quantity[12345,\"Seconds\"],MixedUnit[{\"Hours\",\"Minutes\",\"Seconds\"}]]",
      "Quantity[MixedMagnitude[{3, 25, 45}], MixedUnit[{\"Hours\", \"Minutes\", \"Seconds\"}]]",
    ),
    (
      "UnitConvert[Quantity[70,\"Inches\"],MixedUnit[{\"Feet\",\"Inches\"}]]",
      "Quantity[MixedMagnitude[{5, 10}], MixedUnit[{\"Feet\", \"Inches\"}]]",
    ),
    (
      "UnitConvert[Quantity[-90,\"Minutes\"],MixedUnit[{\"Hours\",\"Minutes\"}]]",
      "Quantity[MixedMagnitude[{-1, -30}], MixedUnit[{\"Hours\", \"Minutes\"}]]",
    ),
    (
      "Quantity[MixedMagnitude[{1,30}],MixedUnit[{\"Hours\",\"Minutes\"}]]",
      "Quantity[MixedMagnitude[{1, 30}], MixedUnit[{\"Hours\", \"Minutes\"}]]",
    ),
    (
      "UnitConvert[Quantity[MixedMagnitude[{1,30}],MixedUnit[{\"Hours\",\"Minutes\"}]],\"Minutes\"]",
      "Quantity[90, \"Minutes\"]",
    ),
    (
      "UnitConvert[Quantity[MixedMagnitude[{5,10}],MixedUnit[{\"Feet\",\"Inches\"}]],\"Meters\"]",
      "Quantity[889/500, \"Meters\"]",
    ),
    (
      "Quantity[MixedMagnitude[{1,30}],MixedUnit[{\"Hours\",\"Minutes\"}]]+Quantity[45,\"Minutes\"]",
      "Quantity[135, \"Minutes\"]",
    ),
    (
      "QuantityMagnitude[Quantity[MixedMagnitude[{1,30}],MixedUnit[{\"Hours\",\"Minutes\"}]]]",
      "MixedMagnitude[{1, 30}]",
    ),
    (
      "QuantityUnit[Quantity[MixedMagnitude[{1,30}],MixedUnit[{\"Hours\",\"Minutes\"}]]]",
      "MixedUnit[{\"Hours\", \"Minutes\"}]",
    ),
    (
      "RegionIntersection[Interval[{0,2}],Interval[{1,3}]]",
      "Interval[{1, 2}]",
    ),
    (
      "RegionUnion[Interval[{0,2}],Interval[{1,3}]]",
      "BooleanRegion[#1 || #2 & , {Interval[{0, 2}], Interval[{1, 3}]}]",
    ),
    (
      "RegionDifference[Interval[{0,2}],Interval[{1,3}]]",
      "BooleanRegion[#1 &&  !#2 & , {Interval[{0, 2}], Interval[{1, 3}]}]",
    ),
    (
      "RegionIntersection[Interval[{0,1}],Interval[{2,3}]]",
      "EmptyRegion[1]",
    ),
    ("RegionIntersection[Point[{0,0}],Disk[]]", "Point[{0, 0}]"),
    ("RegionIntersection[Disk[],Disk[]]", "Disk[{0, 0}]"),
    (
      "RegionIntersection[Line[{{0,0},{1,1}}],Line[{{0,1},{1,0}}]]",
      "Point[{{1/2, 1/2}}]",
    ),
    (
      "RegionIntersection[Rectangle[{0,0},{2,2}],Rectangle[{1,1},{3,3}]]",
      "Rectangle[{1, 1}, {2, 2}]",
    ),
    (
      "RegionUnion[Point[{0,0}],Point[{1,1}]]",
      "BooleanRegion[#1 || #2 & , {Point[{0, 0}], Point[{1, 1}]}]",
    ),
    (
      "RegionProduct[Interval[{0,1}],Interval[{0,2}]]",
      "Rectangle[{0, 0}, {1, 2}]",
    ),
    (
      "LineGraph[CycleGraph[4]]//EdgeList",
      "{UndirectedEdge[1, 2], UndirectedEdge[1, 3], UndirectedEdge[2, 4], UndirectedEdge[3, 4]}",
    ),
    (
      "LineGraph[CompleteGraph[4]]//EdgeList",
      "{UndirectedEdge[1, 2], UndirectedEdge[1, 3], UndirectedEdge[1, 4], UndirectedEdge[1, 5], UndirectedEdge[2, 3], UndirectedEdge[2, 4], UndirectedEdge[2, 6], UndirectedEdge[3, 5], UndirectedEdge[3, 6], UndirectedEdge[4, 5], UndirectedEdge[4, 6], UndirectedEdge[5, 6]}",
    ),
    (
      "LineGraph[StarGraph[4]]//EdgeList",
      "{UndirectedEdge[1, 2], UndirectedEdge[1, 3], UndirectedEdge[2, 3]}",
    ),
    (
      "LineGraph[Graph[{1->2,2->3,3->1}]]//EdgeList",
      "{DirectedEdge[1, 2], DirectedEdge[2, 3], DirectedEdge[3, 1]}",
    ),
    ("VertexList[LineGraph[CycleGraph[4]]]", "{1, 2, 3, 4}"),
    (
      "NeighborhoodGraph[PathGraph[Range[5]],3]//VertexList",
      "{3, 2, 4}",
    ),
    (
      "NeighborhoodGraph[CompleteGraph[5],1]//EdgeList",
      "{UndirectedEdge[1, 2], UndirectedEdge[1, 3], UndirectedEdge[1, 4], UndirectedEdge[1, 5], UndirectedEdge[2, 3], UndirectedEdge[2, 4], UndirectedEdge[2, 5], UndirectedEdge[3, 4], UndirectedEdge[3, 5], UndirectedEdge[4, 5]}",
    ),
    (
      "NeighborhoodGraph[CycleGraph[7],1,2]//EdgeList",
      "{UndirectedEdge[1, 2], UndirectedEdge[1, 7], UndirectedEdge[2, 3], UndirectedEdge[6, 7]}",
    ),
    (
      "NeighborhoodGraph[CycleGraph[7],1,2]//VertexList",
      "{1, 2, 3, 6, 7}",
    ),
    (
      "NeighborhoodGraph[Graph[{1->2,2->3,3->4,4->1}],2]//EdgeList",
      "{DirectedEdge[1, 2], DirectedEdge[2, 3]}",
    ),
    (
      "NeighborhoodGraph[GridGraph[{3,3}],5]//EdgeList",
      "{UndirectedEdge[5, 2], UndirectedEdge[5, 4], UndirectedEdge[5, 6], UndirectedEdge[5, 8]}",
    ),
    (
      "NeighborhoodGraph[CycleGraph[7],{1,4}]//EdgeList",
      "{UndirectedEdge[1, 2], UndirectedEdge[1, 7], UndirectedEdge[4, 3], UndirectedEdge[4, 5], UndirectedEdge[2, 3]}",
    ),
    ("ConnectedComponents[PathGraph[Range[4]]]", "{{1, 2, 3, 4}}"),
    (
      "ConnectedComponents[Graph[{1->2,2->1,2->3}]]",
      "{{3}, {1, 2}}",
    ),
    (
      "ConnectedComponents[Graph[{1,2,3},{1<->3}]]",
      "{{1, 3}, {2}}",
    ),
    ("ConnectedComponents[CompleteGraph[4]]", "{{1, 2, 3, 4}}"),
    ("ConnectedComponents[CycleGraph[5]]", "{{1, 2, 3, 4, 5}}"),
    ("ConnectedComponents[StarGraph[5]]", "{{1, 2, 3, 4, 5}}"),
    (
      "ConnectedComponents[GridGraph[{2,3}]]",
      "{{1, 2, 3, 4, 5, 6}}",
    ),
    (
      "Laplacian[f[r],{r,t},\"Polar\"]",
      "Derivative[1][f][r]/r + Derivative[2][f][r]",
    ),
    (
      "Laplacian[f[r,t],{r,t},\"Polar\"]",
      "(Derivative[0, 2][f][r, t]/r + Derivative[1, 0][f][r, t])/r + Derivative[2, 0][f][r, t]",
    ),
    (
      "Laplacian[f[r],{r,t,p},\"Spherical\"]",
      "(2*Derivative[1][f][r])/r + Derivative[2][f][r]",
    ),
    (
      "Laplacian[f[r],{r,t,z},\"Cylindrical\"]",
      "Derivative[1][f][r]/r + Derivative[2][f][r]",
    ),
    (
      "Quantile[ExponentialDistribution[l],q]",
      "ConditionalExpression[Piecewise[{{-(Log[1 - q]/l), q < 1}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[NormalDistribution[m,s],q]",
      "ConditionalExpression[m - Sqrt[2]*s*InverseErfc[2*q], 0 <= q <= 1]",
    ),
    (
      "Quantile[UniformDistribution[{a,b}],q]",
      "ConditionalExpression[Piecewise[{{a*(1 - q) + b*q, 0 < q < 1}, {a, q <= 0}}, b], 0 <= q <= 1]",
    ),
    (
      "Quantile[WeibullDistribution[a,b],q]",
      "ConditionalExpression[Piecewise[{{b*(-Log[1 - q])^a^(-1), 0 < q < 1}, {0, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[ExponentialDistribution[2],q]",
      "ConditionalExpression[Piecewise[{{-1/2*Log[1 - q], q < 1}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[CauchyDistribution[a,b],q]",
      "ConditionalExpression[Piecewise[{{a + b*Tan[Pi*(-1/2 + q)], 0 < q < 1}, {-Infinity, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[LogNormalDistribution[m,s],q]",
      "ConditionalExpression[Piecewise[{{E^(m - Sqrt[2]*s*InverseErfc[2*q]), 0 < q < 1}, {0, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[ParetoDistribution[k,a],q]",
      "ConditionalExpression[Piecewise[{{k/(1 - q)^a^(-1), q < 1}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[GammaDistribution[a,b],q]",
      "ConditionalExpression[Piecewise[{{b*InverseGammaRegularized[a, 0, q], 0 < q < 1}, {0, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[LaplaceDistribution[m,b],q]",
      "ConditionalExpression[Piecewise[{{m + b*Log[2*q], Inequality[0, Less, q, LessEqual, 1/2]}, {m - b*Log[2*(1 - q)], 1/2 < q < 1}, {-Infinity, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[LogisticDistribution[m,b],q]",
      "ConditionalExpression[Piecewise[{{m - b*Log[-1 + q^(-1)], 0 < q < 1}, {-Infinity, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
  ]);
}

#[test]
fn knapsacks_units_and_quantiles_2() {
  check(&[
    (
      "InverseCDF[ExponentialDistribution[l],q]",
      "ConditionalExpression[Piecewise[{{-(Log[1 - q]/l), q < 1}}, Infinity], 0 <= q <= 1]",
    ),
    ("Median[ExponentialDistribution[l]]", "Log[2]/l"),
    (
      "Probability[x>1,x\\[Distributed]NormalDistribution[0,1]]",
      "(1 - Erf[1/Sqrt[2]])/2",
    ),
    (
      "Probability[x>1,x\\[Distributed]NormalDistribution[m,s]]",
      "1 - Erfc[(-1 + m)/(Sqrt[2]*s)]/2",
    ),
    (
      "Probability[-1<x<1,x\\[Distributed]NormalDistribution[0,1]]",
      "Erf[1/Sqrt[2]]",
    ),
    (
      "Probability[x<1,x\\[Distributed]NormalDistribution[0,1]]",
      "(1 + Erf[1/Sqrt[2]])/2",
    ),
    (
      "Probability[x>2,x\\[Distributed]NormalDistribution[1,2]]",
      "(1 - Erf[1/(2*Sqrt[2])])/2",
    ),
    (
      "Probability[Abs[x]>1,x\\[Distributed]NormalDistribution[0,1]]",
      "Erfc[1/Sqrt[2]]",
    ),
    ("KnapsackSolve[{4,6,5},7]", "{1, 0, 0}"),
    ("KnapsackSolve[{6,4},7]", "{0, 1}"),
    ("KnapsackSolve[{4,4},7]", "{1, 0}"),
    ("KnapsackSolve[{{1,1},{2,2}},4]", "{4, 0}"),
    ("KnapsackSolve[{{2,2},{1,1}},4]", "{0, 4}"),
    ("KnapsackSolve[{{2,2},{3,3}},7]", "{2, 1}"),
    ("KnapsackSolve[{{1,1,1},{1,1,1},{1,1,1}},2]", "{1, 1, 0}"),
    ("KnapsackSolve[{{5,3,2},{4,2,3},{3,1,1}},8]", "{1, 2, 1}"),
    ("KnapsackSolve[{{0,1},{1,2}},3]", "{0, 1}"),
    ("KnapsackSolve[{{1,2}},1]", "{0}"),
    ("KnapsackSolve[{},5]", "{}"),
    ("KnapsackSolve[{1,2},0]", "{0, 0}"),
    ("KnapsackSolve[{{1/2,1/3},{1,1/2}},2]", "{0, 4}"),
    (
      "KnapsackSolve[{\"a\"->{60,10,1},\"b\"->{100,20,1}},30]",
      "{\"a\" -> 1, \"b\" -> 1}",
    ),
    ("KnapsackSolve[<|a->3,b->2|>,7]", "<|a -> 0, b -> 3|>"),
    ("KnapsackSolve[{{10,2,Infinity},{3,1,1}},5]", "{2, 1}"),
    ("FindVertexCover[PathGraph[Range[2]]]", "{1}"),
    ("FindVertexCover[PathGraph[Range[3]]]", "{2}"),
    ("FindVertexCover[PathGraph[Range[5]]]", "{2, 4}"),
    ("FindVertexCover[PathGraph[Range[6]]]", "{2, 4, 6}"),
    ("FindVertexCover[PathGraph[Range[7]]]", "{2, 4, 6}"),
    ("FindVertexCover[PathGraph[Range[8]]]", "{2, 4, 6, 8}"),
    ("FindVertexCover[CycleGraph[3]]", "{1, 2}"),
    ("FindVertexCover[CycleGraph[4]]", "{2, 4}"),
    ("FindVertexCover[CycleGraph[6]]", "{2, 4, 6}"),
    ("FindVertexCover[CycleGraph[7]]", "{1, 2, 4, 6}"),
    ("FindVertexCover[CycleGraph[8]]", "{2, 4, 6, 8}"),
    ("FindVertexCover[CompleteGraph[{2,3}]]", "{1, 2}"),
    ("FindVertexCover[CompleteGraph[{3,3}]]", "{4, 5, 6}"),
    ("FindVertexCover[GridGraph[{2,3}]]", "{2, 3, 6}"),
    ("FindVertexCover[GridGraph[{3,3}]]", "{2, 4, 6, 8}"),
    ("FindVertexCover[HypercubeGraph[3]]", "{2, 3, 5, 8}"),
    ("FindVertexCover[WheelGraph[6]]", "{1, 2, 3, 5}"),
    ("FindVertexCover[Graph[{1<->2,3<->4}]]", "{1, 3}"),
    (
      "FindVertexCover[Graph[{a<->b,b<->c,c<->d,b<->d}]]",
      "{b, c}",
    ),
    ("FindVertexCover[Graph[{2<->1}]]", "{2}"),
    (
      "FindVertexCover[Graph[{1<->2,2<->3,3<->1,3<->4}]]",
      "{1, 3}",
    ),
    ("FindVertexCover[Graph[{3<->1,1<->2}]]", "{1}"),
    ("BooleanFunction[30,{a}]", "a"),
    ("BooleanFunction[5,{a,b,c,d}]", " !a &&  !b &&  !d"),
    ("BooleanFunction[-1,{a,b}]", "True"),
    ("BooleanFunction[100,{a,b}]", "a &&  !b"),
    (
      "BooleanFunction[6,{a,b},\"IMPLIES\"]",
      "Implies[Implies[a, b],  !Implies[ !a,  !b]]",
    ),
    (
      "BooleanFunction[6,{a,b},\"NAND\"]",
      "Nand[Nand[a,  !b], Nand[ !a, b]]",
    ),
    (
      "BooleanFunction[6,{a,b},\"NOR\"]",
      "Nor[Nor[ !a,  !b], Nor[a, b]]",
    ),
    ("BooleanFunction[{0,1},{a}]", " !a"),
    (
      "BooleanFunction[{True,False,False,True}]",
      "BooleanFunction[\"BDD\" -> {2, 0, 2, -2, 1, 1, -1}]",
    ),
    ("BooleanFunction[{{True,True}->True},{a,b}]", "True"),
    (
      "BooleanFunction[{{True,True}->True,{_,_}->False},{a,b}]",
      "a && b",
    ),
    (
      "BooleanFunction[{{1,0}->1,{0,1}->1,{_,_}->0},{x,y}]",
      "(x &&  !y) || ( !x && y)",
    ),
    ("BooleanFunction[2,2,{a,b},\"CNF\"]", " !a && b"),
    (
      "BooleanFunction[30,3,{a,b,c},\"CNF\"]",
      "( !a ||  !b) && ( !a ||  !c) && (a || b || c)",
    ),
    (
      "Capitalize[\"the quick brown fox jumps over the lazy dog\",\"TitleCase\"]",
      "\"The Quick Brown Fox Jumps over the Lazy Dog\"",
    ),
    (
      "Capitalize[\"war and peace\",\"TitleCase\"]",
      "\"War and Peace\"",
    ),
    (
      "Capitalize[\"gone with the wind\",\"TitleCase\"]",
      "\"Gone with the Wind\"",
    ),
    (
      "Capitalize[\"to be or not to be\",\"TitleCase\"]",
      "\"To Be or Not to Be\"",
    ),
    (
      "Capitalize[\"what are you looking at\",\"TitleCase\"]",
      "\"What Are You Looking At\"",
    ),
    (
      "Capitalize[\"a man for all seasons\",\"TitleCase\"]",
      "\"A Man for All Seasons\"",
    ),
    (
      "Capitalize[\"one flew over the cuckoo's nest\",\"TitleCase\"]",
      "\"One Flew over the Cuckoo's Nest\"",
    ),
    (
      "Capitalize[\"life is but a dream\",\"TitleCase\"]",
      "\"Life Is but a Dream\"",
    ),
    (
      "Capitalize[\"an end from within into the night by a man nor yet so if as via per\",\"TitleCase\"]",
      "\"An End from within into the Night by a Man nor yet so if as via Per\"",
    ),
    (
      "Capitalize[\"HELLO WORLD\",\"TitleCase\"]",
      "\"HELLO WORLD\"",
    ),
    (
      "Capitalize[\"well-known facts\",\"TitleCase\"]",
      "\"Well-Known Facts\"",
    ),
    (
      "Capitalize[\"the world: a history\",\"TitleCase\"]",
      "\"The World: a History\"",
    ),
    (
      "Capitalize[{\"of mice and men\",\"the end of\"},\"TitleCase\"]",
      "{\"Of Mice and Men\", \"The End Of\"}",
    ),
    (
      "Capitalize[\"about above across after against along among around before behind below beneath beside between beyond down during except inside like near off on onto out outside past since through throughout till toward under until up upon without x\",\"TitleCase\"]",
      "\"About above across after against along among around before behind below beneath beside between beyond down during except inside like near off on onto out outside past since through throughout till toward under until up upon without X\"",
    ),
    (
      "Capitalize[\"he is it was be been am are were do does that this these when while because although though than x\",\"TitleCase\"]",
      "\"He Is It Was Be Been Am Are Were Do Does that This These when while because although though than X\"",
    ),
    (
      "Capitalize[\"x my our your his her their its x\",\"TitleCase\"]",
      "\"X My Our Your His Her Their Its X\"",
    ),
    (
      "Capitalize[\"x and x but x or x nor x yet x so x for x\",\"TitleCase\"]",
      "\"X and X but X or X nor X yet X so X for X\"",
    ),
    (
      "Capitalize[\"x at x by x in x of x on x to x up x x\",\"TitleCase\"]",
      "\"X at X by X in X of X on X to X up X X\"",
    ),
    (
      "Capitalize[\"x as x if x is x it x via x per x vs x with x from x into x\",\"TitleCase\"]",
      "\"X as X if X Is X It X via X per X vs X with X from X into X\"",
    ),
    (
      "UnitSimplify[Quantity[60,\"Kilometers\"/\"Hours\"]]",
      "Quantity[60, \"Kilometers\"/\"Hours\"]",
    ),
  ]);
}

#[test]
fn knapsacks_units_and_quantiles_3() {
  check(&[
    (
      "UnitSimplify[Quantity[1,\"Kilograms\"/\"Meters\"^3]]",
      "Quantity[1, \"Kilograms\"/\"Meters\"^3]",
    ),
    (
      "UnitSimplify[Quantity[2,\"Farads\"*\"Volts\"]]",
      "Quantity[2, \"Coulombs\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Watts\"*\"Seconds\"]]",
      "Quantity[1, \"Joules\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Watts\"*\"Hours\"]]",
      "Quantity[1, \"Hours\"*\"Watts\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Kilonewtons\"*\"Meters\"]]",
      "Quantity[1, \"Kilojoules\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Newtons\"*\"Kilometers\"]]",
      "Quantity[1, \"Kilojoules\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Feet\"*\"Meters\"]]",
      "Quantity[381/1250, \"Meters\"^2]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Hours\"*\"Kilometers\"/\"Hours\"]]",
      "Quantity[1, \"Kilometers\"]",
    ),
    (
      "UnitSimplify[Quantity[1,1/\"Seconds\"]]",
      "Quantity[1, \"Hertz\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Webers\"/\"Meters\"^2]]",
      "Quantity[1, \"Teslas\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Joules\"/\"Coulombs\"]]",
      "Quantity[1, \"Volts\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Coulombs\"/\"Volts\"]]",
      "Quantity[1, \"Farads\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Volts\"*\"Seconds\"]]",
      "Quantity[1, \"Webers\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Volts\"*\"Seconds\"/\"Amperes\"]]",
      "Quantity[1, \"Henries\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Amperes\"/\"Volts\"]]",
      "Quantity[1, \"Ohms\"^(-1)]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Newtons\"]]",
      "Quantity[1, \"Newtons\"]",
    ),
    (
      "UnitSimplify[Quantity[1.5,\"Kilograms\"*\"Meters\"/\"Seconds\"^2]]",
      "Quantity[1.5, \"Newtons\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Meters\"/\"Kilometers\"]]",
      "1/1000",
    ),
    (
      "UnitSimplify[Quantity[1,\"Grams\"*\"Meters\"/\"Seconds\"^2]]",
      "Quantity[1, \"Millinewtons\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Joules\"/\"Meters\"]]",
      "Quantity[1, \"Newtons\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Joules\"/\"Newtons\"]]",
      "Quantity[1, \"Meters\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Watts\"/\"Volts\"]]",
      "Quantity[1, \"Amperes\"]",
    ),
    (
      "UnitSimplify[{Quantity[1,\"Newtons\"*\"Meters\"],3}]",
      "{Quantity[1, \"Joules\"], 3}",
    ),
    ("UnitSimplify[x]", "x"),
    ("UnitSimplify[\"Meters\"]", "\"Meters\""),
    (
      "UnitSimplify[Quantity[1,\"Meters\"/\"Seconds\"^2]]",
      "Quantity[1, \"Meters\"/\"Seconds\"^2]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Newtons\"/\"Kilograms\"]]",
      "Quantity[1, \"Newtons\"/\"Kilograms\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Moles\"/\"Liters\"]]",
      "Quantity[1, \"Moles\"/\"Liters\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Liters\"/\"Meters\"^2]]",
      "Quantity[1, \"Millimeters\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Teslas\"*\"Meters\"^2]]",
      "Quantity[1, \"Webers\"]",
    ),
    (
      "UnitConvert[Quantity[MixedMagnitude[{1,30,20}],MixedUnit[{\"Hours\",\"Minutes\",\"Seconds\"}]],\"Hours\"]",
      "Quantity[271/180, \"Hours\"]",
    ),
    (
      "UnitConvert[Quantity[1.5,\"Hours\"],MixedUnit[{\"Hours\",\"Minutes\"}]]",
      "Quantity[MixedMagnitude[{1, 30.}], MixedUnit[{\"Hours\", \"Minutes\"}]]",
    ),
    (
      "UnitConvert[Quantity[100,\"Ounces\"],MixedUnit[{\"Pounds\",\"Ounces\"}]]",
      "Quantity[MixedMagnitude[{6, 4}], MixedUnit[{\"Pounds\", \"Ounces\"}]]",
    ),
    (
      "UnitConvert[Quantity[7/3,\"Hours\"],MixedUnit[{\"Hours\",\"Minutes\"}]]",
      "Quantity[MixedMagnitude[{2, 20}], MixedUnit[{\"Hours\", \"Minutes\"}]]",
    ),
    (
      "UnitConvert[Quantity[1,\"Hours\"],MixedUnit[{\"Minutes\"}]]",
      "Quantity[60, \"Minutes\"]",
    ),
    (
      "2 Quantity[MixedMagnitude[{1,30}],MixedUnit[{\"Hours\",\"Minutes\"}]]",
      "Quantity[MixedMagnitude[{3, 0}], MixedUnit[{\"Hours\", \"Minutes\"}]]",
    ),
    (
      "Quantity[MixedMagnitude[{1,30}],MixedUnit[{\"Hours\",\"Minutes\"}]]/2",
      "Quantity[MixedMagnitude[{0, 45}], MixedUnit[{\"Hours\", \"Minutes\"}]]",
    ),
    (
      "Quantity[MixedMagnitude[{1,30}],MixedUnit[{\"Hours\",\"Minutes\"}]]+Quantity[MixedMagnitude[{2,45}],MixedUnit[{\"Hours\",\"Minutes\"}]]",
      "Quantity[MixedMagnitude[{4, 15}], MixedUnit[{\"Hours\", \"Minutes\"}]]",
    ),
    (
      "Quantity[MixedMagnitude[{1,30}],MixedUnit[{\"Hours\",\"Minutes\"}]]>Quantity[1,\"Hours\"]",
      "True",
    ),
    (
      "Quantity[MixedMagnitude[{1,90}],MixedUnit[{\"Hours\",\"Minutes\"}]]",
      "Quantity[MixedMagnitude[{2, 30}], MixedUnit[{\"Hours\", \"Minutes\"}]]",
    ),
    (
      "N[Quantity[MixedMagnitude[{1,30}],MixedUnit[{\"Hours\",\"Minutes\"}]]]",
      "Quantity[MixedMagnitude[{1, 30.}], MixedUnit[{\"Hours\", \"Minutes\"}]]",
    ),
    (
      "UnitConvert[Quantity[MixedMagnitude[{1,30}],MixedUnit[{\"Hours\",\"Minutes\"}]]]",
      "Quantity[5400, \"Seconds\"]",
    ),
    ("DayCount[{2024,1,6},{2024,1,8},\"Weekday\"]", "1"),
    ("DayCount[{2024,1,6},{2024,1,8},\"Weekend\"]", "1"),
    (
      "DayRange[{2024,1,1},{2024,1,20},\"Monday\"]",
      "{DateObject[{2024, 1, 1}, \"Day\"], DateObject[{2024, 1, 8}, \"Day\"], DateObject[{2024, 1, 15}, \"Day\"]}",
    ),
    ("RegionIntersection[Point[{2,0}],Disk[]]", "EmptyRegion[2]"),
    ("RegionIntersection[Disk[],Point[{0,0}]]", "Point[{0, 0}]"),
    (
      "RegionIntersection[Point[{0,0}],Point[{0,0}]]",
      "Point[{0, 0}]",
    ),
    (
      "RegionIntersection[Point[{0,0}],Point[{1,0}]]",
      "EmptyRegion[2]",
    ),
    (
      "RegionIntersection[Point[{{0,0},{2,0},{1/2,0}}],Disk[]]",
      "Point[{{0, 0}, {1/2, 0}}]",
    ),
    (
      "RegionIntersection[Interval[{0,2}],Interval[{1,3}],Interval[{3/2,5}]]",
      "Interval[{3/2, 2}]",
    ),
    (
      "RegionIntersection[Interval[{0,1}],Interval[{1,3}]]",
      "Interval[{1, 1}]",
    ),
    (
      "RegionIntersection[Interval[{0,1},{2,3}],Interval[{1/2,5/2}]]",
      "Interval[{1/2, 1}, {2, 5/2}]",
    ),
    (
      "RegionIntersection[Point[{0,0,0}],Ball[{0,0,0},1]]",
      "Point[{0, 0, 0}]",
    ),
    (
      "Quantile[GammaDistribution[a,b,g,d],q]",
      "ConditionalExpression[Piecewise[{{d + b*InverseGammaRegularized[a, 0, q]^g^(-1), 0 < q < 1}, {d, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[ChiSquareDistribution[n],q]",
      "ConditionalExpression[Piecewise[{{2*InverseGammaRegularized[n/2, 0, q], 0 < q < 1}, {0, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[BetaDistribution[a,b],q]",
      "ConditionalExpression[Piecewise[{{InverseBetaRegularized[q, a, b], 0 < q < 1}, {0, q <= 0}}, 1], 0 <= q <= 1]",
    ),
    (
      "Quantile[StudentTDistribution[n],q]",
      "ConditionalExpression[Piecewise[{{-(Sqrt[n]*Sqrt[-1 + InverseBetaRegularized[2*q, n/2, 1/2]^(-1)]), 0 < q < 1/2}, {0, q == 1/2}, {Sqrt[n]*Sqrt[-1 + InverseBetaRegularized[2*(1 - q), n/2, 1/2]^(-1)], 1/2 < q < 1}, {-Infinity, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[RayleighDistribution[s],q]",
      "s*Sqrt[-Log[(1 - q)^2]]",
    ),
    (
      "Quantile[GumbelDistribution[a,b],q]",
      "ConditionalExpression[Piecewise[{{a + b*Log[-Log[1 - q]], 0 < q < 1}, {-Infinity, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[ExtremeValueDistribution[a,b],q]",
      "ConditionalExpression[Piecewise[{{a - b*Log[-Log[q]], 0 < q < 1}, {-Infinity, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[MaxwellDistribution[s],q]",
      "ConditionalExpression[Piecewise[{{Sqrt[2]*s*Sqrt[InverseGammaRegularized[3/2, 1 - q]], 0 < q < 1}, {0, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[HalfNormalDistribution[t],q]",
      "ConditionalExpression[Piecewise[{{(Sqrt[Pi]*InverseErf[q])/t, 0 < q < 1}, {0, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[ErlangDistribution[k,l],q]",
      "ConditionalExpression[Piecewise[{{InverseGammaRegularized[k, 0, q]/l, 0 < q < 1}, {0, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[UniformDistribution[],q]",
      "ConditionalExpression[Piecewise[{{q, 0 < q < 1}, {0, q <= 0}}, 1], 0 <= q <= 1]",
    ),
    (
      "Quantile[UniformDistribution[{0,2}],q]",
      "ConditionalExpression[Piecewise[{{2*q, 0 < q < 1}, {0, q <= 0}}, 2], 0 <= q <= 1]",
    ),
    (
      "Quantile[NormalDistribution[],q]",
      "ConditionalExpression[-(Sqrt[2]*InverseErfc[2*q]), 0 <= q <= 1]",
    ),
    (
      "Quantile[NormalDistribution[0,1],q]",
      "ConditionalExpression[-(Sqrt[2]*InverseErfc[2*q]), 0 <= q <= 1]",
    ),
    (
      "Quantile[CauchyDistribution[0,1],q]",
      "ConditionalExpression[Piecewise[{{Tan[Pi*(-1/2 + q)], 0 < q < 1}, {-Infinity, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[LogisticDistribution[0,1],q]",
      "ConditionalExpression[Piecewise[{{-Log[-1 + q^(-1)], 0 < q < 1}, {-Infinity, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[LaplaceDistribution[0,1],q]",
      "ConditionalExpression[Piecewise[{{Log[2*q], Inequality[0, Less, q, LessEqual, 1/2]}, {-Log[2*(1 - q)], 1/2 < q < 1}, {-Infinity, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[ArcSinDistribution[{0,1}],q]",
      "ConditionalExpression[Piecewise[{{Sin[(Pi*q)/2]^2, 0 < q < 1}, {0, q <= 0}}, 1], 0 <= q <= 1]",
    ),
    (
      "Quantile[FrechetDistribution[a,b],q]",
      "ConditionalExpression[Piecewise[{{b/(-Log[q])^a^(-1), 0 < q < 1}, {0, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[LogLogisticDistribution[g,s],q]",
      "ConditionalExpression[Piecewise[{{s/((1 - q)/q)^g^(-1), 0 < q < 1}, {0, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[PowerDistribution[k,a],q]",
      "ConditionalExpression[Piecewise[{{q^a^(-1)/k, 0 < q < 1}, {0, q <= 0}}, k^(-1)], 0 <= q <= 1]",
    ),
    (
      "Quantile[KumaraswamyDistribution[a,b],q]",
      "ConditionalExpression[Piecewise[{{(1 - (1 - q)^b^(-1))^a^(-1), 0 < q < 1}, {0, q <= 0}}, 1], 0 <= q <= 1]",
    ),
    (
      "Quantile[InverseGammaDistribution[a,b],q]",
      "ConditionalExpression[Piecewise[{{b/InverseGammaRegularized[a, q], 0 < q < 1}, {0, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[LevyDistribution[m,s],q]",
      "ConditionalExpression[Piecewise[{{m + s/(2*InverseErfc[q]^2), 0 < q < 1}, {m, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[GompertzMakehamDistribution[l,x],q]",
      "ConditionalExpression[Piecewise[{{Log[1 - Log[1 - q]/x]/l, 0 < q < 1}, {0, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[ParetoDistribution[k,a,m],q]",
      "ConditionalExpression[Piecewise[{{m + k*(-1 + (1 - q)^(-a^(-1))), 0 < q < 1}, {m, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
  ]);
}

#[test]
fn knapsacks_units_and_quantiles_4() {
  check(&[
    (
      "Quantile[WeibullDistribution[a,b,m],q]",
      "ConditionalExpression[Piecewise[{{m + b*(-Log[1 - q])^a^(-1), 0 < q < 1}, {m, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[SechDistribution[m,s],q]",
      "ConditionalExpression[Piecewise[{{(m*Pi - s*Log[Cot[(Pi*q)/2]^2])/Pi, 0 < q < 1}, {-Infinity, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "Quantile[ExponentialDistribution[l],{q,1/2}]",
      "{ConditionalExpression[Piecewise[{{-(Log[1 - q]/l), q < 1}}, Infinity], 0 <= q <= 1], Log[2]/l}",
    ),
    (
      "Quantile[ExponentialDistribution[l],q]/.q->1/3",
      "Log[3/2]/l",
    ),
    (
      "Quantile[BernoulliDistribution[p],q]",
      "ConditionalExpression[Piecewise[{{1, q > 1 - p}}, 0], 0 <= q <= 1]",
    ),
    (
      "Quantile[GeometricDistribution[p],q]",
      "Quantile[GeometricDistribution[p], q]",
    ),
    (
      "Quantile[PoissonDistribution[m],q]",
      "Quantile[PoissonDistribution[m], q]",
    ),
    ("KnapsackSolve[{{2,4},{1,2}},8]", "{0, 4}"),
    (
      "KnapsackSolve[{{5,5,1},{4,4,1},{3,3,1},{2,2,1}},9]",
      "{0, 1, 1, 1}",
    ),
    ("KnapsackSolve[{3,5,7},15]", "{5, 0, 0}"),
    ("KnapsackSolve[{4,4},9]", "{2, 0}"),
    ("KnapsackSolve[{4,6},13]", "{3, 0}"),
    ("KnapsackSolve[{{10,5},{6,3},{4,2}},10]", "{0, 0, 5}"),
    (
      "KnapsackSolve[{{60,10,1},{100,20,1},{120,30,1}},50]",
      "{0, 1, 1}",
    ),
    ("KnapsackSolve[{{3,4},{3,5}},9]", "{2, 0}"),
    (
      "LinearOptimization[x+y,{2x+3y>=5,x>=0,y>=0},{Element[x,Integers],Element[y,Integers]}]",
      "{x -> 1, y -> 1}",
    ),
    (
      "LinearOptimization[x+y,{2x+3y>=5,x>=0,y>=0},Element[{x,y},Integers]]",
      "{x -> 1, y -> 1}",
    ),
    (
      "LinearOptimization[x+y,{2x+3y>=5,x>=0,y>=0},{Element[{x,y},Integers]}]",
      "{x -> 1, y -> 1}",
    ),
    (
      "LinearOptimization[x+y+3,{x>1,y>2},{x,y}]",
      "{x -> 1, y -> 2}",
    ),
    (
      "LinearOptimization[x+y,{x>=1,y>=2},{x,y},\"PrimalMinimizerRules\"]",
      "{x -> 1, y -> 2}",
    ),
    (
      "LinearOptimization[x+y,{x>=1,y>=2},{x,y},\"DualityGap\"]",
      "0",
    ),
    (
      "LinearOptimization[x+y,{x>=1,y>=2},{x,y},\"PrimalMinimizerVector\"]",
      "{1, 2}",
    ),
    (
      "LinearOptimization[x+y,{x>=1,y>=2},{x,y},\"DualMaximumValue\"]",
      "3",
    ),
    ("LinearOptimization[x,x>=1,x]", "{x -> 1}"),
    ("LinearOptimization[x,{x>=1},x]", "{x -> 1}"),
    ("LinearOptimization[1,{x>=1},{x}]", "{x -> 1}"),
    (
      "LinearOptimization[x+y,{x>=1.5,y>=2},{x,y},\"PrimalMinimumValue\"]",
      "3.5",
    ),
    (
      "LinearOptimization[0.5x+y,{x>=1,y>=2},{x,y},{\"PrimalMinimumValue\",\"PrimalMinimizer\"}]",
      "{2.5, {1., 2.}}",
    ),
    (
      "LinearOptimization[{1,1},{{{1,2},{1,0},{0,1}},{-3,0,0}},\"PrimalMinimumValue\"]",
      "3/2",
    ),
    (
      "LinearOptimization[Subscript[x,1],{Subscript[x,1]>=1},{Subscript[x,1]}]",
      "{Subscript[x, 1] -> 1}",
    ),
    (
      "LinearOptimization[x+y,{x>=1,y>=2,True},{x,y}]",
      "{x -> 1, y -> 2}",
    ),
    (
      "UnitSimplify[Quantity[1,\"Joules\"/\"Pascals\"]]",
      "Quantity[1, \"Meters\"^3]",
    ),
    ("UnitSimplify[Quantity[1,\"Meters\"^3/\"Liters\"]]", "1000"),
    (
      "UnitSimplify[Quantity[1,\"Liters\"*\"Meters\"]]",
      "Quantity[1/1000, \"Meters\"^4]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Meters\"*\"Centimeters\"]]",
      "Quantity[100, \"Centimeters\"^2]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Kilometers\"*\"Meters\"]]",
      "Quantity[1000, \"Meters\"^2]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Hours\"*\"Minutes\"]]",
      "Quantity[216000, \"Seconds\"^2]",
    ),
    (
      "UnitSimplify[Quantity[1,1/\"Minutes\"]]",
      "Quantity[1/60, \"Hertz\"]",
    ),
    (
      "UnitSimplify[Quantity[1,1/\"Hours\"]]",
      "Quantity[1/3600, \"Hertz\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Kilograms\"*\"Grams\"]]",
      "Quantity[1/1000, \"Kilograms\"^2]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Kilowatts\"*\"Hours\"]]",
      "Quantity[1, \"Hours\"*\"Kilowatts\"]",
    ),
    (
      "UnitSimplify[Quantity[1,\"Kilometers\"/\"Hours\"*\"Minutes\"]]",
      "Quantity[50/3, \"Meters\"]",
    ),
    (
      "UnitSimplify[Quantity[5,\"Kilograms\"*\"Meters\"^2/\"Seconds\"^2]]",
      "Quantity[5, \"Joules\"]",
    ),
    (
      "UnitSimplify[Quantity[5,\"Kilograms\"*\"Meters\"^2/\"Seconds\"^3]]",
      "Quantity[5, \"Watts\"]",
    ),
    (
      "UnitSimplify[Quantity[5,\"Kilograms\"/(\"Meters\"*\"Seconds\"^2)]]",
      "Quantity[5, \"Pascals\"]",
    ),
    (
      "UnitSimplify[Quantity[5,\"Kilograms\"/\"Seconds\"^2]]",
      "Quantity[5, \"Kilograms\"/\"Seconds\"^2]",
    ),
    (
      "UnitSimplify[Quantity[5,\"Newtons\"/\"Meters\"]]",
      "Quantity[5, \"Newtons\"/\"Meters\"]",
    ),
    (
      "UnitSimplify[Quantity[5,\"Newtons\"*\"Seconds\"]]",
      "Quantity[5, \"Newtons\"*\"Seconds\"]",
    ),
    (
      "UnitSimplify[Quantity[5,\"Pascals\"*\"Seconds\"]]",
      "Quantity[5, \"Pascals\"*\"Seconds\"]",
    ),
    (
      "UnitSimplify[Quantity[5,\"Pascals\"*\"Meters\"^2]]",
      "Quantity[5, \"Newtons\"]",
    ),
    (
      "UnitSimplify[Quantity[5,\"Amperes\"*\"Seconds\"]]",
      "Quantity[5, \"Coulombs\"]",
    ),
    (
      "UnitSimplify[Quantity[5,\"Amperes\"*\"Ohms\"]]",
      "Quantity[5, \"Volts\"]",
    ),
    (
      "UnitSimplify[Quantity[5,\"Amperes\"^2*\"Ohms\"]]",
      "Quantity[5, \"Watts\"]",
    ),
    (
      "UnitSimplify[Quantity[5,\"Ohms\"*\"Farads\"]]",
      "Quantity[5, \"Seconds\"]",
    ),
    (
      "UnitSimplify[Quantity[5,1/(\"Ohms\"*\"Farads\")]]",
      "Quantity[5, \"Hertz\"]",
    ),
    (
      "UnitSimplify[Quantity[5,\"Joules\"/(\"Kilograms\"*\"Kelvins\")]]",
      "Quantity[5, \"Joules\"/(\"Kelvins\"*\"Kilograms\")]",
    ),
    (
      "UnitSimplify[Quantity[5,\"Kilonewtons\"/\"Meters\"^2]]",
      "Quantity[5, \"Kilopascals\"]",
    ),
    (
      "UnitSimplify[Quantity[5,\"Newtons\"/\"Millimeters\"^2]]",
      "Quantity[5, \"Megapascals\"]",
    ),
    (
      "Probability[1<x<2,x\\[Distributed]NormalDistribution[0,1]]",
      "(-Erf[1/Sqrt[2]] + Erf[Sqrt[2]])/2",
    ),
    (
      "Probability[-1<x<2,x\\[Distributed]NormalDistribution[0,1]]",
      "(Erf[1/Sqrt[2]] + Erf[Sqrt[2]])/2",
    ),
    (
      "Probability[-2<x<-1,x\\[Distributed]NormalDistribution[0,1]]",
      "(-Erf[1/Sqrt[2]] + Erf[Sqrt[2]])/2",
    ),
    (
      "Probability[x>-1,x\\[Distributed]NormalDistribution[0,1]]",
      "(1 + Erf[1/Sqrt[2]])/2",
    ),
    (
      "Probability[x<-1,x\\[Distributed]NormalDistribution[0,1]]",
      "(1 - Erf[1/Sqrt[2]])/2",
    ),
    (
      "Probability[x>0,x\\[Distributed]NormalDistribution[0,1]]",
      "1/2",
    ),
    (
      "Probability[0<x<1,x\\[Distributed]NormalDistribution[0,1]]",
      "Erf[1/Sqrt[2]]/2",
    ),
    (
      "Probability[-1<x<1,x\\[Distributed]NormalDistribution[1,2]]",
      "Erf[1/Sqrt[2]]/2",
    ),
    (
      "Probability[x<a,x\\[Distributed]NormalDistribution[0,1]]",
      "Erfc[-(a/Sqrt[2])]/2",
    ),
    (
      "Probability[x>a,x\\[Distributed]NormalDistribution[0,1]]",
      "Erfc[a/Sqrt[2]]/2",
    ),
    (
      "Probability[x>1,x\\[Distributed]NormalDistribution[m,1]]",
      "1 - Erfc[(-1 + m)/Sqrt[2]]/2",
    ),
    (
      "Probability[x<1,x\\[Distributed]NormalDistribution[m,s]]",
      "Erfc[(-1 + m)/(Sqrt[2]*s)]/2",
    ),
    (
      "Probability[Abs[x]<1,x\\[Distributed]NormalDistribution[0,1]]",
      "1 - Erfc[1/Sqrt[2]]",
    ),
    (
      "Probability[Abs[x-1]<2,x\\[Distributed]NormalDistribution[1,2]]",
      "1 - Erfc[1/Sqrt[2]]",
    ),
    (
      "Probability[x^2<2,x\\[Distributed]NormalDistribution[]]",
      "(Erfc[-1] - Erfc[1])/2",
    ),
    (
      "Probability[x>85,x\\[Distributed]NormalDistribution[70,10]]",
      "(1 - Erf[3/(2*Sqrt[2])])/2",
    ),
    (
      "Probability[60<x<80,x\\[Distributed]NormalDistribution[70,10]]",
      "Erf[1/Sqrt[2]]",
    ),
    (
      "Probability[x>1,x\\[Distributed]LogNormalDistribution[0,1]]",
      "1/2",
    ),
    (
      "Probability[x>2,x\\[Distributed]LogNormalDistribution[0,1]]",
      "(1 - Erf[Log[2]/Sqrt[2]])/2",
    ),
    (
      "Probability[x<2,x\\[Distributed]LogNormalDistribution[0,1]]",
      "(1 + Erf[Log[2]/Sqrt[2]])/2",
    ),
    (
      "Probability[x<1,x\\[Distributed]HalfNormalDistribution[1]]",
      "Erf[1/Sqrt[Pi]]",
    ),
    (
      "Probability[x>1,x\\[Distributed]HalfNormalDistribution[1]]",
      "1 - Erf[1/Sqrt[Pi]]",
    ),
  ]);
}

#[test]
fn knapsacks_units_and_quantiles_5() {
  check(&[
    (
      "Probability[x>1,x\\[Distributed]GammaDistribution[2,1]]",
      "2/E",
    ),
    (
      "Probability[x>1,x\\[Distributed]GammaDistribution[a,b]]",
      "Gamma[a, b^(-1)]/Gamma[a]",
    ),
    (
      "Probability[x>1,x\\[Distributed]CauchyDistribution[0,1]]",
      "1/4",
    ),
    (
      "Probability[x>1,x\\[Distributed]ExponentialDistribution[l]]",
      "E^(-l)",
    ),
    (
      "Probability[1<x<2,x\\[Distributed]ExponentialDistribution[l]]",
      "(-1 + E^l)/E^(2*l)",
    ),
    (
      "Probability[x>1,x\\[Distributed]WeibullDistribution[2,3]]",
      "E^(-1/9)",
    ),
    (
      "Probability[x>1,x\\[Distributed]LogisticDistribution[0,1]]",
      "(1 + E)^(-1)",
    ),
    (
      "Laplacian[f[r,t,p],{r,t,p},\"Spherical\"]",
      "(Derivative[0, 2, 0][f][r, t, p]/r + Derivative[1, 0, 0][f][r, t, p])/r + (Csc[t]*((Csc[t]*Derivative[0, 0, 2][f][r, t, p])/r + (Cos[t]*Derivative[0, 1, 0][f][r, t, p])/r + Sin[t]*Derivative[1, 0, 0][f][r, t, p]))/r + Derivative[2, 0, 0][f][r, t, p]",
    ),
    (
      "Laplacian[f[r,t,z],{r,t,z},\"Cylindrical\"]",
      "Derivative[0, 0, 2][f][r, t, z] + (Derivative[0, 2, 0][f][r, t, z]/r + Derivative[1, 0, 0][f][r, t, z])/r + Derivative[2, 0, 0][f][r, t, z]",
    ),
    ("Laplacian[r^2,{r,t},\"Polar\"]", "4"),
    (
      "Laplacian[r^n,{r,t},\"Polar\"]",
      "n*r^(-2 + n) + (-1 + n)*n*r^(-2 + n)",
    ),
    ("Laplacian[Log[r],{r,t},\"Polar\"]", "0"),
    ("Laplacian[1/r,{r,t,p},\"Spherical\"]", "0"),
    (
      "Laplacian[r^n,{r,t,p},\"Spherical\"]",
      "2*n*r^(-2 + n) + (-1 + n)*n*r^(-2 + n)",
    ),
    (
      "Laplacian[r^2 Sin[t],{r,t,p},\"Spherical\"]",
      "3*Sin[t] + (Csc[t]*(r*Cos[t]^2 + 2*r*Sin[t]^2))/r",
    ),
    ("Laplacian[r^2 Cos[t],{r,t},\"Polar\"]", "3*Cos[t]"),
    ("Laplacian[r Cos[t],{r,t},\"Polar\"]", "0"),
    (
      "Laplacian[Exp[-r],{r,t,p},\"Spherical\"]",
      "E^(-r) - 2/(E^r*r)",
    ),
    (
      "Laplacian[Exp[-a r]/r,{r,t,p},\"Spherical\"]",
      "2/(E^(a*r)*r^3) + (2*a)/(E^(a*r)*r^2) + a^2/(E^(a*r)*r) + (2*(-(1/(E^(a*r)*r^2)) - a/(E^(a*r)*r)))/r",
    ),
    (
      "Laplacian[f[t],{r,t,p},\"Spherical\"]",
      "(Cot[t]*Derivative[1][f][t])/r^2 + Derivative[2][f][t]/r^2",
    ),
    (
      "Laplacian[f[p],{r,t,p},\"Spherical\"]",
      "(Csc[t]^2*Derivative[2][f][p])/r^2",
    ),
    ("Laplacian[f[t],{r,t},\"Polar\"]", "Derivative[2][f][t]/r^2"),
    ("Laplacian[r z,{r,t,z},\"Cylindrical\"]", "z/r"),
    (
      "Laplacian[g[r] h[t],{r,t},\"Polar\"]",
      "h[t]*Derivative[2][g][r] + (h[t]*Derivative[1][g][r] + (g[r]*Derivative[2][h][t])/r)/r",
    ),
    (
      "Laplacian[g[r] h[t],{r,t,p},\"Spherical\"]",
      "(Csc[t]*(h[t]*Sin[t]*Derivative[1][g][r] + (Cos[t]*g[r]*Derivative[1][h][t])/r))/r + h[t]*Derivative[2][g][r] + (h[t]*Derivative[1][g][r] + (g[r]*Derivative[2][h][t])/r)/r",
    ),
    (
      "Laplacian[Sin[r],{r,t,p},\"Spherical\"]",
      "(2*Cos[r])/r - Sin[r]",
    ),
    (
      "Laplacian[Sin[k r]/r,{r,t,p},\"Spherical\"]",
      "(-2*k*Cos[k*r])/r^2 + (2*Sin[k*r])/r^3 - (k^2*Sin[k*r])/r + (2*((k*Cos[k*r])/r - Sin[k*r]/r^2))/r",
    ),
    (
      "Laplacian[BesselJ[0,r],{r,t},\"Polar\"]",
      "-(BesselJ[1, r]/r) + (-BesselJ[0, r] + BesselJ[2, r])/2",
    ),
    (
      "Laplacian[f[r],{r,t},{\"Polar\",2}]",
      "Derivative[1][f][r]/r + Derivative[2][f][r]",
    ),
    (
      "Laplacian[f[x,y],{x,y},\"Cartesian\"]",
      "Derivative[0, 2][f][x, y] + Derivative[2, 0][f][x, y]",
    ),
    (
      "Div[{f[r],0},{r,t},\"Polar\"]",
      "f[r]/r + Derivative[1][f][r]",
    ),
    (
      "Div[{f[r],0,0},{r,t,p},\"Spherical\"]",
      "(2*f[r])/r + Derivative[1][f][r]",
    ),
    (
      "Div[{f[r,t,p],g[r,t,p],h[r,t,p]},{r,t,p},\"Spherical\"]",
      "(Csc[t]*(Cos[t]*g[r, t, p] + f[r, t, p]*Sin[t] + Derivative[0, 0, 1][h][r, t, p]))/r + (f[r, t, p] + Derivative[0, 1, 0][g][r, t, p])/r + Derivative[1, 0, 0][f][r, t, p]",
    ),
    (
      "Div[{f[r,t],g[r,t]},{r,t},\"Polar\"]",
      "(f[r, t] + Derivative[0, 1][g][r, t])/r + Derivative[1, 0][f][r, t]",
    ),
    (
      "Grad[f[r,t],{r,t},\"Polar\"]",
      "{Derivative[1, 0][f][r, t], Derivative[0, 1][f][r, t]/r}",
    ),
    (
      "Grad[f[r,t,p],{r,t,p},\"Spherical\"]",
      "{Derivative[1, 0, 0][f][r, t, p], Derivative[0, 1, 0][f][r, t, p]/r, (Csc[t]*Derivative[0, 0, 1][f][r, t, p])/r}",
    ),
    (
      "Curl[{f[r,t],g[r,t]},{r,t},\"Polar\"]",
      "-((-g[r, t] + Derivative[0, 1][f][r, t])/r) + Derivative[1, 0][g][r, t]",
    ),
    (
      "Curl[{f[r,t,z],g[r,t,z],h[r,t,z]},{r,t,z},\"Cylindrical\"]",
      "{-Derivative[0, 0, 1][g][r, t, z] + Derivative[0, 1, 0][h][r, t, z]/r, Derivative[0, 0, 1][f][r, t, z] - Derivative[1, 0, 0][h][r, t, z], -((-g[r, t, z] + Derivative[0, 1, 0][f][r, t, z])/r) + Derivative[1, 0, 0][g][r, t, z]}",
    ),
    ("FunctionExpand[GammaRegularized[2,1]]", "2/E"),
    (
      "FunctionExpand[GammaRegularized[a,1/b]]",
      "Gamma[a, b^(-1)]/Gamma[a]",
    ),
    (
      "Order[Derivative[0,0,2][f][r,t,z],(Derivative[0, 2, 0][f][r, t, z]/r + Derivative[1, 0, 0][f][r, t, z])/r]",
      "1",
    ),
    (
      "Order[Derivative[0,0,2][f][r,t,z],(Derivative[0, 2, 0][f][r, t, z]/r + Derivative[1, 0, 0][f][r, t, z])]",
      "1",
    ),
    (
      "Derivative[0,0,2][f][r,t,z]+(Derivative[0, 2, 0][f][r, t, z]/r + Derivative[1, 0, 0][f][r, t, z])/r",
      "Derivative[0, 0, 2][f][r, t, z] + (Derivative[0, 2, 0][f][r, t, z]/r + Derivative[1, 0, 0][f][r, t, z])/r",
    ),
    (
      "f[1][x]+(f[2][x]+f[3][x])/r",
      "f[1][x] + (f[2][x] + f[3][x])/r",
    ),
    ("g[1]+(g[2]+g[3])/r", "g[1] + (g[2] + g[3])/r"),
    (
      "g[1][x]+z(g[2][x]+g[3][x])",
      "g[1][x] + z*(g[2][x] + g[3][x])",
    ),
    ("Order[g[1][x],z(g[2][x]+g[3][x])]", "1"),
    ("Order[g[1][x],g[2][x]+g[3][x]]", "1"),
    (
      "h[t]*Derivative[2][g][r]+(h[t]*Derivative[1][g][r] + (g[r]*Derivative[2][h][t])/r)/r",
      "h[t]*Derivative[2][g][r] + (h[t]*Derivative[1][g][r] + (g[r]*Derivative[2][h][t])/r)/r",
    ),
  ]);
}

#[test]
fn messages_for_knapsacks_units_and_quantiles() {
  check_messages(&[
    (
      "DayCount[{2024,1,1},{2024,1,31},{Monday,Friday}]",
      "DayCount::dtype: Unrecognized day type specification {Monday, Friday}.",
    ),
    (
      "JulianDate[{2000,1,1,12},TimeZone->0]",
      "JulianDate::optx: Unknown option TimeZone in JulianDate[{2000, 1, 1, 12}, TimeZone -> 0].",
    ),
    (
      "KnapsackSolve[{1,2},-1]",
      "KnapsackSolve::invtcst: The maximum total cost -1 in the second argument is expected to be a non-negative real number or a quantity of magnitude a non-negative real number.",
    ),
    (
      "KnapsackSolve[{{5,{1,2}},{6,{2,1}}},{6,6}]",
      "KnapsackSolve::invpoct: All payoffs and costs are expected to be non-negative real numbers or quantities of magnitude a non-negative real number.",
    ),
    (
      "KnapsackSolve[{{5,{1,2},1},{6,{2,1},4}},{6,6}]",
      "KnapsackSolve::invpoct: All payoffs and costs are expected to be non-negative real numbers or quantities of magnitude a non-negative real number.",
    ),
    (
      "KnapsackSolve[{{10,2,3},{3,1}},x]",
      "KnapsackSolve::invcons: Argument x at position 2 must be a numeric quantity, a quantity, a list, a list of rules, an association or a quantity array.",
    ),
    (
      "BooleanFunction[x,{a,b}]",
      "BooleanFunction::bspec: BooleanFunction[x, {a, b}] is not a valid BooleanFunction specification.",
    ),
    (
      "BooleanFunction[{True,False,True},{a,b}]",
      "BooleanFunction::bspec: BooleanFunction[{True, False, True}, {a, b}] is not a valid BooleanFunction specification.",
    ),
    (
      "DayCount[{2024,1,1},{2024,1,31},\"foo\"]",
      "DayCount::dtype: Unrecognized day type specification foo.",
    ),
    (
      "DayCount[{2024,1,1},{2024,1,31},x]",
      "DayCount::dtype: Unrecognized day type specification x.",
    ),
    (
      "DayRange[{2024,1,1},{2024,1,20},\"foo\"]",
      "DayRange::dtype: Unrecognized day type specification foo.",
    ),
    (
      "LinearOptimization[x+y,{x>=1,y>=1/3},{Element[x,Integers],y}]",
      "LinearOptimization::lpip: Warning: integer linear programming will use a machine-precision approximation of the inputs.",
    ),
    (
      "LinearOptimization[a x+y,{x>=1,y>=2},{x,y}]",
      "LinearOptimization::linobj: The objective function a x + y is not a numeric-valued linear function of the variables {x, y}.",
    ),
    (
      "LinearOptimization[x+y,{x>=1,y>=2},{x,y},\"Foo\"]",
      "LinearOptimization::bdprop: Foo is not a solution property",
    ),
    (
      "LinearOptimization[x+y,{x>=1,y>=2},{x,y},\"Solution\"]",
      "LinearOptimization::bdprop: Solution is not a solution property",
    ),
    (
      "LinearOptimization[-x,{x>=1},{x},\"PrimalMinimizer\"]",
      "LinearOptimization::ubnd: The problem is unbounded.",
    ),
    (
      "LinearOptimization[x,{},{x}]",
      "LinearOptimization::ubnd: The problem is unbounded.",
    ),
    (
      "LinearOptimization[{1,1},{{{1,2}},{-3}}]",
      "LinearOptimization::ubnd: The problem is unbounded.",
    ),
  ]);
}

#[test]
fn asymptotic_roots_and_integrals() {
  check(&[
    (
      "AsymptoticSolve[e x^2+x-1==0,x,{e,0,1}]",
      "{{x -> 1 - e}, {x -> -e^(-1)}}",
    ),
    (
      "AsymptoticSolve[e x^2+x-1==0,x,{e,0,3}]",
      "{{x -> 1 - e + 2*e^2 - 5*e^3}, {x -> -1 - e^(-1) + e}}",
    ),
    (
      "AsymptoticSolve[e x^2+x-1==0,x,{e,0,4}]",
      "{{x -> 1 - e + 2*e^2 - 5*e^3 + 14*e^4}, {x -> -1 - e^(-1) + e - 2*e^2}}",
    ),
    (
      "AsymptoticSolve[e x^3+x-1==0,x,{e,0,2}]",
      "{{x -> 1 - e + 3*e^2}, {x -> -1/2 + I/Sqrt[e] + ((3*I)/8)*Sqrt[e] + e/2}, {x -> -1/2 - I/Sqrt[e] - ((3*I)/8)*Sqrt[e] + e/2}}",
    ),
    (
      "AsymptoticSolve[e x^3+x-1==0,x,{e,0,3}]",
      "{{x -> 1 - e + 3*e^2 - 12*e^3}, {x -> -1/2 + I/Sqrt[e] + ((3*I)/8)*Sqrt[e] + e/2 - ((105*I)/128)*e^(3/2) - (3*e^2)/2}, {x -> -1/2 - I/Sqrt[e] - ((3*I)/8)*Sqrt[e] + e/2 + ((105*I)/128)*e^(3/2) - (3*e^2)/2}}",
    ),
    (
      "AsymptoticSolve[e^2 x^2+x-1==0,x,{e,0,3}]",
      "{{x -> 1 - e^2}, {x -> -e^(-2)}}",
    ),
    (
      "AsymptoticSolve[x^2==e,x,{e,0,1}]",
      "{{x -> -Sqrt[e]}, {x -> Sqrt[e]}}",
    ),
    (
      "AsymptoticSolve[x^2==e+e^2,x,{e,0,1}]",
      "{{x -> -Sqrt[e]}, {x -> Sqrt[e]}}",
    ),
    (
      "AsymptoticSolve[x^2==e+e^2,x,{e,0,2}]",
      "{{x -> -Sqrt[e] - e^(3/2)/2}, {x -> Sqrt[e] + e^(3/2)/2}}",
    ),
    (
      "AsymptoticSolve[x^2==e+e^2,x->0,{e,0,3}]",
      "{{x -> -Sqrt[e] - e^(3/2)/2 + e^(5/2)/8}, {x -> Sqrt[e] + e^(3/2)/2 - e^(5/2)/8}}",
    ),
    (
      "AsymptoticSolve[x^3==e,x,{e,0,1}]",
      "{{x -> e^(1/3)}, {x -> -((-1)^(1/3)*e^(1/3))}, {x -> (-1)^(2/3)*e^(1/3)}}",
    ),
    (
      "AsymptoticSolve[x^3==e,x->0,{e,0,1}]",
      "{{x -> e^(1/3)}, {x -> -((-1)^(1/3)*e^(1/3))}, {x -> (-1)^(2/3)*e^(1/3)}}",
    ),
    (
      "AsymptoticSolve[x^2-2x+1==e,x,{e,0,2}]",
      "{{x -> 1 - Sqrt[e]}, {x -> 1 + Sqrt[e]}}",
    ),
    (
      "AsymptoticSolve[x^2-2x+1==e,x->1,{e,0,2}]",
      "{{x -> 1 - Sqrt[e]}, {x -> 1 + Sqrt[e]}}",
    ),
    (
      "AsymptoticSolve[(x-1)^2==e x,x,{e,0,2}]",
      "{{x -> 1 - Sqrt[e] + e/2 - e^(3/2)/8}, {x -> 1 + Sqrt[e] + e/2 + e^(3/2)/8}}",
    ),
    (
      "AsymptoticSolve[(x-1)^2 (x-2)==e,x,{e,0,1}]",
      "{{x -> 1 - I*Sqrt[e] - e/2}, {x -> 1 + I*Sqrt[e] - e/2}, {x -> 2 + e}}",
    ),
    (
      "AsymptoticSolve[x^2-3x+2+e==0,x,{e,0,2}]",
      "{{x -> 1 + e + e^2}, {x -> 2 - e - e^2}}",
    ),
    (
      "AsymptoticSolve[x^2-3x+2+e==0,x->1,{e,0,2}]",
      "{{x -> 1 + e + e^2}}",
    ),
    ("AsymptoticSolve[x^2-3x+2+e==0,x->2,e->0]", "{{x -> 2 - e}}"),
    (
      "AsymptoticSolve[x^2-3x+2+e==0,x,e->0]",
      "{{x -> 1 + e}, {x -> 2 - e}}",
    ),
    ("AsymptoticSolve[x^2-3x+2+e==0,x->5,{e,0,2}]", "{}"),
    (
      "AsymptoticSolve[x^2-2==e x,x,{e,0,2}]",
      "{{x -> -Sqrt[2] + e/2 - e^2/(8*Sqrt[2])}, {x -> Sqrt[2] + e/2 + e^2/(8*Sqrt[2])}}",
    ),
    (
      "AsymptoticSolve[Cos[x]==x+e,x->0,{e,1,2}]",
      "{{x -> 1 - (-1 + e)^2/2 - e}}",
    ),
    (
      "AsymptoticSolve[Exp[x]==1+e,x->0,{e,0,4}]",
      "{{x -> e - e^2/2 + e^3/3 - e^4/4}}",
    ),
    (
      "AsymptoticSolve[Exp[x]==1+e+x^2,x->0,{e,0,3}]",
      "{{x -> e + e^2/2 + e^3/3}}",
    ),
    (
      "AsymptoticSolve[Tan[x]==e,x->0,{e,0,5}]",
      "{{x -> e - e^3/3 + e^5/5}}",
    ),
    (
      "AsymptoticSolve[Cos[x]==1-e,x->0,{e,0,2}]",
      "{{x -> -(Sqrt[2]*Sqrt[e]) - e^(3/2)/(6*Sqrt[2])}, {x -> Sqrt[2]*Sqrt[e] + e^(3/2)/(6*Sqrt[2])}}",
    ),
    (
      "AsymptoticSolve[x^2-x-a e==0,x,{e,0,2}]",
      "{{x -> -(a*e) + a^2*e^2}, {x -> 1 + a*e - a^2*e^2}}",
    ),
    (
      "AsymptoticSolve[x^2-a x+e==0,x,{e,0,2}]",
      "{{x -> e/a + e^2/a^3}, {x -> a - e/a - e^2/a^3}}",
    ),
    (
      "AsymptoticSolve[x^2-a^2+e==0,x,{e,0,2}]",
      "{{x -> -a + e/(2*a) + e^2/(8*a^3)}, {x -> a - e/(2*a) - e^2/(8*a^3)}}",
    ),
    (
      "AsymptoticSolve[a x+e x^2==b,x->b/a,{e,0,2}]",
      "{{x -> b/a - (b^2*e)/a^3 + (2*b^3*e^2)/a^5}}",
    ),
    (
      "AsymptoticSolve[x^2-x-1/n==0,x,{n,Infinity,2}]",
      "{{x -> n^(-2) - n^(-1)}, {x -> 1 - n^(-2) + n^(-1)}}",
    ),
    (
      "AsymptoticSolve[x^2-n==0,x,{n,Infinity,2}]",
      "{{x -> -(1/Sqrt[n^(-1)])}, {x -> 1/Sqrt[n^(-1)]}}",
    ),
    (
      "AsymptoticSolve[x^2+y^2==1,y,{x,0,4}]",
      "{{y -> -1 + x^2/2 + x^4/8}, {y -> 1 - x^2/2 - x^4/8}}",
    ),
    (
      "AsymptoticSolve[x^2+y^2==1,y->1,{x,0,4}]",
      "{{y -> 1 - x^2/2 - x^4/8}}",
    ),
    (
      "AsymptoticSolve[x^2+y^2==1,y,{x,1,1}]",
      "{{y -> (-I)*Sqrt[2]*Sqrt[-1 + x]}, {y -> I*Sqrt[2]*Sqrt[-1 + x]}}",
    ),
    (
      "AsymptoticSolve[x^2+y^2==1,y->0,{x,1,2}]",
      "{{y -> (-I)*Sqrt[2]*Sqrt[-1 + x] - ((I/2)*(-1 + x)^(3/2))/Sqrt[2]}, {y -> I*Sqrt[2]*Sqrt[-1 + x] + ((I/2)*(-1 + x)^(3/2))/Sqrt[2]}}",
    ),
    (
      "AsymptoticSolve[y^2==x^3+x^2,y,{x,0,3}]",
      "{{y -> -x - x^2/2 + x^3/8}, {y -> x + x^2/2 - x^3/8}}",
    ),
    (
      "AsymptoticSolve[y^2==x^3+x^2,y->0,{x,0,3}]",
      "{{y -> -x - x^2/2 + x^3/8}, {y -> x + x^2/2 - x^3/8}}",
    ),
    (
      "AsymptoticSolve[y^2==x^3,y->0,{x,0,3}]",
      "{{y -> -x^(3/2)}, {y -> x^(3/2)}}",
    ),
    (
      "AsymptoticSolve[x^3+y^3==3x y,y,{x,0,4}]",
      "{{y -> x^2/3}, {y -> -(Sqrt[3]*Sqrt[x]) - x^2/6 + x^(7/2)/(24*Sqrt[3])}, {y -> Sqrt[3]*Sqrt[x] - x^2/6 - x^(7/2)/(24*Sqrt[3])}}",
    ),
    (
      "AsymptoticSolve[x^3+y^3==3x y,y->0,{x,0,4}]",
      "{{y -> x^2/3}, {y -> -(Sqrt[3]*Sqrt[x]) - x^2/6 + x^(7/2)/(24*Sqrt[3])}, {y -> Sqrt[3]*Sqrt[x] - x^2/6 - x^(7/2)/(24*Sqrt[3])}}",
    ),
    (
      "AsymptoticSolve[x^3+y^3==3x y,y->0,{x,0,5}]",
      "{{y -> x^2/3 + x^5/81}, {y -> -(Sqrt[3]*Sqrt[x]) - x^2/6 + x^(7/2)/(24*Sqrt[3]) - x^5/162}, {y -> Sqrt[3]*Sqrt[x] - x^2/6 - x^(7/2)/(24*Sqrt[3]) - x^5/162}}",
    ),
    (
      "AsymptoticSolve[{x+y==e,x-y==0},{{x,y},{0,0}},{e,0,2}]",
      "{{x -> e/2, y -> e/2}}",
    ),
    (
      "AsymptoticSolve[{x+y^2==1+e,x-y==1},{{x,y},{1,0}},{e,0,3}]",
      "{{x -> 1 + e - e^2 + 2*e^3, y -> e - e^2 + 2*e^3}}",
    ),
    (
      "AsymptoticSolve[{x^2+y==1+e,x-y==1},{{x,y},{1,0}},{e,0,3}]",
      "{{x -> 1 + e/3 - e^2/27 + (2*e^3)/243, y -> e/3 - e^2/27 + (2*e^3)/243}}",
    ),
    (
      "AsymptoticSolve[{Sin[x]+y==e,x-y==e},{{x,y},{0,0}},{e,0,3}]",
      "{{x -> e + e^3/12, y -> e^3/12}}",
    ),
    (
      "AsymptoticSolve[x^5-x+e==0,x,{e,0,3}]",
      "{{x -> -1 - e/4 + (5*e^2)/32 - (5*e^3)/32}, {x -> e}, {x -> -I - e/4 - ((5*I)/32)*e^2 + (5*e^3)/32}, {x -> I - e/4 + ((5*I)/32)*e^2 + (5*e^3)/32}, {x -> 1 - e/4 - (5*e^2)/32 - (5*e^3)/32}}",
    ),
    (
      "AsymptoticSolve[x^4-1==e,x,{e,0,1}]",
      "{{x -> -1 - e/4}, {x -> -I - (I/4)*e}, {x -> I + (I/4)*e}, {x -> 1 + e/4}}",
    ),
    (
      "AsymptoticSolve[x^2==1+e,x,{e,3,2}]",
      "{{x -> -2 + (3 - e)/4 + (-3 + e)^2/64}, {x -> 2 + (-3 + e)/4 - (-3 + e)^2/64}}",
    ),
    (
      "AsymptoticSolve[x^2==1+e,x->2,{e,3,2}]",
      "{{x -> 2 + (-3 + e)/4 - (-3 + e)^2/64}}",
    ),
    (
      "AsymptoticSolve[x^2==1+e,x,{e,0,2},Reals]",
      "{{x -> -1 - e/2 + e^2/8}, {x -> 1 + e/2 - e^2/8}}",
    ),
    (
      "AsymptoticSolve[x^3+x==e,x,{e,0,3},Reals]",
      "{{x -> e - e^3}}",
    ),
    ("AsymptoticSolve[x^2==-1+e,x,{e,0,2},Reals]", "{}"),
    ("AsymptoticSolve[x==1+e,x,{e,0,2}]", "{{x -> 1 + e}}"),
    ("AsymptoticSolve[e x==1,x,{e,0,2}]", "{{x -> e^(-1)}}"),
    (
      "AsymptoticSolve[x==1+e x,x,{e,0,3}]",
      "{{x -> 1 + e + e^2 + e^3}}",
    ),
    (
      "AsymptoticSolve[x+e==1/x,x,{e,0,2}]",
      "{{x -> -1 - e/2 - e^2/8}, {x -> 1 - e/2 + e^2/8}}",
    ),
    (
      "AsymptoticSolve[Sqrt[x]==1+e,x->1,{e,0,2}]",
      "{{x -> 1 + 2*e + e^2}}",
    ),
    (
      "AsymptoticSolve[x^2 - 2 x + 1 - e^2==0,x,{e,0,2}]",
      "{{x -> 1 - e}, {x -> 1 + e}}",
    ),
    (
      "AsymptoticSolve[x Log[x]==e,x->1,{e,0,3}]",
      "{{x -> 1 + e - e^2/2 + (2*e^3)/3}}",
    ),
    (
      "AsymptoticIntegrate[E^(-t^2),{t,x,Infinity},{x,Infinity,3}]",
      "(-1/4*1/x^3 + 1/(2*x))/E^x^2",
    ),
    (
      "AsymptoticIntegrate[E^(-t^2),{t,x,Infinity},{x,Infinity,4}]",
      "(-1/4*1/x^3 + 1/(2*x))/E^x^2",
    ),
    (
      "AsymptoticIntegrate[E^(-t^2),{t,x,Infinity},{x,Infinity,1}]",
      "1/(2*E^x^2*x)",
    ),
    (
      "AsymptoticIntegrate[E^(-t)/t,{t,x,Infinity},{x,Infinity,3}]",
      "(2/x^3 - x^(-2) + x^(-1))/E^x",
    ),
    (
      "AsymptoticIntegrate[Sin[t]/t,{t,0,x},{x,0,5}]",
      "x - x^3/18 + x^5/600",
    ),
    (
      "AsymptoticIntegrate[Exp[-t^2],{t,0,x},{x,0,5}]",
      "x - x^3/3 + x^5/10",
    ),
    (
      "AsymptoticIntegrate[Cos[t^2],{t,0,x},{x,0,5}]",
      "x - x^5/10",
    ),
    (
      "AsymptoticIntegrate[E^(x t),{t,0,1},{x,0,2}]",
      "1 + x/2 + x^2/6",
    ),
    (
      "AsymptoticIntegrate[Sin[x t],{t,0,1},{x,0,4}]",
      "x/2 - x^3/24",
    ),
    (
      "AsymptoticIntegrate[1/(1+x t^2),{t,0,1},{x,0,3}]",
      "1 - x/3 + x^2/5 - x^3/7",
    ),
    (
      "AsymptoticIntegrate[Cos[x t],t,{x,0,4}]",
      "t - (t^3*x^2)/6 + (t^5*x^4)/120",
    ),
    (
      "AsymptoticIntegrate[Exp[x Cos[t]],{t,0,Pi},{x,0,4}]",
      "Pi + (Pi*x^2)/4 + (Pi*x^4)/64",
    ),
    (
      "AsymptoticIntegrate[Sqrt[1-x^2 Sin[t]^2],{t,0,Pi/2},{x,0,4}]",
      "Pi/2 - (Pi*x^2)/8 - (3*Pi*x^4)/128",
    ),
    (
      "AsymptoticIntegrate[Exp[-t^2],t,{t,0,5}]",
      "t - t^3/3 + t^5/10",
    ),
    (
      "AsymptoticIntegrate[Sin[t]/t,t,{t,0,5}]",
      "t - t^3/18 + t^5/600",
    ),
    (
      "AsymptoticIntegrate[Cos[t],t,{t,0,5}]",
      "t - t^3/6 + t^5/120",
    ),
    (
      "AsymptoticIntegrate[E^(-x t) Sin[t],{t,0,Infinity},{x,Infinity,6}]",
      "x^(-6) - x^(-4) + x^(-2)",
    ),
    (
      "AsymptoticIntegrate[E^(-x t)/(1+t^2),{t,0,Infinity},{x,Infinity,5}]",
      "24/x^5 - 2/x^3 + x^(-1)",
    ),
    (
      "AsymptoticIntegrate[E^(-x t)/(1+t),{t,0,Infinity},{x,Infinity,1}]",
      "x^(-1)",
    ),
  ]);
}

#[test]
fn asymptotic_roots_and_integrals_2() {
  check(&[
    (
      "AsymptoticIntegrate[E^(-x t)/Sqrt[1+t],{t,0,Infinity},{x,Infinity,3}]",
      "3/(4*x^3) - 1/(2*x^2) + x^(-1)",
    ),
    (
      "AsymptoticIntegrate[E^(-x t) Sqrt[t],{t,0,Infinity},{x,Infinity,3}]",
      "Sqrt[Pi]/(2*x^(3/2))",
    ),
    (
      "AsymptoticIntegrate[E^(-x t) Log[1+t],{t,0,Infinity},{x,Infinity,3}]",
      "-x^(-3) + x^(-2)",
    ),
    (
      "AsymptoticIntegrate[E^(-x t) Cos[t],{t,0,1},{x,Infinity,3}]",
      "-x^(-3) + x^(-1)",
    ),
    (
      "AsymptoticIntegrate[E^(-x t^2) Cos[t],{t,-Infinity,Infinity},{x,Infinity,2}]",
      "Sqrt[Pi]*Sqrt[x^(-1)]",
    ),
    (
      "AsymptoticIntegrate[E^(-x t^2) Cos[t],{t,-Infinity,Infinity},{x,Infinity,1}]",
      "Sqrt[Pi]*Sqrt[x^(-1)]",
    ),
    (
      "AsymptoticIntegrate[E^(-x t^2)/(1+t),{t,0,Infinity},{x,Infinity,2}]",
      "-1/2*1/x + Sqrt[Pi]/(2*Sqrt[x])",
    ),
    (
      "AsymptoticIntegrate[E^(-x Cosh[t]),{t,0,Infinity},{x,Infinity,2}]",
      "AsymptoticIntegrate[E^(-(x*Cosh[t])), {t, 0, Infinity}, {x, Infinity, 2}]",
    ),
    (
      "AsymptoticIntegrate[E^(-x Cosh[t]),{t,-Infinity,Infinity},{x,Infinity,1}]",
      "(Sqrt[2*Pi]*Sqrt[x^(-1)])/E^x",
    ),
    (
      "AsymptoticIntegrate[E^(x Cos[t]),{t,0,Pi},{x,Infinity,1}]",
      "E^x*Sqrt[Pi/2]*Sqrt[x^(-1)]",
    ),
    (
      "AsymptoticIntegrate[E^(x Cos[t]),{t,-Pi,Pi},{x,Infinity,1}]",
      "E^x*Sqrt[2*Pi]*Sqrt[x^(-1)]",
    ),
    (
      "AsymptoticIntegrate[E^(x Sin[t]),{t,0,Pi},{x,Infinity,1}]",
      "E^x*Sqrt[2*Pi]*Sqrt[x^(-1)]",
    ),
    (
      "AsymptoticIntegrate[E^(-x (t-1)^2),{t,0,2},{x,Infinity,1}]",
      "Sqrt[Pi]*Sqrt[x^(-1)]",
    ),
    (
      "AsymptoticIntegrate[E^(-x (t-1)^2) t^2,{t,0,3},{x,Infinity,2}]",
      "Sqrt[Pi]*Sqrt[x^(-1)]",
    ),
    (
      "AsymptoticIntegrate[E^(x t),{t,0,1},{x,Infinity,1}]",
      "-x^(-1) + E^x/x",
    ),
    (
      "AsymptoticIntegrate[1/(x+t),{t,0,1},{x,Infinity,3}]",
      "1/(3*x^3) - 1/(2*x^2) + x^(-1)",
    ),
    (
      "AsymptoticIntegrate[1/(x+t^2),{t,0,1},{x,Infinity,3}]",
      "1/(5*x^3) - 1/(3*x^2) + x^(-1)",
    ),
    (
      "AsymptoticIntegrate[E^(-t/x),{t,0,1},{x,Infinity,3}]",
      "1 - 1/(24*x^3) + 1/(6*x^2) - 1/(2*x)",
    ),
    (
      "AsymptoticIntegrate[E^(-t/e)/(1+t),{t,0,Infinity},{e,0,3}]",
      "e - e^2 + 2*e^3",
    ),
    (
      "AsymptoticIntegrate[E^(-t)/(1+e t),{t,0,Infinity},{e,0,3}]",
      "1 - e + 2*e^2 - 6*e^3",
    ),
    (
      "AsymptoticIntegrate[E^(-x t)/(1+t),{t,0,Infinity},x->Infinity]",
      "x^(-1)",
    ),
    (
      "AsymptoticIntegrate[E^(-x t^2)/(1+t),{t,-1/2,1},x->Infinity]",
      "Sqrt[Pi]*Sqrt[x^(-1)]",
    ),
    (
      "AsymptoticIntegrate[E^(-x t^4),{t,0,Infinity},{x,Infinity,1}]",
      "Gamma[5/4]/x^(1/4)",
    ),
    (
      "AsymptoticIntegrate[Exp[t],{t,0,x},{x,0,3}]",
      "x + x^2/2 + x^3/6 + x^4/24",
    ),
    (
      "AsymptoticIntegrate[Exp[t^2],{t,0,x},{x,0,6}]",
      "x + x^3/3 + x^5/10 + x^7/42",
    ),
    (
      "AsymptoticIntegrate[1/Sqrt[1+t^4],{t,0,x},{x,0,6}]",
      "x - x^5/10",
    ),
    (
      "AsymptoticIntegrate[1/Sqrt[1+t^4],{t,x,Infinity},{x,Infinity,6}]",
      "-1/10*1/x^5 + x^(-1)",
    ),
    ("KnapsackSolve[{1,2,3},5]", "{5, 0, 0}"),
    ("KnapsackSolve[{{1,2},{3,4}},{10}]", "{1, 2}"),
    ("KnapsackSolve[{3,4,5},10]", "{3, 0, 0}"),
    ("KnapsackSolve[{{60,10},{100,20},{120,30}},50]", "{5, 0, 0}"),
    (
      "KnapsackSolve[{{60,10,1},{100,20,1},{120,30,1}},50]",
      "{0, 1, 1}",
    ),
    (
      "KnapsackSolve[<|\"a\"->{60,10},\"b\"->{100,20}|>,50]",
      "<|\"a\" -> 5, \"b\" -> 0|>",
    ),
    (
      "KnapsackSolve[{{10,5},{40,4},{30,6},{50,3}},10]",
      "{0, 0, 0, 3}",
    ),
    (
      "KnapsackSolve[{{10,5,1},{40,4,1},{30,6,1},{50,3,1}},10]",
      "{0, 1, 0, 1}",
    ),
    ("KnapsackSolve[{2,3},7]", "{3, 0}"),
    ("KnapsackSolve[{1.5,2.5},5]", "{3, 0}"),
    ("FindVertexCover[PathGraph[Range[4]]]", "{2, 4}"),
    ("FindVertexCover[CycleGraph[5]]", "{1, 2, 4}"),
    ("FindVertexCover[CompleteGraph[4]]", "{1, 2, 3}"),
    ("FindVertexCover[StarGraph[5]]", "{1}"),
    ("FindVertexCover[{1<->2,2<->3}]", "{2}"),
    ("FindVertexCover[Graph[{1->2,2->3,3->4,4->5}]]", "{2, 4}"),
    ("FindVertexCover[PetersenGraph[]]", "{1, 2, 3, 7, 9, 10}"),
    ("FindVertexCover[Graph[{},{}]]", "{}"),
    (
      "LinearOptimization[x+y,{x>=1,y>=2},{x,y}]",
      "{x -> 1, y -> 2}",
    ),
    (
      "LinearOptimization[x+y,{x+2y>=3,x>=0,y>=0},{x,y}]",
      "{x -> 0, y -> 3/2}",
    ),
    (
      "LinearOptimization[2x+3y,{x+y>=4,x+3y>=6,x>=0,y>=0},{x,y}]",
      "{x -> 3, y -> 1}",
    ),
    (
      "LinearOptimization[2x+3y,{x+y>=4,x>=0,y>=0},{x,y},\"PrimalMinimumValue\"]",
      "8",
    ),
    (
      "LinearOptimization[2x+3y,{x+y>=4,x>=0,y>=0},{x,y},{\"PrimalMinimumValue\",\"PrimalMinimizer\"}]",
      "{8, {4, 0}}",
    ),
    (
      "LinearOptimization[x,{x>=3/2},{Element[x,Integers]}]",
      "{x -> 2}",
    ),
    (
      "LinearOptimization[{1,1},{{{1,0},{0,1}},{-1,-2}}]",
      "{1, 2}",
    ),
    (
      "LinearOptimization[{2,3},{{{1,1},{1,0},{0,1}},{-4,0,0}}]",
      "{4, 0}",
    ),
    (
      "LinearOptimization[x+y,{x>=1.5,y>=2},{x,y}]",
      "{x -> 1.5, y -> 2.}",
    ),
    (
      "LinearOptimization[x+y,x>=1&&y>=2,{x,y}]",
      "{x -> 1, y -> 2}",
    ),
    (
      "BooleanFunction[30,{a,b,c}]",
      "(a &&  !b &&  !c) || ( !a && b) || ( !a && c)",
    ),
    ("BooleanFunction[8,{a,b}]", "a && b"),
    ("BooleanFunction[6,{a,b}]", "(a &&  !b) || ( !a && b)"),
    (
      "BooleanFunction[7,2]",
      "BooleanFunction[\"BDD\" -> {-2, 0, 2, -1, 1, 1, -1}]",
    ),
    (
      "BooleanFunction[30,3]",
      "BooleanFunction[\"BDD\" -> {-3, 0, 2, -2, 1, 1, 3, 2, 1, -1}]",
    ),
    ("BooleanFunction[30,3][True,False,True]", "False"),
    (
      "BooleanFunction[{True,False,False,True},{a,b}]",
      "(a && b) || ( !a &&  !b)",
    ),
    (
      "BooleanFunction[{{True,False}->True,{False,_}->False},{a,b}]",
      "a",
    ),
    (
      "BooleanFunction[30,{a,b,c},\"CNF\"]",
      "( !a ||  !b) && ( !a ||  !c) && (a || b || c)",
    ),
    (
      "BooleanFunction[30,{a,b,c},\"DNF\"]",
      "(a &&  !b &&  !c) || ( !a && b) || ( !a && c)",
    ),
    ("BooleanFunction[0,{a,b}]", "False"),
    ("BooleanFunction[15,{a,b}]", "True"),
    (
      "BooleanFunction[232,{a,b,c}]",
      "(a && b) || (a && c) || (b && c)",
    ),
    ("BooleanFunction[1,{a}]", " !a"),
    ("BooleanFunction[2,{a}]", "a"),
    (
      "BooleanFunction[{1,0,0,1},{a,b}]",
      "(a && b) || ( !a &&  !b)",
    ),
    (
      "AsymptoticSolve[x^2+e x-1==0,x,{e,0,2}]",
      "{{x -> -1 - e/2 - e^2/8}, {x -> 1 - e/2 + e^2/8}}",
    ),
    (
      "AsymptoticSolve[x^2+e x-1==0,x->1,{e,0,2}]",
      "{{x -> 1 - e/2 + e^2/8}}",
    ),
    (
      "AsymptoticSolve[x^3+x==e,x,{e,0,3}]",
      "{{x -> e - e^3}, {x -> -I - e/2 - ((3*I)/8)*e^2 + e^3/2}, {x -> I - e/2 + ((3*I)/8)*e^2 + e^3/2}}",
    ),
    (
      "AsymptoticSolve[x^3+x==e,x->0,{e,0,5}]",
      "{{x -> e - e^3 + 3*e^5}}",
    ),
    (
      "AsymptoticSolve[e x^2+x-1==0,x,{e,0,2}]",
      "{{x -> 1 - e + 2*e^2}, {x -> -1 - e^(-1)}}",
    ),
    (
      "AsymptoticSolve[x^2==e,x,{e,0,2}]",
      "{{x -> -Sqrt[e]}, {x -> Sqrt[e]}}",
    ),
    (
      "AsymptoticSolve[x^2==1+e,x,{e,0,3}]",
      "{{x -> -1 - e/2 + e^2/8 - e^3/16}, {x -> 1 + e/2 - e^2/8 + e^3/16}}",
    ),
    ("AsymptoticSolve[y^2==1+x,y->1,x->0]", "{{y -> 1 + x/2}}"),
    (
      "AsymptoticSolve[y^2==1+x,y->1,{x,0,2}]",
      "{{y -> 1 + x/2 - x^2/8}}",
    ),
  ]);
}

#[test]
fn asymptotic_roots_and_integrals_3() {
  check(&[
    (
      "AsymptoticSolve[y E^y==x,y->0,{x,0,3}]",
      "{{y -> x - x^2 + (3*x^3)/2}}",
    ),
    (
      "AsymptoticSolve[Sin[y]==x,y->0,{x,0,5}]",
      "{{y -> x + x^3/6 + (3*x^5)/40}}",
    ),
    (
      "AsymptoticSolve[{x^2+y==e,x-y==0},{{x,y},{0,0}},{e,0,2}]",
      "{{x -> e - e^2, y -> e - e^2}}",
    ),
    (
      "AsymptoticSolve[y^3-x y+x^2==0,y,{x,0,2}]",
      "{{y -> x + x^2}, {y -> -Sqrt[x] - x/2 + (3*x^(3/2))/8 - x^2/2}, {y -> Sqrt[x] - x/2 - (3*x^(3/2))/8 - x^2/2}}",
    ),
    (
      "AsymptoticIntegrate[E^(-t^2),{t,x,Infinity},{x,Infinity,2}]",
      "1/(2*E^x^2*x)",
    ),
    (
      "AsymptoticIntegrate[Sin[t]/t,{t,0,x},{x,0,3}]",
      "x - x^3/18",
    ),
    (
      "AsymptoticIntegrate[E^(x t),t,{x,0,2}]",
      "t + (t^2*x)/2 + (t^3*x^2)/6",
    ),
    (
      "AsymptoticIntegrate[1/(1+x t),{t,0,1},{x,0,3}]",
      "1 - x/2 + x^2/3 - x^3/4",
    ),
    (
      "AsymptoticIntegrate[E^(-x t)/(1+t),{t,0,Infinity},{x,Infinity,3}]",
      "2/x^3 - x^(-2) + x^(-1)",
    ),
    (
      "AsymptoticIntegrate[E^(-x t^2),{t,-1,1},{x,Infinity,1}]",
      "Sqrt[Pi]*Sqrt[x^(-1)]",
    ),
    (
      "AsymptoticIntegrate[E^(-x Cosh[t]),{t,0,Infinity},{x,Infinity,1}]",
      "(Sqrt[Pi/2]*Sqrt[x^(-1)])/E^x",
    ),
    (
      "AsymptoticIntegrate[Cos[x t],{t,0,1},{x,0,4}]",
      "1 - x^2/6 + x^4/120",
    ),
    (
      "AsymptoticIntegrate[Sqrt[1+x t],{t,0,1},{x,0,2}]",
      "1 + x/4 - x^2/24",
    ),
    (
      "Solve[Sinh[t]==0&&-Infinity<=t<=Infinity,t,Reals]",
      "{{t -> 0}}",
    ),
    (
      "Solve[t^2==1&&-Infinity<t<Infinity,t]",
      "{{t -> -1}, {t -> 1}}",
    ),
    ("Solve[t^2==1&&t<Infinity,t,Reals]", "{{t -> -1}, {t -> 1}}"),
    (
      "Reduce[t^2==1&&-Infinity<t<Infinity,t]",
      "t == -1 || t == 1",
    ),
    (
      "AsymptoticSolve[x^2-3 x+e x^3==0,x,{e,0,2}]",
      "{{x -> 0}, {x -> 3 - 9*e + 54*e^2}, {x -> -3 - e^(-1)}}",
    ),
    (
      "AsymptoticSolve[x^4-e x^2+e^3==0,x,{e,0,2}]",
      "{{x -> -e - e^2/2}, {x -> e + e^2/2}, {x -> -Sqrt[e] + e^(3/2)/2}, {x -> Sqrt[e] - e^(3/2)/2}}",
    ),
    (
      "AsymptoticSolve[(x-1)^3==e,x,{e,0,1}]",
      "{{x -> 1 + e^(1/3)}, {x -> 1 - (-1)^(1/3)*e^(1/3)}, {x -> 1 + (-1)^(2/3)*e^(1/3)}}",
    ),
    (
      "AsymptoticSolve[x^2==e^2,x,{e,0,3}]",
      "{{x -> -e}, {x -> e}}",
    ),
    (
      "AsymptoticSolve[x^2-2 a x+a^2==e,x,{e,0,1}]",
      "{{x -> a - Sqrt[e]}, {x -> a + Sqrt[e]}}",
    ),
    (
      "AsymptoticSolve[Log[x]==e,x->1,{e,0,3}]",
      "{{x -> 1 + e + e^2/2 + e^3/6}}",
    ),
    (
      "AsymptoticSolve[x Sin[x]==e,x->0,{e,0,2}]",
      "{{x -> -Sqrt[e] - e^(3/2)/12}, {x -> Sqrt[e] + e^(3/2)/12}}",
    ),
    (
      "AsymptoticSolve[x+E^x==1+e,x->0,{e,0,3}]",
      "{{x -> e/2 - e^2/16 + e^3/192}}",
    ),
    ("AsymptoticSolve[2x==3e,x,e->0]", "{{x -> (3*e)/2}}"),
    (
      "AsymptoticIntegrate[E^(-x t) (1+t)^a,{t,0,Infinity},{x,Infinity,3}]",
      "((-1 + a)*a)/x^3 + a/x^2 + x^(-1)",
    ),
    (
      "AsymptoticIntegrate[E^(-x t) ArcTan[t],{t,0,Infinity},{x,Infinity,4}]",
      "-2/x^4 + x^(-2)",
    ),
    (
      "AsymptoticIntegrate[E^(-x t) t^(-1/3),{t,0,Infinity},{x,Infinity,2}]",
      "Gamma[2/3]/x^(2/3)",
    ),
    (
      "AsymptoticIntegrate[E^(-x (t^2+1)),{t,0,Infinity},{x,Infinity,1}]",
      "(Sqrt[Pi]*Sqrt[x^(-1)])/(2*E^x)",
    ),
    (
      "AsymptoticIntegrate[Sin[t^2],{t,0,x},{x,0,8}]",
      "x^3/3 - x^7/42",
    ),
    (
      "AsymptoticIntegrate[Log[1+t]/t,{t,0,x},{x,0,4}]",
      "x - x^2/4 + x^3/9 - x^4/16 + x^5/25",
    ),
    (
      "AsymptoticIntegrate[Sqrt[t] Cos[t],{t,0,x},{x,0,4}]",
      "(2*x^(3/2))/3 - x^(7/2)/7",
    ),
    (
      "AsymptoticIntegrate[E^(-t) t^3,{t,x,Infinity},{x,Infinity,2}]",
      "(6 + 6*x + 3*x^2 + x^3)/E^x",
    ),
    (
      "AsymptoticIntegrate[1/(1+t^2),{t,x,Infinity},{x,Infinity,5}]",
      "-1/3*1/x^3 + x^(-1)",
    ),
    (
      "AsymptoticIntegrate[1/(1+t^3),{t,x,Infinity},{x,Infinity,5}]",
      "1/(2*x^2)",
    ),
    ("StringPadLeft[\"abc\",6,\"xy\"]", "\"xyxabc\""),
    (
      "StringRiffle[{{1,2},{3,4}},\"\\n\",\"\\t\"]",
      "\"1\\t2\\n3\\t4\"",
    ),
    (
      "StringTemplate[\"`a` and `b`\"][<|\"a\"->1,\"b\"->2|>]",
      "\"1 and 2\"",
    ),
    (
      "TextWords[\"Hello, world. It's fine.\"]",
      "{\"Hello\", \"world\", \"It's\", \"fine\"}",
    ),
    (
      "StringPartition[\"abcdefg\",3,1]",
      "{\"abc\", \"bcd\", \"cde\", \"def\", \"efg\"}",
    ),
    ("StringRotateLeft[\"abcdef\",2]", "\"cdefab\""),
    ("StringReverse[{\"abc\",\"de\"}]", "{\"cba\", \"ed\"}"),
    (
      "Counts[Characters[\"mississippi\"]]",
      "<|\"m\" -> 1, \"i\" -> 4, \"s\" -> 4, \"p\" -> 2|>",
    ),
    (
      "CharacterCounts[\"banana\"]",
      "<|\"a\" -> 3, \"n\" -> 2, \"b\" -> 1|>",
    ),
    (
      "LetterCounts[\"Hello World\"]",
      "<|\"l\" -> 3, \"o\" -> 2, \"d\" -> 1, \"r\" -> 1, \"W\" -> 1, \"e\" -> 1, \"H\" -> 1|>",
    ),
    (
      "WordCounts[\"the cat and the dog\"]",
      "<|\"the\" -> 2, \"dog\" -> 1, \"and\" -> 1, \"cat\" -> 1|>",
    ),
    ("DigitCount[1023,2]", "{10, 0}"),
    ("IntegerName[1234567]", "\"1 million 234 thousand 567\""),
    ("IntegerName[21,\"Ordinal\"]", "\"twenty-first\""),
    ("RomanNumeral[{1994,2024}]", "{\"MCMXCIV\", \"MMXXIV\"}"),
    ("FromRomanNumeral[\"MCMXCIV\"]", "1994"),
    (
      "NumberExpand[123.45]",
      "{100, 20, 3, 2/5, 1/20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.}",
    ),
    ("RealDigits[1/7]", "{{{1, 4, 2, 8, 5, 7}}, 0}"),
    ("RealDigits[Pi,10,5]", "{{3, 1, 4, 1, 5}, 1}"),
    ("MixedFractionParts[17/5]", "{3, 2/5}"),
    ("Rationalize[0.333,0.01]", "1/3"),
    ("ContinuedFraction[Sqrt[7]]", "{2, {1, 1, 1, 4}}"),
    ("FromContinuedFraction[{2,{1,1,1,4}}]", "Sqrt[7]"),
    ("Convergents[Pi,4]", "{3, 22/7, 333/106, 355/113}"),
    ("EulerPhi[Range[10]]", "{1, 1, 2, 2, 4, 2, 6, 4, 6, 4}"),
    ("DivisorSum[12,#^2&]", "210"),
    ("MoebiusMu[Range[10]]", "{1, -1, -1, 0, -1, 1, -1, 0, 0, 1}"),
    ("PrimeNu[360]", "3"),
    ("PrimeOmega[360]", "6"),
    ("LiouvilleLambda[Range[8]]", "{1, -1, -1, 1, -1, 1, -1, -1}"),
    ("JacobiSymbol[2,15]", "1"),
    ("PrimitiveRoot[23]", "5"),
    ("PrimitiveRootList[13]", "{2, 6, 7, 11}"),
    ("MultiplicativeOrder[3,17]", "16"),
    ("PowerModList[3,1/2,11]", "{5, 6}"),
    ("ChineseRemainder[{2,3,2},{3,5,7}]", "23"),
    (
      "IntegerPartitions[6,3]",
      "{{6}, {5, 1}, {4, 2}, {4, 1, 1}, {3, 3}, {3, 2, 1}, {2, 2, 2}}",
    ),
    ("PartitionsQ[10]", "10"),
    ("FrobeniusNumber[{6,9,20}]", "43"),
    ("FrobeniusSolve[{3,5},17]", "{{4, 1}}"),
    ("SquaresR[2,25]", "12"),
    ("PowersRepresentations[50,2,2]", "{{1, 7}, {5, 5}}"),
    ("Permanent[{{1,2},{3,4}}]", "10"),
    ("MatrixRank[{{1,2},{2,4}}]", "1"),
  ]);
}

#[test]
fn asymptotic_roots_and_integrals_4() {
  check(&[
    ("NullSpace[{{1,2,3},{4,5,6},{7,8,9}}]", "{{1, -2, 1}}"),
    ("Eigensystem[{{2,1},{1,2}}]", "{{3, 1}, {{1, 1}, {-1, 1}}}"),
    (
      "JordanDecomposition[{{1,1},{0,1}}]",
      "{{{1, 0}, {0, 1}}, {{1, 1}, {0, 1}}}",
    ),
    (
      "MatrixExp[{{0,1},{-1,0}}t]",
      "{{Cos[t], Sin[t]}, {-Sin[t], Cos[t]}}",
    ),
    ("MatrixLog[{{1,1},{0,1}}]", "{{0, 1}, {0, 0}}"),
    (
      "CharacteristicPolynomial[{{a,b},{c,d}},x]",
      "-(b*c) + a*d - a*x - d*x + x^2",
    ),
    (
      "LUDecomposition[{{1,2},{3,4}}]",
      "{LowerTriangularMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 0}, {3, 1}}]], UpperTriangularMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 2}, {0, -2}}]], PermutationMatrix[StructuredArray`StructuredData[{2, 2}, {Cycles[{}], Infinity}]], 0}",
    ),
    (
      "QRDecomposition[{{1,2},{3,4}}]",
      "{{{1/Sqrt[10], 3/Sqrt[10]}, {3/Sqrt[10], -(1/Sqrt[10])}}, {{Sqrt[10], 7*Sqrt[2/5]}, {0, Sqrt[2/5]}}}",
    ),
    (
      "CholeskyDecomposition[{{2,1},{1,2}}]",
      "{{Sqrt[2], 1/Sqrt[2]}, {0, Sqrt[3/2]}}",
    ),
    (
      "HermiteDecomposition[{{2,3},{4,5}}]",
      "{{{-5, 3}, {2, -1}}, {{2, 0}, {0, 1}}}",
    ),
    (
      "Orthogonalize[{{1,1},{1,0}}]",
      "{{1/Sqrt[2], 1/Sqrt[2]}, {1/Sqrt[2], -(1/Sqrt[2])}}",
    ),
    ("Projection[{1,2,3},{1,1,1}]", "{2, 2, 2}"),
    ("KroneckerProduct[{{1,2}},{{3},{4}}]", "{{3, 6}, {4, 8}}"),
    ("Tr[Array[a,{3,3}]]", "a[1, 1] + a[2, 2] + a[3, 3]"),
    (
      "Minors[{{1,2,3},{4,5,6},{7,8,9}}]",
      "{{-3, -6, -3}, {-6, -12, -6}, {-3, -6, -3}}",
    ),
    ("Adjugate[{{a,b},{c,d}}]", "{{d, -b}, {-c, a}}"),
    (
      "ArrayFlatten[{{{{1}},{{2}}},{{{3}},{{4}}}}]",
      "{{1, 2}, {3, 4}}",
    ),
    (
      "TensorContract[Array[a,{2,2,2}],{{1,3}}]",
      "{a[1, 1, 1] + a[2, 1, 2], a[1, 2, 1] + a[2, 2, 2]}",
    ),
    (
      "LeviCivitaTensor[3]//Normal",
      "{{{0, 0, 0}, {0, 0, 1}, {0, -1, 0}}, {{0, 0, -1}, {0, 0, 0}, {1, 0, 0}}, {{0, 1, 0}, {-1, 0, 0}, {0, 0, 0}}}",
    ),
    ("Signature[{3,1,2}]", "1"),
    (
      "PermutationCycles[{2,3,1,5,4}]",
      "Cycles[{{1, 2, 3}, {4, 5}}]",
    ),
    ("PermutationOrder[Cycles[{{1,2},{3,4,5}}]]", "6"),
    ("GroupOrder[SymmetricGroup[5]]", "120"),
    (
      "GroupElements[CyclicGroup[4]]",
      "{Cycles[{}], Cycles[{{1, 2, 3, 4}}], Cycles[{{1, 3}, {2, 4}}], Cycles[{{1, 4, 3, 2}}]}",
    ),
    (
      "PermutationProduct[Cycles[{{1,2}}],Cycles[{{2,3}}]]",
      "Cycles[{{1, 3, 2}}]",
    ),
    ("Tally[{a,b,a,c,b,a}]", "{{a, 3}, {b, 2}, {c, 1}}"),
    ("SplitBy[{1,3,2,4,5},OddQ]", "{{1, 3}, {2, 4}, {5}}"),
    (
      "GatherBy[Range[10],Mod[#,3]&]",
      "{{1, 4, 7, 10}, {2, 5, 8}, {3, 6, 9}}",
    ),
    (
      "SequenceCases[{1,2,3,4,5},{x_,y_}/;y>x]",
      "{{1, 2}, {3, 4}}",
    ),
    ("SequencePosition[{a,b,a,b},{a,b}]", "{{1, 2}, {3, 4}}"),
    ("SequenceSplit[{1,2,0,3,4},{0}]", "{{1, 2}, {3, 4}}"),
    ("LongestCommonSequence[\"abcde\",\"ace\"]", "\"ace\""),
    ("LongestCommonSubsequence[\"abcde\",\"bcd\"]", "\"bcd\""),
    ("EditDistance[\"kitten\",\"sitting\"]", "3"),
    (
      "SequenceAlignment[\"abcde\",\"abxde\"]",
      "{\"ab\", {\"c\", \"x\"}, \"de\"}",
    ),
    ("DamerauLevenshteinDistance[\"ab\",\"ba\"]", "1"),
    (
      "Subsequences[{1,2,3}]",
      "{{}, {1}, {2}, {3}, {1, 2}, {2, 3}, {1, 2, 3}}",
    ),
    ("TakeLargestBy[{-5,3,4},Abs,2]", "{-5, 4}"),
    ("MinimalBy[{-3,2,-1},Abs]", "{-1}"),
    ("PositionLargest[{3,1,4,1,5}]", "{5}"),
    ("FoldPairList[{#1+#2,#1 #2}&,1,{1,2,3}]", "{2, 3, 5}"),
    ("FoldWhileList[Plus,0,{1,2,3,4},#<5&]", "{0, 1, 3, 6}"),
    ("NestWhileList[#/2&,16,EvenQ]", "{16, 8, 4, 2, 1}"),
    ("FixedPointList[Floor[#/2]&,10]", "{10, 5, 2, 1, 0, 0}"),
    ("TakeDrop[Range[6],2]", "{{1, 2}, {3, 4, 5, 6}}"),
    ("BlockMap[Total,Range[6],2]", "{3, 7, 11}"),
    ("ArrayReduce[Total,{{1,2},{3,4}},1]", "{4, 6}"),
    (
      "GroupBy[{{a,1},{b,2},{a,3}},First->Last]",
      "<|a -> {1, 3}, b -> {2}|>",
    ),
    ("KeySortBy[<|b->1,a->2|>,ToString]", "<|a -> 2, b -> 1|>"),
    ("AssociationMap[#^2&,{1,2}]", "<|1 -> 1, 2 -> 4|>"),
    ("PositionIndex[{a,b,a}]", "<|a -> {1, 3}, b -> {2}|>"),
    ("Query[All,\"x\"][{<|\"x\"->1|>,<|\"x\"->2|>}]", "{1, 2}"),
    (
      "NumberExpand[1.5]",
      "{1, 1/2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.}",
    ),
    (
      "NumberExpand[0.125]",
      "{0, 1/10, 1/50, 1/200, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.}",
    ),
    ("NumberExpand[12345]", "{10000, 2000, 300, 40, 5}"),
    (
      "NumberExpand[-12.5]",
      "{-10, -2, -1/2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.}",
    ),
    (
      "NumberExpand[1234,2]",
      "{1024, 0, 0, 128, 64, 0, 16, 0, 0, 2, 0}",
    ),
    (
      "JoinAcross[{<|\"a\"->1,\"b\"->2|>},{<|\"k\"->1,\"c\"->3|>},\"a\"->\"k\"]",
      "{<|\"a\" -> 1, \"b\" -> 2, \"k\" -> 1, \"c\" -> 3|>}",
    ),
    (
      "JoinAcross[{<|1->1,b->2|>},{<|1->1,c->3|>},1]",
      "{<|1 -> 1, b -> 2, c -> 3|>}",
    ),
    (
      "Integrate[x^2 Exp[-a x],{x,0,Infinity},Assumptions->a>0]",
      "2/a^3",
    ),
    (
      "Integrate[Sin[x]^4,x]",
      "(3*x)/8 - Sin[2*x]/4 + Sin[4*x]/32",
    ),
    (
      "Integrate[1/(a+b Cos[x]),x]",
      "(-2*ArcTanh[((a - b)*Tan[x/2])/Sqrt[-a^2 + b^2]])/Sqrt[-a^2 + b^2]",
    ),
    (
      "Integrate[Sqrt[a^2-x^2],x]",
      "(x*Sqrt[a^2 - x^2])/2 + (a^2*ArcTan[x/Sqrt[a^2 - x^2]])/2",
    ),
    ("Integrate[x ArcTan[x],x]", "(-x + (1 + x^2)*ArcTan[x])/2"),
    ("Integrate[Log[x]/x^2,x]", "(-1 - Log[x])/x"),
    ("Integrate[1/(x Sqrt[x^2-1]),x]", "ArcTan[Sqrt[-1 + x^2]]"),
    ("Integrate[Tan[x]^3,x]", "Log[Cos[x]] + Sec[x]^2/2"),
    (
      "Integrate[E^(2x) Sin[3x],x]",
      "(E^(2*x)*(-3*Cos[3*x] + 2*Sin[3*x]))/13",
    ),
    (
      "Integrate[x/(x^2+2x+5),x]",
      "-1/2*ArcTan[(1 + x)/2] + Log[5 + 2*x + x^2]/2",
    ),
    ("Integrate[(x+1)/(x^3-x),x]", "Log[1 - x] - Log[x]"),
    ("Limit[(1+1/n)^n,n->Infinity]", "E"),
    ("Limit[(Sin[x]-x)/x^3,x->0]", "-1/6"),
    ("Limit[x Log[x],x->0]", "0"),
    ("Limit[(a^x-1)/x,x->0]", "Log[a]"),
    ("Limit[Gamma[x] x,x->0]", "1"),
    ("Limit[(x^x-1)/(x Log[x]),x->0]", "1"),
    (
      "Series[Tan[x],{x,Pi/2,2}]",
      "SeriesData[x, Pi/2, {-1, 0, 1/3}, -1, 3, 1]",
    ),
    (
      "Series[x/(E^x-1),{x,0,6}]",
      "SeriesData[x, 0, {1, -1/2, 1/12, 0, -1/720, 0, 1/30240}, 0, 7, 1]",
    ),
    (
      "Series[Sqrt[1+x+x^2],{x,0,3}]",
      "SeriesData[x, 0, {1, 1/2, 3/8, -3/16}, 0, 4, 1]",
    ),
    (
      "Series[Gamma[x],{x,0,1}]",
      "SeriesData[x, 0, {1, -EulerGamma, (6*EulerGamma^2 + Pi^2)/12}, -1, 2, 1]",
    ),
  ]);
}

#[test]
fn asymptotic_roots_and_integrals_5() {
  check(&[
    (
      "Series[Log[Sin[x]],{x,0,4}]",
      "SeriesData[x, 0, {Log[x], 0, -1/6, 0, -1/180}, 0, 5, 1]",
    ),
    (
      "Sum[1/(k(k+2)),{k,1,n}]",
      "3/4 - (3 + 2*n)/(2*(1 + n)*(2 + n))",
    ),
    ("Sum[k^3,{k,1,n}]", "(n^2*(1 + n)^2)/4"),
    ("Sum[Binomial[n,k]^2,{k,0,n}]", "Binomial[2*n, n]"),
    ("Sum[(-1)^k/(2k+1),{k,0,Infinity}]", "Pi/4"),
    ("Product[1-1/k^2,{k,2,Infinity}]", "1/2"),
    ("Product[k,{k,1,n}]", "n!"),
    (
      "Solve[x^4-5x^2+4==0,x]",
      "{{x -> -2}, {x -> -1}, {x -> 1}, {x -> 2}}",
    ),
    ("Solve[Sqrt[x+3]==x-3,x]", "{{x -> 6}}"),
    (
      "Solve[{x^2+y^2==25,x+y==7},{x,y}]",
      "{{x -> 3, y -> 4}, {x -> 4, y -> 3}}",
    ),
    (
      "Solve[a x^2+b x+c==0,x]",
      "{{x -> (-b - Sqrt[b^2 - 4*a*c])/(2*a)}, {x -> (-b + Sqrt[b^2 - 4*a*c])/(2*a)}}",
    ),
    (
      "Solve[2^x==8,x]",
      "{{x -> ConditionalExpression[((2*I)*Pi*C[1])/Log[2] + Log[8]/Log[2], Element[C[1], Integers]]}}",
    ),
    ("Solve[Log[x]+Log[x-1]==Log[6],x]", "{{x -> 3}}"),
    ("Solve[Abs[2x-1]==5,x,Reals]", "{{x -> -2}, {x -> 3}}"),
    ("Reduce[x^2-5x+6<0,x]", "Inequality[2, Less, x, Less, 3]"),
    (
      "Reduce[Abs[x-2]<3,x,Reals]",
      "Inequality[-1, Less, x, Less, 5]",
    ),
    (
      "Reduce[a x==b,x]",
      "(b == 0 && a == 0) || (a != 0 && x == b/a)",
    ),
    (
      "FindInstance[x^2+y^2==25&&x>0&&y>0,{x,y},Integers]",
      "{{x -> 3, y -> 4}}",
    ),
    ("Minimize[x^2+2x+3,x]", "{2, {x -> -1}}"),
    (
      "Minimize[{x+y,x^2+y^2<=1},{x,y}]",
      "{-Sqrt[2], {x -> -(1/Sqrt[2]), y -> -(1/Sqrt[2])}}",
    ),
    ("Maximize[{x y,x+y==10},{x,y}]", "{25, {x -> 5, y -> 5}}"),
    ("ArgMin[(x-3)^2,x]", "3"),
    (
      "NMinimize[(x-1)^2+(y-2)^2,{x,y}]",
      "{0., {x -> 1., y -> 2.}}",
    ),
    ("FindRoot[Cos[x]==x,{x,1}]", "{x -> 0.7390851332151607}"),
    ("DSolve[y'[x]==y[x],y[x],x]", "{{y[x] -> E^x*C[1]}}"),
    (
      "DSolve[{y''[x]+y[x]==0,y[0]==1,y'[0]==0},y[x],x]",
      "{{y[x] -> Cos[x]}}",
    ),
    (
      "DSolve[y'[x]+y[x]==Sin[x],y[x],x]",
      "{{y[x] -> C[1]/E^x + (-Cos[x] + Sin[x])/2}}",
    ),
    (
      "DSolve[x y'[x]==y[x]+x^2,y[x],x]",
      "{{y[x] -> x^2 + x*C[1]}}",
    ),
    (
      "DSolve[y''[x]+2y'[x]+5y[x]==0,y[x],x]",
      "{{y[x] -> (C[2]*Cos[2*x])/E^x + (C[1]*Sin[2*x])/E^x}}",
    ),
    (
      "RSolve[{a[n+1]==2a[n]+1,a[0]==0},a[n],n]",
      "{{a[n] -> -1 + 2^n}}",
    ),
    (
      "RSolve[a[n+2]==a[n+1]+a[n],a[n],n]",
      "{{a[n] -> C[1]*Fibonacci[n] + C[2]*LucasL[n]}}",
    ),
    ("LaplaceTransform[t^2 Exp[-3t],t,s]", "2/(3 + s)^3"),
    ("FourierTransform[Exp[-t^2],t,w]", "1/(Sqrt[2]*E^(w^2/4))"),
    ("ZTransform[n 2^n,n,z]", "(2*z)/(-2 + z)^2"),
    ("Simplify[Sin[x]^2+Cos[x]^2]", "1"),
    ("FullSimplify[Gamma[n+1]/Gamma[n]]", "n"),
    ("TrigExpand[Sin[a+b]]", "Cos[b]*Sin[a] + Cos[a]*Sin[b]"),
    ("TrigReduce[Sin[x]^3]", "(3*Sin[x] - Sin[3*x])/4"),
    (
      "TrigFactor[Sin[x]+Sin[y]]",
      "2*Cos[x/2 - y/2]*Sin[x/2 + y/2]",
    ),
    (
      "Factor[x^6-1]",
      "(-1 + x)*(1 + x)*(1 - x + x^2)*(1 + x + x^2)",
    ),
    ("Factor[x^4+4]", "(2 - 2*x + x^2)*(2 + 2*x + x^2)"),
    (
      "Expand[(a+b+c)^3]",
      "a^3 + 3*a^2*b + 3*a*b^2 + b^3 + 3*a^2*c + 6*a*b*c + 3*b^2*c + 3*a*c^2 + 3*b*c^2 + c^3",
    ),
    ("Apart[1/(x^2 (x+1))]", "x^(-2) - x^(-1) + (1 + x)^(-1)"),
    ("Together[1/x+1/(x+1)]", "(1 + 2*x)/(x*(1 + x))"),
    ("Cancel[(x^3-1)/(x-1)]", "1 + x + x^2"),
    (
      "Collect[(x+a)^2+(x+b)^2,x]",
      "a^2 + b^2 + (2*a + 2*b)*x + 2*x^2",
    ),
    (
      "PolynomialQuotientRemainder[x^4+1,x^2+1,x]",
      "{-1 + x^2, 2}",
    ),
    ("PolynomialGCD[x^4-1,x^6-1]", "-1 + x^2"),
    ("Resultant[x^2+a,x^3+b,x]", "a^3 + b^2"),
    ("Discriminant[x^3+p x+q,x]", "-4*p^3 - 27*q^2"),
    (
      "GroebnerBasis[{x^2+y^2-1,x-y},{x,y}]",
      "{-1 + 2*y^2, x - y}",
    ),
    ("MinimalPolynomial[Sqrt[2]+Sqrt[3],x]", "1 - 10*x^2 + x^4"),
    (
      "RootReduce[Sqrt[2]+Sqrt[3]]",
      "Root[1 - 10*#1^2 + #1^4 & , 4, 0]",
    ),
    ("ToRadicals[Root[#^3-2&,1]]", "2^(1/3)"),
    (
      "NumberExpand[0.1]",
      "{0, 1/10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.}",
    ),
    (
      "NumberExpand[12345.678]",
      "{10000, 2000, 300, 40, 5, 3/5, 7/100, 1/125, 0, 0, 0, 0, 0, 0, 0, 0.}",
    ),
    ("NumberExpand[1/8]", "{1/8}"),
    ("NumberExpand[1/3]", "{1/3}"),
    ("NumberExpand[Pi]", "NumberExpand[Pi]"),
    (
      "NumberExpand[-0.5]",
      "{0, -1/2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.}",
    ),
    (
      "NumberExpand[100.]",
      "{100, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.}",
    ),
    (
      "NumberExpand[1.*^20]",
      "{100000000000000000000, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.}",
    ),
    (
      "NumberExpand[3.14159]",
      "{3, 1/10, 1/25, 1/1000, 1/2000, 9/100000, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.}",
    ),
    ("NumberExpand[1234,10,2]", "{1000, 234}"),
    ("NumberExpand[1.5,10,3]", "{1, 1/2, 0.}"),
    ("NumberExpand[3/4]", "{3/4}"),
    ("NumberExpand[0]", "{0}"),
    ("NumberExpand[-120]", "{-100, -20, 0}"),
    (
      "JoinAcross[{<|\"a\"->1,\"b\"->2|>,<|\"a\"->2,\"b\"->5|>},{<|\"a\"->3,\"c\"->7|>,<|\"a\"->1,\"c\"->3|>},\"a\",\"Outer\"]",
      "{<|\"a\" -> 1, \"b\" -> 2, \"c\" -> 3|>, <|\"a\" -> 2, \"b\" -> 5, \"c\" -> Missing[\"Unmatched\"]|>, <|\"a\" -> 3, \"b\" -> Missing[\"Unmatched\"], \"c\" -> 7|>}",
    ),
    (
      "JoinAcross[{<|\"a\"->1,\"b\"->2|>,<|\"a\"->2,\"b\"->5|>},{<|\"a\"->3,\"c\"->7|>,<|\"a\"->1,\"c\"->3|>},\"a\",\"Right\"]",
      "{<|\"a\" -> 1, \"b\" -> 2, \"c\" -> 3|>, <|\"a\" -> 3, \"b\" -> Missing[\"Unmatched\"], \"c\" -> 7|>}",
    ),
    (
      "JoinAcross[{<|\"a\"->1,\"b\"->2|>,<|\"a\"->2,\"b\"->5|>},{<|\"a\"->3,\"c\"->7|>,<|\"a\"->1,\"c\"->3|>},\"a\",\"Left\"]",
      "{<|\"a\" -> 1, \"b\" -> 2, \"c\" -> 3|>, <|\"a\" -> 2, \"b\" -> 5, \"c\" -> Missing[\"Unmatched\"]|>}",
    ),
    (
      "JoinAcross[{<|\"a\"->1,\"b\"->2|>,<|\"a\"->2,\"b\"->5|>},{<|\"k\"->3,\"c\"->7|>,<|\"k\"->1,\"c\"->3|>},\"a\"->\"k\",\"Outer\"]",
      "{<|\"a\" -> 1, \"b\" -> 2, \"k\" -> 1, \"c\" -> 3|>, <|\"a\" -> 2, \"b\" -> 5, \"k\" -> Missing[\"Unmatched\"], \"c\" -> Missing[\"Unmatched\"]|>, <|\"a\" -> Missing[\"Unmatched\"], \"b\" -> Missing[\"Unmatched\"], \"k\" -> 3, \"c\" -> 7|>}",
    ),
    (
      "JoinAcross[{<|\"a\"->1,\"b\"->2|>,<|\"a\"->2,\"b\"->5|>},{<|\"k\"->3,\"c\"->7|>,<|\"k\"->1,\"c\"->3|>},\"a\"->\"k\",\"Right\"]",
      "{<|\"a\" -> 1, \"b\" -> 2, \"k\" -> 1, \"c\" -> 3|>, <|\"a\" -> Missing[\"Unmatched\"], \"b\" -> Missing[\"Unmatched\"], \"k\" -> 3, \"c\" -> 7|>}",
    ),
    (
      "JoinAcross[{<|\"a\"->1,\"b\"->2|>},{<|\"a\"->1,\"b\"->3|>,<|\"a\"->4,\"b\"->3|>},\"a\",\"Right\"]",
      "{<|\"a\" -> 1, \"b\" -> 2|>, <|\"a\" -> 4, \"b\" -> Missing[\"Unmatched\"]|>}",
    ),
    (
      "JoinAcross[{<|\"a\"->1|>,<|\"a\"->1|>},{<|\"a\"->1,\"c\"->3|>,<|\"a\"->1,\"c\"->4|>},\"a\",\"Right\"]",
      "{<|\"a\" -> 1, \"c\" -> 3|>, <|\"a\" -> 1, \"c\" -> 4|>, <|\"a\" -> 1, \"c\" -> 3|>, <|\"a\" -> 1, \"c\" -> 4|>}",
    ),
  ]);
}

#[test]
fn messages_for_asymptotic_roots_and_integrals() {
  check_messages(&[
    (
      "AsymptoticSolve[{x^2+y==1+e,x-y==1},{x->1,y->0},{e,0,2}]",
      "AsymptoticSolve::ivar: x -> 1 is not a valid variable.",
    ),
    (
      "AsymptoticSolve[x^2==1+e,x,{e,0,0}]",
      "AsymptoticSolve::ords: The order specification 0 is not a positive integer.",
    ),
    (
      "AsymptoticSolve[x^2==1+e,x]",
      "AsymptoticSolve::argt: AsymptoticSolve called with 2 arguments; 3 or 4 arguments are expected.",
    ),
    (
      "AsymptoticSolve[x^2==1+e,x,3]",
      "AsymptoticSolve::arg3: The third argument to AsymptoticSolve should be a list of three elements or a rule.",
    ),
    (
      "AsymptoticSolve[x^2==1+e,x,{e,0,2},Foo]",
      "AsymptoticSolve::doms: The domain specification Foo should be Reals or Complexes.",
    ),
    (
      "KnapsackSolve[{a,b},3]",
      "KnapsackSolve::invsttr: Each collection of payoff, cost and maximum count is expected to be given as a numeric quantity, a quantity, a list, a list of rules, an association or a quantity array.",
    ),
    (
      "KnapsackSolve[{1,2,3}]",
      "KnapsackSolve::argr: KnapsackSolve called with 1 argument; 2 arguments are expected.",
    ),
    (
      "KnapsackSolve[{{1,2,{0,3}},{3,4,{1,2}}},10]",
      "KnapsackSolve::invmcnt: Each maximum count specification is expected to be a dimensionless non-negative integer or Infinity.",
    ),
    (
      "FindVertexCover[x]",
      "FindVertexCover::graph: A graph object is expected at position 1 in FindVertexCover[x].",
    ),
    (
      "LinearOptimization[x+y,{x>=3/2,y>=1/3},{Element[x,Integers],y}]",
      "LinearOptimization::lpip: Warning: integer linear programming will use a machine-precision approximation of the inputs.",
    ),
    (
      "LinearOptimization[-x,{x>=1},{x}]",
      "LinearOptimization::ubnd: The problem is unbounded.",
    ),
    (
      "LinearOptimization[x,{x>=2,x<=1},{x}]",
      "LinearOptimization::nsolc: There are no points that satisfy the constraints.",
    ),
    (
      "AsymptoticSolve[x^2+x+1==e,x,Reals]",
      "AsymptoticSolve::arg3: The third argument to AsymptoticSolve should be a list of three elements or a rule.",
    ),
  ]);
}

#[test]
fn polynomial_inequalities() {
  check(&[
    (
      "CylindricalDecomposition[x^2+y^2<1,{x,y}]",
      "Inequality[-1, Less, x, Less, 1] && Inequality[-Sqrt[1 - x^2], Less, y, Less, Sqrt[1 - x^2]]",
    ),
    (
      "CylindricalDecomposition[x^2+y^2<=1,{x,y}]",
      "(x == -1 && y == 0) || (Inequality[-1, Less, x, Less, 1] && Inequality[-Sqrt[1 - x^2], LessEqual, y, LessEqual, Sqrt[1 - x^2]]) || (x == 1 && y == 0)",
    ),
    (
      "CylindricalDecomposition[x^2+y^2<1&&x>y,{x,y}]",
      "(Inequality[-(1/Sqrt[2]), Less, x, LessEqual, 1/Sqrt[2]] && Inequality[-Sqrt[1 - x^2], Less, y, Less, x]) || (Inequality[1/Sqrt[2], Less, x, Less, 1] && Inequality[-Sqrt[1 - x^2], Less, y, Less, Sqrt[1 - x^2]])",
    ),
    (
      "CylindricalDecomposition[x y>1,{x,y}]",
      "(x < 0 && y < x^(-1)) || (x > 0 && y > x^(-1))",
    ),
    (
      "CylindricalDecomposition[x+y>1&&x-y<2,{x,y}]",
      "(x <= 3/2 && y > 1 - x) || (x > 3/2 && y > -2 + x)",
    ),
    (
      "CylindricalDecomposition[y>x^2&&y<=x,{x,y}]",
      "Inequality[0, Less, x, Less, 1] && Inequality[x^2, Less, y, LessEqual, x]",
    ),
    (
      "Reduce[x^2+y^2<=1,{x,y},Reals]",
      "(x == -1 && y == 0) || (Inequality[-1, Less, x, Less, 1] && Inequality[-Sqrt[1 - x^2], LessEqual, y, LessEqual, Sqrt[1 - x^2]]) || (x == 1 && y == 0)",
    ),
    (
      "Reduce[x^2+y^2>1,{x,y},Reals]",
      "x < -1 || (Inequality[-1, LessEqual, x, LessEqual, 1] && (y < -Sqrt[1 - x^2] || y > Sqrt[1 - x^2])) || x > 1",
    ),
    (
      "Reduce[x^2+y^2>=1,{x,y},Reals]",
      "x < -1 || (Inequality[-1, LessEqual, x, LessEqual, 1] && (y <= -Sqrt[1 - x^2] || y >= Sqrt[1 - x^2])) || x > 1",
    ),
    (
      "Reduce[y^2<x,{x,y},Reals]",
      "x > 0 && Inequality[-Sqrt[x], Less, y, Less, Sqrt[x]]",
    ),
    (
      "Reduce[y^2<=x,{x,y},Reals]",
      "(x == 0 && y == 0) || (x > 0 && Inequality[-Sqrt[x], LessEqual, y, LessEqual, Sqrt[x]])",
    ),
    (
      "Reduce[y^2>x,{x,y},Reals]",
      "x < 0 || (x >= 0 && (y < -Sqrt[x] || y > Sqrt[x]))",
    ),
    (
      "Reduce[y^2>=x,{x,y},Reals]",
      "x <= 0 || (x > 0 && (y <= -Sqrt[x] || y >= Sqrt[x]))",
    ),
    (
      "Reduce[x y>0,{x,y},Reals]",
      "(x < 0 && y < 0) || (x > 0 && y > 0)",
    ),
    (
      "Reduce[x y>=0,{x,y},Reals]",
      "(x < 0 && y <= 0) || x == 0 || (x > 0 && y >= 0)",
    ),
    (
      "Reduce[x y>=1,{x,y},Reals]",
      "(x < 0 && y <= x^(-1)) || (x > 0 && y >= x^(-1))",
    ),
    (
      "Reduce[x y<1,{x,y},Reals]",
      "(x < 0 && y > x^(-1)) || x == 0 || (x > 0 && y < x^(-1))",
    ),
    (
      "Reduce[x y<=1,{x,y},Reals]",
      "(x < 0 && y >= x^(-1)) || x == 0 || (x > 0 && y <= x^(-1))",
    ),
    (
      "Reduce[x y!=1,{x,y},Reals]",
      "(x < 0 && (y < x^(-1) || y > x^(-1))) || x == 0 || (x > 0 && (y < x^(-1) || y > x^(-1)))",
    ),
    (
      "Reduce[x^2<y^2,{x,y},Reals]",
      "y < -Sqrt[x^2] || y > Sqrt[x^2]",
    ),
    (
      "Reduce[x^2+y^2<1||x>2,{x,y},Reals]",
      "(Inequality[-1, Less, x, Less, 1] && Inequality[-Sqrt[1 - x^2], Less, y, Less, Sqrt[1 - x^2]]) || x > 2",
    ),
    (
      "Reduce[x^2+y^2<4&&x^2+y^2>1,{x,y},Reals]",
      "(Inequality[-2, Less, x, Less, -1] && Inequality[-Sqrt[4 - x^2], Less, y, Less, Sqrt[4 - x^2]]) || (Inequality[-1, LessEqual, x, LessEqual, 1] && (Inequality[-Sqrt[4 - x^2], Less, y, Less, -Sqrt[1 - x^2]] || Inequality[Sqrt[1 - x^2], Less, y, Less, Sqrt[4 - x^2]])) || (Inequality[1, Less, x, Less, 2] && Inequality[-Sqrt[4 - x^2], Less, y, Less, Sqrt[4 - x^2]])",
    ),
    (
      "Reduce[x^2+y^2<=4&&x^2+y^2>=1,{x,y},Reals]",
      "(x == -2 && y == 0) || (Inequality[-2, Less, x, Less, -1] && Inequality[-Sqrt[4 - x^2], LessEqual, y, LessEqual, Sqrt[4 - x^2]]) || (Inequality[-1, LessEqual, x, LessEqual, 1] && (Inequality[-Sqrt[4 - x^2], LessEqual, y, LessEqual, -Sqrt[1 - x^2]] || Inequality[Sqrt[1 - x^2], LessEqual, y, LessEqual, Sqrt[4 - x^2]])) || (Inequality[1, Less, x, Less, 2] && Inequality[-Sqrt[4 - x^2], LessEqual, y, LessEqual, Sqrt[4 - x^2]]) || (x == 2 && y == 0)",
    ),
    (
      "Reduce[x^2+y^2<1&&(x-1)^2+y^2<1,{x,y},Reals]",
      "(Inequality[0, Less, x, LessEqual, 1/2] && Inequality[-Sqrt[2*x - x^2], Less, y, Less, Sqrt[2*x - x^2]]) || (Inequality[1/2, Less, x, Less, 1] && Inequality[-Sqrt[1 - x^2], Less, y, Less, Sqrt[1 - x^2]])",
    ),
    (
      "Reduce[x^2+y^2<=1&&y>=0,{x,y},Reals]",
      "(x == -1 && y == 0) || (Inequality[-1, Less, x, Less, 1] && Inequality[0, LessEqual, y, LessEqual, Sqrt[1 - x^2]]) || (x == 1 && y == 0)",
    ),
    (
      "Reduce[x^2+y^2<=1&&x>=0&&y>=0,{x,y},Reals]",
      "(Inequality[0, LessEqual, x, Less, 1] && Inequality[0, LessEqual, y, LessEqual, Sqrt[1 - x^2]]) || (x == 1 && y == 0)",
    ),
    (
      "Reduce[x>0&&y>0&&x+y<1,{x,y},Reals]",
      "Inequality[0, Less, x, Less, 1] && Inequality[0, Less, y, Less, 1 - x]",
    ),
    (
      "Reduce[x>=0&&y>=0&&x+y<=1,{x,y},Reals]",
      "(Inequality[0, LessEqual, x, Less, 1] && Inequality[0, LessEqual, y, LessEqual, 1 - x]) || (x == 1 && y == 0)",
    ),
    (
      "Reduce[0<x<1&&0<y<x,{x,y},Reals]",
      "Inequality[0, Less, x, Less, 1] && Inequality[0, Less, y, Less, x]",
    ),
    (
      "Reduce[0<x<1&&x<y<2x,{x,y},Reals]",
      "Inequality[0, Less, x, Less, 1] && Inequality[x, Less, y, Less, 2*x]",
    ),
    (
      "Reduce[x^2/4+y^2/9<1,{x,y},Reals]",
      "Inequality[-2, Less, x, Less, 2] && Inequality[-1/2*Sqrt[36 - 9*x^2], Less, y, Less, Sqrt[36 - 9*x^2]/2]",
    ),
    (
      "Reduce[y==x^2&&y>1,{x,y},Reals]",
      "(x < -1 || x > 1) && y == x^2",
    ),
    (
      "Reduce[y==x^2&&y<=x,{x,y},Reals]",
      "Inequality[0, LessEqual, x, LessEqual, 1] && y == x^2",
    ),
    (
      "Reduce[y>x^2&&y<2-x^2,{x,y},Reals]",
      "Inequality[-1, Less, x, Less, 1] && Inequality[x^2, Less, y, Less, 2 - x^2]",
    ),
    (
      "Reduce[y>=x^2&&y<=2-x^2,{x,y},Reals]",
      "(x == -1 && y == 1) || (Inequality[-1, Less, x, Less, 1] && Inequality[x^2, LessEqual, y, LessEqual, 2 - x^2]) || (x == 1 && y == 1)",
    ),
    (
      "Reduce[y>x^2&&x>y^2,{x,y},Reals]",
      "Inequality[0, Less, x, Less, 1] && Inequality[x^2, Less, y, Less, Sqrt[x]]",
    ),
    (
      "Reduce[x^2-y^2<1,{x,y},Reals]",
      "(x <= -1 && (y < -Sqrt[-1 + x^2] || y > Sqrt[-1 + x^2])) || Inequality[-1, Less, x, Less, 1] || (x >= 1 && (y < -Sqrt[-1 + x^2] || y > Sqrt[-1 + x^2]))",
    ),
    (
      "Reduce[x^2-y^2>1,{x,y},Reals]",
      "(x < -1 && Inequality[-Sqrt[-1 + x^2], Less, y, Less, Sqrt[-1 + x^2]]) || (x > 1 && Inequality[-Sqrt[-1 + x^2], Less, y, Less, Sqrt[-1 + x^2]])",
    ),
    (
      "Reduce[x^2-y^2>=1,{x,y},Reals]",
      "(x < -1 && Inequality[-Sqrt[-1 + x^2], LessEqual, y, LessEqual, Sqrt[-1 + x^2]]) || (x == -1 && y == 0) || (x == 1 && y == 0) || (x > 1 && Inequality[-Sqrt[-1 + x^2], LessEqual, y, LessEqual, Sqrt[-1 + x^2]])",
    ),
    (
      "Reduce[x^2+x y+y^2<1,{x,y},Reals]",
      "Inequality[-2/Sqrt[3], Less, x, Less, 2/Sqrt[3]] && Inequality[-1/2*x - Sqrt[4 - 3*x^2]/2, Less, y, Less, -1/2*x + Sqrt[4 - 3*x^2]/2]",
    ),
    (
      "Reduce[(x-1)^2+(y-2)^2<=4,{x,y},Reals]",
      "(x == -1 && y == 2) || (Inequality[-1, Less, x, Less, 3] && Inequality[2 - Sqrt[3 + 2*x - x^2], LessEqual, y, LessEqual, 2 + Sqrt[3 + 2*x - x^2]]) || (x == 3 && y == 2)",
    ),
    ("Reduce[x^2+y^2<0,{x,y},Reals]", "False"),
    ("Reduce[x^2+y^2<=0,{x,y},Reals]", "x == 0 && y == 0"),
    (
      "Reduce[x^2+y^2>0,{x,y},Reals]",
      "x < 0 || (x == 0 && (y < 0 || y > 0)) || x > 0",
    ),
    ("Reduce[x^2+y^2>=0,{x,y},Reals]", "True"),
    ("Reduce[x^2+y^2>-1,{x,y},Reals]", "True"),
    (
      "Reduce[y<1/x,{x,y},Reals]",
      "(x < 0 && y < x^(-1)) || (x > 0 && y < x^(-1))",
    ),
    (
      "Reduce[y>x^3&&y<x,{x,y},Reals]",
      "(x < -1 && Inequality[x^3, Less, y, Less, x]) || (Inequality[0, Less, x, Less, 1] && Inequality[x^3, Less, y, Less, x])",
    ),
    (
      "Reduce[y^2<x^3,{x,y},Reals]",
      "x > 0 && Inequality[-Sqrt[x^3], Less, y, Less, Sqrt[x^3]]",
    ),
    (
      "Reduce[y^2<x^3-x,{x,y},Reals]",
      "(Inequality[-1, Less, x, Less, 0] && Inequality[-Sqrt[-x + x^3], Less, y, Less, Sqrt[-x + x^3]]) || (x > 1 && Inequality[-Sqrt[-x + x^3], Less, y, Less, Sqrt[-x + x^3]])",
    ),
    (
      "Reduce[Abs[x]+Abs[y]<1,{x,y},Reals]",
      "(Inequality[-1, Less, x, LessEqual, 0] && Inequality[-1 - x, Less, y, Less, 1 + x]) || (Inequality[0, Less, x, Less, 1] && Inequality[-1 + x, Less, y, Less, 1 - x])",
    ),
    (
      "Reduce[Abs[x-y]<1,{x,y},Reals]",
      "Inequality[-1 + x, Less, y, Less, 1 + x]",
    ),
    (
      "Reduce[x^2 y>1,{x,y},Reals]",
      "(x < 0 && y > x^(-2)) || (x > 0 && y > x^(-2))",
    ),
    (
      "Reduce[x^2 y>=1,{x,y},Reals]",
      "(x < 0 && y >= x^(-2)) || (x > 0 && y >= x^(-2))",
    ),
    ("Reduce[y<x&&x<3,{x,y}]", "x < 3 && y < x"),
    ("Reduce[y<x^2&&x<3,{x,y}]", "x < 3 && y < x^2"),
    (
      "Reduce[y<x&&y<-x,{x,y},Reals]",
      "(x <= 0 && y < x) || (x > 0 && y < -x)",
    ),
    (
      "Reduce[y<=x&&y<=-x,{x,y},Reals]",
      "(x <= 0 && y <= x) || (x > 0 && y <= -x)",
    ),
    (
      "Reduce[y>x&&y>-x&&y>1,{x,y},Reals]",
      "(x <= -1 && y > -x) || (Inequality[-1, Less, x, LessEqual, 1] && y > 1) || (x > 1 && y > x)",
    ),
    (
      "Reduce[y<x||y<-x,{x,y},Reals]",
      "(x <= 0 && y < -x) || (x > 0 && y < x)",
    ),
    (
      "Reduce[y<x||y>2,{x,y},Reals]",
      "(x <= 2 && (y < x || y > 2)) || x > 2",
    ),
    (
      "Reduce[x^2+y^2<1,{y,x},Reals]",
      "Inequality[-1, Less, y, Less, 1] && Inequality[-Sqrt[1 - y^2], Less, x, Less, Sqrt[1 - y^2]]",
    ),
    ("Reduce[x+y+z>1,{x,y,z},Reals]", "z > 1 - x - y"),
    (
      "Reduce[x^2+y^2+z^2<1,{x,y,z},Reals]",
      "Inequality[-1, Less, x, Less, 1] && Inequality[-Sqrt[1 - x^2], Less, y, Less, Sqrt[1 - x^2]] && Inequality[-Sqrt[1 - x^2 - y^2], Less, z, Less, Sqrt[1 - x^2 - y^2]]",
    ),
    (
      "Reduce[x>0&&y>0&&z>0&&x+y+z<1,{x,y,z},Reals]",
      "Inequality[0, Less, x, Less, 1] && Inequality[0, Less, y, Less, 1 - x] && Inequality[0, Less, z, Less, 1 - x - y]",
    ),
    (
      "Reduce[x^2+y^2<a^2,{x,y},Reals]",
      "(a < 0 && Inequality[-Sqrt[a^2], Less, x, Less, Sqrt[a^2]] && Inequality[-Sqrt[a^2 - x^2], Less, y, Less, Sqrt[a^2 - x^2]]) || (a > 0 && Inequality[-Sqrt[a^2], Less, x, Less, Sqrt[a^2]] && Inequality[-Sqrt[a^2 - x^2], Less, y, Less, Sqrt[a^2 - x^2]])",
    ),
    (
      "Reduce[x^2+y^2<=1&&x+y==1,{x,y},Reals]",
      "Inequality[0, LessEqual, x, LessEqual, 1] && y == 1 - x",
    ),
    (
      "Reduce[x^2+y^2<=1&&x+y>1,{x,y},Reals]",
      "Inequality[0, Less, x, Less, 1] && Inequality[1 - x, Less, y, LessEqual, Sqrt[1 - x^2]]",
    ),
    (
      "Reduce[x^2+b x+1>0,{b,x},Reals]",
      "(b <= -2 && (x < -1/2*b - Sqrt[-4 + b^2]/2 || x > -1/2*b + Sqrt[-4 + b^2]/2)) || Inequality[-2, Less, b, Less, 2] || (b >= 2 && (x < -1/2*b - Sqrt[-4 + b^2]/2 || x > -1/2*b + Sqrt[-4 + b^2]/2))",
    ),
    (
      "Reduce[x^2+b x+1<0,{b,x},Reals]",
      "(b < -2 && Inequality[-1/2*b - Sqrt[-4 + b^2]/2, Less, x, Less, -1/2*b + Sqrt[-4 + b^2]/2]) || (b > 2 && Inequality[-1/2*b - Sqrt[-4 + b^2]/2, Less, x, Less, -1/2*b + Sqrt[-4 + b^2]/2])",
    ),
    (
      "Reduce[x^2+b x+1>=0,{b,x},Reals]",
      "(b < -2 && (x <= -1/2*b - Sqrt[-4 + b^2]/2 || x >= -1/2*b + Sqrt[-4 + b^2]/2)) || Inequality[-2, LessEqual, b, LessEqual, 2] || (b > 2 && (x <= -1/2*b - Sqrt[-4 + b^2]/2 || x >= -1/2*b + Sqrt[-4 + b^2]/2))",
    ),
    (
      "Reduce[a x>1,{a,x},Reals]",
      "(a < 0 && x < a^(-1)) || (a > 0 && x > a^(-1))",
    ),
    (
      "Reduce[a x>=1,{a,x},Reals]",
      "(a < 0 && x <= a^(-1)) || (a > 0 && x >= a^(-1))",
    ),
    (
      "Reduce[a x^2>1,{a,x},Reals]",
      "a > 0 && (x < -Sqrt[a^(-1)] || x > Sqrt[a^(-1)])",
    ),
    (
      "Reduce[a x^2+x>0,{a,x},Reals]",
      "(a < 0 && Inequality[0, Less, x, Less, -a^(-1)]) || (a == 0 && x > 0) || (a > 0 && (x < -a^(-1) || x > 0))",
    ),
    (
      "Reduce[(x-y)(x+y-2)>0,{x,y},Reals]",
      "(x < 1 && Inequality[x, Less, y, Less, 2 - x]) || (x > 1 && Inequality[2 - x, Less, y, Less, x])",
    ),
    (
      "Reduce[y^2<x^2&&x>0,{x,y},Reals]",
      "x > 0 && Inequality[-Sqrt[x^2], Less, y, Less, Sqrt[x^2]]",
    ),
    (
      "Reduce[y^2<=x^2,{x,y},Reals]",
      "(x < 0 && Inequality[-Sqrt[x^2], LessEqual, y, LessEqual, Sqrt[x^2]]) || (x == 0 && y == 0) || (x > 0 && Inequality[-Sqrt[x^2], LessEqual, y, LessEqual, Sqrt[x^2]])",
    ),
    (
      "Reduce[y^2<4x^2,{x,y},Reals]",
      "(x < 0 && Inequality[-2*Sqrt[x^2], Less, y, Less, 2*Sqrt[x^2]]) || (x > 0 && Inequality[-2*Sqrt[x^2], Less, y, Less, 2*Sqrt[x^2]])",
    ),
    (
      "Reduce[2y^2<1-x^2,{x,y},Reals]",
      "Inequality[-1, Less, x, Less, 1] && Inequality[-(Sqrt[1 - x^2]/Sqrt[2]), Less, y, Less, Sqrt[1 - x^2]/Sqrt[2]]",
    ),
  ]);
}

#[test]
fn polynomial_inequalities_2() {
  check(&[
    (
      "Reduce[y^2<4-4x^2,{x,y},Reals]",
      "Inequality[-1, Less, x, Less, 1] && Inequality[-Sqrt[4 - 4*x^2], Less, y, Less, Sqrt[4 - 4*x^2]]",
    ),
    (
      "Reduce[3x^2+2y^2<=5,{x,y},Reals]",
      "(x == -Sqrt[5/3] && y == 0) || (Inequality[-Sqrt[5/3], Less, x, Less, Sqrt[5/3]] && Inequality[-(Sqrt[5 - 3*x^2]/Sqrt[2]), LessEqual, y, LessEqual, Sqrt[5 - 3*x^2]/Sqrt[2]]) || (x == Sqrt[5/3] && y == 0)",
    ),
    (
      "Reduce[y^2-2x y<0,{x,y},Reals]",
      "(x < 0 && Inequality[2*x, Less, y, Less, 0]) || (x > 0 && Inequality[0, Less, y, Less, 2*x])",
    ),
    (
      "Reduce[y^2-2x y+x^2<1,{x,y},Reals]",
      "Inequality[-1 + x, Less, y, Less, 1 + x]",
    ),
    (
      "Reduce[2y^2+x y+x<0,{x,y},Reals]",
      "(x < 0 && Inequality[-1/4*x - Sqrt[-8*x + x^2]/4, Less, y, Less, -1/4*x + Sqrt[-8*x + x^2]/4]) || (x > 8 && Inequality[-1/4*x - Sqrt[-8*x + x^2]/4, Less, y, Less, -1/4*x + Sqrt[-8*x + x^2]/4])",
    ),
    (
      "Reduce[x y^2<1,{x,y},Reals]",
      "x <= 0 || (x > 0 && Inequality[-Sqrt[x^(-1)], Less, y, Less, Sqrt[x^(-1)]])",
    ),
    (
      "Reduce[x y^2+y<0,{x,y},Reals]",
      "(x < 0 && (y < 0 || y > -x^(-1))) || (x == 0 && y < 0) || (x > 0 && Inequality[-x^(-1), Less, y, Less, 0])",
    ),
    (
      "Reduce[x y^2+y+1<0,{x,y},Reals]",
      "(x < 0 && (y < -1/2*Sqrt[(1 - 4*x)/x^2] - 1/(2*x) || y > Sqrt[(1 - 4*x)/x^2]/2 - 1/(2*x))) || (x == 0 && y < -1) || (Inequality[0, Less, x, Less, 1/4] && Inequality[-1/2*Sqrt[(1 - 4*x)/x^2] - 1/(2*x), Less, y, Less, Sqrt[(1 - 4*x)/x^2]/2 - 1/(2*x)])",
    ),
    (
      "Reduce[(y-x)(y+x)<0,{x,y},Reals]",
      "(x < 0 && Inequality[-Sqrt[x^2], Less, y, Less, Sqrt[x^2]]) || (x > 0 && Inequality[-Sqrt[x^2], Less, y, Less, Sqrt[x^2]])",
    ),
    (
      "Reduce[y^2<x&&y<x-1,{x,y},Reals]",
      "(Inequality[(3 - Sqrt[5])/2, Less, x, LessEqual, (3 + Sqrt[5])/2] && Inequality[-Sqrt[x], Less, y, Less, -1 + x]) || (x > (3 + Sqrt[5])/2 && Inequality[-Sqrt[x], Less, y, Less, Sqrt[x]])",
    ),
    (
      "Reduce[x^2+y^2<1&&x y>0,{x,y},Reals]",
      "(Inequality[-1, Less, x, Less, 0] && Inequality[-Sqrt[1 - x^2], Less, y, Less, 0]) || (Inequality[0, Less, x, Less, 1] && Inequality[0, Less, y, Less, Sqrt[1 - x^2]])",
    ),
    (
      "Reduce[x^2+y^2<1&&x!=0,{x,y},Reals]",
      "(Inequality[-1, Less, x, Less, 0] && Inequality[-Sqrt[1 - x^2], Less, y, Less, Sqrt[1 - x^2]]) || (Inequality[0, Less, x, Less, 1] && Inequality[-Sqrt[1 - x^2], Less, y, Less, Sqrt[1 - x^2]])",
    ),
    (
      "Reduce[x^2+y^2<1&&y!=0,{x,y},Reals]",
      "Inequality[-1, Less, x, Less, 1] && (Inequality[-Sqrt[1 - x^2], Less, y, Less, 0] || Inequality[0, Less, y, Less, Sqrt[1 - x^2]])",
    ),
    ("Reduce[y!=x^2,{x,y},Reals]", "y < x^2 || y > x^2"),
    ("Reduce[y>x^2||y<0,{x,y},Reals]", "y < 0 || y > x^2"),
    (
      "Reduce[!(x^2+y^2<1),{x,y},Reals]",
      "x < -1 || (Inequality[-1, LessEqual, x, LessEqual, 1] && (y <= -Sqrt[1 - x^2] || y >= Sqrt[1 - x^2])) || x > 1",
    ),
    (
      "Reduce[x/y>1,{x,y},Reals]",
      "(x < 0 && Inequality[x, Less, y, Less, 0]) || (x > 0 && Inequality[0, Less, y, Less, x])",
    ),
    ("Reduce[1/(x+y)>0,{x,y},Reals]", "y > -x"),
    (
      "Reduce[(x+y)/(x-y)>0,{x,y},Reals]",
      "(x < 0 && Inequality[x, Less, y, Less, -x]) || (x > 0 && Inequality[-x, Less, y, Less, x])",
    ),
    (
      "Reduce[y>1/(x^2-1),{x,y},Reals]",
      "(x < -1 && y > (-1 + x^2)^(-1)) || (Inequality[-1, Less, x, Less, 1] && y > (-1 + x^2)^(-1)) || (x > 1 && y > (-1 + x^2)^(-1))",
    ),
    ("Reduce[y (x^2+1)>1,{x,y},Reals]", "y > (1 + x^2)^(-1)"),
    (
      "Reduce[y^4<x,{x,y},Reals]",
      "x > 0 && Inequality[-x^(1/4), Less, y, Less, x^(1/4)]",
    ),
    (
      "Reduce[x^2+y^2<1,{x,y}]",
      "Inequality[-1, Less, x, Less, 1] && Inequality[-Sqrt[1 - x^2], Less, y, Less, Sqrt[1 - x^2]]",
    ),
    ("Reduce[y>x^2,{x,y}]", "Element[x, Reals] && y > x^2"),
    ("Reduce[y>x^2,y,Reals]", "y > x^2"),
    (
      "Reduce[x^2<a,x,Reals]",
      "a > 0 && Inequality[-Sqrt[a], Less, x, Less, Sqrt[a]]",
    ),
    (
      "Reduce[x^2<=a,x,Reals]",
      "(a == 0 && x == 0) || (a > 0 && Inequality[-Sqrt[a], LessEqual, x, LessEqual, Sqrt[a]])",
    ),
    ("Reduce[y^2==x&&y>0,{x,y},Reals]", "x > 0 && y == Sqrt[x]"),
    (
      "Reduce[x^2+y^2==1&&y>0,{x,y},Reals]",
      "Inequality[-1, Less, x, Less, 1] && y == Sqrt[1 - x^2]",
    ),
    (
      "Reduce[x^2+y^2==1&&y>=0,{x,y},Reals]",
      "Inequality[-1, LessEqual, x, LessEqual, 1] && y == Sqrt[1 - x^2]",
    ),
    ("Reduce[x y==1&&x>0,{x,y},Reals]", "x > 0 && y == x^(-1)"),
    (
      "Reduce[x y==1&&x+y<3,{x,y},Reals]",
      "(x < 0 || Inequality[(3 - Sqrt[5])/2, Less, x, Less, (3 + Sqrt[5])/2]) && y == x^(-1)",
    ),
    (
      "Reduce[x+y==1&&x^2+y^2<1,{x,y},Reals]",
      "Inequality[0, Less, x, Less, 1] && y == 1 - x",
    ),
    (
      "Reduce[x+y==1&&x y>0,{x,y},Reals]",
      "Inequality[0, Less, x, Less, 1] && y == 1 - x",
    ),
    (
      "Reduce[y==x^2&&x+y<2,{x,y},Reals]",
      "Inequality[-2, Less, x, Less, 1] && y == x^2",
    ),
    (
      "Reduce[x^2+y^2==1&&x^2>y,{x,y},Reals]",
      "(x == -1 && y == 0) || (Inequality[-1, Less, x, Less, -Sqrt[(-1 + Sqrt[5])/2]] && (y == -Sqrt[1 - x^2] || y == Sqrt[1 - x^2])) || (Inequality[-Sqrt[(-1 + Sqrt[5])/2], LessEqual, x, LessEqual, Sqrt[(-1 + Sqrt[5])/2]] && y == -Sqrt[1 - x^2]) || (Inequality[Sqrt[(-1 + Sqrt[5])/2], Less, x, Less, 1] && (y == -Sqrt[1 - x^2] || y == Sqrt[1 - x^2])) || (x == 1 && y == 0)",
    ),
    ("Reduce[z>x^2+y^2,{x,y,z},Reals]", "z > x^2 + y^2"),
    (
      "Reduce[z>x^2+y^2&&z<1,{x,y,z},Reals]",
      "Inequality[-1, Less, x, Less, 1] && Inequality[-Sqrt[1 - x^2], Less, y, Less, Sqrt[1 - x^2]] && Inequality[x^2 + y^2, Less, z, Less, 1]",
    ),
    (
      "Reduce[x^2+y^2+z^2<=1,{x,y,z},Reals]",
      "Inequality[-1, LessEqual, x, LessEqual, 1] && ((y == -Sqrt[1 - x^2] && z == 0) || (Inequality[-Sqrt[1 - x^2], Less, y, Less, Sqrt[1 - x^2]] && Inequality[-Sqrt[1 - x^2 - y^2], LessEqual, z, LessEqual, Sqrt[1 - x^2 - y^2]]) || (y == Sqrt[1 - x^2] && z == 0))",
    ),
    (
      "Reduce[x y z>0,{x,y,z},Reals]",
      "(x < 0 && ((y < 0 && z > 0) || (y > 0 && z < 0))) || (x > 0 && ((y < 0 && z < 0) || (y > 0 && z > 0)))",
    ),
    (
      "Reduce[x^2+y^2<1&&0<z<x,{x,y,z},Reals]",
      "Inequality[0, Less, x, Less, 1] && Inequality[-Sqrt[1 - x^2], Less, y, Less, Sqrt[1 - x^2]] && Inequality[0, Less, z, Less, x]",
    ),
    (
      "Reduce[Abs[x y]<1,{x,y},Reals]",
      "(x < 0 && Inequality[x^(-1), Less, y, Less, -x^(-1)]) || x == 0 || (x > 0 && Inequality[-x^(-1), Less, y, Less, x^(-1)])",
    ),
    (
      "Reduce[Abs[x]<Abs[y],{x,y},Reals]",
      "(x <= 0 && (y < x || y > -x)) || (x > 0 && (y < -x || y > x))",
    ),
    (
      "Reduce[x^2+y^2<2&&x^2+y^2>=2 x,{x,y},Reals]",
      "(Inequality[-Sqrt[2], Less, x, LessEqual, 0] && Inequality[-Sqrt[2 - x^2], Less, y, Less, Sqrt[2 - x^2]]) || (Inequality[0, Less, x, Less, 1] && (Inequality[-Sqrt[2 - x^2], Less, y, LessEqual, -Sqrt[2*x - x^2]] || Inequality[Sqrt[2*x - x^2], LessEqual, y, Less, Sqrt[2 - x^2]]))",
    ),
    (
      "Reduce[y>=x^2&&x>=y^2,{x,y},Reals]",
      "(x == 0 && y == 0) || (Inequality[0, Less, x, Less, 1] && Inequality[x^2, LessEqual, y, LessEqual, Sqrt[x]]) || (x == 1 && y == 1)",
    ),
    ("Reduce[y<=x&&y>=x,{x,y},Reals]", "y == x"),
    (
      "Reduce[x+y<1&&x-y<1&&x>0,{x,y},Reals]",
      "Inequality[0, Less, x, Less, 1] && Inequality[-1 + x, Less, y, Less, 1 - x]",
    ),
    (
      "Reduce[x+y<=1&&x-y<=1&&x>=0,{x,y},Reals]",
      "(Inequality[0, LessEqual, x, Less, 1] && Inequality[-1 + x, LessEqual, y, LessEqual, 1 - x]) || (x == 1 && y == 0)",
    ),
    ("Reduce[x<y<z,{x,y,z},Reals]", "y > x && z > y"),
    (
      "Reduce[y>x&&y>-x,{x,y},Reals]",
      "(x <= 0 && y > -x) || (x > 0 && y > x)",
    ),
    (
      "Reduce[y>=x&&y>=-x&&y<=1,{x,y},Reals]",
      "(x == -1 && y == 1) || (Inequality[-1, Less, x, LessEqual, 0] && Inequality[-x, LessEqual, y, LessEqual, 1]) || (Inequality[0, Less, x, Less, 1] && Inequality[x, LessEqual, y, LessEqual, 1]) || (x == 1 && y == 1)",
    ),
    (
      "Reduce[2x+3y<6&&x>0&&y>0,{x,y},Reals]",
      "Inequality[0, Less, x, Less, 3] && Inequality[0, Less, y, Less, (6 - 2*x)/3]",
    ),
    (
      "Reduce[y>0&&x^2+y^2<4&&y<x,{x,y},Reals]",
      "(Inequality[0, Less, x, LessEqual, Sqrt[2]] && Inequality[0, Less, y, Less, x]) || (Inequality[Sqrt[2], Less, x, Less, 2] && Inequality[0, Less, y, Less, Sqrt[4 - x^2]])",
    ),
    (
      "Reduce[x^4+y^2<1,{x,y},Reals]",
      "Inequality[-1, Less, x, Less, 1] && Inequality[-Sqrt[1 - x^4], Less, y, Less, Sqrt[1 - x^4]]",
    ),
    (
      "Reduce[x^2+y^4<1,{x,y},Reals]",
      "Inequality[-1, Less, x, Less, 1] && Inequality[-(1 - x^2)^(1/4), Less, y, Less, (1 - x^2)^(1/4)]",
    ),
    (
      "Reduce[x^3+y^2<1,{x,y},Reals]",
      "x < 1 && Inequality[-Sqrt[1 - x^3], Less, y, Less, Sqrt[1 - x^3]]",
    ),
    (
      "Reduce[x^2-y^2<=1,{x,y},Reals]",
      "(x < -1 && (y <= -Sqrt[-1 + x^2] || y >= Sqrt[-1 + x^2])) || Inequality[-1, LessEqual, x, LessEqual, 1] || (x > 1 && (y <= -Sqrt[-1 + x^2] || y >= Sqrt[-1 + x^2]))",
    ),
    (
      "Reduce[y^2>=x&&x<1,{x,y},Reals]",
      "x <= 0 || (Inequality[0, Less, x, Less, 1] && (y <= -Sqrt[x] || y >= Sqrt[x]))",
    ),
    (
      "Reduce[y^2>=x&&x<=1,{x,y},Reals]",
      "x <= 0 || (Inequality[0, Less, x, LessEqual, 1] && (y <= -Sqrt[x] || y >= Sqrt[x]))",
    ),
    (
      "Reduce[y^2>=x&&x>-1,{x,y},Reals]",
      "Inequality[-1, Less, x, LessEqual, 0] || (x > 0 && (y <= -Sqrt[x] || y >= Sqrt[x]))",
    ),
    (
      "Reduce[y^2>=-x,{x,y},Reals]",
      "(x <= 0 && (y <= -Sqrt[-x] || y >= Sqrt[-x])) || x > 0",
    ),
    (
      "Reduce[y^2>=-x&&x<1,{x,y},Reals]",
      "(x <= 0 && (y <= -Sqrt[-x] || y >= Sqrt[-x])) || Inequality[0, Less, x, Less, 1]",
    ),
    (
      "Reduce[y^2>=x^3-x,{x,y},Reals]",
      "x <= -1 || (Inequality[-1, Less, x, LessEqual, 0] && (y <= -Sqrt[-x + x^3] || y >= Sqrt[-x + x^3])) || Inequality[0, Less, x, LessEqual, 1] || (x > 1 && (y <= -Sqrt[-x + x^3] || y >= Sqrt[-x + x^3]))",
    ),
    (
      "Reduce[y^2>=x(x-1)(x-2),{x,y},Reals]",
      "x <= 0 || (Inequality[0, Less, x, LessEqual, 1] && (y <= -Sqrt[2*x - 3*x^2 + x^3] || y >= Sqrt[2*x - 3*x^2 + x^3])) || Inequality[1, Less, x, LessEqual, 2] || (x > 2 && (y <= -Sqrt[2*x - 3*x^2 + x^3] || y >= Sqrt[2*x - 3*x^2 + x^3]))",
    ),
    (
      "Reduce[x^2+y^2>=1&&x<1,{x,y},Reals]",
      "x <= -1 || (Inequality[-1, Less, x, Less, 1] && (y <= -Sqrt[1 - x^2] || y >= Sqrt[1 - x^2]))",
    ),
    (
      "Reduce[x^2+y^2>=1&&x<=1,{x,y},Reals]",
      "x <= -1 || (Inequality[-1, Less, x, LessEqual, 1] && (y <= -Sqrt[1 - x^2] || y >= Sqrt[1 - x^2]))",
    ),
    (
      "Reduce[x^2+y^2>=1&&x>-1,{x,y},Reals]",
      "(Inequality[-1, Less, x, LessEqual, 1] && (y <= -Sqrt[1 - x^2] || y >= Sqrt[1 - x^2])) || x > 1",
    ),
    (
      "Reduce[x^2+y^2>=1&&x<=0,{x,y},Reals]",
      "x <= -1 || (Inequality[-1, Less, x, LessEqual, 0] && (y <= -Sqrt[1 - x^2] || y >= Sqrt[1 - x^2]))",
    ),
    (
      "Reduce[y>=x^2-1||y<=0,{x,y},Reals]",
      "(x < -1 && (y <= 0 || y >= -1 + x^2)) || Inequality[-1, LessEqual, x, LessEqual, 1] || (x > 1 && (y <= 0 || y >= -1 + x^2))",
    ),
    (
      "Reduce[y>=1-x^2||y<=0,{x,y},Reals]",
      "x <= -1 || (Inequality[-1, Less, x, Less, 1] && (y <= 0 || y >= 1 - x^2)) || x >= 1",
    ),
    (
      "Reduce[y>=x||y<=-x,{x,y},Reals]",
      "x <= 0 || (x > 0 && (y <= -x || y >= x))",
    ),
    (
      "Reduce[y>=x||y<=0,{x,y},Reals]",
      "x <= 0 || (x > 0 && (y <= 0 || y >= x))",
    ),
    (
      "Reduce[y>=x&&y>=-x&&y>=1,{x,y},Reals]",
      "(x <= -1 && y >= -x) || (Inequality[-1, Less, x, LessEqual, 1] && y >= 1) || (x > 1 && y >= x)",
    ),
    (
      "Reduce[y<=x&&y<=-x&&y<=-1,{x,y},Reals]",
      "(x <= -1 && y <= x) || (Inequality[-1, Less, x, LessEqual, 1] && y <= -1) || (x > 1 && y <= -x)",
    ),
    (
      "Reduce[y>=x^2&&y>=1,{x,y},Reals]",
      "(x < -1 && y >= x^2) || (Inequality[-1, LessEqual, x, LessEqual, 1] && y >= 1) || (x > 1 && y >= x^2)",
    ),
    (
      "Reduce[y>x^2&&y>1,{x,y},Reals]",
      "(x < -1 && y > x^2) || (Inequality[-1, LessEqual, x, LessEqual, 1] && y > 1) || (x > 1 && y > x^2)",
    ),
    (
      "Reduce[y>x^2||y>1,{x,y},Reals]",
      "(x < -1 && y > 1) || (Inequality[-1, LessEqual, x, LessEqual, 1] && y > x^2) || (x > 1 && y > 1)",
    ),
    (
      "Reduce[y>=x^2||y>=1,{x,y},Reals]",
      "(x < -1 && y >= 1) || (Inequality[-1, LessEqual, x, LessEqual, 1] && y >= x^2) || (x > 1 && y >= 1)",
    ),
    (
      "Reduce[x^2+y^2>=1||x>3,{x,y},Reals]",
      "x <= -1 || (Inequality[-1, Less, x, LessEqual, 1] && (y <= -Sqrt[1 - x^2] || y >= Sqrt[1 - x^2])) || x > 1",
    ),
    (
      "Reduce[(x^2+y^2-1)(x^2+y^2-4)>=0,{x,y},Reals]",
      "x < -2 || (Inequality[-2, LessEqual, x, Less, -1] && (y <= -Sqrt[4 - x^2] || y >= Sqrt[4 - x^2])) || (x == -1 && (y <= -Sqrt[3] || y == 0 || y >= Sqrt[3])) || (Inequality[-1, Less, x, Less, 1] && (y <= -Sqrt[4 - x^2] || Inequality[-Sqrt[1 - x^2], LessEqual, y, LessEqual, Sqrt[1 - x^2]] || y >= Sqrt[4 - x^2])) || (x == 1 && (y <= -Sqrt[3] || y == 0 || y >= Sqrt[3])) || (Inequality[1, Less, x, LessEqual, 2] && (y <= -Sqrt[4 - x^2] || y >= Sqrt[4 - x^2])) || x > 2",
    ),
  ]);
}

#[test]
fn polynomial_inequalities_3() {
  check(&[
    (
      "Reduce[(x^2+y^2-1)(x^2+y^2-4)<=0,{x,y},Reals]",
      "(x == -2 && y == 0) || (Inequality[-2, Less, x, Less, -1] && Inequality[-Sqrt[4 - x^2], LessEqual, y, LessEqual, Sqrt[4 - x^2]]) || (Inequality[-1, LessEqual, x, LessEqual, 1] && (Inequality[-Sqrt[4 - x^2], LessEqual, y, LessEqual, -Sqrt[1 - x^2]] || Inequality[Sqrt[1 - x^2], LessEqual, y, LessEqual, Sqrt[4 - x^2]])) || (Inequality[1, Less, x, Less, 2] && Inequality[-Sqrt[4 - x^2], LessEqual, y, LessEqual, Sqrt[4 - x^2]]) || (x == 2 && y == 0)",
    ),
    (
      "Reduce[y^2(x^2-1)>=0,{x,y},Reals]",
      "x <= -1 || (Inequality[-1, Less, x, Less, 1] && y == 0) || x >= 1",
    ),
    (
      "Reduce[y(x-1)>=0,{x,y},Reals]",
      "(x < 1 && y <= 0) || x == 1 || (x > 1 && y >= 0)",
    ),
    (
      "Reduce[y(x^2-1)>=0,{x,y},Reals]",
      "(x < -1 && y >= 0) || x == -1 || (Inequality[-1, Less, x, Less, 1] && y <= 0) || x == 1 || (x > 1 && y >= 0)",
    ),
    (
      "Reduce[x^2+y^2>=1&&y>0,{x,y},Reals]",
      "(x <= -1 && y > 0) || (Inequality[-1, Less, x, Less, 1] && y >= Sqrt[1 - x^2]) || (x >= 1 && y > 0)",
    ),
    (
      "Reduce[x^2+y^2>=1&&y^2<4,{x,y},Reals]",
      "(x < -1 && Inequality[-2, Less, y, Less, 2]) || (Inequality[-1, LessEqual, x, LessEqual, 1] && (Inequality[-2, Less, y, LessEqual, -Sqrt[1 - x^2]] || Inequality[Sqrt[1 - x^2], LessEqual, y, Less, 2])) || (x > 1 && Inequality[-2, Less, y, Less, 2])",
    ),
    (
      "Reduce[x^2+y^2>=1&&y^2<=1,{x,y},Reals]",
      "(x < -1 && Inequality[-1, LessEqual, y, LessEqual, 1]) || (Inequality[-1, LessEqual, x, Less, 0] && (Inequality[-1, LessEqual, y, LessEqual, -Sqrt[1 - x^2]] || Inequality[Sqrt[1 - x^2], LessEqual, y, LessEqual, 1])) || (x == 0 && (y == -1 || y == 1)) || (Inequality[0, Less, x, LessEqual, 1] && (Inequality[-1, LessEqual, y, LessEqual, -Sqrt[1 - x^2]] || Inequality[Sqrt[1 - x^2], LessEqual, y, LessEqual, 1])) || (x > 1 && Inequality[-1, LessEqual, y, LessEqual, 1])",
    ),
    (
      "Reduce[x^2+y^2>=1&&x^2<9,{x,y},Reals]",
      "Inequality[-3, Less, x, Less, -1] || (Inequality[-1, LessEqual, x, LessEqual, 1] && (y <= -Sqrt[1 - x^2] || y >= Sqrt[1 - x^2])) || Inequality[1, Less, x, Less, 3]",
    ),
    (
      "Reduce[x^4+y^2>=1,{x,y},Reals]",
      "x < -1 || (Inequality[-1, LessEqual, x, LessEqual, 1] && (y <= -Sqrt[1 - x^4] || y >= Sqrt[1 - x^4])) || x > 1",
    ),
    (
      "Reduce[x^2+x^4+y^2>=2,{x,y},Reals]",
      "x < -1 || (Inequality[-1, LessEqual, x, LessEqual, 1] && (y <= -Sqrt[2 - x^2 - x^4] || y >= Sqrt[2 - x^2 - x^4])) || x > 1",
    ),
    (
      "Reduce[4x^2+y^2>=1,{x,y},Reals]",
      "x < -1/2 || (Inequality[-1/2, LessEqual, x, LessEqual, 1/2] && (y <= -Sqrt[1 - 4*x^2] || y >= Sqrt[1 - 4*x^2])) || x > 1/2",
    ),
    (
      "Reduce[x^2+y^2>=2,{x,y},Reals]",
      "x < -Sqrt[2] || (Inequality[-Sqrt[2], LessEqual, x, LessEqual, Sqrt[2]] && (y <= -Sqrt[2 - x^2] || y >= Sqrt[2 - x^2])) || x > Sqrt[2]",
    ),
    (
      "Reduce[x^2+y^2>=2x,{x,y},Reals]",
      "x <= 0 || (Inequality[0, Less, x, LessEqual, 2] && (y <= -Sqrt[2*x - x^2] || y >= Sqrt[2*x - x^2])) || x > 2",
    ),
    (
      "Reduce[(x-1)^2+y^2>=1,{x,y},Reals]",
      "x <= 0 || (Inequality[0, Less, x, LessEqual, 2] && (y <= -Sqrt[2*x - x^2] || y >= Sqrt[2*x - x^2])) || x > 2",
    ),
    (
      "Reduce[(x-1)^2+(y-2)^2>=1,{x,y},Reals]",
      "x <= 0 || (Inequality[0, Less, x, Less, 2] && (y <= 2 - Sqrt[2*x - x^2] || y >= 2 + Sqrt[2*x - x^2])) || x >= 2",
    ),
    (
      "Reduce[y>x^2&&y>x,{x,y},Reals]",
      "(x <= 0 && y > x^2) || (Inequality[0, Less, x, LessEqual, 1] && y > x) || (x > 1 && y > x^2)",
    ),
    (
      "Reduce[y>x^2&&y>x+2,{x,y},Reals]",
      "(x <= -1 && y > x^2) || (Inequality[-1, Less, x, LessEqual, 2] && y > 2 + x) || (x > 2 && y > x^2)",
    ),
    (
      "Reduce[y>=x^2&&y>=x+1,{x,y},Reals]",
      "(x <= (1 - Sqrt[5])/2 && y >= x^2) || (Inequality[(1 - Sqrt[5])/2, Less, x, LessEqual, (1 + Sqrt[5])/2] && y >= 1 + x) || (x > (1 + Sqrt[5])/2 && y >= x^2)",
    ),
    (
      "Reduce[y>x^2-2x&&y>0,{x,y},Reals]",
      "(x <= 0 && y > -2*x + x^2) || (Inequality[0, Less, x, LessEqual, 2] && y > 0) || (x > 2 && y > -2*x + x^2)",
    ),
    (
      "Reduce[y>x^2-1&&y>0,{x,y},Reals]",
      "(x < -1 && y > -1 + x^2) || (Inequality[-1, LessEqual, x, LessEqual, 1] && y > 0) || (x > 1 && y > -1 + x^2)",
    ),
    (
      "Reduce[y>x^2&&y>2,{x,y},Reals]",
      "(x < -Sqrt[2] && y > x^2) || (Inequality[-Sqrt[2], LessEqual, x, LessEqual, Sqrt[2]] && y > 2) || (x > Sqrt[2] && y > x^2)",
    ),
    (
      "Reduce[y>x^2&&y>1&&y<4,{x,y},Reals]",
      "(Inequality[-2, Less, x, Less, -1] && Inequality[x^2, Less, y, Less, 4]) || (Inequality[-1, LessEqual, x, LessEqual, 1] && Inequality[1, Less, y, Less, 4]) || (Inequality[1, Less, x, Less, 2] && Inequality[x^2, Less, y, Less, 4])",
    ),
    (
      "Reduce[y^2>x^2-1&&y>0,{x,y},Reals]",
      "(x < -1 && y > Sqrt[-1 + x^2]) || (Inequality[-1, LessEqual, x, LessEqual, 1] && y > 0) || (x > 1 && y > Sqrt[-1 + x^2])",
    ),
    (
      "Reduce[y^2>=x^2-1&&y>0,{x,y},Reals]",
      "(x < -1 && y >= Sqrt[-1 + x^2]) || (Inequality[-1, LessEqual, x, LessEqual, 1] && y > 0) || (x > 1 && y >= Sqrt[-1 + x^2])",
    ),
    (
      "Reduce[y>=x^2-1&&y>=1-x^2,{x,y},Reals]",
      "(x < -1 && y >= -1 + x^2) || (Inequality[-1, LessEqual, x, LessEqual, 1] && y >= 1 - x^2) || (x > 1 && y >= -1 + x^2)",
    ),
    (
      "Reduce[y>x^4&&y>x^2,{x,y},Reals]",
      "(x < -1 && y > x^4) || (Inequality[-1, LessEqual, x, LessEqual, 1] && y > x^2) || (x > 1 && y > x^4)",
    ),
    (
      "Reduce[y>Abs[x]&&y>1,{x,y},Reals]",
      "(x <= -1 && y > -x) || (Inequality[-1, Less, x, LessEqual, 1] && y > 1) || (x > 1 && y > x)",
    ),
    (
      "Reduce[x^2+y^2>=1&&z>0,{x,y,z},Reals]",
      "(x < -1 || (Inequality[-1, LessEqual, x, LessEqual, 1] && (y <= -Sqrt[1 - x^2] || y >= Sqrt[1 - x^2])) || x > 1) && z > 0",
    ),
    (
      "Reduce[b^2 x^2>=1+x,{b,x},Reals]",
      "(b < 0 && (x <= 1/(2*b^2) - Sqrt[(1 + 4*b^2)/b^4]/2 || x >= 1/(2*b^2) + Sqrt[(1 + 4*b^2)/b^4]/2)) || (b == 0 && x <= -1) || (b > 0 && (x <= 1/(2*b^2) - Sqrt[(1 + 4*b^2)/b^4]/2 || x >= 1/(2*b^2) + Sqrt[(1 + 4*b^2)/b^4]/2))",
    ),
    (
      "Reduce[p^2+q^2<9&&p>1,{p,q},Reals]",
      "Inequality[1, Less, p, Less, 3] && Inequality[-Sqrt[9 - p^2], Less, q, Less, Sqrt[9 - p^2]]",
    ),
    (
      "Reduce[x^2+4y^2<=4,{x,y},Reals]",
      "(x == -2 && y == 0) || (Inequality[-2, Less, x, Less, 2] && Inequality[-1/2*Sqrt[4 - x^2], LessEqual, y, LessEqual, Sqrt[4 - x^2]/2]) || (x == 2 && y == 0)",
    ),
    (
      "Reduce[y>x^2+1||x<0,{x,y},Reals]",
      "x < 0 || (x >= 0 && y > 1 + x^2)",
    ),
    (
      "Reduce[y^2-x^2>=4,{x,y},Reals]",
      "y <= -Sqrt[4 + x^2] || y >= Sqrt[4 + x^2]",
    ),
    (
      "Reduce[x y>2&&x+y<4,{x,y},Reals]",
      "(x < 0 && y < 2/x) || (Inequality[2 - Sqrt[2], Less, x, Less, 2 + Sqrt[2]] && Inequality[2/x, Less, y, Less, 4 - x])",
    ),
    (
      "Reduce[x y>=2&&x+y<=3,{x,y},Reals]",
      "(x < 0 && y <= 2/x) || (x == 1 && y == 2) || (Inequality[1, Less, x, Less, 2] && Inequality[2/x, LessEqual, y, LessEqual, 3 - x]) || (x == 2 && y == 1)",
    ),
    (
      "Reduce[y<2x+1&&y>x^2-2,{x,y},Reals]",
      "Inequality[-1, Less, x, Less, 3] && Inequality[-2 + x^2, Less, y, Less, 1 + 2*x]",
    ),
    (
      "Reduce[y<=2x+1&&y>=x^2-2,{x,y},Reals]",
      "(x == -1 && y == -1) || (Inequality[-1, Less, x, Less, 3] && Inequality[-2 + x^2, LessEqual, y, LessEqual, 1 + 2*x]) || (x == 3 && y == 7)",
    ),
    (
      "Reduce[1<x^2+y^2<9&&y>0,{x,y},Reals]",
      "(Inequality[-3, Less, x, Less, -1] && Inequality[0, Less, y, Less, Sqrt[9 - x^2]]) || (Inequality[-1, LessEqual, x, LessEqual, 1] && Inequality[Sqrt[1 - x^2], Less, y, Less, Sqrt[9 - x^2]]) || (Inequality[1, Less, x, Less, 3] && Inequality[0, Less, y, Less, Sqrt[9 - x^2]])",
    ),
    (
      "Reduce[x^2+y^2<1&&(x+1)^2+y^2<1,{x,y},Reals]",
      "(Inequality[-1, Less, x, LessEqual, -1/2] && Inequality[-Sqrt[1 - x^2], Less, y, Less, Sqrt[1 - x^2]]) || (Inequality[-1/2, Less, x, Less, 0] && Inequality[-Sqrt[-2*x - x^2], Less, y, Less, Sqrt[-2*x - x^2]])",
    ),
    (
      "Reduce[Abs[x+y]<=2,{x,y},Reals]",
      "Inequality[-2 - x, LessEqual, y, LessEqual, 2 - x]",
    ),
    (
      "Reduce[Abs[x]+Abs[y]<=1,{x,y},Reals]",
      "(x == -1 && y == 0) || (Inequality[-1, Less, x, LessEqual, 0] && Inequality[-1 - x, LessEqual, y, LessEqual, 1 + x]) || (Inequality[0, Less, x, Less, 1] && Inequality[-1 + x, LessEqual, y, LessEqual, 1 - x]) || (x == 1 && y == 0)",
    ),
    (
      "Reduce[Abs[x]<1&&Abs[y]<2,{x,y},Reals]",
      "Inequality[-1, Less, x, Less, 1] && Inequality[-2, Less, y, Less, 2]",
    ),
    (
      "Reduce[y/x>2,{x,y},Reals]",
      "(x < 0 && y < 2*x) || (x > 0 && y > 2*x)",
    ),
    (
      "Reduce[y/x<=2,{x,y},Reals]",
      "(x < 0 && y >= 2*x) || (x > 0 && y <= 2*x)",
    ),
    (
      "Reduce[(y-1)/(x-2)>0,{x,y},Reals]",
      "(x < 2 && y < 1) || (x > 2 && y > 1)",
    ),
    (
      "Reduce[x/(x+y)>1,{x,y},Reals]",
      "(x < 0 && Inequality[0, Less, y, Less, -x]) || (x > 0 && Inequality[-x, Less, y, Less, 0])",
    ),
    (
      "Reduce[y>1/x&&x>0&&y<2,{x,y},Reals]",
      "x > 1/2 && Inequality[x^(-1), Less, y, Less, 2]",
    ),
    (
      "Reduce[x^2 y^2<1,{x,y},Reals]",
      "(x < 0 && Inequality[-Sqrt[x^(-2)], Less, y, Less, Sqrt[x^(-2)]]) || x == 0 || (x > 0 && Inequality[-Sqrt[x^(-2)], Less, y, Less, Sqrt[x^(-2)]])",
    ),
    (
      "Reduce[x^2 y^2>=4,{x,y},Reals]",
      "(x < 0 && (y <= -2*Sqrt[x^(-2)] || y >= 2*Sqrt[x^(-2)])) || (x > 0 && (y <= -2*Sqrt[x^(-2)] || y >= 2*Sqrt[x^(-2)]))",
    ),
    (
      "Reduce[x^2-3x y+y^2<0,{x,y},Reals]",
      "(x < 0 && Inequality[(3*x)/2 - (Sqrt[5]*Sqrt[x^2])/2, Less, y, Less, (3*x)/2 + (Sqrt[5]*Sqrt[x^2])/2]) || (x > 0 && Inequality[(3*x)/2 - (Sqrt[5]*Sqrt[x^2])/2, Less, y, Less, (3*x)/2 + (Sqrt[5]*Sqrt[x^2])/2])",
    ),
    ("Reduce[x^2-2x y+y^2<=0,{x,y},Reals]", "y == x"),
    (
      "Reduce[x^2+2x y+3y^2<=4,{x,y},Reals]",
      "(x == -Sqrt[6] && y == Sqrt[2/3]) || (Inequality[-Sqrt[6], Less, x, Less, Sqrt[6]] && Inequality[-1/3*x - (Sqrt[2]*Sqrt[6 - x^2])/3, LessEqual, y, LessEqual, -1/3*x + (Sqrt[2]*Sqrt[6 - x^2])/3]) || (x == Sqrt[6] && y == -Sqrt[2/3])",
    ),
    (
      "Reduce[k x^2+1>0,{k,x},Reals]",
      "(k < 0 && Inequality[-Sqrt[-k^(-1)], Less, x, Less, Sqrt[-k^(-1)]]) || k >= 0",
    ),
    (
      "Reduce[x^2+k>0,{k,x},Reals]",
      "(k <= 0 && (x < -Sqrt[-k] || x > Sqrt[-k])) || k > 0",
    ),
    (
      "Reduce[x^2-2k x+1<0,{k,x},Reals]",
      "(k < -1 && Inequality[k - Sqrt[-1 + k^2], Less, x, Less, k + Sqrt[-1 + k^2]]) || (k > 1 && Inequality[k - Sqrt[-1 + k^2], Less, x, Less, k + Sqrt[-1 + k^2]])",
    ),
    (
      "Reduce[x^2+k x<0,{k,x},Reals]",
      "(k < 0 && Inequality[0, Less, x, Less, -k]) || (k > 0 && Inequality[-k, Less, x, Less, 0])",
    ),
    (
      "Reduce[k x+1>0,x,Reals]",
      "(k < 0 && x < -k^(-1)) || k == 0 || (k > 0 && x > -k^(-1))",
    ),
    (
      "Reduce[x^2<k x,x,Reals]",
      "(k < 0 && Inequality[k, Less, x, Less, 0]) || (k > 0 && Inequality[0, Less, x, Less, k])",
    ),
    (
      "Reduce[y<x+1&&y>x-1,{x,y},Reals]",
      "Inequality[-1 + x, Less, y, Less, 1 + x]",
    ),
    (
      "Reduce[y<x+1&&y>x-1&&x>0,{x,y},Reals]",
      "x > 0 && Inequality[-1 + x, Less, y, Less, 1 + x]",
    ),
    (
      "Reduce[x>0&&y>0&&x y<1,{x,y},Reals]",
      "x > 0 && Inequality[0, Less, y, Less, x^(-1)]",
    ),
    (
      "Reduce[x>=1&&y>=1&&x y<=4,{x,y},Reals]",
      "(Inequality[1, LessEqual, x, Less, 4] && Inequality[1, LessEqual, y, LessEqual, 4/x]) || (x == 4 && y == 1)",
    ),
    (
      "Reduce[y>=0&&y<=1&&x>=y,{x,y},Reals]",
      "(x == 0 && y == 0) || (Inequality[0, Less, x, LessEqual, 1] && Inequality[0, LessEqual, y, LessEqual, x]) || (x > 1 && Inequality[0, LessEqual, y, LessEqual, 1])",
    ),
    (
      "Reduce[0<=y<=x<=1,{x,y},Reals]",
      "(x == 0 && y == 0) || (Inequality[0, Less, x, LessEqual, 1] && Inequality[0, LessEqual, y, LessEqual, x])",
    ),
    (
      "Reduce[0<=x<=y<=1,{x,y},Reals]",
      "(Inequality[0, LessEqual, x, Less, 1] && Inequality[x, LessEqual, y, LessEqual, 1]) || (x == 1 && y == 1)",
    ),
    (
      "Reduce[0<x<y<z<1,{x,y,z},Reals]",
      "Inequality[0, Less, x, Less, 1] && Inequality[x, Less, y, Less, 1] && Inequality[y, Less, z, Less, 1]",
    ),
    (
      "Reduce[x+y+z==1&&x>0&&y>0&&z>0,{x,y,z},Reals]",
      "Inequality[0, Less, x, Less, 1] && Inequality[0, Less, y, Less, 1 - x] && z == 1 - x - y",
    ),
    (
      "Reduce[x^2+y^2==z&&z<1,{x,y,z},Reals]",
      "Inequality[-1, Less, x, Less, 1] && Inequality[-Sqrt[1 - x^2], Less, y, Less, Sqrt[1 - x^2]] && z == x^2 + y^2",
    ),
    (
      "Reduce[x+y==3&&x y>2,{x,y},Reals]",
      "Inequality[1, Less, x, Less, 2] && y == 3 - x",
    ),
    (
      "Reduce[x^2+y^2==4&&x+y>0,{x,y},Reals]",
      "(Inequality[-Sqrt[2], Less, x, LessEqual, Sqrt[2]] && y == Sqrt[4 - x^2]) || (Inequality[Sqrt[2], Less, x, Less, 2] && (y == -Sqrt[4 - x^2] || y == Sqrt[4 - x^2])) || (x == 2 && y == 0)",
    ),
    (
      "Reduce[x-y^2==0&&y>x,{x,y},Reals]",
      "Inequality[0, Less, x, Less, 1] && y == Sqrt[x]",
    ),
    ("Reduce[x!=y,{x,y},Reals]", "y < x || y > x"),
    (
      "Reduce[x y!=0,{x,y},Reals]",
      "(x < 0 && (y < 0 || y > 0)) || (x > 0 && (y < 0 || y > 0))",
    ),
    (
      "Reduce[x^2+y^2!=0,{x,y},Reals]",
      "x < 0 || (x == 0 && (y < 0 || y > 0)) || x > 0",
    ),
    ("Reduce[Not[x>y],{x,y},Reals]", "y >= x"),
    (
      "Reduce[Implies[x>0,y>0],{x,y},Reals]",
      "x <= 0 || (x > 0 && y > 0)",
    ),
    (
      "Reduce[Xor[x>0,y>0],{x,y},Reals]",
      "(x <= 0 && y > 0) || (x > 0 && y <= 0)",
    ),
    ("Reduce[x>y&&x<y,{x,y},Reals]", "False"),
    ("Reduce[x>=y&&x<=y&&x>1,{x,y},Reals]", "x > 1 && y == x"),
    (
      "Reduce[x>1&&x+y>1&&y<5,{x,y},Reals]",
      "x > 1 && Inequality[1 - x, Less, y, Less, 5]",
    ),
  ]);
}

#[test]
fn polynomial_inequalities_4() {
  check(&[
    (
      "Reduce[x^2>y&&y>4,{x,y},Reals]",
      "(x < -2 && Inequality[4, Less, y, Less, x^2]) || (x > 2 && Inequality[4, Less, y, Less, x^2])",
    ),
    (
      "Reduce[x^2>y&&y>4,{y,x},Reals]",
      "y > 4 && (x < -Sqrt[y] || x > Sqrt[y])",
    ),
    ("Reduce[2x+3y>6,{x,y},Reals]", "y > (6 - 2*x)/3"),
    (
      "Reduce[2x+3y>6&&x-y<1,{x,y},Reals]",
      "(x <= 9/5 && y > (6 - 2*x)/3) || (x > 9/5 && y > -1 + x)",
    ),
    ("Reduce[x+y<z,{x,y,z},Reals]", "z > x + y"),
    ("Reduce[x<2y,{x,y},Reals]", "y > x/2"),
    (
      "Reduce[x^2+y^2<2y,{x,y},Reals]",
      "Inequality[-1, Less, x, Less, 1] && Inequality[1 - Sqrt[1 - x^2], Less, y, Less, 1 + Sqrt[1 - x^2]]",
    ),
    (
      "Reduce[x>1||a^2<4,x]",
      "x > 1 || Inequality[-2, Less, a, Less, 2]",
    ),
    ("Reduce[x>1||y>2,{x,y},Reals]", "(x <= 1 && y > 2) || x > 1"),
    (
      "Reduce[x^2<a,x]",
      "a > 0 && Inequality[-Sqrt[a], Less, x, Less, Sqrt[a]]",
    ),
    (
      "Reduce[a x>1,x]",
      "(a < 0 && x < a^(-1)) || (a > 0 && x > a^(-1))",
    ),
    (
      "Reduce[x^2+y^2>=1&&z<0,{x,y,z},Reals]",
      "(x < -1 || (Inequality[-1, LessEqual, x, LessEqual, 1] && (y <= -Sqrt[1 - x^2] || y >= Sqrt[1 - x^2])) || x > 1) && z < 0",
    ),
    (
      "Reduce[x y>0,{x,y}]",
      "(x < 0 && y < 0) || (x > 0 && y > 0)",
    ),
  ]);
}

#[test]
fn messages_for_polynomial_inequalities() {
  check_messages(&[]);
}

#[test]
fn exact_expectations() {
  check(&[
    (
      "Expectation[Exp[x],x\\[Distributed]ExponentialDistribution[2]]",
      "2",
    ),
    (
      "Expectation[Exp[2x],x\\[Distributed]ExponentialDistribution[1]]",
      "-1",
    ),
    (
      "Expectation[3 Exp[2x+1],x\\[Distributed]PoissonDistribution[2]]",
      "3*E^(-1 + 2*E^2)",
    ),
    (
      "Expectation[Exp[x]+x,x\\[Distributed]PoissonDistribution[m]]",
      "E^((-1 + E)*m) + m",
    ),
    (
      "Expectation[Exp[x],x\\[Distributed]GammaDistribution[2,3]]",
      "1/4",
    ),
    (
      "Expectation[Exp[x],x\\[Distributed]GammaDistribution[2,1/3]]",
      "9/4",
    ),
    (
      "Expectation[Exp[t x],x\\[Distributed]GammaDistribution[a,b]]",
      "(1 - b*t)^(-a)",
    ),
    (
      "Expectation[Exp[-x],x\\[Distributed]ChiSquareDistribution[k]]",
      "3^(-1/2*k)",
    ),
    (
      "Expectation[Exp[x],x\\[Distributed]LaplaceDistribution[m,b]]",
      "E^m/(1 - b^2)",
    ),
    (
      "Expectation[Exp[x],x\\[Distributed]GeometricDistribution[p]]",
      "p/(1 + E*(-1 + p))",
    ),
    (
      "Expectation[2^x,x\\[Distributed]GeometricDistribution[1/3]]",
      "-1",
    ),
    (
      "Expectation[(1/2)^x,x\\[Distributed]GeometricDistribution[1/3]]",
      "1/2",
    ),
    (
      "Expectation[2^x,x\\[Distributed]PoissonDistribution[3]]",
      "E^3",
    ),
    (
      "Expectation[Exp[x],x\\[Distributed]BinomialDistribution[3,1/2]]",
      "(1 + E)^3/8",
    ),
    (
      "Expectation[Exp[x],x\\[Distributed]BernoulliDistribution[1/3]]",
      "(2 + E)/3",
    ),
    (
      "Expectation[Exp[x],x\\[Distributed]NormalDistribution[]]",
      "Sqrt[E]",
    ),
    (
      "Expectation[2^x,x\\[Distributed]NormalDistribution[]]",
      "E^(Log[2]^2/2)",
    ),
    (
      "Expectation[Exp[x],x\\[Distributed]NormalDistribution[1,2]]",
      "E^3",
    ),
    (
      "Expectation[Exp[I x],x\\[Distributed]NormalDistribution[]]",
      "1/Sqrt[E]",
    ),
    (
      "Expectation[Sin[x],x\\[Distributed]NormalDistribution[]]",
      "0",
    ),
    (
      "Expectation[Cos[x],x\\[Distributed]NormalDistribution[m,s]]",
      "Cos[m]/E^(s^2/2)",
    ),
    (
      "Expectation[Cos[x],x\\[Distributed]ExponentialDistribution[l]]",
      "l^2/(1 + l^2)",
    ),
    (
      "Expectation[Sin[x],x\\[Distributed]ExponentialDistribution[2]]",
      "2/5",
    ),
    (
      "Expectation[Log[x],x\\[Distributed]ExponentialDistribution[1]]",
      "-EulerGamma",
    ),
    (
      "Expectation[Sqrt[x],x\\[Distributed]ExponentialDistribution[1]]",
      "Sqrt[Pi]/2",
    ),
    (
      "Expectation[Sqrt[x],x\\[Distributed]ExponentialDistribution[l]]",
      "Sqrt[Pi]/(2*Sqrt[l])",
    ),
    (
      "Expectation[Abs[x],x\\[Distributed]NormalDistribution[]]",
      "Sqrt[2/Pi]",
    ),
    (
      "Expectation[Abs[x],x\\[Distributed]NormalDistribution[0,s]]",
      "Sqrt[2/Pi]*s",
    ),
    (
      "Expectation[Max[x,0],x\\[Distributed]NormalDistribution[]]",
      "1/Sqrt[2*Pi]",
    ),
    (
      "Expectation[x Exp[-x],x\\[Distributed]ExponentialDistribution[l]]",
      "l/(1 + l)^2",
    ),
    (
      "Expectation[x^k,x\\[Distributed]ExponentialDistribution[l]]",
      "Gamma[1 + k]/l^k",
    ),
    (
      "Expectation[1/(1+x),x\\[Distributed]UniformDistribution[]]",
      "Log[2]",
    ),
    (
      "Expectation[Log[x],x\\[Distributed]UniformDistribution[]]",
      "-1",
    ),
    (
      "Expectation[1/x,x\\[Distributed]DiscreteUniformDistribution[{1,4}]]",
      "25/48",
    ),
    (
      "Expectation[x!,x\\[Distributed]PoissonDistribution[1/2]]",
      "2/Sqrt[E]",
    ),
    (
      "Expectation[(-1)^x,x\\[Distributed]PoissonDistribution[m]]",
      "E^(-2*m)",
    ),
    (
      "Expectation[x (x-1),x\\[Distributed]PoissonDistribution[m]]",
      "m^2",
    ),
    (
      "Expectation[Exp[-x^2],x\\[Distributed]NormalDistribution[]]",
      "1/Sqrt[3]",
    ),
    (
      "Expectation[f[x],x\\[Distributed]PoissonDistribution[m]]",
      "Expectation[f[x], Distributed[x, PoissonDistribution[m]]]",
    ),
    (
      "Expectation[f[x],x\\[Distributed]BernoulliDistribution[p]]",
      "(1 - p)*f[0] + p*f[1]",
    ),
    (
      "Expectation[x,x\\[Distributed]CauchyDistribution[0,1]]",
      "Expectation[x, Distributed[x, CauchyDistribution[0, 1]]]",
    ),
    (
      "Expectation[a^x,x\\[Distributed]PoissonDistribution[m]]",
      "E^((-1 + a)*m)",
    ),
    (
      "Expectation[Exp[x],x\\[Distributed]PoissonDistribution[2]]",
      "E^(2*(-1 + E))",
    ),
    (
      "Expectation[Exp[2x],x\\[Distributed]PoissonDistribution[3]]",
      "E^(3*(-1 + E^2))",
    ),
    (
      "Expectation[Exp[x+1],x\\[Distributed]PoissonDistribution[m]]",
      "E^(1 + (-1 + E)*m)",
    ),
    (
      "Expectation[Exp[x],x\\[Distributed]PoissonDistribution[1/2]]",
      "E^((-1 + E)/2)",
    ),
    (
      "Expectation[2^x,x\\[Distributed]DiscreteUniformDistribution[{1,3}]]",
      "14/3",
    ),
    (
      "Expectation[Exp[2x],x\\[Distributed]DiscreteUniformDistribution[{0,4}]]",
      "(1 + E^2 + E^4 + E^6 + E^8)/5",
    ),
    (
      "Expectation[x^k,x\\[Distributed]GammaDistribution[a,b]]",
      "(b^k*Gamma[a + k])/Gamma[a]",
    ),
    (
      "Expectation[x^k,x\\[Distributed]UniformDistribution[]]",
      "(1 + k)^(-1)",
    ),
    (
      "Expectation[x^n,x\\[Distributed]ExponentialDistribution[2]]",
      "Gamma[1 + n]/2^n",
    ),
    (
      "Expectation[x,x\\[Distributed]TruncatedDistribution[{0,2},UniformDistribution[{0,4}]]]",
      "1",
    ),
    (
      "Expectation[x^2,x\\[Distributed]TruncatedDistribution[{0,1},ExponentialDistribution[1]]]",
      "(-5 + 2*E)/(-1 + E)",
    ),
    (
      "Expectation[x,x\\[Distributed]TruncatedDistribution[{0,Infinity},NormalDistribution[]]]",
      "Sqrt[2/Pi]",
    ),
    (
      "Expectation[Exp[2x],x\\[Distributed]UniformDistribution[{a,b}]]",
      "(E^(2*a) - E^(2*b))/(2*a - 2*b)",
    ),
    (
      "Expectation[Exp[t x],x\\[Distributed]UniformDistribution[{a,b}]]",
      "(E^(a*t) - E^(b*t))/(a*t - b*t)",
    ),
    (
      "Expectation[Exp[-x],x\\[Distributed]UniformDistribution[{0,2}]]",
      "(1 - E^(-2))/2",
    ),
    (
      "Expectation[Sin[x],x\\[Distributed]NormalDistribution[m,s]]",
      "Sin[m]/E^(s^2/2)",
    ),
    (
      "Expectation[Log[x],x\\[Distributed]GammaDistribution[a,b]]",
      "Log[b] + PolyGamma[0, a]",
    ),
    (
      "Expectation[Log[x],x\\[Distributed]LogNormalDistribution[m,s]]",
      "m",
    ),
    (
      "Expectation[1/x,x\\[Distributed]LogNormalDistribution[m,s]]",
      "E^(-m + s^2/2)",
    ),
    (
      "Expectation[x^3,x\\[Distributed]WeibullDistribution[a,b]]",
      "b^3*Gamma[1 + 3/a]",
    ),
    (
      "Expectation[Sqrt[x],x\\[Distributed]RayleighDistribution[s]]",
      "2^(1/4)*Sqrt[s]*Gamma[5/4]",
    ),
    (
      "Expectation[Abs[x-1],x\\[Distributed]NormalDistribution[1,2]]",
      "2*Sqrt[2/Pi]",
    ),
    (
      "Expectation[Abs[x],x\\[Distributed]LaplaceDistribution[0,b]]",
      "b",
    ),
    (
      "Expectation[x^2,x\\[Distributed]CauchyDistribution[0,1]]",
      "Expectation[x^2, Distributed[x, CauchyDistribution[0, 1]]]",
    ),
    (
      "Expectation[x^2,x\\[Distributed]StudentTDistribution[n]]",
      "Piecewise[{{n/(-2 + n), n > 2}}, Indeterminate]",
    ),
    (
      "Expectation[(x-m)^4,x\\[Distributed]NormalDistribution[m,s]]",
      "3*s^4",
    ),
    (
      "Expectation[(x-3)^2,x\\[Distributed]PoissonDistribution[3]]",
      "3",
    ),
    (
      "Expectation[x(x-1)(x-2),x\\[Distributed]PoissonDistribution[m]]",
      "m^3",
    ),
    (
      "Expectation[1/2^x,x\\[Distributed]GeometricDistribution[p]]",
      "(2*p)/(1 + p)",
    ),
    (
      "Expectation[Boole[x>2],x\\[Distributed]GeometricDistribution[p]]",
      "-(-1 + p)^3",
    ),
    (
      "Expectation[Min[x,1],x\\[Distributed]ExponentialDistribution[l]]",
      "(-1 + E^l)/(E^l*l)",
    ),
    (
      "Expectation[Max[x,1],x\\[Distributed]ExponentialDistribution[1]]",
      "(1 + E)/E",
    ),
    (
      "Expectation[Floor[x],x\\[Distributed]ExponentialDistribution[1]]",
      "Expectation[Floor[x], Distributed[x, ExponentialDistribution[1]]]",
    ),
    (
      "Expectation[x y,{x\\[Distributed]NormalDistribution[],y\\[Distributed]NormalDistribution[]}]",
      "0",
    ),
    (
      "Expectation[(x+y)^2,{x\\[Distributed]NormalDistribution[],y\\[Distributed]ExponentialDistribution[1]}]",
      "3",
    ),
    (
      "Expectation[Exp[x+y],{x\\[Distributed]NormalDistribution[],y\\[Distributed]PoissonDistribution[m]}]",
      "E^(1/2 + (-1 + E)*m)",
    ),
    (
      "Expectation[Sin[x],x\\[Distributed]NormalDistribution[0.,1.]]",
      "0.",
    ),
    (
      "Expectation[Exp[x],x\\[Distributed]NormalDistribution[1.,2.]]",
      "20.085536923187668",
    ),
  ]);
}

#[test]
fn exact_expectations_2() {
  check(&[
    (
      "HazardFunction[WeibullDistribution[1/2,1],x]",
      "Piecewise[{{1/(2*Sqrt[x]), x > 0}}, 0]",
    ),
    (
      "HazardFunction[LogisticDistribution[m,b],x]",
      "1/(b*(1 + E^((m - x)/b)))",
    ),
    (
      "HazardFunction[GeometricDistribution[p],x]",
      "Piecewise[{{p, x >= 0}}, 0]",
    ),
    ("HazardFunction[WeibullDistribution[2,3],1]", "2/9"),
    ("HazardFunction[GumbelDistribution[],x]", "E^x"),
    (
      "HazardFunction[NormalDistribution[m,s],x]",
      "Sqrt[2/Pi]/(E^((-m + x)^2/(2*s^2))*s*Erfc[(-m + x)/(Sqrt[2]*s)])",
    ),
    (
      "CylindricalDecomposition[(a > b + 1 && b < 3 && c > a) || (a < -5 && c == 2), {a, b, c}]",
      "(a < -5 && ((b < -1 + a && c > a) || (b >= -1 + a && c == 2))) || (Inequality[-5, LessEqual, a, LessEqual, 4] && b < -1 + a && c > a) || (a > 4 && b < 3 && c > a)",
    ),
    (
      "CylindricalDecomposition[a > b + 1 && b < 3 && c > a, {a, b, c}]",
      "(a <= 4 && b < -1 + a && c > a) || (a > 4 && b < 3 && c > a)",
    ),
    (
      "HazardFunction[WeibullDistribution[2,3],x]",
      "Piecewise[{{(2*x)/9, x > 0}}, 0]",
    ),
    (
      "HazardFunction[WeibullDistribution[a,b,c],x]",
      "Piecewise[{{(a*((-c + x)/b)^(-1 + a))/b, x > c}}, 0]",
    ),
    (
      "HazardFunction[LogisticDistribution[],x]",
      "(1 + E^(-x))^(-1)",
    ),
    (
      "HazardFunction[GompertzMakehamDistribution[a,b],x]",
      "Piecewise[{{a*b*E^(a*x), x >= 0}}, 0]",
    ),
    (
      "HazardFunction[RayleighDistribution[s],x]",
      "Piecewise[{{x/s^2, x > 0}}, 0]",
    ),
    (
      "Expectation[Exp[x],x\\[Distributed]PoissonDistribution[m]]",
      "E^((-1 + E)*m)",
    ),
    (
      "Expectation[Exp[2x],x\\[Distributed]PoissonDistribution[m]]",
      "E^((-1 + E^2)*m)",
    ),
    (
      "Expectation[2^x,x\\[Distributed]PoissonDistribution[m]]",
      "E^m",
    ),
    (
      "Expectation[Exp[x],x\\[Distributed]NormalDistribution[m,s]]",
      "E^(m + s^2/2)",
    ),
    (
      "Expectation[Exp[x],x\\[Distributed]BinomialDistribution[n,p]]",
      "(1 + (-1 + E)*p)^n",
    ),
    (
      "Expectation[Exp[x],x\\[Distributed]ExponentialDistribution[l]]",
      "l/(-1 + l)",
    ),
    (
      "Expectation[Exp[-x],x\\[Distributed]ExponentialDistribution[l]]",
      "l/(1 + l)",
    ),
    (
      "Expectation[Exp[t x],x\\[Distributed]PoissonDistribution[m]]",
      "E^((-1 + E^t)*m)",
    ),
    (
      "Expectation[Exp[t x],x\\[Distributed]NormalDistribution[m,s]]",
      "E^(m*t + (s^2*t^2)/2)",
    ),
    (
      "Expectation[Exp[-x],x\\[Distributed]GammaDistribution[a,b]]",
      "(1 + b)^(-a)",
    ),
    (
      "Expectation[2^x,x\\[Distributed]BinomialDistribution[n,p]]",
      "(1 + p)^n",
    ),
    (
      "Expectation[2^x,x\\[Distributed]GeometricDistribution[p]]",
      "p/(-1 + 2*p)",
    ),
    (
      "Expectation[Exp[x],x\\[Distributed]UniformDistribution[{a,b}]]",
      "(E^a - E^b)/(a - b)",
    ),
    (
      "Expectation[Exp[x],x\\[Distributed]BernoulliDistribution[p]]",
      "1 + (-1 + E)*p",
    ),
    (
      "Expectation[x Exp[x],x\\[Distributed]PoissonDistribution[m]]",
      "E^(1 - m + E*m)*m",
    ),
    (
      "Expectation[1/(x+1),x\\[Distributed]PoissonDistribution[m]]",
      "(-1 + E^m)/(E^m*m)",
    ),
    (
      "HistogramList[{1,2,3,4,5,6,7,8,9,10}]",
      "{{0, 5, 10, 15}, {4, 5, 1}}",
    ),
    ("HistogramList[{1,1,2}]", "{{0.5, 1.5, 2.5}, {2, 1}}"),
    ("HistogramList[{1,2,2,3,5},3]", "{{0, 2, 4, 6}, {1, 3, 1}}"),
    (
      "HistogramList[{1,2,2,3,5},{1}]",
      "{{0.5, 1.5, 2.5, 3.5, 4.5, 5.5}, {1, 2, 1, 0, 1}}",
    ),
    ("HistogramList[Range[20]]", "{{0, 10, 20, 30}, {9, 10, 1}}"),
    ("HistogramList[{0,1}]", "{{-0.5, 0.5, 1.5}, {1, 1}}"),
    ("HistogramList[{1,2,3,4,5}]", "{{0, 2, 4, 6}, {1, 2, 2}}"),
    (
      "Reduce[x^2+y^2<1&&x>y,{x,y},Reals]",
      "(Inequality[-(1/Sqrt[2]), Less, x, LessEqual, 1/Sqrt[2]] && Inequality[-Sqrt[1 - x^2], Less, y, Less, x]) || (Inequality[1/Sqrt[2], Less, x, Less, 1] && Inequality[-Sqrt[1 - x^2], Less, y, Less, Sqrt[1 - x^2]])",
    ),
    (
      "Reduce[x^2+y^2<1,{x,y},Reals]",
      "Inequality[-1, Less, x, Less, 1] && Inequality[-Sqrt[1 - x^2], Less, y, Less, Sqrt[1 - x^2]]",
    ),
    (
      "Reduce[x^2+y^2<=1&&x+y>=1,{x,y},Reals]",
      "(x == 0 && y == 1) || (Inequality[0, Less, x, Less, 1] && Inequality[1 - x, LessEqual, y, LessEqual, Sqrt[1 - x^2]]) || (x == 1 && y == 0)",
    ),
    (
      "Reduce[x^2+y^2==1&&x>y,{x,y},Reals]",
      "(Inequality[-(1/Sqrt[2]), Less, x, LessEqual, 1/Sqrt[2]] && y == -Sqrt[1 - x^2]) || (Inequality[1/Sqrt[2], Less, x, Less, 1] && (y == -Sqrt[1 - x^2] || y == Sqrt[1 - x^2])) || (x == 1 && y == 0)",
    ),
    (
      "Reduce[y>x^2&&y<1,{x,y},Reals]",
      "Inequality[-1, Less, x, Less, 1] && Inequality[x^2, Less, y, Less, 1]",
    ),
    (
      "Reduce[y>x^2&&y<x,{x,y},Reals]",
      "Inequality[0, Less, x, Less, 1] && Inequality[x^2, Less, y, Less, x]",
    ),
    (
      "Reduce[x y>1,{x,y},Reals]",
      "(x < 0 && y < x^(-1)) || (x > 0 && y > x^(-1))",
    ),
    (
      "Reduce[x+y>1&&x-y<2,{x,y},Reals]",
      "(x <= 3/2 && y > 1 - x) || (x > 3/2 && y > -2 + x)",
    ),
    ("Region[Disk[]]//RegionMeasure", "Pi"),
    ("Area[Triangle[{{0,0},{3,0},{0,4}}]]", "6"),
    ("Perimeter[Rectangle[{0,0},{2,3}]]", "10"),
    ("Volume[Cylinder[{{0,0,0},{0,0,h}},r]]", "Sqrt[h^2]*Pi*r^2"),
    ("RegionCentroid[Triangle[{{0,0},{3,0},{0,3}}]]", "{1, 1}"),
    ("ArcLength[{Cos[t],Sin[t]},{t,0,Pi}]", "Pi"),
    ("RegionDistance[Disk[],{3,4}]", "4"),
    ("RegionNearest[Line[{{0,0},{1,1}}],{1,0}]", "{1/2, 1/2}"),
    ("SurfaceArea[Ball[{0,0,0},r]]", "4*Pi*r^2"),
    (
      "CircumscribedBall[{{0,0},{1,0},{0,1}}]",
      "Ball[{1/2, 1/2}, 1/Sqrt[2]]",
    ),
    ("Insphere[{{0,0},{4,0},{0,3}}]", "Sphere[{1, 1}, 1]"),
    ("PlanarAngle[{0,0}->{{1,0},{0,1}}]", "Pi/2"),
    ("VectorAngle[{1,0},{1,1}]", "Pi/4"),
    (
      "CoordinateTransform[\"Cartesian\"->\"Polar\",{1,1}]",
      "{Sqrt[2], Pi/4}",
    ),
    ("FromPolarCoordinates[{2,Pi/3}]", "{1, Sqrt[3]}"),
    (
      "ToSphericalCoordinates[{1,1,1}]",
      "{Sqrt[3], ArcTan[Sqrt[2]], Pi/4}",
    ),
    (
      "RotationMatrix[Pi/6]",
      "{{Sqrt[3]/2, -1/2}, {1/2, Sqrt[3]/2}}",
    ),
    ("RotationTransform[Pi/2][{1,0}]", "{0, 1}"),
    ("TranslationTransform[{1,2}][{3,4}]", "{4, 6}"),
    ("ReflectionMatrix[{1,1}]", "{{0, -1}, {-1, 0}}"),
    ("AffineTransform[{{1,2},{3,4}}][{1,1}]", "{3, 7}"),
    ("Mean[{a,b,c}]", "(a + b + c)/3"),
    ("Variance[{1,2,3,4}]", "5/3"),
    ("StandardDeviation[{1,2,3}]", "1"),
    ("Median[{1,5,2,8}]", "7/2"),
    ("Quartiles[{1,2,3,4,5,6,7,8}]", "{5/2, 9/2, 13/2}"),
    ("Skewness[{1,2,5}]", "35/(13*Sqrt[26])"),
    ("Kurtosis[{1,2,5,9}]", "41381/24025"),
    ("Correlation[{1,2,3},{2,4,7}]", "(5*Sqrt[3/19])/2"),
    (
      "Covariance[{{1,2},{3,5},{4,4}}]",
      "{{7/3, 11/6}, {11/6, 7/3}}",
    ),
    ("GeometricMean[{1,2,4}]", "2"),
    ("HarmonicMean[{1,2,4}]", "12/7"),
    ("RootMeanSquare[{1,2,3}]", "Sqrt[14/3]"),
    ("TrimmedMean[{1,2,3,4,100},1/5]", "3"),
    ("MovingAverage[{1,2,3,4},2]", "{3/2, 5/2, 7/2}"),
    ("MovingMedian[{1,5,2,8},3]", "{2, 5}"),
  ]);
}

#[test]
fn exact_expectations_3() {
  check(&[
    ("ExponentialMovingAverage[{1,2,3},1/2]", "{1, 3/2, 9/4}"),
    ("BinCounts[{1,2,2,3,5},{0,6,2}]", "{1, 3, 1}"),
    ("Mean[BinomialDistribution[n,p]]", "n*p"),
    ("Variance[PoissonDistribution[m]]", "m"),
    (
      "PDF[NormalDistribution[m,s],x]",
      "1/(E^((-m + x)^2/(2*s^2))*Sqrt[2*Pi]*s)",
    ),
    (
      "CDF[ExponentialDistribution[l],x]",
      "Piecewise[{{1 - E^(-(l*x)), x >= 0}}, 0]",
    ),
    (
      "Expectation[x^2,x\\[Distributed]NormalDistribution[m,s]]",
      "m^2 + s^2",
    ),
    (
      "MomentGeneratingFunction[ExponentialDistribution[l],t]",
      "l/(l - t)",
    ),
    (
      "CharacteristicFunction[UniformDistribution[],t]",
      "((-I)*(-1 + E^(I*t)))/t",
    ),
    ("Moment[NormalDistribution[],4]", "3"),
    ("CentralMoment[PoissonDistribution[m],3]", "m"),
    (
      "HazardFunction[WeibullDistribution[a,b],x]",
      "Piecewise[{{(a*(x/b)^(-1 + a))/b, x > 0}}, 0]",
    ),
    (
      "SurvivalFunction[NormalDistribution[],x]",
      "Erfc[x/Sqrt[2]]/2",
    ),
    ("Entropy[{a,a,b}]", "(-2*Log[2])/3 + Log[3]"),
    ("InterpolatingPolynomial[{1,4,9},x]", "1 + (-1 + x)*(1 + x)"),
    ("BooleanConvert[a&&(b||c),\"DNF\"]", "(a && b) || (a && c)"),
    ("BooleanMinimize[(a&&b)||(a&&!b)]", "a"),
    ("SatisfiableQ[a&&!a]", "False"),
    ("SatisfiabilityInstances[a||b,{a,b}]", "{{True, True}}"),
    ("TautologyQ[a||!a]", "True"),
    ("LogicalExpand[(a||b)&&c]", "(a && c) || (b && c)"),
    ("FullSimplify[Implies[a,b]]", "Implies[a, b]"),
    ("BooleanTable[a&&b,{a,b}]", "{True, False, False, False}"),
    ("FindShortestPath[CycleGraph[6],1,4]", "{1, 2, 3, 4}"),
    (
      "GraphDistanceMatrix[PathGraph[Range[3]]]//Normal",
      "{{0, 1, 2}, {1, 0, 1}, {2, 1, 0}}",
    ),
    (
      "ChromaticPolynomial[CycleGraph[4],k]",
      "-3*k + 6*k^2 - 4*k^3 + k^4",
    ),
    ("TuttePolynomial[CycleGraph[3],{x,y}]", "x + x^2 + y"),
    ("VertexDegree[StarGraph[5]]", "{4, 1, 1, 1, 1}"),
    (
      "FindHamiltonianCycle[CompleteGraph[4]]",
      "{{UndirectedEdge[1, 2], UndirectedEdge[2, 3], UndirectedEdge[3, 4], UndirectedEdge[4, 1]}}",
    ),
    ("EulerianGraphQ[CycleGraph[4]]", "True"),
    (
      "KirchhoffMatrix[PathGraph[Range[3]]]//Normal",
      "{{1, -1, 0}, {-1, 2, -1}, {0, -1, 1}}",
    ),
    ("GraphDiameter[GridGraph[{3,3}]]", "4"),
    (
      "BetweennessCentrality[PathGraph[Range[4]]]",
      "{0., 2., 2., 0.}",
    ),
    ("FindMaximumFlow[{1->2,2->3},1,3]", "1"),
    ("TopologicalSort[{1->2,1->3,3->2}]", "{1, 3, 2}"),
    (
      "DateDifference[{2024,1,1},{2024,12,25}]",
      "Quantity[359, \"Days\"]",
    ),
    ("DayName[{2024,2,29}]", "Thursday"),
    ("DatePlus[{2024,1,31},{1,\"Month\"}]", "{2024, 2, 29}"),
    ("LeapYearQ[{1900}]", "False"),
  ]);
}

#[test]
fn messages_for_exact_expectations() {
  check_messages(&[]);
}

#[test]
fn derived_distributions() {
  check(&[
    (
      "Probability[x+y<1,{x\\[Distributed]ExponentialDistribution[1],y\\[Distributed]ExponentialDistribution[1]}]",
      "(-2 + E)/E",
    ),
    (
      "Probability[x>2y,{x\\[Distributed]ExponentialDistribution[1],y\\[Distributed]ExponentialDistribution[1]}]",
      "1/3",
    ),
    (
      "Probability[x>y,{x\\[Distributed]UniformDistribution[],y\\[Distributed]UniformDistribution[{0,2}]}]",
      "1/4",
    ),
    (
      "Probability[Abs[x-y]<1/2,{x\\[Distributed]UniformDistribution[],y\\[Distributed]UniformDistribution[]}]",
      "3/4",
    ),
    (
      "Probability[x+y+z<1,{x\\[Distributed]UniformDistribution[],y\\[Distributed]UniformDistribution[],z\\[Distributed]UniformDistribution[]}]",
      "1/6",
    ),
    (
      "Probability[x<y<z,{x\\[Distributed]UniformDistribution[],y\\[Distributed]UniformDistribution[],z\\[Distributed]UniformDistribution[]}]",
      "1/6",
    ),
    (
      "Probability[x>1/2&&y<1/3,{x\\[Distributed]UniformDistribution[],y\\[Distributed]UniformDistribution[]}]",
      "1/6",
    ),
    (
      "Probability[x+y>1,{x\\[Distributed]NormalDistribution[],y\\[Distributed]NormalDistribution[]}]",
      "(1 - Erf[1/2])/2",
    ),
    (
      "Probability[x-y>1,{x\\[Distributed]NormalDistribution[1,2],y\\[Distributed]NormalDistribution[3,4]}]",
      "(1 - Erf[3/(2*Sqrt[10])])/2",
    ),
    (
      "Probability[x^2+y^2<1,{x\\[Distributed]NormalDistribution[],y\\[Distributed]NormalDistribution[]}]",
      "Probability[x^2 + y^2 < 1, {Distributed[x, NormalDistribution[0, 1]], Distributed[y, NormalDistribution[0, 1]]}]",
    ),
    (
      "Probability[x>0&&y>0,{x\\[Distributed]NormalDistribution[],y\\[Distributed]NormalDistribution[]}]",
      "1/4",
    ),
    (
      "Probability[x<y,{x\\[Distributed]UniformDistribution[],y\\[Distributed]ExponentialDistribution[1]}]",
      "(-1 + E)/E",
    ),
    (
      "Probability[y<x^2,{x\\[Distributed]UniformDistribution[],y\\[Distributed]UniformDistribution[]}]",
      "1/3",
    ),
    (
      "Probability[x<y,{x\\[Distributed]GeometricDistribution[1/2],y\\[Distributed]GeometricDistribution[1/3]}]",
      "1/2",
    ),
    (
      "Probability[x==y,{x\\[Distributed]GeometricDistribution[p],y\\[Distributed]GeometricDistribution[q]}]",
      "(p*q)/(p + q - p*q)",
    ),
    (
      "Probability[x+y==2,{x\\[Distributed]PoissonDistribution[a],y\\[Distributed]PoissonDistribution[b]}]",
      "((a + b)^2*E^(-a - b))/2",
    ),
    (
      "Probability[x+y==3,{x\\[Distributed]PoissonDistribution[1],y\\[Distributed]PoissonDistribution[2]}]",
      "9/(2*E^3)",
    ),
    (
      "Probability[x==0,x\\[Distributed]BinomialDistribution[n,p]]",
      "(1 - p)^n",
    ),
    (
      "Probability[x==1,x\\[Distributed]PoissonDistribution[m]]",
      "m/E^m",
    ),
    (
      "Probability[x<=1,x\\[Distributed]PoissonDistribution[m]]",
      "(1 + m)/E^m",
    ),
    (
      "Probability[x<2,x\\[Distributed]PoissonDistribution[m]]",
      "(1 + m)/E^m",
    ),
    (
      "Probability[x>1,x\\[Distributed]PoissonDistribution[m]]",
      "(-1 + E^m - m)/E^m",
    ),
    (
      "Probability[1<=x<=2,x\\[Distributed]PoissonDistribution[m]]",
      "(m*(2 + m))/(2*E^m)",
    ),
    (
      "Probability[x>=3,x\\[Distributed]GeometricDistribution[p]]",
      "(1 - p)^3",
    ),
    (
      "Probability[x>a,x\\[Distributed]NormalDistribution[m,s]]",
      "Erfc[(a - m)/(Sqrt[2]*s)]/2",
    ),
    (
      "Probability[x<a,x\\[Distributed]ExponentialDistribution[l]]",
      "Piecewise[{{1 - E^(-(a*l)), a >= 0}}, 0]",
    ),
    (
      "Probability[x>a,x\\[Distributed]UniformDistribution[]]",
      "Piecewise[{{1 - a, 0 <= a <= 1}, {0, a > 1}}, 1]",
    ),
    (
      "Probability[x>1&&x<2,x\\[Distributed]ExponentialDistribution[l]]",
      "(-1 + E^l)/E^(2*l)",
    ),
    (
      "Probability[x>1\\[Conditioned]x>0,x\\[Distributed]NormalDistribution[]]",
      "Erfc[1/Sqrt[2]]",
    ),
    (
      "Probability[x^2>x,x\\[Distributed]UniformDistribution[{0,2}]]",
      "1/2",
    ),
    (
      "TransformedDistribution[2x+3y,{x\\[Distributed]NormalDistribution[],y\\[Distributed]NormalDistribution[1,2]}]",
      "NormalDistribution[3, 2*Sqrt[10]]",
    ),
    (
      "TransformedDistribution[x-y,{x\\[Distributed]NormalDistribution[a,b],y\\[Distributed]NormalDistribution[c,d]}]",
      "NormalDistribution[a - c, Sqrt[b^2 + d^2]]",
    ),
    (
      "TransformedDistribution[x+y+z,{x\\[Distributed]PoissonDistribution[a],y\\[Distributed]PoissonDistribution[b],z\\[Distributed]PoissonDistribution[1]}]",
      "PoissonDistribution[1 + a + b]",
    ),
    (
      "TransformedDistribution[x+y,{x\\[Distributed]GammaDistribution[a,c],y\\[Distributed]GammaDistribution[b,c]}]",
      "GammaDistribution[a + b, c]",
    ),
    (
      "TransformedDistribution[x+y,{x\\[Distributed]ExponentialDistribution[1],y\\[Distributed]ExponentialDistribution[1]}]",
      "ErlangDistribution[2, 1]",
    ),
    (
      "TransformedDistribution[x+y,{x\\[Distributed]ExponentialDistribution[a],y\\[Distributed]ExponentialDistribution[b]}]",
      "HypoexponentialDistribution[{a, b}]",
    ),
    (
      "TransformedDistribution[x+y,{x\\[Distributed]BinomialDistribution[n,p],y\\[Distributed]BinomialDistribution[m,p]}]",
      "BinomialDistribution[m + n, p]",
    ),
    (
      "TransformedDistribution[x+y,{x\\[Distributed]ChiSquareDistribution[2],y\\[Distributed]ChiSquareDistribution[3]}]",
      "ChiSquareDistribution[5]",
    ),
    (
      "TransformedDistribution[x+y,{x\\[Distributed]UniformDistribution[],y\\[Distributed]UniformDistribution[]}]",
      "TriangularDistribution[{0, 2}]",
    ),
    (
      "TransformedDistribution[x-y,{x\\[Distributed]PoissonDistribution[a],y\\[Distributed]PoissonDistribution[b]}]",
      "SkellamDistribution[a, b]",
    ),
    (
      "TransformedDistribution[Exp[x],x\\[Distributed]NormalDistribution[m,s]]",
      "LogNormalDistribution[m, s]",
    ),
    (
      "TransformedDistribution[Log[x],x\\[Distributed]LogNormalDistribution[m,s]]",
      "NormalDistribution[m, s]",
    ),
    (
      "TransformedDistribution[x^2,x\\[Distributed]NormalDistribution[]]",
      "ChiSquareDistribution[1]",
    ),
    (
      "TransformedDistribution[a x+b,x\\[Distributed]NormalDistribution[m,s]]",
      "NormalDistribution[b + a*m, s*Abs[a]]",
    ),
    (
      "TransformedDistribution[-x,x\\[Distributed]NormalDistribution[m,s]]",
      "NormalDistribution[-m, s]",
    ),
    (
      "TransformedDistribution[1/x,x\\[Distributed]GammaDistribution[a,b]]",
      "InverseGammaDistribution[a, b^(-1)]",
    ),
    (
      "TransformedDistribution[-Log[x],x\\[Distributed]UniformDistribution[]]",
      "ExponentialDistribution[1]",
    ),
    (
      "TransformedDistribution[1-x,x\\[Distributed]UniformDistribution[]]",
      "UniformDistribution[{0, 1}]",
    ),
    (
      "Mean[TransformedDistribution[x^2,x\\[Distributed]NormalDistribution[]]]",
      "1",
    ),
    (
      "Mean[TransformedDistribution[x+y,{x\\[Distributed]UniformDistribution[],y\\[Distributed]PoissonDistribution[2]}]]",
      "5/2",
    ),
    (
      "Variance[TransformedDistribution[x^2,x\\[Distributed]NormalDistribution[]]]",
      "2",
    ),
    (
      "Mean[TransformedDistribution[Exp[x],x\\[Distributed]ExponentialDistribution[2]]]",
      "2",
    ),
    (
      "PDF[TransformedDistribution[x^2,x\\[Distributed]NormalDistribution[]],y]",
      "Piecewise[{{1/(E^(y/2)*Sqrt[2*Pi]*Sqrt[y]), y > 0}}, 0]",
    ),
    (
      "PDF[TransformedDistribution[Sqrt[x],x\\[Distributed]ExponentialDistribution[1]],y]",
      "Piecewise[{{(2*y)/E^y^2, y > 0}}, 0]",
    ),
    (
      "PDF[TransformedDistribution[1/x,x\\[Distributed]UniformDistribution[]],y]",
      "Piecewise[{{y^(-2), y >= 1}}, 0]",
    ),
    (
      "PDF[TransformedDistribution[x^3,x\\[Distributed]UniformDistribution[]],y]",
      "Piecewise[{{1/(3*y^(2/3)), 0 < y < 1}}, 0]",
    ),
    (
      "PDF[TransformedDistribution[x+y,{x\\[Distributed]UniformDistribution[],y\\[Distributed]UniformDistribution[]}],z]",
      "Piecewise[{{z, 0 <= z <= 1}, {2 - z, Inequality[1, Less, z, LessEqual, 2]}}, 0]",
    ),
    (
      "CDF[TransformedDistribution[x^2,x\\[Distributed]UniformDistribution[]],y]",
      "Piecewise[{{Sqrt[y], 0 < y < 1}, {1, y >= 1}}, 0]",
    ),
    (
      "PDF[OrderDistribution[{UniformDistribution[],3},2],x]",
      "Piecewise[{{6*(1 - x)*x, 0 < x < 1}}, 0]",
    ),
    (
      "PDF[OrderDistribution[{UniformDistribution[],n},k],x]",
      "Piecewise[{{((1 - x)^(-k + n)*x^(-1 + k))/Beta[k, 1 - k + n], 0 < x < 1}}, 0]",
    ),
    (
      "CDF[OrderDistribution[{UniformDistribution[],3},2],x]",
      "Piecewise[{{BetaRegularized[x, 2, 2], 0 < x < 1}, {1, x >= 1}}, 0]",
    ),
    (
      "CDF[OrderDistribution[{ExponentialDistribution[l],3},1],x]",
      "Piecewise[{{1 - E^(-3*l*x), x >= 0}}, 0]",
    ),
    (
      "PDF[OrderDistribution[{ExponentialDistribution[1],2},2],x]",
      "Piecewise[{{(2*(1 - E^(-x)))/E^x, x >= 0}}, 0]",
    ),
    (
      "PDF[OrderDistribution[{NormalDistribution[],2},2],x]",
      "Erfc[-(x/Sqrt[2])]/(E^(x^2/2)*Sqrt[2*Pi])",
    ),
    (
      "Mean[OrderDistribution[{UniformDistribution[],3},2]]",
      "1/2",
    ),
    (
      "Mean[OrderDistribution[{ExponentialDistribution[l],3},1]]",
      "1/(3*l)",
    ),
    (
      "Mean[OrderDistribution[{ExponentialDistribution[1],3},3]]",
      "11/6",
    ),
    (
      "Variance[OrderDistribution[{UniformDistribution[],3},2]]",
      "1/20",
    ),
    (
      "MarginalDistribution[MultinormalDistribution[{a,b},{{c,d},{d,e}}],2]",
      "NormalDistribution[b, Sqrt[e]]",
    ),
    (
      "MarginalDistribution[BinormalDistribution[r],2]",
      "NormalDistribution[0, 1]",
    ),
    (
      "MarginalDistribution[ProductDistribution[NormalDistribution[],PoissonDistribution[2]],2]",
      "PoissonDistribution[2]",
    ),
    (
      "Mean[ParameterMixtureDistribution[ExponentialDistribution[l],l\\[Distributed]GammaDistribution[3,1]]]",
      "1/2",
    ),
    (
      "Variance[ParameterMixtureDistribution[PoissonDistribution[m],m\\[Distributed]ExponentialDistribution[1]]]",
      "2",
    ),
    (
      "PDF[TruncatedDistribution[{0,1},ExponentialDistribution[1]],x]",
      "Piecewise[{{1/((1 - E^(-1))*E^x), Inequality[0, Less, x, LessEqual, 1]}}, 0]",
    ),
    (
      "PDF[TruncatedDistribution[{-1,1},NormalDistribution[]],x]",
      "Piecewise[{{1/(E^(x^2/2)*Sqrt[2*Pi]*(Erfc[-(1/Sqrt[2])]/2 - Erfc[1/Sqrt[2]]/2)), Inequality[-1, Less, x, LessEqual, 1]}}, 0]",
    ),
    (
      "PDF[TruncatedDistribution[{a,b},NormalDistribution[]],x]",
      "Piecewise[{{1/(E^(x^2/2)*Sqrt[2*Pi]*(-1/2*Erfc[-(a/Sqrt[2])] + Erfc[-(b/Sqrt[2])]/2)), Inequality[a, Less, x, LessEqual, b]}}, 0]",
    ),
    (
      "Probability[x>1,x\\[Distributed]NormalDistribution[]]",
      "(1 - Erf[1/Sqrt[2]])/2",
    ),
    (
      "Probability[x>a,x\\[Distributed]ExponentialDistribution[l]]",
      "Piecewise[{{E^(-(a*l)), a >= 0}}, 1]",
    ),
    (
      "Probability[1<x<2,x\\[Distributed]NormalDistribution[m,s]]",
      "(Erfc[(-2 + m)/(Sqrt[2]*s)] - Erfc[(-1 + m)/(Sqrt[2]*s)])/2",
    ),
    (
      "Probability[x==2,x\\[Distributed]BinomialDistribution[n,p]]",
      "Piecewise[{{((-1 + n)*n*(1 - p)^(-2 + n)*p^2)/2, 2 <= n}}, 0]",
    ),
  ]);
}

#[test]
fn derived_distributions_2() {
  check(&[
    (
      "Probability[x>=2,x\\[Distributed]PoissonDistribution[m]]",
      "(-1 + E^m - m)/E^m",
    ),
    (
      "Probability[x^2<1,x\\[Distributed]NormalDistribution[]]",
      "(Erfc[-(1/Sqrt[2])] - Erfc[1/Sqrt[2]])/2",
    ),
    (
      "Probability[Abs[x]>2,x\\[Distributed]NormalDistribution[]]",
      "Erfc[Sqrt[2]]",
    ),
    (
      "Probability[x+y>1,{x\\[Distributed]UniformDistribution[],y\\[Distributed]UniformDistribution[]}]",
      "1/2",
    ),
    (
      "Probability[x<y,{x\\[Distributed]ExponentialDistribution[a],y\\[Distributed]ExponentialDistribution[b]}]",
      "a/(a + b)",
    ),
    (
      "Probability[x y<1/2,{x\\[Distributed]UniformDistribution[],y\\[Distributed]UniformDistribution[]}]",
      "(1 + Log[2])/2",
    ),
    (
      "Probability[x^2+y^2<1,{x\\[Distributed]UniformDistribution[],y\\[Distributed]UniformDistribution[]}]",
      "Pi/4",
    ),
    (
      "Probability[x>y,{x\\[Distributed]NormalDistribution[],y\\[Distributed]NormalDistribution[]}]",
      "1/2",
    ),
    (
      "Probability[x==y,{x\\[Distributed]GeometricDistribution[1/2],y\\[Distributed]GeometricDistribution[1/2]}]",
      "1/3",
    ),
    (
      "Covariance[BinormalDistribution[{0,0},{1,2},1/2]]",
      "{{1, 1}, {1, 4}}",
    ),
    ("Correlation[BinormalDistribution[r]]", "{{1, r}, {r, 1}}"),
    (
      "PDF[BinormalDistribution[r],{x,y}]",
      "E^((-x^2 + 2*r*x*y - y^2)/(2*(1 - r^2)))/(2*Pi*Sqrt[1 - r^2])",
    ),
    (
      "PDF[MultinormalDistribution[{0,0},{{1,0},{0,1}}],{x,y}]",
      "E^((-x^2 - y^2)/2)/(2*Pi)",
    ),
    (
      "MarginalDistribution[BinormalDistribution[{a,b},{c,d},r],1]",
      "NormalDistribution[a, c]",
    ),
    (
      "PDF[OrderDistribution[{ExponentialDistribution[l],3},1],x]",
      "Piecewise[{{(3*l)/E^(3*l*x), x >= 0}}, 0]",
    ),
    (
      "PDF[MixtureDistribution[{1,2},{NormalDistribution[],NormalDistribution[1,1]}],x]",
      "Sqrt[2/Pi]/(3*E^((-1 + x)^2/2)) + 1/(3*E^(x^2/2)*Sqrt[2*Pi])",
    ),
    (
      "Mean[MixtureDistribution[{1,2},{NormalDistribution[],NormalDistribution[1,1]}]]",
      "2/3",
    ),
    (
      "PDF[TransformedDistribution[2x+1,x\\[Distributed]NormalDistribution[]],x]",
      "1/(2*E^((-1 + x)^2/8)*Sqrt[2*Pi])",
    ),
    (
      "TransformedDistribution[x+y,{x\\[Distributed]NormalDistribution[],y\\[Distributed]NormalDistribution[1,2]}]",
      "NormalDistribution[1, Sqrt[5]]",
    ),
    (
      "TransformedDistribution[x+y,{x\\[Distributed]PoissonDistribution[a],y\\[Distributed]PoissonDistribution[b]}]",
      "PoissonDistribution[a + b]",
    ),
    (
      "PDF[TransformedDistribution[Exp[x],x\\[Distributed]NormalDistribution[]],y]",
      "Piecewise[{{1/(E^(Log[y]^2/2)*Sqrt[2*Pi]*y), y > 0}}, 0]",
    ),
    (
      "PDF[TransformedDistribution[x^2,x\\[Distributed]UniformDistribution[]],y]",
      "Piecewise[{{1/(2*Sqrt[y]), 0 < y < 1}}, 0]",
    ),
    (
      "CDF[TransformedDistribution[Sqrt[x],x\\[Distributed]UniformDistribution[]],y]",
      "Piecewise[{{y^2, 0 < y < 1}, {1, y >= 1}}, 0]",
    ),
    (
      "InverseCDF[ExponentialDistribution[l],q]",
      "ConditionalExpression[Piecewise[{{-(Log[1 - q]/l), q < 1}}, Infinity], 0 <= q <= 1]",
    ),
    (
      "InverseCDF[NormalDistribution[m,s],q]",
      "ConditionalExpression[m - Sqrt[2]*s*InverseErfc[2*q], 0 <= q <= 1]",
    ),
    (
      "Quantile[WeibullDistribution[a,b],q]",
      "ConditionalExpression[Piecewise[{{b*(-Log[1 - q])^a^(-1), 0 < q < 1}, {0, q <= 0}}, Infinity], 0 <= q <= 1]",
    ),
    ("Median[ExponentialDistribution[l]]", "Log[2]/l"),
    ("Median[LogNormalDistribution[m,s]]", "E^m"),
    (
      "InterquartileRange[NormalDistribution[]]",
      "2*Sqrt[2]*InverseErfc[1/2]",
    ),
    ("Entropy[2,{1,1,2,3}]", "3/2"),
    (
      "Likelihood[ExponentialDistribution[l],{1,2,3}]",
      "l^3/E^(6*l)",
    ),
    (
      "LogLikelihood[PoissonDistribution[m],{1,2,3}]",
      "-3*m - Log[2] - Log[6] + 6*Log[m]",
    ),
    (
      "EstimatedDistribution[{1,2,3,4},PoissonDistribution[m]]",
      "PoissonDistribution[2.5]",
    ),
    (
      "FindDistributionParameters[{1.,2.,3.},ExponentialDistribution[l]]",
      "{l -> 0.5}",
    ),
    ("Cumulant[NormalDistribution[m,s],2]", "s^2"),
    (
      "Cumulant[PoissonDistribution[m],r]",
      "Piecewise[{{m, r >= 1}}, 0]",
    ),
    ("FactorialMoment[PoissonDistribution[m],3]", "m^3"),
    ("Moment[{1,2,3},2]", "14/3"),
    ("Kurtosis[ExponentialDistribution[l]]", "9"),
    ("Skewness[PoissonDistribution[m]]", "1/Sqrt[m]"),
    ("Skewness[GammaDistribution[a,b]]", "2/Sqrt[a]"),
    ("Mean[HypergeometricDistribution[n,k,m]]", "(k*n)/m"),
    ("Variance[HypergeometricDistribution[5,10,50]]", "36/49"),
    ("PDF[HypergeometricDistribution[5,10,50],2]", "11115/52969"),
    ("Mean[NegativeBinomialDistribution[r,p]]", "((1 - p)*r)/p"),
    (
      "Variance[NegativeBinomialDistribution[r,p]]",
      "((1 - p)*r)/p^2",
    ),
    (
      "CDF[PoissonDistribution[m],x]",
      "Piecewise[{{GammaRegularized[1 + Floor[x], m], x >= 0}}, 0]",
    ),
    (
      "CDF[BinomialDistribution[3,1/2],x]",
      "Piecewise[{{BetaRegularized[1/2, 3 - Floor[x], 1 + Floor[x]], Inequality[0, LessEqual, x, Less, 3]}, {1, x >= 3}}, 0]",
    ),
    (
      "CDF[GammaDistribution[a,b],x]",
      "Piecewise[{{GammaRegularized[a, 0, x/b], x > 0}}, 0]",
    ),
    (
      "SurvivalFunction[ExponentialDistribution[l],x]",
      "Piecewise[{{E^(-(l*x)), x >= 0}}, 1]",
    ),
    ("CDF[DiscreteUniformDistribution[{1,6}],3]", "1/2"),
    (
      "PDF[DiscreteUniformDistribution[{a,b}],x]",
      "Piecewise[{{(1 - a + b)^(-1), a <= x <= b}}, 0]",
    ),
    ("Mean[BetaDistribution[a,b]]", "a/(a + b)"),
    (
      "Variance[BetaDistribution[a,b]]",
      "(a*b)/((a + b)^2*(1 + a + b))",
    ),
    (
      "Mean[StudentTDistribution[n]]",
      "Piecewise[{{0, n > 1}}, Indeterminate]",
    ),
    ("Variance[StudentTDistribution[5]]", "5/3"),
    (
      "Mean[ParetoDistribution[k,a]]",
      "Piecewise[{{(a*k)/(-1 + a), a > 1}}, Indeterminate]",
    ),
    (
      "Variance[LogNormalDistribution[m,s]]",
      "E^(2*m + s^2)*(-1 + E^s^2)",
    ),
    ("Mean[WeibullDistribution[a,b]]", "b*Gamma[1 + a^(-1)]"),
    (
      "CharacteristicFunction[PoissonDistribution[m],t]",
      "E^((-1 + E^(I*t))*m)",
    ),
    (
      "CharacteristicFunction[NormalDistribution[m,s],t]",
      "E^(I*m*t - (s^2*t^2)/2)",
    ),
    (
      "MomentGeneratingFunction[GammaDistribution[a,b],t]",
      "(1 - b*t)^(-a)",
    ),
    (
      "CumulantGeneratingFunction[PoissonDistribution[m],t]",
      "(-1 + E^t)*m",
    ),
    (
      "PDF[StationaryDistribution[DiscreteMarkovProcess[1,{{1/2,1/2},{1/3,2/3}}]],1]",
      "2/5",
    ),
    (
      "Mean[ParameterMixtureDistribution[PoissonDistribution[m],m\\[Distributed]ExponentialDistribution[1]]]",
      "1",
    ),
    (
      "PDF[ProductDistribution[ExponentialDistribution[1],ExponentialDistribution[2]],{x,y}]",
      "Piecewise[{{2*E^(-x - 2*y), x >= 0 && y >= 0}}, 0]",
    ),
    (
      "Mean[ProductDistribution[NormalDistribution[1,1],PoissonDistribution[2]]]",
      "{1, 2}",
    ),
    (
      "Mean[TruncatedDistribution[{0,1},ExponentialDistribution[1]]]",
      "(-2 + E)/(-1 + E)",
    ),
    (
      "PDF[TruncatedDistribution[{0,Infinity},NormalDistribution[]],x]",
      "Piecewise[{{Sqrt[2/Pi]/E^(x^2/2), x > 0}}, 0]",
    ),
    ("Variance[UniformDistribution[{a,b}]]", "(-a + b)^2/12"),
    ("Mean[TriangularDistribution[{a,b},c]]", "(a + b + c)/3"),
    ("Mean[EmpiricalDistribution[{1,2,2,3}]]", "2"),
    ("1/((1-E^(-1))*E^x)", "1/((1 - E^(-1))*E^x)"),
    (
      "1/(E^(x^2/2)*Sqrt[2Pi]*(a/2-b/2))",
      "1/((a/2 - b/2)*E^(x^2/2)*Sqrt[2*Pi])",
    ),
    (
      "1/(Sqrt[2Pi]*(Erfc[-(1/Sqrt[2])]/2-Erfc[1/Sqrt[2]]/2))",
      "1/(Sqrt[2*Pi]*(Erfc[-(1/Sqrt[2])]/2 - Erfc[1/Sqrt[2]]/2))",
    ),
    (
      "SurvivalFunction[GeometricDistribution[q],k]",
      "Piecewise[{{(1 - q)^(1 + Floor[k]), k >= 0}}, 1]",
    ),
    (
      "SurvivalFunction[NormalDistribution[m,s],a]",
      "Erfc[(a - m)/(Sqrt[2]*s)]/2",
    ),
    (
      "SurvivalFunction[ExponentialDistribution[l],a]",
      "Piecewise[{{E^(-(a*l)), a >= 0}}, 1]",
    ),
    (
      "SurvivalFunction[UniformDistribution[],a]",
      "Piecewise[{{1 - a, 0 <= a <= 1}, {0, a > 1}}, 1]",
    ),
    (
      "SurvivalFunction[PoissonDistribution[m],k]",
      "Piecewise[{{GammaRegularized[1 + Floor[k], 0, m], k >= 0}}, 1]",
    ),
  ]);
}

#[test]
fn derived_distributions_3() {
  check(&[
    (
      "SurvivalFunction[WeibullDistribution[a,b],x]",
      "Piecewise[{{E^(-(x/b)^a), x > 0}}, 1]",
    ),
    (
      "SurvivalFunction[GammaDistribution[a,b],x]",
      "Piecewise[{{GammaRegularized[a, x/b], x > 0}}, 1]",
    ),
    (
      "SurvivalFunction[NormalDistribution[],x]",
      "Erfc[x/Sqrt[2]]/2",
    ),
    (
      "Probability[x==k,x\\[Distributed]PoissonDistribution[m]]",
      "Piecewise[{{m^k/(E^m*k!), k == Floor[k] && k >= 0}}, 0]",
    ),
    (
      "Probability[x==k,x\\[Distributed]BinomialDistribution[n,p]]",
      "Piecewise[{{(1 - p)^(-k + n)*p^k*Binomial[n, k], k == Floor[k] && k >= 0 && k <= n}}, 0]",
    ),
    (
      "Probability[2<=x<=4,x\\[Distributed]GeometricDistribution[p]]",
      "(-1 + p)^2*p*(3 - 3*p + p^2)",
    ),
    (
      "Probability[x<=3,x\\[Distributed]PoissonDistribution[m]]",
      "(6 + 6*m + 3*m^2 + m^3)/(6*E^m)",
    ),
    (
      "Probability[x>5,x\\[Distributed]PoissonDistribution[m]]",
      "(-120 + 120*E^m - 120*m - 60*m^2 - 20*m^3 - 5*m^4 - m^5)/(120*E^m)",
    ),
    (
      "Probability[x<=20,x\\[Distributed]PoissonDistribution[m]]",
      "GammaRegularized[21, m]",
    ),
    (
      "Probability[x!=1,x\\[Distributed]PoissonDistribution[m]]",
      "1 - m/E^m",
    ),
    (
      "Probability[x<=6,x\\[Distributed]PoissonDistribution[m]]",
      "(720 + 720*m + 360*m^2 + 120*m^3 + 30*m^4 + 6*m^5 + m^6)/(720*E^m)",
    ),
    (
      "Probability[x<=8,x\\[Distributed]PoissonDistribution[m]]",
      "(40320 + 40320*m + 20160*m^2 + 6720*m^3 + 1680*m^4 + 336*m^5 + 56*m^6 + 8*m^7 + m^8)/(40320*E^m)",
    ),
    (
      "Probability[x<=9,x\\[Distributed]PoissonDistribution[m]]",
      "GammaRegularized[10, m]",
    ),
    (
      "Probability[x<=10,x\\[Distributed]PoissonDistribution[m]]",
      "GammaRegularized[11, m]",
    ),
    (
      "Probability[x<=11,x\\[Distributed]PoissonDistribution[m]]",
      "GammaRegularized[12, m]",
    ),
    (
      "Probability[x<=15,x\\[Distributed]PoissonDistribution[m]]",
      "GammaRegularized[16, m]",
    ),
    (
      "Probability[x>12,x\\[Distributed]PoissonDistribution[m]]",
      "GammaRegularized[13, 0, m]",
    ),
    (
      "Probability[x<=3,x\\[Distributed]PoissonDistribution[2]]",
      "19/(3*E^2)",
    ),
    (
      "Probability[x>3,x\\[Distributed]PoissonDistribution[2]]",
      "(-19 + 3*E^2)/(3*E^2)",
    ),
    (
      "Probability[x<=12,x\\[Distributed]PoissonDistribution[2]]",
      "691283/(93555*E^2)",
    ),
    (
      "Probability[x<=30,x\\[Distributed]PoissonDistribution[2]]",
      "29205803000242518049708411/(3952575621190533915703125*E^2)",
    ),
    (
      "Probability[x<3,x\\[Distributed]GeometricDistribution[p]]",
      "p*(3 - 3*p + p^2)",
    ),
    (
      "Probability[x>3,x\\[Distributed]GeometricDistribution[p]]",
      "(-1 + p)^4",
    ),
    (
      "Probability[x==3,x\\[Distributed]GeometricDistribution[p]]",
      "-((-1 + p)^3*p)",
    ),
    (
      "Probability[x<=2,x\\[Distributed]BinomialDistribution[5,p]]",
      "-((-1 + p)^3*(1 + 3*p + 6*p^2))",
    ),
    (
      "Probability[x>=3,x\\[Distributed]BinomialDistribution[5,p]]",
      "p^3*(10 - 15*p + 6*p^2)",
    ),
    (
      "Probability[x==2,x\\[Distributed]BinomialDistribution[5,p]]",
      "-10*(-1 + p)^3*p^2",
    ),
    (
      "Probability[x<=2,x\\[Distributed]BinomialDistribution[5,1/3]]",
      "64/81",
    ),
    (
      "Probability[x==1,x\\[Distributed]BernoulliDistribution[p]]",
      "p",
    ),
    (
      "Probability[x==0,x\\[Distributed]BernoulliDistribution[p]]",
      "1 - p",
    ),
    (
      "Probability[x>=1,x\\[Distributed]BernoulliDistribution[p]]",
      "p",
    ),
    (
      "Probability[x<=2,x\\[Distributed]LogSeriesDistribution[p]]",
      "1 + Beta[p, 3, 0]/Log[1 - p]",
    ),
    (
      "Probability[x==k,x\\[Distributed]GeometricDistribution[p]]",
      "Piecewise[{{(1 - p)^k*p, k == Floor[k] && k >= 0}}, 0]",
    ),
    (
      "Probability[x==a,x\\[Distributed]NormalDistribution[]]",
      "0",
    ),
    (
      "Probability[x==1,x\\[Distributed]ExponentialDistribution[l]]",
      "0",
    ),
    (
      "Probability[x>=a,x\\[Distributed]ExponentialDistribution[l]]",
      "Piecewise[{{E^(-(a*l)), a >= 0}}, 1]",
    ),
    (
      "Probability[x>1,x\\[Distributed]ExponentialDistribution[l]]",
      "E^(-l)",
    ),
    (
      "Probability[1<x<2,x\\[Distributed]ExponentialDistribution[l]]",
      "(-1 + E^l)/E^(2*l)",
    ),
    (
      "Probability[x>1,x\\[Distributed]NormalDistribution[m,s]]",
      "1 - Erfc[(-1 + m)/(Sqrt[2]*s)]/2",
    ),
    (
      "Probability[x<1,x\\[Distributed]NormalDistribution[m,s]]",
      "Erfc[(-1 + m)/(Sqrt[2]*s)]/2",
    ),
    (
      "Probability[x>m,x\\[Distributed]NormalDistribution[m,s]]",
      "1/2",
    ),
    (
      "Probability[x>m+s,x\\[Distributed]NormalDistribution[m,s]]",
      "(1 - Erf[1/Sqrt[2]])/2",
    ),
    (
      "Probability[m-s<x<m+s,x\\[Distributed]NormalDistribution[m,s]]",
      "Erf[1/Sqrt[2]]",
    ),
    (
      "Probability[x>2,x\\[Distributed]GammaDistribution[a,b]]",
      "Gamma[a, 2/b]/Gamma[a]",
    ),
    (
      "Probability[x>2,x\\[Distributed]GammaDistribution[3,1]]",
      "5/E^2",
    ),
    (
      "Probability[x>2,x\\[Distributed]ParetoDistribution[1,3]]",
      "1/8",
    ),
    (
      "Probability[x>a,x\\[Distributed]ParetoDistribution[1,3]]",
      "Piecewise[{{a^(-3), a >= 1}}, 1]",
    ),
    (
      "Probability[x>1,x\\[Distributed]CauchyDistribution[0,1]]",
      "1/4",
    ),
    (
      "Probability[x>a,x\\[Distributed]NormalDistribution[]]",
      "Erfc[a/Sqrt[2]]/2",
    ),
    (
      "Probability[x>a,x\\[Distributed]RayleighDistribution[1]]",
      "Piecewise[{{E^(-1/2*a^2), a > 0}}, 1]",
    ),
    (
      "Probability[x>1/2,x\\[Distributed]BetaDistribution[2,3]]",
      "5/16",
    ),
    (
      "Probability[x>a,x\\[Distributed]ChiSquareDistribution[2]]",
      "Piecewise[{{E^(-1/2*a), a > 0}}, 1]",
    ),
    ("Skewness[ErlangDistribution[k,l]]", "2/Sqrt[k]"),
    (
      "Skewness[BinomialDistribution[n,p]]",
      "(1 - 2*p)/Sqrt[n*(1 - p)*p]",
    ),
    ("Skewness[ExponentialDistribution[l]]", "2"),
    ("Skewness[GeometricDistribution[p]]", "(2 - p)/Sqrt[1 - p]"),
    (
      "Skewness[BetaDistribution[a,b]]",
      "(2*(-a + b)*Sqrt[1 + a + b])/(Sqrt[a]*Sqrt[b]*(2 + a + b))",
    ),
    ("Skewness[UniformDistribution[{a,b}]]", "0"),
    ("Kurtosis[GammaDistribution[a,b]]", "3 + 6/a"),
    (
      "Kurtosis[BinomialDistribution[n,p]]",
      "3 + (1 - 6*(1 - p)*p)/(n*(1 - p)*p)",
    ),
    ("Kurtosis[PoissonDistribution[m]]", "3 + m^(-1)"),
    ("Kurtosis[LaplaceDistribution[m,b]]", "6"),
    ("Kurtosis[UniformDistribution[{a,b}]]", "9/5"),
    ("StandardDeviation[GammaDistribution[a,b]]", "Sqrt[a]*b"),
    (
      "StandardDeviation[UniformDistribution[{a,b}]]",
      "(-a + b)/(2*Sqrt[3])",
    ),
    ("StandardDeviation[ExponentialDistribution[l]]", "l^(-1)"),
    ("Cumulant[PoissonDistribution[m],3]", "m"),
    ("Cumulant[NormalDistribution[m,s],3]", "0"),
    (
      "Cumulant[NormalDistribution[m,s],r]",
      "Piecewise[{{m, r == 1}, {s^2, r == 2}}, 0]",
    ),
    ("Cumulant[GammaDistribution[a,b],3]", "2*a*b^3"),
    (
      "Cumulant[ExponentialDistribution[l],r]",
      "Piecewise[{{(-1 + r)!/l^r, r >= 1}}, 0]",
    ),
    (
      "Mean[TruncatedDistribution[{0,Infinity},NormalDistribution[]]]",
      "Sqrt[2/Pi]",
    ),
    (
      "Mean[TruncatedDistribution[{1,Infinity},ExponentialDistribution[l]]]",
      "1 + l^(-1)",
    ),
    ("Order[(1-E^(-1))^(-1),E^(-x)]", "1"),
    ("Order[1-E^(-1),E]", "1"),
    ("Order[1+E,E]", "-1"),
    ("Order[(1+E)^(-1),E^(-x)]", "-1"),
    ("Order[(1+E)^2,E^x]", "-1"),
    ("Order[(1+Pi)^(-1),E^(-x)]", "-1"),
    ("Order[(1+Pi)^(-1),Pi^(-x)]", "-1"),
  ]);
}

#[test]
fn derived_distributions_4() {
  check(&[
    ("Order[(1+a)^(-1),a^(-x)]", "-1"),
    ("Order[(1-a^(-1))^(-1),a^(-x)]", "1"),
    ("Order[1-a^(-1),a]", "1"),
    ("Order[1-a^(-2),a]", "1"),
    ("Order[1+a^2,a]", "-1"),
    ("Order[1+Sqrt[a],a]", "1"),
    ("Order[1/2-a,a]", "1"),
    ("Order[Sqrt[2Pi],Erfc[1]-Erfc[2]]", "1"),
    ("Order[Pi,Erfc[1]-Erfc[2]]", "1"),
    ("Order[Pi,Erfc[1]]", "1"),
    ("Order[Sqrt[Pi],Erfc[1]]", "1"),
    ("Order[1/Sqrt[2Pi],1/(Erfc[1]-Erfc[2])]", "1"),
    ("Order[1/Sqrt[Pi],1/(Erfc[1]/2-Erfc[2]/2)]", "1"),
    ("Order[Pi,f[1]+f[2]]", "1"),
    ("Order[Pi^(-1/2),(f[1]+f[2])^(-1)]", "1"),
    ("Order[Pi,f[1]/2+f[2]/2]", "1"),
    ("Order[Pi,f[1]/2]", "1"),
    ("Order[b^(-1/2),(f[1]/2-f[2]/2)^(-1)]", "1"),
    ("Order[b,f[1]/2-f[2]/2]", "1"),
    ("E^x (1+E)", "E^x*(1 + E)"),
    ("E^x (1-E)", "(1 - E)*E^x"),
    ("E^(-x)/(1+E)", "1/(E^x*(1 + E))"),
    ("E^x (1-1/E)", "(1 - E^(-1))*E^x"),
    ("E^x (2-1/E)", "(2 - E^(-1))*E^x"),
    ("E^x (1+1/E)", "(1 + E^(-1))*E^x"),
    ("E^x (1+E^2)", "E^x*(1 + E^2)"),
    ("E^(x^2) (1-1/E)", "(1 - E^(-1))*E^x^2"),
    ("a^x (1-1/a)", "(1 - a^(-1))*a^x"),
    ("a^x (1+a)", "a^x*(1 + a)"),
    ("Pi^x (1-1/Pi)", "(1 - Pi^(-1))*Pi^x"),
    ("2^x (1-1/E)", "2^x*(1 - E^(-1))"),
    ("x (1-1/E)", "(1 - E^(-1))*x"),
    ("E^x (E-1/E)", "E^x*(-E^(-1) + E)"),
    ("E^x (1-1/E^2)", "(1 - E^(-2))*E^x"),
    ("E^x(1+Sqrt[E])", "(1 + Sqrt[E])*E^x"),
    ("Sqrt[Pi] (Erfc[1]-Erfc[2])", "Sqrt[Pi]*(Erfc[1] - Erfc[2])"),
    (
      "Sqrt[Pi] (Erfc[1]/2-Erfc[2]/2)",
      "Sqrt[Pi]*(Erfc[1]/2 - Erfc[2]/2)",
    ),
    ("Pi (Erfc[1]/2-Erfc[2]/2)", "Pi*(Erfc[1]/2 - Erfc[2]/2)"),
    ("Sqrt[Pi] (Erfc[1]/2+1)", "Sqrt[Pi]*(1 + Erfc[1]/2)"),
    ("Sqrt[Pi] (f[1]/2-f[2]/2)", "Sqrt[Pi]*(f[1]/2 - f[2]/2)"),
    ("b (f[1]/2-f[2]/2)", "b*(f[1]/2 - f[2]/2)"),
    ("Sqrt[b] (f[1]/2-f[2]/2)", "Sqrt[b]*(f[1]/2 - f[2]/2)"),
    ("b/(f[1]/2-f[2]/2)", "b/(f[1]/2 - f[2]/2)"),
    ("b (f[1]-f[2])", "b*(f[1] - f[2])"),
    (
      "1/(Sqrt[2Pi]*(f[1]/2-f[2]/2))",
      "1/(Sqrt[2*Pi]*(f[1]/2 - f[2]/2))",
    ),
    (
      "1/(Sqrt[Pi]*(f[1]/2-f[2]/2))",
      "1/(Sqrt[Pi]*(f[1]/2 - f[2]/2))",
    ),
    (
      "1/(Sqrt[2]*(f[1]/2-f[2]/2))",
      "1/(Sqrt[2]*(f[1]/2 - f[2]/2))",
    ),
    ("(1+E)*E^x", "E^x*(1 + E)"),
    ("(1+E)*Sqrt[Pi]", "(1 + E)*Sqrt[Pi]"),
    ("(1+E)*Pi^2", "(1 + E)*Pi^2"),
    ("(1+E)*E^2", "E^2*(1 + E)"),
    ("(1+E)*1/E", "(1 + E)/E"),
    ("(1-1/E)*E^(-x)", "(1 - E^(-1))/E^x"),
    ("(1-1/E)*Sqrt[2Pi]", "(1 - E^(-1))*Sqrt[2*Pi]"),
    ("(1-1/E)*1/Pi", "(1 - E^(-1))/Pi"),
    ("(1-1/E)*E^(x^2/2)", "(1 - E^(-1))*E^(x^2/2)"),
    ("(1+Sqrt[E])*E^x", "(1 + Sqrt[E])*E^x"),
    ("(1+Sqrt[E])*Sqrt[Pi]", "(1 + Sqrt[E])*Sqrt[Pi]"),
    ("(1+Sqrt[E])*Pi^2", "(1 + Sqrt[E])*Pi^2"),
    ("(1+Sqrt[E])*E^2", "(1 + Sqrt[E])*E^2"),
    ("(1+Sqrt[E])*1/E", "(1 + Sqrt[E])/E"),
    ("(1+E^2)*E^(-x)", "(1 + E^2)/E^x"),
    ("(1+E^2)*Sqrt[2Pi]", "(1 + E^2)*Sqrt[2*Pi]"),
    ("(1+E^2)*1/Pi", "(1 + E^2)/Pi"),
    ("(1+E^2)*E^(x^2/2)", "E^(x^2/2)*(1 + E^2)"),
    ("(a+b)*E^x", "(a + b)*E^x"),
    ("(a+b)*Sqrt[Pi]", "(a + b)*Sqrt[Pi]"),
    ("(a+b)*Pi^2", "(a + b)*Pi^2"),
    ("(a+b)*E^2", "(a + b)*E^2"),
    ("(a+b)*1/E", "(a + b)/E"),
    ("(1+x)*E^(-x)", "(1 + x)/E^x"),
    ("(1+x)*Sqrt[2Pi]", "Sqrt[2*Pi]*(1 + x)"),
    ("(1+x)*1/Pi", "(1 + x)/Pi"),
    ("(1+x)*E^(x^2/2)", "E^(x^2/2)*(1 + x)"),
    ("(1-x)*E^x", "E^x*(1 - x)"),
    ("(1-x)*Sqrt[Pi]", "Sqrt[Pi]*(1 - x)"),
    ("(1-x)*Pi^2", "Pi^2*(1 - x)"),
    ("(1-x)*E^2", "E^2*(1 - x)"),
    ("(1-x)*1/E", "(1 - x)/E"),
    ("(1+Pi)*E^(-x)", "(1 + Pi)/E^x"),
  ]);
}

#[test]
fn derived_distributions_5() {
  check(&[
    ("(1+Pi)*Sqrt[2Pi]", "Sqrt[2*Pi]*(1 + Pi)"),
    ("(1+Pi)*1/Pi", "(1 + Pi)/Pi"),
    ("(1+Pi)*E^(x^2/2)", "E^(x^2/2)*(1 + Pi)"),
    ("(1-Pi)*E^x", "E^x*(1 - Pi)"),
    ("(1-Pi)*Sqrt[Pi]", "(1 - Pi)*Sqrt[Pi]"),
    ("(1-Pi)*Pi^2", "(1 - Pi)*Pi^2"),
    ("(1-Pi)*E^2", "E^2*(1 - Pi)"),
    ("(1-Pi)*1/E", "(1 - Pi)/E"),
    ("(f[1]/2-f[2]/2)*E^(-x)", "(f[1]/2 - f[2]/2)/E^x"),
    ("(f[1]/2-f[2]/2)*Sqrt[2Pi]", "Sqrt[2*Pi]*(f[1]/2 - f[2]/2)"),
    ("(f[1]/2-f[2]/2)*1/Pi", "(f[1]/2 - f[2]/2)/Pi"),
    ("(f[1]/2-f[2]/2)*E^(x^2/2)", "E^(x^2/2)*(f[1]/2 - f[2]/2)"),
    ("(1+f[x])*E^x", "E^x*(1 + f[x])"),
    ("(1+f[x])*Sqrt[Pi]", "Sqrt[Pi]*(1 + f[x])"),
    ("(1+f[x])*Pi^2", "Pi^2*(1 + f[x])"),
    ("(1+f[x])*E^2", "E^2*(1 + f[x])"),
    ("(1+f[x])*1/E", "(1 + f[x])/E"),
    ("(F+1)*E^(-x)", "(1 + F)/E^x"),
    ("(F+1)*Sqrt[2Pi]", "(1 + F)*Sqrt[2*Pi]"),
    ("(F+1)*1/Pi", "(1 + F)/Pi"),
    ("(F+1)*E^(x^2/2)", "E^(x^2/2)*(1 + F)"),
    ("(1+Sqrt[2])*E^x", "(1 + Sqrt[2])*E^x"),
    ("(1+Sqrt[2])*Sqrt[Pi]", "(1 + Sqrt[2])*Sqrt[Pi]"),
    ("(1+Sqrt[2])*Pi^2", "(1 + Sqrt[2])*Pi^2"),
    ("(1+Sqrt[2])*E^2", "(1 + Sqrt[2])*E^2"),
    ("(1+Sqrt[2])*1/E", "(1 + Sqrt[2])/E"),
    ("(x+E^x)*E^(-x)", "(E^x + x)/E^x"),
    ("(x+E^x)*Sqrt[2Pi]", "Sqrt[2*Pi]*(E^x + x)"),
    ("(x+E^x)*1/Pi", "(E^x + x)/Pi"),
    ("(x+E^x)*E^(x^2/2)", "E^(x^2/2)*(E^x + x)"),
    ("(1+E^x)*E^x", "E^x*(1 + E^x)"),
    ("(1+E^x)*Sqrt[Pi]", "(1 + E^x)*Sqrt[Pi]"),
    ("(1+E^x)*Pi^2", "(1 + E^x)*Pi^2"),
    ("(1+E^x)*E^2", "E^2*(1 + E^x)"),
    ("(1+E^x)*1/E", "(1 + E^x)/E"),
    ("(1-E^(2x))*E^(-x)", "(1 - E^(2*x))/E^x"),
    ("(1-E^(2x))*Sqrt[2Pi]", "(1 - E^(2*x))*Sqrt[2*Pi]"),
    ("(1-E^(2x))*1/Pi", "(1 - E^(2*x))/Pi"),
    ("(1-E^(2x))*E^(x^2/2)", "E^(x^2/2)*(1 - E^(2*x))"),
    ("(I+Pi)*E^x", "E^x*(I + Pi)"),
    ("(I+Pi)*Sqrt[Pi]", "Sqrt[Pi]*(I + Pi)"),
    ("(I+Pi)*Pi^2", "Pi^2*(I + Pi)"),
    ("(I+Pi)*E^2", "E^2*(I + Pi)"),
    ("(I+Pi)*1/E", "(I + Pi)/E"),
    ("(1+z)*E^(-x)", "(1 + z)/E^x"),
    ("(1+z)*Sqrt[2Pi]", "Sqrt[2*Pi]*(1 + z)"),
    ("(1+z)*1/Pi", "(1 + z)/Pi"),
    ("(1+z)*E^(x^2/2)", "E^(x^2/2)*(1 + z)"),
    ("(2-3x^2)*E^x", "E^x*(2 - 3*x^2)"),
    ("(2-3x^2)*Sqrt[Pi]", "Sqrt[Pi]*(2 - 3*x^2)"),
    ("(2-3x^2)*Pi^2", "Pi^2*(2 - 3*x^2)"),
    ("(2-3x^2)*E^2", "E^2*(2 - 3*x^2)"),
    ("(2-3x^2)*1/E", "(2 - 3*x^2)/E"),
    ("(Log[2]+1)*E^(-x)", "(1 + Log[2])/E^x"),
    ("(Log[2]+1)*Sqrt[2Pi]", "Sqrt[2*Pi]*(1 + Log[2])"),
    ("(Log[2]+1)*1/Pi", "(1 + Log[2])/Pi"),
    ("(Log[2]+1)*E^(x^2/2)", "E^(x^2/2)*(1 + Log[2])"),
    ("(E+Pi)*E^x", "E^x*(E + Pi)"),
    ("(E+Pi)*Sqrt[Pi]", "Sqrt[Pi]*(E + Pi)"),
    ("(E+Pi)*Pi^2", "Pi^2*(E + Pi)"),
    ("(E+Pi)*E^2", "E^2*(E + Pi)"),
    ("(E+Pi)*1/E", "(E + Pi)/E"),
    ("Order[Sqrt[2Pi],1+E]", "-1"),
    ("Order[Sqrt[2Pi],a+b]", "-1"),
    ("Order[Sqrt[2Pi],1-x]", "1"),
    ("Order[Sqrt[2Pi],1+x]", "1"),
    ("Order[Sqrt[2Pi],a]", "-1"),
    ("Order[Sqrt[2Pi],x]", "1"),
    ("Order[2Pi,a+b]", "-1"),
    ("Order[2Pi,1+x]", "1"),
    ("Order[2Pi,1-x]", "1"),
    ("Order[(2Pi)^2,a+b]", "-1"),
    ("Order[1/Sqrt[2Pi],a+b]", "-1"),
    ("Order[Sqrt[2z],1-x]", "-1"),
    ("Order[Sqrt[2b],1-x]", "1"),
    ("Order[Sqrt[2b],1+x]", "1"),
    ("Order[Sqrt[2b],a+c]", "1"),
    ("Order[Sqrt[2b],x+y]", "1"),
    ("Order[Sqrt[2z],x+y]", "-1"),
    ("Order[Sqrt[2z],1+x]", "-1"),
  ]);
}

#[test]
fn derived_distributions_6() {
  check(&[
    ("Order[Sqrt[b],1-x]", "1"),
    ("Order[E^x,-E^(-1)+E]", "1"),
    ("Order[E^x,1-E]", "-1"),
    ("Order[E^x,2E]", "-1"),
    ("Order[E^x,E^2+E]", "1"),
    ("Order[E^x,-1/E+E^2]", "1"),
    ("Order[a^x,-1/a+a]", "1"),
    ("Order[a^x,-1/a+a^2]", "1"),
    ("a^x (-1/a+a)", "a^x*(-a^(-1) + a)"),
    ("a^x (-1/a+a^2)", "a^x*(-a^(-1) + a^2)"),
    ("E^x (-1/E+E^2)", "E^x*(-E^(-1) + E^2)"),
    ("E^x (1/E+E)", "E^x*(E^(-1) + E)"),
    ("E^x (3/E+2E)", "E^x*(3/E + 2*E)"),
    ("Sqrt[2b] (1-x)", "Sqrt[2]*Sqrt[b]*(1 - x)"),
    ("Sqrt[2b] (1+x)", "Sqrt[2]*Sqrt[b]*(1 + x)"),
    ("Sqrt[2b] (a+c)", "Sqrt[2]*Sqrt[b]*(a + c)"),
    ("Sqrt[2z] (x+y)", "Sqrt[2]*(x + y)*Sqrt[z]"),
    ("Sqrt[2z] (1-x)", "Sqrt[2]*(1 - x)*Sqrt[z]"),
    ("Sqrt[2Pi] (1-a)", "(1 - a)*Sqrt[2*Pi]"),
    ("Sqrt[2Pi] (1-2a)", "(1 - 2*a)*Sqrt[2*Pi]"),
    ("Sqrt[2Pi] (1+2a)", "(1 + 2*a)*Sqrt[2*Pi]"),
    ("Sqrt[2Pi] (1+2x)", "Sqrt[2*Pi]*(1 + 2*x)"),
    ("Sqrt[2Pi] (1-z)", "Sqrt[2*Pi]*(1 - z)"),
    ("Sqrt[3Pi] (1-x^2)", "Sqrt[3*Pi]*(1 - x^2)"),
    ("Sqrt[3Pi] (1-f[x])", "Sqrt[3*Pi]*(1 - f[x])"),
    ("Sqrt[2Pi] (1+Pi)", "Sqrt[2*Pi]*(1 + Pi)"),
    ("Sqrt[2Pi] (1-Pi)", "(1 - Pi)*Sqrt[2*Pi]"),
    ("Order[E,E-1/E]", "1"),
    ("Order[E,E+1/E]", "1"),
    ("Order[E,1/E-E]", "-1"),
    ("Order[a,a-1/a]", "1"),
    ("Order[a,a+1/a]", "1"),
    ("Order[a,1/a+a^2]", "1"),
    ("Order[E,1/E+E^2]", "1"),
    ("Order[Pi,Pi-1/Pi]", "1"),
    ("Order[E,E-1/E^2]", "1"),
    ("Order[E,2E-1/E]", "1"),
    ("Order[E^2,E-1/E]", "1"),
    ("Order[a^2,a-1/a]", "1"),
    ("E (E-1/E)", "E*(-E^(-1) + E)"),
    ("E^2 (E-1/E)", "E^2*(-E^(-1) + E)"),
    ("a (a-1/a)", "a*(-a^(-1) + a)"),
    ("a^2 (a-1/a)", "a^2*(-a^(-1) + a)"),
    ("Sqrt[a c] (1-x)", "Sqrt[a*c]*(1 - x)"),
    ("Sqrt[a x] (1+x)", "Sqrt[a*x]*(1 + x)"),
    ("Sqrt[a x] (1-x)", "(1 - x)*Sqrt[a*x]"),
    ("Sqrt[2 x] (1-x)", "Sqrt[2]*(1 - x)*Sqrt[x]"),
    ("Sqrt[2 x] (1+x)", "Sqrt[2]*Sqrt[x]*(1 + x)"),
    ("Sqrt[2 x] (2+x)", "Sqrt[2]*Sqrt[x]*(2 + x)"),
    ("Sqrt[a x] (a+x)", "Sqrt[a*x]*(a + x)"),
    ("Sqrt[a b] (a+b)", "Sqrt[a*b]*(a + b)"),
    ("Sqrt[a b] (a-b)", "(a - b)*Sqrt[a*b]"),
    ("Sqrt[a b] (b+c)", "Sqrt[a*b]*(b + c)"),
    ("1/(Sqrt[a b] (b+c))", "1/(Sqrt[a*b]*(b + c))"),
    ("1/(Sqrt[2 x] (1-x))", "1/(Sqrt[2]*(1 - x)*Sqrt[x])"),
    ("(a b)^(3/2) (a+b)", "(a*b)^(3/2)*(a + b)"),
    ("Order[Sqrt[a b],a+b]", "1"),
    ("Order[Sqrt[a b],a-b]", "-1"),
    ("Order[Sqrt[2x],1+x]", "1"),
    ("Order[Sqrt[2x],1-x]", "-1"),
    ("Order[(a b)^(-1/2),1+b]", "1"),
    ("Order[Sqrt[a f[x]],1+b]", "-1"),
    ("Order[Sqrt[2 Log[x]],1+x]", "-1"),
    ("Order[Sqrt[2 Log[x]],1+Log[x]]", "1"),
    ("Order[Sqrt[2 x],1+Log[x]]", "1"),
    ("Order[Sqrt[2 Pi],f[1]+f[2]]", "1"),
    ("Order[Sqrt[2 a],(1+x)^2]", "1"),
    ("Order[Sqrt[2 x],(1+x)^2]", "1"),
    ("Order[Sqrt[2 x],1/(1+x)]", "1"),
    ("Order[Sqrt[2 z],1/(1+x)]", "-1"),
    ("Order[x,x-Pi]", "1"),
    ("Order[x,x-Sqrt[2]]", "1"),
    ("Order[x,x-E^2]", "1"),
    ("Order[x,x-Log[2]]", "1"),
    ("Order[x,x-3/2]", "-1"),
    ("Order[E,E-3]", "-1"),
    ("Order[E,E-Sqrt[2]]", "1"),
    ("Order[Pi,Pi-E]", "1"),
    ("Order[Pi,Pi-Log[2]]", "1"),
    ("Order[E,E-1/Sqrt[E]]", "1"),
  ]);
}

#[test]
fn derived_distributions_7() {
  check(&[
    ("Order[x,2x-Pi]", "1"),
    ("Order[x,x-Pi-1]", "1"),
    ("Order[x,x-2+Sqrt[2]]", "1"),
    ("Order[E,E-3+1/E]", "1"),
    ("Order[E,E-3-1/E]", "1"),
    ("Order[E,E+3-1/E]", "1"),
    ("Order[a,a+3-1/a]", "1"),
    ("Order[a,a-3+1/a]", "1"),
    ("Order[1+E/2,E]", "1"),
    ("Order[1+E/2,E^E]", "1"),
    ("Order[1+2E,E]", "-1"),
    ("Order[1+2E,E^2]", "-1"),
    ("Order[1+E/2,E^2]", "1"),
    ("Order[1+E/2,1/E]", "1"),
    ("Order[-1+2E,E]", "-1"),
    ("Order[-1+E/2,2E]", "1"),
    ("Order[1+Pi/3,Pi^x]", "1"),
    ("Order[1+x/2,x^y]", "1"),
    ("(1+E/2)*E^E", "(1 + E/2)*E^E"),
    ("(1+E/2)*E^2", "(1 + E/2)*E^2"),
    ("(1+E/2)/E", "(1 + E/2)/E"),
    ("(1-E/2)*E", "(1 - E/2)*E"),
    ("E/(1+E/2)", "E/(1 + E/2)"),
    ("Hypergeometric1F1[-1,2,E]", "1 - E/2"),
    ("Hypergeometric1F1[3,2,1]", "(3*E)/2"),
    ("Hypergeometric1F1[3,2,x]", "E^x*(1 + x/2)"),
  ]);
}

#[test]
fn messages_for_derived_distributions() {
  check_messages(&[]);
}

#[test]
fn region_integrals() {
  check(&[
    (
      "JordanDecomposition[{{2,1},{0,2}}]",
      "{{{1, 0}, {0, 1}}, {{2, 1}, {0, 2}}}",
    ),
    (
      "JordanDecomposition[{{1,2},{3,4}}]",
      "{{{(-3 + Sqrt[33])/6, (-3 - Sqrt[33])/6}, {1, 1}}, {{(5 + Sqrt[33])/2, 0}, {0, (5 - Sqrt[33])/2}}}",
    ),
    (
      "JordanDecomposition[{{3,1,0},{0,3,0},{0,0,1}}]",
      "{{{0, 1, 0}, {0, 0, 1}, {1, 0, 0}}, {{1, 0, 0}, {0, 3, 1}, {0, 0, 3}}}",
    ),
    (
      "HermiteDecomposition[{{2,3},{4,5}}]",
      "{{{-5, 3}, {2, -1}}, {{2, 0}, {0, 1}}}",
    ),
    (
      "CharacteristicPolynomial[{{a,b},{c,d}},x]",
      "-(b*c) + a*d - a*x - d*x + x^2",
    ),
    (
      "CharacteristicPolynomial[{{1,2,3},{4,5,6},{7,8,10}},x]",
      "-3 + 12*x + 16*x^2 - x^3",
    ),
    (
      "MatrixExp[{{0,1},{-1,0}}t]",
      "{{Cos[t], Sin[t]}, {-Sin[t], Cos[t]}}",
    ),
    ("MatrixExp[{{1,1},{0,1}}]", "{{E, E}, {0, E}}"),
    ("MatrixExp[{{a,0},{0,b}}]", "{{E^a, 0}, {0, E^b}}"),
    ("MatrixLog[{{1,1},{0,1}}]", "{{0, 1}, {0, 0}}"),
    (
      "MatrixFunction[Sin,{{1,1},{0,1}}]",
      "{{Sin[1], Cos[1]}, {0, Sin[1]}}",
    ),
    ("MatrixPower[{{1,1},{0,1}},n]", "{{1, n}, {0, 1}}"),
    ("MatrixPower[{{2,0},{0,3}},n]", "{{2^n, 0}, {0, 3^n}}"),
    ("Eigenvalues[{{a,b},{b,a}}]", "{a - b, a + b}"),
    ("Eigenvectors[{{a,b},{b,a}}]", "{{-1, 1}, {1, 1}}"),
    (
      "Eigensystem[{{0,1},{1,1}}]",
      "{{(1 + Sqrt[5])/2, (1 - Sqrt[5])/2}, {{(-1 + Sqrt[5])/2, 1}, {(-1 - Sqrt[5])/2, 1}}}",
    ),
    (
      "Eigensystem[{{2,1,0},{1,2,1},{0,1,2}}]",
      "{{2 + Sqrt[2], 2, 2 - Sqrt[2]}, {{1, Sqrt[2], 1}, {-1, 0, 1}, {1, -Sqrt[2], 1}}}",
    ),
    ("NullSpace[{{1,2,3},{4,5,6},{7,8,9}}]", "{{1, -2, 1}}"),
    (
      "RowReduce[{{1,2,a},{3,4,b}}]",
      "{{1, 0, -2*a + b}, {0, 1, (3*a - b)/2}}",
    ),
    (
      "LinearSolve[{{a,b},{c,d}},{e,f}]",
      "{(d*e - b*f)/(-(b*c) + a*d), (c*e - a*f)/(b*c - a*d)}",
    ),
    (
      "PseudoInverse[{{1,2},{3,4},{5,6}}]",
      "{{-4/3, -1/3, 2/3}, {13/12, 1/3, -5/12}}",
    ),
    ("PseudoInverse[{{1,1},{1,1}}]", "{{1/4, 1/4}, {1/4, 1/4}}"),
    (
      "QRDecomposition[{{1,2},{3,4}}]",
      "{{{1/Sqrt[10], 3/Sqrt[10]}, {3/Sqrt[10], -(1/Sqrt[10])}}, {{Sqrt[10], 7*Sqrt[2/5]}, {0, Sqrt[2/5]}}}",
    ),
    (
      "LUDecomposition[{{1,2},{3,4}}]",
      "{LowerTriangularMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 0}, {3, 1}}]], UpperTriangularMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 2}, {0, -2}}]], PermutationMatrix[StructuredArray`StructuredData[{2, 2}, {Cycles[{}], Infinity}]], 0}",
    ),
    (
      "CholeskyDecomposition[{{2,1},{1,2}}]",
      "{{Sqrt[2], 1/Sqrt[2]}, {0, Sqrt[3/2]}}",
    ),
    (
      "SingularValueList[{{1,2},{3,4}}]",
      "{Sqrt[15 + Sqrt[221]], Sqrt[15 - Sqrt[221]]}",
    ),
    (
      "Orthogonalize[{{1,2},{3,4}}]",
      "{{1/Sqrt[5], 2/Sqrt[5]}, {2/Sqrt[5], -(1/Sqrt[5])}}",
    ),
    ("Projection[{1,2,3},{1,1,1}]", "{2, 2, 2}"),
    ("Adjugate[{{a,b},{c,d}}]", "{{d, -b}, {-c, a}}"),
    (
      "Minors[{{1,2,3},{4,5,6},{7,8,10}}]",
      "{{-3, -6, -3}, {-6, -11, -4}, {-3, -2, 2}}",
    ),
    ("Minors[{{1,2,3},{4,5,6}},1]", "{{1, 2, 3}, {4, 5, 6}}"),
    ("Tr[{{a,b},{c,d}}]", "a + d"),
    ("Permanent[{{a,b},{c,d}}]", "b*c + a*d"),
    ("Permanent[{{1,2,3},{4,5,6},{7,8,9}}]", "450"),
    (
      "KroneckerProduct[{{1,2},{3,4}},{{0,1},{1,0}}]",
      "{{0, 1, 0, 2}, {1, 0, 2, 0}, {0, 3, 0, 4}, {3, 0, 4, 0}}",
    ),
    ("Norm[{a,b}]", "Sqrt[Abs[a]^2 + Abs[b]^2]"),
    ("Norm[{1,2,3},p]", "(1 + 2^p + 3^p)^p^(-1)"),
    ("Norm[{{1,2},{3,4}}]", "Sqrt[15 + Sqrt[221]]"),
    ("Norm[{{1,2},{3,4}},\"Frobenius\"]", "Sqrt[30]"),
    ("MatrixRank[{{1,2},{2,4}}]", "1"),
    (
      "Inverse[{{a,b},{c,d}}]",
      "{{d/(-(b*c) + a*d), -(b/(-(b*c) + a*d))}, {-(c/(-(b*c) + a*d)), a/(-(b*c) + a*d)}}",
    ),
    ("Det[{{x,1,0},{1,x,1},{0,1,x}}]", "-2*x + x^3"),
    ("LeastSquares[{{1,1},{1,2},{1,3}},{1,2,2}]", "{2/3, 1/2}"),
    (
      "CoefficientArrays[{x+2y==3,3x-y==1},{x,y}]//Normal",
      "{{-3, -1}, {{1, 2}, {3, -1}}}",
    ),
    (
      "PolynomialReduce[x^3+y^3,{x+y,x-y},{x,y}]",
      "{{x^2 - x*y + y^2, 0}, 0}",
    ),
    (
      "PolynomialReduce[x^2 y+x y^2+y^2,{x y-1,y^2-1},{x,y}]",
      "{{x + y, 1}, 1 + x + y}",
    ),
    (
      "GroebnerBasis[{x^2+y^2-1,x-y},{x,y}]",
      "{-1 + 2*y^2, x - y}",
    ),
    ("GroebnerBasis[{x y-1,x^2-y},{x,y}]", "{-1 + y^3, x - y^2}"),
    (
      "GroebnerBasis[{x+y+z-3,x y+y z+z x-3,x y z-1},{x,y,z}]",
      "{-1 + 3*z - 3*z^2 + z^3, 3 - 3*y + y^2 - 3*z + y*z + z^2, -3 + x + y + z}",
    ),
    (
      "Resultant[x^2+a x+b,x^2+c x+d,x]",
      "b^2 - a*b*c + b*c^2 + a^2*d - 2*b*d - a*c*d + d^2",
    ),
    (
      "Discriminant[a x^3+b x^2+c x+d,x]",
      "b^2*c^2 - 4*a*c^3 - 4*b^3*d + 18*a*b*c*d - 27*a^2*d^2",
    ),
    ("Subresultants[x^3+1,x^2+x+1,x]", "{4, 0, 1}"),
    ("PolynomialExtendedGCD[x^2-1,x^3-1,x]", "{-1 + x, {-x, 1}}"),
    ("PolynomialGCD[x^4-1,x^6-1]", "-1 + x^2"),
    ("PolynomialLCM[x^2-1,x^3-1]", "(1 + x)*(-1 + x^3)"),
    (
      "PolynomialQuotientRemainder[x^4+x+1,x^2+1,x]",
      "{-1 + x^2, 2 + x}",
    ),
    ("PolynomialMod[3x^3+5x+7,4]", "3 + x + 3*x^3"),
    ("PolynomialMod[x^5,x^2+1]", "x"),
    (
      "FactorList[x^4-1]",
      "{{1, 1}, {-1 + x, 1}, {1 + x, 1}, {1 + x^2, 1}}",
    ),
    (
      "FactorSquareFree[x^5-x^4-2x^3+2x^2+x-1]",
      "(-1 + x)^3*(1 + x)^2",
    ),
    ("FactorTerms[3x^2+6x+9]", "3*(3 + 2*x + x^2)"),
    ("FactorTermsList[2x^2 y+4x y,x]", "{2, y, 2*x + x^2}"),
    (
      "Factor[x^4+1,Extension->Sqrt[2]]",
      "-((-1 + Sqrt[2]*x - x^2)*(1 + Sqrt[2]*x + x^2))",
    ),
    ("Factor[x^2+1,GaussianIntegers->True]", "(-I + x)*(I + x)"),
    ("Factor[x^4+1,Modulus->5]", "(2 + x^2)*(3 + x^2)"),
    (
      "Factor[x^10-1]",
      "(-1 + x)*(1 + x)*(1 - x + x^2 - x^3 + x^4)*(1 + x + x^2 + x^3 + x^4)",
    ),
    (
      "Decompose[x^6+6x^4+x^3+9x^2+3x-5,x]",
      "{-5 + x + x^2, 3*x + x^3}",
    ),
    ("HornerForm[1+2x+3x^2+4x^3]", "1 + x*(2 + x*(3 + 4*x))"),
    (
      "SymmetricReduction[x^2+y^2,{x,y}]",
      "{-2*x*y + (x + y)^2, 0}",
    ),
    (
      "SymmetricReduction[x^3+y^3+z^3,{x,y,z}]",
      "{3*x*y*z + (x + y + z)^3 - 3*(x + y + z)*(x*y + x*z + y*z), 0}",
    ),
    (
      "InterpolatingPolynomial[{1,4,9,16},x]",
      "1 + (-1 + x)*(1 + x)",
    ),
    (
      "InterpolatingPolynomial[{{0,1},{1,3},{2,11}},x]",
      "1 + (2 + 3*(-1 + x))*x",
    ),
    ("MinimalPolynomial[Sqrt[2]+Sqrt[3],x]", "1 - 10*x^2 + x^4"),
    ("MinimalPolynomial[2^(1/3)+1,x]", "-3 + 3*x - 3*x^2 + x^3"),
    (
      "RootReduce[Sqrt[2]+Sqrt[3]]",
      "Root[1 - 10*#1^2 + #1^4 & , 4, 0]",
    ),
    ("ToRadicals[Root[#^3-2&,1]]", "2^(1/3)"),
    ("CountRoots[x^3-x+1,x]", "1"),
    ("CountRoots[x^4-5x^2+4,{x,0,3}]", "2"),
    ("Cyclotomic[12,x]", "1 - x^2 + x^4"),
    ("PrimitiveRootList[13]", "{2, 6, 7, 11}"),
  ]);
}

#[test]
fn region_integrals_2() {
  check(&[
    ("PrimitiveRoot[18]", "11"),
    ("MultiplicativeOrder[3,17]", "16"),
    ("JacobiSymbol[5,21]", "1"),
    ("KroneckerSymbol[-3,8]", "-1"),
    ("DivisorSigma[2,12]", "210"),
    ("EulerPhi[n]", "EulerPhi[n]"),
    ("CarmichaelLambda[56]", "6"),
    ("MoebiusMu[30]", "-1"),
    ("LiouvilleLambda[12]", "-1"),
    ("PrimeOmega[360]", "6"),
    ("PrimeNu[360]", "3"),
    ("SquaresR[2,25]", "12"),
    ("PowersRepresentations[50,2,2]", "{{1, 7}, {5, 5}}"),
    ("ChineseRemainder[{2,3,2},{3,5,7}]", "23"),
    ("ContinuedFraction[Sqrt[13]]", "{3, {1, 1, 1, 1, 6}}"),
    ("FromContinuedFraction[{3,{1,1,1,1,6}}]", "Sqrt[13]"),
    ("Convergents[Pi,4]", "{3, 22/7, 333/106, 355/113}"),
    ("Convergents[Sqrt[2],5]", "{1, 3/2, 7/5, 17/12, 41/29}"),
    ("FactorInteger[2/3]", "{{2, 1}, {3, -1}}"),
    (
      "FactorInteger[5,GaussianIntegers->True]",
      "{{-I, 1}, {1 + 2*I, 1}, {2 + I, 1}}",
    ),
    (
      "Divisors[5,GaussianIntegers->True]",
      "{1, 1 + 2*I, 2 + I, 5}",
    ),
    ("ExtendedGCD[12,18]", "{6, {-1, 1}}"),
    ("ExtendedGCD[a,b]", "ExtendedGCD[a, b]"),
    ("ModularInverse[3,11]", "4"),
    ("PowerMod[2,1/2,7]", "3"),
    ("PowerModList[4,1/2,15]", "{2, 7, 8, 13}"),
    ("QuadraticIrrationalQ[Sqrt[2]+1]", "True"),
    (
      "IntegerPartitions[6,{3}]",
      "{{4, 1, 1}, {3, 2, 1}, {2, 2, 2}}",
    ),
    ("FrobeniusNumber[{6,9,20}]", "43"),
    ("FrobeniusSolve[{2,3},7]", "{{2, 1}}"),
    (
      "Reduce[x^2==2 mod 7,x]",
      "x == -(Sqrt[14]*Sqrt[mod]) || x == Sqrt[14]*Sqrt[mod]",
    ),
    ("Reduce[x^2==2,x,Modulus->7]", "x == 3 || x == 4"),
    ("Solve[x^2==2,x,Modulus->7]", "{{x -> 3}, {x -> 4}}"),
    ("Solve[3x==4,x,Modulus->7]", "{{x -> 6}}"),
    (
      "Eigensystem[{{1,1,0},{1,1,1},{0,1,1}}]",
      "{{1 + Sqrt[2], 1, 1 - Sqrt[2]}, {{1, Sqrt[2], 1}, {-1, 0, 1}, {1, -Sqrt[2], 1}}}",
    ),
    (
      "Eigensystem[{{0,1,0},{1,0,1},{0,1,0}}]",
      "{{-Sqrt[2], Sqrt[2], 0}, {{1, -Sqrt[2], 1}, {1, Sqrt[2], 1}, {-1, 0, 1}}}",
    ),
    (
      "Eigensystem[{{3,1,0},{1,3,1},{0,1,3}}]",
      "{{3 + Sqrt[2], 3, 3 - Sqrt[2]}, {{1, Sqrt[2], 1}, {-1, 0, 1}, {1, -Sqrt[2], 1}}}",
    ),
    (
      "Eigensystem[{{1,2,0},{2,1,2},{0,2,1}}]",
      "{{1 + 2*Sqrt[2], 1 - 2*Sqrt[2], 1}, {{1, Sqrt[2], 1}, {1, -Sqrt[2], 1}, {-1, 0, 1}}}",
    ),
    (
      "Eigensystem[{{2,0,1},{0,2,0},{1,0,2}}]",
      "{{3, 2, 1}, {{1, 0, 1}, {0, 1, 0}, {-1, 0, 1}}}",
    ),
    (
      "Eigensystem[{{1,1,1},{1,1,1},{1,1,1}}]",
      "{{3, 0, 0}, {{1, 1, 1}, {-1, 0, 1}, {-1, 1, 0}}}",
    ),
    (
      "Eigensystem[{{2,-1,0},{-1,2,-1},{0,-1,2}}]",
      "{{2 + Sqrt[2], 2, 2 - Sqrt[2]}, {{1, -Sqrt[2], 1}, {-1, 0, 1}, {1, Sqrt[2], 1}}}",
    ),
    (
      "Eigensystem[{{0,1,1},{1,0,1},{1,1,0}}]",
      "{{2, -1, -1}, {{1, 1, 1}, {-1, 0, 1}, {-1, 1, 0}}}",
    ),
    (
      "Eigensystem[{{1,2,3},{2,4,6},{3,6,9}}]",
      "{{14, 0, 0}, {{1, 2, 3}, {-3, 0, 1}, {-2, 1, 0}}}",
    ),
    (
      "Eigensystem[{{2,1,1},{1,2,1},{1,1,2}}]",
      "{{4, 1, 1}, {{1, 1, 1}, {-1, 0, 1}, {-1, 1, 0}}}",
    ),
    (
      "Eigensystem[{{1,0,2},{0,3,0},{2,0,1}}]",
      "{{3, 3, -1}, {{1, 0, 1}, {0, 1, 0}, {-1, 0, 1}}}",
    ),
    ("Eigensystem[{{1,2},{2,1}}]", "{{3, -1}, {{1, 1}, {-1, 1}}}"),
    (
      "Eigensystem[{{1,-1,0},{-1,2,-1},{0,-1,1}}]",
      "{{3, 1, 0}, {{1, -2, 1}, {-1, 0, 1}, {1, 1, 1}}}",
    ),
    ("RegionMeasure[Disk[{0,0},r]]", "Pi*r^2"),
    ("Area[Triangle[{{0,0},{1,0},{0,1}}]]", "1/2"),
    ("Area[Polygon[{{0,0},{2,0},{2,1},{0,1}}]]", "2"),
    ("Volume[Ball[{0,0,0},r]]", "(4*Pi*r^3)/3"),
    ("Volume[Cylinder[{{0,0,0},{0,0,1}},r]]", "Pi*r^2"),
    ("Volume[Cone[{{0,0,0},{0,0,h}},r]]", "(Sqrt[h^2]*Pi*r^2)/3"),
    ("Volume[Ellipsoid[{0,0,0},{a,b,c}]]", "(4*a*b*c*Pi)/3"),
    ("SurfaceArea[Ball[]]", "4*Pi"),
    ("SurfaceArea[Cylinder[]]", "6*Pi"),
    ("SurfaceArea[Cuboid[]]", "6"),
    ("ArcLength[Circle[{0,0},r]]", "2*Pi*r"),
    ("ArcLength[{Cos[t],Sin[t],t},{t,0,2Pi}]", "2*Sqrt[2]*Pi"),
    (
      "ArcCurvature[{Cos[t],Sin[t],t},t]",
      "(1 + Cos[t]^2 + Sin[t]^2)^(-1)",
    ),
    (
      "RegionCentroid[Triangle[{{0,0},{1,0},{0,1}}]]",
      "{1/3, 1/3}",
    ),
    ("Perimeter[Rectangle[]]", "4"),
    ("Perimeter[Triangle[{{0,0},{3,0},{0,4}}]]", "12"),
    ("Perimeter[Ellipsoid[{0,0},{2,1}]]", "4*EllipticE[-3]"),
    ("Area[ImplicitRegion[x^2+y^2<=1,{x,y}]]", "Pi"),
    ("Area[ImplicitRegion[x^2/4+y^2<=1,{x,y}]]", "2*Pi"),
    (
      "Area[ParametricRegion[{r Cos[t],r Sin[t]},{{r,0,1},{t,0,Pi}}]]",
      "Pi/2",
    ),
    ("Volume[ImplicitRegion[x^2+y^2+z^2<=1,{x,y,z}]]", "(4*Pi)/3"),
    ("RegionBounds[Disk[{1,2},3]]", "{{-2, 4}, {-1, 5}}"),
    (
      "RegionBounds[Triangle[{{0,0},{1,0},{0,1}}]]",
      "{{0, 1}, {0, 1}}",
    ),
    ("Integrate[x y,{x,y}\\[Element]Disk[]]", "0"),
    ("Integrate[x^2+y^2,{x,y}\\[Element]Disk[]]", "Pi/2"),
    (
      "Integrate[1,{x,y}\\[Element]Triangle[{{0,0},{1,0},{0,1}}]]",
      "1/2",
    ),
    ("Integrate[x y z,{x,y,z}\\[Element]Cuboid[]]", "1/8"),
    ("Integrate[z,{x,y,z}\\[Element]Cone[]]", "-1/3*Pi"),
    ("Integrate[x^2,{x,y,z}\\[Element]Sphere[]]", "(4*Pi)/3"),
    ("RegionDistance[Disk[],{2,0}]", "1"),
    ("RegionNearest[Disk[],{2,0}]", "{1, 0}"),
    ("RegionMember[Disk[],{1/2,0}]", "True"),
    (
      "RegionMember[Disk[],{x,y}]",
      "Element[x | y, Reals] && x^2 + y^2 <= 1",
    ),
  ]);
}

#[test]
fn region_integrals_3() {
  check(&[
    ("SignedRegionDistance[Disk[],{0,0}]", "-1"),
    ("RegionDimension[Circle[]]", "1"),
    (
      "Circumsphere[{{0,0},{1,0},{0,1}}]",
      "Sphere[{1/2, 1/2}, 1/Sqrt[2]]",
    ),
    ("Insphere[{{0,0},{3,0},{0,4}}]", "Sphere[{1, 1}, 1]"),
    (
      "BoundingRegion[{{0,0},{1,2},{3,1}}]",
      "Rectangle[{0, 0}, {3, 2}]",
    ),
    ("TriangleCenter[{{0,0},{3,0},{0,4}},\"Incenter\"]", "{1, 1}"),
    ("TriangleMeasurement[{{0,0},{3,0},{0,4}},\"Inradius\"]", "1"),
    (
      "AngleBisector[{{1,0},{0,0},{0,1}}]",
      "InfiniteLine[{0, 0}, {1, 1}]",
    ),
    (
      "PerpendicularBisector[{{0,0},{1,1}}]",
      "InfiniteLine[{1/2, 1/2}, {1, -1}]",
    ),
    ("PlanarAngle[{{1,0},{0,0},{0,1}}]", "Pi/2"),
    ("VectorAngle[{1,0},{1,1}]", "Pi/4"),
    (
      "VectorAngle[{a,b},{c,d}]",
      "ArcCos[(a*Conjugate[c] + b*Conjugate[d])/(Sqrt[Abs[a]^2 + Abs[b]^2]*Sqrt[Abs[c]^2 + Abs[d]^2])]",
    ),
    ("RotationMatrix[t]", "{{Cos[t], -Sin[t]}, {Sin[t], Cos[t]}}"),
    (
      "RotationMatrix[Pi/3,{0,0,1}]",
      "{{1/2, -1/2*Sqrt[3], 0}, {Sqrt[3]/2, 1/2, 0}, {0, 0, 1}}",
    ),
    ("RotationMatrix[{{1,0},{0,1}}]", "{{0, -1}, {1, 0}}"),
    ("ReflectionMatrix[{1,1}]", "{{0, -1}, {-1, 0}}"),
    ("ScalingMatrix[{a,b}]", "{{a, 0}, {0, b}}"),
    ("ShearingMatrix[t,{1,0},{0,1}]", "{{1, Tan[t]}, {0, 1}}"),
    (
      "EulerMatrix[{a,b,c}]",
      "{{Cos[a]*Cos[b]*Cos[c] - Sin[a]*Sin[c], -(Cos[c]*Sin[a]) - Cos[a]*Cos[b]*Sin[c], Cos[a]*Sin[b]}, {Cos[b]*Cos[c]*Sin[a] + Cos[a]*Sin[c], Cos[a]*Cos[c] - Cos[b]*Sin[a]*Sin[c], Sin[a]*Sin[b]}, {-(Cos[c]*Sin[b]), Sin[b]*Sin[c], Cos[b]}}",
    ),
    (
      "RollPitchYawMatrix[{a,b,c}]",
      "{{Cos[a]*Cos[b], -(Cos[b]*Sin[a]), Sin[b]}, {Cos[c]*Sin[a] + Cos[a]*Sin[b]*Sin[c], Cos[a]*Cos[c] - Sin[a]*Sin[b]*Sin[c], -(Cos[b]*Sin[c])}, {-(Cos[a]*Cos[c]*Sin[b]) + Sin[a]*Sin[c], Cos[c]*Sin[a]*Sin[b] + Cos[a]*Sin[c], Cos[b]*Cos[c]}}",
    ),
    ("RotationTransform[Pi/2][{x,y}]", "{-y, x}"),
    (
      "RotationTransform[t,{1,1}]",
      "TransformationFunction[{{Cos[t], -Sin[t], 1 - Cos[t] + Sin[t]}, {Sin[t], Cos[t], 1 - Cos[t] - Sin[t]}, {0, 0, 1}}]",
    ),
    ("TranslationTransform[{1,2}][{x,y}]", "{1 + x, 2 + y}"),
    (
      "AffineTransform[{{a,b},{c,d}}][{x,y}]",
      "{a*x + b*y, c*x + d*y}",
    ),
    (
      "TransformationFunction[{{1,0,1},{0,1,2},{0,0,1}}][{x,y}]",
      "{1 + x, 2 + y}",
    ),
    (
      "InverseFunction[ScalingTransform[{2,3}]]",
      "TransformationFunction[{{1/2, 0, 0}, {0, 1/3, 0}, {0, 0, 1}}]",
    ),
    (
      "Composition[RotationTransform[Pi/2],TranslationTransform[{1,0}]]",
      "TransformationFunction[{{0, -1, 0}, {1, 0, 1}, {0, 0, 1}}]",
    ),
    (
      "CoordinateTransform[\"Polar\"->\"Cartesian\",{r,t}]",
      "{r*Cos[t], r*Sin[t]}",
    ),
    (
      "CoordinateTransform[\"Cartesian\"->\"Spherical\",{x,y,z}]",
      "{Sqrt[x^2 + y^2 + z^2], ArcTan[z, Sqrt[x^2 + y^2]], ArcTan[x, y]}",
    ),
    (
      "CoordinateTransformData[\"Spherical\"->\"Cartesian\",\"Mapping\",{r,t,p}]",
      "{r*Cos[p]*Sin[t], r*Sin[p]*Sin[t], r*Cos[t]}",
    ),
    (
      "CoordinateChartData[\"Spherical\",\"ScaleFactors\",{r,t,p}]",
      "{1, r, r*Sin[t]}",
    ),
    (
      "CoordinateChartData[\"Polar\",\"Metric\",{r,t}]",
      "{{1, 0}, {0, r^2}}",
    ),
    (
      "CoordinateChartData[\"Cylindrical\",\"VolumeFactor\",{r,t,z}]",
      "r",
    ),
    (
      "TransformedField[\"Polar\"->\"Cartesian\",r^2,{r,t}->{x,y}]",
      "x^2 + y^2",
    ),
    (
      "TransformedField[\"Cartesian\"->\"Polar\",x^2+y^2,{x,y}->{r,t}]",
      "r^2*Cos[t]^2 + r^2*Sin[t]^2",
    ),
    ("Grad[r^2 Sin[t],{r,t},\"Polar\"]", "{2*r*Sin[t], r*Cos[t]}"),
    (
      "Laplacian[r^n,{r,t,p},\"Spherical\"]",
      "2*n*r^(-2 + n) + (-1 + n)*n*r^(-2 + n)",
    ),
    ("Curl[{y,-x,z},{x,y,z}]", "{0, 0, -2}"),
    (
      "Curl[f[x,y],{x,y}]",
      "{-Derivative[0, 1][f][x, y], Derivative[1, 0][f][x, y]}",
    ),
    ("Div[{x^2,y^2,z^2},{x,y,z}]", "2*x + 2*y + 2*z"),
    ("Laplacian[Sin[x]Cos[y],{x,y}]", "-2*Cos[y]*Sin[x]"),
    ("VectorQ[{a,b}]", "True"),
    ("Wronskian[{Sin[x],Cos[x]},x]", "-1"),
    ("Wronskian[{E^x,E^(2x),E^(3x)},x]", "2*E^(6*x)"),
    (
      "VariationalD[y'[x]^2/2-y[x]^2/2,y[x],x]",
      "VariationalD[-1/2*y[x]^2 + Derivative[1][y][x]^2/2, y[x], x]",
    ),
    (
      "EulerEquations[y'[x]^2/2-y[x]^2/2,y[x],x]",
      "EulerEquations[-1/2*y[x]^2 + Derivative[1][y][x]^2/2, y[x], x]",
    ),
    (
      "FirstIntegrals[y'[x]^2/2-y[x]^2/2,y[x],x]",
      "FirstIntegrals[-1/2*y[x]^2 + Derivative[1][y][x]^2/2, y[x], x]",
    ),
    (
      "FourierSeries[x,x,3]",
      "I/E^(I*x) - I*E^(I*x) - (I/2)/E^((2*I)*x) + (I/2)*E^((2*I)*x) + (I/3)/E^((3*I)*x) - (I/3)*E^((3*I)*x)",
    ),
    (
      "FourierTrigSeries[x^2,x,3]",
      "Pi^2/3 + 4*(-Cos[x] + Cos[2*x]/4 - Cos[3*x]/9)",
    ),
    (
      "FourierSinSeries[x,x,3]",
      "-2*(-Sin[x] + Sin[2*x]/2 - Sin[3*x]/3)",
    ),
    (
      "FourierCosSeries[x,x,3]",
      "Pi/2 - (4*Cos[x])/Pi - (4*Cos[3*x])/(9*Pi)",
    ),
    (
      "FourierCoefficient[x,x,n]",
      "Piecewise[{{0, n == 0}}, (I*(-1)^n)/n]",
    ),
    ("FourierSinCoefficient[x,x,n]", "(-2*(-1)^n)/n"),
    ("FourierCosCoefficient[x^2,x,n]", "(4*(-1)^n)/n^2"),
    ("Integrate[1,{x,y}\\[Element]Disk[{0,0},r]]", "Pi*r^2"),
    ("Integrate[x^2,{x,y}\\[Element]Disk[{1,0},2]]", "8*Pi"),
    ("Integrate[x,{x,y}\\[Element]Rectangle[{0,0},{2,1}]]", "2"),
    (
      "Integrate[x+y,{x,y}\\[Element]Polygon[{{0,0},{1,0},{1,1}}]]",
      "1/2",
    ),
    ("Integrate[x y,{x,y}\\[Element]Triangle[]]", "1/24"),
    ("Integrate[x y,{x,y}\\[Element]Simplex[2]]", "1/24"),
    ("Integrate[1,{x,y,z}\\[Element]Ball[]]", "(4*Pi)/3"),
    ("Integrate[x^2,{x,y,z}\\[Element]Ball[]]", "(4*Pi)/15"),
    (
      "Integrate[x^2+y^2+z^2,{x,y,z}\\[Element]Ball[{0,0,0},2]]",
      "(128*Pi)/5",
    ),
    (
      "Integrate[z,{x,y,z}\\[Element]Cylinder[{{0,0,0},{0,0,1}},1]]",
      "Pi/2",
    ),
    (
      "Integrate[1,{x,y,z}\\[Element]Ellipsoid[{0,0,0},{1,2,3}]]",
      "8*Pi",
    ),
    (
      "Integrate[x,{x,y,z}\\[Element]Tetrahedron[{{0,0,0},{1,0,0},{0,1,0},{0,0,1}}]]",
      "1/24",
    ),
    ("Integrate[1,{x,y}\\[Element]Circle[]]", "2*Pi"),
    ("Integrate[x^2,{x,y}\\[Element]Circle[]]", "Pi"),
    (
      "Integrate[x,{x,y}\\[Element]Line[{{0,0},{1,1}}]]",
      "1/Sqrt[2]",
    ),
    (
      "Integrate[x y,{x,y}\\[Element]Line[{{0,0},{1,0},{1,1}}]]",
      "1/2",
    ),
    ("Integrate[1,x\\[Element]Interval[{0,2}]]", "2"),
    (
      "Integrate[x y,{x,y}\\[Element]ImplicitRegion[x^2+y^2<=1&&x>0&&y>0,{x,y}]]",
      "1/8",
    ),
    (
      "Integrate[1,{x,y}\\[Element]ImplicitRegion[0<y<x^2&&0<x<1,{x,y}]]",
      "1/3",
    ),
    (
      "Integrate[x,{x,y}\\[Element]ImplicitRegion[y>x^2&&y<x,{x,y}]]",
      "1/12",
    ),
    (
      "Integrate[Exp[-x^2-y^2],{x,y}\\[Element]FullRegion[2]]",
      "Pi",
    ),
    (
      "Integrate[Sqrt[x^2+y^2],{x,y}\\[Element]Disk[]]",
      "(2*Pi)/3",
    ),
    (
      "Integrate[f[x,y],{x,y}\\[Element]Disk[]]",
      "Integrate[f[x, y], Element[{x, y}, Disk[{0, 0}]]]",
    ),
    (
      "Integrate[f[x,y],{x,y}\\[Element]Rectangle[]]",
      "Integrate[f[x, y], Element[{x, y}, Rectangle[{0, 0}]]]",
    ),
    ("Integrate[1,p\\[Element]Disk[]]", "Pi"),
    ("Integrate[x,{x,y}\\[Element]Annulus[{0,0},{1,2}]]", "0"),
  ]);
}

#[test]
fn region_integrals_4() {
  check(&[
    ("Integrate[1,{x,y}\\[Element]Annulus[{0,0},{1,2}]]", "3*Pi"),
    ("Integrate[y,{x,y}\\[Element]Disk[{0,0},1,{0,Pi}]]", "2/3"),
    ("Integrate[1,{x,y,z}\\[Element]Sphere[]]", "4*Pi"),
    (
      "Integrate[z^2,{x,y,z}\\[Element]Sphere[{0,0,0},r]]",
      "(4*Pi*r^4)/3",
    ),
    (
      "Integrate[x,{x,y,z}\\[Element]Triangle[{{0,0,0},{1,0,0},{0,1,1}}]]",
      "1/(3*Sqrt[2])",
    ),
    ("Integrate[1,{x,y}\\[Element]Point[{0,0}]]", "1"),
    ("Integrate[x+y,{x,y}\\[Element]Point[{{1,2},{3,4}}]]", "10"),
    (
      "Integrate[x,{x,y}\\[Element]Parallelogram[{0,0},{{1,0},{1,1}}]]",
      "1",
    ),
    ("Area[ImplicitRegion[x^2<=y<=1,{x,y}]]", "4/3"),
    ("Area[ImplicitRegion[x^2+y^2<=r^2,{x,y}]]", "Pi*r^2"),
    ("Area[ImplicitRegion[Abs[x]+Abs[y]<=1,{x,y}]]", "2"),
    ("Area[ImplicitRegion[y>=0&&y<=1-x^2,{x,y}]]", "4/3"),
    ("Area[ImplicitRegion[1<=x^2+y^2<=4,{x,y}]]", "3*Pi"),
    ("RegionMeasure[ImplicitRegion[x^2+y^2<=1,{x,y}]]", "Pi"),
    ("RegionMeasure[ImplicitRegion[x^2+y^2==1,{x,y}]]", "2*Pi"),
    ("RegionMeasure[ImplicitRegion[0<=x<=1,{x}]]", "1"),
    (
      "RegionCentroid[ImplicitRegion[x^2+y^2<=1&&y>=0,{x,y}]]",
      "{0, 4/(3*Pi)}",
    ),
    (
      "RegionCentroid[ImplicitRegion[x^2<=y<=1,{x,y}]]",
      "{0, 3/5}",
    ),
    (
      "RegionBounds[ImplicitRegion[x^2+y^2<=1,{x,y}]]",
      "{{-1, 1}, {-1, 1}}",
    ),
    ("Volume[ImplicitRegion[x^2+y^2<=z<=1,{x,y,z}]]", "Pi/2"),
    (
      "Volume[ImplicitRegion[x+y+z<=1&&x>=0&&y>=0&&z>=0,{x,y,z}]]",
      "1/6",
    ),
    (
      "RegionMember[Ball[],{x,y,z}]",
      "Element[x | y | z, Reals] && x^2 + y^2 + z^2 <= 1",
    ),
    (
      "RegionMember[Rectangle[],{x,y}]",
      "Element[x | y, Reals] && 0 <= x <= 1 && 0 <= y <= 1",
    ),
    (
      "RegionMember[Triangle[{{0,0},{1,0},{0,1}}],{x,y}]",
      "Element[x | y, Reals] && x >= 0 && y >= 0 && x + y <= 1",
    ),
    (
      "RegionMember[Circle[],{x,y}]",
      "Element[x | y, Reals] && x^2 + y^2 == 1",
    ),
    (
      "RegionMember[Cuboid[],{x,y,z}]",
      "Element[x | y | z, Reals] && 0 <= x <= 1 && 0 <= y <= 1 && 0 <= z <= 1",
    ),
    (
      "RegionMember[ImplicitRegion[x^2+y^2<=1,{x,y}],{a,b}]",
      "Element[a | b, Reals] && a^2 + b^2 <= 1",
    ),
    (
      "RegionMember[ImplicitRegion[x^2+y^2<=1,{x,y}],{1/2,1/2}]",
      "True",
    ),
    (
      "RegionMember[Interval[{0,1}],x]",
      "RegionMember[Interval[{0, 1}], x]",
    ),
    (
      "RegionMember[Sphere[],{x,y,z}]",
      "Element[x | y | z, Reals] && x^2 + y^2 + z^2 == 1",
    ),
    (
      "RegionMember[Ellipsoid[{0,0},{2,1}],{x,y}]",
      "Element[x | y, Reals] && x^2 + 4*y^2 <= 4",
    ),
    (
      "RegionMember[Annulus[{0,0},{1,2}],{x,y}]",
      "Element[x | y, Reals] && 1 <= x^2 + y^2 <= 4",
    ),
    (
      "CoordinateChartData[\"Spherical\",\"Metric\",{r,t,p}]",
      "{{1, 0, 0}, {0, r^2, 0}, {0, 0, r^2*Sin[t]^2}}",
    ),
    (
      "CoordinateChartData[\"Spherical\",\"VolumeFactor\",{r,t,p}]",
      "r^2*Sin[t]",
    ),
    (
      "CoordinateChartData[\"Cylindrical\",\"ScaleFactors\",{r,t,z}]",
      "{1, r, 1}",
    ),
    (
      "CoordinateChartData[\"Cylindrical\",\"Metric\",{r,t,z}]",
      "{{1, 0, 0}, {0, r^2, 0}, {0, 0, 1}}",
    ),
    (
      "CoordinateChartData[\"Cartesian\",\"Metric\",{x,y,z}]",
      "{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}",
    ),
    (
      "CoordinateChartData[\"Cartesian\",\"ScaleFactors\",{x,y,z}]",
      "{1, 1, 1}",
    ),
    (
      "CoordinateChartData[\"Polar\",\"ScaleFactors\",{r,t}]",
      "{1, r}",
    ),
    ("CoordinateChartData[\"Polar\",\"VolumeFactor\",{r,t}]", "r"),
    (
      "CoordinateChartData[\"Polar\",\"InverseMetric\",{r,t}]",
      "{{1, 0}, {0, r^(-2)}}",
    ),
    (
      "CoordinateChartData[\"Spherical\",\"InverseMetric\",{r,t,p}]",
      "{{1, 0, 0}, {0, r^(-2), 0}, {0, 0, Csc[t]^2/r^2}}",
    ),
    ("CoordinateChartData[\"Spherical\",\"Dimension\"]", "3"),
    (
      "CoordinateChartData[\"Spherical\",\"CoordinateRangeAssumptions\",{r,t,p}]",
      "r > 0 && 0 < t < Pi && Inequality[-Pi, Less, p, LessEqual, Pi]",
    ),
    (
      "CoordinateChartData[\"Polar\",\"CoordinateRangeAssumptions\",{r,t}]",
      "r > 0 && Inequality[-Pi, Less, t, LessEqual, Pi]",
    ),
    (
      "CoordinateChartData[\"Spherical\",\"StandardCoordinateNames\"]",
      "{\"r\", \"θ\", \"φ\"}",
    ),
    (
      "CoordinateChartData[\"Spherical\",\"Properties\"]",
      "{\"AlternateCoordinateNames\", \"CoordinateRangeAssumptions\", \"Dimension\", \"InverseMetric\", \"Metric\", \"ParameterRangeAssumptions\", \"ScaleFactors\", \"StandardCoordinateNames\", \"StandardName\", \"VolumeFactor\"}",
    ),
    (
      "CoordinateChartData[\"ParabolicCylindrical\",\"ScaleFactors\",{u,v,z}]",
      "{Sqrt[u^2 + v^2], Sqrt[u^2 + v^2], 1}",
    ),
    (
      "CoordinateChartData[\"Toroidal\",\"ScaleFactors\",{s,t,p}]",
      "{/(-Cos[t] + Cosh[s]), /(-Cos[t] + Cosh[s]), (*Sinh[s])/(-Cos[t] + Cosh[s])}",
    ),
    (
      "CoordinateChartData[\"Bipolar\",\"ScaleFactors\",{s,t}]",
      "{/(-Cos[s] + Cosh[t]), /(-Cos[s] + Cosh[t])}",
    ),
    (
      "VectorAngle[{a,b},{1,0}]",
      "ArcCos[a/Sqrt[Abs[a]^2 + Abs[b]^2]]",
    ),
    (
      "VectorAngle[{x},{y}]",
      "ArcCos[(x*Conjugate[y])/(Abs[x]*Abs[y])]",
    ),
    ("ArcCurvature[{t,t^2},t]", "2/(1 + 4*t^2)^(3/2)"),
    (
      "ArcCurvature[{t,t^2,t^3},t]",
      "(2*Sqrt[1 + 9*t^2 + 9*t^4])/(1 + 4*t^2 + 9*t^4)^(3/2)",
    ),
    ("ArcCurvature[{r Cos[t],r Sin[t]},t]", "Sqrt[r^(-2)]"),
    (
      "ArcCurvature[Sin[x],x]",
      "RealAbs[Sin[x]]/(1 + Cos[x]^2)^(3/2)",
    ),
    ("ArcCurvature[{Cos[t],Sin[t]},t]", "1"),
    (
      "ArcCurvature[{a Cos[t],b Sin[t]},t]",
      "Sqrt[(a^2*b^2)/(b^2*Cos[t]^2 + a^2*Sin[t]^2)^3]",
    ),
    ("ArcLength[{Cos[t]^3,Sin[t]^3},{t,0,Pi/2}]", "3/2"),
    ("ArcLength[Cosh[x],{x,0,1}]", "Sinh[1]"),
    (
      "ArcLength[{Exp[t],t},{t,0,1}]",
      "-Sqrt[2] + Sqrt[1 + E^2] + ArcTanh[Sqrt[2]] - ArcTanh[Sqrt[1 + E^2]]",
    ),
    (
      "ArcLength[Log[x],{x,1,2}]",
      "-Sqrt[2] + Sqrt[5] + ArcTanh[Sqrt[2]] - ArcTanh[Sqrt[5]]",
    ),
    ("ArcLength[{t-Sin[t],1-Cos[t]},{t,0,2Pi}]", "8"),
    (
      "RegionConvert[Circle[],\"Implicit\"]",
      "ImplicitRegion[^2 + ^2 == 1, {, }]",
    ),
    (
      "RegionConvert[Sphere[],\"Implicit\"]",
      "ImplicitRegion[^2 + ^2 + ^2 == 1, {, , }]",
    ),
    (
      "RegionConvert[Annulus[{0,0},{1,2}],\"Implicit\"]",
      "ImplicitRegion[1 <= ^2 + ^2 <= 4, {, }]",
    ),
    (
      "RegionConvert[Ellipsoid[{0,0},{2,1}],\"Implicit\"]",
      "ImplicitRegion[^2 + 4*^2 <= 4, {, }]",
    ),
    (
      "RegionConvert[Triangle[{{0,0},{1,0},{0,1}}],\"Implicit\"]",
      "ImplicitRegion[ >= 0 &&  >= 0 &&  +  <= 1, {, }]",
    ),
    (
      "RegionConvert[Triangle[{{0,0},{2,1},{1,3}}],\"Implicit\"]",
      "ImplicitRegion[3* >=  && 2* >=  && 2* +  <= 5, {, }]",
    ),
    (
      "RegionConvert[Interval[{0,1}],\"Implicit\"]",
      "ImplicitRegion[0 <=  <= 1, {}]",
    ),
    (
      "RegionConvert[Disk[{1,2},3],\"Implicit\"]",
      "ImplicitRegion[(-1 + )^2 + (-2 + )^2 <= 9, {, }]",
    ),
    (
      "RegionMember[Triangle[{{0,0},{2,1},{1,3}}],{x,y}]",
      "Element[x | y, Reals] && 3*x >= y && 2*y >= x && 2*x + y <= 5",
    ),
    (
      "RegionMember[Disk[{1,2},3],{x,y}]",
      "Element[x | y, Reals] && (-1 + x)^2 + (-2 + y)^2 <= 9",
    ),
    (
      "RegionMember[Ball[{0,0,1},2],{x,y,z}]",
      "Element[x | y | z, Reals] && x^2 + y^2 + (-1 + z)^2 <= 4",
    ),
    (
      "RegionMember[Circle[{1,0},2],{x,y}]",
      "Element[x | y, Reals] && (-1 + x)^2 + y^2 == 4",
    ),
    (
      "RegionMember[Rectangle[{0,0},{2,3}],{a,b}]",
      "Element[a | b, Reals] && 0 <= a <= 2 && 0 <= b <= 3",
    ),
    (
      "RegionMember[Point[{1,2}],{x,y}]",
      "Element[x | y, Reals] && x == 1 && y == 2",
    ),
    (
      "RegionMember[Polygon[{{0,0},{1,0},{1,1},{0,1}}],{x,y}]",
      "Element[x | y, Reals] && y >= 0 && x <= 1 && y <= 1 && x >= 0",
    ),
    (
      "Eigenvectors[{{2,1,0},{1,2,1},{0,1,2}}]",
      "{{1, Sqrt[2], 1}, {-1, 0, 1}, {1, -Sqrt[2], 1}}",
    ),
    (
      "Eigenvectors[{{0,1,0},{1,0,0},{0,0,Sqrt[2]}}]",
      "{{0, 0, 1}, {-1, 1, 0}, {1, 1, 0}}",
    ),
  ]);
}

#[test]
fn region_integrals_5() {
  check(&[
    (
      "Eigensystem[{{5,2,0},{2,5,2},{0,2,5}}]",
      "{{5 + 2*Sqrt[2], 5, 5 - 2*Sqrt[2]}, {{1, Sqrt[2], 1}, {-1, 0, 1}, {1, -Sqrt[2], 1}}}",
    ),
    (
      "Eigensystem[{{1,1,0,0},{1,1,0,0},{0,0,1,2},{0,0,2,1}}]",
      "{{3, 2, -1, 0}, {{0, 0, 1, 1}, {1, 1, 0, 0}, {0, 0, -1, 1}, {-1, 1, 0, 0}}}",
    ),
    (
      "Eigensystem[{{4,1,1},{1,3,2},{1,2,3}}]",
      "{{6, 3, 1}, {{1, 1, 1}, {-2, 1, 1}, {0, -1, 1}}}",
    ),
    (
      "Eigensystem[{{1,3,0},{3,1,3},{0,3,1}}]",
      "{{1 + 3*Sqrt[2], 1 - 3*Sqrt[2], 1}, {{1, Sqrt[2], 1}, {1, -Sqrt[2], 1}, {-1, 0, 1}}}",
    ),
    (
      "Eigensystem[{{0,2,0},{1,0,1},{0,2,0}}]",
      "{{-2, 2, 0}, {{1, -1, 1}, {1, 1, 1}, {-1, 0, 1}}}",
    ),
    (
      "Eigensystem[{{1,1,0},{2,1,1},{0,1,1}}]",
      "{{1 + Sqrt[3], 1, 1 - Sqrt[3]}, {{1, Sqrt[3], 1}, {-1, 0, 2}, {1, -Sqrt[3], 1}}}",
    ),
    (
      "Eigensystem[{{2,1,0},{1,3,1},{0,1,2}}]",
      "{{4, 2, 1}, {{1, 2, 1}, {-1, 0, 1}, {1, -1, 1}}}",
    ),
    (
      "Eigensystem[{{2,1,0},{1,1,1},{0,1,2}}]",
      "{{3, 2, 0}, {{1, 1, 1}, {-1, 0, 1}, {1, -2, 1}}}",
    ),
    (
      "Eigensystem[{{0,1,1,0},{1,0,0,1},{1,0,0,1},{0,1,1,0}}]",
      "{{-2, 2, 0, 0}, {{1, -1, -1, 1}, {1, 1, 1, 1}, {-1, 0, 0, 1}, {0, -1, 1, 0}}}",
    ),
    (
      "Integrate[Sqrt[1+1/x^2],{x,1,2}]",
      "-Sqrt[2] + Sqrt[5] + ArcTanh[Sqrt[2]] - ArcTanh[Sqrt[5]]",
    ),
    (
      "Integrate[Sqrt[1+E^(2t)],t]",
      "Sqrt[1 + E^(2*t)] - ArcTanh[Sqrt[1 + E^(2*t)]]",
    ),
    (
      "Integrate[Sqrt[1+E^(2t)],{t,0,1}]",
      "-Sqrt[2] + Sqrt[1 + E^2] + ArcTanh[Sqrt[2]] - ArcTanh[Sqrt[1 + E^2]]",
    ),
    ("Integrate[Sqrt[Cosh[x]^2],{x,0,1}]", "Sinh[1]"),
    (
      "Integrate[Sqrt[1+E^x],x]",
      "2*Sqrt[1 + E^x] - 2*ArcTanh[Sqrt[1 + E^x]]",
    ),
    ("Integrate[1/Sqrt[1+E^x],x]", "-2*ArcTanh[Sqrt[1 + E^x]]"),
    (
      "Integrate[Sqrt[1+x^2]/x,x]",
      "Sqrt[1 + x^2] - ArcTanh[Sqrt[1 + x^2]]",
    ),
    (
      "Integrate[Sqrt[1-x^2]/x,x]",
      "Sqrt[1 - x^2] - ArcTanh[Sqrt[1 - x^2]]",
    ),
    (
      "Integrate[Sqrt[x^2-1]/x,x]",
      "Sqrt[-1 + x^2] - ArcTan[Sqrt[-1 + x^2]]",
    ),
    ("Integrate[1/(x Sqrt[1+x^2]),x]", "-ArcTanh[Sqrt[1 + x^2]]"),
    ("Integrate[Sqrt[Cos[t]^2 Sin[t]^2],{t,0,Pi/2}]", "1/2"),
    ("Integrate[Sqrt[1-Cos[t]],{t,0,2Pi}]", "4*Sqrt[2]"),
    ("Integrate[Sqrt[1+Cos[t]],{t,0,Pi}]", "2*Sqrt[2]"),
    ("Integrate[Sqrt[2-2Cos[t]],{t,0,2Pi}]", "8"),
    ("Integrate[Sqrt[(1-Cos[t])^2+Sin[t]^2],{t,0,2Pi}]", "8"),
    ("ArcCurvature[x^2,x]", "2/(1 + 4*x^2)^(3/2)"),
    ("ArcCurvature[x^3,x]", "(6*RealAbs[x])/(1 + 9*x^4)^(3/2)"),
    ("ArcCurvature[Exp[x],x]", "E^x/(1 + E^(2*x))^(3/2)"),
    ("ArcCurvature[Log[x],x]", "RealAbs[x]/(1 + x^2)^(3/2)"),
    ("ArcCurvature[-x^2,x]", "2/(1 + 4*x^2)^(3/2)"),
    (
      "ArcCurvature[{t,Sin[t]},t]",
      "RealAbs[Sin[t]]/(1 + Cos[t]^2)^(3/2)",
    ),
    (
      "ArcCurvature[{t,t^3},t]",
      "(6*RealAbs[t])/(1 + 9*t^4)^(3/2)",
    ),
    (
      "ArcCurvature[{2Cos[t],3Sin[t]},t]",
      "6/(9*Cos[t]^2 + 4*Sin[t]^2)^(3/2)",
    ),
    ("ArcCurvature[{t^2,t^3},t]", "6*Sqrt[1/(t^2*(4 + 9*t^2)^3)]"),
    ("ArcCurvature[{t,t^2,0},t]", "2/(1 + 4*t^2)^(3/2)"),
    (
      "ArcCurvature[{Cos[t],Sin[t],2t},t]",
      "(4 + Cos[t]^2 + Sin[t]^2)^(-1)",
    ),
    (
      "ArcCurvature[{a Cos[t],a Sin[t],b t},t]",
      "Sqrt[a^2/(b^2 + a^2*Cos[t]^2 + a^2*Sin[t]^2)^2]",
    ),
    ("ArcCurvature[{t,2t},t]", "0"),
    ("ArcCurvature[Sqrt[1-x^2],x]", "1"),
    (
      "ArcCurvature[{t-Sin[t],1-Cos[t]},t]",
      "Sqrt[(-Cos[t] + Cos[t]^2 + Sin[t]^2)^2/(1 - 2*Cos[t] + Cos[t]^2 + Sin[t]^2)^3]",
    ),
    (
      "FrenetSerretSystem[{t,t^2},t]",
      "{{2/(1 + 4*t^2)^(3/2)}, {{1/Sqrt[1 + 4*t^2], (2*t)/Sqrt[1 + 4*t^2]}, {(-2*t)/Sqrt[1 + 4*t^2], 1/Sqrt[1 + 4*t^2]}}}",
    ),
    ("Factor[-Pi+E*Pi]", "(-1 + E)*Pi"),
    ("Factor[(-Pi+E*Pi)/E]", "((-1 + E)*Pi)/E"),
    ("Factor[E+E^2]", "E*(1 + E)"),
    ("Factor[2 Pi+2E Pi]", "2*(1 + E)*Pi"),
    ("Factor[Pi^2-1]", "(-1 + Pi)*(1 + Pi)"),
    ("Factor[E^2-Pi^2]", "(E - Pi)*(E + Pi)"),
    ("Factor[1+2E+E^2]", "(1 + E)^2"),
    ("Factor[Pi/2+E Pi/3]", "((3 + 2*E)*Pi)/6"),
    ("Factor[Pi+1]", "1 + Pi"),
    ("Factor[E^2+E^(-1)]", "((1 + E)*(1 - E + E^2))/E"),
    ("Factor[Pi x+Pi]", "Pi*(1 + x)"),
    ("Factor[x^2-Pi^2]", "-((Pi - x)*(Pi + x))"),
    ("Factor[E x+E]", "E*(1 + x)"),
    ("Factor[3 Pi]", "3*Pi"),
    (
      "Factor[EulerGamma^2-EulerGamma]",
      "(-1 + EulerGamma)*EulerGamma",
    ),
    ("Factor[Degree^2+Degree]", "Degree*(1 + Degree)"),
    (
      "Factor[GoldenRatio^2-1]",
      "(-1 + GoldenRatio)*(1 + GoldenRatio)",
    ),
    ("Factor[Pi^2+2]", "2 + Pi^2"),
    ("Cancel[(E^2-1)/(E-1)]", "1 + E"),
    ("Together[1/E+1/Pi]", "(E + Pi)/(E*Pi)"),
    ("Simplify[(E^2-1)/(E-1)]", "1 + E"),
    (
      "Integrate[Sqrt[1+E^t],{t,0,1}]",
      "-2*(Sqrt[2] - Sqrt[1 + E] - ArcTanh[Sqrt[2]] + ArcTanh[Sqrt[1 + E]])",
    ),
    ("Integrate[E^t/(1+E^(2t)),{t,0,1}]", "-1/4*Pi + ArcTan[E]"),
    ("Integrate[1/(E^t+E^(-t)),{t,0,1}]", "-1/4*Pi + ArcTan[E]"),
    (
      "Integrate[Sqrt[E^t-1],{t,0,1}]",
      "2*(Sqrt[-1 + E] - ArcTan[Sqrt[-1 + E]])",
    ),
    (
      "Integrate[E^(2t)/(1+E^t),{t,0,1}]",
      "-1 + E + Log[2] - Log[1 + E]",
    ),
    ("Integrate[Sqrt[1+Sqrt[x]],{x,0,1}]", "(8*(1 + Sqrt[2]))/15"),
    ("Integrate[Sqrt[x]/(1+x),{x,0,1}]", "2 - Pi/2"),
    ("Integrate[x^3 Sqrt[1+x^2],{x,0,1}]", "(2*(1 + Sqrt[2]))/15"),
    (
      "Integrate[1/(x^2 Sqrt[1+x^2]),{x,1,2}]",
      "Sqrt[2] - Sqrt[5]/2",
    ),
    ("Integrate[Log[1+Sqrt[x]],{x,0,1}]", "1/2"),
    ("Integrate[x/(1+x^4),{x,0,1}]", "Pi/8"),
    (
      "Integrate[Cos[Log[x]],{x,1,2}]",
      "-1/2 + Cos[Log[2]] + Sin[Log[2]]",
    ),
    ("Integrate[ArcTan[Sqrt[x]],{x,0,1}]", "(-2 + Pi)/2"),
    ("Integrate[E^Sqrt[x],{x,0,1}]", "2"),
    ("Integrate[Sin[Sqrt[x]],{x,0,1}]", "-2*Cos[1] + 2*Sin[1]"),
    ("Integrate[1/(2+Cos[x]),{x,0,Pi/2}]", "Pi/(3*Sqrt[3])"),
    ("Integrate[1/(1+Sin[x]),{x,0,Pi/2}]", "1"),
    (
      "Integrate[x Tan[x]^2,{x,0,Pi/4}]",
      "(8*Pi - Pi^2 - 16*Log[2])/32",
    ),
  ]);
}

#[test]
fn messages_for_region_integrals() {
  check_messages(&[
    (
      "HessenbergDecomposition[{{1,2},{3,4}}]",
      "HessenbergDecomposition::schurf: HessenbergDecomposition has received a matrix with infinite precision.",
    ),
    (
      "RegionCentroid[HalfDisk[]]",
      "RegionCentroid::reg: HalfDisk[] is not a correctly specified region.",
    ),
  ]);
}

#[test]
fn exponential_moments_of_discrete_uniform_variables() {
  check(&[
    (
      "Expectation[Exp[2x],x\\[Distributed]DiscreteUniformDistribution[{0,3}]]",
      "(1 + E^2 + E^4 + E^6)/4",
    ),
    (
      "Expectation[Exp[x],x\\[Distributed]DiscreteUniformDistribution[{1,4}]]",
      "(E*(1 + E + E^2 + E^3))/4",
    ),
    (
      "Expectation[Exp[x],x\\[Distributed]DiscreteUniformDistribution[{1,3}]]",
      "(E*(1 + E + E^2))/3",
    ),
    (
      "Expectation[Exp[3x],x\\[Distributed]DiscreteUniformDistribution[{2,5}]]",
      "(E^6*(1 + E^3 + E^6 + E^9))/4",
    ),
    (
      "Expectation[Exp[-x],x\\[Distributed]DiscreteUniformDistribution[{1,3}]]",
      "(1 + E + E^2)/(3*E^3)",
    ),
    (
      "Expectation[x^2,x\\[Distributed]DiscreteUniformDistribution[{1,6}]]",
      "91/6",
    ),
  ]);
}

#[test]
fn integral_transforms() {
  check(&[
    (
      "DSolve[y''[x]+y[x]==Sin[x],y[x],x]",
      "{{y[x] -> C[1]*Cos[x] + C[2]*Sin[x] + (-2*x*Cos[x] - 2*Cos[x]^2*Sin[x] + Cos[x]*Sin[2*x])/4}}",
    ),
    (
      "DSolve[{y'[x]==y[x](1-y[x]),y[0]==1/2},y[x],x]",
      "{{y[x] -> E^x/(1 + E^x)}}",
    ),
    (
      "DSolve[x y'[x]+y[x]==x^2,y[x],x]",
      "{{y[x] -> x^2/3 + C[1]/x}}",
    ),
    (
      "DSolve[y'[x]+2x y[x]==x,y[x],x]",
      "{{y[x] -> 1/2 + C[1]/E^x^2}}",
    ),
    (
      "DSolve[y''[x]-2y'[x]+y[x]==E^x,y[x],x]",
      "{{y[x] -> (E^x*x^2)/2 + E^x*C[1] + E^x*x*C[2]}}",
    ),
    (
      "DSolve[x^2 y''[x]+x y'[x]-y[x]==0,y[x],x]",
      "{{y[x] -> C[1]/x + x*C[2]}}",
    ),
    (
      "DSolve[{y''[x]+4y[x]==0,y[0]==1,y'[0]==0},y[x],x]",
      "{{y[x] -> Cos[2*x]}}",
    ),
    (
      "DSolve[{x'[t]==y[t],y'[t]==-x[t]},{x[t],y[t]},t]",
      "{{x[t] -> C[1]*Cos[t] + C[2]*Sin[t], y[t] -> C[2]*Cos[t] - C[1]*Sin[t]}}",
    ),
    (
      "DSolve[{x'[t]==x[t]+y[t],y'[t]==x[t]-y[t]},{x[t],y[t]},t]",
      "{{x[t] -> ((2 - Sqrt[2] + 2*E^(2*Sqrt[2]*t) + Sqrt[2]*E^(2*Sqrt[2]*t))*C[1])/(4*E^(Sqrt[2]*t)) + ((-1 + E^(2*Sqrt[2]*t))*C[2])/(2*Sqrt[2]*E^(Sqrt[2]*t)), y[t] -> ((-1 + E^(2*Sqrt[2]*t))*C[1])/(2*Sqrt[2]*E^(Sqrt[2]*t)) - ((-2 - Sqrt[2] - 2*E^(2*Sqrt[2]*t) + Sqrt[2]*E^(2*Sqrt[2]*t))*C[2])/(4*E^(Sqrt[2]*t))}}",
    ),
    (
      "DSolve[y'[x]==y[x]^2,y[x],x]",
      "{{y[x] -> (-x - C[1])^(-1)}}",
    ),
    (
      "DSolve[y'[x]==x/y[x],y[x],x]",
      "{{y[x] -> -Sqrt[x^2 + 2*C[1]]}, {y[x] -> Sqrt[x^2 + 2*C[1]]}}",
    ),
    (
      "DSolve[y'''[x]==y[x],y[x],x]",
      "{{y[x] -> E^x*C[1] + (C[2]*Cos[(Sqrt[3]*x)/2])/E^(x/2) + (C[3]*Sin[(Sqrt[3]*x)/2])/E^(x/2)}}",
    ),
    (
      "DSolve[y''''[x]==0,y[x],x]",
      "{{y[x] -> C[1] + x*C[2] + x^2*C[3] + x^3*C[4]}}",
    ),
    (
      "DSolve[y'[x]==a y[x]+b,y[x],x]",
      "{{y[x] -> -(b/a) + E^(a*x)*C[1]}}",
    ),
    (
      "DSolve[(1-x^2)y''[x]-2x y'[x]+2y[x]==0,y[x],x]",
      "{{y[x] -> x*C[1] + C[2]*(-1 + x*(-1/2*Log[1 - x] + Log[1 + x]/2))}}",
    ),
    (
      "DSolve[y''[x]==x y[x],y[x],x]",
      "{{y[x] -> AiryAi[x]*C[1] + AiryBi[x]*C[2]}}",
    ),
    (
      "DSolve[x y''[x]+y'[x]+x y[x]==0,y[x],x]",
      "{{y[x] -> BesselJ[0, x]*C[1] + BesselY[0, x]*C[2]}}",
    ),
    (
      "DSolve[D[u[x,t],t]==D[u[x,t],x],u[x,t],{x,t}]",
      "{{u[x, t] -> C[1][t + x]}}",
    ),
    (
      "DSolve[y'[x]==Tan[x]y[x],y[x],x]",
      "{{y[x] -> C[1]*Sec[x]}}",
    ),
    (
      "DSolve[y''[x]+y'[x]+y[x]==0,y[x],x]",
      "{{y[x] -> (C[2]*Cos[(Sqrt[3]*x)/2])/E^(x/2) + (C[1]*Sin[(Sqrt[3]*x)/2])/E^(x/2)}}",
    ),
    (
      "DSolve[y'[x]==1+y[x]^2,y[x],x]",
      "{{y[x] -> Tan[x + C[1]]}}",
    ),
    (
      "DSolve[y'[x]^2==y[x],y[x],x]",
      "{{y[x] -> (x^2 - 2*x*C[1] + C[1]^2)/4}, {y[x] -> (x^2 + 2*x*C[1] + C[1]^2)/4}}",
    ),
    ("DSolveValue[{y'[x]==y[x],y[0]==1},y[x],x]", "E^x"),
    (
      "DSolveValue[{y''[x]==-y[x],y[0]==0,y'[0]==1},y[Pi/2],x]",
      "1",
    ),
    (
      "RSolve[a[n+1]==2a[n]+1,a[n],n]",
      "{{a[n] -> 2^n*(1 - 2^(-n)) + 2^(-1 + n)*C[1]}}",
    ),
    (
      "RSolve[{a[n+2]==a[n+1]+a[n],a[0]==0,a[1]==1},a[n],n]",
      "{{a[n] -> Fibonacci[n]}}",
    ),
    (
      "RSolve[a[n+1]==n a[n],a[n],n]",
      "{{a[n] -> C[1]*Pochhammer[1, -1 + n]}}",
    ),
    (
      "RSolve[a[n+1]-a[n]==n^2,a[n],n]",
      "{{a[n] -> (n*(1 - 3*n + 2*n^2))/6 + C[1]}}",
    ),
    ("RSolveValue[{a[n]==3a[n-1],a[0]==2},a[n],n]", "2*3^n"),
    (
      "RecurrenceTable[{a[n+1]==a[n]^2-1,a[0]==2},a,{n,0,4}]",
      "{2, 3, 8, 63, 3968}",
    ),
    ("LaplaceTransform[t^2 Exp[-3t],t,s]", "2/(3 + s)^3"),
    ("LaplaceTransform[Sin[a t]/t,t,s]", "ArcTan[a/s]"),
    ("LaplaceTransform[Cosh[t]Cos[t],t,s]", "s^3/(4 + s^4)"),
    ("LaplaceTransform[Sqrt[t],t,s]", "Sqrt[Pi]/(2*s^(3/2))"),
    (
      "LaplaceTransform[y''[t],t,s]",
      "s^2*LaplaceTransform[y[t], t, s] - s*y[0] - Derivative[1][y][0]",
    ),
    ("LaplaceTransform[Erf[t],t,s]", "(E^(s^2/4)*Erfc[s/2])/s"),
    ("LaplaceTransform[BesselJ[0,t],t,s]", "1/Sqrt[1 + s^2]"),
    (
      "InverseLaplaceTransform[1/(s^2+1)^2,s,t]",
      "(-(t*Cos[t]) + Sin[t])/2",
    ),
    (
      "InverseLaplaceTransform[E^(-2s)/s,s,t]",
      "HeavisideTheta[-2 + t]",
    ),
    ("InverseLaplaceTransform[1/(s(s+1)),s,t]", "1 - E^(-t)"),
    (
      "InverseLaplaceTransform[1/Sqrt[s],s,t]",
      "1/(Sqrt[Pi]*Sqrt[t])",
    ),
    ("InverseLaplaceTransform[Log[1+1/s],s,t]", "(1 - E^(-t))/t"),
    ("FourierTransform[Exp[-t^2],t,w]", "1/(Sqrt[2]*E^(w^2/4))"),
    ("FourierTransform[Exp[-Abs[t]],t,w]", "Sqrt[2/Pi]/(1 + w^2)"),
    ("FourierTransform[1/(1+t^2),t,w]", "Sqrt[Pi/2]/E^Abs[w]"),
    ("FourierTransform[UnitBox[t],t,w]", "Sinc[w/2]/Sqrt[2*Pi]"),
    (
      "FourierTransform[Cos[t],t,w]",
      "Sqrt[Pi/2]*DiracDelta[-1 + w] + Sqrt[Pi/2]*DiracDelta[1 + w]",
    ),
    (
      "FourierTransform[Sin[t]/t,t,w]",
      "(Sqrt[Pi/2]*(Sign[1 - w] + Sign[1 + w]))/2",
    ),
    (
      "FourierTransform[DiracDelta[t-1],t,w]",
      "E^(I*w)/Sqrt[2*Pi]",
    ),
    (
      "InverseFourierTransform[Exp[-w^2],w,t]",
      "1/(Sqrt[2]*E^(t^2/4))",
    ),
    (
      "FourierSinTransform[Exp[-t],t,w]",
      "(Sqrt[2/Pi]*w)/(1 + w^2)",
    ),
    ("FourierCosTransform[Exp[-t],t,w]", "Sqrt[2/Pi]/(1 + w^2)"),
    ("ZTransform[a^n,n,z]", "-(z/(a - z))"),
    ("ZTransform[n^2,n,z]", "(z*(1 + z))/(-1 + z)^3"),
    ("InverseZTransform[z/(z-2),z,n]", "2^n"),
    ("MellinTransform[Exp[-x],x,s]", "Gamma[s]"),
    ("HankelTransform[Exp[-r],r,s]", "(1 + s^2)^(-3/2)"),
    (
      "Convolve[Exp[-x]UnitStep[x],Exp[-2x]UnitStep[x],x,y]",
      "((-1 + E^y)*UnitStep[y])/E^(2*y)",
    ),
    ("Convolve[UnitBox[x],UnitBox[x],x,y]", "UnitTriangle[y]"),
    (
      "DiscreteConvolve[UnitStep[n],UnitStep[n],n,m]",
      "Piecewise[{{1 + m, m >= 0}}, 0]",
    ),
    (
      "GreenFunction[{u''[x],u[0]==0,u[1]==0},u[x],{x,0,1},y]",
      "(-1 + x)*y*HeavisideTheta[x - y] + x*(-1 + y)*HeavisideTheta[-x + y]",
    ),
    (
      "DEigenvalues[{-u''[x],DirichletCondition[u[x]==0,True]},u[x],{x,0,Pi},4]",
      "{1, 4, 9, 16}",
    ),
    (
      "DEigensystem[{-u''[x],DirichletCondition[u[x]==0,True]},u[x],{x,0,Pi},3]",
      "{{1, 4, 9}, {Sin[x], Sin[2*x], Sin[3*x]}}",
    ),
    (
      "Series[Tan[x],{x,0,7}]",
      "SeriesData[x, 0, {1, 0, 1/3, 0, 2/15, 0, 17/315}, 1, 8, 1]",
    ),
    (
      "Series[Log[Sin[x]/x],{x,0,6}]",
      "SeriesData[x, 0, {-1/6, 0, -1/180, 0, -1/2835}, 2, 7, 1]",
    ),
    (
      "Series[Exp[Sin[x]],{x,0,5}]",
      "SeriesData[x, 0, {1, 1, 1/2, 0, -1/8, -1/15}, 0, 6, 1]",
    ),
    (
      "Series[1/Sin[x],{x,0,5}]",
      "SeriesData[x, 0, {1, 0, 1/6, 0, 7/360, 0, 31/15120}, -1, 6, 1]",
    ),
    (
      "Series[x^x,{x,0,2}]",
      "SeriesData[x, 0, {1, Log[x], Log[x]^2/2}, 0, 3, 1]",
    ),
    (
      "Series[Gamma[x],{x,0,2}]",
      "SeriesData[x, 0, {1, -EulerGamma, (6*EulerGamma^2 + Pi^2)/12, (-2*EulerGamma^3 - EulerGamma*Pi^2 + 2*PolyGamma[2, 1])/12}, -1, 3, 1]",
    ),
    (
      "Series[Sqrt[1+1/x],{x,Infinity,3}]",
      "SeriesData[x, Infinity, {1, 1/2, -1/8, 1/16}, 0, 4, 1]",
    ),
    (
      "Series[ArcTan[x],{x,Infinity,5}]",
      "SeriesData[x, Infinity, {Pi/2, -1, 0, 1/3, 0, -1/5}, 0, 6, 1]",
    ),
    (
      "SeriesCoefficient[Log[1+x],{x,0,n}]",
      "Piecewise[{{-((-1)^n/n), n >= 1}}, 0]",
    ),
    ("Limit[(1+a/x)^x,x->Infinity]", "E^a"),
    ("Limit[Sin[x]/x,x->0]", "1"),
    ("Limit[(Tan[x]-Sin[x])/x^3,x->0]", "1/2"),
    ("Limit[x Log[x],x->0]", "0"),
    ("Limit[Abs[x]/x,x->0,Direction->\"FromAbove\"]", "1"),
    ("Limit[(n!)^(1/n)/n,n->Infinity]", "E^(-1)"),
    ("Limit[Sum[1/k,{k,1,n}]-Log[n],n->Infinity]", "EulerGamma"),
    ("Limit[x^(1/x),x->Infinity]", "1"),
  ]);
}

#[test]
fn integral_transforms_2() {
  check(&[
    ("Limit[(Sin[x]/x)^(1/x^2),x->0]", "E^(-1/6)"),
    ("Limit[(x^y-1)/y,y->0]", "Log[x]"),
    ("Residue[1/(z^2+1),{z,I}]", "-1/2*I"),
    ("Residue[Exp[1/z],{z,0}]", "1"),
    ("Residue[Gamma[z],{z,-2}]", "1/2"),
    ("Sum[1/(k(k+1)),{k,1,Infinity}]", "1"),
    ("Sum[k^2 x^k,{k,0,Infinity}]", "-((x*(1 + x))/(-1 + x)^3)"),
    ("Sum[1/k^4,{k,1,Infinity}]", "Pi^4/90"),
    ("Sum[(-1)^k/(2k+1),{k,0,Infinity}]", "Pi/4"),
    ("Sum[Binomial[n,k]^2,{k,0,n}]", "Binomial[2*n, n]"),
    ("Sum[k Binomial[n,k],{k,0,n}]", "2^(-1 + n)*n"),
    ("Sum[1/(k^2+1),{k,1,Infinity}]", "(-1 + Pi*Coth[Pi])/2"),
    (
      "Sum[HarmonicNumber[k],{k,1,n}]",
      "HyperHarmonicNumber[2, n]",
    ),
    ("Product[1-1/k^2,{k,2,Infinity}]", "1/2"),
    (
      "Product[(2k)/(2k-1),{k,1,n}]",
      "(Sqrt[Pi]*Gamma[1 + n])/Gamma[1/2 + n]",
    ),
    ("Product[1+x^(2^k),{k,0,n}]", "(-1 + x^2^(1 + n))/(-1 + x)"),
    ("DSolveValue[{y'[x]==y[x],y[0]==1},y[2],x]", "E^2"),
    (
      "DSolveValue[{y'[x]==y[x],y[0]==1},y,x]",
      "Function[{x}, E^x]",
    ),
    ("DSolveValue[y'[x]==y[x],y[x],x]", "E^x*C[1]"),
    (
      "DSolveValue[{y''[x]==-y[x],y[0]==0,y'[0]==1},y'[x],x]",
      "Cos[x]",
    ),
    (
      "DSolveValue[{x'[t]==y[t],y'[t]==-x[t],x[0]==1,y[0]==0},{x[t],y[t]},t]",
      "{Cos[t], -Sin[t]}",
    ),
    ("HankelTransform[Exp[-r^2],r,s]", "1/(2*E^(s^2/4))"),
    ("HankelTransform[1/r,r,s]", "s^(-1)"),
    ("HankelTransform[Exp[-r]/r,r,s]", "1/Sqrt[1 + s^2]"),
    ("HankelTransform[r Exp[-r^2],r,s,1]", "s/(4*E^(s^2/4))"),
    ("HankelTransform[UnitStep[1-r],r,s]", "BesselJ[1, s]/s"),
    ("Convolve[Exp[-x^2],Exp[-x^2],x,y]", "Sqrt[Pi/2]/E^(y^2/2)"),
    ("Convolve[DiracDelta[x-1],Sin[x],x,y]", "-Sin[1 - y]"),
    ("Convolve[UnitStep[x],UnitStep[x],x,y]", "y*UnitStep[y]"),
    (
      "Convolve[Exp[-x]UnitStep[x],Exp[-x]UnitStep[x],x,y]",
      "(y*UnitStep[y])/E^y",
    ),
    (
      "Convolve[x UnitStep[x],Exp[-x]UnitStep[x],x,y]",
      "(-1 + E^(-y) + y)*UnitStep[y]",
    ),
    (
      "DiscreteConvolve[2^-n UnitStep[n],3^-n UnitStep[n],n,m]",
      "Piecewise[{{3/2^m - 2/3^m, m >= 0}}, 0]",
    ),
    ("DiscreteConvolve[KroneckerDelta[n],n^2,n,m]", "m^2"),
    (
      "DiscreteConvolve[KroneckerDelta[n-1],2^n,n,m]",
      "2^(-1 + m)",
    ),
    (
      "DiscreteConvolve[n UnitStep[n],UnitStep[n],n,m]",
      "Piecewise[{{(m*(1 + m))/2, m >= 0}}, 0]",
    ),
    (
      "DiscreteConvolve[2^n UnitStep[n],2^n UnitStep[n],n,m]",
      "Piecewise[{{2^m*(1 + m), m >= 0}}, 0]",
    ),
    (
      "GreenFunction[{u'[x]+u[x],u[0]==0},u[x],{x,0,Infinity},y]",
      "E^(-x + y)*HeavisideTheta[x - y]",
    ),
    (
      "GreenFunction[{-u''[x],u[0]==0,u[1]==0},u[x],{x,0,1},y]",
      "(y - x*y)*HeavisideTheta[x - y] + (x - x*y)*HeavisideTheta[-x + y]",
    ),
    (
      "GreenFunction[{u''[x]+u[x],u[0]==0,u[1]==0},u[x],{x,0,1},y]",
      "-(Csc[1]*HeavisideTheta[-x + y]*Sin[x]*Sin[1 - y]) - Csc[1]*HeavisideTheta[x - y]*Sin[1 - x]*Sin[y]",
    ),
    (
      "GreenFunction[{-u''[x],u[0]==0,u'[1]==0},u[x],{x,0,1},y]",
      "y*HeavisideTheta[x - y] + x*HeavisideTheta[-x + y]",
    ),
    (
      "DEigenvalues[{-u''[x],DirichletCondition[u[x]==0,True]},u[x],{x,0,1},3]",
      "{Pi^2, 4*Pi^2, 9*Pi^2}",
    ),
    (
      "DEigenvalues[{-u''[x],DirichletCondition[u[x]==0,True]},u[x],{x,0,L},3]",
      "{Pi^2/L^2, (4*Pi^2)/L^2, (9*Pi^2)/L^2}",
    ),
    ("DEigenvalues[-u''[x],u[x],{x,0,Pi},4]", "{0, 1, 4, 9}"),
    (
      "DEigensystem[-u''[x],u[x],{x,0,Pi},3]",
      "{{0, 1, 4}, {1, Cos[x], Cos[2*x]}}",
    ),
    (
      "DEigenvalues[{-Laplacian[u[x,y],{x,y}],DirichletCondition[u[x,y]==0,True]},u[x,y],{x,0,Pi},{y,0,Pi},4]",
      "{2, 5, 5, 8}",
    ),
    (
      "DEigensystem[{-u''[x]+x^2 u[x]},u[x],{x,-Infinity,Infinity},3]",
      "{{1, 3, 5}, {E^(-1/2*x^2), (2*x)/E^(x^2/2), (-2 + 4*x^2)/E^(x^2/2)}}",
    ),
    (
      "SeriesCoefficient[1/(1-x)^2,{x,0,n}]",
      "Piecewise[{{1 + n, n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[1/(1-2x),{x,0,n}]",
      "Piecewise[{{2^n, n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[Exp[2x],{x,0,n}]",
      "Piecewise[{{2^n/n!, n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[Sin[x],{x,0,n}]",
      "Piecewise[{{((I/2)*I^n*(-1 + (-1)^n))/n!, n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[Cos[x],{x,0,n}]",
      "Piecewise[{{(I^n*(1 + (-1)^n))/(2*n!), n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[1/((1-x)(1-2x)),{x,0,n}]",
      "Piecewise[{{-1 + 2^(1 + n), n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[x/(1-x-x^2),{x,0,n}]",
      "Piecewise[{{Fibonacci[n], n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[1/(1-3x+x^2),{x,0,n}]",
      "Piecewise[{{ChebyshevU[n, 3/2], n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[(1+x)^a,{x,0,n}]",
      "Piecewise[{{Binomial[a, n], n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[Sqrt[1-4x],{x,0,n}]",
      "Piecewise[{{(-4)^n*Binomial[1/2, n], n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[ArcTan[x],{x,0,n}]",
      "Piecewise[{{((I/2)*((-I)^n - I^n))/n, n > 0}}, 0]",
    ),
    ("SeriesCoefficient[Exp[x]/(1-x),{x,0,5}]", "163/60"),
    (
      "SeriesCoefficient[x Exp[x],{x,0,n}]",
      "Piecewise[{{(-1 + n)!^(-1), n >= 1}}, 0]",
    ),
    (
      "FourierTransform[Sin[a t]/t,t,w]",
      "(Sqrt[Pi/2]*(Sign[a - w] + Sign[a + w]))/2",
    ),
    (
      "FourierTransform[Sin[2t]/t,t,w]",
      "(Sqrt[Pi/2]*(Sign[2 - w] + Sign[2 + w]))/2",
    ),
    (
      "FourierTransform[t Exp[-t^2],t,w]",
      "((I/2)*w)/(Sqrt[2]*E^(w^2/4))",
    ),
    (
      "FourierTransform[Exp[-t]UnitStep[t],t,w]",
      "I/(Sqrt[2*Pi]*(I + w))",
    ),
    (
      "FourierTransform[Sinc[t],t,w]",
      "(Sqrt[Pi/2]*(Sign[1 - w] + Sign[1 + w]))/2",
    ),
    ("FourierTransform[Sign[t],t,w]", "(I*Sqrt[2/Pi])/w"),
    ("FourierTransform[1/t,t,w]", "I*Sqrt[Pi/2]*Sign[w]"),
    (
      "FourierTransform[UnitTriangle[t],t,w]",
      "Sinc[w/2]^2/Sqrt[2*Pi]",
    ),
    (
      "InverseLaplaceTransform[1/(s^2+s+1),s,t]",
      "(2*Sin[(Sqrt[3]*t)/2])/(Sqrt[3]*E^(t/2))",
    ),
    ("LaplaceTransform[UnitStep[t-1],t,s]", "1/(E^s*s)"),
    (
      "LaplaceTransform[UnitStep[t-3]Exp[-t],t,s]",
      "1/(E^(3*(1 + s))*(1 + s))",
    ),
    (
      "LaplaceTransform[UnitStep[t-a]t,t,s,Assumptions->a>0]",
      "(1 + a*s)/(E^(a*s)*s^2)",
    ),
    (
      "LaplaceTransform[HeavisideTheta[t-2]t,t,s]",
      "(1 + 2*s)/(E^(2*s)*s^2)",
    ),
    ("Product[1+x^(2^k),{k,0,Infinity}]", "(1 - x)^(-1)"),
    (
      "Product[1+2^(2^k),{k,0,n}]",
      "Product[1 + 2^2^k, {k, 0, n}]",
    ),
    ("Product[1+1/k^2,{k,1,Infinity}]", "Sinh[Pi]/Pi"),
    ("Product[1+1/k,{k,1,n}]", "1 + n"),
    ("Product[k^2/(k^2-1),{k,2,n}]", "(2*n)/(1 + n)"),
    ("Product[a^k,{k,0,n}]", "a^((n*(1 + n))/2)"),
    ("Sum[1/(k 2^k),{k,1,Infinity}]", "Log[2]"),
    ("Sum[1/(k^2 3^k),{k,1,Infinity}]", "PolyLog[2, 1/3]"),
  ]);
}

#[test]
fn integral_transforms_3() {
  check(&[
    ("Sum[(-1)^k/k^2,{k,1,Infinity}]", "-1/12*Pi^2"),
    (
      "DSolve[y'[x]==Exp[2x-y[x]],y[x],x]",
      "{{y[x] -> Log[E^(2*x)/2 + C[1]]}}",
    ),
    (
      "DSolve[{y'[x]==Exp[x-y[x]],y[0]==0},y[x],x]",
      "{{y[x] -> Log[E^x]}}",
    ),
    ("HankelTransform[Exp[-2r],r,s]", "2/(4 + s^2)^(3/2)"),
    ("HankelTransform[Exp[-2r]/r,r,s]", "1/Sqrt[4 + s^2]"),
    ("HankelTransform[Exp[-3r^2],r,s]", "1/(6*E^(s^2/12))"),
    (
      "HankelTransform[3Exp[-r]+Exp[-r^2],r,s]",
      "1/(2*E^(s^2/4)) + 3/(1 + s^2)^(3/2)",
    ),
    (
      "HankelTransform[UnitStep[a-r],r,s]",
      "(a*BesselJ[1, a*s])/s",
    ),
    (
      "HankelTransform[UnitStep[2-r],r,s]",
      "(2*BesselJ[1, 2*s])/s",
    ),
    (
      "HankelTransform[1/r^2,r,s]",
      "HankelTransform[r^(-2), r, s, 0]",
    ),
    (
      "HankelTransform[1/Sqrt[r],r,s]",
      "(Sqrt[2]*Gamma[3/4])/(s^(3/2)*Gamma[1/4])",
    ),
    ("HankelTransform[1/Sqrt[1+r^2],r,s]", "1/(E^s*s)"),
    (
      "HankelTransform[f[r],r,s]",
      "HankelTransform[f[r], r, s, 0]",
    ),
    ("HankelTransform[1/r,r,s,1]", "s^(-1)"),
    ("HankelTransform[Exp[-r],r,s,1]", "s/(1 + s^2)^(3/2)"),
    ("InverseHankelTransform[Exp[-s],s,r]", "(1 + r^2)^(-3/2)"),
    ("InverseHankelTransform[1/s,s,r]", "r^(-1)"),
    (
      "Convolve[x UnitStep[x],UnitStep[x],x,y]",
      "(y^2*UnitStep[y])/2",
    ),
    (
      "Convolve[x UnitStep[x],x UnitStep[x],x,y]",
      "(y^3*UnitStep[y])/6",
    ),
    (
      "Convolve[Cos[x]UnitStep[x],UnitStep[x],x,y]",
      "Sin[y]*UnitStep[y]",
    ),
    ("Convolve[DiracDelta[x-a],f[x],x,y]", "f[-a + y]"),
    ("Convolve[DiracDelta[x-2],x^2,x,y]", "(-2 + y)^2"),
    ("Convolve[DiracDelta[x+1],Exp[-x^2],x,y]", "E^(-(1 + y)^2)"),
    ("Convolve[f[x],g[x],x,y]", "Convolve[f[x], g[x], x, y]"),
    (
      "Convolve[HeavisideTheta[x],HeavisideTheta[x],x,y]",
      "y*HeavisideTheta[y]",
    ),
    (
      "Convolve[Exp[-x]HeavisideTheta[x],Exp[-2x]HeavisideTheta[x],x,y]",
      "((-1 + E^y)*HeavisideTheta[y])/E^(2*y)",
    ),
    (
      "Convolve[Exp[-x^2],UnitStep[x],x,y]",
      "(Sqrt[Pi]*(1 + Erf[y]))/2",
    ),
    (
      "DiscreteConvolve[2^-n UnitStep[n],UnitStep[n],n,m]",
      "Piecewise[{{2 - 2^(-m), m >= 0}}, 0]",
    ),
    (
      "DiscreteConvolve[a^n UnitStep[n],UnitStep[n],n,m]",
      "Piecewise[{{(-1 + a^(1 + m))/(-1 + a), m >= 0}}, 0]",
    ),
    (
      "DiscreteConvolve[n UnitStep[n],n UnitStep[n],n,m]",
      "Piecewise[{{((-1 + m)*m*(1 + m))/6, m >= 0}}, 0]",
    ),
    (
      "DiscreteConvolve[n^2 UnitStep[n],UnitStep[n],n,m]",
      "Piecewise[{{(m*(1 + m)*(1 + 2*m))/6, m >= 0}}, 0]",
    ),
    (
      "DiscreteConvolve[3^n UnitStep[n],2^n UnitStep[n],n,m]",
      "Piecewise[{{-2^(1 + m) + 3^(1 + m), m >= 0}}, 0]",
    ),
    (
      "DiscreteConvolve[UnitStep[n-1],UnitStep[n],n,m]",
      "DiscreteConvolve[UnitStep[-1 + n], UnitStep[n], n, m]",
    ),
    ("DiscreteConvolve[UnitStep[n],UnitStep[n],n,5]", "6"),
    (
      "GreenFunction[{u'[x]+2u[x],u[0]==0},u[x],{x,0,Infinity},y]",
      "HeavisideTheta[x - y]/E^(2*(x - y))",
    ),
    (
      "GreenFunction[{u'[x],u[0]==0},u[x],{x,0,1},y]",
      "GreenFunction[{Derivative[1][u][x], u[0] == 0}, u[x], {x, 0, 1}, y]",
    ),
    (
      "GreenFunction[{u'[x]+a u[x],u[0]==0},u[x],{x,0,Infinity},y]",
      "HeavisideTheta[x - y]/E^(a*(x - y))",
    ),
    (
      "GreenFunction[{u''[x],u[0]==0,u'[1]==0},u[x],{x,0,1},y]",
      "-(y*HeavisideTheta[x - y]) - x*HeavisideTheta[-x + y]",
    ),
    (
      "GreenFunction[{u''[x],u[0]==0,u'[0]==0},u[x],{x,0,Infinity},y]",
      "(x - y)*HeavisideTheta[x - y]",
    ),
    (
      "GreenFunction[{u''[x]+u[x],u[0]==0,u'[0]==0},u[x],{x,0,Infinity},y]",
      "HeavisideTheta[x - y]*Sin[x - y]",
    ),
    (
      "GreenFunction[{u''[x]+4u[x],u[0]==0,u'[0]==0},u[x],{x,0,Infinity},y]",
      "Cos[x - y]*HeavisideTheta[x - y]*Sin[x - y]",
    ),
    (
      "GreenFunction[{u''[t]+3u'[t]+2u[t],u[0]==0,u'[0]==0},u[t],{t,0,Infinity},s]",
      "((-1 + E^(-s + t))*HeavisideTheta[-s + t])/E^(2*(-s + t))",
    ),
    (
      "GreenFunction[{-u''[x],u[0]==0,u[L]==0},u[x],{x,0,L},y]",
      "(y - (x*y)/L)*HeavisideTheta[x - y] + (x - (x*y)/L)*HeavisideTheta[-x + y]",
    ),
    (
      "GreenFunction[{-u''[x],DirichletCondition[u[x]==0,True]},u[x],{x,0,1},y]",
      "GreenFunction[{-Derivative[2][u][x], DirichletCondition[u[x] == 0, True]}, u[x], {x, 0, 1}, y]",
    ),
    (
      "GreenFunction[-u''[x]+u[x],u[x],{x,-Infinity,Infinity},y]",
      "GreenFunction[u[x] - Derivative[2][u][x], u[x], {x, -Infinity, Infinity}, y]",
    ),
    (
      "GreenFunction[{-u''[x],u[0]==0,u[2]==0},u[x],{x,0,2},y]",
      "(y - (x*y)/2)*HeavisideTheta[x - y] + (x - (x*y)/2)*HeavisideTheta[-x + y]",
    ),
    (
      "DEigenvalues[{-u''[x],DirichletCondition[u[x]==0,True]},u[x],{x,1,2},3]",
      "{Pi^2, 4*Pi^2, 9*Pi^2}",
    ),
    (
      "DEigensystem[{-u''[x],DirichletCondition[u[x]==0,True]},u[x],{x,1,2},2]",
      "{{Pi^2, 4*Pi^2}, {Sin[Pi*(-1 + x)], Sin[2*Pi*(-1 + x)]}}",
    ),
    (
      "DEigensystem[{-u''[x],DirichletCondition[u[x]==0,True]},u[x],{x,-1,1},3]",
      "{{Pi^2/4, Pi^2, (9*Pi^2)/4}, {Sin[(Pi*(1 + x))/2], Sin[Pi*(1 + x)], Sin[(3*Pi*(1 + x))/2]}}",
    ),
    (
      "DEigensystem[{-u''[x],DirichletCondition[u[x]==0,True]},u[x],{x,0,L},2]",
      "{{Pi^2/L^2, (4*Pi^2)/L^2}, {Sin[(Pi*x)/L], Sin[(2*Pi*x)/L]}}",
    ),
    ("DEigenvalues[-u''[x],u[x],{x,0,2},3]", "{0, Pi^2/4, Pi^2}"),
    (
      "DEigensystem[-u''[x],u[x],{x,0,2},3]",
      "{{0, Pi^2/4, Pi^2}, {1, Cos[(Pi*x)/2], Cos[Pi*x]}}",
    ),
    (
      "DEigensystem[-u''[x],u[x],{x,-1,1},3]",
      "{{0, Pi^2/4, Pi^2}, {1, Cos[(Pi*(1 + x))/2], Cos[Pi*(1 + x)]}}",
    ),
    (
      "DEigenvalues[{-4u''[x],DirichletCondition[u[x]==0,True]},u[x],{x,0,Pi},3]",
      "{4, 16, 36}",
    ),
    (
      "DEigenvalues[{-u''[x]+u[x],DirichletCondition[u[x]==0,True]},u[x],{x,0,Pi},3]",
      "{2, 5, 10}",
    ),
    (
      "DEigensystem[{-u''[x],DirichletCondition[u[x]==0,x==0]},u[x],{x,0,Pi},3]",
      "DEigensystem[{-Derivative[2][u][x], DirichletCondition[u[x] == 0, x == 0]}, u[x], {x, 0, Pi}, 3]",
    ),
    (
      "DEigensystem[{u''[x],DirichletCondition[u[x]==0,True]},u[x],{x,0,Pi},3]",
      "{{-1, -4, -9}, {Sin[x], Sin[2*x], Sin[3*x]}}",
    ),
    (
      "DEigensystem[{-Laplacian[u[x,y],{x,y}],DirichletCondition[u[x,y]==0,True]},u[x,y],{x,0,Pi},{y,0,Pi},4]",
      "{{2, 5, 5, 8}, {Sin[x]*Sin[y], Sin[2*x]*Sin[y], Sin[x]*Sin[2*y], Sin[2*x]*Sin[2*y]}}",
    ),
    (
      "DEigenvalues[-Laplacian[u[x,y],{x,y}],u[x,y],{x,0,Pi},{y,0,Pi},4]",
      "{0, 1, 1, 2}",
    ),
    (
      "DEigenvalues[{-Laplacian[u[x,y],{x,y}],DirichletCondition[u[x,y]==0,True]},u[x,y],{x,y}\\[Element]Rectangle[],3]",
      "{2*Pi^2, 5*Pi^2, 5*Pi^2}",
    ),
    (
      "DEigenvalues[-u''[x]+x^2 u[x],u[x],{x,-Infinity,Infinity},4]",
      "{1, 3, 5, 7}",
    ),
    (
      "SeriesCoefficient[Cos[2x],{x,0,n}]",
      "Piecewise[{{(I^n*2^(-1 + n)*(1 + (-1)^n))/n!, n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[Sinh[x],{x,0,n}]",
      "Piecewise[{{n!^(-1), Mod[n, 2] == 1 && n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[Cosh[x],{x,0,n}]",
      "Piecewise[{{n!^(-1), Mod[n, 2] == 0 && n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[1/(1-x^2),{x,0,n}]",
      "Piecewise[{{(1 + (-1)^n)/2, n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[1/((1-x)(2-x)),{x,0,n}]",
      "Piecewise[{{1 - 2^(-1 - n), n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[1/((1-2x)(1-3x)),{x,0,n}]",
      "Piecewise[{{-2^(1 + n) + 3^(1 + n), n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[x/(1-x)^2,{x,0,n}]",
      "Piecewise[{{n, n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[(1+x)/(1-x),{x,0,n}]",
      "Piecewise[{{1, n == 0}, {2, n > 0}}, 0]",
    ),
    (
      "SeriesCoefficient[(1+x)/(1-x)^2,{x,0,n}]",
      "Piecewise[{{1 + 2*n, n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[1/(1-x)^3,{x,0,n}]",
      "Piecewise[{{(2 + 3*n + n^2)/2, n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[1/(1-x)^a,{x,0,n}]",
      "Piecewise[{{(-1)^n*Binomial[-a, n], n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[(1+x)^5,{x,0,n}]",
      "Piecewise[{{Binomial[5, n], Inequality[0, LessEqual, n, LessEqual, 5]}}, 0]",
    ),
    (
      "SeriesCoefficient[Sqrt[1+x],{x,0,n}]",
      "Piecewise[{{Binomial[1/2, n], n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[1/Sqrt[1+x],{x,0,n}]",
      "Piecewise[{{Binomial[-1/2, n], n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[x^2 Exp[x],{x,0,n}]",
      "Piecewise[{{(-2 + n)!^(-1), n >= 2}}, 0]",
    ),
    (
      "SeriesCoefficient[x/(1-2x),{x,0,n}]",
      "Piecewise[{{2^(-1 + n), n > 0}}, 0]",
    ),
    (
      "SeriesCoefficient[x^2/(1-x),{x,0,n}]",
      "Piecewise[{{1, n > 1}}, 0]",
    ),
    (
      "SeriesCoefficient[3Exp[x],{x,0,n}]",
      "Piecewise[{{3/n!, n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[Exp[x],{x,1,n}]",
      "Piecewise[{{E/n!, n >= 0}}, 0]",
    ),
  ]);
}

#[test]
fn integral_transforms_4() {
  check(&[
    (
      "SeriesCoefficient[1/x,{x,1,n}]",
      "Piecewise[{{(-1)^n, n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[1/(a-x),{x,0,n}]",
      "Piecewise[{{a^(-1 - n), n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[1/(1-2x+x^2),{x,0,n}]",
      "Piecewise[{{1 + n, n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[1/(1-4x+x^2),{x,0,n}]",
      "Piecewise[{{ChebyshevU[n, 2], n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[f[x],{x,0,n}]",
      "SeriesCoefficient[f[x], {x, 0, n}]",
    ),
    (
      "GreenFunction[{u'[x],u[0]==0},u[x],{x,0,Infinity},y]",
      "HeavisideTheta[x - y]",
    ),
    (
      "GreenFunction[{2u'[x]+u[x],u[0]==0},u[x],{x,0,Infinity},y]",
      "(E^((-x + y)/2)*HeavisideTheta[x - y])/2",
    ),
    (
      "GreenFunction[{u'[x]+u[x],u[0]==0},u[x],{x,0,1},y]",
      "GreenFunction[{u[x] + Derivative[1][u][x], u[0] == 0}, u[x], {x, 0, 1}, y]",
    ),
    (
      "GreenFunction[{u'[x]+u[x],u[1]==0},u[x],{x,1,Infinity},y]",
      "GreenFunction[{u[x] + Derivative[1][u][x], u[1] == 0}, u[x], {x, 1, Infinity}, y]",
    ),
    (
      "Product[1+x^(3^k)+x^(2 3^k),{k,0,n}]",
      "Product[1 + x^3^k + x^(2*3^k), {k, 0, n}]",
    ),
    (
      "Product[1-x^(2^k),{k,0,n}]",
      "Product[1 - x^2^k, {k, 0, n}]",
    ),
    (
      "Product[1+x^(2^k),{k,1,n}]",
      "(-1 + x^2^(1 + n))/(-1 + x^2)",
    ),
    (
      "Product[1+3^(2^k),{k,0,n}]",
      "Product[1 + 3^2^k, {k, 0, n}]",
    ),
    (
      "Convolve[Exp[-x^2],HeavisideTheta[x],x,y]",
      "(Sqrt[Pi]*(1 + Erf[y]))/2",
    ),
    ("Convolve[1/(1+x^2),UnitStep[x],x,y]", "Pi/2 + ArcTan[y]"),
    (
      "Convolve[UnitStep[x],Exp[-2x^2],x,y]",
      "(Sqrt[Pi/2]*(1 + Erf[Sqrt[2]*y]))/2",
    ),
    ("Convolve[Exp[x],UnitStep[x],x,y]", "E^y"),
    (
      "SeriesCoefficient[ArcTan[2x],{x,0,n}]",
      "Piecewise[{{((-I)*(2*I)^n)/n, Mod[n, 2] == 1 && n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[ArcTanh[x],{x,0,n}]",
      "Piecewise[{{n^(-1), Mod[n, 2] == 1 && n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[1/(a-x)^2,{x,0,n}]",
      "Piecewise[{{a^(-2 - n)*(1 + n), n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[1/(a+x),{x,0,n}]",
      "Piecewise[{{1/((-a)^n*a), n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[1/(1-a x),{x,0,n}]",
      "Piecewise[{{a^n, n >= 0}}, 0]",
    ),
    (
      "SeriesCoefficient[1/(a-b x),{x,0,n}]",
      "Piecewise[{{(b/a)^n/a, n >= 0}}, 0]",
    ),
    (
      "DSolve[y'[x]==3Exp[-2y[x]],y[x],x]",
      "{{y[x] -> Log[-2*(-3*x - C[1])]/2}}",
    ),
    (
      "DSolve[{y'[x]==Exp[-y[x]],y[0]==0},y[x],x]",
      "{{y[x] -> Log[1 + x]}}",
    ),
    (
      "DiscreteConvolve[(-1)^n UnitStep[n],UnitStep[n],n,m]",
      "Piecewise[{{(1 + (-1)^m)/2, m >= 0}}, 0]",
    ),
  ]);
}

#[test]
fn messages_for_integral_transforms() {
  check_messages(&[
    (
      "DSolve[y'[x]==Exp[x-y[x]],y[x],x]",
      "DSolve::ifun: Inverse functions are being used by DSolve, so some solutions may not be found.",
    ),
    (
      "DSolve[y'[x]==Exp[x+y[x]],y[x],x]",
      "DSolve::ifun: Inverse functions are being used by DSolve, so some solutions may not be found.",
    ),
    (
      "DSolve[y'[x]==Exp[y[x]],y[x],x]",
      "DSolve::ifun: Inverse functions are being used by DSolve, so some solutions may not be found.",
    ),
    (
      "DSolve[y'[x]==Exp[2y[x]],y[x],x]",
      "DSolve::ifun: Inverse functions are being used by DSolve, so some solutions may not be found.",
    ),
    (
      "DSolve[y'[x]==Cos[x]Exp[y[x]],y[x],x]",
      "DSolve::ifun: Inverse functions are being used by DSolve, so some solutions may not be found.",
    ),
  ]);
}

#[test]
fn exact_optimization() {
  check(&[
    ("Minimize[x^2-4x+y^2,{x,y}]", "{-4, {x -> 2, y -> 0}}"),
    (
      "Maximize[{x+y,x^2+y^2<=1},{x,y}]",
      "{Sqrt[2], {x -> 1/Sqrt[2], y -> 1/Sqrt[2]}}",
    ),
    (
      "Maximize[{x y,x^2+y^2==1},{x,y}]",
      "{1/2, {x -> -(1/Sqrt[2]), y -> -(1/Sqrt[2])}}",
    ),
    ("MinValue[x^4-x^2,x]", "-1/4"),
    ("ArgMin[x^2-4x,x]", "2"),
    ("Maximize[x Exp[-x],x]", "{E^(-1), {x -> 1}}"),
    ("Minimize[Abs[x-1]+Abs[x-3],x]", "{2, {x -> 2}}"),
    ("Minimize[{x+2y,x>=1&&y>=2},{x,y}]", "{5, {x -> 1, y -> 2}}"),
    ("NMinimize[x^2-2x,x]", "{-1., {x -> 1.}}"),
    ("LinearProgramming[{1,1},{{1,2}},{3}]", "{0, 3/2}"),
    ("TensorProduct[{1,2},{3,4}]", "{{3, 4}, {6, 8}}"),
    (
      "KroneckerProduct[{{1,2},{3,4}},{{0,1},{1,0}}]",
      "{{0, 1, 0, 2}, {1, 0, 2, 0}, {0, 3, 0, 4}, {3, 0, 4, 0}}",
    ),
    ("Signature[{3,1,2}]", "1"),
    (
      "LeviCivitaTensor[3]//Normal",
      "{{{0, 0, 0}, {0, 0, 1}, {0, -1, 0}}, {{0, 0, -1}, {0, 0, 0}, {1, 0, 0}}, {{0, 1, 0}, {-1, 0, 0}, {0, 0, 0}}}",
    ),
    ("PermutationCycles[{2,3,1}]", "Cycles[{{1, 2, 3}}]"),
    ("PermutationOrder[Cycles[{{1,2},{3,4,5}}]]", "6"),
    (
      "PermutationProduct[Cycles[{{1,2}}],Cycles[{{2,3}}]]",
      "Cycles[{{1, 3, 2}}]",
    ),
    ("GroupOrder[SymmetricGroup[4]]", "24"),
    (
      "GroupElements[AlternatingGroup[3]]",
      "{Cycles[{}], Cycles[{{1, 2, 3}}], Cycles[{{1, 3, 2}}]}",
    ),
    (
      "GroupOrbits[PermutationGroup[{Cycles[{{1,2}}],Cycles[{{3,4}}]}]]",
      "{{1, 2}, {3, 4}}",
    ),
    (
      "CycleIndexPolynomial[SymmetricGroup[3],{a,b,c}]",
      "a^3/6 + (a*b)/2 + c/3",
    ),
    (
      "GroupMultiplicationTable[CyclicGroup[3]]",
      "{{1, 2, 3}, {2, 3, 1}, {3, 1, 2}}",
    ),
    (
      "IntegerPartitions[5]",
      "{{5}, {4, 1}, {3, 2}, {3, 1, 1}, {2, 2, 1}, {2, 1, 1, 1}, {1, 1, 1, 1, 1}}",
    ),
    ("PartitionsQ[10]", "10"),
    ("StirlingS1[5,2]", "-50"),
    ("StirlingS2[5,2]", "15"),
    ("BellB[5]", "52"),
    ("CatalanNumber[5]", "42"),
    ("Subfactorial[5]", "44"),
    ("FrobeniusSolve[{2,3},12]", "{{0, 4}, {3, 2}, {6, 0}}"),
    ("FrobeniusNumber[{5,7}]", "23"),
    ("MultiplicativeOrder[2,7]", "3"),
    ("PrimitiveRoot[11]", "2"),
    ("PrimitiveRootList[7]", "{3, 5}"),
    ("JacobiSymbol[5,21]", "1"),
    ("ChineseRemainder[{1,2},{3,5}]", "7"),
    ("PowersRepresentations[25,2,2]", "{{0, 5}, {3, 4}}"),
    ("SquaresR[2,25]", "12"),
    ("DivisorSigma[1,28]", "56"),
    ("MoebiusMu[30]", "-1"),
    ("CarmichaelLambda[15]", "4"),
    ("ContinuedFraction[Sqrt[7]]", "{2, {1, 1, 1, 4}}"),
    ("FromContinuedFraction[{1,{2}}]", "Sqrt[2]"),
    ("Convergents[Pi,4]", "{3, 22/7, 333/106, 355/113}"),
    ("Rationalize[3.14159,0.001]", "201/64"),
    ("IntegerDigits[255,16]", "{15, 15}"),
    ("RealDigits[1/7]", "{{{1, 4, 2, 8, 5, 7}}, 0}"),
    ("BaseForm[255,16]", "BaseForm[255, 16]"),
    ("FactorInteger[360]", "{{2, 3}, {3, 2}, {5, 1}}"),
    ("EulerPhi[36]", "12"),
    ("PrimePi[100]", "25"),
    ("NextPrime[100,3]", "107"),
    ("DirichletCharacter[5,2,3]", "-I"),
    ("KroneckerSymbol[3,7]", "-1"),
    (
      "ArithmeticGeometricMean[1,2]",
      "ArithmeticGeometricMean[1, 2]",
    ),
    ("GraphDistance[CycleGraph[6],1,4]", "3"),
    ("FindShortestPath[GridGraph[{3,3}],1,9]", "{1, 2, 3, 6, 9}"),
    (
      "ChromaticPolynomial[CycleGraph[4],x]",
      "-3*x + 6*x^2 - 4*x^3 + x^4",
    ),
    ("TuttePolynomial[CycleGraph[3],{x,y}]", "x + x^2 + y"),
    (
      "AdjacencyMatrix[PathGraph[{1,2,3}]]//Normal",
      "{{0, 1, 0}, {1, 0, 1}, {0, 1, 0}}",
    ),
    (
      "KirchhoffMatrix[CompleteGraph[3]]//Normal",
      "{{2, -1, -1}, {-1, 2, -1}, {-1, -1, 2}}",
    ),
    ("GraphDiameter[PetersenGraph[]]", "2"),
    ("VertexConnectivity[CompleteGraph[4]]", "3"),
    ("EdgeConnectivity[CycleGraph[5]]", "2"),
    (
      "FindSpanningTree[CompleteGraph[4]]//EdgeList",
      "{UndirectedEdge[1, 2], UndirectedEdge[1, 3], UndirectedEdge[1, 4]}",
    ),
    (
      "FindEulerianCycle[CycleGraph[4]]",
      "{{UndirectedEdge[1, 4], UndirectedEdge[4, 3], UndirectedEdge[3, 2], UndirectedEdge[2, 1]}}",
    ),
    (
      "FindHamiltonianCycle[CompleteGraph[4]]",
      "{{UndirectedEdge[1, 2], UndirectedEdge[2, 3], UndirectedEdge[3, 4], UndirectedEdge[4, 1]}}",
    ),
    ("BipartiteGraphQ[CycleGraph[4]]", "True"),
    ("PlanarGraphQ[CompleteGraph[5]]", "False"),
    (
      "BetweennessCentrality[PathGraph[{1,2,3,4}]]",
      "{0., 2., 2., 0.}",
    ),
    (
      "ClosenessCentrality[PathGraph[{1,2,3}]]",
      "{0.6666666666666666, 1., 0.6666666666666666}",
    ),
    ("DegreeCentrality[StarGraph[4]]", "{3, 1, 1, 1}"),
    (
      "GraphComplement[CycleGraph[5]]//EdgeList",
      "{UndirectedEdge[1, 3], UndirectedEdge[1, 4], UndirectedEdge[2, 4], UndirectedEdge[2, 5], UndirectedEdge[3, 5]}",
    ),
    (
      "LineGraph[CycleGraph[4]]//EdgeList",
      "{UndirectedEdge[1, 2], UndirectedEdge[1, 3], UndirectedEdge[2, 4], UndirectedEdge[3, 4]}",
    ),
    ("TopologicalSort[Graph[{1->2,2->3,1->3}]]", "{1, 2, 3}"),
    (
      "TransitiveClosureGraph[Graph[{1->2,2->3}]]//EdgeList",
      "{DirectedEdge[1, 2], DirectedEdge[1, 3], DirectedEdge[2, 3]}",
    ),
    ("FindClique[CompleteGraph[3]]", "{{1, 2, 3}}"),
    ("FindIndependentVertexSet[CycleGraph[5]]", "{{1, 3}}"),
    ("FindMaximumFlow[Graph[{1->2,2->3,1->3}],1,3]", "2"),
    ("IsomorphicGraphQ[CycleGraph[3],CompleteGraph[3]]", "True"),
  ]);
}

#[test]
fn exact_optimization_2() {
  check(&[
    (
      "WeightedAdjacencyMatrix[Graph[{1<->2,2<->3},EdgeWeight->{2,3}]]//Normal",
      "{{0, 2, 0}, {2, 0, 3}, {0, 3, 0}}",
    ),
    ("GraphDensity[CycleGraph[5]]", "1/2"),
    (
      "LocalClusteringCoefficient[CompleteGraph[4]]",
      "{1, 1, 1, 1}",
    ),
    (
      "EccentricityCentrality[PathGraph[{1,2,3}]]",
      "{0.5, 1., 0.5}",
    ),
    ("KCoreComponents[CompleteGraph[4],3]", "{{1, 2, 3, 4}}"),
    (
      "FindCycle[CycleGraph[4]]",
      "{{UndirectedEdge[1, 2], UndirectedEdge[2, 3], UndirectedEdge[3, 4], UndirectedEdge[4, 1]}}",
    ),
    ("AcyclicGraphQ[Graph[{1->2,2->3}]]", "True"),
    ("GraphPeriphery[PathGraph[{1,2,3,4}]]", "{1, 4}"),
    ("GraphCenter[PathGraph[{1,2,3,4,5}]]", "{3}"),
    ("VertexEccentricity[PathGraph[{1,2,3}],1]", "2"),
    (
      "IncidenceMatrix[CycleGraph[3]]//Normal",
      "{{1, 1, 0}, {1, 0, 1}, {0, 1, 1}}",
    ),
    ("Minimize[Abs[x],x]", "{0, {x -> 0}}"),
    ("Minimize[Abs[x-2]+3,x]", "{3, {x -> 2}}"),
    ("Minimize[Abs[x-1]+2Abs[x-3],x]", "{2, {x -> 3}}"),
    ("Minimize[Abs[x]+Abs[x-1]+Abs[x-2],x]", "{2, {x -> 1}}"),
    ("Minimize[Abs[x-1]+x^2,x]", "{3/4, {x -> 1/2}}"),
    ("Minimize[Max[x,1-x],x]", "{1/2, {x -> 1/2}}"),
    ("Minimize[Max[x^2,x+2],x]", "{1, {x -> -1}}"),
    ("Maximize[Min[x,2-x],x]", "{1, {x -> 1}}"),
    ("Maximize[-Abs[x-5],x]", "{0, {x -> 5}}"),
    ("Maximize[1-Abs[x]-Abs[y],{x,y}]", "{1, {x -> 0, y -> 0}}"),
    ("Minimize[Abs[x]+Abs[y],{x,y}]", "{0, {x -> 0, y -> 0}}"),
    ("Minimize[{Abs[x],x>=2},x]", "{2, {x -> 2}}"),
    ("MinValue[Abs[x-1]+Abs[x-3],x]", "2"),
    ("ArgMin[Abs[x-1]+Abs[x-3],x]", "2"),
    (
      "Maximize[{x y,x+y==1},{x,y}]",
      "{1/4, {x -> 1/2, y -> 1/2}}",
    ),
    (
      "Maximize[{x y,x+y==10&&x>0&&y>0},{x,y}]",
      "{25, {x -> 5, y -> 5}}",
    ),
    (
      "Minimize[{x^2+y^2,x+y==1},{x,y}]",
      "{1/2, {x -> 1/2, y -> 1/2}}",
    ),
    ("Minimize[{x^2+y^2,x+2y==5},{x,y}]", "{5, {x -> 1, y -> 2}}"),
    (
      "Minimize[{x+y,x y==4&&x>0&&y>0},{x,y}]",
      "{4, {x -> 2, y -> 2}}",
    ),
    (
      "Maximize[{x^2 y,x+y==3&&x>0&&y>0},{x,y}]",
      "{4, {x -> 2, y -> 1}}",
    ),
    (
      "Minimize[{x^2+y^2+z^2,x+y+z==3},{x,y,z}]",
      "{3, {x -> 1, y -> 1, z -> 1}}",
    ),
    (
      "Maximize[{x+y+z,x^2+y^2+z^2==1},{x,y,z}]",
      "{Sqrt[3], {x -> 1/Sqrt[3], y -> 1/Sqrt[3], z -> 1/Sqrt[3]}}",
    ),
    (
      "Maximize[{3x+4y,x^2+y^2<=25},{x,y}]",
      "{25, {x -> 3, y -> 4}}",
    ),
    (
      "Maximize[{x,x^2+y^2<=1&&y>=1/2},{x,y}]",
      "{Sqrt[3]/2, {x -> Sqrt[3]/2, y -> 1/2}}",
    ),
    (
      "Maximize[{x+2y,x+y<=4&&x>=0&&y>=0&&y<=3},{x,y}]",
      "{7, {x -> 1, y -> 3}}",
    ),
    (
      "Minimize[{x^3-x,0<=x<=1},x]",
      "{-2/(3*Sqrt[3]), {x -> 1/Sqrt[3]}}",
    ),
    (
      "Minimize[x^4-3x^2+x,x]",
      "{Root[1 - 6*#1 + 4*#1^3 & , 1, 0] - 3*Root[1 - 6*#1 + 4*#1^3 & , 1, 0]^2 + Root[1 - 6*#1 + 4*#1^3 & , 1, 0]^4, {x -> Root[1 - 6*#1 + 4*#1^3 & , 1, 0]}}",
    ),
    ("Minimize[x^4+y^4-4x y,{x,y}]", "{-2, {x -> -1, y -> -1}}"),
    ("Minimize[(x-1)^2+(y-2)^2+3,{x,y}]", "{3, {x -> 1, y -> 2}}"),
    ("Minimize[x^2+x y+y^2-3x,{x,y}]", "{-3, {x -> 2, y -> -1}}"),
    ("Minimize[{x+1/x,x>0},x]", "{2, {x -> 1}}"),
    ("Minimize[{x+4/x,x>0},x]", "{4, {x -> 2}}"),
    ("Minimize[Exp[x]-x,x]", "{1, {x -> 0}}"),
    ("Minimize[x Log[x],x]", "{-E^(-1), {x -> E^(-1)}}"),
    ("Minimize[{x Log[x],x>0},x]", "{-E^(-1), {x -> E^(-1)}}"),
    ("Maximize[{Sin[x],0<=x<=Pi},x]", "{1, {x -> Pi/2}}"),
    ("Maximize[1/(1+x^2),x]", "{1, {x -> 0}}"),
    ("Maximize[x/(1+x^2),x]", "{1/2, {x -> 1}}"),
    (
      "Maximize[{x Sqrt[1-x^2],0<=x<=1},x]",
      "{1/2, {x -> 1/Sqrt[2]}}",
    ),
    ("Minimize[Sqrt[x],x]", "{0, {x -> 0}}"),
    ("Minimize[Sqrt[x^2+1],x]", "{1, {x -> 0}}"),
    ("Maximize[-x^2+a x,x]", "{a^2/4, {x -> a/2}}"),
    ("Minimize[x^2+a x,x]", "{-1/4*a^2, {x -> -1/2*a}}"),
    ("Minimize[(x-a)^2+1,x]", "{1, {x -> a}}"),
    ("Minimize[x^2,x\\[Element]Integers]", "{0, {x -> 0}}"),
    (
      "Minimize[{x^2-3x,x\\[Element]Integers},x]",
      "{-2, {x -> 1}}",
    ),
    ("Minimize[(x-1/3)^2,x,Integers]", "{1/9, {x -> 0}}"),
    (
      "Maximize[{x+y,2x+3y<=12&&x>=0&&y>=0},{x,y},Integers]",
      "{6, {x -> 6, y -> 0}}",
    ),
    (
      "Maximize[{5x+4y,6x+4y<=24&&x+2y<=6&&x>=0&&y>=0},{x,y},Integers]",
      "{20, {x -> 4, y -> 0}}",
    ),
    ("Minimize[3,x]", "{3, {x -> -12/5}}"),
    ("Minimize[{x,x>=1},x]", "{1, {x -> 1}}"),
    ("MaxValue[{x,x<3},x]", "3"),
    ("ArgMax[-(x-1)^2,x]", "1"),
    ("ArgMax[{x+y,x^2+y^2<=1},{x,y}]", "{1/Sqrt[2], 1/Sqrt[2]}"),
    ("MinValue[{x+y,x^2+y^2<=1},{x,y}]", "-Sqrt[2]"),
    ("MaxValue[Sin[x],x]", "1"),
    (
      "FindMinimum[(x-1)^2+(y-2)^2,{{x,0},{y,0}}]",
      "{0., {x -> 1., y -> 2.}}",
    ),
    (
      "FindMinimum[Cos[x],{x,3}]",
      "{-1., {x -> 3.141592653589793}}",
    ),
    ("FindArgMin[(x-1)^2,{x,0}]", "{1.}"),
    ("FindMinValue[(x-1)^2+2,{x,0}]", "2."),
    (
      "Minimize[x^2+y^2,{x,y}\\[Element]Rectangle[{1,1},{2,2}]]",
      "{2, {x -> 1, y -> 1}}",
    ),
    (
      "Maximize[x+y,{x,y}\\[Element]Disk[]]",
      "{Sqrt[2], {x -> 1/Sqrt[2], y -> 1/Sqrt[2]}}",
    ),
    ("Minimize[x^2-2x y+2y^2-2y,{x,y}]", "{-1, {x -> 1, y -> 1}}"),
    (
      "Minimize[{x^2+y^2,x y==1},{x,y}]",
      "{2, {x -> -1, y -> -1}}",
    ),
    (
      "Minimize[{2x+3y,x+y>=4&&x+3y>=6&&x>=0&&y>=0},{x,y}]",
      "{9, {x -> 3, y -> 1}}",
    ),
    ("Minimize[Abs[x-1]+Abs[x-4],x]", "{3, {x -> 5/2}}"),
    ("Minimize[Abs[x-1]+Abs[x-2],x]", "{1, {x -> 3/2}}"),
    ("Minimize[Abs[x]+Abs[x-1],x]", "{1, {x -> 1/2}}"),
    ("Minimize[Abs[x+1]+Abs[x-5],x]", "{6, {x -> -1/2}}"),
  ]);
}

#[test]
fn exact_optimization_3() {
  check(&[
    (
      "Minimize[Abs[x-1]+Abs[x-2]+Abs[x-3]+Abs[x-4],x]",
      "{4, {x -> 5/2}}",
    ),
    ("Maximize[-Abs[x-1]-Abs[x-3],x]", "{-2, {x -> 2}}"),
    ("Minimize[Abs[2x-1]+Abs[2x-3],x]", "{2, {x -> 1}}"),
    ("Minimize[Max[Abs[x],Abs[x-2]],x]", "{1, {x -> 1}}"),
    ("Minimize[Max[x,2x-1,3-x],x]", "{5/3, {x -> 4/3}}"),
    ("Minimize[Max[x^2,(x-2)^2],x]", "{1, {x -> 1}}"),
    ("Minimize[{Max[x,1-x],x>=2},x]", "{2, {x -> 2}}"),
    ("Minimize[Max[x,-x,1],x]", "{1, {x -> -1/2}}"),
    ("MinValue[Max[x,1-x],x]", "1/2"),
    ("ArgMin[Max[x,1-x],x]", "1/2"),
    (
      "Minimize[Max[x,y,1-x-y],{x,y}]",
      "{1/3, {x -> 1/3, y -> 1/3}}",
    ),
    ("Minimize[Sqrt[x]+1,x]", "{1, {x -> 0}}"),
    ("Maximize[Sqrt[4-x^2],x]", "{2, {x -> 0}}"),
    ("Maximize[Sqrt[x]-x,x]", "{1/4, {x -> 1/4}}"),
    ("Minimize[Sqrt[x-1],x]", "{0, {x -> 1}}"),
    ("Minimize[Abs[x-Sqrt[2]],x]", "{0, {x -> Sqrt[2]}}"),
    ("Minimize[Abs[x]-Abs[x-1],x]", "{-1, {x -> -1}}"),
    ("Maximize[Abs[x]-Abs[x-1],x]", "{1, {x -> 2}}"),
    ("Minimize[5,{x,y}]", "{5, {x -> -12/5, y -> -1/2}}"),
    (
      "Minimize[{x y,x-y==1},{x,y}]",
      "{-1/4, {x -> 1/2, y -> -1/2}}",
    ),
    (
      "Minimize[{x^3+y,x+y==1},{x,y}]",
      "{-Infinity, {x -> Indeterminate, y -> Indeterminate}}",
    ),
    (
      "Minimize[{x+y,x>=0},{x,y}]",
      "{-Infinity, {x -> Indeterminate, y -> Indeterminate}}",
    ),
    (
      "Minimize[x+y,{x,y}]",
      "{-Infinity, {x -> Indeterminate, y -> Indeterminate}}",
    ),
    (
      "Minimize[Max[x^2-1,x],x]",
      "{-1 + (1 - Sqrt[5])^2/4, {x -> (1 - Sqrt[5])/2}}",
    ),
    ("Minimize[Max[x^2-4x,2x],x]", "{0, {x -> 0}}"),
    (
      "Maximize[Min[4-x^2,x+1],x]",
      "{1 + (-1 + Sqrt[13])/2, {x -> (-1 + Sqrt[13])/2}}",
    ),
    ("Minimize[Abs[x-1]-2,x]", "{-2, {x -> 1}}"),
    ("Minimize[Abs[x-1]^2+Abs[x],x]", "{3/4, {x -> 1/2}}"),
    ("Minimize[x+Abs[x],x]", "{0, {x -> -1}}"),
    ("Maximize[x-Abs[x],x]", "{0, {x -> 1}}"),
    ("Minimize[Max[Abs[x-1],Abs[x+1]],x]", "{1, {x -> 0}}"),
    ("Minimize[Max[x-1,2-x,3],x]", "{3, {x -> -1/2}}"),
    ("Minimize[Min[x^2,(x-1)^2+1],x]", "{0, {x -> 0}}"),
    ("Minimize[Max[x,2-x]+Abs[x-3],x]", "{3, {x -> 2}}"),
    ("Minimize[x+Sqrt[x],x]", "{0, {x -> 0}}"),
    ("Minimize[Sqrt[x-1]+Sqrt[3-x],x]", "{Sqrt[2], {x -> 1}}"),
    ("Maximize[Sqrt[x-1]+Sqrt[3-x],x]", "{2, {x -> 2}}"),
    ("Minimize[Sqrt[x^2-1],x]", "{0, {x -> -1}}"),
    ("Minimize[x-Sqrt[x],x]", "{-1/4, {x -> 1/4}}"),
    (
      "Minimize[3,{x,y,z}]",
      "{3, {x -> -12/5, y -> -1/2, z -> -9/5}}",
    ),
    (
      "Minimize[3,{a,b,c,d}]",
      "{3, {a -> -12/5, b -> -1/2, c -> -9/5, d -> 3/5}}",
    ),
    ("Maximize[7,x]", "{7, {x -> -12/5}}"),
    ("Maximize[7,{x,y}]", "{7, {x -> -12/5, y -> -1/2}}"),
    ("Minimize[a,x]", "{a, {x -> -12/5}}"),
    ("MinValue[3,x]", "3"),
    ("ArgMin[3,x]", "-12/5"),
    ("Minimize[{3,x>=1},x]", "{3, {x -> 1}}"),
    ("ArgMax[x,y]", "-12/5"),
    ("MinValue[x,y]", "x"),
    ("Minimize[x,y]", "{x, {y -> -12/5}}"),
    ("ArgMin[a+1,{y,z}]", "{-12/5, -1/2}"),
    ("Maximize[a^2,y]", "{a^2, {y -> -12/5}}"),
    ("MinValue[Pi,y]", "Pi"),
    ("ArgMin[Pi,y]", "-12/5"),
    ("MaxValue[Sqrt[2],y]", "Sqrt[2]"),
    ("Minimize[3,{x,y}]", "{3, {x -> -12/5, y -> -1/2}}"),
    ("MaxValue[a,{x,y}]", "a"),
  ]);
}

#[test]
fn messages_for_exact_optimization() {
  check_messages(&[
    (
      "Minimize[{x y,x+y==1},{x,y}]",
      "Minimize::natt: The minimum is not attained at any point satisfying the given constraints.",
    ),
    (
      "Minimize[{x-y,x^2<=y},{x,y}]",
      "Minimize::natt: The minimum is not attained at any point satisfying the given constraints.",
    ),
    (
      "Minimize[x+1/x,x]",
      "Minimize::natt: The minimum is not attained at any point satisfying the given constraints.",
    ),
    (
      "Minimize[{x,x>1},x]",
      "Minimize::wksol: Warning: there is no minimum in the region in which the objective function is defined and the constraints are satisfied; returning a result on the boundary.",
    ),
    (
      "Minimize[Floor[x],x]",
      "Minimize::natt: The minimum is not attained at any point satisfying the given constraints.",
    ),
    (
      "Minimize[{x y,x+y==2},{x,y}]",
      "Minimize::natt: The minimum is not attained at any point satisfying the given constraints.",
    ),
    (
      "Maximize[{x^2+y^2,x+y==1},{x,y}]",
      "Maximize::natt: The maximum is not attained at any point satisfying the given constraints.",
    ),
    (
      "Maximize[{x y,x-y==1},{x,y}]",
      "Maximize::natt: The maximum is not attained at any point satisfying the given constraints.",
    ),
  ]);
}

#[test]
fn control_and_processes() {
  check(&[
    (
      "TransferFunctionModel[1/(s+1),s]",
      "TransferFunctionModel[{{{1}}, 1 + s}, s]",
    ),
    (
      "TransferFunctionPoles[TransferFunctionModel[1/(s^2+3s+2),s]]",
      "{{{-2, -1}}}",
    ),
    (
      "TransferFunctionZeros[TransferFunctionModel[(s+1)/(s^2+3s+2),s]]",
      "{{{-1}}}",
    ),
    (
      "StateSpaceModel[TransferFunctionModel[1/(s+1),s]]",
      "StateSpaceModel[{{{-1}}, {{1}}, {{1}}, {{0}}}]",
    ),
    (
      "OutputResponse[TransferFunctionModel[1/(s+1),s],UnitStep[t],t]",
      "{((-1 + E^t)*UnitStep[t])/E^t}",
    ),
    (
      "ControllableModelQ[StateSpaceModel[{{{1,2},{0,1}},{{0},{1}}}]]",
      "True",
    ),
    (
      "ObservableModelQ[StateSpaceModel[{{{1,2},{0,1}},{{0},{1}},{{1,0}}}]]",
      "True",
    ),
    (
      "ControllabilityMatrix[StateSpaceModel[{{{1,2},{0,1}},{{0},{1}}}]]",
      "{{0, 2}, {1, 1}}",
    ),
    (
      "ObservabilityMatrix[StateSpaceModel[{{{1,2},{0,1}},{{0},{1}},{{1,0}}}]]",
      "{{1, 0}, {1, 2}}",
    ),
    (
      "LyapunovSolve[{{-1,0},{0,-2}},{{1,0},{0,1}}]",
      "{{-1/2, 0}, {0, -1/4}}",
    ),
    (
      "MatrixExp[{{0,1},{-1,0}}t]",
      "{{Cos[t], Sin[t]}, {-Sin[t], Cos[t]}}",
    ),
    ("TimeValue[1000,0.05,10]", "1628.8946267774418"),
    (
      "TimeValue[Cashflow[{-1000,500,600}],0.1,0]",
      "-49.5867768595042",
    ),
    ("EffectiveInterest[0.05,12]", "0.03994410769050427"),
    (
      "Fourier[{1,2,3,4}]",
      "{5. + 0.*I, -1. - 1.*I, -1. + 0.*I, -1. + 1.*I}",
    ),
    ("InverseFourier[{1,0,0,0}]", "{0.5, 0.5, 0.5, 0.5}"),
    ("ListConvolve[{1,1},{1,2,3,4}]", "{3, 5, 7}"),
    ("ListCorrelate[{1,1},{1,2,3,4}]", "{3, 5, 7}"),
    ("MovingAverage[{1,2,3,4,5},2]", "{3/2, 5/2, 7/2, 9/2}"),
    ("MovingMedian[{1,5,2,8,3},3]", "{2, 5, 3}"),
    ("ExponentialMovingAverage[{1,2,3},1/2]", "{1, 3/2, 9/4}"),
    ("Differences[{1,4,9,16},2]", "{2, 2}"),
    ("Accumulate[{1,2,3}]", "{1, 3, 6}"),
    ("Ratios[{1,2,6}]", "{2, 3}"),
    (
      "LowpassFilter[{1.,2.,3.,4.},1]",
      "{1.0362403899844286, 1.5362403899844286, 2.5, 3.463759610015571}",
    ),
    ("BlackmanWindow[0.2]", "0.509787137637478"),
    ("HannWindow[1/4]", "1/2"),
    ("HammingWindow[1/4]", "25/46"),
    (
      "GaussianFilter[{1,2,3,4,5},1]",
      "{1.0993804832086067, 2., 3., 4., 4.9006195167913935}",
    ),
    ("MeanFilter[{1,2,3,4,5},1]", "{3/2, 2, 3, 4, 9/2}"),
    ("MedianFilter[{1,5,2,8,3},1]", "{3, 2, 5, 3, 11/2}"),
    ("MinFilter[{3,1,2},1]", "{1, 1, 1}"),
    ("MaxFilter[{3,1,2},1]", "{3, 3, 2}"),
    ("HaarWavelet[]", "HaarWavelet[]"),
    (
      "WaveletPhi[HaarWavelet[],x]",
      "Piecewise[{{1, Inequality[0, LessEqual, x, Less, 1]}}, 0]",
    ),
    (
      "WaveletPsi[HaarWavelet[],x]",
      "Piecewise[{{-1, 1/2 < x < 1}, {1, 0 < x < 1/2}}, 0]",
    ),
    (
      "DiscreteFourierTransform[{1,2}]",
      "DiscreteFourierTransform[{1, 2}]",
    ),
    (
      "CrossCorrelation[{1,2,3},{1,2,3}]",
      "CrossCorrelation[{1, 2, 3}, {1, 2, 3}]",
    ),
    ("CorrelationFunction[{1,2,3,4},1]", "1/4"),
    ("CovarianceFunction[{1,2,3,4},1]", "5/16"),
    (
      "CovarianceFunction[ARProcess[{1/2},1],h]",
      "2^(2 - Abs[h])/3",
    ),
    (
      "CovarianceFunction[MAProcess[{1/2},1],h]",
      "Piecewise[{{1/2, Abs[h] == 1}, {5/4, Abs[h] == 0}}, 0]",
    ),
    (
      "PowerSpectralDensity[ARProcess[{1/2},1],w]",
      "(5/4 - Cos[w])^(-1)",
    ),
    ("Mean[ARProcess[{1/2},1][t]]", "0"),
    ("Variance[WienerProcess[][t]]", "t"),
    ("Mean[PoissonProcess[l][t]]", "l*t"),
    ("Variance[PoissonProcess[l][t]]", "l*t"),
    (
      "PDF[WienerProcess[][t],x]",
      "1/(E^(x^2/(2*t))*Sqrt[2*Pi]*Sqrt[t])",
    ),
    (
      "PDF[PoissonProcess[l][t],k]",
      "Piecewise[{{(l*t)^k/(E^(l*t)*k!), k >= 0}}, 0]",
    ),
    ("CovarianceFunction[WienerProcess[],s,t]", "Min[s, t]"),
    (
      "Mean[GeometricBrownianMotionProcess[m,s,x0][t]]",
      "E^((s^2*t)/2 + (m - s^2/2)*t)*x0",
    ),
    (
      "Variance[OrnsteinUhlenbeckProcess[m,s,th][t]]",
      "s^2/(2*th)",
    ),
    ("Mean[BinomialProcess[p][n]]", "n*p"),
    (
      "PDF[StationaryDistribution[DiscreteMarkovProcess[1,{{1/2,1/2},{1/4,3/4}}]],x]",
      "Piecewise[{{Boole[x == 1]/3 + (2*Boole[x == 2])/3, Inequality[1, LessEqual, x, LessEqual, 2]}}, 0]",
    ),
    ("Mean[RandomWalkProcess[p][t]]", "(-1 + 2*p)*t"),
    (
      "PDF[RandomWalkProcess[1/2][3],x]",
      "Piecewise[{{2^(-1 + (-3 - x)/2 + (-3 + x)/2)*(1 + (-1)^(3 + x))*Binomial[3, (3 + x)/2], Inequality[-3, LessEqual, x, LessEqual, 3]}}, 0]",
    ),
    (
      "QueueProperties[QueueingProcess[1,2],\"MeanQueueSize\"]",
      "1/2",
    ),
    (
      "PDF[BrownianBridgeProcess[][1/2],x]",
      "Sqrt[2/Pi]/E^(2*x^2)",
    ),
    ("WeakStationarity[ARProcess[{1/2},1]]", "True"),
    ("CompoundExpression[a=3,a^2]", "9"),
    (
      "DateDifference[DateObject[{2020,1,1}],DateObject[{2020,3,1}]]",
      "Quantity[60, \"Days\"]",
    ),
    ("DatePlus[{2020,1,31},{1,\"Month\"}]", "{2020, 2, 29}"),
    ("DayName[{2024,2,29}]", "Thursday"),
    ("DayCount[{2020,1,1},{2020,12,31}]", "365"),
    ("DateList[{2020,14,1}]", "{2021, 2, 1, 0, 0, 0.}"),
    ("LeapYearQ[{2024}]", "True"),
    ("JulianDate[{2000,1,1}]", "2.4515445*^6"),
    (
      "FromJulianDate[2451544.5]",
      "DateObject[{2000, 1, 1, 0, 0, 0.}, \"Instant\", \"Gregorian\", 0.]",
    ),
    ("UnixTime[{1970,1,2},TimeZone->0]", "86400"),
    (
      "DateString[{2020,3,5},{\"Day\",\"/\",\"Month\",\"/\",\"Year\"}]",
      "\"05/03/2020\"",
    ),
    ("DateString[{2020,3,5},\"ISODate\"]", "\"2020-03-05\""),
    ("DateValue[{2020,3,5},\"DayOfYear\"]", "65"),
    (
      "DateBounds[{{2020,1,1},{2021,5,6}}]",
      "{{2020, 1, 1}, {2021, 5, 6}}",
    ),
    (
      "ControllableModelQ[StateSpaceModel[{{{1,0},{0,1}},{{0},{1}}}]]",
      "False",
    ),
    (
      "ControllableModelQ[StateSpaceModel[{{{a,1},{0,b}},{{0},{1}}}]]",
      "True",
    ),
    (
      "ObservabilityMatrix[StateSpaceModel[{{{1,2},{3,4}},{{0},{1}},{{1,1}}}]]",
      "{{1, 1}, {4, 6}}",
    ),
    (
      "ObservabilityMatrix[StateSpaceModel[{{{1,2},{3,4}},{{0},{1}}}]]",
      "{{1, 0}, {0, 1}, {1, 2}, {3, 4}}",
    ),
    (
      "ControllabilityMatrix[StateSpaceModel[{{{1,2,0},{0,1,1},{1,0,1}},{{0},{1},{0}}}]]",
      "{{0, 2, 4}, {1, 1, 1}, {0, 0, 2}}",
    ),
    (
      "ControllabilityMatrix[StateSpaceModel[{{{1,2},{0,1}},{{0,1},{1,1}}}]]",
      "{{0, 1, 2, 3}, {1, 1, 1, 1}}",
    ),
    (
      "ObservableModelQ[StateSpaceModel[{{{1,0},{0,1}},{{0},{1}},{{1,0}}}]]",
      "False",
    ),
  ]);
}

#[test]
fn control_and_processes_2() {
  check(&[
    (
      "ControllabilityGramian[StateSpaceModel[{{{-1,0},{0,-2}},{{1},{1}},{{1,1}}}]]",
      "{{1/2, 1/3}, {1/3, 1/4}}",
    ),
    (
      "ObservabilityGramian[StateSpaceModel[{{{-1,0},{0,-2}},{{1},{1}},{{1,1}}}]]",
      "{{1/2, 1/3}, {1/3, 1/4}}",
    ),
    (
      "StateSpaceModel[TransferFunctionModel[1/(s^2+3s+2),s]]",
      "StateSpaceModel[{{{0, 1}, {-2, -3}}, {{0}, {1}}, {{1, 0}}, {{0}}}]",
    ),
    (
      "StateSpaceModel[TransferFunctionModel[(s+3)/(s^2+3s+2),s]]",
      "StateSpaceModel[{{{0, 1}, {-2, -3}}, {{0}, {1}}, {{3, 1}}, {{0}}}]",
    ),
    (
      "StateSpaceModel[TransferFunctionModel[(s+3)/(s+2),s]]",
      "StateSpaceModel[{{{-2}}, {{1}}, {{1}}, {{1}}}]",
    ),
    (
      "TransferFunctionModel[StateSpaceModel[{{{0,1},{-2,-3}},{{0},{1}},{{1,0}}}],s]",
      "TransferFunctionModel[{{{1}}, 2 + 3*s + s^2}, s]",
    ),
    (
      "OutputResponse[TransferFunctionModel[1/(s+1),s],1,t]",
      "{(-1 + E^t)/E^t}",
    ),
    (
      "OutputResponse[TransferFunctionModel[1/(s+1),s],DiracDelta[t],t]",
      "{HeavisideTheta[t]/E^t}",
    ),
    (
      "OutputResponse[TransferFunctionModel[1/(s^2+3s+2),s],UnitStep[t],t]",
      "{((-1 + E^t)^2*UnitStep[t])/(2*E^(2*t))}",
    ),
    (
      "StateResponse[StateSpaceModel[{{{-1}},{{1}}}],1,t]",
      "{(-1 + E^t)/E^t}",
    ),
    ("Mean[ARProcess[{1/2},1][3]]", "0"),
    ("Variance[ARProcess[{1/2},1][t]]", "4/3"),
    ("Variance[ARProcess[{a},v][t]]", "-(v/(-1 + a^2))"),
    ("Mean[ARProcess[2,{1/2},1][t]]", "4"),
    ("Mean[MAProcess[{1/2},1][t]]", "0"),
    ("Variance[MAProcess[{1/2},1][t]]", "5/4"),
    ("Mean[MAProcess[3,{1/2},1][t]]", "3"),
    ("Mean[ARMAProcess[{1/2},{1/3},1][t]]", "0"),
    (
      "PowerSpectralDensity[ARProcess[{a},v],w]",
      "v/(1 + a^2 - 2*a*Cos[w])",
    ),
    ("PowerSpectralDensity[MAProcess[{1/2},1],w]", "5/4 + Cos[w]"),
    (
      "PowerSpectralDensity[MAProcess[{b},v],w]",
      "v*(1 + b^2 + 2*b*Cos[w])",
    ),
    (
      "PowerSpectralDensity[ARProcess[{1/2,1/4},1],w]",
      "(21/16 - (3*Cos[w])/4 - Cos[2*w]/2)^(-1)",
    ),
    (
      "PowerSpectralDensity[ARMAProcess[{1/2},{1/3},1],w]",
      "(10/9 + (2*Cos[w])/3)/(5/4 - Cos[w])",
    ),
    ("CorrelationFunction[MAProcess[{1/2},1],1]", "2/5"),
    (
      "CorrelationFunction[MAProcess[{1/2},1],h]",
      "(4*Piecewise[{{1/2, Abs[h] == 1}, {5/4, Abs[h] == 0}}, 0])/5",
    ),
    ("CorrelationFunction[ARProcess[{1/2},1],h]", "2^(-Abs[h])"),
    ("Variance[RandomWalkProcess[p][t]]", "4*(1 - p)*p*t"),
    ("Mean[RandomWalkProcess[1/3][5]]", "-5/3"),
    ("Variance[RandomWalkProcess[1/3][5]]", "40/9"),
    ("Mean[RandomWalkProcess[p,q][t]]", "(p - q)*t"),
    (
      "Variance[RandomWalkProcess[p,q][t]]",
      "(p - (p - q)^2 + q)*t",
    ),
    (
      "PDF[RandomWalkProcess[p][t],x]",
      "Piecewise[{{((1 + (-1)^(t + x))*(1 - p)^((t - x)/2)*p^((t + x)/2)*Binomial[t, (t + x)/2])/2, t + x >= 0 && t - x >= 0}}, 0]",
    ),
    ("PDF[RandomWalkProcess[1/3][4],2]", "8/81"),
    (
      "CovarianceFunction[RandomWalkProcess[p],s,t]",
      "4*(1 - p)*p*Min[s, t]",
    ),
    ("CDF[RandomWalkProcess[1/2][2],0]", "3/4"),
    (
      "Mean[StationaryDistribution[DiscreteMarkovProcess[1,{{1/2,1/2},{1/4,3/4}}]]]",
      "5/3",
    ),
    (
      "Probability[x==1,x\\[Distributed]StationaryDistribution[DiscreteMarkovProcess[1,{{1/2,1/2},{1/4,3/4}}]]]",
      "1/3",
    ),
    (
      "PDF[DiscreteMarkovProcess[1,{{1/2,1/2},{1/4,3/4}}][2],x]",
      "(3*Boole[1 == x])/8 + (5*Boole[2 == x])/8",
    ),
    (
      "PDF[DiscreteMarkovProcess[1,{{1/2,1/2},{1/4,3/4}}][2],1]",
      "3/8",
    ),
    (
      "PDF[DiscreteMarkovProcess[{1/2,1/2},{{1/2,1/2},{1/4,3/4}}][1],2]",
      "5/8",
    ),
    (
      "Mean[DiscreteMarkovProcess[1,{{1/2,1/2},{1/4,3/4}}][1]]",
      "3/2",
    ),
    (
      "MarkovProcessProperties[DiscreteMarkovProcess[1,{{1/2,1/2},{1/4,3/4}}],\"Irreducible\"]",
      "True",
    ),
    (
      "MarkovProcessProperties[DiscreteMarkovProcess[1,{{1/2,1/2},{0,1}}],\"AbsorbingClasses\"]",
      "{{2}}",
    ),
    (
      "MarkovProcessProperties[DiscreteMarkovProcess[1,{{1/2,1/2},{0,1}}],\"TransientClasses\"]",
      "{{1}}",
    ),
    (
      "MarkovProcessProperties[DiscreteMarkovProcess[1,{{1/2,1/2},{0,1}}],\"RecurrentClasses\"]",
      "{{2}}",
    ),
    (
      "MarkovProcessProperties[DiscreteMarkovProcess[1,{{1/2,1/2},{1/4,3/4}}],\"TransitionMatrix\"]//Normal",
      "{{1/2, 1/2}, {1/4, 3/4}}",
    ),
    (
      "MarkovProcessProperties[DiscreteMarkovProcess[1,{{1/2,1/2},{1/4,3/4}}],\"Primitive\"]",
      "True",
    ),
    (
      "MarkovProcessProperties[DiscreteMarkovProcess[1,{{1/2,1/2},{1/4,3/4}}],\"LimitTransitionMatrix\"]",
      "{{1/3, 2/3}, {1/3, 2/3}}",
    ),
    (
      "QueueProperties[QueueingProcess[1,2],\"UtilizationFactor\"]",
      "1/2",
    ),
    (
      "QueueProperties[QueueingProcess[1,2],\"MeanSystemSize\"]",
      "1",
    ),
    (
      "QueueProperties[QueueingProcess[1,2],\"MeanSystemTime\"]",
      "1",
    ),
    (
      "QueueProperties[QueueingProcess[1,2],\"MeanQueueTime\"]",
      "1/2",
    ),
    (
      "QueueProperties[QueueingProcess[l,m],\"MeanSystemSize\"]",
      "l/(-l + m)",
    ),
    (
      "QueueProperties[QueueingProcess[l,m],\"UtilizationFactor\"]",
      "l/m",
    ),
    (
      "QueueProperties[QueueingProcess[3,2,2],\"MeanQueueSize\"]",
      "27/14",
    ),
    (
      "PDF[StationaryDistribution[QueueingProcess[1,2]],k]",
      "Piecewise[{{2^(-1 - k), k >= 0}}, 0]",
    ),
    ("Mean[StationaryDistribution[QueueingProcess[1,2]]]", "1"),
    ("WaveletPsi[HaarWavelet[],1/4]", "1."),
    ("WaveletPsi[HaarWavelet[],1/2]", "0."),
    ("WaveletPhi[HaarWavelet[],1/4]", "1."),
    (
      "WaveletPsi[MexicanHatWavelet[],x]",
      "(-2*(-1 + x^2))/(Sqrt[3]*E^(x^2/2)*Pi^(1/4))",
    ),
    (
      "WaveletPsi[ShannonWavelet[],x]",
      "(2*(-Cos[Pi*x] + Sin[2*Pi*x]))/(Pi - 2*Pi*x)",
    ),
    ("WaveletPhi[ShannonWavelet[],x]", "Sinc[Pi*x]"),
    (
      "WaveletFilterCoefficients[HaarWavelet[],\"PrimalLowpass\"]",
      "{{0, 0.5}, {1, 0.5}}",
    ),
    (
      "WaveletFilterCoefficients[HaarWavelet[],\"PrimalHighpass\"]",
      "{{0, 0.5}, {1, -0.5}}",
    ),
    (
      "FourierDCT[{1,0,0}]",
      "{0.5773502691896258, 0.5000000000000001, 0.288675134594813}",
    ),
    (
      "QueueProperties[QueueingProcess[l,m],\"MeanQueueSize\"]",
      "l^2/(m*(-l + m))",
    ),
    (
      "QueueProperties[QueueingProcess[l,m],\"MeanQueueTime\"]",
      "l/(m*(-l + m))",
    ),
    (
      "QueueProperties[QueueingProcess[l,m],\"MeanSystemTime\"]",
      "(-l + m)^(-1)",
    ),
    ("QueueProperties[QueueingProcess[l,m],\"Throughput\"]", "l"),
    ("QueueProperties[QueueingProcess[1,2],\"Throughput\"]", "1"),
    (
      "QueueProperties[QueueingProcess[2,1],\"MeanSystemSize\"]",
      "Missing[\"NotAvailable\"]",
    ),
    ("QueueProperties[QueueingProcess[1,2],\"ArrivalRate\"]", "1"),
    ("QueueProperties[QueueingProcess[1,2],\"ServiceRate\"]", "2"),
    (
      "QueueProperties[QueueingProcess[1,2],\"ServiceChannels\"]",
      "1",
    ),
    (
      "QueueProperties[QueueingProcess[1,2],\"SystemCapacity\"]",
      "Infinity",
    ),
    (
      "QueueProperties[QueueingProcess[1,2],\"InitialState\"]",
      "0",
    ),
    (
      "QueueProperties[QueueingProcess[1,2],\"QueueNotation\"]",
      "\"M/M/1\"",
    ),
    (
      "QueueProperties[QueueingProcess[3,2,2],\"MeanSystemSize\"]",
      "24/7",
    ),
    (
      "QueueProperties[QueueingProcess[3,2,2],\"MeanSystemTime\"]",
      "8/7",
    ),
  ]);
}

#[test]
fn control_and_processes_3() {
  check(&[
    (
      "QueueProperties[QueueingProcess[3,2,2],\"MeanQueueTime\"]",
      "9/14",
    ),
    (
      "QueueProperties[QueueingProcess[3,2,2],\"UtilizationFactor\"]",
      "3/4",
    ),
    (
      "QueueProperties[QueueingProcess[5,2,4],\"MeanQueueSize\"]",
      "3125/5862",
    ),
    (
      "QueueingProcess[1,2]",
      "QueueingProcess[1, 2, 1, Infinity, 0]",
    ),
    (
      "QueueingProcess[1,2,3]",
      "QueueingProcess[1, 2, 3, Infinity, 0]",
    ),
    (
      "PDF[StationaryDistribution[QueueingProcess[l,m]],k]",
      "Piecewise[{{-(((l - m)*(l/m)^k)/m), k >= 0}}, 0]",
    ),
    (
      "PDF[StationaryDistribution[QueueingProcess[1,3]],2]",
      "2/27",
    ),
    (
      "Variance[StationaryDistribution[QueueingProcess[1,2]]]",
      "2",
    ),
    (
      "CDF[StationaryDistribution[QueueingProcess[1,2]],3]",
      "15/16",
    ),
    (
      "MarkovProcessProperties[DiscreteMarkovProcess[1,{{1/2,1/2},{1/4,3/4}}],\"CommunicatingClasses\"]",
      "{{1, 2}}",
    ),
    (
      "MarkovProcessProperties[DiscreteMarkovProcess[1,{{0,1},{1,0}}],\"Primitive\"]",
      "False",
    ),
    (
      "MarkovProcessProperties[DiscreteMarkovProcess[1,{{0,1},{1,0}}],\"PeriodicClasses\"]",
      "{{1, 2}}",
    ),
    (
      "MarkovProcessProperties[DiscreteMarkovProcess[1,{{0,1},{1,0}}],\"Aperiodic\"]",
      "False",
    ),
    (
      "MarkovProcessProperties[DiscreteMarkovProcess[1,{{0,1},{1,0}}],\"Irreducible\"]",
      "True",
    ),
    (
      "MarkovProcessProperties[DiscreteMarkovProcess[1,{{1/2,1/2},{1/4,3/4}}],\"HoldingTimeMean\"]",
      "{1, 3}",
    ),
    (
      "MarkovProcessProperties[DiscreteMarkovProcess[1,{{1/2,1/2,0},{0,1,0},{1/3,1/3,1/3}}],\"TransientClasses\"]",
      "{{1}, {3}}",
    ),
    (
      "MarkovProcessProperties[DiscreteMarkovProcess[1,{{1/2,1/2,0},{0,1,0},{1/3,1/3,1/3}}],\"CommunicatingClasses\"]",
      "{{2}, {1}, {3}}",
    ),
    (
      "MarkovProcessProperties[DiscreteMarkovProcess[1,{{0,1,0},{1,0,0},{1/3,1/3,1/3}}],\"RecurrentClasses\"]",
      "{{1, 2}}",
    ),
    (
      "MarkovProcessProperties[DiscreteMarkovProcess[1,{{0,1,0},{1,0,0},{1/3,1/3,1/3}}],\"AbsorbingClasses\"]",
      "{}",
    ),
    (
      "MarkovProcessProperties[DiscreteMarkovProcess[1,{{1/2,1/2,0},{0,1,0},{1/3,1/3,1/3}}],\"LimitTransitionMatrix\"]",
      "{{0, 1, 0}, {0, 1, 0}, {0, 1, 0}}",
    ),
    (
      "MarkovProcessProperties[DiscreteMarkovProcess[1,{{1,0,0},{1/2,0,1/2},{0,0,1}}],\"RecurrentClasses\"]",
      "{{1}, {3}}",
    ),
    (
      "Mean[DiscreteMarkovProcess[1,{{1/2,1/2},{1/4,3/4}}][2]]",
      "13/8",
    ),
    (
      "Variance[DiscreteMarkovProcess[1,{{1/2,1/2},{1/4,3/4}}][1]]",
      "1/4",
    ),
    ("Variance[ARProcess[{1/2,1/4},1][t]]", "48/25"),
    ("Variance[ARMAProcess[{1/2},{1/3},1][t]]", "52/27"),
    (
      "Variance[ARMAProcess[{a},{b},v][t]]",
      "(-v - 2*a*b*v - b^2*v)/(-1 + a^2)",
    ),
    ("Variance[MAProcess[{b},v][t]]", "(1 + b^2)*v"),
    ("Variance[MAProcess[{1/2,1/3},1][t]]", "49/36"),
    ("Mean[ARProcess[c,{a},v][t]]", "c/(1 - a)"),
    ("Mean[ARProcess[c,{a,b},v][t]]", "c/(1 - a - b)"),
    ("Mean[ARMAProcess[c,{a},{b},v][t]]", "c/(1 - a)"),
    ("Mean[MAProcess[c,{b},v][t]]", "c"),
    (
      "PowerSpectralDensity[ARProcess[{1/2},3],w]",
      "3/(5/4 - Cos[w])",
    ),
    (
      "PowerSpectralDensity[ARMAProcess[{a},{b},v],w]",
      "(v*(1 + b^2 + 2*b*Cos[w]))/(1 + a^2 - 2*a*Cos[w])",
    ),
    (
      "PowerSpectralDensity[MAProcess[{1/2,1/3},1],w]",
      "49/36 + (4*Cos[w])/3 + (2*Cos[2*w])/3",
    ),
    ("PowerSpectralDensity[ARProcess[{1/2},1],0]", "4"),
    (
      "PDF[ARProcess[{1/2},1][t],x]",
      "Sqrt[3/(2*Pi)]/(2*E^((3*x^2)/8))",
    ),
    (
      "PDF[MAProcess[{1/2},1][t],x]",
      "Sqrt[2/(5*Pi)]/E^((2*x^2)/5)",
    ),
    (
      "PDF[RandomWalkProcess[1/2][t],x]",
      "Piecewise[{{2^(-1 + (-t - x)/2 + (-t + x)/2)*(1 + (-1)^(t + x))*Binomial[t, (t + x)/2], t + x >= 0 && t - x >= 0}}, 0]",
    ),
    ("PDF[RandomWalkProcess[1/2][4],0]", "3/8"),
    ("PDF[RandomWalkProcess[1/2][4],1]", "0"),
    (
      "PDF[RandomWalkProcess[p][2],x]",
      "Piecewise[{{((1 + (-1)^(2 + x))*(1 - p)^((2 - x)/2)*p^((2 + x)/2)*Binomial[2, (2 + x)/2])/2, Inequality[-2, LessEqual, x, LessEqual, 2]}}, 0]",
    ),
    ("CDF[RandomWalkProcess[1/2][4],1]", "11/16"),
    ("CovarianceFunction[RandomWalkProcess[1/2],2,3]", "2"),
    (
      "CorrelationFunction[RandomWalkProcess[p],s,t]",
      "Min[s, t]/Sqrt[s*t]",
    ),
    (
      "StateResponse[StateSpaceModel[{{{-1}},{{1}}}],UnitStep[t],t]",
      "{((-1 + E^t)*UnitStep[t])/E^t}",
    ),
    (
      "StateResponse[{StateSpaceModel[{{{-1}},{{1}}}],{2}},1,t]",
      "{(1 + E^t)/E^t}",
    ),
    (
      "StateResponse[{StateSpaceModel[{{{-1}},{{1}}}],{2}},0,t]",
      "{2/E^t}",
    ),
    (
      "StateResponse[StateSpaceModel[{{{0,1},{-2,-3}},{{0},{1}}}],1,t]",
      "{(-1 + E^t)^2/(2*E^(2*t)), (-1 + E^t)/E^(2*t)}",
    ),
    (
      "OutputResponse[StateSpaceModel[{{{-1}},{{1}},{{1}}}],1,t]",
      "{(-1 + E^t)/E^t}",
    ),
    (
      "OutputResponse[StateSpaceModel[{{{0,1},{-2,-3}},{{0},{1}},{{1,0}}}],1,t]",
      "{(-1 + E^t)^2/(2*E^(2*t))}",
    ),
    (
      "OutputResponse[StateSpaceModel[{{{-1}},{{1}},{{1}},{{1}}}],1,t]",
      "{1 + (-1 + E^t)/E^t}",
    ),
    (
      "StateSpaceModel[TransferFunctionModel[2/(3s+1),s]]",
      "StateSpaceModel[{{{-1/3}}, {{1}}, {{2/3}}, {{0}}}]",
    ),
    (
      "StateSpaceModel[TransferFunctionModel[(2s+1)/(3s+1),s]]",
      "StateSpaceModel[{{{-1/3}}, {{1}}, {{1/9}}, {{2/3}}}]",
    ),
    (
      "StateSpaceModel[TransferFunctionModel[1/(s^3+2s^2+3s+4),s]]",
      "StateSpaceModel[{{{0, 1, 0}, {0, 0, 1}, {-4, -3, -2}}, {{0}, {0}, {1}}, {{1, 0, 0}}, {{0}}}]",
    ),
    (
      "StateSpaceModel[TransferFunctionModel[a/(s+b),s]]",
      "StateSpaceModel[{{{-b}}, {{1}}, {{a}}, {{0}}}]",
    ),
    (
      "TransferFunctionModel[StateSpaceModel[{{{-1}},{{1}},{{1}}}],s]",
      "TransferFunctionModel[{{{-1}}, -1 - s}, s]",
    ),
    (
      "TransferFunctionModel[StateSpaceModel[{{{0,1},{-2,-3}},{{0},{1}},{{1,1}}}],s]",
      "TransferFunctionModel[{{{1 + s}}, 2 + 3*s + s^2}, s]",
    ),
    (
      "TransferFunctionModel[StateSpaceModel[{{{a}},{{b}},{{c}},{{d}}}],s]",
      "TransferFunctionModel[{{{-(b*c) + a*d - d*s}}, a - s}, s]",
    ),
    (
      "TransferFunctionModel[StateSpaceModel[{{{0,1},{-2,-3}},{{0},{1}}}],s]",
      "TransferFunctionModel[{{{1}, {s}}, 2 + 3*s + s^2}, s]",
    ),
    (
      "ControllabilityGramian[StateSpaceModel[{{{0,1},{-2,-3}},{{0},{1}}}]]",
      "{{1/12, 0}, {0, 1/6}}",
    ),
    (
      "ObservabilityGramian[StateSpaceModel[{{{0,1},{-2,-3}},{{0},{1}},{{1,0}}}]]",
      "{{11/12, 1/4}, {1/4, 1/12}}",
    ),
    (
      "ObservableModelQ[StateSpaceModel[{{{1,2},{3,4}},{{0},{1}}}]]",
      "True",
    ),
    (
      "Eigenvalues[StateSpaceModel[{{{0,1},{-2,-3}},{{0},{1}},{{1,0}}}]]",
      "Eigenvalues[StateSpaceModel[{{{0, 1}, {-2, -3}}, {{0}, {1}}, {{1, 0}}}]]",
    ),
    (
      "SystemsModelOrder[StateSpaceModel[{{{0,1},{-2,-3}},{{0},{1}},{{1,0}}}]]",
      "2",
    ),
    (
      "SystemsModelDimensions[StateSpaceModel[{{{0,1},{-2,-3}},{{0},{1}},{{1,0}}}]]",
      "{1, 1}",
    ),
    ("WaveletPhi[HaarWavelet[],0]", "1."),
    ("WaveletPhi[HaarWavelet[],1]", "0."),
    ("WaveletPsi[HaarWavelet[],3/4]", "-1."),
    ("WaveletPsi[HaarWavelet[],0]", "0."),
    ("WaveletPsi[HaarWavelet[],1]", "0."),
    ("WaveletPsi[HaarWavelet[],0.3]", "1."),
    ("WaveletPsi[HaarWavelet[],2]", "0."),
    ("WaveletPhi[HaarWavelet[],2]", "0."),
    (
      "WaveletPsi[MexicanHatWavelet[2],x]",
      "-((Sqrt[2/3]*(-1 + x^2/4))/(E^(x^2/8)*Pi^(1/4)))",
    ),
    ("WaveletPsi[MexicanHatWavelet[],1]", "0."),
    (
      "WaveletPsi[GaborWavelet[],x]",
      "E^((6*I)*x - x^2/2)/Pi^(1/4)",
    ),
    (
      "WaveletPsi[DGaussianWavelet[],x]",
      "(-2*(-1 + x^2))/(Sqrt[3]*E^(x^2/2)*Pi^(1/4))",
    ),
    (
      "WaveletPsi[DGaussianWavelet[3],x]",
      "(-2*Sqrt[2/15]*x*(-3 + x^2))/(E^(x^2/2)*Pi^(1/4))",
    ),
    (
      "WaveletPsi[PaulWavelet[],x]",
      "(8*Sqrt[2/(35*Pi)])/(1 - I*x)^5",
    ),
  ]);
}

#[test]
fn control_and_processes_4() {
  check(&[
    ("Sqrt[2/Log[2]]", "Sqrt[2/Log[2]]"),
    (
      "WaveletPsi[DGaussianWavelet[4],x]",
      "(-4*(3 - 6*x^2 + x^4))/(Sqrt[105]*E^(x^2/2)*Pi^(1/4))",
    ),
    (
      "WaveletPsi[DGaussianWavelet[5],x]",
      "(-4*Sqrt[2/105]*x*(15 - 10*x^2 + x^4))/(3*E^(x^2/2)*Pi^(1/4))",
    ),
    (
      "WaveletPsi[DGaussianWavelet[1],x]",
      "-((Sqrt[2]*x)/(E^(x^2/2)*Pi^(1/4)))",
    ),
    (
      "WaveletPsi[MexicanHatWavelet[1/2],x]",
      "(-2*Sqrt[2/3]*(-1 + 4*x^2))/(E^(2*x^2)*Pi^(1/4))",
    ),
  ]);
}

#[test]
fn messages_for_control_and_processes() {
  check_messages(&[
    (
      "ControllabilityMatrix[{{1,2},{0,1}}]",
      "ControllabilityMatrix::invss: {{1, 2}, {0, 1}} is not a valid StateSpaceModel object.",
    ),
    (
      "ControllabilityGramian[StateSpaceModel[{{{1,0},{0,-2}},{{1},{1}},{{1,1}}}]]",
      "ControllabilityGramian::uns: The controllability Gramian is not defined because StateSpaceModel[{{{1, 0}, {0, -2}}, {{1}, {1}}}, SamplingPeriod -> None] is unstable.",
    ),
    (
      "ControllableModelQ[3]",
      "ControllableModelQ::invsys2: 3 is not a valid StateSpaceModel or AffineStateSpaceModel.",
    ),
    (
      "SystemsModelOrder[TransferFunctionModel[1/(s^2+1),s]]",
      "SystemsModelOrder::nspt: SystemsModelOrder does not currently support TransferFunctionModel objects.",
    ),
    (
      "WaveletPsi[MexicanHatWavelet[s],x]",
      "MexicanHatWavelet::width: The specified width parameter s should be a positive machine number.",
    ),
    (
      "WaveletPsi[MexicanHatWavelet[-1],x]",
      "MexicanHatWavelet::width: The specified width parameter -1 should be a positive machine number.",
    ),
  ]);
}

#[test]
fn radicals_of_numeric_values() {
  check(&[
    ("Sqrt[2] Sqrt[Log[2]]", "Sqrt[2*Log[2]]"),
    ("Sqrt[Log[2]] Sqrt[Log[3]]", "Sqrt[Log[2]*Log[3]]"),
    ("Sqrt[Pi] Sqrt[Log[2]]", "Sqrt[Pi*Log[2]]"),
    ("x Sqrt[Pi] Sqrt[Log[2]]", "x*Sqrt[Pi*Log[2]]"),
    ("Sqrt[2 x Log[2]]", "Sqrt[x]*Sqrt[2*Log[2]]"),
    ("Sqrt[x Log[2]]", "Sqrt[x]*Sqrt[Log[2]]"),
    ("Sqrt[2 Pi x Log[2]]", "Sqrt[x]*Sqrt[2*Pi*Log[2]]"),
    ("Sqrt[Log[2] Log[3] x]", "Sqrt[x]*Sqrt[Log[2]*Log[3]]"),
    ("Sqrt[4 Log[2]]", "2*Sqrt[Log[2]]"),
    ("x Sqrt[4 Log[2]]", "2*x*Sqrt[Log[2]]"),
    ("Sqrt[Log[1/2]]", "I*Sqrt[Log[2]]"),
    ("Sqrt[2 Log[1/2]]", "I*Sqrt[2*Log[2]]"),
    ("Sqrt[2] Sqrt[Log[1/2]]", "I*Sqrt[2*Log[2]]"),
    ("x Sqrt[-2 Log[2]]", "I*x*Sqrt[2*Log[2]]"),
    ("Sqrt[-Log[2]] Sqrt[2]", "I*Sqrt[2*Log[2]]"),
    ("Sqrt[2] Sqrt[Sin[1]]", "Sqrt[2*Sin[1]]"),
    (
      "Sqrt[3] Sqrt[EulerGamma Log[2]]",
      "Sqrt[3*EulerGamma*Log[2]]",
    ),
    ("(2 Log[2])^(1/3) x", "x*(2*Log[2])^(1/3)"),
    ("2^(1/3) Log[2]^(1/3)", "(2*Log[2])^(1/3)"),
    ("2^(2/3) Log[2]^(2/3)", "(2*Log[2])^(2/3)"),
    ("2^(1/3) Sqrt[Log[2]]", "2^(1/3)*Sqrt[Log[2]]"),
    ("Sqrt[Log[2]]/Sqrt[Log[3]]", "Sqrt[Log[2]/Log[3]]"),
    ("Sqrt[Log[2]]/Sqrt[2]", "Sqrt[Log[2]/2]"),
    ("x Sqrt[Log[2]]/Sqrt[2]", "x*Sqrt[Log[2]/2]"),
    ("1/(Sqrt[2] Sqrt[Log[2]])", "1/Sqrt[2*Log[2]]"),
    ("1/(Sqrt[Pi] Sqrt[Log[2]])", "1/Sqrt[Pi*Log[2]]"),
    ("2/Sqrt[Log[2]]", "2/Sqrt[Log[2]]"),
    ("2 Sqrt[Log[2]]/Sqrt[2]", "Sqrt[2*Log[2]]"),
    ("3 Sqrt[Log[2]]/Sqrt[2]", "3*Sqrt[Log[2]/2]"),
    ("Sqrt[Log[2]/3]/2", "Sqrt[Log[2]/3]/2"),
    ("Sqrt[Log[2]] Log[2]", "Log[2]^(3/2)"),
    ("Log[2]/Sqrt[2 Log[2]]", "Sqrt[Log[2]/2]"),
    ("Log[2]/Sqrt[Log[2]]", "Sqrt[Log[2]]"),
    ("Sqrt[2 Log[2]] Sqrt[2 Log[2]]", "2*Log[2]"),
    ("Sqrt[2 Log[2]] Sqrt[3 Log[2]]", "Sqrt[6]*Log[2]"),
    ("Sqrt[2 Log[2]] Sqrt[Log[2]]", "Sqrt[2]*Log[2]"),
    ("Sqrt[6 Log[2]] Sqrt[2]", "2*Sqrt[3*Log[2]]"),
    ("Sqrt[Gamma[1/3]] Sqrt[2]", "Sqrt[2*Gamma[1/3]]"),
    ("Sqrt[2] Sqrt[Zeta[3]]", "Sqrt[2*Zeta[3]]"),
    ("Sqrt[Zeta[3]/Pi] Sqrt[2]", "Sqrt[(2*Zeta[3])/Pi]"),
    ("Sqrt[2] Sqrt[f[2]]", "Sqrt[2]*Sqrt[f[2]]"),
    ("Sqrt[2 f[2]]", "Sqrt[2]*Sqrt[f[2]]"),
    ("Sqrt[2 Log[x]]", "Sqrt[2]*Sqrt[Log[x]]"),
    ("(2 Log[2])^(3/2)", "2*Sqrt[2]*Log[2]^(3/2)"),
    ("(2 Log[2])^(3/2) x", "2*Sqrt[2]*x*Log[2]^(3/2)"),
    ("2^(3/2) Log[2]^(3/2)", "2*Sqrt[2]*Log[2]^(3/2)"),
    ("Sqrt[Log[2]] Sqrt[1+Sqrt[2]]", "Sqrt[(1 + Sqrt[2])*Log[2]]"),
    ("E^(1/2) Sqrt[Log[2]]", "Sqrt[E*Log[2]]"),
    ("Sqrt[2] Sqrt[Erf[1]]", "Sqrt[2*Erf[1]]"),
    ("Sqrt[2/Log[2]] Sqrt[3]", "Sqrt[6/Log[2]]"),
    ("Sqrt[ArcTan[2]] Sqrt[5] y", "y*Sqrt[5*ArcTan[2]]"),
    ("Sqrt[(2 Log[2])/3]", "Sqrt[(2*Log[2])/3]"),
    ("Sqrt[8 Log[2]]", "2*Sqrt[2*Log[2]]"),
    ("(16 Log[2])^(1/3)", "2*(2*Log[2])^(1/3)"),
    ("Sqrt[Log[4]] Sqrt[2]", "Sqrt[2*Log[4]]"),
    (
      "Integrate[2^(-x^2),{x,-Infinity,Infinity}]",
      "Sqrt[Pi/Log[2]]",
    ),
    ("Limit[Sqrt[2] Sqrt[Log[x]],x->3]", "Sqrt[2*Log[3]]"),
    ("N[Sqrt[2] Sqrt[Log[2]]]", "1.1774100225154747"),
    ("1/Sqrt[2/Pi]", "Sqrt[Pi/2]"),
    ("1/Sqrt[Pi/2]", "Sqrt[2/Pi]"),
    ("1/Sqrt[Pi/E]", "Sqrt[E/Pi]"),
    ("1/Sqrt[2 Pi]", "1/Sqrt[2*Pi]"),
    ("(2/Pi)^(-1/3)", "(Pi/2)^(1/3)"),
    ("(2/Pi)^(-3/2)", "Pi^(3/2)/(2*Sqrt[2])"),
    ("(Pi/2)^(-1/3)", "(2/Pi)^(1/3)"),
    ("x/Sqrt[2/Pi]", "Sqrt[Pi/2]*x"),
    ("3/Sqrt[2/Pi]", "3*Sqrt[Pi/2]"),
    ("2/Sqrt[2/Pi]", "Sqrt[2*Pi]"),
    ("Pi/Sqrt[2 Pi]", "Sqrt[Pi/2]"),
    ("2 Pi/Sqrt[2 Pi]", "Sqrt[2*Pi]"),
    ("Pi Sqrt[2/Pi]", "Sqrt[2*Pi]"),
    ("Pi Sqrt[2 Pi]", "Sqrt[2]*Pi^(3/2)"),
    ("Pi/Sqrt[Pi]", "Sqrt[Pi]"),
    ("x Pi/Sqrt[2 Pi]", "Sqrt[Pi/2]*x"),
    ("Pi^2/Sqrt[2 Pi]", "Pi^(3/2)/Sqrt[2]"),
    ("Pi (2 Pi)^(1/3)", "2^(1/3)*Pi^(4/3)"),
    ("Pi/(2 Pi)^(1/3)", "Pi^(2/3)/2^(1/3)"),
    ("E/Sqrt[2 E Pi]", "Sqrt[E/(2*Pi)]"),
    ("Pi E/Sqrt[2 E Pi]", "Sqrt[(E*Pi)/2]"),
    ("(1/Pi)^(1/3)", "Pi^(-1/3)"),
  ]);
}

#[test]
fn radicals_of_numeric_values_2() {
  check(&[
    ("Sqrt[2] Sqrt[1/Pi]", "Sqrt[2/Pi]"),
    ("(1/(2 Pi))^(1/3)", "(2*Pi)^(-1/3)"),
    ("Sqrt[E/Pi]/Sqrt[Pi]", "Sqrt[E]/Pi"),
    ("Sqrt[2 Pi] Sqrt[Pi/3]", "Sqrt[2/3]*Pi"),
    ("Sqrt[Log[2]] Sqrt[Pi/Log[2]]", "Sqrt[Pi]"),
    ("Log[2] Sqrt[Pi/Log[2]]", "Sqrt[Pi*Log[2]]"),
    ("Log[2]^2/Sqrt[2 Log[2]]", "Log[2]^2/Sqrt[2*Log[2]]"),
    ("Sqrt[Pi/Log[2]]/2", "Sqrt[Pi/Log[2]]/2"),
    ("Sqrt[Pi/Log[2]]/Log[2]", "Sqrt[Pi/Log[2]]/Log[2]"),
    ("1/(Log[2] Sqrt[2 Log[2]])", "1/(Sqrt[2]*Log[2]^(3/2))"),
    ("1/(Pi Sqrt[2 Pi])", "1/(Sqrt[2]*Pi^(3/2))"),
    ("Sqrt[2/Pi]/Pi", "Sqrt[2]/Pi^(3/2)"),
    ("Sqrt[Cos[2]] Sqrt[Cos[3]]", "Sqrt[Cos[2]]*Sqrt[Cos[3]]"),
    ("Sqrt[Sqrt[2] Log[2]]", "2^(1/4)*Sqrt[Log[2]]"),
    ("Sqrt[Sqrt[2] Log[2]] x", "2^(1/4)*x*Sqrt[Log[2]]"),
    ("2^(1/4) Sqrt[Log[2]]", "2^(1/4)*Sqrt[Log[2]]"),
    ("Sqrt[1+Log[2]] Sqrt[2]", "Sqrt[2*(1 + Log[2])]"),
    ("Sqrt[2 Log[2]]+Sqrt[8 Log[2]]", "3*Sqrt[2*Log[2]]"),
    ("Sqrt[2 Log[2]] + Sqrt[2] Sqrt[Log[2]]", "2*Sqrt[2*Log[2]]"),
    (
      "Expand[(Sqrt[2 Log[2]]+1)^2]",
      "1 + 2*Log[2] + 2*Sqrt[2*Log[2]]",
    ),
    ("Simplify[Sqrt[2 Log[2]]/Sqrt[Log[2]]]", "Sqrt[2]"),
    ("D[Sqrt[2 Log[x]],x]", "1/(Sqrt[2]*x*Sqrt[Log[x]])"),
    ("D[Sqrt[2 Log[x]],x]/.x->2", "1/(2*Sqrt[2*Log[2]])"),
    ("E^(-Sqrt[2 Log[2]])", "E^(-Sqrt[2*Log[2]])"),
    (
      "Table[Sqrt[2 Log[n]],{n,2,4}]",
      "{Sqrt[2*Log[2]], Sqrt[2*Log[3]], Sqrt[2*Log[4]]}",
    ),
    (
      "Quantile[LogNormalDistribution[0,1],3/4]",
      "E^(Sqrt[2]*InverseErfc[1/2])",
    ),
    ("Median[RayleighDistribution[s]]", "s*Sqrt[Log[4]]"),
    ("Median[RayleighDistribution[1]]", "Sqrt[Log[4]]"),
    ("Median[WeibullDistribution[2,b]]", "b*Sqrt[Log[2]]"),
    ("Mean[WeibullDistribution[3,2]]", "2*Gamma[4/3]"),
    (
      "StandardDeviation[WeibullDistribution[2,1]]",
      "Sqrt[1 - Pi/4]",
    ),
    ("2 Sqrt[2/Log[2]]", "2*Sqrt[2/Log[2]]"),
    ("y Sqrt[2/Log[2]]", "y*Sqrt[2/Log[2]]"),
    ("y Sqrt[2/Pi]", "Sqrt[2/Pi]*y"),
    ("y Sqrt[3/Log[2]]", "y*Sqrt[3/Log[2]]"),
    ("y (2/Log[2])^(1/3)", "y*(2/Log[2])^(1/3)"),
    ("y Sqrt[2 Log[2]]", "y*Sqrt[2*Log[2]]"),
    ("y Sqrt[Log[2]/2]", "y*Sqrt[Log[2]/2]"),
    ("y Sqrt[Log[3]/Log[2]]", "y*Sqrt[Log[3]/Log[2]]"),
    ("3 y Sqrt[2/Log[2]]", "3*y*Sqrt[2/Log[2]]"),
    ("Pi Sqrt[2/Log[2]]", "Pi*Sqrt[2/Log[2]]"),
    ("Sqrt[2] Sqrt[1/Log[2]]", "Sqrt[2/Log[2]]"),
    ("Sqrt[2/Log[2]]^2", "2/Log[2]"),
    ("Sqrt[2/Log[2]] Sqrt[Log[2]]", "Sqrt[2]"),
    ("Sqrt[2/Log[2]] Sqrt[2]", "2/Sqrt[Log[2]]"),
    ("y Sqrt[2/E]", "Sqrt[2/E]*y"),
    ("y Sqrt[2/(1+Sqrt[2])]", "Sqrt[2/(1 + Sqrt[2])]*y"),
    ("y Sqrt[2/Sin[1]]", "y*Sqrt[2*Csc[1]]"),
    ("y/Sqrt[2/Log[2]]", "y*Sqrt[Log[2]/2]"),
    ("y Sqrt[1/(2 Log[2])]", "y/Sqrt[2*Log[2]]"),
    ("y Sqrt[5 Pi/Log[2]]", "y*Sqrt[(5*Pi)/Log[2]]"),
    ("Sqrt[2/Log[2]]/3", "Sqrt[2/Log[2]]/3"),
    ("Sqrt[2/Log[2]] Sqrt[3/Log[5]]", "Sqrt[6/(Log[2]*Log[5])]"),
    (
      "Solve[E^(x^2)==5,x,Reals]",
      "{{x -> -Sqrt[Log[5]]}, {x -> Sqrt[Log[5]]}}",
    ),
    ("Solve[2^x==5,x,Reals]", "{{x -> Log[5]/Log[2]}}"),
    (
      "Solve[Log[x]^2==2,x]",
      "{{x -> E^(-Sqrt[2])}, {x -> E^Sqrt[2]}}",
    ),
    (
      "Integrate[E^(-x^2 Log[3]),{x,0,Infinity}]",
      "Sqrt[Pi/Log[3]]/2",
    ),
    ("Integrate[3^(-x^2),{x,0,Infinity}]", "Sqrt[Pi/Log[3]]/2"),
    ("Integrate[Sqrt[Log[2]] x,x]", "(x^2*Sqrt[Log[2]])/2"),
    (
      "Integrate[1/(x^2+Log[2]),{x,0,Infinity}]",
      "Pi/(2*Sqrt[Log[2]])",
    ),
    (
      "Integrate[E^(-x^2/Log[2]),{x,-Infinity,Infinity}]",
      "Sqrt[Pi*Log[2]]",
    ),
    (
      "Series[Sqrt[Log[2]+x],{x,0,2}]",
      "SeriesData[x, 0, {Sqrt[Log[2]], 1/(2*Sqrt[Log[2]]), -1/8*1/Log[2]^(3/2)}, 0, 3, 1]",
    ),
    ("Simplify[Sqrt[Log[8]]]", "Sqrt[Log[8]]"),
    ("Simplify[Sqrt[Log[4]]/Sqrt[Log[2]]]", "Sqrt[Log[4]/Log[2]]"),
    ("Sqrt[Log[4]]/Sqrt[Log[2]]", "Sqrt[Log[4]/Log[2]]"),
    ("Sqrt[Log[2]] (1+Sqrt[2])", "(1 + Sqrt[2])*Sqrt[Log[2]]"),
    (
      "Expand[Sqrt[Log[2]] (1+Sqrt[2])]",
      "Sqrt[Log[2]] + Sqrt[2*Log[2]]",
    ),
    (
      "Expand[(Sqrt[Log[2]]+Sqrt[3])^2]",
      "3 + Log[2] + 2*Sqrt[3*Log[2]]",
    ),
    ("Expand[(Sqrt[Pi]+Sqrt[2])^2]", "2 + Pi + 2*Sqrt[2*Pi]"),
    (
      "Expand[(Sqrt[Pi]+Sqrt[2 Pi])^3]",
      "7*Pi^(3/2) + 5*Sqrt[2]*Pi^(3/2)",
    ),
    (
      "Together[1/Sqrt[Log[2]]+1/Sqrt[2]]",
      "(2 + Sqrt[2*Log[2]])/(2*Sqrt[Log[2]])",
    ),
    ("Norm[{Sqrt[Log[2]],1}]", "Sqrt[1 + Log[2]]"),
    (
      "Normalize[{Log[2],1}]",
      "{Log[2]/Sqrt[1 + Log[2]^2], 1/Sqrt[1 + Log[2]^2]}",
    ),
    ("Sqrt[Pi] Gamma[1/3]", "Sqrt[Pi]*Gamma[1/3]"),
    ("Sqrt[Pi] Sqrt[Gamma[1/3]]", "Sqrt[Pi*Gamma[1/3]]"),
    ("Gamma[1/3]/Sqrt[Pi]", "Gamma[1/3]/Sqrt[Pi]"),
    ("Gamma[1/4]^2/Sqrt[2 Pi]", "Gamma[1/4]^2/Sqrt[2*Pi]"),
    ("Gamma[1/4]^2/(4 Sqrt[Pi])", "Gamma[1/4]^2/(4*Sqrt[Pi])"),
    ("Gamma[1/4]^2/(4 Sqrt[2 Pi])", "Gamma[1/4]^2/(4*Sqrt[2*Pi])"),
    ("Sqrt[2 Pi] Gamma[3/4]", "Sqrt[2*Pi]*Gamma[3/4]"),
  ]);
}

#[test]
fn radicals_of_numeric_values_3() {
  check(&[
    ("EllipticK[1/2]", "EllipticK[1/2]"),
    ("Integrate[E^(-x^4),{x,0,Infinity}]", "Gamma[5/4]"),
    ("Pi^(1/3) 2^(1/3) x", "(2*Pi)^(1/3)*x"),
    ("Pi^(1/3) Sqrt[2 Pi]", "Sqrt[2]*Pi^(5/6)"),
    ("Sqrt[Pi] (2 Pi)^(1/3)", "2^(1/3)*Pi^(5/6)"),
    ("Sqrt[Pi/2] Pi^(1/4)", "Pi^(3/4)/Sqrt[2]"),
    ("E^(1/2) Sqrt[2 Pi]", "Sqrt[2*E*Pi]"),
    ("E^(1/2) Sqrt[2 E]", "Sqrt[2]*E"),
    ("E^2 Sqrt[2 E]", "Sqrt[2]*E^(5/2)"),
    ("E^x Sqrt[2 E]", "Sqrt[2]*E^(1/2 + x)"),
    ("E^(x+1/2) Sqrt[2 Pi]", "E^(1/2 + x)*Sqrt[2*Pi]"),
    ("Sqrt[2 Pi] Pi^x", "Sqrt[2]*Pi^(1/2 + x)"),
    ("Sqrt[Degree] Pi", "Sqrt[Degree]*Pi"),
    ("Sqrt[GoldenRatio] Sqrt[2]", "Sqrt[2*GoldenRatio]"),
    (
      "Sqrt[2 GoldenRatio] GoldenRatio",
      "Sqrt[2]*GoldenRatio^(3/2)",
    ),
    ("Sqrt[2 Pi] (1+Pi)", "Sqrt[2*Pi]*(1 + Pi)"),
    ("Expand[Sqrt[2 Pi] (1+Pi)]", "Sqrt[2]*Pi^(3/2) + Sqrt[2*Pi]"),
    (
      "Expand[Sqrt[2 Pi] (x+Pi)^2]",
      "Sqrt[2]*Pi^(5/2) + 2*Sqrt[2]*Pi^(3/2)*x + Sqrt[2*Pi]*x^2",
    ),
    ("{Sqrt[Pi],Pi} Sqrt[2 Pi]", "{Sqrt[2]*Pi, Sqrt[2]*Pi^(3/2)}"),
    ("2^(1/2) Log[2]^(1/3)", "Sqrt[2]*Log[2]^(1/3)"),
    ("Sqrt[Log[2]] Log[2]^(1/3)", "Log[2]^(5/6)"),
    ("Sqrt[2 Log[2]] Log[2]^(1/3)", "Log[2]^(1/3)*Sqrt[2*Log[2]]"),
    ("Sqrt[Log[2]]^3 Sqrt[2]", "Sqrt[2]*Log[2]^(3/2)"),
    ("Sqrt[Log[2] x] Sqrt[2]", "Sqrt[x]*Sqrt[2*Log[2]]"),
    ("Sqrt[Abs[x]] Sqrt[2]", "Sqrt[2]*Sqrt[Abs[x]]"),
    ("Sqrt[Sinh[1]] Sqrt[Cosh[1]]", "Sqrt[Cosh[1]*Sinh[1]]"),
    ("Sqrt[Tan[1]] Sqrt[Cot[1]]", "1"),
    ("Sqrt[Sin[1]] Sqrt[Cos[1]]", "Sqrt[Cos[1]*Sin[1]]"),
    ("Sqrt[Cos[1]]/Sqrt[Sin[1]]", "Sqrt[Cot[1]]"),
    ("Sqrt[Sin[1]]/Sqrt[Cos[1]] x", "x*Sqrt[Tan[1]]"),
    ("1/Sqrt[Cos[1]] Cos[1]", "Sqrt[Cos[1]]"),
    ("Sin[1]/Sqrt[2 Cos[1]]", "Sin[1]/Sqrt[2*Cos[1]]"),
    (
      "Median[ChiDistribution[3]]",
      "Sqrt[2*InverseGammaRegularized[3/2, 0, 1/2]]",
    ),
    ("FourierSinTransform[Cos[t]/t,t,1]", "Sqrt[Pi/2]/2"),
    ("FourierSinTransform[Cos[t]/t,t,2]", "Sqrt[Pi/2]"),
    ("FourierSinTransform[Cos[t]/t,t,3]", "Sqrt[Pi/2]"),
    (
      "StruveH[1/2,z]",
      "Sqrt[2/Pi]/Sqrt[z] - (Sqrt[2/Pi]*Cos[z])/Sqrt[z]",
    ),
    (
      "StruveL[1/2,z]",
      "-(Sqrt[2/Pi]/Sqrt[z]) + (Sqrt[2/Pi]*Cosh[z])/Sqrt[z]",
    ),
    (
      "StruveH[3/2,z]",
      "(Sqrt[2*Pi]/z^(3/2) + Sqrt[Pi/2]*Sqrt[z])/Pi + (Sqrt[2/Pi]*(-(Cos[z]/z) - Sin[z]))/Sqrt[z]",
    ),
    (
      "StruveL[3/2,z]",
      "-((-(Sqrt[2*Pi]/z^(3/2)) + Sqrt[Pi/2]*Sqrt[z])/Pi) + ((-2*Cosh[z])/z + 2*Sinh[z])/(Sqrt[2*Pi]*Sqrt[z])",
    ),
    ("StruveH[-1/2,z]", "(Sqrt[2/Pi]*Sin[z])/Sqrt[z]"),
    ("Norm[{-2 Sin[Pi/24],0}]", "2*Sin[Pi/24]"),
    ("Sqrt[2 Pi^2]", "Sqrt[2]*Pi"),
    ("Sqrt[8 Pi^2]", "2*Sqrt[2]*Pi"),
    ("Sqrt[2 Log[2]^2]", "Sqrt[2]*Log[2]"),
    ("Sqrt[8 Log[2]^2]", "2*Sqrt[2]*Log[2]"),
    ("Sqrt[2 Log[2]^3]", "Sqrt[2]*Log[2]^(3/2)"),
    ("Sqrt[Log[2]^3]", "Log[2]^(3/2)"),
    ("Sqrt[Log[2]^2/3]", "Log[2]/Sqrt[3]"),
    ("Sqrt[4 Log[2]^2]", "2*Log[2]"),
    ("Sqrt[4 Log[2]^2 Log[3]]", "2*Log[2]*Sqrt[Log[3]]"),
    ("Sqrt[2/Log[2]^2]", "Sqrt[2]/Log[2]"),
    ("Sqrt[2 Pi^3]", "Sqrt[2]*Pi^(3/2)"),
    ("Sqrt[Pi Log[2]^2]", "Sqrt[Pi]*Log[2]"),
    ("(8 Log[2]^3)^(1/3)", "2*Log[2]"),
    ("(2 Log[2]^3)^(1/3)", "2^(1/3)*Log[2]"),
    ("Norm[{Log[2],Log[2]}]", "Sqrt[2]*Log[2]"),
    ("Norm[{Pi,Pi}]", "Sqrt[2]*Pi"),
    ("Sqrt[2 Sin[Pi/24]^2]", "Sqrt[2]*Sin[Pi/24]"),
    ("Solve[2^(x^2)==16,x,Reals]", "{{x -> -2}, {x -> 2}}"),
    (
      "Solve[2^(x^2)==32,x,Reals]",
      "{{x -> -Sqrt[5]}, {x -> Sqrt[5]}}",
    ),
    (
      "Solve[4^(x^2)==8,x,Reals]",
      "{{x -> -Sqrt[3/2]}, {x -> Sqrt[3/2]}}",
    ),
    ("Sqrt[Log[16]/Log[2]]", "Sqrt[Log[16]/Log[2]]"),
  ]);
}

#[test]
fn constant_bases_and_irrational_roots() {
  check(&[
    ("Integrate[1/(x^2+Pi),x]", "ArcTan[x/Sqrt[Pi]]/Sqrt[Pi]"),
    ("Integrate[1/(x^2+Sqrt[2]),x]", "ArcTan[x/2^(1/4)]/2^(1/4)"),
    (
      "Integrate[1/(x^2-Log[2]),x]",
      "-(ArcTanh[x/Sqrt[Log[2]]]/Sqrt[Log[2]])",
    ),
    (
      "Integrate[1/(3 x^2+Log[2]),x]",
      "ArcTan[x*Sqrt[3/Log[2]]]/Sqrt[3*Log[2]]",
    ),
    ("Integrate[x/(x^2+Log[2]),x]", "Log[x^2 + Log[2]]/2"),
    ("Integrate[1/(x+Log[2]),x]", "Log[x + Log[2]]"),
    ("Integrate[1/(x+Log[2])^2,x]", "-(x + Log[2])^(-1)"),
    ("Integrate[Log[2]/(x^2+1),x]", "ArcTan[x]*Log[2]"),
    ("Integrate[x^Log[2],x]", "x^(1 + Log[2])/(1 + Log[2])"),
    ("Integrate[Log[2]^x,x]", "Log[2]^x/Log[Log[2]]"),
    ("Integrate[Sin[Log[2] x],x]", "-(Cos[x*Log[2]]/Log[2])"),
    (
      "Integrate[E^(x Log[2]) x,x]",
      "(2^x*(-1 + x*Log[2]))/Log[2]^2",
    ),
    ("Integrate[2^x x,x]", "(2^x*(-1 + x*Log[2]))/Log[2]^2"),
    (
      "Integrate[2^x Sin[x],x]",
      "(2^x*(-Cos[x] + Log[2]*Sin[x]))/(1 + Log[2]^2)",
    ),
    (
      "Integrate[2^(-x^2),x]",
      "(Erf[x*Sqrt[Log[2]]]*Sqrt[Pi/Log[2]])/2",
    ),
    ("Integrate[x 2^(-x^2),x]", "-(2^(-1 - x^2)/Log[2])"),
    (
      "Integrate[a^(-x^2),x]",
      "(Sqrt[Pi]*Erf[x*Sqrt[Log[a]]])/(2*Sqrt[Log[a]])",
    ),
    (
      "Integrate[E^(-x^2 Log[2]),x]",
      "(Erf[x*Sqrt[Log[2]]]*Sqrt[Pi/Log[2]])/2",
    ),
    ("Integrate[E^(-x^2/Pi),x]", "(Pi*Erf[x/Sqrt[Pi]])/2"),
    (
      "Integrate[1/Sqrt[Log[2]-x^2],x]",
      "-ArcTan[(x*Sqrt[-x^2 + Log[2]])/(x^2 - Log[2])]",
    ),
    (
      "Integrate[1/Sqrt[x^2+Log[2]],x]",
      "Log[x + Sqrt[x^2 + Log[2]]]",
    ),
    ("Integrate[Sqrt[x+Log[2]],x]", "(2*(x + Log[2])^(3/2))/3"),
    (
      "Integrate[1/(x^2+Gamma[1/3]),x]",
      "ArcTan[x/Sqrt[Gamma[1/3]]]/Sqrt[Gamma[1/3]]",
    ),
    (
      "Integrate[(x+Sin[1])/(x^2+Cos[1]),x]",
      "Log[x^2 + Cos[1]]/2 + (ArcTan[x/Sqrt[Cos[1]]]*Sin[1])/Sqrt[Cos[1]]",
    ),
    (
      "Integrate[Cos[Sin[1] x]^2,x]",
      "x/2 + (Csc[1]*Sin[2*x*Sin[1]])/4",
    ),
    ("Integrate[1/(1+2^x),x]", "x - Log[1 + 2^x]/Log[2]"),
    ("Integrate[2^x/(1+2^x),x]", "Log[1 + 2^x]/Log[2]"),
    ("Integrate[2^x/(1+4^x),x]", "ArcTan[2^x]/Log[2]"),
    ("Integrate[Log[2 x]/Log[2],x]", "(-x + x*Log[2*x])/Log[2]"),
    ("Integrate[Log2[x],x]", "(x*(-1 + Log[x]))/Log[2]"),
    ("Integrate[Log10[x],x]", "(x*(-1 + Log[x]))/Log[10]"),
    ("Integrate[Log[3,x],x]", "(x*(-1 + Log[x]))/Log[3]"),
    ("Integrate[E^(I x Log[2]),x]", "((-I)*2^(I*x))/Log[2]"),
    ("Integrate[2^x 3^x,x]", "6^x/Log[6]"),
    ("Integrate[2^x/3^x,x]", "-((2/3)^x/Log[3/2])"),
    ("Integrate[2^x E^x,x]", "(2*E)^x/Log[2*E]"),
    ("Integrate[2^x,{x,0,1}]", "Log[2]^(-1)"),
    ("Integrate[2^(-x),{x,0,Infinity}]", "Log[2]^(-1)"),
    ("Integrate[x 2^(-x),{x,0,Infinity}]", "Log[2]^(-2)"),
    ("Integrate[x^2 2^(-x),{x,0,Infinity}]", "2/Log[2]^3"),
    (
      "Integrate[2^(-x) Sin[x],{x,0,Infinity}]",
      "(1 + Log[2]^2)^(-1)",
    ),
    (
      "Integrate[x^2 2^(-x^2),{x,0,Infinity}]",
      "Sqrt[Pi]/(4*Log[2]^(3/2))",
    ),
    (
      "Integrate[1/(x^2+Log[2]),{x,0,1}]",
      "ArcTan[1/Sqrt[Log[2]]]/Sqrt[Log[2]]",
    ),
    (
      "Integrate[1/(x^2+Log[2]),{x,-Infinity,Infinity}]",
      "Pi/Sqrt[Log[2]]",
    ),
    ("D[2^(x^2),x]", "2^(1 + x^2)*x*Log[2]"),
    ("D[x^Log[2],x]", "x^(-1 + Log[2])*Log[2]"),
    (
      "Series[2^x,{x,0,3}]",
      "SeriesData[x, 0, {1, Log[2], Log[2]^2/2, Log[2]^3/6}, 0, 4, 1]",
    ),
    (
      "Series[2^(-x^2),{x,0,4}]",
      "SeriesData[x, 0, {1, 0, -Log[2], 0, Log[2]^2/2}, 0, 5, 1]",
    ),
    ("Limit[(2^x-1)/x,x->0]", "Log[2]"),
    ("Limit[(2^x-3^x)/x,x->0]", "Log[2] - Log[3]"),
    ("DSolve[y'[x]==Log[2] y[x],y[x],x]", "{{y[x] -> 2^x*C[1]}}"),
    (
      "DSolve[y''[x]+Log[2] y[x]==0,y[x],x]",
      "{{y[x] -> C[1]*Cos[x*Sqrt[Log[2]]] + C[2]*Sin[x*Sqrt[Log[2]]]}}",
    ),
    ("DSolve[y'[x]==2^x,y[x],x]", "{{y[x] -> C[1] + 2^x/Log[2]}}"),
    (
      "DSolve[y''[x]+Pi y[x]==0,y[x],x]",
      "{{y[x] -> C[1]*Cos[Sqrt[Pi]*x] + C[2]*Sin[Sqrt[Pi]*x]}}",
    ),
    (
      "DSolve[y''[x]-Pi y[x]==0,y[x],x]",
      "{{y[x] -> E^(Sqrt[Pi]*x)*C[1] + C[2]/E^(Sqrt[Pi]*x)}}",
    ),
    (
      "DSolve[y''[x]+Sqrt[2] y[x]==0,y[x],x]",
      "{{y[x] -> C[1]*Cos[2^(1/4)*x] + C[2]*Sin[2^(1/4)*x]}}",
    ),
    (
      "DSolve[y''[x]+3 y'[x]+Log[2] y[x]==0,y[x],x]",
      "{{y[x] -> E^(x*(-3/2 - Sqrt[9 - 4*Log[2]]/2))*C[1] + E^(x*(-3/2 + Sqrt[9 - 4*Log[2]]/2))*C[2]}}",
    ),
    (
      "DSolve[y''[x]+y'[x]+Pi y[x]==0,y[x],x]",
      "{{y[x] -> (C[2]*Cos[(Sqrt[-1 + 4*Pi]*x)/2])/E^(x/2) + (C[1]*Sin[(Sqrt[-1 + 4*Pi]*x)/2])/E^(x/2)}}",
    ),
    (
      "DSolve[y''[x]+Pi y'[x]==0,y[x],x]",
      "{{y[x] -> -(C[1]/(E^(Pi*x)*Pi)) + C[2]}}",
    ),
    (
      "DSolve[y''[x]+Pi y'[x]+y[x]==0,y[x],x]",
      "{{y[x] -> E^((-1/2*Pi - Sqrt[-4 + Pi^2]/2)*x)*C[1] + E^((-1/2*Pi + Sqrt[-4 + Pi^2]/2)*x)*C[2]}}",
    ),
    (
      "DSolve[y''[x]+2 Pi y'[x]+Pi^2 y[x]==0,y[x],x]",
      "{{y[x] -> C[1]/E^(Pi*x) + (x*C[2])/E^(Pi*x)}}",
    ),
    (
      "DSolve[y''[x]+Pi^2 y[x]==0,y[x],x]",
      "{{y[x] -> C[1]*Cos[Pi*x] + C[2]*Sin[Pi*x]}}",
    ),
    (
      "DSolve[y''[x]+Pi^2 y[x]==1,y[x],x]",
      "{{y[x] -> Pi^(-2) + C[1]*Cos[Pi*x] + C[2]*Sin[Pi*x]}}",
    ),
    (
      "DSolve[y''[x]+Pi y[x]==x,y[x],x]",
      "{{y[x] -> x/Pi + C[1]*Cos[Sqrt[Pi]*x] + C[2]*Sin[Sqrt[Pi]*x]}}",
    ),
    (
      "DSolve[{y''[x]+Pi^2 y[x]==0,y[0]==1,y'[0]==0},y[x],x]",
      "{{y[x] -> Cos[Pi*x]}}",
    ),
    (
      "DSolve[{y''[x]+Pi y[x]==0,y[0]==0,y'[0]==1},y[x],x]",
      "{{y[x] -> Sin[Sqrt[Pi]*x]/Sqrt[Pi]}}",
    ),
    (
      "DSolve[y''[x]+7 y[x]/13==0,y[x],x]",
      "{{y[x] -> C[1]*Cos[Sqrt[7/13]*x] + C[2]*Sin[Sqrt[7/13]*x]}}",
    ),
    (
      "DSolve[y''[x]+y[x]/17==0,y[x],x]",
      "{{y[x] -> C[1]*Cos[x/Sqrt[17]] + C[2]*Sin[x/Sqrt[17]]}}",
    ),
    (
      "DSolve[y''[x]+y'[x]/17+y[x]==0,y[x],x]",
      "{{y[x] -> (C[2]*Cos[(Sqrt[1155]*x)/34])/E^(x/34) + (C[1]*Sin[(Sqrt[1155]*x)/34])/E^(x/34)}}",
    ),
    (
      "DSolve[17 y''[x]+5 y'[x]+y[x]==0,y[x],x]",
      "{{y[x] -> (C[2]*Cos[(Sqrt[43]*x)/34])/E^((5*x)/34) + (C[1]*Sin[(Sqrt[43]*x)/34])/E^((5*x)/34)}}",
    ),
    (
      "DSolve[y''[x]+100001 y[x]==0,y[x],x]",
      "{{y[x] -> C[1]*Cos[Sqrt[100001]*x] + C[2]*Sin[Sqrt[100001]*x]}}",
    ),
    (
      "DSolve[y''[x]+3 y'[x]+y[x]==0,y[x],x]",
      "{{y[x] -> E^((-3/2 - Sqrt[5]/2)*x)*C[1] + E^((-3/2 + Sqrt[5]/2)*x)*C[2]}}",
    ),
    (
      "DSolve[y''[x]+y'[x]-y[x]==0,y[x],x]",
      "{{y[x] -> E^((-1/2 - Sqrt[5]/2)*x)*C[1] + E^((-1/2 + Sqrt[5]/2)*x)*C[2]}}",
    ),
    (
      "DSolve[y''[x]+5 y'[x]+3 y[x]==0,y[x],x]",
      "{{y[x] -> E^((-5/2 - Sqrt[13]/2)*x)*C[1] + E^((-5/2 + Sqrt[13]/2)*x)*C[2]}}",
    ),
    (
      "DSolve[3 y''[x]+7 y'[x]+y[x]==0,y[x],x]",
      "{{y[x] -> E^((-7/6 - Sqrt[37]/6)*x)*C[1] + E^((-7/6 + Sqrt[37]/6)*x)*C[2]}}",
    ),
    (
      "DSolve[y''[x]+y'[x]+y[x]==0,y[x],x]",
      "{{y[x] -> (C[2]*Cos[(Sqrt[3]*x)/2])/E^(x/2) + (C[1]*Sin[(Sqrt[3]*x)/2])/E^(x/2)}}",
    ),
    (
      "DSolve[y''[x]+3 y'[x]+17 y[x]==0,y[x],x]",
      "{{y[x] -> (C[2]*Cos[(Sqrt[59]*x)/2])/E^((3*x)/2) + (C[1]*Sin[(Sqrt[59]*x)/2])/E^((3*x)/2)}}",
    ),
    ("DSolve[y'[x]==Pi y[x],y[x],x]", "{{y[x] -> E^(Pi*x)*C[1]}}"),
    (
      "DSolve[y'[x]+Sqrt[2] y[x]==1,y[x],x]",
      "{{y[x] -> 1/Sqrt[2] + C[1]/E^(Sqrt[2]*x)}}",
    ),
    (
      "DSolve[y''[x]+E y[x]==0,y[x],x]",
      "{{y[x] -> C[1]*Cos[Sqrt[E]*x] + C[2]*Sin[Sqrt[E]*x]}}",
    ),
  ]);
}

#[test]
fn constant_bases_and_irrational_roots_2() {
  check(&[
    (
      "DSolve[y''[x]-Log[2] y[x]==0,y[x],x]",
      "{{y[x] -> E^(x*Sqrt[Log[2]])*C[1] + C[2]/E^(x*Sqrt[Log[2]])}}",
    ),
    (
      "Integrate[E^(-2 k x^2),x]",
      "(Sqrt[Pi/2]*Erf[Sqrt[2]*Sqrt[k]*x])/(2*Sqrt[k])",
    ),
    (
      "Integrate[E^(-k x^2/2),x]",
      "(Sqrt[Pi/2]*Erf[(Sqrt[k]*x)/Sqrt[2]])/Sqrt[k]",
    ),
    (
      "Integrate[E^(2 k x^2),x]",
      "(Sqrt[Pi/2]*Erfi[Sqrt[2]*Sqrt[k]*x])/(2*Sqrt[k])",
    ),
    ("Integrate[1/(E^x+E^(-x)),x]", "ArcTan[E^x]"),
    ("Integrate[1/(2^x+2^(-x)),x]", "ArcTan[2^x]/Log[2]"),
    (
      "Integrate[1/(1+2^x)^2,x]",
      "((1 + 2^x)^(-1) + x*Log[2] - Log[1 + 2^x])/Log[2]",
    ),
    ("Integrate[1/(3+2^x),x]", "x/3 - Log[3 + 2^x]/(3*Log[2])"),
    ("Integrate[4^x/(1+2^x),x]", "(2^x - Log[1 + 2^x])/Log[2]"),
    (
      "Integrate[2^x Cos[x],x]",
      "(2^x*(Cos[x]*Log[2] + Sin[x]))/(1 + Log[2]^2)",
    ),
    (
      "Integrate[2^x Cos[3 x],x]",
      "(2^x*(Cos[3*x]*Log[2] + 3*Sin[3*x]))/(9 + Log[2]^2)",
    ),
    (
      "Integrate[a^x Sin[x],x]",
      "(a^x*(-Cos[x] + Log[a]*Sin[x]))/(1 + Log[a]^2)",
    ),
    (
      "Integrate[a^x Cos[b x],x]",
      "(a^x*(Cos[b*x]*Log[a] + b*Sin[b*x]))/(b^2 + Log[a]^2)",
    ),
    ("Integrate[a^x/(1+a^x),x]", "Log[1 + a^x]/Log[a]"),
    (
      "Integrate[2^(x^2),x]",
      "(Erfi[x*Sqrt[Log[2]]]*Sqrt[Pi/Log[2]])/2",
    ),
    (
      "Integrate[a^(x^2),x]",
      "(Sqrt[Pi]*Erfi[x*Sqrt[Log[a]]])/(2*Sqrt[Log[a]])",
    ),
    ("Integrate[(1/2)^x,x]", "-(1/(2^x*Log[2]))"),
    (
      "Integrate[(1/2)^(x^2),x]",
      "(Erf[x*Sqrt[Log[2]]]*Sqrt[Pi/Log[2]])/2",
    ),
    ("Integrate[2^x/x,x]", "ExpIntegralEi[x*Log[2]]"),
    ("Integrate[Sin[2^x],x]", "SinIntegral[2^x]/Log[2]"),
    ("Integrate[2^x Sin[2^x],x]", "-(Cos[2^x]/Log[2])"),
    (
      "Integrate[2^x Log[1+2^x],x]",
      "(-2^x + (1 + 2^x)*Log[1 + 2^x])/Log[2]",
    ),
    (
      "Integrate[Sqrt[1+2^x],x]",
      "(2*Sqrt[1 + 2^x] - 2*ArcTanh[Sqrt[1 + 2^x]])/Log[2]",
    ),
    (
      "Integrate[2^x Sqrt[1+2^x],x]",
      "(2*(1 + 2^x)^(3/2))/(3*Log[2])",
    ),
    ("Integrate[Pi^x,x]", "Pi^x/Log[Pi]"),
    ("Integrate[Pi^x x,x]", "(Pi^x*(-1 + x*Log[Pi]))/Log[Pi]^2"),
    ("Integrate[x 3^x,x]", "(3^x*(-1 + x*Log[3]))/Log[3]^2"),
    ("Erf[x] Sqrt[Pi/Log[2]]", "Erf[x]*Sqrt[Pi/Log[2]]"),
    ("Erf[x] Sqrt[2 Log[2]]", "Erf[x]*Sqrt[2*Log[2]]"),
    ("Erf[x] Sqrt[Log[2]]", "Erf[x]*Sqrt[Log[2]]"),
    ("Erf[x] Sqrt[Log[2]/2]", "Erf[x]*Sqrt[Log[2]/2]"),
    ("Erf[x] Sqrt[Pi/2]", "Sqrt[Pi/2]*Erf[x]"),
    ("Erf[x] Sqrt[2 Pi Log[2]]", "Erf[x]*Sqrt[2*Pi*Log[2]]"),
    ("x Sqrt[2 (1+Log[2])]", "x*Sqrt[2*(1 + Log[2])]"),
    ("x Sqrt[1+Log[2]]", "x*Sqrt[1 + Log[2]]"),
    ("x (1+Log[2])", "x*(1 + Log[2])"),
    ("x Sqrt[Log[2] (1+Log[2])]", "x*Sqrt[Log[2]*(1 + Log[2])]"),
    ("x Sqrt[2 (1+Sqrt[2])]", "Sqrt[2*(1 + Sqrt[2])]*x"),
    ("Sin[x] Sqrt[Pi/Log[2]]", "Sqrt[Pi/Log[2]]*Sin[x]"),
    ("Zeta[x] Sqrt[Pi/Log[2]]", "Sqrt[Pi/Log[2]]*Zeta[x]"),
    ("f[x] Sqrt[2 Log[2]]", "f[x]*Sqrt[2*Log[2]]"),
    ("g[x] Sqrt[Pi Log[2]]", "g[x]*Sqrt[Pi*Log[2]]"),
    ("a Sqrt[Pi/Log[2]]", "a*Sqrt[Pi/Log[2]]"),
    ("(1+x) Sqrt[2 Log[2]]", "(1 + x)*Sqrt[2*Log[2]]"),
    ("E^x Sqrt[2 Log[2]]", "E^x*Sqrt[2*Log[2]]"),
    ("x^2 Sqrt[2 Log[2]]", "x^2*Sqrt[2*Log[2]]"),
    ("Sqrt[x] Sqrt[Pi/Log[2]]", "Sqrt[x]*Sqrt[Pi/Log[2]]"),
    ("Sqrt[1+x] Sqrt[Pi/Log[2]]", "Sqrt[1 + x]*Sqrt[Pi/Log[2]]"),
    ("Log[x] Sqrt[Pi/Log[2]]", "Sqrt[Pi/Log[2]]*Log[x]"),
    ("Log[2] Sqrt[Pi/Log[3]]", "Log[2]*Sqrt[Pi/Log[3]]"),
    (
      "Sort[{Erf[x],Sqrt[Pi/Log[2]]}]",
      "{Erf[x], Sqrt[Pi/Log[2]]}",
    ),
    ("Sort[{x,Sqrt[2 (1+Log[2])]}]", "{x, Sqrt[2*(1 + Log[2])]}"),
  ]);
}

#[test]
fn exact_irrational_matrices() {
  check(&[
    (
      "DSolve[y'''[x]+y[x]==0,y[x],x]",
      "{{y[x] -> C[1]/E^x + E^(x/2)*C[3]*Cos[(Sqrt[3]*x)/2] + E^(x/2)*C[2]*Sin[(Sqrt[3]*x)/2]}}",
    ),
    (
      "DSolve[y'''[x]-2 y[x]==0,y[x],x]",
      "{{y[x] -> E^(2^(1/3)*x)*C[3] + (C[1]*Cos[(Sqrt[3]*x)/2^(2/3)])/E^(x/2^(2/3)) + (C[2]*Sin[(Sqrt[3]*x)/2^(2/3)])/E^(x/2^(2/3))}}",
    ),
    (
      "DSolve[y''''[x]+y[x]==0,y[x],x]",
      "{{y[x] -> E^(x/Sqrt[2])*C[1]*Cos[x/Sqrt[2]] + (C[2]*Cos[x/Sqrt[2]])/E^(x/Sqrt[2]) + (C[3]*Sin[x/Sqrt[2]])/E^(x/Sqrt[2]) + E^(x/Sqrt[2])*C[4]*Sin[x/Sqrt[2]]}}",
    ),
    (
      "DSolve[y''''[x]-3 y[x]==0,y[x],x]",
      "{{y[x] -> C[2]/E^(3^(1/4)*x) + E^(3^(1/4)*x)*C[4] + C[1]*Cos[3^(1/4)*x] + C[3]*Sin[3^(1/4)*x]}}",
    ),
    (
      "DSolve[y''[x]+y'[x]-y[x]==x,y[x],x]",
      "{{y[x] -> -1 - x + E^((-1/2 - Sqrt[5]/2)*x)*C[1] + E^((-1/2 + Sqrt[5]/2)*x)*C[2]}}",
    ),
    (
      "DSolve[{y''[x]+y[x]==0,y[0]==1,y'[0]==Pi},y[x],x]",
      "{{y[x] -> Cos[x] + Pi*Sin[x]}}",
    ),
    (
      "DSolve[{y''[x]+y[x]==0,y[0]==1,y[1]==0},y[x],x]",
      "{{y[x] -> Cos[x] - Cot[1]*Sin[x]}}",
    ),
    (
      "DSolve[{y''[x]+2 y[x]==0,y[0]==0,y[Pi]==1},y[x],x]",
      "{{y[x] -> Csc[Sqrt[2]*Pi]*Sin[Sqrt[2]*x]}}",
    ),
    (
      "DSolve[x^2 y''[x]+x y'[x]+3 y[x]==0,y[x],x]",
      "{{y[x] -> C[1]*Cos[Sqrt[3]*Log[x]] + C[2]*Sin[Sqrt[3]*Log[x]]}}",
    ),
    (
      "DSolve[x^2 y''[x]+Pi y[x]==0,y[x],x]",
      "{{y[x] -> Sqrt[x]*C[2]*Cos[(Sqrt[-1 + 4*Pi]*Log[x])/2] + Sqrt[x]*C[1]*Sin[(Sqrt[-1 + 4*Pi]*Log[x])/2]}}",
    ),
    (
      "DSolve[{x'[t]==y[t],y'[t]==-2 x[t]},{x[t],y[t]},t]",
      "{{x[t] -> C[1]*Cos[Sqrt[2]*t] + (C[2]*Sin[Sqrt[2]*t])/Sqrt[2], y[t] -> C[2]*Cos[Sqrt[2]*t] - Sqrt[2]*C[1]*Sin[Sqrt[2]*t]}}",
    ),
    (
      "DSolve[{x'[t]==x[t]+y[t],y'[t]==x[t]},{x[t],y[t]},t]",
      "{{x[t] -> (E^(t/2 - (Sqrt[5]*t)/2)*(5 - Sqrt[5] + 5*E^(Sqrt[5]*t) + Sqrt[5]*E^(Sqrt[5]*t))*C[1])/10 + (E^(t/2 - (Sqrt[5]*t)/2)*(-1 + E^(Sqrt[5]*t))*C[2])/Sqrt[5], y[t] -> (E^(t/2 - (Sqrt[5]*t)/2)*(-1 + E^(Sqrt[5]*t))*C[1])/Sqrt[5] - (E^(t/2 - (Sqrt[5]*t)/2)*(-5 - Sqrt[5] - 5*E^(Sqrt[5]*t) + Sqrt[5]*E^(Sqrt[5]*t))*C[2])/10}}",
    ),
    (
      "RSolve[a[n+2]==a[n+1]+a[n],a[n],n]",
      "{{a[n] -> C[1]*Fibonacci[n] + C[2]*LucasL[n]}}",
    ),
    (
      "RSolve[a[n+2]==3 a[n+1]+a[n],a[n],n]",
      "{{a[n] -> (3/2 - Sqrt[13]/2)^n*C[1] + (3/2 + Sqrt[13]/2)^n*C[2]}}",
    ),
    (
      "RSolve[a[n+1]==Pi a[n],a[n],n]",
      "{{a[n] -> Pi^(-1 + n)*C[1]}}",
    ),
    (
      "RSolve[{a[n+2]==2 a[n+1]+a[n],a[0]==0,a[1]==1},a[n],n]",
      "{{a[n] -> -1/2*((1 - Sqrt[2])^n - (1 + Sqrt[2])^n)/Sqrt[2]}}",
    ),
    (
      "Eigenvalues[{{1,1},{1,0}}]",
      "{(1 + Sqrt[5])/2, (1 - Sqrt[5])/2}",
    ),
    (
      "Eigenvalues[{{Pi,1},{1,0}}]",
      "{(Pi + Sqrt[4 + Pi^2])/2, (Pi - Sqrt[4 + Pi^2])/2}",
    ),
    (
      "Eigenvectors[{{1,2},{3,4}}]",
      "{{(-3 + Sqrt[33])/6, 1}, {(-3 - Sqrt[33])/6, 1}}",
    ),
    (
      "Eigensystem[{{Sqrt[2],1},{1,0}}]",
      "{{(Sqrt[2] + Sqrt[6])/2, (Sqrt[2] - Sqrt[6])/2}, {{(Sqrt[2] + Sqrt[6])/2, 1}, {(Sqrt[2] - Sqrt[6])/2, 1}}}",
    ),
    ("Eigenvalues[{{Log[2],0},{1,E}}]", "{E, Log[2]}"),
    (
      "MatrixExp[{{0,1},{-2,0}}]",
      "{{1/(2*E^(I*Sqrt[2])) + E^(I*Sqrt[2])/2, (I/2)/(Sqrt[2]*E^(I*Sqrt[2])) - ((I/2)*E^(I*Sqrt[2]))/Sqrt[2]}, {(-I)/(Sqrt[2]*E^(I*Sqrt[2])) + (I*E^(I*Sqrt[2]))/Sqrt[2], 1/(2*E^(I*Sqrt[2])) + E^(I*Sqrt[2])/2}}",
    ),
    ("MatrixExp[{{0,Pi},{0,0}}]", "{{1, Pi}, {0, 1}}"),
    (
      "SingularValueList[{{1,2},{3,4}}]",
      "{Sqrt[15 + Sqrt[221]], Sqrt[15 - Sqrt[221]]}",
    ),
    ("Norm[{{1,2},{3,4}}]", "Sqrt[15 + Sqrt[221]]"),
    ("Norm[{Pi,E}]", "Sqrt[E^2 + Pi^2]"),
    (
      "Solve[x^2+Pi x+1==0,x]",
      "{{x -> (-Pi - Sqrt[-4 + Pi^2])/2}, {x -> (-Pi + Sqrt[-4 + Pi^2])/2}}",
    ),
    (
      "Solve[x^2-Log[2]==0,x]",
      "{{x -> -Sqrt[Log[2]]}, {x -> Sqrt[Log[2]]}}",
    ),
    (
      "Solve[Pi x^2==E,x]",
      "{{x -> -Sqrt[E/Pi]}, {x -> Sqrt[E/Pi]}}",
    ),
    (
      "Solve[x^3==Pi,x]",
      "{{x -> -(-Pi)^(1/3)}, {x -> Pi^(1/3)}, {x -> (-1)^(2/3)*Pi^(1/3)}}",
    ),
    (
      "Solve[x^4-10x^2+1==0,x]",
      "{{x -> -Sqrt[5 - 2*Sqrt[6]]}, {x -> Sqrt[5 - 2*Sqrt[6]]}, {x -> -Sqrt[5 + 2*Sqrt[6]]}, {x -> Sqrt[5 + 2*Sqrt[6]]}}",
    ),
    (
      "Solve[x+y==Pi&&x-y==E,{x,y}]",
      "{{x -> (E + Pi)/2, y -> (-E + Pi)/2}}",
    ),
    (
      "Reduce[x^2<Pi,x,Reals]",
      "Inequality[-Sqrt[Pi], Less, x, Less, Sqrt[Pi]]",
    ),
    ("Reduce[x^2-Log[2] x>0,x]", "x < 0 || x > Log[2]"),
    ("Minimize[x^2+Pi x,x]", "{-1/4*Pi^2, {x -> -1/2*Pi}}"),
    (
      "Minimize[x^2-Log[2] x,x]",
      "{-1/4*Log[2]^2, {x -> Log[2]/2}}",
    ),
    ("Maximize[x E^(-x),x]", "{E^(-1), {x -> 1}}"),
    ("Maximize[x Log[1/x],x]", "{E^(-1), {x -> E^(-1)}}"),
    ("Minimize[x Log[x],x]", "{-E^(-1), {x -> E^(-1)}}"),
    ("Limit[(1+Pi/x)^x,x->Infinity]", "E^Pi"),
    (
      "Series[Pi^x,{x,0,2}]",
      "SeriesData[x, 0, {1, Log[Pi], Log[Pi]^2/2}, 0, 3, 1]",
    ),
    ("Residue[1/(z^2+Pi),{z,I Sqrt[Pi]}]", "(-1/2*I)/Sqrt[Pi]"),
    ("Residue[1/(z^2+3),{z,I Sqrt[3]}]", "(-1/2*I)/Sqrt[3]"),
    (
      "Integrate[1/(x^2+Pi x+1),x]",
      "(-2*ArcTanh[(Pi + 2*x)/Sqrt[-4 + Pi^2]])/Sqrt[-4 + Pi^2]",
    ),
    (
      "Integrate[Sqrt[Pi-x^2],x]",
      "(x*Sqrt[Pi - x^2])/2 + (Pi*ArcTan[x/Sqrt[Pi - x^2]])/2",
    ),
    ("Integrate[Sqrt[Pi-x^2],{x,0,Sqrt[Pi]}]", "Pi^2/4"),
    ("Integrate[E^(-Pi x^2),{x,-Infinity,Infinity}]", "1"),
    (
      "Integrate[Cos[Pi x]/(x^2+1),{x,-Infinity,Infinity}]",
      "Pi/E^Pi",
    ),
    ("FindMinimum[x^2-2x,{x,0}]", "{-1., {x -> 1.}}"),
    (
      "ArcLength[{x,Log[x]},{x,1,2}]",
      "-Sqrt[2] + Sqrt[5] + ArcTanh[Sqrt[2]] - ArcTanh[Sqrt[5]]",
    ),
    ("ArcLength[Line[{{0,0},{Pi,1}}]]", "Sqrt[1 + Pi^2]"),
    ("Area[Triangle[{{0,0},{Pi,0},{0,E}}]]", "(E*Pi)/2"),
    (
      "Circumsphere[{{0,0},{1,0},{0,Pi}}]",
      "Sphere[{1/2, Pi/2}, Sqrt[1/4 + Pi^2/4]]",
    ),
    ("RegionCentroid[Disk[{Pi,E},2]]", "{Pi, E}"),
    (
      "Inverse[{{Pi,1},{1,2}}]",
      "{{2/(-1 + 2*Pi), -(-1 + 2*Pi)^(-1)}, {-(-1 + 2*Pi)^(-1), Pi/(-1 + 2*Pi)}}",
    ),
    ("Det[{{Pi,E},{1,2}}]", "-E + 2*Pi"),
    (
      "Orthogonalize[{{1,1},{Pi,0}}]",
      "{{1/Sqrt[2], 1/Sqrt[2]}, {1/Sqrt[2], -(1/Sqrt[2])}}",
    ),
    ("Normalize[{Pi,1}]", "{Pi/Sqrt[1 + Pi^2], 1/Sqrt[1 + Pi^2]}"),
    (
      "InterpolatingPolynomial[{{0,Pi},{1,E}},x]",
      "Pi + (E - Pi)*x",
    ),
    (
      "Quantile[NormalDistribution[Pi,1],3/4]",
      "Pi + Sqrt[2]*InverseErfc[1/2]",
    ),
    (
      "CDF[NormalDistribution[0,Pi],1]",
      "Erfc[-(1/(Sqrt[2]*Pi))]/2",
    ),
    ("Mean[{Pi,E}]", "(E + Pi)/2"),
    ("VectorAngle[{1,0},{Pi,1}]", "ArcCos[Pi/Sqrt[1 + Pi^2]]"),
    (
      "ToPolarCoordinates[{Pi,1}]",
      "{Sqrt[1 + Pi^2], ArcTan[Pi^(-1)]}",
    ),
    ("FromPolarCoordinates[{Pi,1}]", "{Pi*Cos[1], Pi*Sin[1]}"),
    ("RotationMatrix[1]", "{{Cos[1], -Sin[1]}, {Sin[1], Cos[1]}}"),
    ("EuclideanDistance[{Pi,0},{0,E}]", "Sqrt[E^2 + Pi^2]"),
    ("Eigenvalues[{{Pi,1},{1,Pi}}]", "{1 + Pi, -1 + Pi}"),
    ("Eigenvalues[{{Sqrt[2],0},{0,1}}]", "{Sqrt[2], 1}"),
    (
      "Eigenvalues[{{Sqrt[2],1},{1,Sqrt[2]}}]",
      "{1 + Sqrt[2], -1 + Sqrt[2]}",
    ),
    ("Eigenvalues[{{E,1},{0,Pi}}]", "{Pi, E}"),
    (
      "Eigenvalues[{{1,Sqrt[2]},{Sqrt[2],1}}]",
      "{1 + Sqrt[2], 1 - Sqrt[2]}",
    ),
    ("Eigenvalues[{{0,Pi},{0,0}}]", "{0, 0}"),
    (
      "Eigenvalues[{{Pi,1,0},{1,Pi,0},{0,0,1}}]",
      "{1 + Pi, -1 + Pi, 1}",
    ),
    ("Eigenvalues[{{Pi,0,0},{0,E,0},{0,0,1}}]", "{Pi, E, 1}"),
    (
      "Eigenvalues[{{1,Sqrt[2],0},{Sqrt[2],1,0},{0,0,1}}]",
      "{1 + Sqrt[2], 1, 1 - Sqrt[2]}",
    ),
    (
      "Eigenvalues[{{Log[2],1},{1,Log[2]}}]",
      "{1 + Log[2], -1 + Log[2]}",
    ),
    ("Eigenvalues[{{Cos[1],Sin[1]},{Sin[1],-Cos[1]}}]", "{-1, 1}"),
    (
      "Eigenvalues[{{Sqrt[2],1},{1,0}}]",
      "{(Sqrt[2] + Sqrt[6])/2, (Sqrt[2] - Sqrt[6])/2}",
    ),
    ("Eigenvalues[{{1/2,Sqrt[3]/2},{Sqrt[3]/2,-1/2}}]", "{-1, 1}"),
  ]);
}

#[test]
fn exact_irrational_matrices_2() {
  check(&[
    ("Eigenvalues[{{1+Sqrt[5],2},{2,1-Sqrt[5]}}]", "{4, -2}"),
    (
      "Eigenvalues[{{E,2},{3,1}}]",
      "{(1 + E + Sqrt[25 - 2*E + E^2])/2, (1 + E - Sqrt[25 - 2*E + E^2])/2}",
    ),
    (
      "Eigenvectors[{{Pi,1},{1,0}}]",
      "{{(Pi + Sqrt[4 + Pi^2])/2, 1}, {(Pi - Sqrt[4 + Pi^2])/2, 1}}",
    ),
    (
      "Eigenvectors[{{Log[2],0},{1,E}}]",
      "{{0, 1}, {-E + Log[2], 1}}",
    ),
    ("Eigenvectors[{{Pi,1},{1,Pi}}]", "{{1, 1}, {-1, 1}}"),
    (
      "Eigenvectors[{{1,Sqrt[2]},{Sqrt[2],1}}]",
      "{{1, 1}, {-1, 1}}",
    ),
    ("Eigenvectors[{{0,Pi},{0,0}}]", "{{1, 0}, {0, 0}}"),
    ("Eigenvectors[{{Pi,0},{0,E}}]", "{{1, 0}, {0, 1}}"),
    (
      "Eigensystem[{{Pi,1},{1,Pi}}]",
      "{{1 + Pi, -1 + Pi}, {{1, 1}, {-1, 1}}}",
    ),
    (
      "Eigensystem[{{E,1},{0,Pi}}]",
      "{{Pi, E}, {{-(E - Pi)^(-1), 1}, {1, 0}}}",
    ),
    (
      "Eigensystem[{{1/2,Sqrt[3]/2},{Sqrt[3]/2,-1/2}}]",
      "{{-1, 1}, {{-(1/Sqrt[3]), 1}, {Sqrt[3], 1}}}",
    ),
    ("MatrixExp[{{0,Pi},{-Pi,0}}]", "{{-1, 0}, {0, -1}}"),
    ("MatrixExp[{{Pi,0},{0,E}}]", "{{E^Pi, 0}, {0, E^E}}"),
    ("MatrixExp[{{Log[2],0},{0,Log[3]}}]", "{{2, 0}, {0, 3}}"),
    (
      "MatrixExp[{{0,Sqrt[2]},{Sqrt[2],0}}]",
      "{{1/(2*E^Sqrt[2]) + E^Sqrt[2]/2, -1/2*1/E^Sqrt[2] + E^Sqrt[2]/2}, {-1/2*1/E^Sqrt[2] + E^Sqrt[2]/2, 1/(2*E^Sqrt[2]) + E^Sqrt[2]/2}}",
    ),
    ("MatrixExp[{{Log[2],1},{0,Log[2]}}]", "{{2, 2}, {0, 2}}"),
    (
      "MatrixExp[{{0,1,Pi},{0,0,1},{0,0,0}}]",
      "{{1, 1, (1 + 2*Pi)/2}, {0, 1, 1}, {0, 0, 1}}",
    ),
    ("MatrixExp[{{0,E},{0,0}}]", "{{1, E}, {0, 1}}"),
    ("MatrixExp[{{1,Pi},{0,1}}]", "{{E, E*Pi}, {0, E}}"),
    ("MatrixLog[{{Pi,0},{0,E}}]", "{{Log[Pi], 0}, {0, 1}}"),
    ("MatrixLog[{{1,Pi},{0,1}}]", "{{0, Pi}, {0, 0}}"),
    ("MatrixPower[{{Pi,0},{0,1}},1/2]", "{{Sqrt[Pi], 0}, {0, 1}}"),
    ("MatrixPower[{{1,Pi},{0,1}},3]", "{{1, 3*Pi}, {0, 1}}"),
    (
      "CharacteristicPolynomial[{{Pi,1},{1,E}},x]",
      "-1 + E*Pi - E*x - Pi*x + x^2",
    ),
    ("SingularValueList[{{Pi,0},{0,1}}]", "{Pi, 1}"),
    (
      "SingularValueList[{{Sqrt[2],1},{1,0}}]",
      "{Sqrt[2 + Sqrt[3]], Sqrt[2 - Sqrt[3]]}",
    ),
    ("Norm[{{Pi,0},{0,1}}]", "Pi"),
    ("MatrixRank[{{Pi,1},{Pi^2,Pi}}]", "1"),
    ("NullSpace[{{Pi,1},{Pi^2,Pi}}]", "{{-Pi^(-1), 1}}"),
    ("RowReduce[{{Pi,1},{1,E}}]", "{{1, 0}, {0, 1}}"),
    (
      "CholeskyDecomposition[{{Pi,1},{1,1}}]",
      "{{Sqrt[Pi], 1/Sqrt[Pi]}, {0, Sqrt[1 - Pi^(-1)]}}",
    ),
    (
      "LUDecomposition[{{Pi,1},{1,E}}]",
      "{LowerTriangularMatrix[StructuredArray`StructuredData[{2, 2}, {{1, 0}, {Pi, 1}}]], UpperTriangularMatrix[StructuredArray`StructuredData[{2, 2}, {{1, E}, {0, 1 - E*Pi}}]], PermutationMatrix[StructuredArray`StructuredData[{2, 2}, {Cycles[{{1, 2}}], Infinity}]], 0}",
    ),
    (
      "QRDecomposition[{{Pi,0},{0,E}}]",
      "{{{1, 0}, {0, 1}}, {{Pi, 0}, {0, E}}}",
    ),
    (
      "JordanDecomposition[{{Pi,1},{0,Pi}}]",
      "{{{1, 0}, {0, 1}}, {{Pi, 1}, {0, Pi}}}",
    ),
    ("PositiveDefiniteMatrixQ[{{Pi,1},{1,1}}]", "True"),
    (
      "Circumsphere[{{0,0},{Pi,0},{0,E}}]",
      "Sphere[{Pi/2, E/2}, Sqrt[E^2/4 + Pi^2/4]]",
    ),
    (
      "Circumsphere[{{0,0},{1,0},{1/2,Sqrt[3]/2}}]",
      "Sphere[{1/2, 1/(2*Sqrt[3])}, -1/2*1/Sqrt[3] + Sqrt[3]/2]",
    ),
    (
      "Circumsphere[{{0,0,0},{1,0,0},{0,1,0},{0,0,Pi}}]",
      "Sphere[{1/2, 1/2, Pi/2}, Sqrt[1/2 + Pi^2/4]]",
    ),
    (
      "Circumsphere[{{0,0},{Sqrt[2],0},{0,1}}]",
      "Sphere[{1/Sqrt[2], 1/2}, Sqrt[3]/2]",
    ),
    (
      "Circumsphere[Triangle[{{0,0},{1,0},{0,Pi}}]]",
      "Sphere[{1/2, Pi/2}, Sqrt[1/4 + Pi^2/4]]",
    ),
    ("Insphere[{{0,0},{3,0},{0,4}}]", "Sphere[{1, 1}, 1]"),
    (
      "Insphere[{{0,0},{1,0},{1/2,Sqrt[3]/2}}]",
      "Sphere[{1/2, 1/(2*Sqrt[3])}, 1/(2*Sqrt[3])]",
    ),
    (
      "Insphere[{{0,0},{Pi,0},{0,1}}]",
      "Sphere[{Pi/(1 + Pi + Sqrt[1 + Pi^2]), Pi/(1 + Pi + Sqrt[1 + Pi^2])}, Pi/(1 + Pi + Sqrt[1 + Pi^2])]",
    ),
    (
      "TriangleCenter[{{0,0},{1,0},{0,Pi}},\"Circumcenter\"]",
      "{1/2, Pi/2}",
    ),
    (
      "TriangleCenter[{{0,0},{1,0},{0,1}},\"Incenter\"]",
      "{(2 + Sqrt[2])^(-1), (2 + Sqrt[2])^(-1)}",
    ),
    (
      "TriangleMeasurement[{{0,0},{1,0},{0,Pi}},\"Circumradius\"]",
      "Sqrt[1 + Pi^2]/2",
    ),
    (
      "CircleThrough[{{0,0},{1,0},{0,Pi}}]",
      "Circle[{1/2, Pi/2}, Sqrt[1/4 + Pi^2/4]]",
    ),
    (
      "CircleThrough[{{0,0},{1,0},{0,1}}]",
      "Circle[{1/2, 1/2}, 1/Sqrt[2]]",
    ),
    ("RegionDistance[Line[{{0,0},{Pi,0}}],{1,1}]", "1"),
    ("RegionDistance[Disk[{0,0},Pi],{4,4}]", "4*Sqrt[2] - Pi"),
    (
      "RegionNearest[Line[{{0,0},{1,Pi}}],{1,0}]",
      "{(1 + Pi^2)^(-1), Pi/(1 + Pi^2)}",
    ),
    ("RegionMeasure[Ellipsoid[{0,0},{Pi,E}]]", "E*Pi^2"),
    (
      "RegionCentroid[Triangle[{{0,0},{Pi,0},{0,E}}]]",
      "{Pi/3, E/3}",
    ),
    ("RegionMember[Disk[{0,0},Pi],{3,1/2}]", "True"),
    (
      "PolygonAngle[Triangle[{{0,0},{1,0},{0,Pi}}]]",
      "{Pi/2, ArcCos[1/Sqrt[1 + Pi^2]], ArcCos[Pi/Sqrt[1 + Pi^2]]}",
    ),
    ("VectorAngle[{1,Pi},{Pi,1}]", "ArcCos[(2*Pi)/(1 + Pi^2)]"),
    (
      "Projection[{1,Pi},{Pi,1}]",
      "{(2*Pi^2)/(1 + Pi^2), (2*Pi)/(1 + Pi^2)}",
    ),
    (
      "Volume[Tetrahedron[{{0,0,0},{Pi,0,0},{0,1,0},{0,0,1}}]]",
      "Pi/6",
    ),
    (
      "Perimeter[Triangle[{{0,0},{Pi,0},{0,E}}]]",
      "E + Pi + Sqrt[E^2 + Pi^2]",
    ),
    (
      "Eigenvectors[{{Sqrt[2],1},{1,0}}]",
      "{{(Sqrt[2] + Sqrt[6])/2, 1}, {(Sqrt[2] - Sqrt[6])/2, 1}}",
    ),
    (
      "Eigenvectors[{{E,2},{3,1}}]",
      "{{(-1 + E + Sqrt[25 - 2*E + E^2])/6, 1}, {(-1 + E - Sqrt[25 - 2*E + E^2])/6, 1}}",
    ),
    ("Eigenvectors[{{1,Pi},{0,2}}]", "{{Pi, 1}, {1, 0}}"),
    (
      "Eigenvectors[{{1+Sqrt[5],2},{2,1-Sqrt[5]}}]",
      "{{(3 + Sqrt[5])/2, 1}, {(-3 + Sqrt[5])/2, 1}}",
    ),
    (
      "Eigensystem[{{Pi,2},{1,E}}]",
      "{{(E + Pi + Sqrt[8 + E^2 - 2*E*Pi + Pi^2])/2, (E + Pi - Sqrt[8 + E^2 - 2*E*Pi + Pi^2])/2}, {{(-E + Pi + Sqrt[8 + E^2 - 2*E*Pi + Pi^2])/2, 1}, {(-E + Pi - Sqrt[8 + E^2 - 2*E*Pi + Pi^2])/2, 1}}}",
    ),
    (
      "Eigenvalues[{{Pi,E},{1,0}}]",
      "{(Pi + Sqrt[4*E + Pi^2])/2, (Pi - Sqrt[4*E + Pi^2])/2}",
    ),
    ("Eigenvalues[{{Pi,1,1},{0,E,1},{0,0,2}}]", "{Pi, E, 2}"),
    (
      "Circumsphere[{{1,0},{0,1},{-1,Sqrt[2]}}]",
      "Sphere[{(-2 + Sqrt[2])^(-1), (-2 + Sqrt[2])^(-1)}, Sqrt[(-1 - (-2 + Sqrt[2])^(-1))^2 + (Sqrt[2] - (-2 + Sqrt[2])^(-1))^2]]",
    ),
    (
      "Circumsphere[{{0,0},{Pi,0},{0,1.5}}]",
      "Sphere[{1.5707963267948966, 0.75}, 1.7406611101165959]",
    ),
    (
      "MatrixExp[{{Pi,1},{1,Pi}}]",
      "{{E^(-1 + Pi)/2 + E^(1 + Pi)/2, -1/2*E^(-1 + Pi) + E^(1 + Pi)/2}, {-1/2*E^(-1 + Pi) + E^(1 + Pi)/2, E^(-1 + Pi)/2 + E^(1 + Pi)/2}}",
    ),
    (
      "MatrixPower[{{Pi,1},{0,Pi}},n]",
      "{{Pi^n, n*Pi^(-1 + n)}, {0, Pi^n}}",
    ),
    (
      "MatrixPower[{{Pi,1},{1,Pi}},1/2]",
      "{{Sqrt[-1 + Pi]/2 + Sqrt[1 + Pi]/2, -1/2*Sqrt[-1 + Pi] + Sqrt[1 + Pi]/2}, {-1/2*Sqrt[-1 + Pi] + Sqrt[1 + Pi]/2, Sqrt[-1 + Pi]/2 + Sqrt[1 + Pi]/2}}",
    ),
    (
      "MatrixLog[{{Pi,1},{1,Pi}}]",
      "{{Log[-1 + Pi]/2 + Log[1 + Pi]/2, -1/2*Log[-1 + Pi] + Log[1 + Pi]/2}, {-1/2*Log[-1 + Pi] + Log[1 + Pi]/2, Log[-1 + Pi]/2 + Log[1 + Pi]/2}}",
    ),
    ("MatrixFunction[Sin,{{Pi,1},{0,Pi}}]", "{{0, -1}, {0, 0}}"),
    (
      "SingularValueList[{{Pi,1},{1,Pi}}]",
      "{Sqrt[1 + 2*Pi + Pi^2], Sqrt[1 - 2*Pi + Pi^2]}",
    ),
    ("SingularValueList[{{1,Pi}}]", "{Sqrt[1 + Pi^2]}"),
    ("Norm[{{Pi,1},{1,Pi}}]", "Sqrt[1 + 2*Pi + Pi^2]"),
    ("Norm[{{0,Pi},{0,0}}]", "Pi"),
    (
      "JordanDecomposition[{{Pi,0},{0,E}}]",
      "{{{1, 0}, {0, 1}}, {{Pi, 0}, {0, E}}}",
    ),
    (
      "JordanDecomposition[{{Pi,1},{1,Pi}}]",
      "{{{1, -1}, {1, 1}}, {{1 + Pi, 0}, {0, -1 + Pi}}}",
    ),
    ("NullSpace[{{1,Pi}}]", "{{-Pi, 1}}"),
  ]);
}

#[test]
fn exact_irrational_matrices_3() {
  check(&[
    ("PositiveSemidefiniteMatrixQ[{{Pi,Pi},{Pi,Pi}}]", "True"),
    ("NegativeDefiniteMatrixQ[{{-Pi,0},{0,-1}}]", "True"),
    ("Covariance[{1,2},{Pi,E}]", "(E - Pi)/2"),
    (
      "Skewness[{1,2,Pi}]",
      "(Sqrt[3]*((1 + (-3 - Pi)/3)^3 + (2 + (-3 - Pi)/3)^3 + ((-3 - Pi)/3 + Pi)^3))/((1 + (-3 - Pi)/3)^2 + (2 + (-3 - Pi)/3)^2 + ((-3 - Pi)/3 + Pi)^2)^(3/2)",
    ),
    ("Median[{Pi,E,1}]", "E"),
    ("Median[{Pi,E,1,2}]", "(2 + E)/2"),
    (
      "Quartiles[{Pi,E,1,2}]",
      "{3/2, 2 + (-2 + E)/2, E + (-E + Pi)/2}",
    ),
    ("Quantile[{Pi,E,1,2},1/3]", "2"),
    ("Sort[{Pi,E,3,1}]", "{1, 3, E, Pi}"),
    ("Ordering[{Pi,E,3,1}]", "{4, 3, 2, 1}"),
    ("Max[Pi,E,3]", "Pi"),
    ("RankedMax[{Pi,E,1},2]", "E"),
    ("Rescale[Pi,{0,4}]", "Pi/4"),
    ("Clip[Pi,{0,3}]", "3"),
    ("GeometricMean[{Pi,E}]", "Sqrt[E*Pi]"),
    ("HarmonicMean[{Pi,E}]", "2/(E^(-1) + Pi^(-1))"),
    ("TrimmedMean[{Pi,E,1,2},1/4]", "(2 + E)/2"),
    (
      "MeanDeviation[{Pi,1}]",
      "(-1 + (-1 - Pi)/2 + Pi + (1 + Pi)/2)/2",
    ),
    ("MedianDeviation[{Pi,1,2}]", "1"),
    ("InterquartileRange[{Pi,E,1,2}]", "-3/2 + E + (-E + Pi)/2"),
    ("Accumulate[{Pi,E}]", "{Pi, E + Pi}"),
    ("MovingAverage[{Pi,E,1},2]", "{(E + Pi)/2, (1 + E)/2}"),
    (
      "ExponentialMovingAverage[{Pi,E,1},1/2]",
      "{Pi, E/2 + Pi/2, 1/2 + (E/2 + Pi/2)/2}",
    ),
    ("ListConvolve[{Pi,1},{1,2,3}]", "{1 + 2*Pi, 2 + 3*Pi}"),
  ]);
}

#[test]
fn messages_for_exact_irrational_matrices() {
  check_messages(&[(
    "Circumsphere[{{0,0},{Pi,Pi},{2 Pi,2 Pi}}]",
    "Circumsphere::indep: Circumsphere does not exist for {{0, 0}, {Pi, Pi}, {2 Pi, 2 Pi}}.",
  )]);
}
