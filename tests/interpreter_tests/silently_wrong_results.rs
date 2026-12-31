//! Calls that used to answer with a wrong value and no message.

use super::*;

fn check(cases: &[(&str, &str)]) {
  for (input, expected) in cases {
    clear_state();
    assert_eq!(&interpret(input).unwrap(), expected, "{input}");
  }
}

/// `input` is a numeric comparison that has to hold.
fn holds(inputs: &[&str]) {
  for input in inputs {
    clear_state();
    assert_eq!(interpret(input).unwrap(), "True", "{input}");
  }
}

#[test]
fn integrals_past_branch_cuts() {
  check(&[
    ("Integrate[1/(1+x^6),{x,-Infinity,Infinity}]", "(2*Pi)/3"),
    ("Integrate[1/z,{z,1,I,-1,-I,1}]", "(2*I)*Pi"),
    (
      "Integrate[Sin[x]/x^2,{x,-a,a},PrincipalValue->True,Assumptions->a>0]",
      "0",
    ),
    (
      "Integrate[Cos[x]/x,{x,-a,a},PrincipalValue->True,Assumptions->a>0]",
      "0",
    ),
  ]);
  holds(&[
    "Abs[NIntegrate[Exp[x^2],{x,-3,3}] - 2889.0902457854] < 10^-6",
    "Abs[N[Integrate[1/(1+x^8),{x,-Infinity,Infinity}]] - \
     NIntegrate[1/(1+x^8),{x,-Infinity,Infinity}]] < 10^-6",
  ]);
}

#[test]
fn residues_at_algebraic_poles() {
  // The residue at a simple zero of the denominator q is 1/q'.
  holds(&[
    "Abs[N[Residue[1/(1+x^2+x^4),{x,(-1)^(1/3)}] - \
     (1/(2 x+4 x^3) /. x->(-1)^(1/3))]] < 10^-10",
    "Abs[N[Residue[1/(1+x+x^2),{x,(-1)^(2/3)}] - \
     (1/(1+2 x) /. x->(-1)^(2/3))]] < 10^-10",
    "Abs[N[Residue[1/(1+x^2+x^4)^2,{x,(-1)^(1/3)}] - \
     Residue[1/(1+x^2+x^4)^2,{x,Exp[I Pi/3]}]]] < 10^-10",
    "Abs[N[Residue[1/(1+x^6),{x,(-1)^(1/6)}] + (-1)^(1/6)/6]] < 10^-10",
  ]);
}

#[test]
fn hypergeometric_series_on_the_unit_circle() {
  holds(&[
    "Abs[N[HypergeometricPFQ[{-15/4,1,1},{-7/2,2},1]] - 5.53125475] < 10^-6",
    "Abs[N[HypergeometricPFQ[{1,1,1},{2,2},1]] - Pi^2/6] < 10^-10",
    "Abs[N[HypergeometricPFQ[{1,1,1},{2,2},-1]] - Pi^2/12] < 10^-10",
    "Abs[N[HypergeometricPFQ[{1,1,1},{2,2},999/1000]] - \
     PolyLog[2,0.999]/0.999] < 10^-10",
  ]);
}

#[test]
fn appell_functions_only_where_they_have_a_value() {
  holds(&[
    "Abs[AppellF1[2.5,1.5,.5,.7,.9,-.95]/3878.7612 - 1] < 10^-6",
    "Abs[AppellF1[1.,1.,1.,2.5,-3.,-4.] - 1.5 NIntegrate[\
     (1-t)^(1/2)/((1+3 t)(1+4 t)),{t,0,1}]] < 10^-6",
  ]);
  check(&[(
    "AppellF3[1.,1.,1.,1.,2.5,-3.,-4.]",
    "AppellF3[1., 1., 1., 1., 2.5, -3., -4.]",
  )]);
}

#[test]
fn large_arguments_of_special_functions() {
  holds(&[
    "With[{w=ProductLog[-1.*^6]}, Abs[w Exp[w]/-1.*^6 - 1] < 10^-10]",
    "Abs[N[ExpIntegralEi[-100 I],20] + I Pi] < 1/50",
    "Abs[HermiteH[100,N[5,16]]/HermiteH[100,5] - 1] < 10^-12",
    "Abs[Norm[{1.*10^-200,1.*10^-200},3]*10.^200 - 2.^(1/3)] < 10^-12",
    "Norm[Normalize[{1.*10^200,1.*10^200}] - {1,1}/Sqrt[2.]] < 10^-12",
  ]);
}

#[test]
fn exact_numbers_below_the_machine_range() {
  check(&[
    ("Sign[-1/10^400]", "-1"),
    ("Sign[-E^-1000]", "-1"),
    ("Arg[-1/10^400]", "Pi"),
    ("UnitStep[-1/10^400]", "0"),
    ("UnitStep[-1/10^400, 1]", "0"),
    ("HeavisideTheta[-1/10^400]", "0"),
    ("Denominator[(10^30+I)/7^25]", "1341068619663964900807"),
    (
      "IntegerPartitions[10^20,{3},All,2]",
      "{{99999999999999999998, 1, 1}, {99999999999999999997, 2, 1}}",
    ),
  ]);
}

#[test]
fn polynomials_modulo_a_prime() {
  check(&[
    (
      "Factor[(x^2-1)/(x+3),Modulus->5]",
      "((1 + x)*(4 + x))/(3 + x)",
    ),
    ("SquareFreeQ[x^5+1,Modulus->5]", "False"),
    ("SquareFreeQ[x^2+1,Modulus->5]", "True"),
  ]);
}

#[test]
fn arcs_and_sectors() {
  check(&[
    ("RegionCentroid[Circle[{0,0},1,{0,Pi}]]", "{0, 2/Pi}"),
    ("RegionCentroid[Disk[{0,0},1,{0,Pi}]]", "{0, 4/(3*Pi)}"),
    ("ArcLength[Circle[{0,0},1,{Pi/2,0}]]", "Pi/2"),
  ]);
}

#[test]
fn matrices_and_arrays() {
  check(&[
    ("DiagonalMatrixQ[{{1.5,0.},{0.,2.5}}]", "True"),
    ("UpperTriangularMatrixQ[{{1.,2.},{0.,3.}}]", "True"),
    (
      "Dimensions[KroneckerProduct[Array[a,{2,2,2}],Array[b,{3,3,3}]]]",
      "{6, 6, 6}",
    ),
    (
      "MatrixRank[{{Sqrt[2],1},{2,Sqrt[2]}}] == Count[RowReduce[\
       {{AlgebraicNumber[Sqrt[2],{0,1}],1},\
       {2,AlgebraicNumber[Sqrt[2],{0,1}]}}], Except[{0,0}], {1}]",
      "True",
    ),
    (
      "a={0,SparseArray[{1->5},3]};a[[2,3]]=7;Normal[a[[2]]]",
      "{5, 0, 7}",
    ),
  ]);
}

#[test]
fn zeros_that_do_not_look_like_one() {
  check(&[
    ("MatrixRank[{{1-(-1)^(1/3)+(-1)^(2/3)}}]", "0"),
    (
      "RowReduce[{{Sqrt[5+2Sqrt[6]]-Sqrt[2]-Sqrt[3],1}}]",
      "{{0, 1}}",
    ),
    ("Limit[(x-(-1)^(2/3))/(1+x+x^2),x->(-1)^(2/3)]===0", "False"),
    // Small numbers are not zero.
    ("MatrixRank[{{E^-100}}]", "1"),
    ("MatrixRank[{{Sqrt[2]/10^50-Sqrt[3]/10^50}}]", "1"),
  ]);
}

#[test]
fn named_paddings() {
  check(&[
    (
      "ArrayPad[{a,b,c},4,\"ReversedNegation\"]",
      "{c, -c, -b, -a, a, b, c, -c, -b, -a, a}",
    ),
    (
      "ArrayPad[{a,b,c},3,\"ReflectedDifferences\"]",
      "{2*a + b - 2*c, 2*a - c, 2*a - b, a, b, c, -b + 2*c, -a + 2*c, \
       -2*a + b + 2*c}",
    ),
    (
      "ArrayPad[{a,b,c},4,\"ReversedDifferences\"]",
      "{2*a - c, 2*a - c, 2*a - b, a, a, b, c, c, -b + 2*c, -a + 2*c, \
       -a + 2*c}",
    ),
    (
      "ArrayReshape[{1,2,3},{7},\"Periodic\"]",
      "{1, 2, 3, 1, 2, 3, 1}",
    ),
  ]);
}

#[test]
fn same_test_automatic_is_the_default_test() {
  check(&[
    ("Complement[{1,2,3},{2},SameTest->Automatic]", "{1, 3}"),
    (
      "SymmetricDifference[{1,2},{2,3},SameTest->Automatic]",
      "{1, 3}",
    ),
    ("IntersectingQ[{1,2},{2,3},SameTest->Automatic]", "True"),
    ("ContainsAny[{1,2},{2,3},SameTest->Automatic]", "True"),
    (
      "HermitianMatrixQ[{{1,I},{-I,1}},SameTest->Automatic]",
      "True",
    ),
  ]);
}

#[test]
fn graphs() {
  check(&[
    ("EdgeQ[CycleGraph[3],3<->1]", "True"),
    ("EdgeQ[Graph[{1->2}],2->1]", "False"),
    ("EdgeQ[{1->2},1->2]", "False"),
    (
      "IsomorphicGraphQ[Graph[{1->2,2<->3}],Graph[{3<->1,3->2}]]",
      "False",
    ),
    (
      "IsomorphicGraphQ[Graph[{1->2,2<->3}],Graph[{3<->1,2->3}]]",
      "True",
    ),
    (
      "g=Graph[{1<->2,2<->3,3<->4,4<->1,1<->3},EdgeWeight->{5,5,10,10,5}];\
       {EdgeConnectivity[g],EdgeConnectivity[g,1,3]}",
      "{10, 20}",
    ),
  ]);
}

#[test]
fn signals_leave_pattern_tests() {
  check(&[
    ("Catch[MatchQ[1,_?(Throw[hit]&)]]", "hit"),
    ("Catch[MatchQ[1,x_/;Throw[hit]]]", "hit"),
    ("CheckAbort[MatchQ[1,_?(Abort[]&)],caught]", "caught"),
  ]);
}

#[test]
fn matching_complex_atoms_and_calls() {
  check(&[
    ("MatchQ[3+4I,x_+y_]", "False"),
    ("MatchQ[3+4I,x_+y_.]", "True"),
    (
      "ReplaceList[f[a,b,c], f[x__,y__] :> {{x},{y}}]",
      "{{{a}, {b, c}}, {{a, b}, {c}}}",
    ),
  ]);
}

#[test]
fn scoping_and_iteration() {
  check(&[
    ("Function[Function[#+1]][5][10]", "11"),
    ("Function[Function[x, x + #]][5][10]", "15"),
    ("Length[Unevaluated[a+b-c+d]]", "4"),
    ("Sum[v,{v,<|a->1,b->2|>}]", "3"),
    ("Product[v,{v,<|a->2,b->3|>}]", "6"),
    ("i=7;ParallelTable[i,{i,2}]", "{1, 2}"),
    ("(i=1;Goto[end];i=2;Label[end]) === Null", "True"),
    ("CheckAbort[Block[{bq=1,cq=Abort[]},bq],\"ab\"];bq", "bq"),
    ("Quiet[FlattenAt[{1/2,x},1]] =!= {1,2,x}", "True"),
  ]);
}
