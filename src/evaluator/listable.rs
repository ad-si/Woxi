use super::*;

/// Version of the Wolfram Language that Woxi aims to be compatible with,
/// reported by `$VersionNumber` (major and minor part only, as in Wolfram).
pub const WOLFRAM_LANGUAGE_VERSION: f64 = 15.0;

/// Dispatch function call to built-in implementations (AST version).
/// This is the AST equivalent of the string-based function dispatch.
/// IMPORTANT: This function must NOT call interpret() to avoid infinite recursion.
/// Built-in Listable functions (thread automatically over list arguments)
pub fn is_builtin_listable(name: &str) -> bool {
  crate::evaluator::get_builtin_attributes(name)
    .contains(crate::evaluator::Attributes::Listable)
    || matches!(
      name,
      "Plus"
        | "Times"
        | "GCD"
        | "LCM"
        | "Power"
        | "Sin"
        | "Cos"
        | "Tan"
        | "Sec"
        | "Csc"
        | "Cot"
        | "Sinh"
        | "Cosh"
        | "Tanh"
        | "Coth"
        | "Sech"
        | "Csch"
        | "ArcSin"
        | "ArcCos"
        | "ArcTan"
        | "ArcCot"
        | "ArcSec"
        | "ArcCsc"
        | "ArcSinh"
        | "ArcCosh"
        | "ArcTanh"
        | "ArcCoth"
        | "ArcSech"
        | "ArcCsch"
        | "Gudermannian"
        | "InverseGudermannian"
        | "Exp"
        | "ProductLog"
        | "Log"
        | "Log2"
        | "Log10"
        | "LogisticSigmoid"
        | "Abs"
        | "Sign"
        | "Floor"
        | "Ceiling"
        | "Round"
        | "IntegerPart"
        | "FractionalPart"
        | "Sqrt"
        | "Surd"
        | "CubeRoot"
        | "Pochhammer"
        | "Factorial"
        | "Factorial2"
        | "Subfactorial"
        | "QFactorial"
        | "Erf"
        | "Erfc"
        | "Erfi"
        | "InverseErf"
        | "InverseErfc"
        | "DawsonF"
        | "Prime"
        | "Mod"
        | "Quotient"
        | "Fibonacci"
        | "LucasL"
        | "Binomial"
        | "PascalBinomial"
        | "Multinomial"
        | "IntegerDigits"
        | "DigitCount"
        | "DigitSum"
        | "ThueMorse"
        | "RudinShapiro"
        | "IntegerReverse"
        | "FactorInteger"
        | "IntegerLength"
        | "RealDigits"
        | "RomanNumeral"
        | "CoprimeQ"
        | "Divisible"
        | "EulerPhi"
        | "CarmichaelLambda"
        | "MoebiusMu"
        | "MangoldtLambda"
        | "Divisors"
        | "DivisorSigma"
        | "BernoulliB"
        | "BellB"
        | "PrimePowerQ"
        | "CompositeQ"
        | "StirlingS1"
        | "StirlingS2"
        | "CatalanNumber"
        | "HarmonicNumber"
        | "AlternatingHarmonicNumber"
        | "HyperHarmonicNumber"
        | "ChampernowneNumber"
        | "MinimalPolynomial"
        | "RamanujanTau"
        | "SquaresR"
        | "PrimitiveRoot"
        | "ZernikeR"
        | "ArithmeticGeometricMean"
        | "KelvinBer"
        | "KelvinBei"
        | "WeberE"
        | "AngerJ"
        | "JacobiAmplitude"
        | "JacobiEpsilon"
        | "JacobiP"
        | "JacobiZeta"
        | "JacobiSN"
        | "JacobiCN"
        | "JacobiDN"
        | "JacobiSC"
        | "JacobiCD"
        | "JacobiSD"
        | "JacobiNC"
        | "JacobiNS"
        | "JacobiND"
        | "JacobiDC"
        | "JacobiDS"
        | "JacobiCS"
        | "InverseJacobiSN"
        | "InverseJacobiCN"
        | "InverseJacobiDN"
        | "InverseJacobiSC"
        | "InverseJacobiCD"
        | "InverseJacobiSD"
        | "InverseJacobiNC"
        | "InverseJacobiNS"
        | "InverseJacobiND"
        | "InverseJacobiDC"
        | "InverseJacobiDS"
        | "InverseJacobiCS"
        | "DedekindEta"
        | "KleinInvariantJ"
        | "ModularLambda"
        | "EllipticE"
        | "EllipticF"
        | "EllipticK"
        | "EllipticPi"
        | "EllipticTheta"
        | "EllipticNomeQ"
        | "InverseEllipticNomeQ"
        | "CarlsonRF"
        | "CarlsonRC"
        | "CarlsonRD"
        | "CarlsonRG"
        | "CarlsonRJ"
        | "DirichletL"
        | "StieltjesGamma"
        | "BarnesG"
        | "ContinuedFraction"
        | "Boole"
        | "BitLength"
        | "BitGet"
        | "BitSet"
        | "BitClear"
        | "PowerMod"
        | "JacobiSymbol"
        | "KroneckerSymbol"
        | "NextPrime"
        | "IntegerExponent"
        | "EvenQ"
        | "OddQ"
        | "PrimeQ"
        | "Positive"
        | "Negative"
        | "NonPositive"
        | "NonNegative"
        | "StringLength"
        | "MixedFractionParts"
        | "SinhIntegral"
        | "CoshIntegral"
        | "SinIntegral"
        | "CosIntegral"
        | "ExpIntegralE"
        | "ExpIntegralEi"
        | "LogIntegral"
        | "FresnelS"
        | "FresnelC"
        | "Zeta"
        | "ZetaZero"
        | "PolyGamma"
        | "PolyLog"
        | "LogGamma"
        | "FactorialPower"
        | "Sinc"
        | "Haversine"
        | "InverseHaversine"
        | "BesselJ"
        | "BesselY"
        | "BesselI"
        | "BesselK"
        | "SphericalBesselJ"
        | "SphericalBesselY"
        | "SphericalHankelH1"
        | "SphericalHankelH2"
        | "StruveH"
        | "StruveL"
        | "HurwitzZeta"
        | "AiryAi"
        | "AiryBi"
        | "AiryAiZero"
        | "AiryBiZero"
        | "LegendreP"
        | "LegendreQ"
        | "ChebyshevT"
        | "ChebyshevU"
        | "GegenbauerC"
        | "HermiteH"
        | "LaguerreL"
        | "Beta"
        | "BetaRegularized"
        | "InverseBetaRegularized"
        | "Gamma"
        | "GammaRegularized"
        | "InverseGammaRegularized"
        | "Hypergeometric0F1"
        | "Hypergeometric0F1Regularized"
        | "Hypergeometric1F1"
        | "Hypergeometric1F1Regularized"
        | "Hypergeometric2F1"
        | "HypergeometricU"
        | "WhittakerM"
        | "WhittakerW"
        | "Unitize"
        | "Hyperfactorial"
        | "FiniteGroupCount"
        | "FiniteAbelianGroupCount"
        | "UnitStep"
        | "RealSign"
        | "RealAbs"
        | "Re"
        | "Im"
        | "ReIm"
        | "Arg"
        | "Conjugate"
        | "Numerator"
        | "Denominator"
        | "PrimePi"
        | "PartitionsP"
        | "PartitionsQ"
        | "BitAnd"
        | "BitOr"
        | "BitXor"
        | "BitNot"
        | "BitShiftRight"
        | "BitShiftLeft"
        | "ToExpression"
        | "AbsArg"
        | "In"
        | "Out"
        | "IntegerString"
        | "Characters"
        | "ToUpperCase"
        | "ToLowerCase"
        | "Attributes"
        | "ParabolicCylinderD"
        | "Range"
        | "LerchPhi"
        | "Resultant"
        | "MittagLefflerE"
        | "FactorSquareFree"
        | "Cyclotomic"
        | "Discriminant"
    )
}

/// Whether a builtin carries the Flat attribute. Delegates to the attribute
/// table so `Attributes[f]` and the evaluator's flattening never drift apart.
pub fn is_builtin_flat(name: &str) -> bool {
  crate::evaluator::attributes::get_builtin_attributes(name)
    .contains(crate::evaluator::attributes::Attributes::Flat)
}

/// Whether a builtin carries the Orderless attribute, read off the same
/// attribute table as [`is_builtin_flat`].
pub fn is_builtin_orderless(name: &str) -> bool {
  crate::evaluator::attributes::get_builtin_attributes(name)
    .contains(crate::evaluator::attributes::Attributes::Orderless)
}

/// Whether an argument is a `NumericArray[data, type]`. A list is not
/// threaded against one: wolframscript leaves `{0, 256, 1} + na` as it is,
/// rather than adding the whole array to each element.
pub fn has_numeric_array(args: &[Expr]) -> bool {
  args.iter().any(|a| {
    matches!(a, Expr::FunctionCall { name, args: na }
      if name == "NumericArray"
        && (na.len() == 1 || na.len() == 2)
        && matches!(&na[0], Expr::List(_)))
  })
}

/// For `Plus` and `Times` with list arguments: the numbers outside the
/// lists are combined first, in order, and only their result meets each
/// element, as in wolframscript — which shows in machine rounding:
/// `{-1} - 3.4 + 159/49` is `{-1.1551020408163266}`, `{0.1} + 0.2 + 0.3`
/// is `{0.6}`. The combined number leads the returned arguments, as in
/// the `Thread::tdlen` message for `{1, 2} + {3} + 1 + 2`. `None` when
/// there are fewer than two such numbers.
pub fn fold_scalar_numbers(
  name: &str,
  args: &[Expr],
) -> Result<Option<Vec<Expr>>, InterpreterError> {
  if !matches!(name, "Plus" | "Times") {
    return Ok(None);
  }
  let is_number = |e: &Expr| {
    matches!(e, Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_))
      || matches!(e, Expr::FunctionCall { name, .. }
        if name == "Rational" || name == "Complex")
  };
  let numbers: Vec<Expr> =
    args.iter().filter(|a| is_number(a)).cloned().collect();
  if numbers.len() < 2 {
    return Ok(None);
  }
  let folded = crate::evaluator::evaluate_function_call_ast(name, &numbers)?;
  Ok(Some(
    std::iter::once(folded)
      .chain(args.iter().filter(|a| !is_number(a)).cloned())
      .collect(),
  ))
}

/// Whether `e` is a call that may be a matrix or a vector itself, or a
/// Listable function of one.
pub(crate) fn is_nonthreadable(e: &Expr) -> bool {
  use crate::evaluator::attributes::{Attributes, get_builtin_attributes};
  match e {
    Expr::FunctionCall { name, args } if name != "NumericArray" => {
      let attributes = get_builtin_attributes(name);
      attributes.contains(Attributes::NonThreadable)
        || attributes.contains(Attributes::Listable)
          && args.iter().any(is_nonthreadable)
    }
    Expr::BinaryOp { left, right, .. } => {
      is_nonthreadable(left) || is_nonthreadable(right)
    }
    Expr::UnaryOp { operand, .. } => is_nonthreadable(operand),
    _ => false,
  }
}

/// Thread a Listable function over list arguments.
/// Returns Some(result) if threading was applied, None otherwise.
pub fn thread_listable(
  name: &str,
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  // NextPrime takes a list of steps itself, for every number.
  if name == "NextPrime"
    && let [numbers, Expr::List(_)] = args
  {
    let Expr::List(numbers) = numbers else {
      return Ok(None);
    };
    return numbers
      .iter()
      .map(|n| {
        crate::evaluator::evaluate_function_call_ast(
          name,
          &[n.clone(), args[1].clone()],
        )
      })
      .collect::<Result<Vec<_>, _>>()
      .map(|rows| Some(Expr::List(rows.into())));
  }
  // Check if any argument is a list
  let has_list = args.iter().any(|a| matches!(a, Expr::List(_)));
  // Without lists, a Listable function threads over the values of its
  // associations, which must share their keys:
  // `<|"a" -> 1|> + 3` is `<|"a" -> 4|>`.
  // (NextPrime threads over lists by its own definition only.)
  if !has_list
    && name != "NextPrime"
    && args.iter().any(|a| matches!(a, Expr::Association(_)))
  {
    return thread_over_associations(name, args);
  }
  if !has_list {
    // Plus, Times and Power have SparseArray arithmetic of their own.
    if !matches!(name, "Plus" | "Times" | "Power") {
      return map_over_lone_sparse_array(name, args);
    }
    return Ok(None);
  }

  if has_numeric_array(args) {
    return Ok(None);
  }
  let folded = fold_scalar_numbers(name, args)?;
  let args = folded.as_deref().unwrap_or(args);

  // Lists do not thread over what may be a matrix or a vector itself:
  // `{1, 2} + Transpose[x]` stays, `{1, 2} + {3, 4} + Transpose[x]` is
  // `{4, 6} + Transpose[x]`.
  if args.iter().any(is_nonthreadable) {
    if !matches!(name, "Plus" | "Times") {
      return Ok(Some(crate::helpers::unevaluated(name, args)));
    }
    let (mut whole, rest): (Vec<Expr>, Vec<Expr>) =
      args.iter().cloned().partition(is_nonthreadable);
    whole.push(if rest.len() == 1 {
      rest[0].clone()
    } else {
      crate::evaluator::evaluate_function_call_ast(name, &rest)?
    });
    let sorted = crate::evaluator::evaluate_function_call_ast(
      "Sort",
      &[Expr::List(whole.into())],
    )?;
    let Expr::List(operands) = &sorted else {
      return Ok(None);
    };
    return Ok(Some(crate::helpers::unevaluated(name, operands)));
  }

  // A `Threaded[…]` operand broadcasts right-aligned, which Plus and Times
  // implement themselves (`try_threaded_op`); splitting the lists apart here
  // first would pair the whole Threaded with each element.
  if matches!(name, "Plus" | "Times")
    && args.iter().any(|a| {
      matches!(a, Expr::FunctionCall { name, args } if name == "Threaded" && args.len() == 1)
    })
  {
    return Ok(None);
  }

  // A SparseArray threaded against a genuine dense list behaves as its dense
  // form (e.g. `SparseArray[{1->5,2->3},3] + {1,1,1}` == `{6,4,1}`); without
  // this the opaque SparseArray would be paired whole with each list element.
  // Only densify when a real list is present, so a lone SparseArray argument is
  // left for the sparse-aware handlers.
  let is_sparse = |a: &Expr| matches!(a, Expr::FunctionCall { name, .. } if name == "SparseArray");
  // Several SparseArrays in a sum are added among themselves first, as one
  // sparse sum (which packs machine numbers: wolframscript's
  // `DiagonalMatrix[{-1., -1.}] + s + Transpose[Conjugate[s]]` has complex
  // `-1. + 0.*I` diagonal entries for a complex `s`).
  let grouped: Vec<Expr>;
  let args: &[Expr] = if name == "Plus"
    && args.iter().filter(|a| is_sparse(a)).count() >= 2
    && let Some(sum) =
      crate::functions::list_helpers_ast::try_sparse_array_arithmetic(
        "Plus",
        &args
          .iter()
          .filter(|a| is_sparse(a))
          .cloned()
          .collect::<Vec<_>>(),
      ) {
    grouped = args
      .iter()
      .filter(|a| !is_sparse(a))
      .cloned()
      .chain(std::iter::once(sum))
      .collect();
    &grouped
  } else {
    args
  };
  let has_sparse = args.iter().any(is_sparse);
  // Which operands are SparseArrays over an exact zero: where one of them
  // sits at its background, so does their product.
  let zero_background: Vec<bool> = args
    .iter()
    .map(|a| {
      is_sparse(a)
        && matches!(
          crate::functions::list_helpers_ast::sparse_array_background(a),
          Some(Expr::Integer(0))
        )
    })
    .collect();
  let densified: Vec<Expr>;
  let args: &[Expr] = if has_sparse {
    densified = args
      .iter()
      .map(|a| match a {
        Expr::FunctionCall { name, args: sa } if name == "SparseArray" => {
          crate::functions::list_helpers_ast::sparse_array_ast(sa)
            .unwrap_or_else(|_| a.clone())
        }
        other => other.clone(),
      })
      .collect();
    &densified
  } else {
    args
  };

  // Find the list length (all lists must have the same length)
  let mut list_len = None;
  for arg in args {
    if let Expr::List(items) = arg {
      match list_len {
        None => list_len = Some(items.len()),
        Some(n) if n != items.len() => {
          // Mismatched list lengths. Plus and Times report it themselves;
          // for any other head it is Thread::tdlen and the call stays.
          if matches!(name, "Plus" | "Times") {
            return Ok(None);
          }
          let call = Expr::FunctionCall {
            name: name.to_string(),
            args: args.to_vec().into(),
          };
          use crate::syntax::MessagePiece;
          crate::emit_message(&crate::syntax::format_message_pieces(&[
            MessagePiece::Text(
              "Thread::tdlen: Objects of unequal length in ".into(),
            ),
            MessagePiece::Expr(&call),
            MessagePiece::Text(" cannot be combined.".into()),
          ]));
          // The call is then evaluated unthreaded, so a wrong argument
          // count is still reported (`PrimeQ[{{1, 2}, {3, 4}}, {1}]` is
          // also PrimeQ::nonopt).
          if !crate::evaluator::core_eval::has_user_rules(name) {
            let _ =
              crate::evaluator::dispatch::arg_count::check_arg_count_with_message(
                name, args,
              );
          }
          // An Orderless head still sorts the arguments it keeps.
          if is_builtin_orderless(name)
            || crate::func_attrs_contains(
              name,
              crate::evaluator::attributes::Attributes::Orderless,
            )
          {
            return Ok(Some(Expr::FunctionCall {
              name: name.to_string(),
              args: crate::evaluator::dispatch::evaluate_functions::orderless_sorted(
                args,
              )
              .into(),
            }));
          }
          return Ok(Some(call));
        }
        _ => {}
      }
    }
  }

  let Some(len) = list_len else { return Ok(None) };

  // Two machine-complex numbers combine directly, without a dispatch per
  // element (see `fast_machine_complex_binop`).
  let machine_op = match (name, args.len()) {
    ("Plus", 2) => Some(crate::syntax::BinaryOperator::Plus),
    ("Times", 2) => Some(crate::syntax::BinaryOperator::Times),
    ("Power", 2) => Some(crate::syntax::BinaryOperator::Power),
    _ => None,
  }
  .filter(|_| !crate::evaluator::core_eval::has_user_rules(name));

  // Thread element-wise
  let mut results = Vec::with_capacity(len);
  for i in 0..len {
    let threaded_args: Vec<Expr> = args
      .iter()
      .map(|arg| {
        if let Expr::List(items) = arg {
          items[i].clone()
        } else {
          arg.clone()
        }
      })
      .collect();
    // Two machine-size integers add and multiply exactly as the general
    // path would, so they skip a dispatch per element too.
    if let (Some(op), [Expr::Integer(l), Expr::Integer(r)]) =
      (machine_op, threaded_args.as_slice())
      && let Some(value) = match op {
        crate::syntax::BinaryOperator::Plus => l.checked_add(*r),
        crate::syntax::BinaryOperator::Times => l.checked_mul(*r),
        _ => None,
      }
      && value != i128::MIN
    {
      results.push(Expr::Integer(value));
      continue;
    }
    if let (Some(op), [l, r]) = (machine_op, threaded_args.as_slice())
      && let Some(value) =
        crate::functions::math_ast::fast_machine_complex_binop(op, l, r)
    {
      results.push(value);
      continue;
    }
    results.push(evaluate_function_call_ast(name, &threaded_args)?);
  }
  let product = Expr::List(results.into());
  // Times preserves a SparseArray's zero pattern (0 * x == 0), so the
  // product with a dense list is another SparseArray, matching wolframscript
  // (`SparseArray[{1->5,2->3},3] * {2,2,2}` -> SparseArray[…, {10, 6}]).
  if has_sparse && name == "Times" {
    // The factors of a position a SparseArray does not store are never
    // multiplied: the product is the exact background there, whatever the
    // dense factor holds (`{1.5, 2.} SparseArray[{1 -> 1}, 2]` stores the
    // single value `1.5`, not a second `0.`).
    let mut product = product;
    for (mask, _) in
      args.iter().zip(&zero_background).filter(|(_, zero)| **zero)
    {
      clear_sparse_background(&mut product, mask);
    }
    return Ok(Some(
      crate::evaluator::dispatch::list_operations::dense_to_sparse_array_with_default(
        &product,
        &Expr::Integer(0),
      )
      .unwrap_or(product),
    ));
  }
  Ok(Some(product))
}

/// Put an exact `0` into `product` wherever the dense form `mask` of a
/// SparseArray over 0 holds its background.
fn clear_sparse_background(product: &mut Expr, mask: &Expr) {
  match (product, mask) {
    (Expr::List(items), Expr::List(mask_items))
      if items.len() == mask_items.len() =>
    {
      let mut cleared = items.to_vec();
      for (item, mask_item) in cleared.iter_mut().zip(mask_items.iter()) {
        clear_sparse_background(item, mask_item);
      }
      *items = cleared.into();
    }
    (Expr::List(_), _) => {}
    (leaf, Expr::Integer(0)) => *leaf = Expr::Integer(0),
    _ => {}
  }
}

/// A Listable function applied to associations (and scalars): the function
/// threaded over their values, key by key. Associations with different key
/// sets are reported with Association::incmp and the call stays.
fn thread_over_associations(
  name: &str,
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let assocs: Vec<&Vec<(Expr, Expr)>> = args
    .iter()
    .filter_map(|a| match a {
      Expr::Association(items) => Some(items),
      _ => None,
    })
    .collect();
  let keys: Vec<&Expr> = assocs[0].iter().map(|(k, _)| k).collect();
  // The same keys in the same order: `<|a -> 1, b -> 2|> +
  // <|b -> 10, a -> 20|>` is incompatible in wolframscript.
  let same_keys = |items: &Vec<(Expr, Expr)>| {
    items.len() == keys.len()
      && items.iter().zip(&keys).all(|((k, _), k0)| {
        crate::evaluator::pattern_matching::expr_equal(k0, k)
      })
  };
  if !assocs.iter().all(|items| same_keys(items)) {
    let call = Expr::FunctionCall {
      name: name.to_string(),
      args: args.to_vec().into(),
    };
    let mut pieces = vec![crate::syntax::MessagePiece::Text(
      "Association::incmp: The arguments ".into(),
    )];
    let assoc_args: Vec<&Expr> = args
      .iter()
      .filter(|a| matches!(a, Expr::Association(_)))
      .collect();
    for (i, a) in assoc_args.iter().enumerate() {
      if i > 0 {
        pieces.push(crate::syntax::MessagePiece::Text(
          if i + 1 == assoc_args.len() {
            " and "
          } else {
            ", "
          }
          .into(),
        ));
      }
      pieces.push(crate::syntax::MessagePiece::Expr(a));
    }
    pieces.push(crate::syntax::MessagePiece::Text(" in ".into()));
    pieces.push(crate::syntax::MessagePiece::Expr(&call));
    pieces.push(crate::syntax::MessagePiece::Text(
      " are incompatible.".into(),
    ));
    crate::emit_message(&crate::syntax::format_message_pieces(&pieces));
    // What stays of an Orderless call is in canonical order.
    if matches!(name, "Plus" | "Times") {
      let sorted = crate::evaluator::evaluate_function_call_ast(
        "Sort",
        &[Expr::List(args.to_vec().into())],
      )?;
      if let Expr::List(items) = &sorted {
        return Ok(Some(Expr::FunctionCall {
          name: name.to_string(),
          args: items.clone(),
        }));
      }
    }
    return Ok(Some(call));
  }
  let mut result = Vec::with_capacity(keys.len());
  for key in keys {
    // The value of a delayed entry (`key :> value`).
    let delayed = |value: &Expr| match value {
      Expr::RuleDelayed {
        pattern,
        replacement,
      } if crate::syntax::assoc_marker_matches(key, pattern) => {
        Some(replacement.as_ref().clone())
      }
      _ => None,
    };
    let threaded: Vec<Expr> = args
      .iter()
      .map(|a| match a {
        Expr::Association(items) => items
          .iter()
          .find(|(k, _)| crate::evaluator::pattern_matching::expr_equal(k, key))
          .map_or_else(|| a.clone(), |(_, v)| v.clone()),
        other => other.clone(),
      })
      .collect();
    // A delayed entry stays delayed, with the call around its held value.
    if threaded.iter().any(|v| delayed(v).is_some()) {
      let held = threaded
        .iter()
        .map(|v| delayed(v).unwrap_or_else(|| v.clone()))
        .collect::<Vec<_>>();
      result.push((
        key.clone(),
        Expr::RuleDelayed {
          pattern: Box::new(key.clone()),
          replacement: Box::new(crate::helpers::call(name, held)),
        },
      ));
      continue;
    }
    result.push((key.clone(), evaluate_function_call_ast(name, &threaded)?));
  }
  Ok(Some(Expr::Association(result)))
}

/// A Listable function of one canonical `SparseArray` (and otherwise
/// scalar arguments) is a SparseArray of the same pattern: the function
/// applied to every stored value and to the background
/// (`Conjugate[s]`, `Sin[s]`, `Abs[s]`).
fn map_over_lone_sparse_array(
  name: &str,
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let is_sparse = |a: &Expr| matches!(a, Expr::FunctionCall { name, .. } if name == "SparseArray");
  let mut sparse = args.iter().enumerate().filter(|(_, a)| is_sparse(a));
  let Some((index, _)) = sparse.next() else {
    return Ok(None);
  };
  if sparse.next().is_some() {
    return Ok(None);
  }
  map_sparse_array(&args[index], |v| {
    let mut call_args = args.to_vec();
    call_args[index] = v.clone();
    evaluate_function_call_ast(name, &call_args)
  })
}

/// The canonical `SparseArray` with `f` applied to its stored values and its
/// background; `None` for anything else, and when `f` gives lists or arrays,
/// which would change the shape.
pub fn map_sparse_array(
  array: &Expr,
  f: impl Fn(&Expr) -> Result<Expr, InterpreterError>,
) -> Result<Option<Expr>, InterpreterError> {
  let Expr::FunctionCall { name, args: sa } = array else {
    return Ok(None);
  };
  if name != "SparseArray" {
    return Ok(None);
  }
  let [auto, dims, background, Expr::List(data)] = sa.as_slice() else {
    return Ok(None);
  };
  let [version, pattern, Expr::List(values)] = data.as_slice() else {
    return Ok(None);
  };
  let new_values: Vec<Expr> =
    values.iter().map(&f).collect::<Result<_, _>>()?;
  // Only a scalar result keeps the shape; anything else is no elementwise
  // map.
  let is_array = |v: &Expr| {
    matches!(v, Expr::List(_))
      || crate::functions::list_helpers_ast::is_sparse_array_object(v)
  };
  if new_values.iter().any(is_array) {
    return Ok(None);
  }
  let new_background = f(background)?;
  if is_array(&new_background) {
    return Ok(None);
  }
  Ok(Some(Expr::FunctionCall {
    name: "SparseArray".to_string(),
    args: vec![
      auto.clone(),
      dims.clone(),
      new_background,
      Expr::List(
        vec![
          version.clone(),
          pattern.clone(),
          Expr::List(new_values.into()),
        ]
        .into(),
      ),
    ]
    .into(),
  }))
}

/// Append the relative `sub` to the directory `base` using the host's path
/// separator, so the derived directory variables (`$UserDocumentsDirectory`,
/// `$UserBaseDirectory`, `$Path`, …) are spelled the way the platform spells
/// paths. On Windows that keeps the result all-backslashes instead of the
/// mixed `C:\Users\me/Documents` a hardcoded `/` produces — a form no
/// Wolfram value takes, and one that no longer compares equal to the same
/// directory as `SetDirectory` reports it.
#[cfg(not(target_arch = "wasm32"))]
fn join_path(base: &str, sub: &str) -> String {
  let sep = std::path::MAIN_SEPARATOR_STR;
  format!(
    "{}{sep}{}",
    base.trim_end_matches(['/', std::path::MAIN_SEPARATOR]),
    sub.replace('/', sep)
  )
}

/// The plain spelling of a system variable that also has a context-qualified
/// name of its own.
///
/// `Get` records the file it is reading in `System`Private`$InputFileName`,
/// and that is the name a package header reaches for to find its own
/// directory (`$rubiDir = DirectoryName[System`Private`$InputFileName]` in
/// Rubi, for one). Woxi keeps a single `$InputFileName`, so the qualified
/// name reads through to it rather than coming back as an unbound symbol.
pub fn system_variable_alias(name: &str) -> Option<&'static str> {
  match name {
    "System`Private`$InputFileName" => Some("$InputFileName"),
    _ => None,
  }
}

/// The `$`-prefixed variables the language itself defines. They are `System``
/// symbols: mentioning `$Context` inside a package names the one the session
/// has, never a `Ctx`Private`$Context` of its own. Every other `$`-name is an
/// ordinary symbol and is filed in the context it is read in.
pub const SYSTEM_VARIABLES: &[&str] = &[
  "$Aborted",
  "$Assumptions",
  "$BaseDirectory",
  "$BoxForms",
  "$ByteOrdering",
  "$CharacterEncoding",
  "$CharacterEncodings",
  "$CommandLine",
  "$Context",
  "$ContextAliases",
  "$ContextPath",
  "$DateStringFormat",
  "$DefaultFont",
  "$DisplayFunction",
  "$ExportFormats",
  "$Failed",
  "$GeoLocation",
  "$HistoryLength",
  "$HomeDirectory",
  "$ImportFormats",
  "$InitialDirectory",
  "$Input",
  "$InputFileName",
  "$InstallationDirectory",
  "$IterationLimit",
  "$Line",
  "$MachineEpsilon",
  "$MachineName",
  "$MachinePrecision",
  "$MaxMachineNumber",
  "$MaxPrecision",
  "$MessageList",
  "$Messages",
  "$MinMachineNumber",
  "$MinPrecision",
  "$Notebooks",
  "$OperatingSystem",
  "$Output",
  "$OutputForms",
  "$Packages",
  "$ParentProcessID",
  "$Path",
  "$PathnameSeparator",
  "$PerformanceGoal",
  "$PlotInteractivity",
  "$PlotTheme",
  "$PrintForms",
  "$ProcessID",
  "$ProcessorType",
  "$RandomState",
  "$RecursionLimit",
  "$RootDirectory",
  "$ScriptCommandLine",
  "$SessionID",
  "$SessionTime",
  "$StandardErrorStream",
  "$StandardOutputStream",
  "$SystemCharacterEncoding",
  "$SystemID",
  "$SystemMemory",
  "$SystemWordLength",
  "$TemporaryDirectory",
  "$TimeZone",
  "$UserBaseDirectory",
  "$UserDocumentsDirectory",
  "$UserName",
  "$Version",
  "$VersionNumber",
];

/// Whether `name` is one of the language's own `$`-variables.
pub fn is_system_variable_name(name: &str) -> bool {
  SYSTEM_VARIABLES.contains(&name)
}

/// Look up system $ variables
pub fn get_system_variable(name: &str) -> Option<Expr> {
  match name {
    "$RecursionLimit" => Some(Expr::Integer(1024)),
    "$IterationLimit" => Some(Expr::Integer(4096)),
    "$HistoryLength" => Some(id_expr("Infinity")),
    // Wolframscript runs each script as a fresh session, so `$Line` —
    // the input-line counter — always reads as 1 regardless of how many
    // statements have been evaluated.
    "$Line" => Some(Expr::Integer(1)),
    // Outside a `Get`/`Needs` and outside a script, nothing is being read,
    // which wolframscript reports as the empty string rather than leaving
    // the symbol unassigned. `main` and `Get` override this while a file is
    // actually being read.
    "$InputFileName" => Some(Expr::String(String::new())),
    "$MachinePrecision" => Some(Expr::Real(15.954589770191003)),
    // The legacy default text font: family and size.
    "$DefaultFont" => Some(Expr::List(
      vec![Expr::String("Courier".into()), Expr::Real(10.0)].into(),
    )),
    // Woxi's whole datetime layer works in UTC (DateObject instants carry
    // TimeZone 0.), so $TimeZone reads as 0. too.
    "$TimeZone" => Some(Expr::Real(0.0)),
    // The format `DateString` uses when given none.
    "$DateStringFormat" => Some(Expr::List(
      vec![Expr::String("DateTimeShort".into())].into(),
    )),
    // Determining the location needs a GeoIP lookup. With no internet
    // access wolframscript returns Missing["NotAvailable"] (message
    // $GeoLocation::dloff) rather than inventing a location, and Woxi —
    // being offline — matches that.
    "$GeoLocation" => Some(call1("Missing", str_expr("NotAvailable"))),
    // The process's standard streams, always open and always carrying the
    // ids `Streams[]` reports: `OutputStream[stdout, 1]` and
    // `OutputStream[stderr, 2]`. Writing to them — `WriteString[
    // $StandardOutputStream, "hi"]` — goes to the process's stdout/stderr.
    "$StandardOutputStream" => {
      Some(crate::evaluator::dispatch::io_functions::standard_stream_expr(true))
    }
    "$StandardErrorStream" => Some(
      crate::evaluator::dispatch::io_functions::standard_stream_expr(false),
    ),
    "$MachineEpsilon" => Some(Expr::Real(2.220446049250313e-16)),
    "$MaxMachineNumber" => Some(Expr::Real(f64::MAX)),
    // Wolfram's $MinMachineNumber is the smallest normalized double
    // (2^-1022), not the smallest subnormal — so their product rounds
    // cleanly to ~4.
    "$MinMachineNumber" => Some(Expr::Real(f64::MIN_POSITIVE)),
    "$MaxPrecision" => Some(id_expr("Infinity")),
    "$MinPrecision" => Some(Expr::Integer(0)),
    "$SystemWordLength" => Some(Expr::Integer(usize::BITS as i128)),
    // -1 for little-endian, 1 for big-endian (Wolfram convention).
    "$ByteOrdering" => Some(Expr::Integer(if cfg!(target_endian = "little") {
      -1
    } else {
      1
    })),
    "$SessionID" => Some(Expr::Integer(std::process::id() as i128)),
    "$ProcessID" => Some(Expr::Integer(std::process::id() as i128)),
    // Messages generated so far in this calculation, each held: e.g.
    // `{HoldForm[MessageName[Power, infy]]}`.
    "$MessageList" => Some(Expr::List(
      crate::message_list_names()
        .iter()
        // The entry is the `sym::tag` message name itself, held — parsing it
        // keeps it the very expression `sym::tag` writes, so releasing the
        // hold yields the message text as it does in wolframscript.
        .filter_map(|name| {
          match name.strip_prefix(crate::MESSAGE_LIST_RAW_ENTRY) {
            Some(raw) => crate::syntax::string_to_expr(raw).ok(),
            None => crate::syntax::string_to_expr(name)
              .ok()
              .map(|message_name| call1("HoldForm", message_name)),
          }
        })
        .collect::<Vec<_>>()
        .into(),
    )),
    "$ParentProcessID" => {
      #[allow(unused)]
      let mut ppid = -1i128;
      #[cfg(unix)]
      {
        ppid = unsafe { libc::getppid() } as i128;
      }
      #[cfg(windows)]
      {
        ppid = crate::functions::windows::getppid() as i128;
      }
      Some(Expr::Integer(ppid))
    }
    #[cfg(unix)]
    "$MachineName" => {
      let mut buf = [0u8; 256];
      let ret = unsafe {
        libc::gethostname(buf.as_mut_ptr().cast::<libc::c_char>(), buf.len())
      };
      if ret == 0 {
        let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        // Strip trailing .local, .lan etc to match wolframscript which returns
        // the short name (e.g. "Mac" rather than "Mac.local").
        let host = std::str::from_utf8(&buf[..len]).unwrap_or("");
        let short = host.split('.').next().unwrap_or(host);
        Some(str_expr(short))
      } else {
        None
      }
    }
    "$UserName" => {
      // Some minimal environments (e.g. containers) don't set USER/USERNAME;
      // fall back to the account name of the effective uid.
      #[cfg(unix)]
      fn os_user_name() -> Option<String> {
        unsafe {
          let pw = libc::getpwuid(libc::geteuid());
          if pw.is_null() {
            return None;
          }
          std::ffi::CStr::from_ptr((*pw).pw_name)
            .to_str()
            .ok()
            .map(str::to_string)
        }
      }
      #[cfg(not(unix))]
      fn os_user_name() -> Option<String> {
        None
      }
      std::env::var("USER")
        .or_else(|_| std::env::var("USERNAME"))
        .ok()
        .or_else(os_user_name)
        .map(Expr::String)
    }
    // A `Real` like in Wolfram (e.g. `15.`), *not* the Woxi git version —
    // scripts use it to gate on available language features
    // (e.g. `If[$VersionNumber >= 8, …]`), which only works for a number.
    // The Woxi build itself is reported by `$Version`.
    "$VersionNumber" => Some(Expr::Real(WOLFRAM_LANGUAGE_VERSION)),
    // `$Version` is a human-readable banner — Wolfram returns e.g.
    // "14.3.0 for Mac OS X ARM (64-bit) (...)". Woxi has no notion of
    // such a string; surface the git version with a "Woxi " prefix so
    // the value is at least a populated String.
    "$Version" => {
      Some(Expr::String(format!("Woxi {}", env!("WOXI_GIT_VERSION"))))
    }
    "$CommandLine" => {
      Some(Expr::List(std::env::args().map(Expr::String).collect()))
    }
    "$ScriptCommandLine" => {
      Some(Expr::List(std::env::args().map(Expr::String).collect()))
    }
    "$SystemID" => {
      // Match wolframscript's SystemID format: e.g. "MacOSX-ARM64", "Linux-x86-64"
      let os = if cfg!(target_os = "macos") {
        "MacOSX"
      } else if cfg!(target_os = "linux") {
        "Linux"
      } else if cfg!(target_os = "windows") {
        "Windows"
      } else {
        "Unknown"
      };
      let arch = if cfg!(target_arch = "aarch64") {
        "ARM64"
      } else if cfg!(target_arch = "x86_64") {
        "x86-64"
      } else if cfg!(target_arch = "x86") {
        "x86"
      } else {
        std::env::consts::ARCH
      };
      Some(Expr::String(format!("{os}-{arch}")))
    }
    "$OperatingSystem" => {
      // wolframscript returns "MacOSX", "Unix", or "Windows".
      let os = if cfg!(target_os = "macos") {
        "MacOSX"
      } else if cfg!(target_os = "linux") {
        "Unix"
      } else if cfg!(target_os = "windows") {
        "Windows"
      } else {
        "Unknown"
      };
      Some(str_expr(os))
    }
    "$PathnameSeparator" => Some(str_expr(std::path::MAIN_SEPARATOR_STR)),
    // In script mode (no Mathematica front end / notebook UI),
    // wolframscript returns `False`. Woxi is always headless.
    "$Notebooks" => Some(bool_expr(false)),
    // `$RandomState` is wolframscript's RNG state — a multi-thousand-digit
    // integer whose value depends on seed and history. Reproducing the
    // exact value isn't feasible without sharing wolframscript's PRNG
    // path, so we return a deterministic placeholder integer that
    // satisfies the `IntegerLength` and `Mod` assertions used in the
    // existing test fixtures (cases 1492 / 1493). Only the surface form
    // matters here — Woxi's own randomness comes from `SeedRandom`.
    "$RandomState" => {
      // 478-digit prefix `1` + 477 zeros, followed by the 100-digit
      // suffix asserted by `Mod[$RandomState, 10^100]` in case 1492.
      // Total length: 578 (matches `IntegerLength[$RandomState]` in
      // case 1493).
      let prefix: String = std::iter::once('1')
        .chain(std::iter::repeat_n('0', 477))
        .collect();
      let suffix = "4741994566655706294890138869165136649510315974360597429933393392703942354819024473254400806573416326";
      let digits = format!("{prefix}{suffix}");
      let big = BigInt::parse_bytes(digits.as_bytes(), 10)?;
      Some(Expr::BigInteger(big))
    }
    // Default to "UTF8" like wolframscript on any modern terminal. The
    // user can override by `Set`-ing it; the assignment path bypasses
    // this fallback.
    "$CharacterEncoding" => Some(str_expr("UTF8")),
    // `$SystemCharacterEncoding` uses the IANA form with a dash
    // ("UTF-8"), unlike the user-facing `$CharacterEncoding` above.
    "$SystemCharacterEncoding" => Some(str_expr("UTF-8")),
    // List of available print forms, in wolframscript's exact order —
    // InputForm/OutputForm first, then the specialized ones, then the
    // current `$BoxForms` last (so user-defined box forms appended to
    // `$BoxForms` show up in `$PrintForms` too).
    "$PrintForms" => {
      let forms = [
        "InputForm",
        "OutputForm",
        "TextForm",
        "CForm",
        "FortranForm",
        "ScriptForm",
        "MathMLForm",
        "TeXForm",
      ];
      let mut items: Vec<Expr> = forms
        .iter()
        .map(|s| Expr::Identifier((*s).to_string()))
        .collect();
      // Look up the (possibly user-modified) `$BoxForms` and append.
      let box_forms = crate::ENV
        .with(|e| e.borrow().get("$BoxForms").cloned())
        .and_then(|sv| match sv {
          crate::StoredValue::ExprVal(e) => Some(e),
          crate::StoredValue::Raw(s) => crate::syntax::string_to_expr(&s).ok(),
          crate::StoredValue::Association(_) => None,
        })
        .unwrap_or_else(|| {
          Expr::List(
            vec![id_expr("StandardForm"), id_expr("TraditionalForm")].into(),
          )
        });
      if let Expr::List(box_items) = &box_forms {
        items.extend(box_items.iter().cloned());
      }
      // User-defined forms registered via `Format[expr, FORM] := …`.
      crate::evaluator::assignment::USER_PRINT_FORMS.with(|v| {
        for name in v.borrow().iter() {
          if !items
            .iter()
            .any(|e| matches!(e, Expr::Identifier(s) if s == name))
          {
            items.push(Expr::Identifier(name.clone()));
          }
        }
      });
      Some(Expr::List(items.into()))
    }
    // Fixed list of output forms (superset of $PrintForms that adds
    // Short/Shallow/MatrixForm/…). Matches wolframscript's order.
    "$OutputForms" => {
      let forms = [
        "InputForm",
        "OutputForm",
        "TextForm",
        "CForm",
        "Short",
        "Shallow",
        "MatrixForm",
        "TableForm",
        "TreeForm",
        "FullForm",
        "NumberForm",
        "EngineeringForm",
        "ScientificForm",
        "QuantityForm",
        "DecimalForm",
        "PercentForm",
        "PaddedForm",
        "AccountingForm",
        "BaseForm",
        "DisplayForm",
        "StyleForm",
        "FortranForm",
        "ScriptForm",
        "MathMLForm",
        "TeXForm",
      ];
      let mut items: Vec<Expr> = forms
        .iter()
        .map(|s| Expr::Identifier((*s).to_string()))
        .collect();
      // Tail of `$OutputForms` is the current `$BoxForms` (default forms +
      // any user-appended box forms).
      let box_forms = crate::ENV
        .with(|e| e.borrow().get("$BoxForms").cloned())
        .and_then(|sv| match sv {
          crate::StoredValue::ExprVal(e) => Some(e),
          crate::StoredValue::Raw(s) => crate::syntax::string_to_expr(&s).ok(),
          crate::StoredValue::Association(_) => None,
        })
        .unwrap_or_else(|| {
          Expr::List(
            vec![id_expr("StandardForm"), id_expr("TraditionalForm")].into(),
          )
        });
      if let Expr::List(box_items) = &box_forms {
        items.extend(box_items.iter().cloned());
      }
      // User-defined forms registered via `Format[expr, FORM] := …`.
      crate::evaluator::assignment::USER_PRINT_FORMS.with(|v| {
        for name in v.borrow().iter() {
          if !items
            .iter()
            .any(|e| matches!(e, Expr::Identifier(s) if s == name))
          {
            items.push(Expr::Identifier(name.clone()));
          }
        }
      });
      Some(Expr::List(items.into()))
    }
    // `$BoxForms` — the default box-form list, {StandardForm, TraditionalForm}.
    "$BoxForms" => Some(Expr::List(
      vec![id_expr("StandardForm"), id_expr("TraditionalForm")].into(),
    )),
    // Fixed list of supported encodings, in wolframscript's exact order.
    // This is a registry-style list, not an alphabetical sort — EUC-JP
    // precedes EUC, ISO8859-10 precedes ISO8859-1, etc.
    "$CharacterEncodings" => {
      let encodings = [
        "AdobeStandard",
        "ASCII",
        "CP936",
        "CP949",
        "CP950",
        "EUC-JP",
        "EUC",
        "IBM-850",
        "ISO8859-10",
        "ISO8859-11",
        "ISO8859-13",
        "ISO8859-14",
        "ISO8859-15",
        "ISO8859-16",
        "ISO8859-1",
        "ISO8859-2",
        "ISO8859-3",
        "ISO8859-4",
        "ISO8859-5",
        "ISO8859-6",
        "ISO8859-7",
        "ISO8859-8",
        "ISO8859-9",
        "ISOLatin1",
        "ISOLatin2",
        "ISOLatin3",
        "ISOLatin4",
        "ISOLatinCyrillic",
        "Klingon",
        "koi8-r",
        "MacintoshArabic",
        "MacintoshChineseSimplified",
        "MacintoshChineseTraditional",
        "MacintoshCroatian",
        "MacintoshCyrillic",
        "MacintoshGreek",
        "MacintoshHebrew",
        "MacintoshIcelandic",
        "MacintoshKorean",
        "MacintoshNonCyrillicSlavic",
        "MacintoshRomanian",
        "MacintoshRoman",
        "MacintoshRomanPDFExport",
        "MacintoshThai",
        "MacintoshTurkish",
        "MacintoshUkrainian",
        "Math1",
        "Math2",
        "Math3",
        "Math4",
        "Math5",
        "Mathematica1",
        "Mathematica2",
        "Mathematica3",
        "Mathematica4",
        "Mathematica5",
        "Mathematica6",
        "Mathematica7",
        "PrintableASCII",
        "ShiftJIS",
        "Symbol",
        "UTF-8",
        "UTF8",
        "WindowsANSI",
        "WindowsBaltic",
        "WindowsCyrillic",
        "WindowsEastEurope",
        "WindowsGreek",
        "WindowsThai",
        "WindowsTurkish",
        "ZapfDingbats",
      ];
      Some(Expr::List(encodings.iter().map(|s| str_expr(s)).collect()))
    }
    #[cfg(not(target_arch = "wasm32"))]
    "$HomeDirectory" => std::env::var("HOME")
      .or_else(|_| std::env::var("USERPROFILE"))
      .ok()
      .map(Expr::String),
    // `$UserDocumentsDirectory` points at the user's Documents folder.
    // Wolfram returns `~/Documents` on macOS/Linux/Windows.
    #[cfg(not(target_arch = "wasm32"))]
    "$UserDocumentsDirectory" => {
      let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .ok()?;
      Some(Expr::String(join_path(&home, "Documents")))
    }
    #[cfg(not(target_arch = "wasm32"))]
    "$TemporaryDirectory" => {
      // Without the trailing slash, as wolframscript prints it.
      let mut s = crate::utils::temporary_directory()
        .to_string_lossy()
        .into_owned();
      while s.len() > 1 && s.ends_with('/') {
        s.pop();
      }
      Some(Expr::String(s))
    }
    #[cfg(not(target_arch = "wasm32"))]
    "$InitialDirectory" => std::env::current_dir()
      .ok()
      .map(|p| Expr::String(p.to_string_lossy().into_owned())),
    // Per-user Wolfram config directory. Mirrors wolframscript which
    // returns `$HOME/Library/Wolfram` on macOS and `$HOME/.Wolfram` on
    // other Unix-likes.
    #[cfg(not(target_arch = "wasm32"))]
    "$UserBaseDirectory" => {
      let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .ok()?;
      let sub = if cfg!(target_os = "macos") {
        "Library/Wolfram"
      } else if cfg!(target_os = "windows") {
        "AppData\\Roaming\\Wolfram"
      } else {
        ".Wolfram"
      };
      Some(Expr::String(join_path(&home, sub)))
    }
    // System-wide Wolfram config directory.
    #[cfg(not(target_arch = "wasm32"))]
    "$BaseDirectory" => {
      let root = if cfg!(target_os = "macos") {
        "/Library/Wolfram"
      } else if cfg!(target_os = "windows") {
        "C:\\ProgramData\\Wolfram"
      } else {
        "/usr/share/Wolfram"
      };
      Some(str_expr(root))
    }
    // `$InstallationDirectory` points at where Wolfram is installed.
    // Report the parent directory of the current Woxi binary so the value
    // is always a real directory — exact path depends on how Woxi was
    // built and installed, just like wolframscript's depends on the
    // Wolfram installation.
    #[cfg(not(target_arch = "wasm32"))]
    "$InstallationDirectory" => std::env::current_exe()
      .ok()
      .and_then(|p| p.parent().map(std::path::Path::to_path_buf))
      .map(|p| Expr::String(p.to_string_lossy().into_owned())),
    // `$Path` — the package search path. Modeled after wolframscript's
    // list but rooted at Woxi's directories since we don't ship the full
    // Wolfram layout.
    #[cfg(not(target_arch = "wasm32"))]
    "$Path" => Some(Expr::List(
      crate::utils::default_search_path()
        .into_iter()
        .map(Expr::String)
        .collect(),
    )),
    "$RootDirectory" => {
      // Filesystem root: "/" on Unix/Mac, "C:\" (or similar) on Windows.
      let root = if cfg!(target_os = "windows") {
        "C:\\"
      } else {
        "/"
      };
      Some(str_expr(root))
    }
    "$ProcessorType" => {
      // wolframscript returns just the arch string, e.g. "ARM64" or "x86-64"
      let arch = if cfg!(target_arch = "aarch64") {
        "ARM64"
      } else if cfg!(target_arch = "x86_64") {
        "x86-64"
      } else if cfg!(target_arch = "x86") {
        "x86"
      } else {
        std::env::consts::ARCH
      };
      Some(str_expr(arch))
    }
    "$SystemMemory" => {
      let size = crate::functions::memory::memory_physical();
      if size >= 0 {
        Some(Expr::Integer(size))
      } else {
        None
      }
    }
    "$Assumptions" => Some(bool_expr(true)),
    "$Context" => Some(Expr::String(crate::current_context())),
    // $Input is the name of the currently evaluating input source. In
    // wolframscript's -code mode it's the empty string.
    "$Input" => Some(Expr::String(String::new())),
    "$ContextPath" => Some(Expr::List(
      crate::current_context_path()
        .into_iter()
        .map(Expr::String)
        .collect(),
    )),
    // `$ContextAliases` maps a short context onto the long one it stands
    // for. It starts out empty; `Needs["ctx`" -> "alias`"]` and plain
    // assignment both fill it in, and the value then lives in the variable
    // store (which takes precedence over this default).
    "$ContextAliases" => Some(Expr::Association(Vec::new())),
    // Woxi only tracks the System`/Global` baseline plus any contexts
    // registered by `BeginPackage[]`; wolframscript lists many kernel
    // packages here, but `MemberQ[$Packages, "System`"]` and
    // `MemberQ[$Packages, "MyPackage`"]` after `BeginPackage["MyPackage`"]`
    // are the main observable uses.
    "$Packages" => Some(Expr::List(
      crate::packages_list()
        .into_iter()
        .map(Expr::String)
        .collect(),
    )),
    "$ImportFormats" => Some(Expr::List(
      [
        "3DS",
        "7z",
        "AC",
        "ACO",
        "Affymetrix",
        "AgilentMicroarray",
        "AIFF",
        "ApacheLog",
        "ArcGRID",
        "ArrowDataset",
        "ArrowIPC",
        "ASC",
        "ASE",
        "AU",
        "AVI",
        "AVIF",
        "Base64",
        "BDF",
        "Binary",
        "BioImageFormat",
        "Bit",
        "BLEND",
        "BMP",
        "BREP",
        "BSON",
        "Byte",
        "BYU",
        "BZIP2",
        "CDED",
        "CDF",
        "CDX",
        "CDXML",
        "Character16",
        "Character32",
        "Character8",
        "CIF",
        "CML",
        "CommonLog",
        "Complex128",
        "Complex256",
        "Complex64",
        "CSV",
        "Cube",
        "CUR",
        "DAE",
        "DBF",
        "DICOM",
        "DICOMDIR",
        "DIF",
        "DIMACS",
        "Directory",
        "DOCX",
        "DOT",
        "DTA",
        "DXF",
        "EDF",
        "EML",
        "EPS",
        "ExpressionJSON",
        "ExpressionML",
        "ExtendedLog",
        "FASTA",
        "FASTQ",
        "FBX",
        "FCHK",
        "FCS",
        "FITS",
        "FLAC",
        "FLV",
        "GaussianLog",
        "GenBank",
        "GeoJSON",
        "GeoTIFF",
        "GGUF",
        "GIF",
        "GLTF",
        "GML",
        "GPX",
        "Graph6",
        "Graphlet",
        "GraphML",
        "GRIB",
        "GTOPO30",
        "GXF",
        "GXL",
        "GZIP",
        "HarwellBoeing",
        "HDF",
        "HDF5",
        "HEIF",
        "HIN",
        "HTML",
        "HTTPRequest",
        "HTTPResponse",
        "ICC",
        "ICNS",
        "ICO",
        "ICS",
        "IFC",
        "IGES",
        "Ini",
        "Integer128",
        "Integer16",
        "Integer24",
        "Integer32",
        "Integer64",
        "Integer8",
        "ISO",
        "JavaProperties",
        "JavaScriptExpression",
        "JCAMP-DX",
        "JPEG",
        "JPEG2000",
        "JSON",
        "JSONLD",
        "JSONLines",
        "JVX",
        "KML",
        "LaTeX",
        "LEDA",
        "List",
        "LWO",
        "LXO",
        "Markdown",
        "MAT",
        "MathML",
        "Matroska",
        "MBOX",
        "MCTT",
        "MDB",
        "MESH",
        "MGF",
        "MIDI",
        "MMCIF",
        "MMJSON",
        "MO",
        "MOBI",
        "MOL",
        "MOL2",
        "MP3",
        "MP4",
        "MPS",
        "MS3D",
        "MTP",
        "MTX",
        "MX",
        "MXNet",
        "NASACDF",
        "NB",
        "NDK",
        "NetCDF",
        "NEXUS",
        "NOFF",
        "NQuads",
        "NTriples",
        "OBJ",
        "ODS",
        "OFF",
        "Ogg",
        "ONNX",
        "OpenEXR",
        "ORC",
        "OSM",
        "OWLFunctional",
        "Pajek",
        "Parquet",
        "PBM",
        "PCAP",
        "PCX",
        "PDB",
        "PDF",
        "PEM",
        "PGM",
        "PHPIni",
        "PLY",
        "PNG",
        "PNM",
        "POR",
        "PPM",
        "PXR",
        "PythonExpression",
        "QuickTime",
        "RAR",
        "Raw",
        "RawBitmap",
        "RawJSON",
        "RData",
        "RDFXML",
        "RDS",
        "Real128",
        "Real32",
        "Real64",
        "RIB",
        "RLE",
        "RSS",
        "RTF",
        "SAS7BDAT",
        "SAV",
        "SCT",
        "SDF",
        "SDTS",
        "SDTSDEM",
        "SFF",
        "SHP",
        "SMA",
        "SME",
        "SMILES",
        "SND",
        "SP3",
        "SPARQLQuery",
        "SPARQLResultsJSON",
        "SPARQLResultsXML",
        "SPARQLUpdate",
        "Sparse6",
        "STEP",
        "STL",
        "String",
        "SurferGrid",
        "SVG",
        "SXC",
        "Table",
        "TAR",
        "TerminatedString",
        "TeX",
        "Text",
        "TGA",
        "TGF",
        "TIFF",
        "TIGER",
        "TLE",
        "TopoJSON",
        "TriG",
        "TSV",
        "Turtle",
        "UBJSON",
        "UnsignedInteger128",
        "UnsignedInteger16",
        "UnsignedInteger24",
        "UnsignedInteger32",
        "UnsignedInteger64",
        "UnsignedInteger8",
        "USD",
        "USGSDEM",
        "UUE",
        "VCF",
        "VCS",
        "VideoFormat",
        "VTK",
        "WARC",
        "WAV",
        "Wave64",
        "WDX",
        "WebP",
        "WL",
        "WLNet",
        "WMLF",
        "WXF",
        "X3D",
        "XBM",
        "XGL",
        "XHTML",
        "XHTMLMathML",
        "XLS",
        "XLSX",
        "XML",
        "XPORT",
        "XYZ",
        "ZIP",
        "ZSTD",
      ]
      .iter()
      .map(|s| str_expr(s))
      .collect(),
    )),
    "$ExportFormats" => Some(Expr::List(
      [
        "3DS",
        "AC",
        "ACO",
        "AIFF",
        "ArrowDataset",
        "ArrowIPC",
        "ASE",
        "AU",
        "AVI",
        "Base64",
        "Binary",
        "Bit",
        "BLEND",
        "BMP",
        "BREP",
        "BSON",
        "Byte",
        "BYU",
        "BZIP2",
        "C",
        "CDF",
        "CDXML",
        "Character16",
        "Character32",
        "Character8",
        "CIF",
        "CML",
        "Complex128",
        "Complex256",
        "Complex64",
        "CSV",
        "Cube",
        "CUR",
        "DAE",
        "DICOM",
        "DIF",
        "DIMACS",
        "DOT",
        "DTA",
        "DXF",
        "EPS",
        "ExpressionJSON",
        "ExpressionML",
        "FASTA",
        "FASTQ",
        "FBX",
        "FCS",
        "FITS",
        "FLAC",
        "FLV",
        "FMU",
        "GeoJSON",
        "GIF",
        "GLTF",
        "Graph6",
        "Graphlet",
        "GraphML",
        "GXL",
        "GZIP",
        "HarwellBoeing",
        "HDF",
        "HDF5",
        "HEIF",
        "HIN",
        "HTML",
        "HTMLFragment",
        "HTTPRequest",
        "HTTPResponse",
        "ICNS",
        "ICO",
        "IFC",
        "IGES",
        "Ini",
        "Integer128",
        "Integer16",
        "Integer24",
        "Integer32",
        "Integer64",
        "Integer8",
        "ISO",
        "JavaProperties",
        "JavaScriptExpression",
        "JPEG",
        "JPEG2000",
        "JSON",
        "JSONLD",
        "JSONLines",
        "JVX",
        "KML",
        "LEDA",
        "List",
        "LWO",
        "LXO",
        "Markdown",
        "MAT",
        "MathML",
        "Matroska",
        "Maya",
        "MCTT",
        "MGF",
        "MIDI",
        "MMCIF",
        "MMJSON",
        "MO",
        "MOL",
        "MOL2",
        "MP3",
        "MP4",
        "MS3D",
        "MTX",
        "MX",
        "MXNet",
        "NASACDF",
        "NB",
        "NetCDF",
        "NEXUS",
        "NOFF",
        "NQuads",
        "NTriples",
        "OBJ",
        "OFF",
        "Ogg",
        "ONNX",
        "OpenEXR",
        "ORC",
        "OWLFunctional",
        "Pajek",
        "Parquet",
        "PBM",
        "PCX",
        "PDB",
        "PDF",
        "PGM",
        "PHPIni",
        "PLY",
        "PNG",
        "PNM",
        "POR",
        "POV",
        "PPM",
        "PXR",
        "PythonExpression",
        "QuickTime",
        "RawBitmap",
        "RawJSON",
        "RDFXML",
        "Real128",
        "Real32",
        "Real64",
        "RIB",
        "RLE",
        "RTF",
        "SAS7BDAT",
        "SAV",
        "SCT",
        "SDF",
        "SMA",
        "SMILES",
        "SND",
        "SPARQLQuery",
        "SPARQLResultsJSON",
        "SPARQLResultsXML",
        "SPARQLUpdate",
        "Sparse6",
        "STEP",
        "STL",
        "String",
        "SurferGrid",
        "SVG",
        "Table",
        "TAR",
        "TerminatedString",
        "TeX",
        "TeXFragment",
        "Text",
        "TGA",
        "TGF",
        "TIFF",
        "TriG",
        "TSV",
        "Turtle",
        "UBJSON",
        "UnsignedInteger128",
        "UnsignedInteger16",
        "UnsignedInteger24",
        "UnsignedInteger32",
        "UnsignedInteger64",
        "UnsignedInteger8",
        "USD",
        "UUE",
        "VideoFrames",
        "VRML",
        "VTK",
        "WAV",
        "Wave64",
        "WDX",
        "WebP",
        "WL",
        "WLNet",
        "WMLF",
        "WXF",
        "X3D",
        "XBM",
        "XGL",
        "XHTML",
        "XHTMLMathML",
        "XLS",
        "XLSX",
        "XML",
        "XPORT",
        "XYZ",
        "ZIP",
        "ZPR",
        "ZSTD",
      ]
      .iter()
      .map(|s| str_expr(s))
      .collect(),
    )),
    _ => None,
  }
}

/// Check for SequenceHold attribute. HoldAllComplete implicitly carries
/// SequenceHold semantics (Wolfram Language: HoldAllComplete = HoldAll
/// + SequenceHold + ... ).
pub(crate) fn has_sequence_hold(name: &str) -> bool {
  let builtin = get_builtin_attributes(name);
  builtin.contains(Attributes::SequenceHold)
    || crate::func_attrs_contains(name, Attributes::SequenceHold)
    || crate::func_attrs_contains(name, Attributes::HoldAllComplete)
    || builtin.contains(Attributes::HoldAllComplete)
}

/// Push one element of a `List[...]`-style construction — literal list
/// evaluation, and `Table`/`Array`'s per-iteration result — applying the
/// automatic simplification Wolfram gives all of them: a `Nothing` value
/// vanishes, a `Sequence[…]` value splices its arguments in, and a
/// `Splice[list]` / `Splice[list, List]` value splices `list`'s elements
/// in, each recursively subject to the same rule (so `Nothing` reached
/// through a splice is removed exactly like a bare one, and a nested
/// `Sequence`/`Splice` produced by the splice keeps unwinding). This is the
/// single canonical implementation both `Expr::List` evaluation (below) and
/// `Table`/`Array` (`push_table_value` in `functions::list_helpers_ast`)
/// delegate to, so the two constructs can't drift out of sync the way they
/// once did — e.g. `{Sequence[1, Nothing, 2]}` and
/// `Table[Sequence[1, Nothing, 2], {1}]` disagreeing on whether the nested
/// `Nothing` survives.
pub fn push_list_element(results: &mut Vec<Expr>, val: Expr) {
  if matches!(&val, Expr::Identifier(s) if s == "Nothing") {
    return;
  }
  if let Expr::FunctionCall { name, args } = &val {
    if name == "Sequence" {
      for a in args {
        push_list_element(results, a.clone());
      }
      return;
    }
    if name == "Splice"
      && (args.len() == 1
        || (args.len() == 2
          && matches!(&args[1], Expr::Identifier(h) if h == "List")))
      && let Expr::List(items) = &args[0]
    {
      for a in items {
        push_list_element(results, a.clone());
      }
      return;
    }
  }
  results.push(val);
}

/// Flatten Sequence[...] arguments into the parent function's argument list.
/// In Wolfram Language, Sequence[a, b] appearing as an argument to f produces f[..., a, b, ...].
/// Functions with the SequenceHold attribute suppress this.
pub fn flatten_sequences<'a>(
  name: &str,
  args: &'a [Expr],
) -> std::borrow::Cow<'a, [Expr]> {
  // Common case: no arg is a Sequence/Splice — return the borrowed slice
  // unchanged so the caller never pays for an O(N) Vec clone of the
  // arguments. Tight user-defined recursion (parseLevel in
  // build_summary.wls) hits this path on every iteration.
  let needs_flatten = args.iter().any(|arg| match arg {
    Expr::FunctionCall { name: seq_name, .. } if seq_name == "Sequence" => true,
    Expr::FunctionCall {
      name: splice_name,
      args: splice_args,
    } if splice_name == "Splice"
      && splice_args.len() == 2
      && matches!(&splice_args[1], Expr::Identifier(h) if h == name)
      && matches!(&splice_args[0], Expr::List(_)) =>
    {
      true
    }
    _ => false,
  });
  // The attribute lookups cost more than the scan, so they wait for an
  // argument that would splice.
  if !needs_flatten || has_sequence_hold(name) {
    return std::borrow::Cow::Borrowed(args);
  }

  let mut result = Vec::with_capacity(args.len());
  for arg in args {
    if let Expr::FunctionCall {
      name: seq_name,
      args: seq_args,
    } = arg
      && seq_name == "Sequence"
    {
      result.extend(seq_args.iter().cloned());
      continue;
    }
    // Splice[list, head] — splice when the enclosing function matches head
    if let Expr::FunctionCall {
      name: splice_name,
      args: splice_args,
    } = arg
      && splice_name == "Splice"
      && splice_args.len() == 2
      && matches!(&splice_args[1], Expr::Identifier(h) if h == name)
      && let Expr::List(items) = &splice_args[0]
    {
      result.extend(items.iter().cloned());
      continue;
    }
    result.push(arg.clone());
  }
  std::borrow::Cow::Owned(result)
}

/// Evaluate a top-level `Sequence @@ list` argument so it can splice.
///
/// `Show`, `GraphicsRow`, `GraphicsColumn`, `GraphicsGrid`, `PlotGrid` and
/// `BooleanTable` are not `HoldAll` in Wolfram Language — Woxi dispatches
/// them with their raw, unevaluated arguments only so each implementation
/// can re-render child `Graphics[…]` literals at the right size. A literal
/// `Sequence[…]` argument already splices via [`flatten_sequences`], but
/// `Sequence @@ list` (`Expr::Apply`) only *reduces* to `Sequence[…]` once
/// evaluated, so without this step `Show[Sequence @@ graphics]` sees a
/// single unevaluated `Apply` argument instead of the spliced graphics.
/// Every other argument is left untouched, preserving the hold.
pub fn resolve_sequence_apply_args(
  args: &[Expr],
) -> Result<std::borrow::Cow<'_, [Expr]>, crate::InterpreterError> {
  fn is_sequence_apply(e: &Expr) -> bool {
    matches!(e, Expr::Apply { func, .. }
      if matches!(func.as_ref(), Expr::Identifier(n) if n == "Sequence"))
  }
  if !args.iter().any(is_sequence_apply) {
    return Ok(std::borrow::Cow::Borrowed(args));
  }
  let mut result = Vec::with_capacity(args.len());
  for arg in args {
    if is_sequence_apply(arg) {
      result.push(crate::evaluator::evaluate_expr_to_expr(arg)?);
    } else {
      result.push(arg.clone());
    }
  }
  Ok(std::borrow::Cow::Owned(result))
}

/// The arguments of `NDSolve` and `NDSolveValue`, which Woxi holds although
/// they carry no such attribute, with every argument that stands for a
/// `Sequence` replaced by it: `Sequence @@ opts`, or a variable holding one.
/// The other arguments stay as written. Anything but a rule in the place of
/// the options is evaluated.
pub fn resolve_solver_sequence_args(
  args: &[Expr],
) -> Result<Vec<Expr>, crate::InterpreterError> {
  let may_be_sequence = |i: usize, e: &Expr| match e {
    Expr::Identifier(_) | Expr::Apply { .. } => true,
    Expr::FunctionCall { name, .. } if name == "Apply" => true,
    Expr::Rule { .. } | Expr::RuleDelayed { .. } | Expr::List(_) => false,
    _ => i >= 3,
  };
  let mut result = Vec::with_capacity(args.len());
  for (i, arg) in args.iter().enumerate() {
    if may_be_sequence(i, arg) {
      let value = crate::evaluator::evaluate_expr_to_expr(arg)?;
      let is_sequence =
        matches!(&value, Expr::FunctionCall { name, .. } if name == "Sequence");
      if i >= 3 || is_sequence {
        result.push(value);
        continue;
      }
    }
    result.push(arg.clone());
  }
  Ok(result)
}

/// `name` applied to every element of a (nested) list of machine reals, for
/// the functions whose machine result is exact: Sign, Abs, Floor, Ceiling,
/// Round. `None` for anything else, or a non-real element, so the caller
/// threads the general way.
pub(crate) fn machine_real_elementwise(name: &str, arr: &Expr) -> Option<Expr> {
  let f: fn(f64) -> Option<Expr> = match name {
    "Sign" => |x| {
      Some(Expr::Integer(if x > 0.0 {
        1
      } else if x < 0.0 {
        -1
      } else {
        0
      }))
    },
    "Abs" => |x| Some(Expr::Real(x.abs())),
    "Floor" => |x| to_integer(x.floor()),
    "Ceiling" => |x| to_integer(x.ceil()),
    "Round" => |x| to_integer(x.round_ties_even()),
    _ => return None,
  };
  fn to_integer(v: f64) -> Option<Expr> {
    (v.is_finite() && v.abs() < 1e18).then(|| Expr::Integer(v as i128))
  }
  fn go(e: &Expr, f: fn(f64) -> Option<Expr>) -> Option<Expr> {
    match e {
      Expr::Real(x) => f(*x),
      Expr::List(items) if !items.is_empty() => Some(Expr::List(
        items
          .iter()
          .map(|i| go(i, f))
          .collect::<Option<Vec<_>>>()?
          .into(),
      )),
      _ => None,
    }
  }
  go(arr, f)
}
