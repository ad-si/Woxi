//! Messages about arguments that a function cannot use, for calls that stay
//! unevaluated.

use crate::functions::math_ast::try_eval_to_f64;
use crate::helpers::unevaluated;
use crate::syntax::{Expr, format_message_slots};

/// The type names `IntegerName` knows, besides languages.
const INTEGER_NAME_TYPES: &[&str] = &[
  "Words",
  "Cardinal",
  "Ordinal",
  "Year",
  "DigitsWords",
  "Approximate",
];

/// The languages in which `IntegerName` spells numbers.
const INTEGER_NAME_LANGUAGES: &[&str] = &[
  "Arabic",
  "Bulgarian",
  "Catalan",
  "Chinese",
  "Croatian",
  "Czech",
  "Danish",
  "Dutch",
  "English",
  "Esperanto",
  "Estonian",
  "Finnish",
  "French",
  "Galician",
  "German",
  "Greek",
  "Hebrew",
  "Hindi",
  "Hungarian",
  "Icelandic",
  "Indonesian",
  "Italian",
  "Japanese",
  "Korean",
  "Latin",
  "Latvian",
  "Lithuanian",
  "Malay",
  "Norwegian",
  "Persian",
  "Polish",
  "Portuguese",
  "Romanian",
  "Russian",
  "Serbian",
  "Slovak",
  "Slovenian",
  "Spanish",
  "Swedish",
  "Thai",
  "Turkish",
  "Ukrainian",
  "Vietnamese",
  "Welsh",
];

/// The message about the arguments of `name[args…]`, if they are none the
/// function takes.
pub(super) fn argument_message(name: &str, args: &[Expr]) -> Option<String> {
  let call = || unevaluated(name, args);
  let symbol = |e: &Expr| matches!(e, Expr::Identifier(_) | Expr::Constant(_));
  match (name, args) {
    ("IntegerName", [number, kind])
      if crate::functions::predicate_ast::is_numeric_q(number)
        || matches!(number, Expr::List(_)) =>
    {
      let kinds = match kind {
        Expr::List(items) => items.to_vec(),
        one => vec![one.clone()],
      };
      let bad = kinds.iter().find(|k| {
        !matches!(k, Expr::String(s)
          if INTEGER_NAME_TYPES.contains(&s.as_str())
            || INTEGER_NAME_LANGUAGES.contains(&s.as_str()))
          && !matches!(k, Expr::FunctionCall { name, .. } if name == "Entity")
      })?;
      Some(format_message_slots(
        "IntegerName::inputs: {} is not a valid type.",
        &[bad],
      ))
    }
    ("PadeApproximant", [_, Expr::List(spec)]) if spec.len() == 3 => {
      if crate::functions::calculus_ast::is_invalid_variable(&spec[0]) {
        return Some(format_message_slots(
          "PadeApproximant::ivar: {} is not a valid variable.",
          &[&spec[0]],
        ));
      }
      matches!(&spec[2], Expr::Integer(n) if *n < 0).then(|| {
        format_message_slots(
          "PadeApproximant::intnm: Non-negative machine-sized integer \
           expected at position 3 in {}.",
          &[&args[1]],
        )
      })
    }
    ("Div", [field @ Expr::List(parts), Expr::List(vars), _chart])
      if !parts.is_empty()
        && !parts.iter().any(|p| matches!(p, Expr::List(_)))
        && !vars.is_empty()
        && parts.len() != vars.len() =>
    {
      Some(format_message_slots(
        &format!(
          "Div::ndimv: There is no {}-dimensional divergence for the \
           {}-dimensional vector {{}}.",
          vars.len(),
          parts.len()
        ),
        &[field],
      ))
    }
    ("BellY", [matrix @ Expr::List(rows)]) => {
      let width = |r: &Expr| match r {
        Expr::List(row) => Some(row.len()),
        _ => None,
      };
      let first = rows.first().and_then(width);
      let is_matrix = first.is_some() && rows.iter().all(|r| width(r) == first);
      (!is_matrix).then(|| {
        format_message_slots(
          "BellY::mat: Argument {} at position 1 is not a matrix.",
          &[matrix],
        )
      })
    }
    (
      "LinearModelFit" | "NonlinearModelFit",
      [data @ Expr::List(points), ..],
    ) if args.len() > 3 && !points.is_empty() => {
      let weights = args[3..].iter().find_map(|o| match o {
        Expr::Rule {
          pattern,
          replacement,
        } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Weights") => {
          Some((o, replacement.as_ref()))
        }
        _ => None,
      })?;
      let (option, Expr::List(values)) = weights else {
        return None;
      };
      let Expr::List(points) = data else {
        return None;
      };
      (values.len() != points.len()).then(|| {
        format_message_slots(
          &format!(
            "{name}::wtsln: The number of weights {} specified by {{}} is \
             not the same as the number of data points {}.",
            values.len(),
            points.len()
          ),
          &[option],
        )
      })
    }
    ("StringTake" | "StringDrop", [Expr::String(_) | Expr::List(_), spec])
      if string_part_expected(spec) =>
    {
      let (tag, or_list) = if name == "StringTake" {
        ("mseqs", " or a list of sequence specifications")
      } else {
        ("seqs", "")
      };
      Some(format_message_slots(
        &format!(
          "{name}::{tag}: Sequence specification (+n, -n, {{+n}}, {{-n}}, \
           {{m, n}} or {{m, n, s}}){or_list} expected at position 2 in {{}}."
        ),
        &[&call()],
      ))
    }
    (
      "StringReplace" | "StringCases" | "StringPosition" | "StringCount",
      [_, _, count, ..],
    ) if !matches!(count, Expr::Integer(n) if *n >= 0)
      && !matches!(count, Expr::Identifier(s) if s == "Infinity")
      && !super::arg_count::is_option_arg(count)
      && (name != "StringCount" || args.len() == 3) =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::innf: Non-negative integer or Infinity expected at \
           position 3 in {{}}."
        ),
        &[&call()],
      ))
    }
    ("StringSplit", [_, _, count, ..])
      if !matches!(count, Expr::Integer(n) if *n > 0)
        && !matches!(count, Expr::Identifier(s)
          if matches!(s.as_str(), "All" | "Automatic" | "Infinity"))
        && !super::arg_count::is_option_arg(count) =>
    {
      Some(format_message_slots(
        "StringSplit::slen: Positive integer, All or Automatic expected at \
         position 3 in {}.",
        &[&call()],
      ))
    }
    ("ArcCurvature" | "FrenetSerretSystem", [curve @ Expr::List(_), var])
      if matches!(var, Expr::Identifier(v)
        if !crate::functions::polynomial_ast::contains_var(curve, v)) =>
    {
      Some(format_message_slots(
        &format!("{name}::sing: Input curve {{}} is singular."),
        &[curve],
      ))
    }
    ("SetAccuracy", [_, accuracy])
      if symbol(accuracy)
        && !matches!(accuracy, Expr::Identifier(s) | Expr::Constant(s)
          if s == "Infinity" || s == "MachinePrecision")
        && try_eval_to_f64(accuracy).is_none() =>
    {
      Some(format_message_slots(
        "SetAccuracy::accbd: Requested accuracy {} is not a real number \
         within the allowable range.",
        &[accuracy],
      ))
    }
    (
      "GroupOrbits" | "GroupOrder" | "GroupElements",
      [
        Expr::FunctionCall {
          name: group,
          args: g,
        },
        ..,
      ],
    ) if group == "PermutationGroup" => {
      let Some(Expr::List(generators)) = g.first() else {
        return None;
      };
      let bad = generators.iter().find(|p| {
        !matches!(p, Expr::List(_))
          && !matches!(p, Expr::FunctionCall { name, .. }
            if name == "Cycles")
      })?;
      Some(format_message_slots(
        &format!("{name}::perm: {{}} is not a valid permutation."),
        &[bad],
      ))
    }
    ("BooleanFunction", [spec, count]) if !matches!(count, Expr::List(_)) => {
      let index = matches!(spec, Expr::Integer(_) | Expr::BigInteger(_));
      let valid = matches!(count, Expr::Integer(n) if *n >= 0)
        && (index || matches!(spec, Expr::List(_)));
      (!valid).then(|| {
        format_message_slots(
          "BooleanFunction::bspec: {} is not a valid BooleanFunction \
           specification.",
          &[&call()],
        )
      })
    }
    ("BSplineBasis", [Expr::List(spec), _, ..]) if spec.len() == 2 => {
      let Expr::List(knots) = &spec[1] else {
        return None;
      };
      let values: Vec<Option<f64>> =
        knots.iter().map(try_eval_to_f64).collect();
      let numeric = knots.iter().zip(&values).any(|(k, v)| {
        v.is_none() && crate::functions::predicate_ast::is_numeric_q(k)
      });
      let decreasing = values
        .windows(2)
        .any(|w| matches!(w, [Some(a), Some(b)] if a > b));
      (numeric || decreasing).then(|| {
        format_message_slots(
          "BSplineBasis::knotsdec: Knot sequence {} should be a \
           non-decreasing sequence of real numbers.",
          &[&spec[1]],
        )
      })
    }
    ("BSplineBasis", [Expr::Integer(degree), _, ..]) if *degree < 0 => {
      Some(format!(
        "BSplineBasis::invdeg: Degree {degree} should be a non-negative \
         machine-sized integer."
      ))
    }
    ("RollPitchYawMatrix", [Expr::List(angles), Expr::List(axes)])
      if angles.len() == 3 && axes.len() == 3 =>
    {
      let bad = axes.iter().find(|a| !matches!(a, Expr::Integer(1..=3)))?;
      Some(format_message_slots(
        "RollPitchYawMatrix::bdir: The axis index {} should be 1, 2 or 3.",
        &[bad],
      ))
    }
    ("SparseArray", [rules, Expr::List(dims), ..]) => {
      let rules = match rules {
        Expr::List(items) => items.to_vec(),
        one => vec![one.clone()],
      };
      let size = |e: &Expr| match e {
        Expr::Integer(n) if *n > 0 => Some(*n),
        _ => None,
      };
      let sizes = dims.iter().map(size).collect::<Option<Vec<i128>>>()?;
      rules.iter().find_map(|rule| {
        let (Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }) =
          rule
        else {
          return None;
        };
        let Expr::FunctionCall { name, args: band } = pattern.as_ref() else {
          return None;
        };
        if name != "Band" {
          return None;
        }
        let Some(start @ Expr::List(position)) = band.first() else {
          return None;
        };
        let inside = position.len() == sizes.len()
          && position.iter().zip(&sizes).all(|(p, d)| {
            matches!(p, Expr::Integer(i) if (1..=*d).contains(&i.abs()))
          });
        let symbolic = position.iter().any(symbol);
        (!inside && !symbolic).then(|| {
          format_message_slots(
            "SparseArray::bndstd: The starting position {} for the band {} \
             is not an explicit element position in an array with dimensions \
             {}.",
            &[start, pattern, &args[1]],
          )
        })
      })
    }
    ("D", [_, spec @ Expr::List(items)])
      if items.len() > 2 && !matches!(items[0], Expr::List(_)) =>
    {
      Some(format_message_slots(
        "D::dvar: Multiple derivative specifier {} does not have the form \
         {variable, n}, where n is symbolic or a non-negative integer.",
        &[spec],
      ))
    }
    ("Between", [_, bounds]) => {
      let pair = |e: &Expr| matches!(e, Expr::List(p) if p.len() == 2);
      let valid = match bounds {
        Expr::List(items) => {
          items.iter().all(pair)
            || items.len() == 2
              && !items.iter().any(|e| matches!(e, Expr::List(_)))
        }
        Expr::FunctionCall { name, args } if name == "CenteredInterval" => args
          .iter()
          .all(crate::functions::predicate_ast::is_numeric_q),
        other => crate::functions::interval_ast::is_interval_like(other),
      };
      (!valid).then(|| {
        format_message_slots(
          "Between::pair: Argument {} is expected to be a pair, a list of \
           pairs or an Interval object.",
          &[bounds],
        )
      })
    }
    ("HermiteDecomposition" | "SmithDecomposition", [Expr::List(rows)]) => {
      let width = |r: &Expr| match r {
        Expr::List(row) if !row.is_empty() => Some(row.len()),
        _ => None,
      };
      let first = rows.first().and_then(width);
      let is_matrix = first.is_some() && rows.iter().all(|r| width(r) == first);
      (!is_matrix).then(|| {
        format_message_slots(
          &format!(
            "{name}::matrix: Argument {{}} at position 1 is not a nonempty \
             rectangular matrix."
          ),
          &[&args[0]],
        )
      })
    }
    (
      "GroupOrder" | "GroupElements" | "GroupOrbits" | "GroupGenerators",
      [group, ..],
    ) if is_invalid_named_group(group) => Some(format_message_slots(
      &format!("{name}::grp: {{}} is not a valid group."),
      &[group],
    )),
    ("RudinShapiro" | "ThueMorse", [index @ Expr::Constant(_)]) => {
      Some(format_message_slots(
        &format!(
          "{name}::nnintprm: Parameter {{}} at position 1 in {{}} is expected \
           to be a non-negative integer."
        ),
        &[index, &call()],
      ))
    }
    ("Reduce", [_, vars, ..]) if !super::arg_count::is_option_arg(vars) => {
      let listed = match vars {
        Expr::List(items) => items.to_vec(),
        one => vec![one.clone()],
      };
      let bad = listed
        .iter()
        .find(|v| crate::functions::calculus_ast::is_invalid_variable(v))?;
      Some(format_message_slots(
        "Reduce::ivar: {} is not a valid variable.",
        &[bad],
      ))
    }
    ("PolynomialReduce", [_, _, vars, ..])
      if !super::arg_count::is_option_arg(vars) =>
    {
      let listed = match vars {
        Expr::List(items) => items.to_vec(),
        one => vec![one.clone()],
      };
      let bad = listed
        .iter()
        .find(|v| crate::functions::calculus_ast::is_invalid_variable(v))?;
      Some(format_message_slots(
        "General::ivar: {} is not a valid variable.",
        &[bad],
      ))
    }
    ("DiscreteRatio" | "DiscreteShift" | "DifferenceDelta", [_, vars @ ..]) => {
      let bad = vars
        .iter()
        .find(|v| matches!(v, Expr::Identifier(s) if s == "I"))?;
      Some(format_message_slots(
        "General::ivar: {} is not a valid variable.",
        &[bad],
      ))
    }
    _ => None,
  }
}

/// Is `group` a named group whose degree is no integer?
fn is_invalid_named_group(group: &Expr) -> bool {
  let Expr::FunctionCall { name, args } = group else {
    return false;
  };
  matches!(
    name.as_str(),
    "SymmetricGroup" | "AlternatingGroup" | "CyclicGroup" | "DihedralGroup"
  ) && matches!(args.as_slice(), [degree]
    if !matches!(degree, Expr::Integer(_) | Expr::BigInteger(_)))
}

/// Whether `spec` is no sequence specification of the string functions: a
/// symbol, a number that is no integer, or a list with one of those.
fn string_part_expected(spec: &Expr) -> bool {
  let wrong = |e: &Expr| match e {
    Expr::Identifier(s) => !matches!(s.as_str(), "All" | "None"),
    Expr::Real(_) | Expr::Constant(_) => true,
    Expr::FunctionCall { name, .. } => name == "Rational",
    _ => false,
  };
  match spec {
    Expr::List(items) => {
      (1..=3).contains(&items.len())
        && items
          .iter()
          .all(|i| !matches!(i, Expr::List(_) | Expr::FunctionCall { .. }))
        && items.iter().any(wrong)
    }
    one => wrong(one),
  }
}
