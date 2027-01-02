//! What the list functions do with a `SparseArray` or a structured matrix
//! (`CauchyMatrix[…]`, `SymmetrizedArray[…]`, …): refuse it as an atom, work
//! on its rows, or work on the dense list it stands for.

use super::*;
use crate::functions::linear_algebra_ast::{
  is_structured_matrix, structured_matrix_parts,
};

/// How a list function sees an array object among its arguments.
#[derive(Clone, Copy, PartialEq, Eq)]
enum View {
  /// `<F>::normal`: the object is an atom.
  Atom,
  /// The list of its rows, each an array object of its own.
  Rows,
  /// The nested list it stands for.
  Dense,
}

fn is_array_object(e: &Expr) -> bool {
  is_sparse_array_object(e) || is_structured_matrix(e)
}

/// The view `name` has of a sparse or a structured argument; `None` when it
/// handles the object itself.
fn view(name: &str, sparse: bool) -> Option<View> {
  Some(match name {
    "Fold" | "FoldList" | "FoldPair" | "FoldPairList" | "Union" | "SortBy"
    | "Ordering" | "Split" | "Intersection" | "Complement" | "Permutations"
    | "Signature" => View::Atom,
    "MapThread" | "AllTrue" | "AnyTrue" | "NoneTrue" | "AssociationThread"
    | "Pick" | "Scan" => View::Rows,
    "DeleteDuplicates" | "Tally" | "Differences" | "Nearest" | "Inner"
    | "Covariance" | "Cross" | "BinCounts" | "LinearModelFit" | "Fit"
    | "FromDigits" | "ContainsAll" | "ContainsAny" | "ContainsNone"
    | "ContainsOnly" | "ContainsExactly" | "SubsetQ" | "IntersectingQ"
    | "DisjointQ" => View::Dense,
    "Sort" if sparse => View::Atom,
    "Accumulate" | "DeleteDuplicatesBy" | "StringJoin" if sparse => View::Dense,
    "SelectFirst" | "TakeWhile" | "LengthWhile" | "Subsets" | "Tuples"
      if sparse =>
    {
      View::Rows
    }
    "RotateLeft" | "RotateRight" | "Select" | "SelectFirst"
    | "DeleteDuplicatesBy" | "TakeWhile" | "LengthWhile" | "Subsets"
      if !sparse =>
    {
      View::Atom
    }
    "MapIndexed" => View::Rows,
    "Delete" if !sparse => View::Rows,
    "Sort" | "ReverseSort" | "Partition" | "Append" | "Prepend" | "Insert"
    | "ReplacePart" | "Riffle" | "PadRight" | "PadLeft" | "ArrayPad"
    | "Variance" | "StandardDeviation" | "Median" | "Quantile"
    | "Quartiles" | "Commonest" | "Tuples" | "ArrayReshape"
    | "ListConvolve" | "ListCorrelate" | "Correlation" | "Standardize"
    | "Rescale" | "Clip" | "MovingAverage" | "Thread"
      if !sparse =>
    {
      View::Dense
    }
    _ => return None,
  })
}

/// Whether an argument of `name` is itself a list or call of the arrays the
/// function works on.
fn takes_nested(name: &str, argc: usize) -> bool {
  matches!(name, "MapThread" | "Thread")
    || argc == 1 && matches!(name, "Tuples" | "AssociationThread")
}

fn seen_as(e: &Expr, view: View) -> Result<Expr, InterpreterError> {
  if !is_array_object(e) {
    return Ok(e.clone());
  }
  let rows = match view {
    View::Rows if is_sparse_array_object(e) => sparse_array_parts(e),
    View::Rows => structured_matrix_parts(e),
    _ => None,
  };
  if let Some(rows) = rows {
    return Ok(Expr::List(rows.into()));
  }
  crate::evaluator::evaluate_function_call_ast(
    "Normal",
    std::slice::from_ref(e),
  )
}

/// `<F>::normal` for the argument at 0-based `at`, with the call left as it
/// was written.
fn refuse_atom(name: &str, args: &[Expr], at: usize) -> Expr {
  let original = unevaluated(name, args);
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!(
      "{name}::normal: Nonatomic expression expected at position {} in ",
      at + 1
    ),
    &original,
    ".",
  ));
  original
}

/// A call of a list function with a sparse or structured array among its
/// arguments; `None` when there is none or the function handles it itself.
pub fn array_object_call(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let nested = takes_nested(name, args.len());
  let at = args.iter().position(|a| {
    is_array_object(a)
      || nested
        && match a {
          Expr::List(items) | Expr::FunctionCall { args: items, .. } => {
            items.iter().any(is_array_object)
          }
          Expr::Rule {
            pattern,
            replacement,
          } => is_array_object(pattern) || is_array_object(replacement),
          _ => false,
        }
  })?;
  let subject = &args[at];
  if (at == 0 || matches!(name, "Map" | "MapAt"))
    && let Some(result) = elementwise(name, args)
  {
    return Some(result);
  }
  let object = match subject {
    Expr::List(items) | Expr::FunctionCall { args: items, .. }
      if !is_array_object(subject) =>
    {
      items.iter().find(|i| is_array_object(i))?
    }
    Expr::Rule {
      pattern,
      replacement,
    } => [pattern, replacement]
      .into_iter()
      .find(|i| is_array_object(i))?,
    _ => subject,
  };
  let mut view = view(name, is_sparse_array_object(object))?;
  match view {
    View::Atom => return Some(Ok(refuse_atom(name, args, at))),
    // `MapThread[f, arrays, n]` goes below the rows.
    View::Rows
      if matches!(name, "MapThread" | "MapIndexed") && args.len() > 2 =>
    {
      view = View::Dense;
    }
    View::Rows if name == "Scan" && args.len() != 2 => return None,
    View::Rows if name == "Scan" => {
      // A sparse vector shows its stored values, then the background.
      if let Some(visits) = sparse_vector_visits(subject) {
        let (background, mut values) = visits;
        values.push(background);
        let rows = Expr::List(values.into());
        return Some(crate::evaluator::evaluate_function_call_ast(
          name,
          &[args[0].clone(), rows],
        ));
      }
    }
    View::Dense if name == "Thread" && at > 0 => return None,
    _ => {}
  }
  let convert = |e: &Expr| -> Result<Expr, InterpreterError> {
    match e {
      _ if is_array_object(e) => seen_as(e, view),
      Expr::List(items) if nested => Ok(Expr::List(
        items
          .iter()
          .map(|i| seen_as(i, view))
          .collect::<Result<Vec<_>, _>>()?
          .into(),
      )),
      Expr::Rule {
        pattern,
        replacement,
      } if nested => Ok(rule_expr(
        seen_as(pattern, view)?,
        seen_as(replacement, view)?,
      )),
      Expr::FunctionCall {
        name: head,
        args: items,
      } if name == "Thread" => Ok(call(
        head,
        items
          .iter()
          .map(|i| seen_as(i, view))
          .collect::<Result<Vec<_>, _>>()?,
      )),
      _ => Ok(e.clone()),
    }
  };
  Some(
    args
      .iter()
      .map(convert)
      .collect::<Result<Vec<_>, _>>()
      .and_then(|args| {
        crate::evaluator::evaluate_function_call_ast(name, &args)
      }),
  )
}

/// The background and the stored values of a sparse vector; `None` for
/// anything else.
pub(crate) fn sparse_vector_visits(e: &Expr) -> Option<(Expr, Vec<Expr>)> {
  let background = sparse_array_background(e)?;
  let Expr::FunctionCall { args, .. } = e else {
    return None;
  };
  let (Expr::List(dims), Expr::List(data)) = (&args[1], &args[3]) else {
    return None;
  };
  let ([_], [_, _, Expr::List(values)]) = (dims.as_slice(), data.as_slice())
  else {
    return None;
  };
  Some((background, values.to_vec()))
}

/// The functions of an array object that keep it sparse or structured, or
/// reach into it by position.
fn elementwise(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let evaluate = crate::evaluator::evaluate_function_call_ast;
  let subject = &args[0];
  let sparse = is_sparse_array_object(subject);
  let map = |f: &dyn Fn(&Expr) -> Result<Expr, InterpreterError>| {
    crate::evaluator::listable::map_sparse_array(subject, f).transpose()
  };
  match (name, args) {
    ("Expand", [_])
      if !sparse
        && !matches!(subject, Expr::FunctionCall { name, .. }
          if name == "SymmetrizedArray") =>
    {
      Some(Ok(subject.clone()))
    }
    ("SparseArray", [_]) if sparse => Some(Ok(subject.clone())),
    ("ConjugateTranspose", [_]) if sparse => Some(
      evaluate("Transpose", args).and_then(|t| evaluate("Conjugate", &[t])),
    ),
    ("Clip", [_, rest @ ..]) if sparse => {
      map(&|v| evaluate(name, &[std::slice::from_ref(v), rest].concat()))
    }
    ("Rescale", [_, rest @ ..]) if sparse && rest.len() < 3 => {
      let mut rest = rest.to_vec();
      if rest.is_empty() {
        match evaluate("MinMax", args) {
          Ok(range) => rest.push(range),
          Err(e) => return Some(Err(e)),
        }
      }
      let rescaled = map(&|v| {
        evaluate(name, &[std::slice::from_ref(v), &rest[..]].concat())
      });
      // The background only counts when some position holds it.
      let full = |parts: &[Expr]| {
        let (Expr::List(dims), Expr::List(data)) = (&parts[1], &parts[3])
        else {
          return false;
        };
        let size = dims
          .iter()
          .map(|d| expr_to_i128(d).unwrap_or(0))
          .product::<i128>();
        matches!(data.get(2), Some(Expr::List(v)) if v.len() as i128 == size)
      };
      Some(rescaled?.map(|r| match &r {
        Expr::FunctionCall { name, args: parts } if full(parts) => {
          let mut parts = parts.to_vec();
          parts[2] = Expr::Integer(0);
          call(name, parts)
        }
        _ => r,
      }))
    }
    ("Standardize", [_]) if sparse => {
      sparse_vector_visits(subject)?;
      let center = evaluate("Mean", args);
      let scale = evaluate("StandardDeviation", args);
      let (center, scale) = match (center, scale) {
        (Ok(center), Ok(scale)) => (center, scale),
        (Err(e), _) | (_, Err(e)) => return Some(Err(e)),
      };
      map(&|v| {
        crate::evaluator::evaluate_expr_to_expr(&div2(
          minus2(v.clone(), center.clone()),
          scale.clone(),
        ))
      })
    }
    ("MovingAverage", [_, rest @ ..]) if sparse => Some(
      seen_as(subject, View::Dense)
        .and_then(|dense| evaluate(name, &[&[dense], rest].concat()))
        .and_then(|averages| evaluate("SparseArray", &[averages])),
    ),
    ("D" | "Integrate", [_, rest @ ..]) if !rest.is_empty() => {
      let by_scalar = rest.iter().all(|v| match v {
        Expr::List(items) => {
          !matches!(items.first(), None | Some(Expr::List(_)))
        }
        _ => true,
      });
      let apply =
        |v: &Expr| evaluate(name, &[std::slice::from_ref(v), rest].concat());
      // Nothing to differentiate leaves an empty sparse array.
      if name == "D" && by_scalar {
        let constant = if sparse {
          let Expr::FunctionCall { args: parts, .. } = subject else {
            return None;
          };
          matches!(&parts[3], Expr::List(data)
            if matches!(data.get(2), Some(Expr::List(values)) if values
              .iter()
              .all(crate::functions::predicate_ast::is_numeric_q)))
        } else {
          let Expr::FunctionCall { args: parts, .. } = subject else {
            return None;
          };
          rest.iter().all(|v| {
            let variable = match v {
              Expr::List(items) => &items[0],
              v => v,
            };
            matches!(variable, Expr::Identifier(v) if
            !crate::functions::predicate_ast::mentions_any_symbol(
              &parts[0],
              &[v.as_str()],
            ))
          })
        };
        if constant {
          let empty = Expr::List(Vec::new().into());
          return Some(
            evaluate("Dimensions", &args[..1])
              .and_then(|dims| evaluate("SparseArray", &[empty, dims])),
          );
        }
      }
      if by_scalar && sparse {
        return map(&apply);
      }
      if by_scalar
        && let Some(result) =
          crate::functions::linear_algebra_ast::map_symmetrized_array(
            subject, apply,
          )
      {
        return Some(result);
      }
      Some(
        seen_as(subject, View::Dense)
          .and_then(|dense| evaluate(name, &[&[dense], rest].concat())),
      )
    }
    // A position is that of a part; one that does not exist is reported on
    // the dense list.
    ("Extract", [_, position, rest @ ..]) if rest.len() <= 1 => {
      let probe = seen_as(subject, View::Dense)
        .and_then(|dense| evaluate(name, &[dense, position.clone()]));
      match probe {
        Ok(Expr::FunctionCall { name: ref head, .. }) if head == name => {
          return Some(Ok(unevaluated(name, args)));
        }
        Err(e) => return Some(Err(e)),
        Ok(_) => {}
      }
      let extract = |position: &Expr| {
        let indices = match position {
          Expr::List(indices) => indices.to_vec(),
          index => vec![index.clone()],
        };
        let part = evaluate(
          "Part",
          &[std::slice::from_ref(subject), &indices[..]].concat(),
        )?;
        match rest {
          [head] => apply_func_ast(head, &part),
          _ => Ok(part),
        }
      };
      Some(match position {
        Expr::List(positions)
          if !positions.is_empty()
            && positions.iter().all(|p| matches!(p, Expr::List(_))) =>
        {
          positions
            .iter()
            .map(extract)
            .collect::<Result<Vec<_>, _>>()
            .map(|parts| Expr::List(parts.into()))
        }
        _ => extract(position),
      })
    }
    ("Map" | "MapAt", _) => {
      let (at, subject) =
        args.iter().enumerate().find(|(_, a)| is_array_object(a))?;
      if at != 1 {
        return None;
      }
      let sparse = is_sparse_array_object(subject);
      if name == "Map" {
        // At the level of the elements the result is sparse again.
        let [f, _, Expr::List(level)] = args else {
          return None;
        };
        let rank = match subject {
          Expr::FunctionCall { args, .. } if sparse => match &args[1] {
            Expr::List(dims) => dims.len() as i128,
            _ => return None,
          },
          _ => return None,
        };
        return match level.as_slice() {
          [Expr::Integer(l)] if *l == rank => {
            crate::evaluator::listable::map_sparse_array(subject, |v| {
              apply_func_ast(f, v)
            })
            .transpose()
          }
          [Expr::Integer(1)] => Some(
            seen_as(subject, View::Rows)
              .and_then(|rows| evaluate(name, &[f.clone(), rows])),
          ),
          _ => None,
        };
      }
      let [f, _, position] = args else {
        return None;
      };
      let deep = |p: &Expr| matches!(p, Expr::List(p) if p.len() > 1);
      let into_rows = match position {
        Expr::List(ps) if ps.iter().all(|p| matches!(p, Expr::List(_))) => {
          !ps.iter().any(deep)
        }
        p => !deep(p),
      };
      let view = if sparse && into_rows {
        View::Rows
      } else {
        View::Dense
      };
      Some(
        seen_as(subject, view).and_then(|list| {
          evaluate(name, &[f.clone(), list, position.clone()])
        }),
      )
    }
    _ => None,
  }
}

/// The short form `ToString` and the messages show an array object in:
/// `SparseArray[<3>, {2, 2}]`, `CauchyMatrix[{2, 2}, -Structured Data-]`.
fn array_object_summary(e: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  if is_sparse_array_object(e) {
    let Expr::List(data) = &args[3] else {
      return None;
    };
    let Some(Expr::List(values)) = data.get(2) else {
      return None;
    };
    return Some(Expr::Raw(format!(
      "SparseArray[<{}>, {}]",
      values.len(),
      expr_to_string(&args[1])
    )));
  }
  // `BooleanFunction[<2>]` names the number of variables.
  if name == "BooleanFunction"
    && let [
      Expr::Rule {
        pattern,
        replacement,
      },
    ] = &args[..]
    && matches!(pattern.as_ref(),
      Expr::Identifier(k) | Expr::String(k) if k == "BDD")
    && let Expr::List(diagram) = replacement.as_ref()
    && let Some(Expr::Integer(count)) = diagram.first()
  {
    return Some(Expr::Raw(format!("BooleanFunction[<{}>]", count.abs())));
  }
  if !is_structured_matrix(e) {
    return None;
  }
  let Expr::FunctionCall { args: data, .. } = &args[0] else {
    return None;
  };
  let dims = expr_to_string(data.first()?);
  let content = match (name.as_str(), data.get(1)) {
    ("SymmetrizedArray", Some(Expr::List(stored))) => {
      let [Expr::List(entries), symmetry] = stored.as_slice() else {
        return None;
      };
      let symmetry = match symmetry {
        Expr::List(none) if none.is_empty() => "1".to_string(),
        symmetry => expr_to_string(symmetry),
      };
      format!("<{},{symmetry}>", entries.len())
    }
    _ => "-Structured Data-".to_string(),
  };
  Some(Expr::Raw(format!("{name}[{dims}, {content}]")))
}

/// `e` with every array object in its short form.
pub fn summarize_array_objects(e: &Expr) -> Expr {
  crate::functions::string_ast::map_expr_tree(e, &array_object_summary)
}
