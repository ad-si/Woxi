//! Messages about arguments that a function cannot use, for calls that stay
//! unevaluated.

use crate::functions::math_ast::try_eval_to_f64;
use crate::helpers::unevaluated;
use crate::syntax::{
  BinaryOperator, Expr, UnaryOperator, format_message_slots,
};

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

/// Whether `e` is a nonempty list of zeros.
fn is_zero_vector(e: &Expr) -> bool {
  matches!(e, Expr::List(items) if !items.is_empty()
    && items.iter().all(|i| matches!(i, Expr::Integer(0))
      || matches!(i, Expr::Real(x) if *x == 0.0)))
}

/// Whether the first entry of the (nested) list `e` that is infinite or
/// indeterminate is infinite.
pub(crate) fn infinite_or_indeterminate_entry(e: &Expr) -> Option<bool> {
  match e {
    Expr::List(items) => items.iter().find_map(infinite_or_indeterminate_entry),
    Expr::Identifier(s) if s == "Indeterminate" => Some(false),
    one => crate::functions::math_ast::is_infinite_expr(one).then_some(true),
  }
}

/// Whether the (nested) list `e` has a symbol for an entry.
fn holds_symbolic_entries(e: &Expr) -> bool {
  match e {
    Expr::List(items) => items.iter().any(|i| {
      holds_symbolic_entries(i)
        || matches!(i, Expr::Identifier(s) if !matches!(
          s.as_str(),
          "Infinity" | "Indeterminate" | "ComplexInfinity" | "Overflow"
        ))
        || matches!(i, Expr::FunctionCall { .. } | Expr::String(_))
          && !crate::functions::predicate_ast::is_numeric_q(i)
          && !matches!(i, Expr::FunctionCall { name, .. }
            if name == "DirectedInfinity")
    }),
    _ => false,
  }
}

/// Whether all entries of the (nested) list `e` satisfy `test`.
fn entries_all(e: &Expr, test: &dyn Fn(&Expr) -> bool) -> bool {
  match e {
    Expr::List(items) => items.iter().all(|i| entries_all(i, test)),
    one => test(one),
  }
}

/// Whether a `NumericArray` of the type `kind` can hold the list `data`.
pub(crate) fn numeric_array_holds(kind: &str, data: &Expr) -> bool {
  numeric_array_type(kind).is_none_or(|fits| entries_all(data, &*fits))
    && !matches!(
      crate::evaluator::evaluate_function_call_ast(
        "ArrayQ",
        std::slice::from_ref(data)
      ),
      Ok(Expr::Identifier(ref b)) if b == "False"
    )
}

/// The entries that the numeric array type `kind` can hold as they are.
fn numeric_array_type(kind: &str) -> Option<Box<dyn Fn(&Expr) -> bool>> {
  let bits = |prefix: &str| -> Option<u32> {
    kind
      .strip_prefix(prefix)?
      .parse()
      .ok()
      .filter(|b| matches!(b, 8 | 16 | 32 | 64))
  };
  if let Some(bits) = bits("Integer") {
    let bound = 1i128 << (bits - 1);
    return Some(Box::new(
      move |e| matches!(e, Expr::Integer(n) if (-bound..bound).contains(n)),
    ));
  }
  if let Some(bits) = bits("UnsignedInteger") {
    let bound = 1i128 << bits;
    return Some(Box::new(
      move |e| matches!(e, Expr::Integer(n) if (0..bound).contains(n)),
    ));
  }
  match kind {
    "Real32" | "Real64" | "ComplexReal32" | "ComplexReal64" => {
      Some(Box::new(|e| {
        !matches!(e, Expr::Identifier(s) if !matches!(
          s.as_str(),
          "Infinity" | "Indeterminate" | "ComplexInfinity" | "Overflow"
        ))
      }))
    }
    _ => None,
  }
}

/// The message about the arguments of `name[args…]`, if they are none the
/// function takes.
/// `RiccatiSolve[{a, b}, {q, r}]` takes numeric matrices, with `a`, `q` and
/// `r` square.
fn riccati_message(
  name: &str,
  first: &[Expr],
  second: &[Expr],
  args: &[Expr],
) -> Option<String> {
  let rows = |m: &Expr| -> Option<Vec<Vec<Expr>>> {
    let Expr::List(rows) = m else {
      return None;
    };
    let rows = rows
      .iter()
      .map(|row| match row {
        Expr::List(row) => Some(row.to_vec()),
        _ => None,
      })
      .collect::<Option<Vec<_>>>()?;
    let width = rows.first()?.len();
    rows.iter().all(|row| row.len() == width).then_some(rows)
  };
  let pairs = [first, second];
  for (pair, arg) in pairs.iter().zip(args) {
    if pair.iter().take(2).any(|m| rows(m).is_none()) {
      return Some(format_message_slots(
        &format!(
          "{name}::nargmp: The argument {{}} should be a matrix pair in the \
           form {{m, a}}."
        ),
        &[arg],
      ));
    }
  }
  for (matrix, position) in [
    (&first[0], "{1, 1}"),
    (&second[0], "{2, 1}"),
    (&second[1], "{2, 2}"),
  ] {
    let entries = rows(matrix)?;
    let infinite = entries
      .iter()
      .flatten()
      .any(crate::functions::math_ast::is_infinite_expr);
    if entries.len() != entries[0].len() || infinite {
      return Some(format!(
        "{}{position} is not a nonempty square matrix.",
        crate::syntax::format_message_with_expr(
          &format!("{name}::matsq: Argument "),
          matrix,
          " at position ",
        )
      ));
    }
  }
  first
    .iter()
    .chain(&second[..2])
    .filter_map(rows)
    .flatten()
    .flatten()
    .any(|e| !crate::functions::predicate_ast::is_numeric_q(&e))
    .then(|| {
      format!(
        "{name}::nonnum: {name} has received a matrix with non-numerical \
         elements."
      )
    })
}

/// `DSolve` and `RSolve` need every equation to say something about the
/// function they solve for, named as `f` or `f[var]`.
fn foreign_equations_message(
  name: &str,
  equations: &Expr,
  target: &Expr,
  var: &str,
) -> Option<String> {
  use crate::functions::polynomial_ast::contains_var;
  let kind = if name == "DSolve" {
    "differential or integral"
  } else {
    "difference"
  };
  let foreign = || {
    Some(format!(
      "{name}::deqx: Supplied equations are not {kind} equations of the \
       given functions."
    ))
  };
  let head = match target {
    Expr::Identifier(f) => f.as_str(),
    Expr::FunctionCall { name: f, args } if name == "DSolve" => {
      match args.as_slice() {
        [Expr::Identifier(x)] if x == var => {}
        [one] if contains_var(one, var) => {
          return Some(format_message_slots(
            "DSolve::litarg: To avoid possible ambiguity, the arguments of \
             the dependent variable in {} should literally match the \
             independent variables.",
            &[target],
          ));
        }
        _ => return foreign(),
      }
      f.as_str()
    }
    Expr::FunctionCall { args, .. }
      if args
        .iter()
        .filter(|a| matches!(a, Expr::Identifier(v) if v == var))
        .count()
        > 1 =>
    {
      return Some(format_message_slots(
        &format!(
          "{name}::ivar2: The independent variable {{}} should not appear in \
           two different arguments of the dependent variable {{}}."
        ),
        &[&crate::helpers::id_expr(var), target],
      ));
    }
    Expr::FunctionCall { args, .. }
      if matches!(args.as_slice(), [a]
        if !matches!(a, Expr::Identifier(_)) && contains_var(a, var)) =>
    {
      return Some(format_message_slots(
        &format!(
          "{name}::litarg: To avoid possible ambiguity, the arguments of the \
           dependent variable in {{}} should literally match the independent \
           variables."
        ),
        &[target],
      ));
    }
    Expr::FunctionCall { args, .. }
      if args.len() > 1
        && args
          .iter()
          .any(|a| matches!(a, Expr::Identifier(v) if v != var)) =>
    {
      return foreign();
    }
    // (The solver names a function of another symbol.)
    Expr::FunctionCall { args, .. } if matches!(args.as_slice(), [Expr::Identifier(v)] if v != var) =>
    {
      return None;
    }
    // A value of the sequence is no sequence to solve for.
    Expr::FunctionCall { args, .. }
      if !args.iter().any(|a| contains_var(a, var))
        || args
          .iter()
          .any(crate::functions::predicate_ast::is_numeric_q) =>
    {
      return foreign();
    }
    Expr::FunctionCall { name: f, .. } => f.as_str(),
    _ => return None,
  };
  let listed = crate::functions::polynomial_ast::comparisons_of(equations);
  if listed.is_empty() {
    return None;
  }
  // Values at single points alone make no equation.
  fn varies(e: &Expr, head: &str, var: &str) -> bool {
    match e {
      Expr::Identifier(f) => f == head,
      Expr::FunctionCall { name, args } => {
        (name == head && args.iter().any(|a| contains_var(a, var)))
          || args.iter().any(|a| varies(a, head, var))
      }
      Expr::CurriedCall { func, args } => {
        (contains_var(func, head) && args.iter().any(|a| contains_var(a, var)))
          || args.iter().any(|a| varies(a, head, var))
      }
      _ => crate::syntax::expr_children(e)
        .into_iter()
        .any(|c| varies(c, head, var)),
    }
  }
  if name == "DSolve"
    && !listed
      .iter()
      .any(|(equation, _)| varies(equation, head, var))
  {
    return foreign();
  }
  if listed.iter().any(|(equation, _)| {
    !crate::functions::dsolve_tools::mentions_head(equation, head)
      && !contains_var(equation, head)
  }) {
    return foreign();
  }
  (name == "DSolve"
    && is_overdetermined(equations, std::slice::from_ref(target), var))
  .then(|| OVERDETERMINED.to_string())
}

const OVERDETERMINED: &str = "DSolve::overdet: There are fewer dependent \
   variables than equations, so the system is overdetermined.";

/// More equations between functions of `var` than `targets`, all of which
/// mention one of them.
fn is_overdetermined(equations: &Expr, targets: &[Expr], var: &str) -> bool {
  let mut heads: Vec<&str> = Vec::new();
  for target in targets {
    let head = match target {
      Expr::Identifier(f) => f.as_str(),
      Expr::FunctionCall { name, args } if matches!(args.as_slice(), [Expr::Identifier(x)] if x == var) => {
        name.as_str()
      }
      _ => return false,
    };
    if !heads.contains(&head) {
      heads.push(head);
    }
  }
  // One of them has to be a differential equation.
  fn has_differential(e: &Expr, heads: &[&str], var: &str) -> bool {
    is_differential(e, heads, var)
      || crate::syntax::any_child(e, |c| has_differential(c, heads, var))
  }
  fn is_differential(e: &Expr, heads: &[&str], var: &str) -> bool {
    let Expr::CurriedCall { func, args } = e else {
      return false;
    };
    matches!(func.as_ref(), Expr::CurriedCall { func, args: of }
      if matches!(func.as_ref(), Expr::FunctionCall { name, .. }
        if name == "Derivative")
        && matches!(of.as_slice(), [Expr::Identifier(f)]
          if heads.contains(&f.as_str())))
      && matches!(args.as_slice(), [Expr::Identifier(x)] if x == var)
      || matches!(func.as_ref(), Expr::FunctionCall { name, .. }
        if name == "Derivative")
        && matches!(args.as_slice(), [Expr::Identifier(f)]
          if heads.contains(&f.as_str()))
  }
  let mentions = |e: &Expr| {
    heads.iter().any(|h| {
      crate::functions::polynomial_ast::contains_var(e, h)
        || crate::functions::dsolve_tools::mentions_head(e, h)
    })
  };
  // (Functions at other arguments than the variable are reported as such.)
  fn elsewhere(e: &Expr, heads: &[&str], var: &str) -> bool {
    matches!(e, Expr::FunctionCall { name, args }
    if heads.contains(&name.as_str())
      && !matches!(args.as_slice(), [Expr::Identifier(x)] if x == var)
      && args.iter().any(|a| {
        crate::functions::polynomial_ast::contains_var(a, var)
      }))
      || crate::syntax::any_child(e, |c| elsewhere(c, heads, var))
  }
  if elsewhere(equations, &heads, var) {
    return false;
  }
  let listed = crate::functions::polynomial_ast::comparisons_of(equations);
  // (Values at single points are no equations.)
  let proper: Vec<_> = listed
    .iter()
    .filter(|(e, _)| crate::functions::polynomial_ast::contains_var(e, var))
    .collect();
  !heads.is_empty()
    && proper.len() > heads.len()
    && proper.iter().all(|(e, _)| mentions(e))
    && proper.iter().any(|(e, _)| has_differential(e, &heads, var))
}

/// Whether a band can end at `end` in an array of the dimensions `sizes`.
pub(super) fn is_band_end(end: &Expr, sizes: &[i128]) -> bool {
  match end {
    Expr::Identifier(name) => name == "Automatic",
    Expr::List(position) => {
      position.len() == sizes.len()
        && position.iter().zip(sizes).all(
          |(p, d)| matches!(p, Expr::Integer(i) if (1..=*d).contains(&i.abs())),
        )
    }
    _ => false,
  }
}

pub(crate) fn argument_message(name: &str, args: &[Expr]) -> Option<String> {
  let call = || unevaluated(name, args);
  let symbol = |e: &Expr| matches!(e, Expr::Identifier(_) | Expr::Constant(_));
  match (name, args) {
    ("DeBruijnSequence", [alphabet, _])
      if !matches!(
        alphabet,
        Expr::List(_) | Expr::String(_) | Expr::Integer(0..)
      ) =>
    {
      Some(format_message_slots(
        "DeBruijnSequence::lsim: Argument {} at position 1 should be a list, \
         a string or a non-negative machine-sized integer.",
        &[alphabet],
      ))
    }
    ("DeBruijnSequence", [_, length])
      if !matches!(length, Expr::Integer(1..)) =>
    {
      Some(format_message_slots(
        "DeBruijnSequence::intpm: Positive machine-sized integer expected at \
         position 2 in {}.",
        &[&call()],
      ))
    }
    ("Blend", [image @ Expr::Image { .. }]) => Some(format_message_slots(
      "Blend::arg: {} is not a valid list of colors or images, or pairs of a \
       real number and a color or an image.",
      &[image],
    )),
    ("RecurrenceFilter", [filter @ Expr::List(parts), ..])
      if !matches!(&parts[..], [Expr::List(a), Expr::List(b)]
      if !b.is_empty()
        && a.first().is_some_and(|first| {
          try_eval_to_f64(first).is_none_or(|first| first != 0.0)
        })) =>
    {
      Some(format_message_slots(
        "RecurrenceFilter::coeff: Expecting a pair of nonempty vectors with \
         the first element of the first vector being nonzero or a discrete \
         TransferFunctionModel object instead of {}.",
        &[filter],
      ))
    }
    ("RecurrenceFilter", [Expr::List(_), data, ..])
      if !matches!(data, Expr::List(_) | Expr::Image { .. })
        && !matches!(data, Expr::FunctionCall { name, .. }
        if matches!(
          name.as_str(),
          "Sound" | "Audio" | "SparseArray" | "TimeSeries" | "EventSeries"
            | "TemporalData"
        )) =>
    {
      Some(format_message_slots(
        "RecurrenceFilter::data: Expecting an image, a sound, audio or a \
         nonempty array instead of {}.",
        &[data],
      ))
    }
    ("Blend", [color @ Expr::FunctionCall { name, .. }])
      if matches!(
        name.as_str(),
        "RGBColor"
          | "Hue"
          | "GrayLevel"
          | "CMYKColor"
          | "LABColor"
          | "LCHColor"
          | "LUVColor"
          | "XYZColor"
      ) =>
    {
      Some(format_message_slots(
        "Blend::arg: {} is not a valid list of colors or images, or pairs of \
         a real number and a color or an image.",
        &[color],
      ))
    }
    (
      "Blend",
      [colors @ Expr::List(items)] | [colors @ Expr::List(items), _],
    ) if items.len() < 2
      || items.iter().any(|item| {
        matches!(item, Expr::List(pair)
            if pair.len() != 2 || try_eval_to_f64(&pair[0]).is_none())
      }) =>
    {
      Some(format_message_slots(
        "Blend::arg: {} is not a valid list of colors or images, or pairs of \
         a real number and a color or an image.",
        &[colors],
      ))
    }
    // An arity is a number of arguments or a list of their positions.
    ("OperatorApplied", [_, arity])
      if !matches!(arity, Expr::Integer(n) if *n >= 0)
        && !matches!(arity, Expr::Rule { .. })
        && !matches!(arity, Expr::List(slots) if slots
          .iter()
          .all(|s| matches!(s, Expr::Integer(n) if *n >= 1))) =>
    {
      Some(format_message_slots(
        "OperatorApplied::cst: Invalid OperatorApplied arity structure {}.",
        &[arity],
      ))
    }
    ("PolynomialReduce", [_, _, Expr::List(variables), ..])
    | ("GroebnerBasis", [_, Expr::List(variables), ..])
      if let Some(bad) =
        variables.iter().find(|v| matches!(v, Expr::List(_))) =>
    {
      Some(format_message_slots(
        "General::ivar: {} is not a valid variable.",
        &[bad],
      ))
    }
    // The starting values are those of the parameters.
    (
      "FindDistributionParameters",
      [
        _,
        distribution @ Expr::FunctionCall { args: own, .. },
        starts,
        ..,
      ],
    ) if !super::arg_count::is_option_arg(starts) && {
      let parameters: Vec<&Expr> = own
        .iter()
        .filter(|p| !crate::functions::predicate_ast::is_numeric_q(p))
        .collect();
      let named: Option<Vec<&Expr>> = match starts {
        Expr::List(specs) => specs
          .iter()
          .map(|s| match s {
            Expr::List(pair) if pair.len() == 2 => Some(&pair[0]),
            _ => None,
          })
          .collect(),
        _ => None,
      };
      named.is_none_or(|named| {
        let within = |a: &[&Expr], b: &[&Expr]| {
          a.iter()
            .all(|x| b.iter().any(|y| crate::evaluator::expr_equal(x, y)))
        };
        parameters.iter().all(|p| matches!(p, Expr::Identifier(_)))
          && !(within(&named, &parameters) && within(&parameters, &named))
      })
    } =>
    {
      Some(format_message_slots(
        "FindDistributionParameters::prms: The parameters to be estimated in \
         {} are not the same as the parameters in {}.",
        &[distribution, starts],
      ))
    }
    ("CaputoD", [_, Expr::List(items), ..])
      if items.len() == 2
        && crate::functions::calculus_ast::is_invalid_variable(&items[0]) =>
    {
      Some(format_message_slots(
        "General::ivar: {} is not a valid variable.",
        &[&items[0]],
      ))
    }
    ("CoefficientRules" | "MonomialList", [_, variable, ..])
      if matches!(variable, Expr::Rule { .. } | Expr::BinaryOp { .. })
        && !(matches!(name, "CoefficientRules" | "MonomialList")
          && matches!(
            variable,
            Expr::BinaryOp {
              op: BinaryOperator::Power,
              ..
            }
          ))
        && !matches!(variable, Expr::Rule { pattern, .. }
          if matches!(pattern.as_ref(), Expr::Identifier(_)))
        || matches!(variable, Expr::FunctionCall { name, .. }
          if matches!(name.as_str(),
            "Plus" | "Times" | "UndirectedEdge" | "DirectedEdge")) =>
    {
      Some(format_message_slots(
        "General::ivar: {} is not a valid variable.",
        &[variable],
      ))
    }
    ("CrossingDetect", [Expr::List(_), tolerance, ..])
      if !super::arg_count::is_option_arg(tolerance)
        && !is_nonnegative(tolerance) =>
    {
      Some(format_message_slots(
        "CrossingDetect::tolnn: Tolerance specification {} must be a \
         non-negative number.",
        &[tolerance],
      ))
    }
    ("FindIndependentVertexSet", [graph, size, ..])
      if matches!(graph, Expr::FunctionCall { name, .. } if name == "Graph")
        && !super::arg_count::is_option_arg(size)
        && !is_size_specification(size) =>
    {
      Some(format_message_slots(
        "FindIndependentVertexSet::inv: The argument {} in {} is not a valid \
         parameter.",
        &[size, &unevaluated(name, args)],
      ))
    }
    ("FindInstance", [condition, _, rest @ ..])
      if is_no_statement(condition)
        && !matches!(rest.first(), Some(Expr::Identifier(d))
          if d == "Booleans")
        && !matches!(rest, [_, count, ..]
          if !crate::syntax::is_rule_expr(count)
            && !matches!(count, Expr::Integer(k) if *k > 0)) =>
    {
      let shown = match condition {
        Expr::List(items) => unevaluated("And", items),
        other => other.clone(),
      };
      Some(format_message_slots(
        "FindInstance::naqs: {} is not a quantified system of equations and \
         inequalities.",
        &[&shown],
      ))
    }
    (
      "ListConvolve" | "ListCorrelate",
      [kernel @ Expr::List(_), _, Expr::List(overhang), ..],
    ) if let rank = array_rank(kernel)
      && overhang.len() > rank.max(2) =>
    {
      Some(format!(
        "{name}::depth: The dimension {} of the overhang parameters exceeds \
         the rectangular rank of the kernel, {}.",
        overhang.len(),
        array_rank(kernel)
      ))
    }
    (
      "FindHamiltonianPath",
      [Expr::FunctionCall { name, args }, start, end],
    ) if name == "Graph"
      && matches!(args.first(), Some(Expr::List(vertices))
      if [start, end].iter().any(|v| {
        !vertices.iter().any(|w| crate::evaluator::expr_equal(v, w))
      })) =>
    {
      Some(format_message_slots(
        "FindHamiltonianPath::inv: The argument {} in {} is not a valid \
         vertex.",
        &[start, &call()],
      ))
    }
    ("SparseArray", [_, _, implicit @ Expr::List(_)]) => {
      Some(format_message_slots(
        "SparseArray::ilist: The implicit value {} in {} cannot be a list.",
        &[implicit, &call()],
      ))
    }
    ("ColumnForm", [_, horizontal, ..])
      if !matches!(horizontal, Expr::Identifier(s)
        if matches!(s.as_str(), "Left" | "Center" | "Right")) =>
    {
      Some(format_message_slots(
        "ColumnForm::colmh: Horizontal alignment specification {} is not \
         Left, Center or Right.",
        &[horizontal],
      ))
    }
    ("ColumnForm", [_, _, vertical])
      if !matches!(vertical, Expr::Identifier(s)
        if matches!(s.as_str(), "Below" | "Center" | "Above")) =>
    {
      Some(format_message_slots(
        "ColumnForm::colmv: Vertical alignment specification {} is not \
         Below, Center or Above.",
        &[vertical],
      ))
    }
    ("Solve" | "Reduce", [_, _, options @ ..])
      if let Some(modulus) = options.iter().find_map(|o| match o {
        Expr::Rule {
          pattern,
          replacement,
        } if matches!(pattern.as_ref(), Expr::Identifier(s)
          if s == "Modulus") =>
        {
          Some(replacement.as_ref())
        }
        _ => None,
      }) && !matches!(
        modulus,
        Expr::Integer(0 | 2..) | Expr::BigInteger(_)
      ) && !matches!(modulus, Expr::Identifier(s) if s == "Automatic") =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::rmod: Modulus {{}} must be a non-negative integer other \
           than 1."
        ),
        &[modulus],
      ))
    }
    ("WeierstrassInvariants", [periods @ Expr::List(items)])
      if items.len() == 2
        && items.iter().all(|p| try_eval_to_f64(p).is_some()) =>
    {
      Some(format_message_slots(
        "EllipticReducedHalfPeriods::nind: Half-periods {} are not \
         independent.",
        &[periods],
      ))
    }
    ("BSplineFunction" | "BezierFunction", [_, options @ ..])
      if let Some((option, _)) = options.iter().find_map(|o| match o {
        Expr::Rule {
          pattern,
          replacement,
        } if matches!(pattern.as_ref(), Expr::Identifier(s)
          if s == "SplineDegree")
          && !matches!(
            replacement.as_ref(),
            Expr::Integer(1..) | Expr::List(_)
          )
          && !matches!(replacement.as_ref(), Expr::Identifier(s)
            if s == "Automatic") =>
        {
          Some((o, replacement))
        }
        _ => None,
      }) =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::invdeg: The value of the option {{}} should be a \
           positive integer or a list of positive integers."
        ),
        &[option],
      ))
    }
    (
      "AsymptoticLess"
      | "AsymptoticLessEqual"
      | "AsymptoticGreater"
      | "AsymptoticGreaterEqual"
      | "AsymptoticEqual"
      | "AsymptoticEquivalent",
      [_, _, _, Expr::Rule { pattern, .. }],
    ) if !matches!(pattern.as_ref(), Expr::Identifier(o)
      if matches!(o.as_str(), "Assumptions" | "Direction" | "Method"
        | "PerformanceGoal" | "GenerateConditions")) =>
    {
      Some(format_message_slots(
        &format!("{name}::optx: Unknown option {{}} in {{}}."),
        &[pattern, &call()],
      ))
    }
    (
      "AsymptoticLess"
      | "AsymptoticLessEqual"
      | "AsymptoticGreater"
      | "AsymptoticGreaterEqual"
      | "AsymptoticEqual"
      | "AsymptoticEquivalent",
      [_, _, Expr::Rule { pattern, .. }, ..],
    ) if !matches!(pattern.as_ref(), Expr::List(_))
      && crate::functions::calculus_ast::is_invalid_variable(pattern) =>
    {
      Some(format_message_slots(
        &format!("{name}::ivar: {{}} is not a valid variable."),
        &[pattern],
      ))
    }
    (
      "AsymptoticLess"
      | "AsymptoticLessEqual"
      | "AsymptoticGreater"
      | "AsymptoticGreaterEqual"
      | "AsymptoticEqual"
      | "AsymptoticEquivalent",
      [_, _, Expr::Rule { pattern, .. }, ..],
    ) if let Expr::List(variables) = pattern.as_ref()
      && let Some(bad) = variables
        .iter()
        .find(|v| crate::functions::calculus_ast::is_invalid_variable(v)) =>
    {
      Some(format_message_slots(
        &format!("{name}::ivar: {{}} is not a valid variable."),
        &[bad],
      ))
    }
    (
      "AsymptoticLess"
      | "AsymptoticLessEqual"
      | "AsymptoticGreater"
      | "AsymptoticGreaterEqual"
      | "AsymptoticEqual"
      | "AsymptoticEquivalent",
      [
        _,
        _,
        limit @ Expr::Rule {
          pattern,
          replacement,
        },
        ..,
      ],
    ) if let (Expr::List(variables), Expr::List(points)) =
      (pattern.as_ref(), replacement.as_ref())
      && variables.len() != points.len() =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::lim: Limit specification {{}} is not of the form x -> x0."
        ),
        &[limit],
      ))
    }
    // An array of variables.
    ("D", [_, Expr::List(array)])
      if let [Expr::List(_), ..] = &array[..]
        && array.iter().all(|row| matches!(row, Expr::List(_)))
        && let Some(bad) = array.first().and_then(|row| match row {
          Expr::List(row) => row.iter().find(|v| {
            !matches!(v, Expr::List(_))
              && crate::functions::calculus_ast::is_invalid_variable(v)
          }),
          _ => None,
        }) =>
    {
      Some(format_message_slots(
        "D::ivar: {} is not a valid variable.",
        &[bad],
      ))
    }
    ("StringCases" | "StringSplit", [subject, _, ..])
      if crate::syntax::is_rule_expr(subject)
        || args.len() >= 3
          && !super::arg_count::is_option_arg(&args[2])
          && !matches!(subject, Expr::String(_) | Expr::List(_)) =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::strse: A string or list of strings is expected at \
         position 1 in {{}}."
        ),
        &[&call()],
      ))
    }
    ("EventData", [Expr::List(events), censoring @ Expr::List(flags)])
      if events.len() != flags.len()
        || flags.iter().any(|f| {
          !matches!(f, Expr::Integer(-1..=1))
            && !matches!(f, Expr::List(_) | Expr::String(_))
        }) =>
    {
      Some(format_message_slots(
        "EventData::cnsmsg: The argument {} is not a valid censoring \
         specification.",
        &[censoring],
      ))
    }
    (
      "ByteArrayToString",
      [
        bytes @ Expr::FunctionCall {
          name: head,
          args: of,
        },
        ..,
      ],
    ) if head == "ByteArray" && matches!(of.as_slice(), [Expr::List(_)]) => {
      Some(format_message_slots(
        "ByteArrayToString::barray: {} is not a ByteArray object or {}.",
        &[bytes],
      ))
    }
    ("NumericArray", [array @ Expr::List(_)])
      if crate::functions::calculus_ast::is_ragged(array) =>
    {
      Some(format_message_slots(
        "NumericArray::nata: Elements in {} are inconsistent with all \
         supported types.",
        &[array],
      ))
    }
    ("TensorContract", [_, Expr::List(pairs), ..])
      if let Some(pair) = pairs.iter().find(|p| {
        matches!(p, Expr::List(levels)
          if matches!(levels.as_slice(),
            [Expr::Integer(a), Expr::Integer(b)] if a == b))
      }) =>
    {
      Some(format_message_slots(
        "TensorContract::lvrep: Contraction {} contains repeated levels.",
        &[pair],
      ))
    }
    ("TensorContract", [_, pairs, ..])
      if crate::functions::list_helpers_ast::repeats_levels(pairs) =>
    {
      Some(format_message_slots(
        "TensorContract::lvreps: Contractions {} contain repeated levels.",
        &[pairs],
      ))
    }
    (
      "VectorLess" | "VectorLessEqual" | "VectorGreater" | "VectorGreaterEqual",
      [Expr::List(_), cone],
    ) if !matches!(cone, Expr::Identifier(_) | Expr::FunctionCall { .. })
      && !matches!(cone, Expr::List(parts)
        if matches!(parts.first(), Some(Expr::String(_))))
      && !matches!(cone, Expr::String(s) if s.ends_with("Cone")) =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::pconef: The value given in position 2 of {{}} should be a \
           specification of a proper convex cone or family of cones."
        ),
        &[cone],
      ))
    }
    (
      "Solve" | "SolveValues" | "NSolve" | "NSolveValues",
      [_, _, _, domain],
    ) if !crate::syntax::is_rule_expr(domain)
      && name == "SolveValues"
      && !matches!(domain, Expr::Identifier(d)
        if super::polynomial_functions::solve_domain_name(d)) =>
    {
      Some(format_message_slots(
        "SolveValues::bddom: Value {} of the domain argument should be \
         Complexes, Reals, Algebraics, Rationals, Integers, Primes or \
         Automatic.",
        &[domain],
      ))
    }
    ("Solve", [_, Expr::List(variables), ..])
      if !matches!(variables.as_slice(), [Expr::List(none)] if none.is_empty())
        && let Some(list) =
          variables.iter().find(|v| matches!(v, Expr::List(_))) =>
    {
      Some(format_message_slots(
        "Solve::ivar: {} is not a valid variable.",
        &[list],
      ))
    }
    ("Solve", [_, variables, eliminated @ Expr::Identifier(domain), ..])
      if let Some(variable) = elements(variables)
        .iter()
        .find(|v| crate::syntax::is_rule_expr(v)) =>
    {
      // What is no domain is reported first.
      if !super::polynomial_functions::solve_domain_name(domain) {
        crate::emit_message(&format_message_slots(
          "Solve::bdomv: Warning: {} is not a valid domain specification. \
           Assuming it is a variable to eliminate.",
          &[eliminated],
        ));
      }
      Some(format_message_slots(
        "Solve::ivar: {} is not a valid variable.",
        &[variable],
      ))
    }
    (
      "ShortestCurveDistance",
      [
        Expr::FunctionCall {
          name: region,
          args: of,
        },
        points @ ..,
      ],
    ) if let Some(dimension) = match region.as_str() {
      "Circle" => Some(2),
      "Sphere" => Some(3),
      "Line" => match of.first() {
        Some(Expr::List(points)) => match points.first() {
          Some(Expr::List(point)) => Some(point.len()),
          _ => None,
        },
        _ => None,
      },
      _ => None,
    } && (region == "Line"
      || !matches!(of.first(), Some(Expr::List(c)) if c.len() != dimension))
      && let Some(bad) = points.iter().find(|p| match p {
        Expr::List(c) => c.len() != dimension,
        Expr::FunctionCall { .. } => false,
        _ => true,
      }) =>
    {
      Some(format_message_slots(
        &format!(
          "ShortestCurveDistance::realnl: {{}} should be a real-valued point \
           or list of points in dimension {dimension}."
        ),
        &[bad],
      ))
    }
    ("Molecule", [first @ Expr::String(_), second])
      if !crate::syntax::is_rule_expr(second)
        && !matches!(second, Expr::List(_)) =>
    {
      Some(format_message_slots(
        "Molecule::nintrp: Unable to interpret {} as a name or chemical \
         identifier.",
        &[first],
      ))
    }
    ("IntegerName", [number, kind])
      if crate::functions::predicate_ast::is_numeric_q(number)
        || matches!(number, Expr::List(_)) =>
    {
      let kinds = match kind {
        Expr::List(items) => items.to_vec(),
        one => vec![one.clone()],
      };
      let known = |k: &Expr| {
        matches!(k, Expr::String(s)
          if INTEGER_NAME_TYPES.contains(&s.as_str())
            || INTEGER_NAME_LANGUAGES.contains(&s.as_str()))
          || matches!(k, Expr::FunctionCall { name, .. } if name == "Entity")
      };
      let bad = kinds.iter().find(|k| !known(k))?;
      // A list without any type is no list of types at all.
      let bad = if kinds.len() > 2 && !kinds.iter().any(known) {
        kind
      } else {
        bad
      };
      Some(format_message_slots(
        "IntegerName::inputs: {} is not a valid type.",
        &[bad],
      ))
    }
    // With options, such as a modulus, the matrix is checked as well.
    (
      "NullSpace" | "MatrixRank" | "Inverse",
      [matrix @ Expr::List(_), options @ ..],
    ) if !options.is_empty()
      && options.iter().all(crate::syntax::is_rule_expr)
      && matrix_rows(matrix).is_none() =>
    {
      let (tag, shape) = if name == "Inverse" {
        ("matsq", "square")
      } else {
        ("matrix", "rectangular")
      };
      Some(format_message_slots(
        &format!(
          "{name}::{tag}: Argument {{}} at position 1 is not a nonempty \
           {shape} matrix."
        ),
        &[matrix],
      ))
    }
    ("LinearSolve", [matrix @ Expr::List(_), options @ ..])
      if !options.is_empty()
        && options.iter().all(crate::syntax::is_rule_expr)
        && matrix_rows(matrix).is_none() =>
    {
      Some(format_message_slots(
        "LinearSolve::matrix: Argument {} at position 1 is not a nonempty \
         rectangular matrix.",
        &[matrix],
      ))
    }
    ("LinearSolve", [matrix @ Expr::List(_), _, options @ ..])
      if !options.is_empty()
        && options.iter().all(crate::syntax::is_rule_expr)
        && matrix_rows(matrix).is_none() =>
    {
      Some(format_message_slots(
        "LinearSolve::matrix: Argument {} at position 1 is not a nonempty \
         rectangular matrix.",
        &[matrix],
      ))
    }
    (
      "Eigenvalues"
      | "Eigenvectors"
      | "Eigensystem"
      | "Det"
      | "Inverse"
      | "MatrixPower"
      | "MatrixRank"
      | "RowReduce"
      | "NullSpace"
      | "CharacteristicPolynomial"
      | "MatrixExp"
      | "LUDecomposition"
      | "QRDecomposition"
      | "SingularValueDecomposition"
      | "SingularValueList"
      | "CholeskyDecomposition"
      | "PseudoInverse"
      | "LeastSquares"
      | "Minors"
      | "JordanDecomposition"
      | "SchurDecomposition"
      | "Norm",
      [matrix @ Expr::List(_), ..],
    ) if matrix_rows(matrix).is_some()
      && let Some(infinite) = infinite_or_indeterminate_entry(matrix) =>
    {
      Some(if infinite {
        format!("{name}::inf: Input matrix contains an infinite entry.")
      } else {
        format!("{name}::mindet: Input matrix contains an indeterminate entry.")
      })
    }
    ("ArcLength", [_, range, ..])
      if !matches!(range, Expr::List(items) if items.len() == 3)
        && !crate::syntax::is_rule_expr(range) =>
    {
      // The bounds `t_min` and `t_max` have their subscripts a line below.
      let line = format!(
        "ArcLength::vars: Integration range specification {} is not of the \
         form {{t, t   , t   }}.",
        crate::syntax::expr_to_output(range)
      );
      let indent = line.chars().count() - "   , t   }.".len();
      Some(format!("{line}\n{}min   max", " ".repeat(indent)))
    }
    ("ArcLength" | "Area" | "Volume", [_, ranges @ ..])
      if let Some(bad) = ranges.iter().find_map(|r| match r {
        Expr::List(items) if items.len() == 3 => items
          .first()
          .filter(|v| crate::functions::calculus_ast::is_invalid_variable(v)),
        _ => None,
      }) =>
    {
      Some(format_message_slots(
        &format!("{name}::ivar: {{}} is not a valid variable."),
        &[bad],
      ))
    }
    ("ByteArrayToString", [Expr::FunctionCall { name: h, .. }, encoding])
      if h == "ByteArray"
        && !matches!(encoding, Expr::String(_))
        && !crate::syntax::is_rule_expr(encoding) =>
    {
      Some(format_message_slots(
        "ByteArrayToString::string: String expected at position 2 in {}.",
        &[&unevaluated(name, args)],
      ))
    }
    ("FindSequenceFunction", [Expr::List(_), _, rest @ ..])
      if !rest.is_empty() && !rest.iter().all(crate::syntax::is_rule_expr) =>
    {
      Some(format_message_slots(
        "FindSequenceFunction::nonopt: Options expected (instead of {}) \
         beyond position 2 in {}. An option must be a rule or a list of rules.",
        &[&Expr::List(rest.to_vec().into()), &unevaluated(name, args)],
      ))
    }
    ("LDLDecomposition", []) => Some(
      "LDLDecomposition::argx: LDLDecomposition called with 0 arguments; 1 \
       argument is expected."
        .to_string(),
    ),
    ("DiscreteLyapunovSolve", [matrix @ Expr::List(rows), _, ..])
      if rows.is_empty()
        || !rows.iter().all(
          |r| matches!(r, Expr::List(cells) if cells.len() == rows.len()),
        ) =>
    {
      Some(format_message_slots(
        "DiscreteLyapunovSolve::matsq: Argument {} at position 1 is not a \
         nonempty square matrix.",
        &[matrix],
      ))
    }
    ("DifferenceDelta", [_, spec @ Expr::List(items), ..])
      if matches!(items.len(), 2 | 3)
        && crate::functions::predicate_ast::is_numeric_q(&items[1])
        && !matches!(items[1], Expr::Integer(n) if n >= 0) =>
    {
      Some(format_message_slots(
        "DifferenceDelta::dvar: Difference specifier {} does not have the \
         form {variable, n} or {variable, n, h}, where n is a non-negative \
         machine integer.",
        &[spec],
      ))
    }
    ("HermiteDecomposition", [Expr::List(_), ..])
      if let Some(infinite) = infinite_or_indeterminate_entry(&args[0]) =>
    {
      Some(if infinite {
        format!("{name}::inf: Input matrix contains an infinite entry.")
      } else {
        format!("{name}::mindet: Input matrix contains an indeterminate entry.")
      })
    }
    (
      "LyapunovSolve" | "DiscreteLyapunovSolve" | "LinearSolve",
      [Expr::List(_), ..],
    ) if let Some(infinite) =
      args.iter().find_map(infinite_or_indeterminate_entry) =>
    {
      Some(if infinite {
        format!("{name}::inf: Input matrix contains an infinite entry.")
      } else {
        format!("{name}::mindet: Input matrix contains an indeterminate entry.")
      })
    }
    ("LinearProgramming", [cost @ Expr::List(items), ..])
      if items.iter().any(|e| matches!(e, Expr::List(_))) =>
    {
      Some(format_message_slots(
        "LinearProgramming::lprank1: {} is not a vector.",
        &[cost],
      ))
    }
    (
      "CholeskyDecomposition",
      [
        _,
        ..,
        Expr::Rule {
          pattern: option, ..
        },
      ],
    ) if matches!(option.as_ref(), Expr::Identifier(o)
      if !crate::evaluator::functions::is_builtin_symbol(o)) =>
    {
      Some(format_message_slots(
        "CholeskyDecomposition::optx: Unknown option {} in {}.",
        &[option, &call()],
      ))
    }
    ("CholeskyDecomposition", [matrix @ Expr::List(rows), _, ..])
      if rows.iter().all(
        |r| matches!(r, Expr::List(cells) if cells.len() == rows.len()),
      ) && matches!(
        crate::evaluator::evaluate_function_call_ast(
          "HermitianMatrixQ",
          std::slice::from_ref(matrix),
        ),
        Ok(Expr::Identifier(ref s)) if s == "False"
      ) =>
    {
      Some(format_message_slots(
        "CholeskyDecomposition::herm: The matrix {} is not Hermitian or real \
         and symmetric.",
        &[matrix],
      ))
    }
    ("Threshold", [data, Expr::List(spec)])
      if let [Expr::String(method), delta] = &spec[..]
        && matches!(method.as_str(), "Hard" | "Soft")
        && (matches!(
          delta,
          Expr::Identifier(_) | Expr::String(_) | Expr::List(_)
        ) || crate::functions::predicate_ast::is_numeric_q(delta)
          && try_eval_to_f64(delta).is_none()) =>
    {
      Some(format_message_slots(
        "Threshold::bdelta: {} is not a valid threshold value or method.",
        &[&if crate::syntax::contains_inexact(data)
          && crate::functions::predicate_ast::is_numeric_q(delta)
        {
          crate::functions::math_ast::n_eval(delta)
            .unwrap_or_else(|_| delta.clone())
        } else {
          delta.clone()
        }],
      ))
    }
    (
      "ArcCurvature" | "FrenetSerretSystem",
      [_, var @ Expr::Identifier(infinity)],
    ) if infinity == "Infinity" => Some(format_message_slots(
      &format!("{name}::ivar: {{}} is not a valid variable."),
      &[var],
    )),
    ("LinearProgramming", [Expr::List(_), matrix, Expr::List(_), ..])
      if match matrix {
        Expr::List(rows) => {
          !rows.is_empty()
            && !rows.iter().any(|row| matches!(row, Expr::List(_)))
        }
        Expr::FunctionCall { name, args } => {
          name != "SparseArray"
            || matches!(args.first(), Some(Expr::List(rows))
              if rows.iter().any(|row| matches!(row, Expr::List(_))))
        }
        _ => true,
      } =>
    {
      Some(format_message_slots(
        "LinearProgramming::lprank2: {} is not a matrix.",
        &[matrix],
      ))
    }
    ("LinearProgramming", [_, matrix @ Expr::List(rows), _, ..])
      if let Some(Expr::List(first)) = rows.first()
        && rows.iter().any(
          |r| !matches!(r, Expr::List(cells) if cells.len() == first.len()),
        ) =>
    {
      Some(format_message_slots(
        "LinearProgramming::lprank2: {} is not a matrix.",
        &[matrix],
      ))
    }
    ("LinearProgramming", [_, _, bounds @ Expr::List(rows), ..])
      if rows.iter().any(|row| {
        matches!(row, Expr::List(pair) if pair.len() == 2
          && !matches!(try_eval_to_f64(&pair[1]), Some(-1.0 | 0.0 | 1.0)))
      }) =>
    {
      Some(format_message_slots(
        "LinearProgramming::lpsg: The second column of {} must be a vector \
         consisting of -1, 1 or 0, indicating, respectively, inequalities \
         with <=, => or equality.",
        &[bounds],
      ))
    }
    (
      "NumberFieldClassNumber"
      | "NumberFieldIntegralBasis"
      | "NumberFieldRootsOfUnity",
      [number],
    ) if !matches!(number, Expr::List(_))
      && !crate::evaluator::evaluate_function_call_ast(
        "Element",
        &[number.clone(), Expr::Identifier("Algebraics".to_string())],
      )
      .is_ok_and(|b| matches!(b, Expr::Identifier(ref b) if b == "True")) =>
    {
      let head = if name == "NumberFieldClassNumber" {
        "NumberFieldDiscriminant"
      } else {
        name
      };
      Some(format_message_slots(
        &format!("{head}::nalg: {{}} is not an explicit algebraic number."),
        &[number],
      ))
    }
    (
      "SubresultantPolynomials" | "SubresultantPolynomialRemainders",
      [_, _, _, option],
    ) if let Some((Expr::Identifier(o), Expr::Integer(p), _)) =
      crate::functions::expr_form::rule_parts(option)
      && o == "Modulus"
      && *p != 0
      && !crate::functions::math_ast::is_prime_i128(p.abs()) =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::modp: The value of the option {{}} should be a prime \
           number or zero."
        ),
        &[option],
      ))
    }
    (
      "SubresultantPolynomials" | "SubresultantPolynomialRemainders",
      [_, _, var, ..],
    ) if crate::functions::calculus_ast::is_invalid_variable(var) => {
      Some(format_message_slots(
        &format!("{name}::ivar: {{}} is not a valid variable."),
        &[var],
      ))
    }
    ("BSplineFunction", [Expr::List(points), dimension, ..])
      if !super::arg_count::is_option_arg(dimension)
        && !points.is_empty()
        && !matches!(dimension, Expr::Integer(n)
          if (1..=list_depth(&args[0])).contains(n)) =>
    {
      let depth = list_depth(&args[0]);
      Some(format_message_slots(
        &format!(
          "BSplineFunction::invlvl: Argument {{}} at position 2 should be a \
           positive integer that should not exceed {depth}, the depth of the \
           given array."
        ),
        &[dimension],
      ))
    }
    ("DSolve" | "RSolve", [_, functions, _, ..])
      if let Some(function) = match functions {
        Expr::List(functions) => functions.iter().collect::<Vec<_>>(),
        one => vec![one],
      }
      .into_iter()
      .find(|f| {
        matches!(
          f,
          Expr::Comparison { .. }
            | Expr::BinaryOp {
              op: crate::syntax::BinaryOperator::Plus
                | crate::syntax::BinaryOperator::Minus,
              ..
            }
        ) || matches!(f, Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "Plus" | "Times"))
          || matches!(f, Expr::String(_))
          || crate::functions::predicate_ast::is_numeric_q(f)
      }) =>
    {
      Some(format_message_slots(
        &format!("{name}::dsfun: {{}} cannot be used as a function."),
        &[function],
      ))
    }
    (
      "NDSolveValue" | "ParametricNDSolve" | "ParametricNDSolveValue",
      [_, _, variable, ..],
    ) if let bad = match variable {
      Expr::List(range) => range.first().unwrap_or(variable),
      one => one,
    } && crate::functions::predicate_ast::is_numeric_q(bad) =>
    {
      Some(format_message_slots(
        &format!(
          "{}::dsvar: {{}} cannot be used as a variable.",
          name.replace("ParametricNDSolveValue", "ParametricNDSolve")
        ),
        &[bad],
      ))
    }
    // The unknown is applied to another number of arguments.
    (
      "NDSolveValue",
      [equations, Expr::Identifier(unknown), Expr::List(range)],
    ) if let [Expr::Identifier(_), _, _] = &range[..]
      && let Some(misused) = application_with_other_count(
        equations,
        std::slice::from_ref(unknown),
        1,
      ) =>
    {
      Some(format_message_slots(
        "NDSolveValue::dvlen: The function {} does not have the same number \
         of arguments as independent variables (1).",
        &[misused],
      ))
    }
    // A built-in function is no unknown.
    ("DSolve", [_, functions, variables, ..])
      if let Some(bad) = builtin_call_as_unknown(functions, variables) =>
    {
      Some(format_message_slots(
        "DSolve::ivar: {} is not a valid variable.",
        &[&bad],
      ))
    }
    // The coordinates are given as a list.
    (
      "FromPolarCoordinates"
      | "ToPolarCoordinates"
      | "FromSphericalCoordinates"
      | "ToSphericalCoordinates",
      [coordinates],
    ) if !matches!(coordinates, Expr::List(items)
      if items.iter().all(|e| !matches!(e, Expr::List(_)))
        || matches!(&items[0], Expr::List(first)
          if items.iter().all(|e| matches!(e, Expr::List(row)
            if row.len() == first.len())))) =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::rectt: Rectangular array expected at position 1 in \
         ToPolarCoordinates[{{}}]."
        ),
        &[coordinates],
      ))
    }
    // A radius is not negative, the angle around the axis goes from -Pi to
    // Pi and the others from 0 to Pi.
    (
      "FromPolarCoordinates" | "FromSphericalCoordinates",
      [coordinates @ Expr::List(items)],
    ) if let Some(point) = if matches!(items.first(), Some(Expr::List(_))) {
      items.iter().find(|p| is_beyond_polar_range(p))
    } else {
      Some(coordinates).filter(|p| is_beyond_polar_range(p))
    } =>
    {
      let kind = if name == "FromPolarCoordinates" {
        "polar or hyperspherical"
      } else {
        "spherical"
      };
      Some(format_message_slots(
        &format!(
          "{name}::bdpt: Evaluation point {{}} is not a valid set of {kind} \
           coordinates."
        ),
        &[point],
      ))
    }
    ("HankelMatrix", [column, row])
      if !super::arg_count::is_option_arg(row)
        && (crate::functions::predicate_ast::is_numeric_q(column)
          || matches!(column, Expr::List(c) if c.is_empty())) =>
    {
      Some(format_message_slots(
        "HankelMatrix::vector: Argument {} at position 1 is not a nonempty \
         vector.",
        &[column],
      ))
    }
    ("FindMaximumFlow", [graph, _, _, ..])
      if crate::functions::predicate_ast::is_numeric_q(graph)
        || matches!(graph, Expr::String(_))
        || matches!(graph, Expr::FunctionCall { name, .. }
          if !crate::evaluator::functions::is_builtin_symbol(name))
        || matches!(graph, Expr::FunctionCall { name, args }
          if name == "Graph" && args.len() > 1
            && matches!(&args[0], Expr::List(_))
            && !matches!(&args[1], Expr::List(_) | Expr::Rule { .. })) =>
    {
      Some(format_message_slots(
        "FindMaximumFlow::graph: A graph object is expected at position 1 in \
         {}.",
        &[&unevaluated(name, args)],
      ))
    }
    // A matrix of capacities or costs is square.
    (
      "FindMinimumCostFlow" | "FindMaximumFlow",
      [matrix @ Expr::List(rows), _, _, ..],
    ) if !rows.is_empty()
      && !rows
        .iter()
        .all(|r| matches!(r, Expr::List(row) if row.len() == rows.len()))
      && rows.iter().all(|r| matches!(r, Expr::List(_))) =>
    {
      let _ = matrix;
      Some(format_message_slots(
        &format!(
          "{name}::graph: A graph object is expected at position 1 in {{}}."
        ),
        &[&unevaluated(name, args)],
      ))
    }
    ("Asymptotic" | "DiscreteAsymptotic", [_, middle, last])
      if (crate::functions::predicate_ast::is_numeric_q(middle)
        || matches!(middle, Expr::Rule { .. }))
        && let Some((option @ Expr::Identifier(o), _, _)) =
          crate::functions::expr_form::rule_parts(last)
        && !crate::evaluator::functions::is_builtin_symbol(o) =>
    {
      Some(format_message_slots(
        &format!("{name}::optx: Unknown option {{}} in {{}}."),
        &[option, &call()],
      ))
    }
    ("Nearest", [data @ Expr::List(items)])
      if items.iter().all(|i| matches!(i, Expr::List(_)))
        && crate::functions::calculus_ast::is_ragged(data)
        || items
          .iter()
          .map(|i| {
            matches!(i, Expr::List(c)
              if c.iter().any(|c| matches!(c, Expr::List(_))))
          })
          .collect::<std::collections::HashSet<_>>()
          .len()
          > 1 =>
    {
      Some(format_message_slots(
        "Nearest::near1: {} is neither a list of real points nor a valid \
         list of rules.",
        &[data],
      ))
    }
    ("Nearest", [data @ Expr::List(items)]) if items.is_empty() => {
      Some(format_message_slots(
        "Nearest::near1: {} is neither a list of real points nor a valid \
         list of rules.",
        &[data],
      ))
    }
    ("SparseArray", [array @ Expr::List(items)])
      if items.iter().all(|i| matches!(i, Expr::List(_)))
        && crate::functions::calculus_ast::is_ragged(array) =>
    {
      Some(format_message_slots(
        "SparseArray::rect: List of rules or nonempty rectangular array \
         expected at position 1 in {}.",
        &[&call()],
      ))
    }
    ("Orthogonalize", [array @ Expr::List(_), ..])
      if crate::functions::calculus_ast::is_ragged(array) =>
    {
      Some(format_message_slots(
        "Orthogonalize::ornt: The first argument {} is incorrect. It should \
         be a vector, matrix or tensor.",
        &[array],
      ))
    }
    ("FindEulerianCycle", [Expr::FunctionCall { name: graph, .. }, count])
      if graph == "Graph"
        && !super::arg_count::is_option_arg(count)
        && !matches!(count, Expr::Integer(1..))
        && !matches!(count, Expr::Identifier(a) if a == "All" || a == "Infinity") =>
    {
      Some(format_message_slots(
        "FindEulerianCycle::inv: The argument {} in {} is not a valid \
         parameter.",
        &[count, &call()],
      ))
    }
    (
      "GraphUnion" | "GraphIntersection" | "GraphDifference"
      | "GraphDisjointUnion" | "GraphSum" | "GraphJoin" | "GraphProduct",
      [Expr::FunctionCall { name: graph, .. }, others @ ..],
    ) if graph == "Graph"
      && let Some(at) = others.iter().position(|o| {
        !super::arg_count::is_option_arg(o)
          && !matches!(o, Expr::String(_) | Expr::List(_) | Expr::Identifier(_))
          && !matches!(o, Expr::FunctionCall { name, .. } if name == "Graph")
      }) =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::graph: A graph object is expected at position {} in {{}}.",
          at + 2
        ),
        &[&call()],
      ))
    }
    ("GraphPower", [Expr::FunctionCall { .. }, _, extra, ..])
      if !super::arg_count::is_option_arg(extra) =>
    {
      Some(format!(
        "GraphPower::argt: GraphPower called with {} arguments; 1 or 2 \
         arguments are expected.",
        args.len()
      ))
    }
    (
      "AtomCount" | "BondCount" | "MoleculeValue" | "AtomList" | "BondList",
      [
        molecule @ Expr::FunctionCall {
          name: head,
          args: parts,
        },
        ..,
      ],
    ) if head == "Molecule"
      && matches!(&parts[..], [Expr::String(_), other, ..]
        if !super::arg_count::is_option_arg(other)) =>
    {
      Some(format_message_slots(
        &format!("{name}::mol: Argument {{}} is not a valid molecule."),
        &[molecule],
      ))
    }
    (
      "NumericArray",
      [
        Expr::FunctionCall { .. } | Expr::String(_),
        Expr::String(_),
        ..,
      ],
    ) => Some(format_message_slots(
      "NumericArray::lend: The argument at position 1 in {} should be a \
         list of data.",
      &[&call()],
    )),
    ("WienerFilter", [array @ Expr::List(_), ..])
      if !entries_all(array, &|e: &Expr| {
        try_eval_to_f64(e).is_some()
          && !crate::functions::predicate_ast::is_complex_number(e)
      }) =>
    {
      Some(format_message_slots(
        "WienerFilter::imginv: Expecting an image or a nonempty real numeric \
         array instead of {}.",
        &[array],
      ))
    }
    ("ComponentMeasurements", [labels @ Expr::List(rows), _, ..])
      if rows.iter().all(|r| matches!(r, Expr::List(_)))
        && !entries_all(labels, &|e: &Expr| matches!(e, Expr::Integer(_))) =>
    {
      Some(format_message_slots(
        "ComponentMeasurements::invsegs: Expecting a label matrix of machine \
         integers instead of {}.",
        &[labels],
      ))
    }
    ("RotationTransform", [_, _, axis])
      if matches!(axis, Expr::List(rows)
        if !rows.is_empty() && rows.iter().all(|r| matches!(r, Expr::List(_)))) =>
    {
      Some(format_message_slots(
        "RotationTransform::inpv: {} is not a vector.",
        &[axis],
      ))
    }
    ("Map" | "Apply", [_, _, rest @ ..])
      if let Some(option) = rest.iter().find(|e| {
        matches!(
          crate::functions::expr_form::rule_parts(e),
          Some((Expr::Identifier(o) | Expr::String(o), ..)) if o != "Heads"
        )
      }) && rest.len() <= 2 =>
    {
      let (option, ..) = crate::functions::expr_form::rule_parts(option)?;
      Some(format_message_slots(
        &format!("{name}::optx: Unknown option {{}} in {{}}."),
        &[option, &unevaluated(name, args)],
      ))
    }
    ("NRoots", [equation, variable])
      if matches!(variable, Expr::FunctionCall { name, .. }
        if !crate::evaluator::functions::is_builtin_symbol(name))
        && matches!(equation, Expr::Comparison { .. })
        && !crate::syntax::any_child(equation, &mut |side: &Expr| {
          crate::functions::dsolve_tools::mentions_head(
            side,
            match variable {
              Expr::FunctionCall { name, .. } => name,
              _ => "",
            },
          )
        }) =>
    {
      Some(format_message_slots(
        "NRoots::nnumeq: {} is expected to be a polynomial equation in the \
         variable {} with numeric coefficients.",
        &[equation, variable],
      ))
    }
    (
      "RecurrenceTable",
      [
        _,
        target @ Expr::FunctionCall {
          args: arguments, ..
        },
        Expr::List(range),
        ..,
      ],
    ) if let Some(index @ Expr::Identifier(n)) = range.first()
      && arguments
        .iter()
        .filter(|a| matches!(a, Expr::Identifier(v) if v == n))
        .count()
        > 1 =>
    {
      Some(format_message_slots(
        "RecurrenceTable::ivar2: The independent variable {} should not \
         appear in two different arguments of the dependent variable {}.",
        &[index, target],
      ))
    }
    ("RecurrenceTable", [_, _, Expr::List(range)])
      if let [
        index @ (Expr::Integer(_) | Expr::Real(_) | Expr::String(_)),
        _,
        ..,
      ] = &range[..] =>
    {
      Some(format_message_slots(
        "RecurrenceTable::dsvar: {} cannot be used as a variable.",
        &[index],
      ))
    }
    ("RecurrenceTable", [_, Expr::List(functions), ..])
      if let Some(bad) = functions
        .iter()
        .find(|f| matches!(f, Expr::Integer(_) | Expr::Real(_))) =>
    {
      Some(format_message_slots(
        "RecurrenceTable::dsfun: {} cannot be used as a function.",
        &[bad],
      ))
    }
    ("MusicPitch" | "MusicInterval", [_, properties])
      if let Some(text) =
        crate::functions::music_ast::conflicting_property(name, args) =>
    {
      Some(format_message_slots(&text, &[properties]))
    }
    ("MusicPitch" | "MusicInterval", [_, properties])
      if !matches!(properties, Expr::List(_) | Expr::Association(_))
        && crate::functions::music_ast::with_new_value(name, args)
          .is_none() =>
    {
      Some(format_message_slots(
        &format!("{name}::passc: {{}} is not a valid property association."),
        &[properties],
      ))
    }
    ("MusicChord", [root, beats])
      if let Some(bad) = {
        let unusable = |e: &Expr| match e {
          Expr::FunctionCall { name, .. } => {
            !name.starts_with("Music") && try_eval_to_f64(e).is_none()
          }
          Expr::BinaryOp { .. }
          | Expr::UnaryOp { .. }
          | Expr::Identifier(_) => try_eval_to_f64(e).is_none(),
          _ => false,
        };
        [root, beats].into_iter().find(|e| unusable(e))
      } =>
    {
      Some(format_message_slots(
        "MusicChord::pvinv2: {} is not a valid value for the \"Duration\" \
         property.",
        &[bad],
      ))
    }
    ("MusicNote" | "MusicChord", [_, _, extra, ..])
    | ("MusicRest", [_, _, extra] | [_, extra])
      if !matches!(extra, Expr::Association(_)) =>
    {
      Some(match extra {
        Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
          format_message_slots(
            &format!("{name}::optx: Unknown option {{}} in {{}}."),
            &[pattern, &unevaluated(name, args)],
          )
        }
        _ => format_message_slots(
          &format!("{name}::passc: {{}} is not a valid property association."),
          &[extra],
        ),
      })
    }
    ("MusicChord", [duration])
      if match duration {
        Expr::String(_)
        | Expr::List(_)
        | Expr::Association(_)
        | Expr::Rule { .. }
        | Expr::RuleDelayed { .. } => false,
        Expr::Identifier(s) if s == "True" || s == "False" => false,
        Expr::FunctionCall { name, .. } if name.starts_with("Music") => false,
        _ => try_eval_to_f64(duration).is_none_or(|d| d < 0.0),
      } =>
    {
      Some(format_message_slots(
        "MusicChord::pvinv2: {} is not a valid value for the \"Duration\" \
         property.",
        &[duration],
      ))
    }
    ("MusicNote" | "MusicChord", [root @ Expr::String(_), beats])
      if if crate::functions::predicate_ast::is_numeric_q(beats) {
        crate::functions::math_ast::try_eval_to_f64(beats)
          .is_none_or(|b| b < 0.0 || (b == 0.0 && name == "MusicNote"))
      } else {
        match beats {
          Expr::String(_) => crate::functions::music_ast::music_duration(
            std::slice::from_ref(beats),
          )
          .is_none_or(|d| {
            matches!(&d, Expr::FunctionCall { args, .. }
              if matches!(&args[..], [Expr::String(_)]))
          }),
          Expr::Identifier(_) | Expr::List(_) => true,
          Expr::FunctionCall { name, .. } => !name.starts_with("Music"),
          _ => false,
        }
      } =>
    {
      // (The pitch of a note comes first.)
      let pitch = name == "MusicNote"
        && crate::functions::music_ast::music_note(std::slice::from_ref(root))
          .is_none_or(|n| {
            matches!(&n, Expr::FunctionCall { args, .. }
              if matches!(&args[..], [Expr::String(_)]))
          });
      Some(format_message_slots(
        &format!(
          "{name}::pvinv2: {{}} is not a valid value for the \"{}\" \
           property.",
          if pitch { "Pitch" } else { "Duration" }
        ),
        &[if pitch { root } else { beats }],
      ))
    }
    (
      "TuttePolynomial",
      [graph @ Expr::FunctionCall { name: head, .. }, at],
    ) if head == "Graph"
      && !matches!(at, Expr::List(pair) if pair.len() == 2) =>
    {
      Some(format_message_slots(
        "TuttePolynomial::inv: The argument {} in {} is not a valid \
         parameter.",
        &[at, &unevaluated(name, &[graph.clone(), at.clone()])],
      ))
    }
    ("Differences", [Expr::FunctionCall { name: head, .. }, ..])
      if matches!(head.as_str(), "BooleanFunction" | "Graph") =>
    {
      Some(format_message_slots(
        "Differences::listrp: List, SparseArray object or structured array \
         expected at position 1 in {}.",
        &[&{
          let mut args = args.to_vec();
          // (A Boolean function shows the number of its variables.)
          if let Expr::FunctionCall {
            name: head,
            args: parts,
          } = &args[0]
            && head == "BooleanFunction"
            && let Some(Expr::Rule { replacement, .. }) = parts.first()
            && let Expr::List(diagram) = replacement.as_ref()
            && let Some(Expr::Integer(n)) = diagram.first()
          {
            args[0] = crate::helpers::call1(
              "BooleanFunction",
              Expr::Identifier(format!("<{}>", n.abs())),
            );
          }
          unevaluated(name, &args)
        }],
      ))
    }
    ("MusicDuration", [Expr::Association(pairs)])
      if let Some((_, value)) = pairs
        .iter()
        .find(|(key, _)| matches!(key, Expr::String(s) if s == "Duration"))
        && !matches!(value, Expr::FunctionCall { name, .. }
        if name.starts_with("Music"))
        && crate::functions::math_ast::try_eval_to_f64(value)
          .is_none_or(|v| v <= 0.0) =>
    {
      Some(format_message_slots(
        "MusicDuration::pvinv2: {} is not a valid value for the \
         \"Duration\" property.",
        &[value],
      ))
    }
    ("MusicDuration", [first, last])
      if !matches!(first, Expr::String(_))
        && !matches!(first, Expr::Association(_))
        && !matches!(last, Expr::Association(_)) =>
    {
      [first, last]
        .into_iter()
        .find(|e| try_eval_to_f64(e).is_none_or(|v| v <= 0.0))
        .map(|bad| {
          format_message_slots(
            "MusicDuration::pvinv2: {} is not a valid value for the \
             \"Beats\" property.",
            &[bad],
          )
        })
    }
    ("MusicDuration", [named @ Expr::String(_)])
      if crate::functions::music_ast::music_duration(args).is_none() =>
    {
      Some(format_message_slots(
        "MusicDuration::durinv: Expecting a positive real number, a string or \
         a Quantity object representing beats instead of {}.",
        &[named],
      ))
    }
    ("MusicDuration", [Expr::String(_), beats] | [beats])
      if !matches!(beats, Expr::String(_) | Expr::Association(_))
        || args.len() == 2 =>
    {
      let positive = crate::functions::math_ast::try_eval_to_f64(beats)
        .is_some_and(|b| b > 0.0);
      (!positive
        && !matches!(beats, Expr::FunctionCall { name, .. }
          if name.starts_with("Music"))
        && (args.len() == 2
          || crate::functions::predicate_ast::is_numeric_q(beats)
          || matches!(beats, Expr::Identifier(_) | Expr::List(_))))
      .then(|| {
        format_message_slots(
          "MusicDuration::pvinv2: {} is not a valid value for the \
           \"Beats\" property.",
          &[beats],
        )
      })
    }
    ("MusicPitch", [midi])
      if try_eval_to_f64(midi).is_some_and(|n| n > 127.0) =>
    {
      Some(format_message_slots(
        "MusicPitch::pvinv2: {} is not a valid value for the \
         \"MIDINumber\" property.",
        &[midi],
      ))
    }
    ("MusicPitch", [pitch])
      if !matches!(pitch, Expr::String(_) | Expr::Association(_))
        && !matches!(pitch, Expr::FunctionCall { name, .. }
          if name.starts_with("Music")
            || matches!(name.as_str(), "Quantity" | "SoundNote"))
        && !crate::syntax::is_rule_expr(pitch)
        && !crate::functions::predicate_ast::is_numeric_q(pitch) =>
    {
      Some(format_message_slots(
        "MusicPitch::pvinv2: {} is not a valid value for the \"Accidental\" \
         property.",
        &[pitch],
      ))
    }
    ("TreeExpression", [_, structure])
      if !matches!(structure, Expr::String(s)
      if matches!(
        s.as_str(),
        "HeadTrees" | "Heads" | "Subexpressions" | "Atoms"
      )) && !crate::syntax::is_rule_expr(structure) =>
    {
      Some(format_message_slots(
        "TreeExpression::struct: {} is not a valid expression structure. \
         Valid structures include \"HeadTrees\", \"Heads\", \
         \"Subexpressions\" and \"Atoms\".",
        &[structure],
      ))
    }
    ("MusicInterval", [size])
      if !matches!(size, Expr::String(_) | Expr::Association(_))
        && !matches!(size, Expr::FunctionCall { name, .. }
          if name.starts_with("Music"))
        && crate::functions::math_ast::try_eval_to_f64(size)
          .is_none_or(f64::is_infinite) =>
    {
      Some(format_message_slots(
        "MusicInterval::pvinv2: {} is not a valid value for the \
         \"Semitones\" property.",
        &[size],
      ))
    }
    ("PadeApproximant", [_, spec @ Expr::List(parts)]) if parts.len() == 2 => {
      Some(format_message_slots(
        "PadeApproximant::sspec: {} is not a valid expansion point \
         specification.",
        &[spec],
      ))
    }
    ("PadeApproximant", [_, Expr::List(spec)]) if spec.len() == 3 => {
      if matches!(&spec[0], Expr::List(_))
        || crate::functions::calculus_ast::is_invalid_variable(&spec[0])
      {
        return Some(format_message_slots(
          "PadeApproximant::ivar: {} is not a valid variable.",
          &[&spec[0]],
        ));
      }
      if let Expr::List(orders) = &spec[2]
        && let Some(at) =
          orders.iter().position(|n| matches!(n, Expr::Integer(..0)))
        && orders.len() == 2
      {
        return Some(
          format_message_slots(
            &format!(
              "PadeApproximant::intnm: Non-negative machine-sized integer \
             expected at position \u{1}3, {}\u{2} in {{}}.",
              at + 1
            ),
            &[&args[1]],
          )
          .replace('\u{1}', "{")
          .replace('\u{2}', "}"),
        );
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
    ("FindFit" | "NonlinearModelFit", [_, _, Expr::List(_), var, ..])
      if matches!(
        var,
        Expr::BinaryOp { .. } | Expr::UnaryOp { .. } | Expr::String(_)
      ) || matches!(var, Expr::FunctionCall { name, .. }
        if matches!(name.as_str(), "Plus" | "Times" | "Power")) =>
    {
      Some(format_message_slots(
        "General::ivar: {} is not a valid variable.",
        &[var],
      ))
    }
    (
      "Variance" | "StandardDeviation" | "Skewness" | "Kurtosis",
      [data @ Expr::Association(pairs)],
    ) if pairs.len() == 1 && !matches!(pairs[0].1, Expr::List(_)) => {
      Some(format_message_slots(
        &format!(
          "{name}::shlen: The argument {{}} should have at least two elements."
        ),
        &[data],
      ))
    }
    ("Limit", [_, spec, ..])
      if let Some(variables) = match spec {
        Expr::List(rules) => rules
          .iter()
          .map(|r| match r {
            Expr::Rule { pattern, .. } => Some(pattern.as_ref().clone()),
            _ => None,
          })
          .collect::<Option<Vec<_>>>(),
        Expr::Rule { pattern, .. } => match pattern.as_ref() {
          Expr::List(variables) => Some(variables.to_vec()),
          _ => None,
        },
        _ => None,
      } && variables.iter().enumerate().any(|(i, v)| {
        variables[..i]
          .iter()
          .any(|w| crate::evaluator::expr_equal(v, w))
      }) =>
    {
      Some(format_message_slots(
        "Limit::repv: Variable list {} contains repeated variables.",
        &[&Expr::List(variables.into())],
      ))
    }
    ("Minimize" | "Maximize" | "NMinimize" | "NMaximize", [_, vars, ..])
      if let Some(bad) = match vars {
        Expr::List(vars) => vars.iter().collect(),
        one => vec![one],
      }
      .into_iter()
      .find(|v| {
        matches!(v, Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "Tree" | "Graph"))
          || matches!(v, Expr::Association(_))
      }) =>
    {
      Some(format_message_slots(
        &format!("{name}::ivar: {{}} is not a valid variable."),
        &[bad],
      ))
    }
    ("FindFit" | "NonlinearModelFit", [_, _, Expr::List(parameters), ..])
      if let Some(bad) = parameters.iter().find(|p| {
        matches!(
          p,
          Expr::BinaryOp { .. } | Expr::UnaryOp { .. } | Expr::Integer(_)
        ) || matches!(p, Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "Plus" | "Times" | "Power"))
      }) =>
    {
      Some(format_message_slots(
        &format!("{name}::ivar: {{}} is not a valid variable."),
        &[bad],
      ))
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
        return matches!(weights.1, Expr::Identifier(s) if s != "Automatic")
          .then(|| {
            format_message_slots(
              &format!(
                "{name}::wts: The value of the option {{}} should be a list \
                 of real numbers or a pure function."
              ),
              &[weights.0],
            )
          });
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
    ("StringTake" | "StringDrop", [Expr::List(subjects), spec])
      if !matches!(spec, Expr::List(_) | Expr::Integer(_))
        && !subjects.iter().all(|s| matches!(s, Expr::String(_)))
        && string_part_expected(spec) =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::strse: A string or list of strings is expected at \
           position 1 in {{}}."
        ),
        &[&call()],
      ))
    }
    ("StringTake" | "StringDrop", [Expr::String(_) | Expr::List(_), spec])
      if string_part_expected(spec)
        || name == "StringTake" && string_parts_mixed(spec) =>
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
      && (!super::arg_count::is_option_arg(count)
        || matches!(
          crate::functions::expr_form::rule_parts(count),
          Some((Expr::String(_), _, _))
        ))
      && (name != "StringCount" || args.len() == 3)
      // (A subject that is no string is reported first.)
      && (name != "StringReplace"
        || elements(&args[0]).iter().all(|s| matches!(s, Expr::String(_)))) =>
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
    (
      "ArcCurvature" | "FrenetSerretSystem",
      [curve @ Expr::List(_), Expr::Identifier(v)],
    ) if !crate::functions::polynomial_ast::contains_var(curve, v) => {
      Some(format_message_slots(
        &format!("{name}::sing: Input curve {{}} is singular."),
        &[curve],
      ))
    }
    (
      "SetAccuracy" | "SetPrecision",
      [
        _,
        Expr::FunctionCall {
          name: form,
          args: shown,
        },
      ],
    ) if form == "DecimalForm" && !shown.is_empty() => {
      Some(format_message_slots(
        if name == "SetAccuracy" {
          "SetAccuracy::accbd: Requested accuracy {} is not a real number \
           within the allowable range."
        } else {
          "SetPrecision::precbd: Requested precision {} is not a \
           machine-sized real number between $MinPrecision and $MaxPrecision."
        },
        &[&shown[0]],
      ))
    }
    ("SetAccuracy", [_, accuracy])
      if (symbol(accuracy)
        || matches!(
          accuracy,
          Expr::FunctionCall { .. } | Expr::BinaryOp { .. }
        ) && !crate::functions::predicate_ast::is_numeric_q(accuracy)
        || matches!(accuracy, Expr::List(_) | Expr::String(_))
        || crate::functions::predicate_ast::is_complex_number(accuracy))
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
    ("BitLength", [number])
      if crate::functions::predicate_ast::is_complex_number(number)
        || matches!(number, Expr::FunctionCall { name, .. }
          if name == "Rational") =>
    {
      Some(format_message_slots(
        "BitLength::int: Integer expected at position 1 in {}.",
        &[&call()],
      ))
    }
    ("NIntegrate", _) if let Some(message) = repeated_iterator(name, args) => {
      Some(message)
    }
    ("DSolve" | "RSolve", [equations, unknown, Expr::Identifier(_)])
      if elements(equations).iter().all(|e| {
        matches!(e, Expr::Comparison { operators, .. }
          if operators.iter().all(|o| *o == crate::syntax::ComparisonOp::Equal))
      }) && let Some(function) = match unknown {
        Expr::Identifier(f) => Some(f),
        Expr::FunctionCall { name, .. } => Some(name),
        _ => None,
      } && stands_alone(equations, function) =>
    {
      Some(format!(
        "{name}::dvnoarg: The function {function} appears with no arguments."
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
    ("BSplineBasis", [Expr::List(spec), index, ..])
      if spec.len() == 2 && {
        let invalid = |e: &Expr| {
          crate::functions::predicate_ast::is_numeric_q(e)
            && !matches!(e, Expr::Integer(0..))
        };
        invalid(&spec[0]) || args.len() == 3 && invalid(index)
      } =>
    {
      let bad_degree = crate::functions::predicate_ast::is_numeric_q(&spec[0])
        && !matches!(spec[0], Expr::Integer(0..));
      Some(if bad_degree {
        format_message_slots(
          "BSplineBasis::invdeg: Degree {} should be a non-negative \
           machine-sized integer.",
          &[&spec[0]],
        )
      } else {
        format_message_slots(
          "BSplineBasis::invidx: Index {} should be a non-negative \
           machine-sized integer.",
          &[index],
        )
      })
    }
    ("BSplineBasis", [Expr::List(spec), index, ..]) if spec.len() == 2 => {
      let Expr::List(knots) = &spec[1] else {
        return None;
      };
      // There are as many functions as knots less the degree and one.
      if let (Expr::Integer(degree @ 0..), Expr::Integer(i)) = (&spec[0], index)
        && let last = knots.len() as i128 - degree - 2
        && last >= 0
        && *i > last
      {
        return Some(format_message_slots(
          "BSplineBasis::invidx2: Index {} should be a machine-sized integer \
           between 0 and {}.",
          &[index, &Expr::Integer(last)],
        ));
      }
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
        if !inside {
          return Some(format_message_slots(
            "SparseArray::bndstd: The starting position {} for the band {} \
             is not an explicit element position in an array with dimensions \
             {}.",
            &[start, pattern, &args[1]],
          ));
        }
        let end = band.get(1)?;
        (!is_band_end(end, &sizes)).then(|| {
          format_message_slots(
            "SparseArray::bndendd: The ending position {} for the band {} \
             is not Automatic or an explicit element position in an array \
             with dimensions {}.",
            &[end, pattern, &args[1]],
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
    // A list is no number to compare, whatever the bounds are.
    ("Between", [Expr::List(_), Expr::Identifier(_)]) => None,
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
    (
      "HermiteDecomposition" | "SmithDecomposition" | "QRDecomposition",
      [Expr::List(rows)],
    ) => {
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
      "GroupOrder" | "GroupElements" | "GroupOrbits" | "GroupGenerators"
      | "GroupStabilizer",
      [group, ..],
    ) if is_invalid_named_group(group) => {
      if name == "GroupOrder"
        && let Expr::FunctionCall { name: kind, args } = group
        && matches!(
          kind.as_str(),
          "SymmetricGroup" | "AlternatingGroup" | "CyclicGroup"
        )
        && let [_, extra] = args.as_slice()
      {
        crate::emit_message(&format_message_slots(
          &format!("{kind}::grep: -- Message text not found -- ({{}})"),
          &[extra],
        ));
      }
      Some(format_message_slots(
        &format!("{name}::grp: {{}} is not a valid group."),
        &[group],
      ))
    }
    ("RudinShapiro" | "ThueMorse", [index @ Expr::Constant(_)]) => {
      Some(format_message_slots(
        &format!(
          "{name}::nnintprm: Parameter {{}} at position 1 in {{}} is expected \
           to be a non-negative integer."
        ),
        &[index, &call()],
      ))
    }
    // A number in the place of one of several variables.
    (
      "FindMinimum" | "FindMaximum" | "FindArgMin" | "FindArgMax"
      | "FindMinValue" | "FindMaxValue" | "FindRoot",
      [objective, Expr::List(specs), ..],
    ) if !matches!(objective, Expr::Function { .. } | Expr::Identifier(_))
      && specs.iter().all(|s| matches!(s, Expr::List(_)))
      && (name != "FindRoot" || specs.len() > 1) =>
    {
      let bad = specs.iter().find_map(|spec| match spec {
        Expr::List(items) if items.len() >= 2 => items.first().filter(|v| {
          matches!(v, Expr::String(_))
            || crate::functions::predicate_ast::is_numeric_q(v)
        }),
        _ => None,
      })?;
      Some(format_message_slots(
        &format!("{name}::ivar: {{}} is not a valid variable."),
        &[bad],
      ))
    }
    (
      "RiccatiSolve" | "DiscreteRiccatiSolve",
      [Expr::List(first), Expr::List(second)],
    ) if first.len() == 2 && second.len() >= 2 => {
      riccati_message(name, first, second, args)
    }
    ("RSolveValue", [equations, _, _, ..])
      if crate::functions::ode_ast::first_non_equation(equations)
        .is_some_and(crate::functions::predicate_ast::is_numeric_q) =>
    {
      Some(
        "RSolveValue::deqn: Equation or list of equations expected in the \
         first argument."
          .to_string(),
      )
    }
    ("RecurrenceTable", [equations, _, _, ..])
      if let Some(bad) =
        crate::functions::ode_ast::first_non_equation(equations) =>
    {
      Some(format_message_slots(
        "RecurrenceTable::deqn: Equation or list of equations expected \
         instead of {} in the first argument {}.",
        &[bad, equations],
      ))
    }
    ("RSolve", [equations, _, _, ..])
      if let Some(bad) =
        crate::functions::ode_ast::first_non_equation(equations) =>
    {
      Some(format_message_slots(
        "RSolve::deqn: Equation or list of equations expected instead of {} \
         in the first argument {}.",
        &[bad, equations],
      ))
    }
    ("Reduce", [system, ..])
      if crate::functions::polynomial_ast::solve::has_infinite_term(system) =>
    {
      let system = match system {
        Expr::List(parts) if parts.len() == 1 => parts[0].clone(),
        Expr::List(parts) => crate::helpers::call("And", parts.to_vec()),
        other => other.clone(),
      };
      Some(format_message_slots(
        "Reduce::infc: The system {} contains an infinite object {}.",
        &[&system, &Expr::Identifier("Infinity".to_string())],
      ))
    }
    ("Reduce", [system, ..])
      if crate::functions::math_ast::contains_complex_infinity(system) =>
    {
      Some(format_message_slots(
        "Reduce::infc: The system {} contains an infinite object {}.",
        &[system, &Expr::Identifier("ComplexInfinity".to_string())],
      ))
    }
    ("NearestTo", [_, count]) if is_invalid_nearest_to(args) => {
      Some(format_message_slots(
        "NearestTo::near3: {} is neither a non-negative integer nor a list \
         of the form {n, r} with n a positive integer and r a non-negative \
         search radius.",
        &[count],
      ))
    }
    ("SolveAlways", [equations, variables])
      if !elements(variables).iter().any(|v| {
        crate::functions::calculus_ast::is_invalid_variable(v)
          || matches!(v, Expr::Comparison { .. } | Expr::List(_))
      }) && let Some(bad) =
        elements(equations).iter().find(|e| match e {
          Expr::Identifier(s) => !matches!(s.as_str(), "True" | "False"),
          Expr::FunctionCall { name, .. } => {
            matches!(name.as_str(), "Plus" | "Times" | "Power")
          }
          Expr::BinaryOp { op, .. } => !matches!(
            op,
            crate::syntax::BinaryOperator::And
              | crate::syntax::BinaryOperator::Or
          ),
          _ => false,
        }) =>
    {
      let negated = crate::helpers::call1("Not", (*bad).clone());
      Some(format_message_slots(
        "SolveAlways::eqf: {} is not a well-formed equation.",
        &[&negated],
      ))
    }
    ("SolveAlways", [_, variables])
      if let Some(bad) = elements(variables).iter().find(|v| {
        crate::functions::calculus_ast::is_invalid_variable(v)
          || matches!(v, Expr::Comparison { .. } | Expr::List(_))
      }) =>
    {
      Some(format_message_slots(
        "General::ivar: {} is not a valid variable.",
        &[bad],
      ))
    }
    ("AlgebraicNumberNorm" | "AlgebraicNumberTrace", [number, option])
      if crate::syntax::is_rule_expr(option)
        && !matches!(number, Expr::List(_))
        && crate::evaluator::evaluate_function_call_ast(
          "Element",
          &[number.clone(), Expr::Identifier("Algebraics".to_string())],
        )
        .is_ok_and(
          |b| !matches!(b, Expr::Identifier(ref b) if b == "True"),
        ) =>
    {
      Some(format_message_slots(
        &format!("{name}::nalg: {{}} is not an explicit algebraic number."),
        &[number],
      ))
    }
    (
      "NumberFieldSignature"
      | "NumberFieldDiscriminant"
      | "AlgebraicNumberNorm"
      | "AlgebraicNumberTrace"
      | "MinimalPolynomial",
      [root, ..],
    ) if crate::functions::polynomial_ast::is_missing_root(root) => {
      Some(format_message_slots(
        &format!("{name}::nalg: {{}} is not an explicit algebraic number."),
        &[root],
      ))
    }
    (
      "NumberFieldSignature"
      | "NumberFieldDiscriminant"
      | "NumberFieldRootsOfUnity",
      [Expr::Function { .. }, number],
    ) if !matches!(number, Expr::Integer(_)) => Some(format_message_slots(
      &format!("{name}::rnum: {{}} is not a valid root number."),
      &[number],
    )),
    // `NumberFieldSignature[f, k]` is about the `k`-th root of `f`.
    (
      "NumberFieldSignature"
      | "NumberFieldDiscriminant"
      | "NumberFieldRootsOfUnity",
      [polynomial, number],
    ) if crate::functions::predicate_ast::is_numeric_q(polynomial)
      && !crate::evaluator::expr_equal(polynomial, number)
      && !(name == "NumberFieldSignature"
        && matches!(number, Expr::Integer(_))) =>
    {
      Some(if matches!(number, Expr::Integer(_)) {
        format_message_slots(
          &format!(
            "{name}::nalg: Root[{{}}, {{}}] is not an explicit algebraic \
             number."
          ),
          &[polynomial, number],
        )
      } else {
        format_message_slots(
          &format!(
            "{name}::niupf: {{}} &  is not an irreducible univariate \
             polynomial function with rational coefficients."
          ),
          &[polynomial],
        )
      })
    }
    (
      "KatzCentrality",
      [
        graph @ Expr::FunctionCall { args: own, .. },
        _,
        weights @ Expr::List(items),
      ],
    ) if matches!(graph, Expr::FunctionCall { name, .. } if name == "Graph")
      && matches!(own.first(), Some(Expr::List(vertices))
          if vertices.len() != items.len()) =>
    {
      Some(format_message_slots(
        "KatzCentrality::inv: The argument {} in {} is not a valid parameter.",
        &[weights, &call()],
      ))
    }
    (
      "DSolve",
      [_, target @ Expr::FunctionCall { args: own, .. }, variables],
    ) if let Some(twice) = elements(variables).iter().find(|v| {
      matches!(v, Expr::Identifier(name) if own.iter().filter(|a| {
          crate::functions::polynomial_ast::contains_var(a, name)
        }).count() > 1)
    }) =>
    {
      Some(format_message_slots(
        "DSolve::ivar2: The independent variable {} should not appear in two \
         different arguments of the dependent variable {}.",
        &[twice, target],
      ))
    }
    ("DSolve", [equations, target, Expr::List(variables)])
      if variables.len() > 1
        && let Some(head) = match target {
          Expr::Identifier(u) => Some(u),
          Expr::FunctionCall { name, .. } if name != "List" => Some(name),
          _ => None,
        }
        && crate::functions::polynomial_ast::comparisons_of(equations)
          .iter()
          .any(|(e, _)| !crate::syntax::mentions_symbol(e, head)) =>
    {
      Some(
        "DSolve::deqx: Supplied equations are not differential or integral \
         equations of the given functions."
          .to_string(),
      )
    }
    ("DSolve", [equations, Expr::List(targets), Expr::Identifier(var)])
      if is_overdetermined(equations, targets, var) =>
    {
      Some(OVERDETERMINED.to_string())
    }
    ("DSolve" | "RSolve", [equations, target, Expr::Identifier(var)])
      if let Some(message) =
        foreign_equations_message(name, equations, target, var) =>
    {
      Some(message)
    }
    ("Reduce", [_, vars, elims, ..])
      if !super::arg_count::is_option_arg(elims)
        && !matches!(elims, Expr::Identifier(d)
          if super::polynomial_functions::solve_domain_name(d))
        && elements(vars).iter().any(|v| {
          elements(elims)
            .iter()
            .any(|e| crate::evaluator::expr_equal(v, e))
        }) =>
    {
      if args.len() == 3 && matches!(elims, Expr::Identifier(_)) {
        crate::emit_message(&format_message_slots(
          "Reduce::bdomv: Warning: {} is not a valid domain specification. \
           Assuming it is a variable to eliminate.",
          &[elims],
        ));
      }
      Some(format_message_slots(
        "Reduce::disj: Variable lists {} and {} should be disjoint.",
        &[
          &Expr::List(elements(vars).into()),
          &Expr::List(elements(elims).into()),
        ],
      ))
    }
    ("Reduce", [_, vars, ..]) if !super::arg_count::is_option_arg(vars) => {
      let listed = match vars {
        Expr::List(items) => items.to_vec(),
        one => vec![one.clone()],
      };
      let bad = listed.iter().find(|v| {
        matches!(v, Expr::List(_))
          || crate::functions::calculus_ast::is_invalid_variable(v)
      })?;
      Some(format_message_slots(
        "Reduce::ivar: {} is not a valid variable.",
        &[bad],
      ))
    }
    // (The number of instances is read before the variables.)
    ("FindInstance", [_, _, _, count])
      if crate::functions::predicate_ast::is_numeric_q(count)
        && !matches!(count, Expr::Integer(1..)) =>
    {
      Some(
        "FindInstance::intpm: Positive machine-sized integer expected at \
         position 4 in FindInstance."
          .to_string(),
      )
    }
    ("FindInstance", [_, vars, ..]) => {
      let listed = match vars {
        Expr::List(items) => &items[..],
        one => std::slice::from_ref(one),
      };
      let bad = listed.iter().find(|v| {
        matches!(v, Expr::List(_))
          || crate::functions::calculus_ast::is_invalid_variable(v)
      })?;
      Some(format_message_slots(
        "FindInstance::ivar: {} is not a valid variable.",
        &[bad],
      ))
    }
    (
      "AlphabeticOrder",
      [Expr::String(_), Expr::String(_), language] | [language],
    ) if matches!(language, Expr::String(name)
        if name != "English"
          && crate::quietly(|| {
            crate::functions::string_ast::language_alphabet(name)
          })
          .is_none()) =>
    {
      Some(format_message_slots(
        "AlphabeticOrder::nalph: The alphabet {} is not known or not \
         available.",
        &[language],
      ))
    }
    ("BSplineBasis", [degree, _] | [degree, _, _])
      if {
        let degree = match degree {
          Expr::List(spec) if spec.len() == 2 => &spec[0],
          other => other,
        };
        crate::functions::predicate_ast::is_numeric_q(degree)
          && !matches!(degree, Expr::Integer(d) if *d >= 0)
      } =>
    {
      let degree = match degree {
        Expr::List(spec) if spec.len() == 2 => &spec[0],
        other => other,
      };
      Some(format_message_slots(
        "BSplineBasis::invdeg: Degree {} should be a non-negative \
         machine-sized integer.",
        &[degree],
      ))
    }
    (
      "Commonest",
      [
        Expr::List(_),
        limit @ Expr::FunctionCall { name: head, args },
      ],
    ) if head == "UpTo"
      && !matches!(args.as_slice(), [Expr::Integer(n)] if *n >= 0)
      && !matches!(args.as_slice(), [Expr::Identifier(s)] if s == "Infinity") =>
    {
      Some(format_message_slots(
        "Commonest::arg2: The second argument {} is expected to be a \
         non-negative integer.",
        &[limit],
      ))
    }
    (
      "SavitzkyGolayMatrix",
      [
        radius @ (Expr::Identifier(_)
        | Expr::String(_)
        | Expr::Rule { .. }
        | Expr::RuleDelayed { .. }),
        _,
        ..,
      ],
    ) => Some(format_message_slots(
      "SavitzkyGolayMatrix::bdrad: {} is not a valid neighborhood range \
         specification.",
      &[radius],
    )),
    ("SavitzkyGolayMatrix", [_, given @ ..])
      if let Some(at) = given.iter().take(2).position(|k| {
        let count = |e: &Expr| matches!(e, Expr::Integer(0..));
        !super::arg_count::is_option_arg(k)
          && !match k {
            Expr::List(items) => items.iter().all(count),
            one => count(one),
          }
      }) =>
    {
      Some(format_message_slots(
        &format!(
          "SavitzkyGolayMatrix::ilsmn: Single or list of non-negative \
           machine-sized integers expected at position {} of {{}}.",
          at + 2
        ),
        &[&crate::helpers::unevaluated(name, args)],
      ))
    }
    ("RootApproximant", [number, degree])
      if crate::functions::predicate_ast::is_numeric_q(number)
        && crate::functions::expr_form::rule_parts(degree).is_none()
        && !matches!(degree, Expr::List(_))
        && !matches!(degree, Expr::Integer(d) if *d >= 1) =>
    {
      Some(format_message_slots(
        "RootApproximant::bdeg: The degree {} should be an integer between 1 \
         and $MaxRootDegree.",
        &[degree],
      ))
    }
    ("PowerMod", [Expr::Identifier(s), _, Expr::Integer(0)])
      if s == "Infinity" =>
    {
      Some(format_message_slots(
        "PowerMod::divz: The argument 0 in {} should be nonzero.",
        &[&crate::helpers::unevaluated(name, args)],
      ))
    }
    ("CoordinateTransform", [_, Expr::List(points)])
      if points.iter().all(|p| matches!(p, Expr::List(_)))
        && points.windows(2).any(
          |w| matches!(w, [Expr::List(a), Expr::List(b)] if a.len() != b.len()),
        ) =>
    {
      Some(format_message_slots(
        "CoordinateTransform::rectt: Rectangular array expected at position \
         2 in {}.",
        &[&crate::helpers::unevaluated(name, args)],
      ))
    }
    ("BSplineBasis", [_, index, _])
      if crate::functions::predicate_ast::is_numeric_q(index)
        && !matches!(index, Expr::Integer(i) if *i >= 0) =>
    {
      Some(format_message_slots(
        "BSplineBasis::invidx: Index {} should be a non-negative \
         machine-sized integer.",
        &[index],
      ))
    }
    ("PrimeOmega" | "PrimeNu", [number, _])
      if crate::functions::math_ast::is_no_exact_number(number) =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::exact: Argument {{}} in {{}} is not an exact number."
        ),
        &[number, &call()],
      ))
    }
    ("HankelMatrix", [vector @ Expr::List(items)]) if items.is_empty() => {
      Some(format_message_slots(
        "HankelMatrix::vector: Argument {} at position 1 is not a nonempty \
         vector.",
        &[vector],
      ))
    }
    ("DiagonalMatrix", [_, _, _, structure])
      if !matches!(structure, Expr::Rule { .. } | Expr::RuleDelayed { .. }) =>
    {
      Some(format_message_slots(
        "DiagonalMatrix::targ: Argument {} at position 4 should be a list or \
         sparse array.",
        &[structure],
      ))
    }
    ("Comap", [_, _, level])
      if !matches!(
        level,
        Expr::List(_) | Expr::Rule { .. } | Expr::RuleDelayed { .. }
      ) && !matches!(level, Expr::Identifier(s)
        if s == "Infinity" || s == "All")
        && !matches!(level, Expr::Integer(_) | Expr::UnaryOp { .. })
        || matches!(level, Expr::List(l) if !matches!(l.len(), 1 | 2)) =>
    {
      Some(format_message_slots(
        "Comap::level: Level specification {} is not of the form n, {n} or \
         {m, n}.",
        &[level],
      ))
    }
    ("RealDigits", [_, _, count, ..])
      if !matches!(count, Expr::Integer(n) if *n >= 0)
        && !matches!(count, Expr::Identifier(s) if s == "Automatic") =>
    {
      Some(format_message_slots(
        "RealDigits::intnm: Non-negative machine-sized integer expected at \
         position 3 in {}.",
        &[&call()],
      ))
    }
    ("DiscreteLimit", [_, spec, ..])
      if elements(spec).iter().any(|rule| {
        matches!(rule, Expr::Rule { pattern, replacement }
        if crate::functions::predicate_ast::is_numeric_q(pattern)
          || !(crate::functions::calculus_ast::is_infinity(replacement)
            || crate::functions::calculus_ast::is_negative_infinity(
              replacement,
            )))
      }) =>
    {
      Some("DiscreteLimit::lim: Limit specification is not valid.".to_string())
    }
    ("InsertLinebreaks", [Expr::String(_), width])
      if !matches!(width, Expr::Integer(n) if *n > 0)
        && !matches!(width, Expr::BigInteger(n)
          if n.sign() == num_bigint::Sign::Plus) =>
    {
      Some(format_message_slots(
        "InsertLinebreaks::intp: Positive integer expected at position 2 in \
         {}.",
        &[&call()],
      ))
    }
    ("CoplanarPoints" | "CollinearPoints", [points @ Expr::List(rows)])
      if rows.iter().any(|r| {
        matches!((r, &rows[0]),
        (Expr::List(a), Expr::List(b)) if a.len() != b.len())
      }) =>
    {
      Some(format_message_slots(
        &format!("{name}::pts: {{}} should be a nonempty list of points."),
        &[points],
      ))
    }
    ("Outer", [_, _, lists @ ..])
      if let Some(position) = {
        // Levels follow the arrays.
        let first_atom = lists.iter().position(|l| {
          !matches!(l, Expr::List(_) | Expr::Association(_))
            && !matches!(l, Expr::FunctionCall { name, .. }
              if name != "Rational" && name != "Complex")
        });
        first_atom
          .filter(|_| {
            matches!(&args[1], Expr::List(_) | Expr::FunctionCall { .. })
          })
          .and_then(|i| {
            (i..lists.len()).find(|&k| {
              !matches!(&lists[k], Expr::Integer(n) if *n > 0)
                && !matches!(&lists[k], Expr::Identifier(s) if s == "Infinity")
            })
          })
      } =>
    {
      Some(format_message_slots(
        &format!(
          "Outer::ipnfm: Positive machine-sized integer or Infinity expected \
           at position {} in {{}}.",
          position + 3
        ),
        &[&call()],
      ))
    }
    ("Conjunction" | "Disjunction", [_, vars]) => {
      let listed = match vars {
        Expr::List(items) => &items[..],
        one => std::slice::from_ref(one),
      };
      let bad = listed.iter().find(|v| match v {
        Expr::Identifier(s) => s == "True" || s == "False",
        _ => matches!(
          crate::evaluator::pattern_matching::get_expr_head(v).as_str(),
          "And"
            | "Or"
            | "Not"
            | "Xor"
            | "Nand"
            | "Nor"
            | "Implies"
            | "Equivalent"
            | "Xnor"
        ),
      })?;
      Some(format_message_slots(
        &format!("{name}::bvar: {{}} is not a valid Boolean variable."),
        &[bad],
      ))
    }
    ("PolynomialReduce", [_, _, _, bad @ Expr::Integer(_)]) => {
      Some(format_message_slots(
        "General::ivar: {} is not a valid variable.",
        &[bad],
      ))
    }
    // (A numeric power is taken as a variable.)
    ("PolynomialReduce", [_, Expr::List(_), vars])
      if crate::functions::symbolic_sums::as_power(vars).is_some()
        && crate::functions::predicate_ast::is_numeric_q(vars) =>
    {
      None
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
    // A fourth list of sizes, alignments or paddings asks for as many levels.
    ("Partition", [Expr::List(items), _, Expr::List(_), overhang])
      if matches!(overhang, Expr::Identifier(_))
        && !items.iter().any(|i| matches!(i, Expr::List(_))) =>
    {
      Some(format_message_slots(
        "Partition::pdep: Depth 2 requested in object with dimensions {}.",
        &[&Expr::List(vec![Expr::Integer(items.len() as i128)].into())],
      ))
    }
    ("Partition", [Expr::List(_), _, _, overhang, ..])
      if {
        let bad = |e: &Expr| !matches!(e, Expr::Integer(n) if *n != 0);
        match overhang {
          Expr::List(items) if items.len() == 2 => {
            items.iter().any(|e| match e {
              Expr::List(each) => each.iter().any(bad),
              e => bad(e),
            })
          }
          Expr::List(_) | Expr::Rule { .. } => false,
          e => bad(e),
        }
      } =>
    {
      Some(format_message_slots(
        "Partition::ohp: Overhang parameters in {} must be nonzero \
         machine-sized integers or lists of nonzero machine-sized integers.",
        &[overhang],
      ))
    }
    ("ProductLog", [branch, _])
      if crate::functions::predicate_ast::is_numeric_q(branch)
        && !matches!(branch, Expr::Integer(_))
        && !matches!(branch, Expr::Real(k) if k.fract() == 0.0) =>
    {
      Some(format_message_slots(
        "ProductLog::intm: Machine-sized integer expected at position 1 in {}.",
        &[&call()],
      ))
    }
    ("MantissaExponent", [x] | [x, _])
      if crate::functions::math_ast::try_extract_complex_f64(x)
        .is_some_and(|(_, im)| im != 0.0) =>
    {
      Some(format_message_slots(
        "MantissaExponent::realx: The value {} is not a real number.",
        &[x],
      ))
    }
    ("TriangularDistribution", [Expr::List(bounds), mode @ Expr::List(_)])
      if bounds.len() == 2 =>
    {
      Some(format_message_slots(
        "TriangularDistribution::arg2: The second argument {} is expected to \
         be a number or symbol.",
        &[mode],
      ))
    }
    ("CharacteristicPolynomial", [_, var])
      if matches!(
        var,
        Expr::List(_)
          | Expr::Rule { .. }
          | Expr::RuleDelayed { .. }
          | Expr::Comparison { .. }
      ) || crate::functions::calculus_ast::is_invalid_variable(var) =>
    {
      Some(format_message_slots(
        "General::ivar: {} is not a valid variable.",
        &[var],
      ))
    }
    ("ContinuedFraction", [x] | [x, Expr::Integer(1..)])
      if crate::functions::math_ast::try_extract_complex_f64(x)
        .is_some_and(|(_, im)| im != 0.0) =>
    {
      Some(format_message_slots(
        "ContinuedFraction::realx: The value {} is not a real number.",
        &[x],
      ))
    }
    (
      "NullSpace" | "RowReduce" | "MatrixRank" | "Inverse" | "Det"
      | "LinearSolve",
      [_, .., option],
    ) if let Some((Expr::Identifier(o), modulus, _)) =
      crate::functions::expr_form::rule_parts(option)
      && o == "Modulus"
      && !matches!(modulus, Expr::Integer(_) | Expr::BigInteger(_)) =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::modn: The value of the option {{}} should be an integer."
        ),
        &[option],
      ))
    }
    ("Asymptotic", [_, spec @ Expr::List(items)]) if items.len() != 3 => {
      Some(format_message_slots(
        "Asymptotic::vspec: Variable specification {} is not a list with \
         three elements.",
        &[spec],
      ))
    }
    ("AsymptoticIntegrate", [_, _, Expr::List(items)])
      if items.len() == 3
        && crate::functions::predicate_ast::is_numeric_q(&items[0]) =>
    {
      Some(format_message_slots(
        "AsymptoticIntegrate::aspar: {} is not a valid parameter.",
        &[&items[0]],
      ))
    }
    ("Spectrogram", [data @ Expr::List(items), ..])
      if items
        .iter()
        .any(|e| crate::functions::math_ast::try_eval_to_f64(e).is_none()) =>
    {
      Some(format_message_slots(
        "Spectrogram::data: {} is not a real-valued vector.",
        &[data],
      ))
    }
    ("IntegerString", [Expr::Integer(_), base, ..])
      if matches!(base, Expr::FunctionCall { name, .. }
        if name == "Rational") =>
    {
      Some(format_message_slots(
        "IntegerString::basf: Requested base {} should be an integer between \
         2 and 36.",
        &[base],
      ))
    }
    ("IntegerDigits", [Expr::Integer(_), base])
      if matches!(base, Expr::FunctionCall { name, .. }
        if name == "Rational") =>
    {
      Some(format_message_slots(
        "IntegerDigits::ibase: Base {} is not an integer greater than 1.",
        &[base],
      ))
    }
    ("IntegerDigits", [Expr::Integer(_), base, _])
      if crate::functions::math_ast::try_extract_complex_f64(base)
        .is_some_and(|(_, im)| im != 0.0) =>
    {
      Some(format_message_slots(
        "IntegerDigits::ibase: Base {} is not an integer greater than 1.",
        &[base],
      ))
    }
    ("PowersRepresentations", [n, _, _])
      if crate::functions::predicate_ast::is_numeric_q(n)
        && !matches!(n, Expr::Integer(_) | Expr::BigInteger(_)) =>
    {
      Some(format_message_slots(
        "PowersRepresentations::nint: The value {} for argument 1 must be an \
         integer.",
        &[n],
      ))
    }
    ("PowersRepresentations", [_, k, _])
      if crate::functions::predicate_ast::is_numeric_q(k)
        && !matches!(k, Expr::Integer(0..)) =>
    {
      Some(format_message_slots(
        "PowersRepresentations::pint: The value {} for argument 2 must be a \
         non-negative integer.",
        &[k],
      ))
    }
    ("PowersRepresentations", [_, _, p])
      if crate::functions::predicate_ast::is_numeric_q(p)
        && !matches!(p, Expr::Integer(1..)) =>
    {
      Some(format_message_slots(
        "PowersRepresentations::ppnt: The value {} of argument 3 must be a \
         positive integer.",
        &[p],
      ))
    }
    ("RotationTransform", [Expr::List(pair)])
      if let [u @ Expr::List(us), v @ Expr::List(vs)] = &pair[..]
        && us.len() != vs.len() =>
    {
      Some(format_message_slots(
        "RotationTransform::idim: {} and {} must have the same length.",
        &[u, v],
      ))
    }
    ("SolveValues", [system]) if !super::arg_count::is_option_arg(system) => {
      Some(
        "SolveValues::novars: No variables specified in SolveValues."
          .to_string(),
      )
    }
    ("ScalingTransform", [scale])
      if matches!(scale, Expr::Integer(_) | Expr::Real(_)) =>
    {
      Some(format_message_slots(
        "ScalingTransform::inpv: {} is not a vector.",
        &[scale],
      ))
    }
    ("MorphologicalComponents", [data @ Expr::List(rows), ..])
      if rows.is_empty() || crate::functions::calculus_ast::is_ragged(data) =>
    {
      Some(format_message_slots(
        "MorphologicalComponents::imgvinv: Expecting an image, graphics or \
         video instead of {}.",
        &[data],
      ))
    }
    ("Graph", [Expr::List(_), Expr::List(_), .., option])
      if args.len() > 2
        && let Some(rule) = crate::syntax::invalid_graph_option(option)
        && let Some((left, _, _)) =
          crate::functions::expr_form::rule_parts(rule) =>
    {
      if matches!(left, Expr::Identifier(_) | Expr::String(_)) {
        return Some(format_message_slots(
          "Graph::optx: Unknown option {} in {}.",
          &[&left.clone(), &call()],
        ));
      }
      Some(format_message_slots(
        "Graph::optrs: Option specification {} in {} is not a rule for a \
         symbol or string.",
        &[rule, &call()],
      ))
    }
    ("Partition", [Expr::List(_), _, Expr::Integer(..=0), _, ..]) => {
      Some(format_message_slots(
        "Partition::ilsmp: Single or list of positive machine-sized integers \
         expected at position 3 of {}.",
        &[&call()],
      ))
    }
    ("IntegerDigits" | "IntegerLength", [_, radix, ..])
      if matches!(radix, Expr::FunctionCall { name, args }
        if name == "MixedRadix"
          && !matches!(&args[..], [Expr::List(bases)]
            if bases
              .iter()
              .all(|b| matches!(b, Expr::Integer(n) if *n > 0)))) =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::imxrds: The mixed radix specification {{}} must contain a \
           list of positive machine integers."
        ),
        &[radix],
      ))
    }
    ("MeanDegreeConnectivity", [graph, parameter])
      if matches!(graph, Expr::FunctionCall { name, .. } if name == "Graph")
        && !crate::syntax::is_rule_expr(parameter)
        && !matches!(parameter, Expr::String(s) if s == "In" || s == "Out")
        && !matches!(parameter, Expr::List(_)) =>
    {
      Some(format_message_slots(
        "MeanDegreeConnectivity::inv: The argument {} in {} is not a valid \
         parameter.",
        &[parameter, &call()],
      ))
    }
    ("AngleBisector", [points])
      if matches!(points, Expr::Integer(_) | Expr::Real(_))
        || matches!(points, Expr::List(items)
          if items.len() != 3
            || items.iter().any(|p| {
              !matches!(p, Expr::List(c) if c.len() == 2
                && !c.iter().any(is_not_real))
            })
            || crate::evaluator::expr_equal(&items[0], &items[1])
            || crate::evaluator::expr_equal(&items[1], &items[2])) =>
    {
      Some(format_message_slots(
        "AngleBisector::invang: Points {} expected to specify a valid angle \
         in the plane.",
        &[points],
      ))
    }
    ("MorphologicalComponents", [Expr::List(_), threshold])
      if matches!(threshold, Expr::List(_) | Expr::Identifier(_)) =>
    {
      Some(format_message_slots(
        "MorphologicalComponents::rthres: The specified threshold value {} \
         should represent a real number.",
        &[threshold],
      ))
    }
    ("Div" | "Grad" | "Laplacian", [array @ Expr::List(_), Expr::List(_)])
      if crate::functions::calculus_ast::is_ragged(array) =>
    {
      Some(format!("{name}::rect: Nonrectangular array encountered."))
    }
    ("DivideSides", [side])
      if !matches!(side, Expr::Comparison { .. } | Expr::List(_))
        && !matches!(side, Expr::Identifier(t) if t == "True" || t == "False")
        && !matches!(side, Expr::FunctionCall { name, .. }
          if crate::evaluator::is_builtin_symbol(name)) =>
    {
      Some(format_message_slots(
        "DivideSides::eqin: {} should be an equation or an inequality.",
        &[side],
      ))
    }
    ("CrossingDetect", [data @ Expr::List(_), ..])
      if crate::functions::calculus_ast::is_ragged(data) =>
    {
      Some(format_message_slots(
        "CrossingDetect::arg1: The specified argument {} should be either an \
         image or an array of rank 1, 2 or 3 with machine-sized numbers.",
        &[data],
      ))
    }
    ("Circumsphere" | "Insphere", [points @ Expr::List(rows)])
      if rows.iter().all(|r| matches!(r, Expr::List(_)))
        && crate::functions::calculus_ast::is_ragged(points) =>
    {
      Some(format_message_slots(
        &format!("{name}::spec: {{}} is not a valid {name} specification."),
        &[points],
      ))
    }
    ("LyapunovSolve", [matrix @ Expr::List(_), _])
      if crate::functions::calculus_ast::is_ragged(matrix) =>
    {
      Some(format_message_slots(
        "LyapunovSolve::matsq: Argument {} at position 1 is not a nonempty \
         square matrix.",
        &[matrix],
      ))
    }
    ("LyapunovSolve", [_, matrix @ Expr::List(_)])
      if crate::functions::calculus_ast::is_ragged(matrix) =>
    {
      Some(format_message_slots(
        "LyapunovSolve::matrix: Argument {} at position 1 is not a nonempty \
         rectangular matrix.",
        &[matrix],
      ))
    }
    (
      "EmpiricalDistribution",
      [
        Expr::Rule {
          pattern,
          replacement,
        },
      ],
    ) if let (Expr::List(weights), Expr::List(data)) =
      (pattern.as_ref(), replacement.as_ref())
      && (weights.len() != data.len()
        || weights
          .iter()
          .any(crate::functions::predicate_ast::is_complex_number)) =>
    {
      Some(format_message_slots(
        "EmpiricalDistribution::wtspc: The argument at position {1, 1} in {} \
         should be a vector of non-negative values with length equal to the \
         data.",
        &[&call()],
      ))
    }
    ("Nearest", [data @ Expr::List(items)])
      if items.iter().any(|i| {
        !matches!(
          i,
          Expr::List(_) | Expr::Rule { .. } | Expr::RuleDelayed { .. }
        )
      }) && items.iter().any(|i| matches!(i, Expr::List(_))) =>
    {
      Some(format_message_slots(
        "Nearest::near1: {} is neither a list of real points nor a valid \
         list of rules.",
        &[data],
      ))
    }
    // The number of arguments is at least that of the starting values.
    ("SequenceFold" | "SequenceFoldList", [_, Expr::List(seed), _, count])
      if !matches!(count, Expr::Integer(k) if *k >= seed.len() as i128) =>
    {
      Some(if matches!(count, Expr::Integer(0..)) {
        format_message_slots(
          &format!(
            "{name}::nargs: The number of arguments {{}} cannot be smaller \
             than the length {{}} of the seed."
          ),
          &[count, &Expr::Integer(seed.len() as i128)],
        )
      } else {
        format_message_slots(
          &format!(
            "{name}::nargt: The argument {{}} is not a non-negative integer."
          ),
          &[count],
        )
      })
    }
    ("PrimitiveRoot", [modulus, least])
      if crate::functions::predicate_ast::is_numeric_q(least)
        && !matches!(least, Expr::Integer(1..) | Expr::BigInteger(_))
        && matches!(modulus, Expr::Integer(_) | Expr::BigInteger(_)) =>
    {
      Some(format_message_slots(
        "PrimitiveRoot::intg: Integer greater than 0 expected at position 2 \
         in {}.",
        &[&call()],
      ))
    }
    ("BooleanFunction", [spec, Expr::Integer(_), Expr::List(_)])
      if !matches!(
        spec,
        Expr::Integer(_)
          | Expr::BigInteger(_)
          | Expr::Identifier(_)
          | Expr::String(_)
          | Expr::List(_)
      ) && (crate::functions::predicate_ast::is_numeric_q(spec)
        || crate::functions::polynomial_ast::collect_additive_terms(spec)
          .len()
          > 1) =>
    {
      Some(format_message_slots(
        "BooleanFunction::bspec: {} is not a valid BooleanFunction \
         specification.",
        &[&call()],
      ))
    }
    // What is to be eliminated is not solved for.
    (
      "Solve" | "SolveValues" | "NSolve" | "NSolveValues",
      [_, wanted, Expr::List(eliminated), ..],
    ) if elements(wanted).iter().any(|v| {
      matches!(v, Expr::Identifier(_))
        && eliminated
          .iter()
          .any(|e| crate::evaluator::expr_equal(v, e))
    }) =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::disj: Variable lists {{}} and {{}} should be disjoint."
        ),
        &[
          &Expr::List(elements(wanted).into()),
          &Expr::List(eliminated.clone()),
        ],
      ))
    }
    ("BooleanFunction", [Expr::Integer(_), count, variables])
      if matches!(count, Expr::Integer(n) if *n < 0)
        || !matches!(
          variables,
          Expr::List(_) | Expr::String(_) | Expr::Rule { .. }
        ) =>
    {
      Some(format_message_slots(
        "BooleanFunction::bspec: {} is not a valid BooleanFunction \
         specification.",
        &[&call()],
      ))
    }
    (
      "ButterworthFilterModel"
      | "Chebyshev1FilterModel"
      | "Chebyshev2FilterModel"
      | "EllipticFilterModel"
      | "BesselFilterModel",
      [spec, variable],
    ) if (matches!(spec, Expr::List(_))
      || crate::functions::predicate_ast::is_numeric_q(spec))
      && (!matches!(variable, Expr::Rule { .. } | Expr::Identifier(_))
        || matches!(variable, Expr::Identifier(s) if s == "Infinity")) =>
    {
      Some(format_message_slots(
        &format!("{name}::ivar: {{}} is not a valid variable."),
        &[variable],
      ))
    }
    ("BooleanFunction", [Expr::Integer(_), count, Expr::List(_)])
      if !matches!(count, Expr::Integer(_)) =>
    {
      Some(format_message_slots(
        "BooleanFunction::bspec: {} is not a valid BooleanFunction \
         specification.",
        &[&call()],
      ))
    }
    (
      "CoordinateTransform",
      [
        Expr::Rule {
          pattern,
          replacement,
        },
        Expr::List(point),
      ],
    ) if let (Expr::String(from), Expr::String(to)) =
      (pattern.as_ref(), replacement.as_ref())
      && !point.iter().any(|p| matches!(p, Expr::List(_)))
      && {
        // A chart that is not known maps nothing.
        let fits = |chart: &str| match chart {
          "Cartesian" => true,
          "Polar" => point.len() == 2,
          "Cylindrical" | "Spherical" => point.len() == 3,
          chart => [
            "Bipolar",
            "BipolarCylindrical",
            "Bispherical",
            "CircularParabolic",
            "Confocal",
            "ConfocalEllipsoidal",
            "ConfocalParaboloidal",
            "Conical",
            "Elliptic",
            "EllipticCylindrical",
            "Hyperspherical",
            "OblateSpheroidal",
            "PlanarParabolic",
            "ParabolicCylindrical",
            "ProlateSpheroidal",
            "SixSphere",
            "Toroidal",
          ]
          .contains(&chart),
        };
        !fits(from) || !fits(to)
      } =>
    {
      Some(format!(
        "CoordinateTransform::bdmap: {from} -> {to} does not define a \
         coordinate mapping in {} dimensions.",
        point.len()
      ))
    }
    ("AngleVector", [Expr::List(center), _]) if center.len() != 2 => {
      Some(format_message_slots(
        "AngleVector::dim: {} is not a vector of dimension 2.",
        &[&args[0]],
      ))
    }
    (
      "AngleVector",
      [angle @ Expr::List(parts)] | [_, angle @ Expr::List(parts)],
    ) if parts.len() != 2 => Some(format_message_slots(
      &format!(
        "AngleVector::ara: {{}} is not a valid angle or {}radius, angle{} \
           specification.",
        '{', '}'
      ),
      &[angle],
    )),
    ("FindRoot", [_, spec @ Expr::List(parts), ..])
      if parts.len() > 2
        && parts[1..].iter().any(|v| matches!(v, Expr::List(_)))
        && !parts[1..].iter().all(|v| matches!(v, Expr::List(_))) =>
    {
      Some(format_message_slots(
        "FindRoot::scdims: Values given in search specification {} do not \
         have consistent dimensions.",
        &[spec],
      ))
    }
    ("ListConvolve" | "ListCorrelate", [_, _, overhang, ..])
      if overhang_zero(overhang)
        || matches!(args, [Expr::List(_), Expr::List(_), ..])
          && !super::arg_count::is_option_arg(overhang)
          && overhang_invalid(overhang) =>
    {
      // ListConvolve states them as those of the ListCorrelate it does.
      let negated = |e: &Expr| {
        crate::evaluator::evaluate_expr_to_expr(&crate::helpers::neg(e.clone()))
          .unwrap_or_else(|_| e.clone())
      };
      let shown = match overhang {
        Expr::List(items) if name == "ListConvolve" => Expr::List(
          items
            .iter()
            .map(|e| match e {
              Expr::Integer(n) => Expr::Integer(-n),
              other => negated(other),
            })
            .collect(),
        ),
        Expr::Identifier(_) | Expr::Integer(_) => overhang.clone(),
        other if name == "ListConvolve" => negated(other),
        other => other.clone(),
      };
      Some(format_message_slots(
        &format!(
          "{name}::ohp: Overhang parameters in {{}} must be nonzero \
           machine-sized integers or lists of nonzero machine-sized integers."
        ),
        &[&shown],
      ))
    }
    ("SeriesData", [_, _, Expr::List(_), low, high, ..])
      if args.len() <= 6
        && let Some(bad) = [low, high]
          .into_iter()
          .find(|e| !matches!(e, Expr::Integer(_))) =>
    {
      Some(format_message_slots(
        "SeriesData::sdatn: Order specification {} in {} is not a \
         machine-sized integer.",
        &[bad, &call()],
      ))
    }
    ("SeriesData", [_, _, Expr::List(_), _, _, denominator])
      if !matches!(denominator, Expr::Integer(1..)) =>
    {
      Some(format_message_slots(
        "SeriesData::sdatd: Power denominator specification {} in {} is not \
         a positive machine-sized integer.",
        &[denominator, &call()],
      ))
    }
    ("SeriesData", [_, _, coefficients, ..])
      if args.len() <= 6 && !matches!(coefficients, Expr::List(_)) =>
    {
      Some(format_message_slots(
        "SeriesData::sdatc: Coefficient specification {} in {} is not a list.",
        &[coefficients, &call()],
      ))
    }
    ("Differences" | "Ratios", [data, ..])
      if matches!(
        data,
        Expr::BinaryOp { .. }
          | Expr::Comparison { .. }
          | Expr::UnaryOp {
            op: crate::syntax::UnaryOperator::Not,
            ..
          }
      ) || matches!(data, Expr::FunctionCall { name, .. }
      if matches!(
        name.as_str(),
        "Plus" | "Times" | "Power" | "And" | "Or" | "Not" | "Xor"
          | "Nand" | "Nor" | "Implies" | "Equivalent" | "Xnor"
          | "Element" | "Inequality"
      )) || matches!(data, Expr::FunctionCall { name, .. }
          if name == "Interval" || name == "SeriesData") =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::listrp: List, SparseArray object or structured array \
           expected at position 1 in {{}}."
        ),
        &[&call()],
      ))
    }
    ("CharacterName", [_, kind @ Expr::String(k)])
      if !matches!(
        k.as_str(),
        "LongName" | "UnicodeName" | "TeXName" | "HTMLName"
      ) =>
    {
      Some(format_message_slots(
        "CharacterName::nat: The argument {} is not a known character name \
         type.",
        &[kind],
      ))
    }
    ("FromLetterNumber", [number, Expr::String(_)])
      if !matches!(number, Expr::Integer(_) | Expr::BigInteger(_))
        && crate::functions::predicate_ast::is_numeric_q(number) =>
    {
      Some(format_message_slots(
        "FromLetterNumber::nlst: The argument {} is not an integer or a list \
         of integers.",
        &[number],
      ))
    }
    ("Nearest" | "NearestFunction", [_, _, count, ..])
      if !super::arg_count::is_option_arg(count) && !nearest_count(count) =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::near3: {{}} is neither a non-negative integer nor a list \
           of the form {{n, r}} with n a positive integer and r a \
           non-negative search radius."
        ),
        &[count],
      ))
    }
    ("Nearest", [points @ Expr::List(items), ..])
      if uneven_points(items)
        // Rules do not mix with points.
        || items.iter().any(|i| matches!(i, Expr::Rule { .. }))
          && !items.iter().all(|i| matches!(i, Expr::Rule { .. })) =>
    {
      Some(format_message_slots(
        "Nearest::near1: {} is neither a list of real points nor a valid \
         list of rules.",
        &[points],
      ))
    }
    ("FiniteGroupCount", [order])
      if crate::functions::predicate_ast::is_numeric_q(order)
        && !matches!(order, Expr::Integer(n) if *n >= 0)
        && !matches!(order, Expr::BigInteger(n)
          if n.sign() != num_bigint::Sign::Minus) =>
    {
      Some(format_message_slots(
        "FiniteGroupCount::intp: Positive integer expected at position 1 in \
         {}.",
        &[&call()],
      ))
    }
    ("DeleteSmallComponents", [labels @ Expr::List(rows), ..])
      if !is_label_matrix(rows) =>
    {
      Some(format_message_slots(
        "DeleteSmallComponents::arg1: Expecting an image or a label matrix \
         instead of {}.",
        &[labels],
      ))
    }
    ("CellularAutomaton", [_, _, Expr::List(times)])
      if let [Expr::List(range)] = &times[..]
        && let [Expr::Integer(from @ 0..), Expr::Integer(to)] = &range[..]
        && to < from =>
    {
      Some(format_message_slots(
        "CellularAutomaton::offts: The number of steps {} requested by \
         temporal offset specification {} must be a positive machine integer.",
        &[&Expr::Integer((to - from + 1).max(0)), &times[0]],
      ))
    }
    ("InterpolatingPolynomial", [data @ Expr::List(points), _])
      if let Some(bad) = points
        .iter()
        .find(|p| matches!(p, Expr::List(c) if c.len() == 1)) =>
    {
      Some(format_message_slots(
        "InterpolatingPolynomial::ipnd: No function or derivative value was \
         specified with {} in {}.",
        &[bad, data],
      ))
    }
    ("FunctionRange", [_, variables @ ..])
      if let Some(bad) = variables.iter().take(2).find(|v| {
        !super::arg_count::is_option_arg(v)
          && !matches!(v, Expr::List(_))
          && crate::functions::calculus_ast::is_invalid_variable(v)
      }) =>
    {
      Some(format_message_slots(
        "FunctionRange::isvar: {} is not a valid scalar variable.",
        &[bad],
      ))
    }
    ("Resolve", [Expr::Identifier(domain), variable])
      if domain == "Reals"
        && !super::arg_count::is_option_arg(variable)
        && !matches!(variable, Expr::Identifier(_) | Expr::List(_)) =>
    {
      Some(format_message_slots(
        "Resolve::ivar: {} is not a valid variable.",
        &[variable],
      ))
    }
    ("MaxLimit" | "MinLimit", [f, Expr::Rule { replacement, .. }])
      if crate::functions::predicate_ast::is_numeric_q(replacement)
        && crate::functions::math_ast::try_eval_to_f64(replacement)
          .is_none()
        && !crate::functions::predicate_ast::is_numeric_q(f)
        && !matches!(&args[1], Expr::Rule { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Identifier(x)
          if crate::quietly(|| {
            crate::evaluator::evaluate_expr_to_expr(
              &crate::syntax::substitute_variable(f, x, replacement),
            )
          })
          .is_ok_and(|v| {
            crate::functions::math_ast::try_eval_to_f64(&v).is_some()
          }))) =>
    {
      Some(format_message_slots(
        &format!("{name}::compl: {{}} is not real valued for {{}}."),
        &[f, &args[1]],
      ))
    }
    ("VertexInComponent" | "VertexOutComponent", [graph, _, ..])
      if matches!(
        graph,
        Expr::Integer(_) | Expr::String(_) | Expr::Identifier(_)
      ) || matches!(graph, Expr::List(items) if !items.is_empty()
          && items.iter().all(|i| matches!(i, Expr::Integer(_)))) =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::graph: A graph object is expected at position 1 in {{}}."
        ),
        &[&unevaluated(name, args)],
      ))
    }
    ("FunctionRange", [_, _, _, domain])
    | (
      "FunctionContinuous"
      | "FunctionAnalytic"
      | "FunctionInjective"
      | "FunctionSingularities",
      [_, _, domain],
    ) if !super::arg_count::is_option_arg(domain)
      && !matches!(domain, Expr::Identifier(d)
        if matches!(d.as_str(), "Reals" | "Complexes"))
      && (name != "FunctionInjective"
        || matches!(domain, Expr::Identifier(d) if d == "Integers")) =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::bdom: Domain specification {{}} should be Reals or \
           Complexes."
        ),
        &[domain],
      ))
    }
    (
      "DSolve" | "DSolveValue" | "RSolve" | "RSolveValue" | "NDSolve"
      | "RecurrenceTable",
      [equations, functions, variables, ..],
    ) => {
      let variables: Vec<Expr> = match variables {
        // Several variables; `NDSolve` and `RecurrenceTable` always take a
        // range here, whose end may be a symbol too (`{t, tmax}`).
        Expr::List(items)
          if !matches!(name, "NDSolve" | "RecurrenceTable")
            && items.iter().all(|v| matches!(v, Expr::Identifier(_))) =>
        {
          items.to_vec()
        }
        _ => args[2..]
          .iter()
          .filter(|a| !super::arg_count::is_option_arg(a))
          .map(|a| match a {
            Expr::List(range) => range.first().cloned(),
            one => Some(one.clone()),
          })
          .collect::<Option<Vec<Expr>>>()?,
      };
      if let Some(bad) = variables.iter().find(|v| {
        matches!(v, Expr::String(_))
          || crate::functions::predicate_ast::is_numeric_q(v)
      }) && (name == "DSolve"
        || matches!(&args[2], Expr::List(range)
            if range.len() == if name == "NDSolve" { 3 } else { 2 }
              && matches!(name, "NDSolve" | "RecurrenceTable")))
      {
        return Some(format_message_slots(
          &format!("{name}::dsvar: {{}} cannot be used as a variable."),
          &[bad],
        ));
      }
      let compound = |v: &&Expr| {
        matches!(v, Expr::BinaryOp { .. })
          || matches!(v, Expr::FunctionCall { name, .. }
            if matches!(name.as_str(), "Plus" | "Times" | "Power" | "Graph"))
      };
      if let Some(bad) = variables.iter().find(compound) {
        return match name {
          "DSolve" | "RSolve" => Some(format_message_slots(
            &format!("{name}::dsvar: {{}} cannot be used as a variable."),
            &[bad],
          )),
          "DSolveValue" => Some(
            "DSolveValue::dsvar: The variable specification is not valid."
              .to_string(),
          ),
          _ => None,
        };
      }
      if name == "DSolve"
        && let [_, _, ranges @ .., last] = args
        && variables
          .iter()
          .any(|v| crate::evaluator::expr_equal(v, last))
        && ranges.iter().any(|v| crate::evaluator::expr_equal(v, last))
      {
        return Some(format_message_slots(
          "DSolve::dupv: Duplicate variable {} found in {}.",
          &[last, &call()],
        ));
      }
      // `y[x]` is no function of a variable such as `x[1]`.
      if name == "DSolve"
        && matches!(&variables[..], [Expr::FunctionCall { .. }])
        && matches!(functions, Expr::FunctionCall { args, .. }
          if matches!(&args[..], [Expr::Identifier(_)]))
      {
        return Some(format_message_slots(
          "DSolve::dvnoarg: The function {} appears with no arguments.",
          &[functions],
        ));
      }
      if !variables.iter().all(|v| matches!(v, Expr::Identifier(_))) {
        return None;
      }
      let count = variables.len();
      // `f` or `f[x]`; anything else, such as `f[1]`, names an unknown of
      // its own.
      let unknown = elements(functions)
        .into_iter()
        .map(|f| match f {
          Expr::Identifier(ref name) => Some(name.clone()),
          Expr::FunctionCall { ref name, ref args }
            if args.len() == count
              && args.iter().all(|a| {
                variables.iter().any(|v| crate::evaluator::expr_equal(a, v))
              }) =>
          {
            Some(name.clone())
          }
          _ => None,
        })
        .collect::<Option<Vec<String>>>()?;
      let misused = application_with_other_count(equations, &unknown, count)?;
      Some(match name {
        // (An operator that does not fit its own function.)
        "DSolve" | "DSolveValue"
          if let Some((operator, function)) =
            operator_of_other_length(misused, count) =>
        {
          format_message_slots(
            "DSolve::derlen: The length of the derivative operator {} in {} \
             is not the same as the number of arguments.",
            &[&operator, &function],
          )
        }
        "RSolveValue" => "RSolveValue::dvlen: The dependent function has an \
                          incorrect number of arguments."
          .to_string(),
        _ => format_message_slots(
          &format!(
            "{}::dvlen: The function {{}} does not have the same number of \
             arguments as independent variables ({count}).",
            if name == "DSolveValue" {
              "DSolve"
            } else {
              name
            }
          ),
          &[misused],
        ),
      })
    }
    ("Curl", [vector @ Expr::List(components), Expr::List(vars), metric])
      if components.len() != vars.len()
        && !components.iter().any(|c| matches!(c, Expr::List(_)))
        && !vars.is_empty()
        && no_metric(metric, vars.len()) =>
    {
      Some(format_message_slots(
        &format!(
          "Curl::ndimv: There is no {}-dimensional curl for the \
           {}-dimensional vector {{}}.",
          vars.len(),
          components.len()
        ),
        &[vector],
      ))
    }
    ("Grad" | "Laplacian" | "Div" | "Curl", [_, Expr::List(vars), metric])
      if !vars.is_empty()
        && no_metric(metric, vars.len())
        && vars.iter().enumerate().all(|(i, v)| {
          !vars[..i].iter().any(|u| crate::evaluator::expr_equal(u, v))
        })
        && !vars.iter().any(
          crate::functions::calculus_ast::is_invalid_calculus_variable,
        ) =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::bdmtrc: {{}} does not define a metric in {} dimensions.",
          vars.len()
        ),
        &[metric],
      ))
    }
    ("DiscreteAsymptotic" | "Asymptotic", [_, Expr::List(spec), ..])
      if spec.len() == 3
        && (name == "Asymptotic"
          || crate::functions::predicate_ast::is_numeric_q(&spec[2]))
        && !matches!(&spec[2], Expr::Identifier(s) if s == "Infinity")
        && !matches!(&spec[2], Expr::Integer(n) if *n > 0) =>
    {
      let or_infinity = if name == "Asymptotic" {
        " or Infinity"
      } else {
        ""
      };
      Some(format_message_slots(
        &format!(
          "{name}::aord: Approximation order specification {{}} should be a \
           positive integer{or_infinity}."
        ),
        &[&spec[2]],
      ))
    }
    ("DiscreteAsymptotic" | "Asymptotic", [_, Expr::Rule { .. }, option])
      if let Some((Expr::Identifier(o), order, _)) =
        crate::functions::expr_form::rule_parts(option)
        && o == "SeriesTermGoal"
        && crate::functions::predicate_ast::is_numeric_q(order)
        && !matches!(order, Expr::Integer(n) if *n > 0) =>
    {
      let or_infinity = if name == "Asymptotic" {
        " or Infinity"
      } else {
        ""
      };
      Some(format_message_slots(
        &format!(
          "{name}::aord: Approximation order specification {{}} should be a \
           positive integer{or_infinity}."
        ),
        &[order],
      ))
    }
    ("ListFourierSequenceTransform", [Expr::List(_), variable, ..])
      if matches!(variable, Expr::List(_)) =>
    {
      Some(format_message_slots(
        "ListFourierSequenceTransform::ivar: {} is not a valid variable.",
        &[variable],
      ))
    }
    ("Blend", [Expr::List(_), _, space])
      if !matches!(space, Expr::Identifier(s) if matches!(
        s.as_str(),
        "RGBColor" | "Hue" | "CMYKColor" | "GrayLevel"
      )) =>
    {
      Some(format_message_slots(
        "Blend::argm: {} should be one of RGBColor, Hue, CMYKColor or \
         GrayLevel.",
        &[space],
      ))
    }
    ("JoinAcross", [first, second, _, ..])
      if let Some(bad) =
        [first, second].into_iter().find(|side| match side {
          Expr::List(rows) => {
            !rows.iter().all(|row| matches!(row, Expr::Association(_)))
          }
          Expr::FunctionCall { name, .. } => {
            !matches!(name.as_str(), "Dataset" | "Tabular")
          }
          _ => true,
        }) =>
    {
      Some(format_message_slots(
        "JoinAcross::invlc: The argument {} is not a list of associations or \
         a Tabular object with column keys.",
        &[bad],
      ))
    }
    ("JoinAcross", [_, _, _, method @ Expr::Rule { pattern, .. }])
      if !matches!(pattern.as_ref(), Expr::Identifier(o)
        if o == "KeyCollisionFunction") =>
    {
      Some(format_message_slots(
        "JoinAcross::jbspc: The join method {} is not \"Inner\", \"Outer\", \
         \"Left\" or \"Right\".",
        &[method],
      ))
    }
    ("N", [_, precision @ Expr::List(parts)]) if parts.len() != 2 => {
      Some(format_message_slots(
        "N::arg: Argument {} is not of the form {precision, accuracy}.",
        &[precision],
      ))
    }
    ("CForm", [_, _]) => Some(
      "CForm::argx: CForm called with 2 arguments; 1 argument is expected."
        .to_string(),
    ),
    ("GradientFilter", [_]) => Some(
      "GradientFilter::argr: GradientFilter called with 1 argument; 2 \
       arguments are expected."
        .to_string(),
    ),
    ("OrderedQ", [atom, ..])
      if args.len() <= 2
        && crate::functions::list_helpers_ast::sorting::is_atomic_arg(atom) =>
    {
      Some(format_message_slots(
        "OrderedQ::normal: Nonatomic expression expected at position 1 in {}.",
        &[&crate::helpers::unevaluated(name, args)],
      ))
    }
    ("BooleanMinterms" | "BooleanMaxterms", [_, _, form])
      if !matches!(form, Expr::String(_) | Expr::Rule { .. }) =>
    {
      Some(format_message_slots(
        &format!("{name}::bspec: {{}} is not a valid {name} specification."),
        &[&crate::helpers::unevaluated(name, args)],
      ))
    }
    ("DivideSides" | "MultiplySides", [_, Expr::Integer(0), ..]) => {
      let verb = if name == "DivideSides" {
        "divide"
      } else {
        "multiply"
      };
      Some(format!(
        "{name}::arg2: Cannot {verb} sides of an equation or an inequality \
         by 0."
      ))
    }
    (
      "Discriminant",
      [_, var @ (Expr::Rule { .. } | Expr::RuleDelayed { .. })],
    )
    | (
      "Resultant",
      [_, _, var @ (Expr::Rule { .. } | Expr::RuleDelayed { .. })],
    ) if !matches!(
      crate::functions::expr_form::rule_parts(var),
      Some((Expr::Identifier(o), _, _)) if o == "Modulus" || o == "Method"
    ) =>
    {
      Some(format_message_slots(
        &format!("{name}::ivar: {{}} is not a valid variable."),
        &[var],
      ))
    }
    ("RotationMatrix", [Expr::List(pair)] | [_, Expr::List(pair)])
    | ("RotationTransform", [_, Expr::List(pair), ..])
      if pair.len() == 2
        && let [Expr::List(u), Expr::List(v)] = &pair[..]
        && u.len() == v.len()
        && let Some(zero) = pair.iter().find(|v| is_zero_vector(v)) =>
    {
      Some(format_message_slots(
        &format!("{name}::idir: Direction vector {{}} has zero magnitude."),
        &[zero],
      ))
    }
    ("RotationTransform", [angle @ Expr::List(items), _, point])
      if !items.iter().any(|v| matches!(v, Expr::List(_)))
        && !super::arg_count::is_option_arg(point) =>
    {
      Some(format_message_slots(
        "RotationTransform::inps: {} is not a scalar.",
        &[angle],
      ))
    }
    ("RotationTransform", [angle @ Expr::List(items), ..])
      if items.len() != 2
        || !items.iter().all(|v| matches!(v, Expr::List(_))) =>
    {
      Some(format_message_slots(
        "RotationTransform::inpf: {} is not a scalar or a list of two \
         vectors.",
        &[angle],
      ))
    }
    ("RotationMatrix", [angle @ Expr::List(items), _])
      if !items.iter().any(|v| matches!(v, Expr::List(_))) =>
    {
      Some(format_message_slots(
        "RotationMatrix::inps: {} is not a scalar.",
        &[angle],
      ))
    }
    ("SquaresR", [count, number]) => {
      let invalid = |e: &Expr| {
        crate::functions::predicate_ast::is_numeric_q(e)
          && !matches!(e, Expr::Integer(_) | Expr::BigInteger(_))
      };
      if invalid(count) || matches!(count, Expr::Integer(k) if *k < 0) {
        Some(format_message_slots(
          "SquaresR::pint: The value {} for argument 1 must be a \
           non-negative integer.",
          &[count],
        ))
      } else if invalid(number) {
        Some(format_message_slots(
          "SquaresR::nint: The value {} for argument 2 must be an integer.",
          &[number],
        ))
      } else {
        None
      }
    }
    ("RotationMatrix", [_, axis @ Expr::List(pair)])
      if pair.iter().any(|v| matches!(v, Expr::List(_)))
        && !pair.iter().all(|v| matches!(v, Expr::List(_))) =>
    {
      Some(format_message_slots(
        "RotationMatrix::inpf2: {} is not a vector or a list of two vectors.",
        &[axis],
      ))
    }
    ("RotationMatrix", [_, Expr::List(pair)])
      if let [u @ Expr::List(a), v @ Expr::List(b)] = &pair[..]
        && a.len() != b.len() =>
    {
      Some(format_message_slots(
        "RotationMatrix::idim: {} and {} must have the same length.",
        &[u, v],
      ))
    }
    ("RotationMatrix", [_, axis @ Expr::List(items)])
      if items.len() == 3 && is_zero_vector(axis) =>
    {
      Some(format_message_slots(
        "RotationMatrix::idir: Direction vector {} has zero magnitude.",
        &[axis],
      ))
    }
    (
      "ShearingTransform" | "ShearingMatrix",
      [_, direction @ Expr::List(v), normal @ Expr::List(n), ..],
    ) if v.len() == n.len()
      && let Some(zero) =
        [direction, normal].into_iter().find(|v| is_zero_vector(v)) =>
    {
      Some(format_message_slots(
        &format!("{name}::idir: Direction vector {{}} has zero magnitude."),
        &[zero],
      ))
    }
    (
      "ShearingTransform",
      [_, direction @ Expr::List(v), normal @ Expr::List(n), ..],
    ) if v.len() == n.len()
      && v.len() > 1
      && crate::functions::linear_algebra_ast::are_parallel(v, n) =>
    {
      Some(format_message_slots(
        "ShearingTransform::proj: The projection of {} onto the plane \
         defined by {} has zero magnitude.",
        &[direction, normal],
      ))
    }
    (
      "SymmetricGroup" | "AlternatingGroup" | "CyclicGroup" | "DihedralGroup",
      [Expr::Integer(degree)],
    ) if *degree < i128::from(name == "DihedralGroup") => {
      let (tag, kind) = if name == "DihedralGroup" {
        ("intpm", "Positive")
      } else {
        ("intnm", "Non-negative")
      };
      Some(format_message_slots(
        &format!(
          "{name}::{tag}: {kind} machine-sized integer expected at position \
           1 in {{}}."
        ),
        &[&call()],
      ))
    }
    // (With the slots of the message the wrong way round.)
    ("AbelianGroup", [Expr::List(orders)])
      if orders.iter().any(|n| matches!(n, Expr::Integer(..0))) =>
    {
      Some(format_message_slots(
        "AbelianGroup::intnm: Non-negative machine-sized integer expected at \
         position {} in 1.",
        &[&call()],
      ))
    }
    ("LUDecomposition", [matrix])
      if crate::functions::predicate_ast::is_numeric_q(matrix) =>
    {
      Some(format_message_slots(
        "LUDecomposition::matrix: Argument {} at position 1 is not a \
         nonempty rectangular matrix.",
        &[matrix],
      ))
    }
    ("DigitSum", [number, ..])
      if matches!(number, Expr::Real(_))
        || crate::functions::math_ast::has_nonreal_numeric_value(number)
        || matches!(number, Expr::FunctionCall { name, .. }
          if name == "Rational") =>
    {
      Some(format_message_slots(
        "DigitSum::int: Integer expected at position 1 in {}.",
        &[number],
      ))
    }
    ("DigitSum", [Expr::Integer(_) | Expr::BigInteger(_), base, ..])
      if matches!(base, Expr::Integer(b) if *b < 2)
        || matches!(base, Expr::Real(_))
        || matches!(base, Expr::FunctionCall { name, .. }
          if name == "Rational") =>
    {
      Some(format_message_slots(
        "DigitSum::ibase: Base {} is not an integer greater than 1.",
        &[base],
      ))
    }
    // Two vectors to turn into each other, and a fixed point.
    ("RotationTransform", [angle @ Expr::List(pair), point])
      if pair.len() == 2
        && pair.iter().all(|v| matches!(v, Expr::List(_)))
        && matches!(point, Expr::List(p)
          if p.iter().any(|v| matches!(v, Expr::List(_))) && p.len() == 2) =>
    {
      Some(format_message_slots(
        "RotationTransform::inpf12: For the given first argument {}, the \
         second argument {} must be a vector.",
        &[angle, point],
      ))
    }
    ("RotationTransform", [_, axes @ Expr::List(items)])
      if items.len() != 2
        && items.iter().any(|v| matches!(v, Expr::List(_))) =>
    {
      Some(format_message_slots(
        "RotationTransform::inpf2: {} is not a vector or a list of two \
         vectors.",
        &[axes],
      ))
    }
    ("RotationTransform", [Expr::List(pair), point @ Expr::List(p)])
      if pair.len() == 2
        && let [Expr::List(u), Expr::List(v)] = &pair[..]
        && (u.len() != v.len() || u.len() != p.len()) =>
    {
      let other = if u.len() == p.len() { &pair[1] } else { point };
      let (first, second) = (&pair[0], other);
      Some(format_message_slots(
        "RotationTransform::idim: {} and {} must have the same length.",
        &[first, second],
      ))
    }
    ("RotationTransform", [Expr::List(pair)] | [Expr::List(pair), _])
      if pair.len() == 2
        && pair.iter().all(|v| matches!(v, Expr::List(_)))
        && let Some(zero) = pair.iter().find(|v| is_zero_vector(v)) =>
    {
      Some(format_message_slots(
        "RotationTransform::idir: Direction vector {} has zero magnitude.",
        &[zero],
      ))
    }
    ("RotationTransform" | "RotationMatrix", [_, axis])
      if crate::functions::predicate_ast::is_numeric_q(axis) =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::inpf2: {{}} is not a vector or a list of two vectors."
        ),
        &[axis],
      ))
    }
    ("RotationTransform", [_, axis @ Expr::List(items), ..])
      if items.len() == 3 && is_zero_vector(axis) =>
    {
      Some(format_message_slots(
        "RotationTransform::idir: Direction vector {} has zero magnitude.",
        &[axis],
      ))
    }
    ("RotationTransform", [_, axis @ Expr::List(items)])
      if !matches!(items.len(), 2 | 3)
        && !items.iter().any(|v| matches!(v, Expr::List(_))) =>
    {
      Some(format_message_slots(
        "RotationTransform::v3d: {} is not a vector of length 3.",
        &[axis],
      ))
    }
    (
      "RotationTransform",
      [_, axis @ Expr::List(direction), point @ Expr::List(through)],
    ) if !direction.iter().any(|v| matches!(v, Expr::List(_)))
      && !through.iter().any(|v| matches!(v, Expr::List(_)))
      && (direction.len() != through.len() || direction.len() == 2) =>
    {
      Some(if direction.len() == through.len() {
        format_message_slots(
          "RotationTransform::v3d: {} is not a vector of length 3.",
          &[axis],
        )
      } else {
        format_message_slots(
          "RotationTransform::idim: {} and {} must have the same length.",
          &[axis, point],
        )
      })
    }
    (
      "Downsample" | "Upsample",
      [
        array @ Expr::List(items),
        Expr::Integer(factor @ 1..),
        offset,
        ..,
      ],
    ) if !items.iter().any(|i| matches!(i, Expr::List(_)))
      && !matches!(offset, Expr::Integer(o) if (1..=*factor).contains(o))
      && !matches!(offset, Expr::List(_)) =>
    {
      let _ = array;
      Some(format_message_slots(
        &format!(
          "{name}::phase: {{}} is not a positive machine integer not larger \
           than a corresponding factor or a vector of such numbers of length \
           1."
        ),
        &[offset],
      ))
    }
    ("LeastSquares", [matrix @ Expr::List(_), _, ..])
      if matrix_rows(matrix).is_none() =>
    {
      Some(format_message_slots(
        "LeastSquares::matrix: Argument {} at position 1 is not a nonempty \
         rectangular matrix.",
        &[matrix],
      ))
    }
    ("LeastSquares", [matrix, Expr::List(target), ..])
      if matrix_rows(matrix).is_some_and(|rows| rows != target.len()) =>
    {
      Some(
        "LeastSquares::lslc: Coefficient matrix and target vector(s) or \
         matrix do not have the same dimensions."
          .to_string(),
      )
    }
    ("GraphPower", [Expr::FunctionCall { name: graph, .. }, power])
      if graph == "Graph"
        && !matches!(power, Expr::Integer(1..) | Expr::BigInteger(_)) =>
    {
      Some(format_message_slots(
        "GraphPower::intp: Positive integer expected at position 2 in {}.",
        &[&unevaluated(name, args)],
      ))
    }
    ("Eigenvalues" | "Eigenvectors" | "Eigensystem", [matrix, ..])
      if let (Some(rows), Expr::List(lines)) =
        (matrix_rows(matrix), matrix)
        && matches!(lines.first(), Some(Expr::List(l)) if l.len() != rows) =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::matsq: Argument {{}} at position 1 is not a nonempty \
           square matrix."
        ),
        &[matrix],
      ))
    }
    // Integers beyond the longest type.
    ("NumericArray", [data @ Expr::List(items)])
      if !items.is_empty()
        && entries_all(data, &|e| {
          matches!(e, Expr::Integer(_) | Expr::BigInteger(_))
        })
        && let signed = !entries_all(data, &|e| {
          try_eval_to_f64(e).is_some_and(|v| v >= 0.0)
        })
        && !entries_all(data, &|e| match e {
          Expr::Integer(n) if signed => i64::try_from(*n).is_ok(),
          Expr::Integer(n) => u64::try_from(*n).is_ok(),
          _ => false,
        }) =>
    {
      Some(format_message_slots(
        if signed {
          "NumericArray::nata: Elements in {} are inconsistent with all \
           supported types."
        } else {
          "NumericArray::nconvaa: Elements of {} cannot be stored as a \
           single type without loss of information. Specify a target type or \
           try using one of the following conversion methods: \"Coerce\", \
           \"Round\", \"ClipAndCoerce\" or \"ClipAndRound\"."
        },
        &[data],
      ))
    }
    // Neither fractions nor exact numbers off the real line have a type.
    ("NumericArray", [data @ Expr::List(_)])
      if {
        // (Nor have named constants beside machine numbers.)
        let fits: &dyn Fn(&Expr) -> bool =
          if crate::syntax::contains_inexact(data) {
            &|e| {
              !matches!(e, Expr::Constant(_) | Expr::Identifier(_))
                || matches!(e, Expr::Identifier(i) if i == "I")
            }
          } else {
            &|e| matches!(e, Expr::Integer(_) | Expr::BigInteger(_))
          };
        entries_all(data, &|e| {
          crate::functions::predicate_ast::is_numeric_q(e)
            || matches!(e, Expr::Identifier(i) if i == "Infinity")
        }) && !entries_all(data, fits)
      } =>
    {
      Some(format_message_slots(
        "NumericArray::nata: Elements in {} are inconsistent with all \
         supported types.",
        &[data],
      ))
    }
    ("NumericArray", [data])
      if holds_symbolic_entries(data)
        || !matches!(data, Expr::List(_))
          && !matches!(data, Expr::FunctionCall { name, .. }
            if name.ends_with("Array")) =>
    {
      Some(format_message_slots(
        "NumericArray::nata: Elements in {} are inconsistent with all \
         supported types.",
        &[data],
      ))
    }
    ("NumericArray", [Expr::Identifier(_), Expr::String(kind)])
      if numeric_array_type(kind).is_some() =>
    {
      Some(format_message_slots(
        "NumericArray::lend: The argument at position 1 in {} should be a \
         list of data.",
        &[&call()],
      ))
    }
    ("NumericArray", [data, Expr::String(kind)])
      if let Some(fits) = numeric_array_type(kind)
        && (matches!(data, Expr::List(_))
          || crate::functions::predicate_ast::is_numeric_q(data)) =>
    {
      let ragged = !matches!(data, Expr::List(_))
        || matches!(
          crate::evaluator::evaluate_function_call_ast(
            "ArrayQ",
            std::slice::from_ref(data)
          ),
          Ok(Expr::Identifier(ref b)) if b == "False"
        );
      if ragged {
        return Some(format_message_slots(
          "NumericArray::lend: The argument at position 1 in {} should be a \
           list of data.",
          &[&call()],
        ));
      }
      if entries_all(data, &fits) {
        return None;
      }
      Some(format_message_slots(
        &format!(
          "NumericArray::nconvsa: The argument {{}} cannot be automatically \
           converted to a NumericArray of type {kind}. Try using one of the \
           following conversion methods: \"Round\", \"ClipAndCoerce\" or \
           \"ClipAndRound\"."
        ),
        &[data],
      ))
    }
    ("NumericArray", [data @ Expr::List(items)])
      if items.iter().any(|i| matches!(i, Expr::List(_)))
        && items.iter().any(|i| !matches!(i, Expr::List(_))) =>
    {
      Some(format_message_slots(
        "NumericArray::nata: Elements in {} are inconsistent with all \
         supported types.",
        &[data],
      ))
    }
    ("RealDigits", [_, _, _, start])
      if crate::functions::math_ast::is_number_literal(start)
        && !matches!(start, Expr::Integer(_)) =>
    {
      Some(format_message_slots(
        "RealDigits::intm: Machine-sized integer expected at position 4 in \
         {}.",
        &[&call()],
      ))
    }
    ("ChineseRemainder", [Expr::List(_), Expr::List(_), offset])
      if !matches!(offset, Expr::Integer(_) | Expr::BigInteger(_)) =>
    {
      Some(format_message_slots(
        "ChineseRemainder::int: Integer expected at position 3 in {}.",
        &[&call()],
      ))
    }
    ("IntegerExponent", [n, ..])
      if args.len() <= 2
        && crate::functions::predicate_ast::is_numeric_q(n)
        && !matches!(n, Expr::Integer(_) | Expr::BigInteger(_)) =>
    {
      Some(format_message_slots(
        "IntegerExponent::int: Integer expected at position 1 in {}.",
        &[&call()],
      ))
    }
    ("LowpassFilter" | "HighpassFilter", [Expr::List(_), cutoff, ..])
      if match cutoff {
        Expr::List(cs) => cs.len() != 1 || !is_nonnegative(&cs[0]),
        Expr::String(_) => true,
        c => {
          crate::functions::predicate_ast::is_numeric_q(c) && !is_nonnegative(c)
        }
      } =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::freq: {{}} should be a non-negative real number or a \
           vector of such numbers."
        ),
        &[cutoff],
      ))
    }
    ("BandpassFilter" | "BandstopFilter", [Expr::List(_), band, ..])
      if !matches!(band, Expr::List(b)
        if b.len() == 2 && b.iter().all(is_nonnegative)) =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::freq: {{}} should be a vector of two non-negative, \
           ordered real numbers or a list of such vectors."
        ),
        &[band],
      ))
    }
    ("PermutationProduct", [_, _, ..])
      if let Some(bad) = args.iter().find(|a| {
        matches!(a, Expr::FunctionCall { name, args }
        if name == "Cycles"
          && matches!(&args[..], [Expr::List(cycles)]
            if cycles.iter().any(|c| match c {
              Expr::List(points) => points
                .iter()
                .any(|p| !matches!(p, Expr::Integer(1..))),
              _ => true,
            })))
      }) =>
    {
      Some(format_message_slots(
        "PermutationProduct::perm: {} is not a valid permutation.",
        &[bad],
      ))
    }
    // Points in space are near only to one of the same dimension.
    ("Nearest" | "NearestFunction", [points, target, ..])
      if let data @ Expr::List(rows) = (match points {
        Expr::Rule { pattern, .. } => pattern.as_ref(),
        other => other,
      }) && let Some(Expr::List(first)) = rows.first()
        && rows.iter().all(|row| {
          matches!(row, Expr::List(cells) if cells.len() == first.len()
            && !cells.iter().any(|c| matches!(c, Expr::List(_))))
        })
        && !crate::syntax::is_rule_expr(target)
        && !matches!(target, Expr::FunctionCall { name, .. }
          if name == "Nearest" || name == "NearestFunction")
        && !{
          let fits = |p: &Expr| {
            matches!(p, Expr::List(cells) if cells.len() == first.len()
              && !cells.iter().any(|c| matches!(c, Expr::List(_))))
          };
          fits(target)
            || matches!(target, Expr::List(targets)
              if targets.iter().all(fits))
        } =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::dmtch: The dimensions of {{}} and {{}} do not match."
        ),
        &[data, target],
      ))
    }
    ("Nearest" | "NearestFunction", [points, target, rest @ ..])
      if rest.len() <= 1
        && !rest.iter().any(crate::syntax::is_rule_expr)
        && let Expr::List(points) = match points {
          Expr::Rule { pattern, .. } => pattern.as_ref(),
          other => other,
        }
        && let Some(first) =
          points.iter().find(|p| no_numeric_distance(p, target)) =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::neard: The default distance function does not give a \
           real numeric distance when applied to the point pair {{}} and {{}}."
        ),
        &[target, first],
      ))
    }
    ("UnateQ", [_, spec])
      if let Some(bad) = match spec {
        Expr::List(items) => items.iter().find(|i| !is_boolean_variable(i)),
        one => (!is_boolean_variable(one)).then_some(one),
      } =>
    {
      Some(format_message_slots(
        "UnateQ::bvar: {} is not a valid Boolean variable.",
        &[bad],
      ))
    }
    ("BooleanCountingFunction", [_, count, ..])
      if matches!(count, Expr::Integer(n)
        if *n < 0 || i64::try_from(*n).is_err())
        || matches!(count, Expr::BigInteger(_)) =>
    {
      Some(
        "BooleanCountingFunction::intnm: Non-negative machine-sized integer \
         expected at position 2 in BooleanCountingFunction."
          .to_string(),
      )
    }
    ("Apart", [_, Expr::Identifier(s)]) if s == "I" => {
      Some("General::ivar: I is not a valid variable.".to_string())
    }
    ("Sort", [Expr::FunctionCall { name, args }])
      if name == "Graph"
        && matches!(&args[..], [Expr::List(_), Expr::List(_), ..]) =>
    {
      Some(format_message_slots(
        "Sort::normal: Nonatomic expression expected at position 1 in {}.",
        &[&call()],
      ))
    }
    ("Subsequences", [_, _, part])
      if matches!(part, Expr::Identifier(s) if s != "All" && s != "None")
        || matches!(part, Expr::String(_) | Expr::Real(_)) =>
    {
      Some(format_message_slots(
        "Subsequences::seq: Position 3 of {} must be All, None, m, {m}, \
         {m, n} or {m, n, s}, where m and n are integers and s is a nonzero \
         integer.",
        &[&call()],
      ))
    }
    ("Curl", [Expr::List(field), Expr::List(vars), Expr::String(_)])
      if vars.len() == 2
        && field.len() != 2
        && !field.iter().any(|f| matches!(f, Expr::List(_))) =>
    {
      Some(format_message_slots(
        &format!(
          "Curl::ndimv: There is no 2-dimensional curl for the \
           {}-dimensional vector {{}}.",
          field.len()
        ),
        &[&args[0]],
      ))
    }
    ("Downsample" | "Upsample", [data, _, ..])
      if matches!(data, Expr::Identifier(_) | Expr::String(_))
        || crate::functions::predicate_ast::is_numeric_q(data)
        || matches!(data, Expr::List(items) if items.is_empty())
        || matches!(data, Expr::FunctionCall { name, .. }
          if !crate::evaluator::is_builtin_symbol(name)) =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::data: Expecting an image, a sound, audio or a nonempty \
           array instead of {{}}."
        ),
        &[data],
      ))
    }
    ("Downsample" | "Upsample", [array @ Expr::List(_), factor, ..]) if !matches!(factor, Expr::Integer(n) if *n > 0) =>
    {
      let depth = match crate::evaluator::evaluate_function_call_ast(
        "Dimensions",
        std::slice::from_ref(array),
      ) {
        Ok(Expr::List(ref dims)) => dims.len(),
        _ => 1,
      };
      if name == "Downsample"
        && matches!(factor, Expr::List(factors) if factors.len() == depth
          && factors.iter().all(|f| matches!(f, Expr::Integer(n) if *n > 0)))
      {
        return None;
      }
      Some(format_message_slots(
        &format!(
          "{name}::factor: {{}} is not a positive machine integer or a \
           vector of such numbers of length {depth}."
        ),
        &[factor],
      ))
    }
    ("DifferenceQuotient", [_, Expr::List(spec)])
      if spec.first().is_some_and(|v| {
        crate::functions::calculus_ast::is_invalid_variable(v)
      }) =>
    {
      Some(format_message_slots(
        "General::ivar: {} is not a valid variable.",
        &[&spec[0]],
      ))
    }
    ("Drop" | "Take", [_, _, _, ..])
      if let Some(position) = args.iter().skip(1).position(|spec| {
        !crate::functions::list_helpers_ast::seq_spec_shape_ok(spec)
      }) =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::seqs: Sequence specification (+n, -n, {{+n}}, {{-n}}, \
           {{m, n}} or {{m, n, s}}) expected at position {} in {{}}.",
          position + 2
        ),
        &[&call()],
      ))
    }
    ("ShearingMatrix", [angle @ Expr::List(_), _, _]) => {
      Some(format_message_slots(
        "ShearingMatrix::inps: {} is not a scalar.",
        &[angle],
      ))
    }
    ("ShearingMatrix", [_, first @ Expr::List(_), second])
      if crate::functions::predicate_ast::is_numeric_q(second) =>
    {
      Some(format_message_slots(
        "ShearingMatrix::idim: {} and {} must have the same length.",
        &[first, second],
      ))
    }
    ("O", [variable, ..])
      if crate::functions::predicate_ast::is_numeric_q(variable) =>
    {
      Some(format_message_slots(
        "Series::ivar: {} is not a valid variable.",
        &[variable],
      ))
    }
    ("Vectors", [dimension @ Expr::Identifier(domain), _])
      if matches!(domain.as_str(), "Reals" | "Complexes" | "Integers") =>
    {
      Some(format_message_slots(
        "Vectors::nodim: Invalid dimension specification {}.",
        &[dimension],
      ))
    }
    ("Vectors", [Expr::Integer(1..) | Expr::Identifier(_), domain])
      if crate::functions::predicate_ast::is_numeric_q(domain) =>
    {
      Some(format_message_slots(
        "Vectors::nodom: Invalid domain specification {}.",
        &[domain],
      ))
    }
    ("Minimize" | "Maximize", [Expr::List(problem), _, ..])
      if problem.len() > 1 && matches!(problem[0], Expr::List(_)) =>
    {
      Some(crate::syntax::format_message_with_expr(
        &format!("{name}::objfs: The objective function "),
        &problem[0],
        " should be scalar valued.",
      ))
    }
    ("NMinimize" | "NMaximize", [_, Expr::Identifier(b)])
      if matches!(b.as_str(), "True" | "False") =>
    {
      Some(format!("{name}::ivar: {b} is not a valid variable."))
    }
    ("Alphabet", [Expr::String(_), property])
      if crate::functions::predicate_ast::is_numeric_q(property) =>
    {
      Some(format_message_slots(
        "Alphabet::noprop: The property {} is not known or not available.",
        &[property],
      ))
    }
    ("Alphabet", [Expr::List(items)])
      if let Some((option, ..)) = items.iter().find_map(|i| match i {
        Expr::List(inner) => inner
          .first()
          .and_then(crate::functions::expr_form::rule_parts),
        _ => None,
      }) =>
    {
      Some(format_message_slots(
        "Alphabet::optx: Unknown option {} in {}.",
        &[option, &call()],
      ))
    }
    ("ShearingTransform" | "ShearingMatrix", [_, first, second, ..])
      if let (Expr::List(a), Expr::List(b)) = (first, second)
        && a.len() != b.len() =>
    {
      Some(format_message_slots(
        &format!("{name}::idim: {{}} and {{}} must have the same length."),
        &[first, second],
      ))
    }
    ("CurryApplied" | "Curry", [_, arity])
      if matches!(arity, Expr::Integer(..=-1))
        || name == "CurryApplied"
          && !matches!(arity, Expr::Integer(_))
          && !crate::functions::calculus_ast::is_infinity(arity)
          && !matches!(arity, Expr::List(items)
            if items.iter().all(|i| matches!(i, Expr::Integer(1..)))) =>
    {
      Some(format_message_slots(
        &format!("{name}::cst: Invalid {name} arity structure {{}}."),
        &[arity],
      ))
    }
    ("CarmichaelLambda", [n])
      if crate::functions::predicate_ast::is_numeric_q(n)
        && matches!(
          n,
          Expr::Real(_)
            | Expr::BigFloat(..)
            | Expr::Constant(_)
            | Expr::Identifier(_)
            | Expr::FunctionCall { .. }
            | Expr::BinaryOp { .. }
        ) =>
    {
      Some(format_message_slots(
        "CarmichaelLambda::int: Integer expected at position 1 in {}.",
        &[&call()],
      ))
    }
    ("BernsteinBasis", [degree, _, _])
      if crate::functions::predicate_ast::is_numeric_q(degree)
        && !matches!(degree, Expr::Integer(0..) | Expr::BigInteger(_)) =>
    {
      Some(format_message_slots(
        "BernsteinBasis::intnm: Non-negative machine-sized integer expected \
         at position 1 in {}.",
        &[&call()],
      ))
    }
    ("BernsteinBasis", [_, index, _])
      if crate::functions::predicate_ast::is_numeric_q(index)
        && !matches!(index, Expr::Integer(0..)) =>
    {
      Some(format_message_slots(
        "BernsteinBasis::intnm: Non-negative machine-sized integer expected \
         at position 2 in {}.",
        &[&call()],
      ))
    }
    (
      "BernsteinBasis",
      [Expr::Integer(degree), index @ Expr::Integer(i), _],
    ) if i > degree => Some(format_message_slots(
      "BernsteinBasis::invidx2: Index {} should be a machine-sized integer \
         between 0 and {}.",
      &[index, &Expr::Integer(*degree)],
    )),
    ("CardinalBSplineBasis", [degree, _])
      if matches!(degree, Expr::Real(_) | Expr::String(_) | Expr::List(_))
        || (crate::functions::predicate_ast::is_numeric_q(degree)
          && !matches!(degree, Expr::Integer(_)))
        || matches!(degree, Expr::FunctionCall { name, .. }
          if name == "Rational" || name == "Complex") =>
    {
      Some(format_message_slots(
        "CardinalBSplineBasis::intnm: Non-negative machine-sized integer \
         expected at position 1 in {}.",
        &[&call()],
      ))
    }
    ("FindCycle", [_, rest @ ..])
      if rest.len() < 3
        && let Some(bad) = {
          use crate::functions::graph::{fc_parse_count, fc_parse_kspec};
          rest
            .first()
            .filter(|k| {
              try_eval_to_f64(k).is_none() && fc_parse_kspec(Some(k)).is_none()
            })
            .or_else(|| {
              rest.get(1).filter(|c| fc_parse_count(Some(c)).is_none())
            })
        } =>
    {
      Some(format_message_slots(
        "FindCycle::inv: The argument {} in {} is not a valid parameter.",
        &[bad, &call()],
      ))
    }
    ("PrimitiveRoot", [Expr::Integer(2..), start])
      if matches!(start, Expr::Integer(..=0) | Expr::Real(_))
        || matches!(start, Expr::FunctionCall { name, .. }
          if name == "Rational" || name == "Complex") =>
    {
      Some(format_message_slots(
        "PrimitiveRoot::intg: Integer greater than 0 expected at position 2 \
         in {}.",
        &[&call()],
      ))
    }
    ("PrimitiveRoot", [modulus, _])
      if matches!(modulus, Expr::Integer(..=1) | Expr::Real(_))
        || matches!(modulus, Expr::FunctionCall { name, .. }
          if name == "Rational" || name == "Complex") =>
    {
      Some(format_message_slots(
        "PrimitiveRoot::intg: Integer greater than 1 expected at position 1 \
         in {}.",
        &[&call()],
      ))
    }
    ("RomanNumeral", [number])
      if matches!(number, Expr::Real(_) | Expr::BigFloat(..))
        || matches!(number, Expr::FunctionCall { name, .. }
          if name == "Rational") =>
    {
      Some(format_message_slots(
        "RomanNumeral::int: The numeric expression {} is not an integer.",
        &[&call()],
      ))
    }
    ("CategoricalDistribution", [Expr::List(classes), Expr::List(weights)])
      if classes.len() != weights.len()
        && !weights
          .iter()
          .any(|w| crate::functions::expr_form::rule_parts(w).is_some())
        && !classes.iter().any(|c| matches!(c, Expr::List(_))) =>
    {
      Some(format!(
        "CategoricalDistribution::mlwrgcatweightconf: Probabilities should \
         be a numeric vector of length {} in order to conform with the \
         domain specified.",
        classes.len()
      ))
    }
    (
      "Root",
      [
        number @ (Expr::Integer(_) | Expr::Real(_)),
        polynomial,
        rest @ ..,
      ],
    ) if rest.is_empty()
      && !matches!(polynomial, Expr::Integer(_) | Expr::List(_)) =>
    {
      Some(format_message_slots(
        "Root::nup: {} is not a univariate polynomial.",
        &[number],
      ))
    }
    // (Here the function stands in the place of a variable.)
    (
      "Root",
      [
        constant @ (Expr::Integer(_) | Expr::Real(_) | Expr::Identifier(_)),
        variable @ Expr::Function { .. },
        index @ Expr::Integer(1..),
      ],
    ) => Some(format_message_slots(
      "Root::deg: {} has fewer than {} root(s) as a polynomial in {}.",
      &[constant, index, variable],
    )),
    (
      "Root",
      [f @ Expr::Function { .. }, index @ Expr::Function { .. }, ..],
    ) => {
      let _ = f;
      Some(format_message_slots(
        "Root::rnum: {} is not a valid root number.",
        &[index],
      ))
    }
    ("VectorAngle", [u, v]) => {
      let vector = |e: &Expr| {
        matches!(e, Expr::List(items) if !items.is_empty()
          && !items.iter().any(|i| matches!(i, Expr::List(_))))
      };
      let constant = |e: &Expr| {
        matches!(e, Expr::List(_) | Expr::String(_))
          || crate::functions::predicate_ast::is_numeric_q(e)
      };
      match [u, v].into_iter().find(|e| !vector(e) && constant(e)) {
        Some(bad) => Some(format_message_slots(
          "VectorAngle::vec: Input {} is not a vector.",
          &[bad],
        )),
        None => match (u, v) {
          (Expr::List(a), Expr::List(b)) if a.len() != b.len() => {
            Some(format_message_slots(
              "VectorAngle::length: The vectors {} and {} have different \
               lengths.",
              &[u, v],
            ))
          }
          _ => None,
        },
      }
    }
    ("Subresultants", [_, _, _, option])
      if let Some((Expr::Identifier(o), Expr::Integer(p), _)) =
        crate::functions::expr_form::rule_parts(option)
        && o == "Modulus"
        && *p != 0
        && !crate::functions::math_ast::is_prime_i128(p.abs()) =>
    {
      Some(format_message_slots(
        "Subresultants::modp: The value of the option {} should be a prime \
         number or zero.",
        &[option],
      ))
    }
    ("Subresultants", [p, q, Expr::Identifier(var), ..])
      if [p, q].into_iter().any(|e| {
        let (_, below) =
          crate::functions::polynomial_ast::together::extract_num_den(
            &crate::functions::polynomial_ast::together::together_expr(e),
          );
        crate::functions::polynomial_ast::contains_var(&below, var)
      }) =>
    {
      Some(format_message_slots(
        "Subresultants::npolys: {} and {} should be polynomials.",
        &[p, q],
      ))
    }
    ("Subresultants", [_, _, var, ..])
      if !matches!(var, Expr::Identifier(_))
        && crate::functions::calculus_ast::is_invalid_variable(var) =>
    {
      Some(format_message_slots(
        "Subresultants::ivar: {} is not a valid variable.",
        &[var],
      ))
    }
    ("Discriminant", [poly, Expr::Identifier(var)])
      if crate::functions::polynomial_ast::contains_var(poly, var)
        && !crate::functions::polynomial_ast::is_polynomial(poly, var) =>
    {
      Some(format_message_slots(
        "Discriminant::poly2: {} is not a well-formed polynomial in {}.",
        &[poly, &args[1]],
      ))
    }
    (
      "PolynomialGCD"
      | "PolynomialLCM"
      | "PolynomialExtendedGCD"
      | "PolynomialQuotient"
      | "PolynomialRemainder"
      | "PolynomialQuotientRemainder"
      | "Factor"
      | "FactorSquareFree"
      | "FactorSquareFreeList"
      | "FactorList"
      | "Cancel"
      | "Together",
      [_, .., option],
    ) if let Some((Expr::Identifier(o), modulus, _)) =
      crate::functions::expr_form::rule_parts(option)
      && o == "Modulus"
      && match modulus {
        Expr::Integer(p) => {
          *p != 0 && !crate::functions::math_ast::is_prime_i128(p.abs())
        }
        Expr::FunctionCall { name: head, .. } => {
          head == "Rational" && name == "PolynomialExtendedGCD"
        }
        _ => false,
      } =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::modp: The value of the option {{}} should be a prime \
           number or zero."
        ),
        &[option],
      ))
    }
    ("StringTake", [Expr::String(_), span])
      if let Expr::FunctionCall {
        name: head,
        args: ends,
      } = span
        && is_no_string_position(head, ends) =>
    {
      Some(format_message_slots(
        "StringTake::mseqs: Sequence specification (+n, -n, {+n}, {-n}, {m, \
         n} or {m, n, s}) or a list of sequence specifications expected at \
         position 2 in {}.",
        &[&call()],
      ))
    }
    ("StringDrop", [Expr::String(_), span])
      if let Expr::FunctionCall {
        name: head,
        args: ends,
      } = span
        && is_no_string_position(head, ends) =>
    {
      Some(format_message_slots(
        "StringDrop::seqs: Sequence specification (+n, -n, {+n}, {-n}, {m, \
         n} or {m, n, s}) expected at position 2 in {}.",
        &[&call()],
      ))
    }
    ("StringReplacePart", [_, _, spec @ Expr::List(items)])
      if items.len() == 2
        && !items.iter().any(|e| matches!(e, Expr::List(_)))
        && items.iter().any(|e| !matches!(e, Expr::Integer(_))) =>
    {
      Some(format_message_slots(
        "StringReplacePart::psl: Position specification {} in {} is not a \
         machine-sized integer or a list of machine-sized integers.",
        &[spec, &Expr::List(vec![spec.clone()].into())],
      ))
    }
    // Each position is a span `{m, n}`, and there is one of the strings for
    // each.
    (
      "StringReplacePart",
      [
        Expr::String(_),
        new,
        spec @ (Expr::List(_) | Expr::Integer(_)),
      ],
    ) if let spans = match spec {
      Expr::List(items)
        if items.is_empty()
          || items.iter().any(|e| matches!(e, Expr::List(_))) =>
      {
        items.to_vec()
      }
      Expr::Integer(n) => {
        let span = if *n < 0 { [*n, -1] } else { [1, *n] };
        vec![Expr::List(span.map(Expr::Integer).to_vec().into())]
      }
      _ => vec![spec.clone()],
    } && (spans
      .iter()
      .any(|s| !matches!(s, Expr::List(ends) if ends.len() == 2))
      || matches!(new, Expr::List(strings)
          if strings.len() != spans.len())) =>
    {
      let bad = spans
        .iter()
        .position(|s| !matches!(s, Expr::List(ends) if ends.len() == 2));
      let spans = Expr::List(spans.into());
      Some(match bad {
        Some(i) => format_message_slots(
          &format!(
            "StringReplacePart::spos: Position specification {{m, n}} is \
             expected at position {} in {{}}.",
            i + 1
          ),
          &[&spans],
        ),
        None => format_message_slots(
          "StringReplacePart::plen: {} and {} should have the same length.",
          &[new, &spans],
        ),
      })
    }
    ("Correlation" | "Covariance", [Expr::List(items)])
      if items.len() > 1
        && items.iter().any(|r| matches!(r, Expr::List(_)))
        && !crate::functions::math_ast::is_rectangular_rows(items) =>
    {
      Some(format!(
        "{name}::arg1: The first argument must be a vector, a matrix or a \
         multivariate distribution."
      ))
    }
    ("Correlation", [data])
      if crate::functions::predicate_ast::is_numeric_q(data)
        || matches!(data, Expr::String(_)) =>
    {
      Some(format_message_slots(
        "Correlation::shlen: The argument {} should have at least two \
         elements.",
        &[data],
      ))
    }
    ("AngleBisector", [_, kind])
      if matches!(kind, Expr::List(_) | Expr::Integer(_) | Expr::Real(_))
        || matches!(kind, Expr::String(k)
          if k != "Interior" && k != "Exterior") =>
    {
      Some(format_message_slots(
        "AngleBisector::spec: Specification {} in {} should be either \
         \"Interior\" or \"Exterior\".",
        &[kind, &unevaluated(name, args)],
      ))
    }
    ("Correlation", [data @ Expr::List(items)])
      if items.len() == 1 && !matches!(items[0], Expr::List(_)) =>
    {
      Some(format_message_slots(
        "Correlation::shlen: The argument {} should have at least two \
         elements.",
        &[data],
      ))
    }
    ("Discriminant" | "Resultant", [.., option])
      if let Some((Expr::Identifier(o), modulus, _)) =
        crate::functions::expr_form::rule_parts(option)
        && o == "Modulus"
        && !matches!(modulus, Expr::Integer(p)
          if *p == 0 || crate::functions::math_ast::is_prime_i128(*p)) =>
    {
      if matches!(modulus, Expr::Integer(_)) {
        Some(format_message_slots(
          &format!(
            "{name}::modp: The value of the option {{}} should be a prime \
             number or zero."
          ),
          &[option],
        ))
      } else {
        Some(format_message_slots(
          &format!("{name}::modint: Modulus {{}} must be an integer."),
          &[modulus],
        ))
      }
    }
    ("RealExponent" | "MantissaExponent", [_, base])
      if crate::functions::predicate_ast::is_numeric_q(base)
        && !try_eval_to_f64(base).is_some_and(|b| b > 1.0) =>
    {
      Some(format_message_slots(
        &format!(
          "{name}::rbase: Base {{}} is not a real number greater than 1."
        ),
        &[base],
      ))
    }
    ("Integrate", [_, _, ..]) => {
      let unknown = args[2..].iter().find(|o| {
        let (Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }) =
          o
        else {
          return false;
        };
        !matches!(pattern.as_ref(), Expr::Identifier(n) | Expr::String(n)
          if matches!(n.as_str(),
            "Assumptions" | "GenerateConditions" | "PrincipalValue"))
      })?;
      let (Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }) =
        unknown
      else {
        return None;
      };
      Some(format_message_slots(
        "Integrate::optx: Unknown option {} in {}.",
        &[pattern, &call()],
      ))
    }
    ("AffineTransform", [spec]) if atom_or_list(spec) => match spec {
      Expr::List(parts)
        if parts.len() == 2
          && matrix_rows(&parts[0]).is_some()
          && matches!(&parts[1], Expr::List(v)
            if v.iter().all(|e| !matches!(e, Expr::List(_)))) =>
      {
        rows_and_vector(name, &parts[0], &parts[1])
      }
      _ if matrix_rows(spec).is_some() || !matches!(spec, Expr::List(_)) => {
        None
      }
      Expr::List(parts) if parts.iter().any(|p| matches!(p, Expr::List(_))) => {
        Some(format_message_slots(
          "AffineTransform::inpf: {} is not a matrix or a list containing a \
           matrix and a vector.",
          &[spec],
        ))
      }
      _ => None,
    },
    ("LinearFractionalTransform", [Expr::List(parts)])
      if parts.len() == 4
        && matrix_rows(&parts[0]).is_some()
        && matches!(&parts[1], Expr::List(_)) =>
    {
      rows_and_vector(name, &parts[0], &parts[1])
    }
    ("LinearFractionalTransform", [spec])
      if crate::functions::predicate_ast::is_numeric_q(spec) =>
    {
      Some(format_message_slots(
        "LinearFractionalTransform::inpf: {} is not a matrix or a list \
         containing a matrix, two vectors and a scalar.",
        &[spec],
      ))
    }
    (
      "ReflectionTransform",
      [normal @ Expr::List(n), point @ Expr::List(p)],
    ) if n.len() != p.len() => Some(format_message_slots(
      "ReflectionTransform::idim: {} and {} must have the same length.",
      &[normal, point],
    )),
    ("Solve", [_, _, _, domain])
      if !super::arg_count::is_option_arg(domain)
        && !matches!(domain, Expr::Identifier(d)
          if matches!(d.as_str(), "Complexes" | "Reals" | "Algebraics"
            | "Rationals" | "Integers" | "Primes" | "Automatic")) =>
    {
      Some(format_message_slots(
        "Solve::bddom: Value {} of the domain argument should be Complexes, \
         Reals, Algebraics, Rationals, Integers, Primes or Automatic.",
        &[domain],
      ))
    }
    // A list of numbers is no variable either.
    ("Solve", [_, Expr::List(items), ..])
      if let Some(bad) = items.iter().find(|v| {
        matches!(v, Expr::List(inner) if !inner.is_empty()
          && inner.iter().all(crate::functions::predicate_ast::is_numeric_q))
      }) =>
    {
      Some(format_message_slots(
        "Solve::ivar: {} is not a valid variable.",
        &[bad],
      ))
    }
    ("Solve" | "NSolve", [_, vars, ..])
      if !super::arg_count::is_option_arg(vars) =>
    {
      let relation = |v: &&Expr| {
        matches!(v, Expr::Comparison { .. })
          || matches!(v, Expr::FunctionCall { name, .. }
            if matches!(name.as_str(), "And" | "Or" | "Not"))
          || matches!(
            v,
            Expr::BinaryOp {
              op: BinaryOperator::And | BinaryOperator::Or,
              ..
            } | Expr::UnaryOp {
              op: UnaryOperator::Not,
              ..
            }
          )
      };
      let bad = match vars {
        Expr::List(items) => items.iter().find(relation),
        one => Some(one).filter(relation),
      }?;
      let ivar = format_message_slots(
        &format!("{name}::ivar: {{}} is not a valid variable."),
        &[bad],
      );
      // What is no domain is reported first.
      if let [_, _, eliminated @ Expr::Identifier(domain)] = args
        && !super::polynomial_functions::solve_domain_name(domain)
      {
        crate::emit_message(&format_message_slots(
          &format!(
            "{name}::bdomv: Warning: {{}} is not a valid domain \
             specification. Assuming it is a variable to eliminate."
          ),
          &[eliminated],
        ));
      }
      Some(ivar)
    }
    _ => None,
  }
}

/// The message about a variable that two of the ranges have.
pub(crate) fn repeated_iterator(name: &str, args: &[Expr]) -> Option<String> {
  let variables: Vec<&Expr> = args
    .iter()
    .skip(1)
    .filter_map(|range| match range {
      Expr::List(items) if items.len() > 2 => items.first(),
      _ => None,
    })
    .collect();
  let twice = variables.iter().enumerate().find_map(|(i, v)| {
    variables[..i]
      .iter()
      .any(|before| crate::evaluator::expr_equal(before, v))
      .then_some(*v)
  })?;
  Some(format_message_slots(
    &format!("{name}::dupv: Duplicate variable {{}} found in {{}}."),
    &[twice, &unevaluated(name, args)],
  ))
}

/// Whether the symbol `function` occurs in `e` other than as the head of a
/// call or of its derivatives.
fn stands_alone(e: &Expr, function: &str) -> bool {
  let found = std::cell::Cell::new(false);
  fn visit(e: &Expr, function: &str, found: &std::cell::Cell<bool>) {
    match e {
      Expr::Identifier(s) if s == function => found.set(true),
      Expr::CurriedCall { args, .. } => {
        for a in args {
          visit(a, function, found);
        }
      }
      Expr::Identifier(_) => {}
      other => {
        crate::syntax::map_children(other, &|c| {
          visit(c, function, found);
          c.clone()
        });
      }
    }
  }
  visit(e, function, &found);
  found.get()
}

/// The elements of a list, or the one thing given instead.
/// `NearestTo[x, n]` with an `n` that is no number of neighbors.
pub(crate) fn is_invalid_nearest_to(args: &[Expr]) -> bool {
  matches!(args, [_, count]
    if !matches!(count, Expr::Integer(0..))
      && !matches!(count, Expr::Identifier(s) if s == "All" || s == "Infinity")
      && !matches!(count, Expr::List(pair) if pair.len() == 2)
      && !super::arg_count::is_option_arg(count))
}

/// A call of a built-in numeric function given as an unknown function: the
/// call, or its head where it depends on one of the variables.
fn builtin_call_as_unknown(functions: &Expr, variables: &Expr) -> Option<Expr> {
  elements(functions).iter().find_map(|f| {
    let Expr::FunctionCall { name, .. } = f else {
      return None;
    };
    if matches!(name.as_str(), "Plus" | "Times" | "Power" | "Rational")
      || !crate::evaluator::get_builtin_attributes(name)
        .contains(crate::evaluator::Attributes::NumericFunction)
    {
      return None;
    }
    let depends = elements(variables).iter().any(|v| {
      matches!(v, Expr::Identifier(v)
        if crate::functions::polynomial_ast::contains_var(f, v))
    });
    Some(if depends {
      Expr::Identifier(name.clone())
    } else {
      f.clone()
    })
  })
}

fn elements(e: &Expr) -> Vec<Expr> {
  match e {
    Expr::List(items) => items.to_vec(),
    one => vec![one.clone()],
  }
}

/// Is `count` a number of neighbors, possibly with a search radius?
fn nearest_count(count: &Expr) -> bool {
  let number = |e: &Expr| match e {
    Expr::Integer(n) => *n > 0,
    Expr::Identifier(s) => s == "All" || s == "Infinity",
    _ => false,
  };
  match count {
    Expr::List(pair) if pair.len() == 2 => {
      number(&pair[0])
        && (matches!(&pair[1], Expr::Identifier(s) if s == "Infinity")
          || try_eval_to_f64(&pair[1]).is_some_and(|r| r >= 0.0))
    }
    one => number(one),
  }
}

/// Points of which some are numbers and others vectors, or vectors of
/// different lengths.
fn uneven_points(points: &[Expr]) -> bool {
  let size = |p: &Expr| match p {
    Expr::List(coordinates)
      if coordinates
        .iter()
        .all(crate::functions::predicate_ast::is_numeric_q) =>
    {
      Some(coordinates.len())
    }
    p if crate::functions::predicate_ast::is_numeric_q(p) => Some(0),
    _ => None,
  };
  let sizes: Option<Vec<usize>> = points.iter().map(size).collect();
  sizes.is_some_and(|s| s.iter().any(|n| *n != s[0]))
}

/// Is there a zero among the overhangs of a list convolution?
fn overhang_invalid(overhang: &Expr) -> bool {
  match overhang {
    Expr::Integer(n) => *n == 0 || i64::try_from(*n).is_err(),
    Expr::List(items) => items.iter().any(overhang_invalid),
    _ => true,
  }
}

fn overhang_zero(overhang: &Expr) -> bool {
  match overhang {
    Expr::Integer(0) => true,
    Expr::List(items) => items.iter().any(overhang_zero),
    _ => false,
  }
}

/// A rectangular matrix of non-negative integers.
fn is_label_matrix(rows: &[Expr]) -> bool {
  let width = |r: &Expr| match r {
    Expr::List(row)
      if row.iter().all(|e| matches!(e, Expr::Integer(n) if *n >= 0)) =>
    {
      Some(row.len())
    }
    _ => None,
  };
  let first = rows.first().and_then(width);
  first.is_some() && rows.iter().all(|r| width(r) == first)
}

/// The number of rows of a matrix.
fn matrix_rows(e: &Expr) -> Option<usize> {
  let Expr::List(rows) = e else {
    return None;
  };
  let width = |r: &Expr| match r {
    Expr::List(row) if !row.iter().any(|e| matches!(e, Expr::List(_))) => {
      Some(row.len())
    }
    _ => None,
  };
  let first = rows.first().and_then(width);
  (first.is_some() && rows.iter().all(|r| width(r) == first))
    .then_some(rows.len())
}

fn atom_or_list(e: &Expr) -> bool {
  !matches!(e, Expr::FunctionCall { .. })
}

/// `name::idimr` for a matrix whose rows are not as many as the elements of
/// the vector it is used with.
fn rows_and_vector(name: &str, matrix: &Expr, vector: &Expr) -> Option<String> {
  let Expr::List(elements) = vector else {
    return None;
  };
  (matrix_rows(matrix)? != elements.len()).then(|| {
    format_message_slots(
      &format!(
        "{name}::idimr: The number of rows in {{}} is not equal to the \
         length of {{}}."
      ),
      &[matrix, vector],
    )
  })
}

/// Is `metric` nothing that could define a metric in `dimension` dimensions:
/// an algebraic expression, a number, or an array that is not a square matrix
/// of that size or a list of as many scale factors?
fn no_metric(metric: &Expr, dimension: usize) -> bool {
  match metric {
    Expr::Integer(_) | Expr::Real(_) | Expr::BinaryOp { .. } => true,
    // (Known charts have a dimension of their own.)
    Expr::String(chart)
      if matches!(chart.as_str(), "Polar" | "Bipolar" | "Elliptic") =>
    {
      dimension != 2
    }
    Expr::String(chart)
      if matches!(
        chart.as_str(),
        "Cylindrical"
          | "Spherical"
          | "Bispherical"
          | "BipolarCylindrical"
          | "CircularParaboloidal"
          | "ConfocalEllipsoidal"
          | "ConfocalParaboloidal"
          | "Conical"
          | "EllipticCylindrical"
          | "OblateSpheroidal"
          | "ParabolicCylindrical"
          | "ProlateSpheroidal"
          | "SixSphere"
          | "Toroidal"
      ) =>
    {
      dimension != 3
    }
    Expr::String(chart) => !matches!(
      chart.as_str(),
      "Cartesian"
        | "Polar"
        | "Cylindrical"
        | "Spherical"
        | "Bipolar"
        | "Bispherical"
        | "BipolarCylindrical"
        | "CircularParaboloidal"
        | "Confocal"
        | "ConfocalEllipsoidal"
        | "ConfocalParaboloidal"
        | "Conical"
        | "Elliptic"
        | "EllipticCylindrical"
        | "Hyperspherical"
        | "OblateSpheroidal"
        | "PlanarParabolic"
        | "ParabolicCylindrical"
        | "ProlateSpheroidal"
        | "SixSphere"
        | "Toroidal"
    ),
    Expr::FunctionCall { name, .. } => {
      matches!(name.as_str(), "Plus" | "Times" | "Power" | "Rational")
    }
    Expr::List(rows) if rows.iter().any(|r| matches!(r, Expr::List(_))) => {
      rows.len() != dimension
        || rows
          .iter()
          .any(|r| !matches!(r, Expr::List(row) if row.len() == dimension))
    }
    _ => false,
  }
}

/// The first application of one of `functions`, or of one of their
/// derivatives, to another number of arguments than `count`.
/// The operator of a derivative such as `Derivative[0, 0, 2][u][x, x, y]`,
/// and the derivative, when it is for another number of variables than
/// `count`.
fn operator_of_other_length(e: &Expr, count: usize) -> Option<(Expr, Expr)> {
  let length = |operator: &Expr| matches!(operator, Expr::FunctionCall { args, .. } if args.len() != count);
  match e {
    Expr::FunctionCall { name, args } if name == "Derivative" => {
      let orders: Vec<Expr> = args
        .iter()
        .take_while(|a| matches!(a, Expr::Integer(_)))
        .cloned()
        .collect();
      (orders.len() != count)
        .then(|| (crate::helpers::call("Derivative", orders), e.clone()))
    }
    Expr::CurriedCall { func, .. } => match func.as_ref() {
      Expr::CurriedCall { func: operator, .. } if length(operator) => {
        Some(((**operator).clone(), e.clone()))
      }
      _ => None,
    },
    _ => None,
  }
}

/// The first application in `e` of one of the functions to another number of
/// arguments than `count`.
fn application_with_other_count<'a>(
  e: &'a Expr,
  functions: &[String],
  count: usize,
) -> Option<&'a Expr> {
  let is_unknown = |name: &str| functions.iter().any(|f| f == name);
  let search = |parts: &'a [Expr]| {
    parts
      .iter()
      .find_map(|p| application_with_other_count(p, functions, count))
  };
  match e {
    Expr::FunctionCall { name, args } => {
      if is_unknown(name) && args.len() != count {
        return Some(e);
      }
      // `Derivative[k, f, x, …]`
      if name == "Derivative"
        && let Some(at) = args
          .iter()
          .position(|a| matches!(a, Expr::Identifier(f) if is_unknown(f)))
        && at + 1 < args.len()
        && args.len() - at - 1 != count
      {
        return Some(e);
      }
      search(args)
    }
    Expr::CurriedCall { func, args } => {
      if let Expr::CurriedCall {
        func: head,
        args: f,
      } = func.as_ref()
        && matches!(head.as_ref(), Expr::FunctionCall { name, .. }
          if name == "Derivative")
        && matches!(f.as_slice(), [Expr::Identifier(name)] if is_unknown(name))
        && (args.len() != count
          || matches!(head.as_ref(), Expr::FunctionCall { args, .. }
            if args.len() != count))
      {
        return Some(e);
      }
      if let Expr::FunctionCall { name, args: f } = func.as_ref()
        && name == "Derivative"
        && matches!(f.last(), Some(Expr::Identifier(name)) if is_unknown(name))
        && args.len() != count
      {
        return Some(e);
      }
      search(args)
    }
    Expr::List(items) => search(items),
    Expr::Comparison { operands, .. } => search(operands),
    Expr::BinaryOp { left, right, .. } => {
      application_with_other_count(left, functions, count)
        .or_else(|| application_with_other_count(right, functions, count))
    }
    Expr::UnaryOp { operand, .. } => {
      application_with_other_count(operand, functions, count)
    }
    _ => None,
  }
}

/// Is `group` a named group whose degree is no integer?
/// Whether `e` is a number that is not real.
fn is_not_real(e: &Expr) -> bool {
  crate::functions::predicate_ast::is_numeric_q(e)
    && crate::functions::math_ast::try_eval_to_f64(e).is_none()
    && crate::functions::math_ast::try_extract_complex_float(e)
      .is_some_and(|(_, im)| im != 0.0)
}

fn is_invalid_named_group(group: &Expr) -> bool {
  let Expr::FunctionCall { name, args } = group else {
    return false;
  };
  if name.starts_with("MathieuGroup") {
    return !args.is_empty();
  }
  if name == "AbelianGroup" {
    return !matches!(args.as_slice(), [Expr::List(orders)]
      if orders.iter().all(|n| matches!(n, Expr::Integer(0..))));
  }
  matches!(
    name.as_str(),
    "SymmetricGroup" | "AlternatingGroup" | "CyclicGroup" | "DihedralGroup"
  ) && !matches!(args.as_slice(), [Expr::Integer(degree)]
    if *degree >= i128::from(name == "DihedralGroup"))
}

/// Whether a call of `head` in place of a string position is a span with
/// other ends than numbers, or an `UpTo` without one length.
fn is_no_string_position(head: &str, args: &[Expr]) -> bool {
  match head {
    "Span" => args.iter().any(is_no_span_end),
    "UpTo" => {
      !matches!(args, [Expr::Integer(0..)])
        && !matches!(args, [Expr::Identifier(n)] if n == "Infinity")
    }
    _ => false,
  }
}

/// Whether `e` can't start or end a span: a symbol or a number that is no
/// integer.
fn is_no_span_end(e: &Expr) -> bool {
  matches!(e, Expr::Identifier(s) if s != "All")
    || crate::functions::predicate_ast::is_numeric_q(e)
      && !matches!(e, Expr::Integer(_))
}

/// Whether `e` can't be true or false: a number, a string or arithmetic, or a
/// system with one of those.
fn is_no_statement(e: &Expr) -> bool {
  match e {
    Expr::List(items) => items.iter().any(is_no_statement),
    Expr::FunctionCall { name, args } => match name.as_str() {
      "And" | "Or" | "Not" => args.iter().any(is_no_statement),
      _ => {
        matches!(
          name.as_str(),
          "Plus" | "Times" | "Power" | "Rational" | "Cycles" | "Graph"
        ) || crate::functions::predicate_ast::is_numeric_function(name)
          || !crate::evaluator::functions::is_builtin_symbol(name)
      }
    },
    Expr::BinaryOp { op, left, right } => match op {
      BinaryOperator::And | BinaryOperator::Or => {
        is_no_statement(left) || is_no_statement(right)
      }
      _ => true,
    },
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(..)
    | Expr::String(_)
    | Expr::Constant(_) => true,
    _ => false,
  }
}

/// Whether `e` says how many vertices to take: a count, a list of one or of
/// two bounds, `Infinity` or `All`.
fn is_size_specification(e: &Expr) -> bool {
  let bound = |e: &Expr| {
    matches!(e, Expr::Integer(0..))
      || crate::functions::calculus_ast::is_infinity(e)
      || matches!(e, Expr::Identifier(s) if s == "All")
  };
  match e {
    Expr::List(items) => {
      matches!(items.len(), 1 | 2) && items.iter().all(bound)
    }
    other => bound(other),
  }
}

/// The number of levels at which `e` is a rectangular array.
fn array_rank(e: &Expr) -> usize {
  let mut rank = 0;
  let mut level = vec![e];
  while let Some(Expr::List(first)) = level.first() {
    let length = first.len();
    if !level
      .iter()
      .all(|l| matches!(l, Expr::List(items) if items.len() == length))
    {
      break;
    }
    rank += 1;
    level = level
      .iter()
      .flat_map(|l| match l {
        Expr::List(items) => items.iter().collect::<Vec<_>>(),
        _ => Vec::new(),
      })
      .collect();
  }
  rank
}

/// Whether `spec` is no sequence specification of the string functions: a
/// symbol, a number that is no integer, or a list with one of those.
fn string_part_expected(spec: &Expr) -> bool {
  let wrong = |e: &Expr| match e {
    Expr::Identifier(s) => !matches!(s.as_str(), "All" | "None"),
    Expr::Real(_) | Expr::Constant(_) => true,
    Expr::FunctionCall { name, .. } => {
      !matches!(name.as_str(), "UpTo" | "Span" | "Key")
    }
    Expr::BinaryOp { .. } => true,
    _ => false,
  };
  match spec {
    Expr::List(items) => {
      !items.is_empty()
        && items.iter().all(|i| {
          !matches!(i, Expr::List(_) | Expr::FunctionCall { .. }) || wrong(i)
        })
        && items.iter().any(wrong)
    }
    one => wrong(one),
  }
}

/// A list of sequence specifications with something in it that is none.
fn string_parts_mixed(spec: &Expr) -> bool {
  fn wrong(e: &Expr) -> bool {
    match e {
      Expr::List(parts) => parts
        .iter()
        .any(|p| !matches!(p, Expr::List(_)) && wrong(p)),
      Expr::FunctionCall { name, .. } => name != "UpTo" && name != "Span",
      other => string_part_expected(other),
    }
  }
  matches!(spec, Expr::List(items) if items.iter().any(wrong))
}

/// A nonnegative real number.
fn is_nonnegative(e: &Expr) -> bool {
  crate::functions::predicate_ast::is_numeric_q(e)
    && try_eval_to_f64(e).is_some_and(|v| v >= 0.0)
}

/// Something `BooleanFunction` and its relatives take as a variable.
fn is_boolean_variable(e: &Expr) -> bool {
  match e {
    Expr::Identifier(s) => s != "True" && s != "False",
    Expr::FunctionCall { name, .. } => {
      !matches!(name.as_str(), "And" | "Or" | "Not" | "Xor" | "Implies")
    }
    Expr::Integer(_) => true,
    _ => false,
  }
}

/// A number, or a vector of numbers, next to a point of the same kind with
/// symbols in it: there is no numeric distance between the two.
fn no_numeric_distance(point: &Expr, target: &Expr) -> bool {
  let numeric = crate::functions::predicate_ast::is_numeric_q;
  let symbolic = |e: &Expr| {
    matches!(e, Expr::Identifier(s) if s != "True" && s != "False")
      && !numeric(e)
  };
  match (point, target) {
    (Expr::List(p), Expr::List(t)) => {
      p.len() == t.len()
        && p.iter().chain(t.iter()).any(symbolic)
        && p.iter().chain(t.iter()).all(|e| symbolic(e) || numeric(e))
        && !crate::evaluator::expr_equal(point, target)
    }
    (p, t) if numeric(p) => symbolic(t) || matches!(t, Expr::String(_)),
    (p, t) if numeric(t) => {
      symbolic(p)
        || matches!(p, Expr::String(_))
        || matches!(p, Expr::FunctionCall { name, .. } if name != "NumericArray")
    }
    (p, t) => symbolic(p) && symbolic(t) && !crate::evaluator::expr_equal(p, t),
  }
}

/// The depth of nested lists along their first elements.
fn list_depth(e: &Expr) -> i128 {
  match e {
    Expr::List(items) => 1 + items.first().map_or(0, list_depth),
    _ => 0,
  }
}

/// Whether a point `{r, t_1, …, t_n}` has a number out of its range.
fn is_beyond_polar_range(point: &Expr) -> bool {
  use std::f64::consts::PI;
  let Expr::List(coordinates) = point else {
    return false;
  };
  let last = coordinates.len().saturating_sub(1);
  last > 0
    && coordinates.iter().enumerate().any(|(k, e)| {
      crate::functions::math_ast::try_eval_to_f64(e).is_some_and(|x| match k {
        0 => x < 0.0,
        _ if k == last => x <= -PI || x > PI,
        _ => !(0.0..=PI).contains(&x),
      })
    })
}
