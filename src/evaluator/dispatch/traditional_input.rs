//! Reading TraditionalForm boxes: the inverse of the TraditionalForm
//! typesetter in `complex_and_special`. The notation is rewritten as the
//! StandardForm boxes of the same expression, which the ordinary box reader
//! (`string_ast::boxes_to_input`) then turns into input.

use super::complex_and_special::{
  TF_FUNCTION_NAMES, TF_INDEXED_FUNCTIONS, TF_SYMBOL_GLYPHS, TF_TEXT_GLYPHS,
  tf_indexed_special, tf_is_symbol_token, tf_is_trig,
};
use super::*;

/// The items of a `RowBox[{…}]`.
fn row_items(boxes: &Expr) -> Option<&[Expr]> {
  match boxes {
    Expr::FunctionCall { name, args } if name == "RowBox" => match &args[..] {
      [Expr::List(items)] => Some(items),
      _ => None,
    },
    _ => None,
  }
}

/// The arguments of the box `boxes` when its head is `head`.
fn box_args<'a>(boxes: &'a Expr, head: &str) -> Option<&'a [Expr]> {
  match boxes {
    Expr::FunctionCall { name, args } if name == head => Some(args),
    _ => None,
  }
}

fn is_token(boxes: &Expr, token: &str) -> bool {
  matches!(boxes, Expr::String(s) if s == token)
}

/// Is this item only a gap between its neighbors?
fn is_space(boxes: &Expr) -> bool {
  matches!(boxes, Expr::String(s) if s.chars().all(char::is_whitespace))
}

fn is_differential_sign(boxes: &Expr) -> bool {
  is_token(boxes, "\u{2146}") || is_token(boxes, "\u{F74C}")
}

fn row(mut items: Vec<Expr>) -> Expr {
  if items.len() == 1 {
    items.remove(0)
  } else {
    call1("RowBox", Expr::List(items.into()))
  }
}

/// `args` separated by commas, as one box.
fn comma_row(args: Vec<Expr>) -> Expr {
  let mut items = Vec::with_capacity(args.len() * 2);
  for arg in args {
    if !items.is_empty() {
      items.push(str_expr(","));
    }
    items.push(arg);
  }
  row(items)
}

fn braces(args: Vec<Expr>) -> Expr {
  let mut items = vec![str_expr("{")];
  if !args.is_empty() {
    items.push(comma_row(args));
  }
  items.push(str_expr("}"));
  row(items)
}

/// The StandardForm boxes of `head[args]`.
fn apply(head: Expr, args: Vec<Expr>) -> Expr {
  let mut items = vec![head, str_expr("[")];
  if !args.is_empty() {
    items.push(comma_row(args));
  }
  items.push(str_expr("]"));
  row(items)
}

fn apply_named(head: &str, args: Vec<Expr>) -> Expr {
  apply(str_expr(head), args)
}

/// `items` split at their top-level `separator` tokens; a single nested row
/// is looked through.
fn split_row<'a>(items: &'a [Expr], separator: &str) -> Vec<&'a [Expr]> {
  if let [only] = items
    && let Some(inner) = row_items(only)
    && inner.iter().any(|item| is_token(item, separator))
  {
    return split_row(inner, separator);
  }
  if items.is_empty() {
    return Vec::new();
  }
  let mut depth = 0i32;
  items
    .split(|item| {
      if let Expr::String(s) = item {
        match s.as_str() {
          "(" | "[" | "{" => depth += 1,
          ")" | "]" | "}" => depth -= 1,
          s => return depth == 0 && s == separator,
        }
      }
      false
    })
    .collect()
}

/// The contents of a parenthesized row `( … )`.
fn parenthesized(boxes: &Expr) -> Option<&[Expr]> {
  match row_items(boxes)? {
    [open, inner @ .., close]
      if is_token(open, "(") && is_token(close, ")") =>
    {
      Some(inner)
    }
    _ => None,
  }
}

/// The boxes of `boxes` without parentheses that only group it.
fn ungrouped(boxes: &Expr) -> Expr {
  match parenthesized(boxes) {
    Some(inner) => row_to_standard(inner),
    None => traditional_boxes_to_standard(boxes),
  }
}

/// The function a display name stands for: `sin` is `Sin`.
fn function_of_display_name(display: &str) -> Option<&'static str> {
  let function = TF_FUNCTION_NAMES
    .iter()
    .find(|(_, name)| *name == display)
    .map(|(function, _)| *function)?;
  Some(match function {
    "Ln" => "Log",
    "Gcd" => "GCD",
    "Lcm" => "LCM",
    other => other,
  })
}

/// The symbol a token names where it is applied to arguments. A letter
/// that is a constant on its own is a function there: `π(x)` is
/// `PrimePi[x]` and `γ(t)` a function `γ`, but `ⅇ(x)` is `E[x]`.
fn function_name(token: &str) -> String {
  if let Some(function) = function_of_display_name(token) {
    return function.to_string();
  }
  match constant_of_glyph(token) {
    Some(symbol @ ("E" | "I")) => symbol.to_string(),
    _ => token.to_string(),
  }
}

/// The constant a glyph stands for. The letters γ and ϕ are ordinary
/// variables: `EulerGamma` and `GoldenRatio` are only written with them.
fn constant_of_glyph(token: &str) -> Option<&'static str> {
  let glyph = TF_TEXT_GLYPHS
    .iter()
    .find(|(_, text)| *text == token)
    .map_or(token, |(glyph, _)| glyph);
  TF_SYMBOL_GLYPHS
    .iter()
    .find(|(_, g)| *g == glyph)
    .map(|(symbol, _)| *symbol)
    .filter(|symbol| !matches!(*symbol, "EulerGamma" | "GoldenRatio"))
}

/// The derivative orders a superscript on a function stands for: primes,
/// or a parenthesized list (`f⁽¹˒⁰⁾`).
fn derivative_orders(script: &Expr) -> Option<Vec<Expr>> {
  if let Expr::String(s) = script {
    let mut primes = 0;
    for c in s.chars() {
      primes += match c {
        '\u{2032}' | '\'' => 1,
        '\u{2033}' => 2,
        '\u{2034}' => 3,
        _ => return None,
      };
    }
    return (primes > 0).then(|| vec![str_expr(&primes.to_string())]);
  }
  let orders = split_row(parenthesized(script)?, ",");
  (!orders.is_empty())
    .then(|| orders.into_iter().map(row_to_standard).collect())
}

/// The function an indexed letter stands for, `Jₙ(x)` being
/// `BesselJ[n, x]`, applied to all its arguments. `None` when `letter` with
/// these scripts is no such function.
fn indexed_special_call(
  letter: &str,
  sub: &Expr,
  sup: Option<&Expr>,
  vars: &[Expr],
) -> Option<Expr> {
  // Several superscript indices are set in parentheses: `Pₙ⁽ᵃ˒ᵇ⁾(x)`.
  let indices: Vec<Expr> = match sup {
    None => Vec::new(),
    Some(sup) => match parenthesized(sup).map(|inner| split_row(inner, ",")) {
      Some(many) if many.len() > 1 => {
        many.into_iter().map(row_to_standard).collect()
      }
      _ => vec![traditional_boxes_to_standard(sup)],
    },
  };
  TF_INDEXED_FUNCTIONS.iter().find_map(|name| {
    // The superscript of a Hankel function is part of its name.
    let named = |fixed: Option<&str>| match (fixed, sup) {
      (Some(fixed), Some(sup)) => is_token(sup, fixed),
      (Some(_), None) => false,
      (None, _) => true,
    };
    let with_indices = 1 + indices.len() + vars.len();
    [1 + vars.len(), with_indices]
      .into_iter()
      .find_map(|arity| {
        let (l, fixed, n_vars) = tf_indexed_special(name, arity)?;
        let expected = if fixed.is_some() {
          1 + vars.len()
        } else {
          with_indices
        };
        if l != letter
          || !named(fixed)
          || n_vars != vars.len()
          || arity != expected
        {
          return None;
        }
        let mut args = vec![traditional_boxes_to_standard(sub)];
        if fixed.is_none() {
          args.extend(indices.iter().cloned());
        }
        args.extend(vars.iter().cloned());
        Some(apply_named(name, args))
      })
  })
}

/// `ₚFₙ(a₁, …; b₁, …; z)`: the head row of a hypergeometric function and
/// the row in its parentheses.
fn hypergeometric_call(head: &Expr, args: &[Expr]) -> Option<Expr> {
  let [p, f] = row_items(head)? else {
    return None;
  };
  let [empty, Expr::String(p)] = box_args(p, "SubscriptBox")? else {
    return None;
  };
  let [Expr::String(letter), Expr::String(q)] = box_args(f, "SubscriptBox")?
  else {
    return None;
  };
  let regularized = match letter.as_str() {
    "F" => "",
    "F\u{0303}" => "Regularized",
    _ => return None,
  };
  if !is_space(empty) {
    return None;
  }
  let groups = split_row(args, ";");
  let [upper, lower, z] = groups[..] else {
    return None;
  };
  let list = |items: &[Expr]| -> Vec<Expr> {
    split_row(items, ",")
      .into_iter()
      .map(row_to_standard)
      .collect()
  };
  let (upper, lower, z) = (list(upper), list(lower), row_to_standard(z));
  if upper.len().to_string() != **p || lower.len().to_string() != **q {
    return None;
  }
  Some(match (upper.len(), lower.len()) {
    (0..=2, 1) => {
      let name = format!("Hypergeometric{p}F{q}{regularized}");
      let args = upper.into_iter().chain(lower).chain([z]).collect();
      apply_named(&name, args)
    }
    _ => apply_named(
      &format!("HypergeometricPFQ{regularized}"),
      vec![braces(upper), braces(lower), z],
    ),
  })
}

/// The call that `head` followed by parentheses around `args` stands for,
/// or `None` when the two are only juxtaposed, as in `2 (a + b)`.
fn application(head: &Expr, args: &[Expr]) -> Option<Expr> {
  let vars = || -> Vec<Expr> {
    split_row(args, ",")
      .into_iter()
      .map(row_to_standard)
      .collect()
  };
  let symbol = |boxes: &Expr| match boxes {
    Expr::String(s)
      if tf_is_symbol_token(s) || constant_of_glyph(s) == Some("E") =>
    {
      Some(s.clone())
    }
    _ => None,
  };
  if let Some(token) = symbol(head) {
    return Some(apply_named(&function_name(&token), vars()));
  }
  let Expr::FunctionCall { name, args: parts } = head else {
    return None;
  };
  match (name.as_str(), &parts[..]) {
    ("SuperscriptBox", [base, script]) => {
      if let Some(orders) = derivative_orders(script) {
        let base = match symbol(base) {
          Some(token) => str_expr(&function_name(&token)),
          None => ungrouped(base),
        };
        return Some(apply(
          apply(apply_named("Derivative", orders), vec![base]),
          vars(),
        ));
      }
      let base = symbol(base)?;
      let exponent = traditional_boxes_to_standard(script);
      let Some(function) = function_of_display_name(&base) else {
        return Some(apply(
          call("SuperscriptBox", vec![str_expr(&base), exponent]),
          vars(),
        ));
      };
      // `tan⁻¹(x)` is the inverse function, `sin²(x)` the power of a value.
      let inverse = is_token(script, "-1")
        || matches!(row_items(script), Some([minus, one])
          if is_token(minus, "-") && is_token(one, "1"));
      if inverse && tf_is_trig(function) {
        return Some(apply_named(&format!("Arc{function}"), vars()));
      }
      Some(call(
        "SuperscriptBox",
        vec![apply_named(function, vars()), exponent],
      ))
    }
    ("SubscriptBox", [base, sub]) => {
      let base = symbol(base)?;
      let vars = vars();
      if base == "log" {
        let mut args = vec![traditional_boxes_to_standard(sub)];
        args.extend(vars);
        return Some(apply_named("Log", args));
      }
      Some(
        indexed_special_call(&base, sub, None, &vars).unwrap_or_else(|| {
          apply(
            call(
              "SubscriptBox",
              vec![str_expr(&base), traditional_boxes_to_standard(sub)],
            ),
            vars,
          )
        }),
      )
    }
    ("SubsuperscriptBox", [base, sub, sup]) => {
      let base = symbol(base)?;
      let vars = vars();
      Some(
        indexed_special_call(&base, sub, Some(sup), &vars).unwrap_or_else(
          || {
            apply(
              call(
                "SubsuperscriptBox",
                vec![
                  str_expr(&base),
                  traditional_boxes_to_standard(sub),
                  traditional_boxes_to_standard(sup),
                ],
              ),
              vars,
            )
          },
        ),
      )
    }
    ("TagBox" | "StyleBox", [inner, ..]) if symbol(inner).is_some() => {
      Some(apply(traditional_boxes_to_standard(head), vars()))
    }
    // `f(x)(y)` applies the value of `f` at `x`.
    ("RowBox", _) => hypergeometric_call(head, args).or_else(|| {
      let items = row_items(head)?;
      let [function, open, inner @ .., close] = items else {
        return None;
      };
      if !is_token(open, "(") || !is_token(close, ")") {
        return None;
      }
      Some(apply(application(function, inner)?, vars()))
    }),
    _ => None,
  }
}

/// Reads a derivative in Leibniz notation, `∂²f/(∂x ∂y)`: the numerator's
/// operand (`None` where the operator stands in front of it) and the
/// differentiation variables, with the head the differential sign names.
fn leibniz_derivative(
  num: &Expr,
  den: &Expr,
) -> Option<(&'static str, Option<Expr>, Vec<Expr>)> {
  let head_of = |sign: &Expr| {
    if is_token(sign, "\u{2202}") {
      Some("D")
    } else if is_differential_sign(sign) {
      Some("Dt")
    } else {
      None
    }
  };
  let head_of_power = |sign: &Expr| match box_args(sign, "SuperscriptBox") {
    Some([sign, _]) => head_of(sign),
    _ => head_of(sign),
  };
  let (head, operand) = match row_items(num) {
    Some([sign, operand @ ..]) if !operand.is_empty() => {
      let operand = match operand {
        [only] => ungrouped(only),
        many => row_to_standard(many),
      };
      (head_of_power(sign)?, Some(operand))
    }
    _ => (head_of_power(num)?, None),
  };
  let den = row_items(den)?;
  let groups: Vec<&[Expr]> = if head_of(den.first()?).is_some() {
    // `∂x ∂y` written as one flat row.
    let starts: Vec<usize> = (0..den.len())
      .filter(|&i| head_of(&den[i]).is_some())
      .collect();
    starts
      .iter()
      .enumerate()
      .map(|(k, &i)| &den[i..starts.get(k + 1).copied().unwrap_or(den.len())])
      .collect()
  } else {
    den
      .iter()
      .filter(|item| !is_space(item))
      .map(row_items)
      .collect::<Option<_>>()?
  };
  let mut specs = Vec::with_capacity(groups.len());
  for group in groups {
    let end = group.iter().rposition(|item| !is_space(item))? + 1;
    let [sign, var] = &group[..end] else {
      return None;
    };
    if head_of(sign) != Some(head) {
      return None;
    }
    specs.push(match box_args(var, "SuperscriptBox") {
      Some([var, order]) => braces(vec![
        traditional_boxes_to_standard(var),
        traditional_boxes_to_standard(order),
      ]),
      // wolframscript reads `∂f/∂x` as `D[f, {x}]`.
      _ if head == "D" => braces(vec![traditional_boxes_to_standard(var)]),
      _ => traditional_boxes_to_standard(var),
    });
  }
  Some((head, operand, specs))
}

fn derivative_call(head: &str, operand: Expr, specs: Vec<Expr>) -> Expr {
  let mut args = vec![operand];
  args.extend(specs);
  apply_named(head, args)
}

/// `lim_{x→a}` applied to `body`; `under` is the box below the sign.
fn limit_call(under: &Expr, body: &[Expr]) -> Option<Expr> {
  let [var, arrow, point @ ..] = row_items(under)? else {
    return None;
  };
  if !(is_token(arrow, "\u{2192}")
    || is_token(arrow, "\u{F522}")
    || is_token(arrow, "->"))
  {
    return None;
  }
  // `x → 0⁺` approaches the point from above, `x → 0⁻` from below.
  let (point, direction) = match point {
    [] => return None,
    [only] => match box_args(only, "SuperscriptBox") {
      Some([p, side]) if is_token(side, "+") => {
        (traditional_boxes_to_standard(p), Some("\"FromAbove\""))
      }
      Some([p, side]) if is_token(side, "-") => {
        (traditional_boxes_to_standard(p), Some("\"FromBelow\""))
      }
      _ => (traditional_boxes_to_standard(only), None),
    },
    many => (row_to_standard(many), None),
  };
  let body = match body {
    [only] => ungrouped(only),
    many => row_to_standard(many),
  };
  let mut args = vec![
    body,
    row(vec![
      traditional_boxes_to_standard(var),
      str_expr("->"),
      point,
    ]),
  ];
  if let Some(direction) = direction {
    args.push(row(vec![
      str_expr("Direction"),
      str_expr("->"),
      str_expr(direction),
    ]));
  }
  Some(apply_named("Limit", args))
}

/// The index of the parenthesis closing the one at `open`.
fn closing_paren(items: &[Expr], open: usize) -> Option<usize> {
  let mut depth = 0usize;
  for (i, item) in items.iter().enumerate().skip(open) {
    if is_token(item, "(") {
      depth += 1;
    } else if is_token(item, ")") {
      depth -= 1;
      if depth == 0 {
        return Some(i);
      }
    }
  }
  None
}

/// A row that is one notation as a whole: `|x|`, `a mod b`, `x → y`, `ⅆx`.
fn whole_row_to_standard(items: &[Expr]) -> Option<Expr> {
  if let [sign, operand] = items
    && let Some([sign, tag, ..]) = box_args(sign, "TagBox")
    && is_differential_sign(sign)
    && matches!(tag, Expr::Identifier(t) if t == "Dt")
  {
    return Some(apply_named(
      "Dt",
      vec![traditional_boxes_to_standard(operand)],
    ));
  }
  let [a, op, b] = items else {
    return None;
  };
  if is_token(op, "mod") {
    // Parentheses around an operand only grouped it.
    return Some(apply_named("Mod", vec![ungrouped(a), ungrouped(b)]));
  }
  if is_token(op, "\u{2192}") {
    return Some(row(vec![
      traditional_boxes_to_standard(a),
      str_expr("->"),
      traditional_boxes_to_standard(b),
    ]));
  }
  if is_token(a, "|") && is_token(b, "|") {
    // Bars around a grid are the determinant of the matrix.
    let head = if box_args(op, "GridBox").is_some() {
      "Det"
    } else {
      "Abs"
    };
    return Some(apply_named(head, vec![traditional_boxes_to_standard(op)]));
  }
  if is_token(a, "\u{2016}") && is_token(b, "\u{2016}") {
    return Some(apply_named("Norm", vec![traditional_boxes_to_standard(op)]));
  }
  None
}

/// The StandardForm box of a row of TraditionalForm boxes.
fn row_to_standard(items: &[Expr]) -> Expr {
  if let [only] = items {
    return traditional_boxes_to_standard(only);
  }
  if let Some(whole) = whole_row_to_standard(items) {
    return whole;
  }
  let has_integral = items.iter().any(|item| {
    is_token(item, "\u{222B}")
      || box_args(item, "SubsuperscriptBox")
        .and_then(<[Expr]>::first)
        .is_some_and(|sign| is_token(sign, "\u{222B}"))
  });
  let mut out: Vec<Expr> = Vec::with_capacity(items.len());
  // The item just read, while it can still be applied to arguments: a call
  // built from the row itself (`f(x)` of `f(x)(y)`) is already converted.
  let mut previous: Option<(&Expr, bool)> = None;
  let mut i = 0;
  while i < items.len() {
    let item = &items[i];
    if is_token(item, "(")
      && let Some((head, is_call)) = previous
      && let Some(close) = closing_paren(items, i)
      && let args = &items[i + 1..close]
      && let Some(applied) = if is_call {
        let args = split_row(args, ",").into_iter().map(row_to_standard);
        out.last().map(|f| apply(f.clone(), args.collect()))
      } else {
        application(head, args)
      }
    {
      out.pop();
      out.push(applied);
      previous = Some((head, true));
      i = close + 1;
      continue;
    }
    // The body of a limit extends over the product that follows.
    if let Some([sign, under]) = box_args(item, "UnderscriptBox")
      && is_token(sign, "lim")
      && let Some(start) = (i + 1..items.len()).find(|&k| !is_space(&items[k]))
    {
      let end = (start + 1..items.len())
        .find(|&k| {
          matches!(&items[k], Expr::String(s)
            if matches!(s.as_str(), "+" | "-" | "=" | "," | ";" | ")"))
        })
        .unwrap_or(items.len());
      if let Some(limit) = limit_call(under, &items[start..end]) {
        out.push(limit);
        previous = None;
        i = end;
        continue;
      }
    }
    // The flat `… ⅆ x` closing an integral is one item to the reader.
    if has_integral
      && is_differential_sign(item)
      && let Some(var) = items.get(i + 1)
    {
      out.push(row(vec![item.clone(), traditional_boxes_to_standard(var)]));
      previous = None;
      i += 2;
      continue;
    }
    // TraditionalForm writes an equation with a bare `=`, and reads that
    // token back as `==` (a `Set` would assign instead of typeset).
    out.push(if is_token(item, "=") {
      str_expr("==")
    } else {
      traditional_boxes_to_standard(item)
    });
    previous = Some((item, false));
    i += 1;
  }
  row(out)
}

/// Read TraditionalForm boxes back into the StandardForm boxes of the same
/// expression — what wolframscript does with `ToExpression[boxes,
/// TraditionalForm]` and with a `FormBox[…, TraditionalForm]` escape: a
/// function applied in round brackets, `RowBox[{"f", "(", "t", ")"}]`, is the
/// call `f[t]`, a display name is its function (`sin(x)` is `Sin[x]`) and a
/// constant's glyph is the constant (`π` is `Pi`).
pub fn traditional_boxes_to_standard(boxes: &Expr) -> Expr {
  let (name, args) = match boxes {
    Expr::String(s) => {
      return constant_of_glyph(s).map_or_else(|| boxes.clone(), str_expr);
    }
    Expr::List(items) => {
      return Expr::List(
        items.iter().map(traditional_boxes_to_standard).collect(),
      );
    }
    Expr::FunctionCall { name, args } => (name.as_str(), &args[..]),
    _ => return boxes.clone(),
  };
  match (name, args) {
    ("RowBox", [Expr::List(items)]) if !items.is_empty() => {
      return row_to_standard(items);
    }
    ("FormBox", [inner, Expr::Identifier(form)]) => match form.as_str() {
      "TraditionalForm" => return traditional_boxes_to_standard(inner),
      "StandardForm" => return inner.clone(),
      _ => {}
    },
    // `TemplateBox[{m, n}, "Mod"]` reads as the row `m mod n`.
    ("TemplateBox", [_, Expr::String(t), ..]) if t == "Mod" => {
      if let Some(mod_row) =
        crate::functions::graphics::script_template_box(boxes)
      {
        return traditional_boxes_to_standard(&mod_row);
      }
    }
    ("FractionBox", [num, den, ..]) => {
      if let Some((head, Some(operand), specs)) = leibniz_derivative(num, den) {
        return derivative_call(head, operand, specs);
      }
    }
    // The operator form `∂/∂x (1/x)`, tagged with its head.
    ("TagBox", [inner, Expr::Identifier(tag)]) if tag == "D" || tag == "Dt" => {
      if let Some([operator, operand @ ..]) = row_items(inner)
        && let Some([num, den, ..]) = box_args(operator, "FractionBox")
        && let Some((head, None, specs)) = leibniz_derivative(num, den)
        && let Some(start) = operand.iter().position(|item| !is_space(item))
      {
        let operand = match &operand[start..] {
          [only] => ungrouped(only),
          many => row_to_standard(many),
        };
        return derivative_call(head, operand, specs);
      }
    }
    // The p-norm `‖x‖ₚ`.
    ("SubscriptBox", [bars, p])
      if let Some([open, x, close]) = row_items(bars)
        && is_token(open, "\u{2016}")
        && is_token(close, "\u{2016}") =>
    {
      return apply_named(
        "Norm",
        vec![
          traditional_boxes_to_standard(x),
          traditional_boxes_to_standard(p),
        ],
      );
    }
    // `Sₙ⁽ᵐ⁾`, the Stirling numbers of the first and second kind.
    ("SubsuperscriptBox", [Expr::String(letter), n, m])
      if (letter == "S" || letter == "\u{F782}")
        && parenthesized(m).is_some() =>
    {
      let name = if letter == "S" {
        "StirlingS1"
      } else {
        "StirlingS2"
      };
      return apply_named(
        name,
        vec![traditional_boxes_to_standard(n), ungrouped(m)],
      );
    }
    // `f′` on its own is the derivative function.
    ("SuperscriptBox", [base, script @ Expr::String(_)]) => {
      if let Some(orders) = derivative_orders(script) {
        return apply(apply_named("Derivative", orders), vec![ungrouped(base)]);
      }
    }
    // The iterator below a sum keeps its `=`: `∑_{k=1}` starts at 1.
    ("UnderoverscriptBox" | "UnderscriptBox", [sign, under, over @ ..])
      if (is_token(sign, "\u{2211}") || is_token(sign, "\u{220F}"))
        && let Some([var, eq, start @ ..]) = row_items(under)
        && is_token(eq, "=")
        && !start.is_empty() =>
    {
      let mut parts = vec![
        sign.clone(),
        row(vec![
          traditional_boxes_to_standard(var),
          eq.clone(),
          row_to_standard(start),
        ]),
      ];
      parts.extend(over.iter().map(traditional_boxes_to_standard));
      return call(name, parts);
    }
    _ => {}
  }
  call(
    name,
    args.iter().map(traditional_boxes_to_standard).collect(),
  )
}
