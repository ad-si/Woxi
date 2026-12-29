//! Plots of a function of three variables over a box:
//!
//! - `DensityPlot3D[f, {x, …}, {y, …}, {z, …}]` — a `Raster3D` of the
//!   sampled values, colored by a `ColorFunction` that hides the values
//!   below the midpoint of its scale, as in Wolfram.
//! - `SliceDensityPlot3D[f, surf, …]` — `f` colored continuously on the
//!   slice surfaces `surf`.
//! - `SliceContourPlot3D[f, surf, …]` — `f`'s contour bands on them.
//!
//! `ListDensityPlot3D`, `ListSliceDensityPlot3D` and `ListSliceContourPlot3D`
//! draw a 3D array of samples the same ways, interpolating it linearly
//! between its grid points.
//!
//! All of them return symbolic `Graphics3D` (so `Part`, `Cases` and `Show`
//! see the primitives), which the ordinary `Graphics3D` renderer draws.

use std::collections::HashMap;

use crate::InterpreterError;
use crate::evaluator::evaluate_expr_to_expr;
use crate::functions::field_plot::{
  ContourSpec, apply_named_color_function, color_function_scheme_name,
  resolve_contour_levels,
};
use crate::functions::math_ast::try_eval_to_f64;
use crate::functions::plot3d::{
  EdgeCrossings, Point3D, evaluate_scalar_3d, march_cube,
  parse_iterator_generic, reset_scalar_3d_cache,
};
use crate::syntax::{ComparisonOp, Expr};

fn call(name: &str, args: Vec<Expr>) -> Expr {
  Expr::FunctionCall {
    name: name.to_string(),
    args: args.into(),
  }
}

fn rule(key: &str, value: Expr) -> Expr {
  Expr::Rule {
    pattern: Box::new(Expr::Identifier(key.to_string())),
    replacement: Box::new(value),
  }
}

fn reals(values: &[f64]) -> Expr {
  Expr::List(values.iter().map(|&v| Expr::Real(v)).collect())
}

fn rgb((r, g, b): (u8, u8, u8)) -> Expr {
  call(
    "RGBColor",
    vec![
      Expr::Real(r as f64 / 255.0),
      Expr::Real(g as f64 / 255.0),
      Expr::Real(b as f64 / 255.0),
    ],
  )
}

/// The box `{x, x0, x1} × {y, y0, y1} × {z, z0, z1}` and its variables.
struct Volume {
  vars: [String; 3],
  lo: [f64; 3],
  hi: [f64; 3],
  /// The `RegionFunction` (called with `x, y, z, f`) that the plotted
  /// values must satisfy.
  region: Option<Expr>,
}

/// A 3D array of samples spanning a `Volume`: `values[(k * ny + j) * nx +
/// i]` is `array[[k + 1, j + 1, i + 1]]`, at the `i`-th x, `j`-th y and
/// `k`-th z grid coordinate (the layout of Wolfram's list plots and of
/// `Raster3D`). Entries that are not numbers are `NaN`.
struct Grid {
  /// The number of samples along x, y and z.
  dims: [usize; 3],
  values: Vec<f64>,
}

impl Grid {
  /// A rectangular array of depth 3 with at least two samples along each
  /// axis, or `None`.
  fn parse(data: &Expr) -> Option<Grid> {
    let Expr::List(planes) = data else {
      return None;
    };
    let mut values = Vec::new();
    let mut dims = [0usize, 0, planes.len()];
    for (k, plane) in planes.iter().enumerate() {
      let Expr::List(rows) = plane else {
        return None;
      };
      for (j, row) in rows.iter().enumerate() {
        let Expr::List(items) = row else {
          return None;
        };
        if k == 0 && j == 0 {
          dims[0] = items.len();
        } else if items.len() != dims[0] {
          return None;
        }
        values.extend(
          items
            .iter()
            .map(|v| try_eval_to_f64(v).filter(|v| v.is_finite()))
            .map(|v| v.unwrap_or(f64::NAN)),
        );
      }
      if k == 0 {
        dims[1] = rows.len();
      } else if rows.len() != dims[1] {
        return None;
      }
    }
    dims
      .iter()
      .all(|&n| n >= 2)
      .then_some(Grid { dims, values })
  }

  fn at(&self, i: usize, j: usize, k: usize) -> f64 {
    self.values[(k * self.dims[1] + j) * self.dims[0] + i]
  }

  /// The trilinear interpolation of the samples at the point `p` of `vol`,
  /// when the samples around it are all numbers.
  fn interpolate(&self, vol: &Volume, p: [f64; 3]) -> Option<f64> {
    let mut base = [0usize; 3];
    let mut frac = [0.0; 3];
    for d in 0..3 {
      let last = (self.dims[d] - 1) as f64;
      let u =
        ((p[d] - vol.lo[d]) / (vol.hi[d] - vol.lo[d]) * last).clamp(0.0, last);
      let b = (u.floor() as usize).min(self.dims[d] - 2);
      base[d] = b;
      frac[d] = u - b as f64;
    }
    let mut value = 0.0;
    for corner in 0..8 {
      let offset = [corner & 1, (corner >> 1) & 1, (corner >> 2) & 1];
      let weight: f64 = (0..3)
        .map(|d| {
          if offset[d] == 1 {
            frac[d]
          } else {
            1.0 - frac[d]
          }
        })
        .product();
      if weight == 0.0 {
        continue;
      }
      value += weight
        * self.at(
          base[0] + offset[0],
          base[1] + offset[1],
          base[2] + offset[2],
        );
    }
    value.is_finite().then_some(value)
  }
}

/// What a volume plot draws: a function of the box's variables, or a 3D
/// array of samples spanning the box.
enum Source<'a> {
  Function(&'a Expr),
  Data(&'a Grid),
}

impl Volume {
  fn parse(iterators: &[Expr], head: &str) -> Result<Volume, InterpreterError> {
    let mut vars: [String; 3] = Default::default();
    let mut lo = [0.0; 3];
    let mut hi = [0.0; 3];
    for (k, label) in ["first", "second", "third"].iter().enumerate() {
      let (v, a, b) = parse_iterator_generic(&iterators[k], head, label)?;
      // Like the other plotting functions, a range given from high to low
      // (`{z, 3, -3}`) spans the same box as `{z, -3, 3}`; only an empty
      // range is rejected.
      let (a, b) = match a.partial_cmp(&b) {
        Some(std::cmp::Ordering::Less) => (a, b),
        Some(std::cmp::Ordering::Greater) => (b, a),
        _ => {
          return Err(InterpreterError::EvaluationError(format!(
            "{head}: the {label} iterator range must not be empty"
          )));
        }
      };
      vars[k] = v;
      lo[k] = a;
      hi[k] = b;
    }
    Ok(Volume {
      vars,
      lo,
      hi,
      region: None,
    })
  }

  /// The box of a list plot: `DataRange -> {{x0, x1}, {y0, y1}, {z0, z1}}`,
  /// or the samples' positions `1 … n` along each axis.
  fn of_data(grid: &Grid, data_range: Option<[(f64, f64); 3]>) -> Volume {
    let mut lo = [1.0; 3];
    let mut hi = grid.dims.map(|n| n as f64);
    if let Some(ranges) = data_range {
      for d in 0..3 {
        (lo[d], hi[d]) = ranges[d];
      }
    }
    Volume {
      vars: ["x", "y", "z"].map(String::from),
      lo,
      hi,
      region: None,
    }
  }

  fn var_names(&self) -> [&str; 3] {
    [&self.vars[0], &self.vars[1], &self.vars[2]]
  }

  /// What `source` plots at the point `p`: a finite number that the
  /// `RegionFunction` (if any) accepts there.
  fn value(&self, source: &Source, p: [f64; 3]) -> Option<f64> {
    let v = match source {
      Source::Function(body) => self.eval(body, p)?,
      Source::Data(grid) => grid.interpolate(self, p)?,
    };
    self.admits(p, v).then_some(v)
  }

  /// Whether the `RegionFunction` (if any) accepts the value `v` at `p`.
  fn admits(&self, p: [f64; 3], v: f64) -> bool {
    let Some(region) = &self.region else {
      return true;
    };
    crate::functions::field_plot::region_function_accepts(
      region,
      &[p[0], p[1], p[2], v],
    )
  }

  /// `body` at the point `p`, when it is a finite number.
  fn eval(&self, body: &Expr, p: [f64; 3]) -> Option<f64> {
    evaluate_scalar_3d(
      body,
      &self.vars[0],
      &self.vars[1],
      &self.vars[2],
      p[0],
      p[1],
      p[2],
    )
    .filter(|v| v.is_finite())
  }

  /// The `k`-th of `n` evenly spaced sample coordinates along `axis`.
  fn sample(&self, axis: usize, k: usize, n: usize) -> f64 {
    self.lo[axis] + (self.hi[axis] - self.lo[axis]) * k as f64 / (n - 1) as f64
  }

  fn plot_range(&self) -> Expr {
    Expr::List(
      (0..3)
        .map(|k| reals(&[self.lo[k], self.hi[k]]))
        .collect::<Vec<_>>()
        .into(),
    )
  }
}

/// How sampled values are turned into colors.
enum Colors {
  /// The default density gradient.
  Default,
  /// A named gradient (`"Rainbow"`, `ColorData["Rainbow"]`).
  Named(String),
  /// Any other function, applied to the (scaled) value.
  Function(Expr),
}

impl Colors {
  fn parse(spec: Option<&Expr>) -> Colors {
    match spec {
      None => Colors::Default,
      Some(Expr::Identifier(s)) if s == "Automatic" => Colors::Default,
      Some(e) => match color_function_scheme_name(e) {
        Some(name) => Colors::Named(name),
        None => Colors::Function(e.clone()),
      },
    }
  }

  /// The color directive for the value `t` (scaled to `[0, 1]`, or the
  /// raw value with `ColorFunctionScaling -> False`).
  fn at(&self, t: f64) -> Expr {
    match self {
      Colors::Default => {
        rgb(apply_named_color_function("WL14DefaultDensityGradient", t))
      }
      Colors::Named(name) => rgb(apply_named_color_function(name, t)),
      Colors::Function(f) => {
        let applied = Expr::CurriedCall {
          func: Box::new(f.clone()),
          args: vec![Expr::Real(t)],
        };
        evaluate_expr_to_expr(&applied)
          .unwrap_or_else(|_| call("GrayLevel", vec![Expr::Real(t)]))
      }
    }
  }

  /// The color directive for the value `t` given as an expression (an
  /// exact band position).
  fn at_expr(&self, t: Expr) -> Expr {
    match self {
      Colors::Function(f) => {
        let applied = Expr::CurriedCall {
          func: Box::new(f.clone()),
          args: vec![t.clone()],
        };
        evaluate_expr_to_expr(&applied)
          .unwrap_or_else(|_| call("GrayLevel", vec![t]))
      }
      _ => self.at(try_eval_to_f64(&t).unwrap_or(0.5)),
    }
  }

  /// The color function itself, as a legend shows it.
  fn as_expr(&self) -> Expr {
    match self {
      Colors::Default => Expr::String("WL14DefaultDensityGradient".into()),
      Colors::Named(name) => Expr::String(name.clone()),
      Colors::Function(f) => f.clone(),
    }
  }
}

/// The options shared by the three plots, with the ones that only steer
/// the sampling taken out; the rest are passed on to `Graphics3D`.
struct PlotOptions {
  plot_points: Option<usize>,
  colors: Colors,
  scaling: bool,
  opacity_function: Option<Expr>,
  opacity_scaling: bool,
  contours: ContourSpec,
  legend: bool,
  /// The `RegionFunction`, unless it is `None` or `True &`.
  region: Option<Expr>,
  graphics: Vec<Expr>,
}

impl PlotOptions {
  fn parse(options: &[Expr]) -> PlotOptions {
    let mut opts = PlotOptions {
      plot_points: None,
      colors: Colors::Default,
      scaling: true,
      opacity_function: None,
      opacity_scaling: true,
      contours: ContourSpec::Automatic,
      legend: false,
      region: None,
      graphics: Vec::new(),
    };
    let mut color_function = None;
    for opt in options {
      let (key, value) = match opt {
        Expr::Rule {
          pattern,
          replacement,
        }
        | Expr::RuleDelayed {
          pattern,
          replacement,
        } => match pattern.as_ref() {
          Expr::Identifier(k) => (k.as_str(), replacement.as_ref()),
          _ => continue,
        },
        _ => continue,
      };
      match key {
        "PlotPoints" => {
          let n = match &evaluate_expr_to_expr(value) {
            Ok(Expr::Integer(n)) => Some(*n),
            Ok(Expr::List(items)) => match items.first() {
              Some(Expr::Integer(n)) => Some(*n),
              _ => None,
            },
            _ => None,
          };
          if let Some(n) = n
            && n >= 2
          {
            opts.plot_points = Some(n.min(400) as usize);
          }
        }
        "ColorFunction" => color_function = Some(value.clone()),
        "ColorFunctionScaling" => {
          opts.scaling =
            crate::functions::plot::color_function_scaling_on(value);
        }
        "OpacityFunction" => {
          let function =
            evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
          opts.opacity_function = if matches!(&function, Expr::Identifier(name) if name == "Automatic")
          {
            None
          } else {
            Some(function)
          };
        }
        "OpacityFunctionScaling" => {
          opts.opacity_scaling =
            !matches!(value, Expr::Identifier(s) if s=="False");
        }
        "Contours" => match &evaluate_expr_to_expr(value) {
          Ok(Expr::Integer(n)) if *n > 0 => {
            opts.contours = ContourSpec::Count(*n as usize);
          }
          Ok(Expr::List(items))
            if let Some(spec) = ContourSpec::automatic_up_to(items) =>
          {
            opts.contours = spec;
          }
          Ok(Expr::List(items)) => {
            let levels: Vec<f64> = items
              .iter()
              .filter_map(try_eval_to_f64)
              .filter(|v| v.is_finite())
              .collect();
            if !levels.is_empty() {
              opts.contours = ContourSpec::Levels(levels);
            }
          }
          _ => {}
        },
        "PlotLegends" => {
          opts.legend = !matches!(value, Expr::Identifier(v) if v == "None");
        }
        "RegionFunction" => {
          let function =
            evaluate_expr_to_expr(value).unwrap_or_else(|_| value.clone());
          let everywhere = match &function {
            Expr::Identifier(name) => name == "None",
            Expr::Function { body } => {
              matches!(body.as_ref(), Expr::Identifier(t) if t == "True")
            }
            _ => false,
          };
          opts.region = (!everywhere).then_some(function);
        }
        // Sampling and styling controls with no counterpart in the
        // Graphics3D the plot returns.
        "PerformanceGoal" | "MaxRecursion" | "BoundaryStyle"
        | "ContourStyle" | "ContourShading" | "Mesh" | "MeshStyle"
        | "MeshFunctions" | "EvaluationMonitor" | "Exclusions"
        | "ExclusionsStyle" | "ClippingStyle" | "PlotTheme"
        | "WorkingPrecision" | "Method" | "PlotRange" | "DataRange"
        | "InterpolationOrder" => {}
        _ => opts.graphics.push(opt.clone()),
      }
    }
    opts.colors = Colors::parse(
      color_function
        .map(|e| evaluate_expr_to_expr(&e).unwrap_or(e))
        .as_ref(),
    );
    opts
  }

  /// The `Graphics3D` options: the user's, then the plot's defaults for
  /// any they do not set. A `padded` plot (`SliceDensityPlot3D`,
  /// `SliceContourPlot3D`) pads its explicit range by `Scaled[0.02]` on
  /// each side, as Wolfram's do; `DensityPlot3D` leaves it unpadded.
  fn graphics_options(&self, vol: &Volume, padded: bool) -> Vec<Expr> {
    let mut out = self.graphics.clone();
    let has = |k: &str| {
      out.iter().any(|o| {
        matches!(o, Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
          if matches!(pattern.as_ref(), Expr::Identifier(n) if n == k))
      })
    };
    let mut defaults = Vec::new();
    if !has("Axes") {
      defaults.push(rule("Axes", Expr::Identifier("True".into())));
    }
    if !has("BoxRatios") {
      defaults.push(rule(
        "BoxRatios",
        Expr::List(vec![Expr::Integer(1); 3].into()),
      ));
    }
    if !has("Lighting") {
      defaults.push(rule("Lighting", Expr::String("Neutral".into())));
    }
    if padded && !has("PlotRangePadding") {
      defaults.push(rule(
        "PlotRangePadding",
        call(
          "Scaled",
          vec![Expr::Real(
            crate::functions::plot3d::AUTOMATIC_RANGE_PADDING,
          )],
        ),
      ));
    }
    defaults.push(rule("PlotRange", vol.plot_range()));
    out.extend(defaults);
    out
  }
}

/// A piece of a slice surface: its corners and `f` at each of them.
struct Facet {
  points: Vec<[f64; 3]>,
  values: Vec<f64>,
}

/// The axis-aligned plane `axis == c`, as a grid of `n × n` samples.
fn plane_facets(
  vol: &Volume,
  source: &Source,
  axis: usize,
  c: f64,
  n: usize,
  out: &mut Vec<Facet>,
) {
  if c < vol.lo[axis] || c > vol.hi[axis] {
    return;
  }
  let (a, b) = match axis {
    0 => (1, 2),
    1 => (0, 2),
    _ => (0, 1),
  };
  let point = |i: usize, j: usize| {
    let mut p = [0.0; 3];
    p[axis] = c;
    p[a] = vol.sample(a, i, n);
    p[b] = vol.sample(b, j, n);
    p
  };
  let values: Vec<Vec<Option<f64>>> = (0..n)
    .map(|i| (0..n).map(|j| vol.value(source, point(i, j))).collect())
    .collect();
  for i in 0..n - 1 {
    for j in 0..n - 1 {
      let corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)];
      let vals: Option<Vec<f64>> =
        corners.iter().map(|&(p, q)| values[p][q]).collect();
      if let Some(vals) = vals {
        out.push(Facet {
          points: corners.iter().map(|&(p, q)| point(p, q)).collect(),
          values: vals,
        });
      }
    }
  }
}

/// The implicit surface `g == 0` through the box, triangulated by marching
/// tetrahedra over an `n × n × n` grid.
fn implicit_facets(
  vol: &Volume,
  source: &Source,
  g: &Expr,
  n: usize,
  out: &mut Vec<Facet>,
) {
  let n = n.clamp(3, 40);
  let at = |i: usize, j: usize, k: usize| {
    [
      vol.sample(0, i, n),
      vol.sample(1, j, n),
      vol.sample(2, k, n),
    ]
  };
  // The whole surface field first: `evaluate_scalar_3d` keeps one compiled
  // body at a time, so `g` and `f` are not interleaved.
  let field: Vec<f64> = (0..n * n * n)
    .map(|idx| {
      let (i, j, k) = (idx / (n * n), (idx / n) % n, idx % n);
      vol.eval(g, at(i, j, k)).unwrap_or(f64::NAN)
    })
    .collect();
  let f_at = |i: usize, j: usize, k: usize| field[(i * n + j) * n + k];
  let surface_field = |p: Point3D| vol.eval(g, [p.x, p.y, p.z]);
  let crossings = EdgeCrossings::new(&surface_field);
  let mut triangles: Vec<[Point3D; 3]> = Vec::new();
  for i in 0..n - 1 {
    for j in 0..n - 1 {
      for k in 0..n - 1 {
        let idx = [
          (i, j, k),
          (i + 1, j, k),
          (i + 1, j + 1, k),
          (i, j + 1, k),
          (i, j, k + 1),
          (i + 1, j, k + 1),
          (i + 1, j + 1, k + 1),
          (i, j + 1, k + 1),
        ];
        let vals = idx.map(|(a, b, c)| f_at(a, b, c));
        if vals.iter().any(|v| !v.is_finite()) {
          continue;
        }
        let corners = idx.map(|(a, b, c)| {
          let p = at(a, b, c);
          Point3D {
            x: p[0],
            y: p[1],
            z: p[2],
          }
        });
        march_cube(&corners, &vals, 0.0, Some(&crossings), &mut |tri| {
          triangles.push(tri);
        });
      }
    }
  }
  let mut cache: HashMap<[u64; 3], Option<f64>> = HashMap::new();
  for tri in triangles {
    let points: Vec<[f64; 3]> = tri.iter().map(|p| [p.x, p.y, p.z]).collect();
    let values: Option<Vec<f64>> = points
      .iter()
      .map(|p| {
        *cache
          .entry(p.map(f64::to_bits))
          .or_insert_with(|| vol.value(source, *p))
      })
      .collect();
    if let Some(values) = values {
      out.push(Facet { points, values });
    }
  }
}

/// The plane positions of `"XStackedPlanes"` and its kin: `count` planes
/// evenly spaced strictly inside the range, or the given coordinates.
fn stacked_positions(
  vol: &Volume,
  axis: usize,
  spec: Option<&Expr>,
) -> Vec<f64> {
  let evenly = |count: usize| {
    (1..=count)
      .map(|i| {
        vol.lo[axis]
          + (vol.hi[axis] - vol.lo[axis]) * i as f64 / (count + 1) as f64
      })
      .collect()
  };
  match spec {
    None => evenly(3),
    Some(Expr::Integer(n)) if *n > 0 => evenly(*n as usize),
    Some(Expr::List(items)) => {
      items.iter().filter_map(try_eval_to_f64).collect()
    }
    Some(_) => Vec::new(),
  }
}

fn stacked_axis(name: &str) -> Option<usize> {
  match name {
    "XStackedPlanes" => Some(0),
    "YStackedPlanes" => Some(1),
    "ZStackedPlanes" => Some(2),
    _ => None,
  }
}

/// Collect the facets of the slice specification `spec`. Returns `false`
/// for a specification this module does not know.
fn slice_facets(
  vol: &Volume,
  source: &Source,
  spec: &Expr,
  n: usize,
  out: &mut Vec<Facet>,
) -> bool {
  let mid = |k: usize| f64::midpoint(vol.lo[k], vol.hi[k]);
  match spec {
    Expr::String(s) if s == "CenterPlanes" => {
      for k in 0..3 {
        plane_facets(vol, source, k, mid(k), n, out);
      }
      true
    }
    // The three faces furthest from the default viewpoint.
    Expr::String(s) if s == "BackPlanes" => {
      plane_facets(vol, source, 0, vol.lo[0], n, out);
      plane_facets(vol, source, 1, vol.hi[1], n, out);
      plane_facets(vol, source, 2, vol.lo[2], n, out);
      true
    }
    Expr::String(s) if stacked_axis(s).is_some() => {
      let axis = stacked_axis(s).unwrap();
      for c in stacked_positions(vol, axis, None) {
        plane_facets(vol, source, axis, c, n, out);
      }
      true
    }
    Expr::List(items)
      if items.len() == 2
        && matches!(&items[0], Expr::String(s) if stacked_axis(s).is_some())
        && matches!(&items[1], Expr::Integer(_) | Expr::List(_)) =>
    {
      let Expr::String(s) = &items[0] else {
        return false;
      };
      let axis = stacked_axis(s).unwrap();
      for c in stacked_positions(vol, axis, Some(&items[1])) {
        plane_facets(vol, source, axis, c, n, out);
      }
      true
    }
    Expr::List(items) => items
      .iter()
      .all(|item| slice_facets(vol, source, item, n, out)),
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2 && operators[0] == ComparisonOp::Equal => {
      let axis_of = |e: &Expr| match e {
        Expr::Identifier(v) => vol.vars.iter().position(|w| w == v),
        _ => None,
      };
      // `z == c` is the plane itself, sampled on a grid rather than
      // marched (a plane through grid nodes leaves marching degenerate).
      for (a, b) in [(&operands[0], &operands[1]), (&operands[1], &operands[0])]
      {
        if let (Some(axis), Some(c)) = (axis_of(a), try_eval_to_f64(b)) {
          plane_facets(vol, source, axis, c, n, out);
          return true;
        }
      }
      let g = call(
        "Plus",
        vec![
          operands[0].clone(),
          call("Times", vec![Expr::Integer(-1), operands[1].clone()]),
        ],
      );
      reset_scalar_3d_cache();
      implicit_facets(vol, source, &g, n, out);
      true
    }
    _ => false,
  }
}

/// The smallest and largest of the facets' values.
fn value_range(facets: &[Facet]) -> Option<(f64, f64)> {
  let mut lo = f64::INFINITY;
  let mut hi = f64::NEG_INFINITY;
  for v in facets.iter().flat_map(|f| f.values.iter()) {
    lo = lo.min(*v);
    hi = hi.max(*v);
  }
  (lo <= hi).then_some((lo, hi))
}

fn scale(v: f64, lo: f64, hi: f64) -> f64 {
  if hi > lo {
    ((v - lo) / (hi - lo)).clamp(0.0, 1.0)
  } else {
    0.5
  }
}

/// Shared vertex list of a `GraphicsComplex`, keyed by exact coordinates.
#[derive(Default)]
struct Vertices {
  points: Vec<[f64; 3]>,
  index: HashMap<[u64; 3], usize>,
}

impl Vertices {
  fn polygon(&mut self, points: &[[f64; 3]]) -> Expr {
    Expr::List(
      points
        .iter()
        .map(|p| {
          let next = self.points.len();
          let i = *self.index.entry(p.map(f64::to_bits)).or_insert(next);
          if i == next {
            self.points.push(*p);
          }
          Expr::Integer(i as i128 + 1)
        })
        .collect(),
    )
  }

  fn complex(self, primitives: Vec<Expr>) -> Expr {
    let mut content = vec![call("EdgeForm", vec![])];
    content.extend(primitives);
    call(
      "GraphicsComplex",
      vec![
        Expr::List(self.points.iter().map(|p| reals(p)).collect()),
        Expr::List(content.into()),
      ],
    )
  }
}

/// The facets of the slice surfaces `surf` (in the box's variables)
/// through `source`, or `None` for a specification this module does not
/// know.
fn slices(
  vol: &Volume,
  source: &Source,
  surf: &Expr,
  n: usize,
) -> Option<Vec<Facet>> {
  let spec =
    crate::functions::plot::eval_body_vars_symbolic(surf, &vol.var_names());
  let mut facets = Vec::new();
  slice_facets(vol, source, &spec, n, &mut facets).then_some(facets)
}

/// Parse `head[f, surf, {x, …}, {y, …}, {z, …}, opts…]` into the slice
/// facets, or `None` when the call is not of that shape.
fn slice_setup(
  head: &str,
  args: &[Expr],
) -> Result<Option<(Volume, PlotOptions, Vec<Facet>)>, InterpreterError> {
  if args.len() < 5 {
    return Ok(None);
  }
  reset_scalar_3d_cache();
  let mut vol = Volume::parse(&args[2..5], head)?;
  let opts = PlotOptions::parse(&args[5..]);
  vol.region.clone_from(&opts.region);
  let names = vol.var_names();
  let body =
    crate::functions::plot::resolve_indirect_plot_body(&args[0], &names)
      .unwrap_or_else(|| args[0].clone());
  let n = opts.plot_points.unwrap_or(33);
  Ok(
    slices(&vol, &Source::Function(&body), &args[1], n)
      .map(|facets| (vol, opts, facets)),
  )
}

fn is_option(e: &Expr) -> bool {
  matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. })
}

/// Parse `head[array, opts…]` (with `slices`, `head[array, surf, opts…]`)
/// into the sample grid, its box and the options, and the slice surfaces
/// (`"CenterPlanes"` when none are given). `None` when `array` is not a 3D
/// array of at least two samples along each axis.
fn list_setup(
  args: &[Expr],
  slices: bool,
) -> Option<(Grid, Volume, PlotOptions, Expr)> {
  let grid = Grid::parse(args.first()?)?;
  let mut rest = &args[1..];
  let mut surf = Expr::String("CenterPlanes".into());
  if slices && let Some(first) = rest.first().filter(|a| !is_option(a)) {
    surf = first.clone();
    rest = &rest[1..];
  }
  if !rest.iter().all(is_option) {
    return None;
  }
  let opts = PlotOptions::parse(rest);
  let data_range = rest.iter().rev().find_map(|o| match o {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(k) if k == "DataRange") => {
      crate::functions::plot3d::parse_axis_ranges(replacement)
    }
    _ => None,
  });
  let mut vol = Volume::of_data(&grid, data_range);
  vol.region.clone_from(&opts.region);
  Some((grid, vol, opts, surf))
}

/// Parse `head[array, surf, opts…]` into the slice facets, sampled as
/// finely as the array along its longest axis unless `PlotPoints` says
/// otherwise.
fn list_slice_setup(
  args: &[Expr],
) -> Option<(Volume, PlotOptions, Vec<Facet>)> {
  let (grid, vol, opts, surf) = list_setup(args, true)?;
  let n = opts
    .plot_points
    .unwrap_or_else(|| grid.dims.into_iter().max().unwrap_or(2))
    .clamp(2, 101);
  slices(&vol, &Source::Data(&grid), &surf, n).map(|facets| (vol, opts, facets))
}

/// Wrap a plot in `Legended[…, Placed[BarLegend[{colors, {lo, hi}}], After]]`
/// when `PlotLegends` asks for a legend. A contour plot passes its levels
/// and the colors of its bands, which its discrete bar shows one per band.
fn with_legend(
  plot: Expr,
  opts: &PlotOptions,
  (lo, hi): (f64, f64),
  bands: Option<(&[f64], Vec<Expr>)>,
) -> Expr {
  if !opts.legend {
    return plot;
  }
  let (colors, levels) = match bands {
    Some((levels, colors)) => (Expr::List(colors.into()), Some(levels)),
    None => (opts.colors.as_expr(), None),
  };
  let mut bar_args = vec![Expr::List(vec![colors, reals(&[lo, hi])].into())];
  if let Some(levels) = levels {
    bar_args.push(reals(levels));
  } else if opts.scaling && matches!(opts.colors, Colors::Function(_)) {
    // The plot's color function takes rescaled values, and so does its bar.
    bar_args.push(rule(
      "ColorFunctionScaling",
      Expr::Identifier("True".into()),
    ));
  }
  call(
    "Legended",
    vec![
      plot,
      call(
        "Placed",
        vec![
          call("BarLegend", bar_args),
          Expr::Identifier("After".into()),
        ],
      ),
    ],
  )
}

fn graphics3d(content: Vec<Expr>, options: Vec<Expr>) -> Expr {
  let mut args = vec![Expr::List(content.into())];
  args.extend(options);
  call("Graphics3D", args)
}

/// `SliceDensityPlot3D[f, surf, {x, …}, {y, …}, {z, …}]`.
pub fn slice_density_plot3d_ast(
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  match slice_setup("SliceDensityPlot3D", args)? {
    Some((vol, opts, facets)) => slice_density(&vol, &opts, &facets).map(Some),
    None => Ok(None),
  }
}

/// `ListSliceDensityPlot3D[array, surf]`: the array's values, interpolated
/// linearly, colored on the slice surfaces `surf` (by default the three
/// center planes).
pub fn list_slice_density_plot3d_ast(
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  match list_slice_setup(args) {
    Some((vol, opts, facets)) => slice_density(&vol, &opts, &facets).map(Some),
    None => Ok(None),
  }
}

fn slice_density(
  vol: &Volume,
  opts: &PlotOptions,
  facets: &[Facet],
) -> Result<Expr, InterpreterError> {
  let (lo, hi) = value_range(facets).unwrap_or((0.0, 1.0));
  let mut vertices = Vertices::default();
  let mut primitives = Vec::with_capacity(facets.len());
  for facet in facets {
    let colors: Vec<Expr> = facet
      .values
      .iter()
      .map(|&value| {
        opts.colors.at(if opts.scaling {
          scale(value, lo, hi)
        } else {
          value
        })
      })
      .collect();
    let polygon = vertices.polygon(&facet.points);
    let mean = facet.values.iter().sum::<f64>() / facet.values.len() as f64;
    let color = opts.colors.at(if opts.scaling {
      scale(mean, lo, hi)
    } else {
      mean
    });
    let polygon = if colors
      .iter()
      .all(|c| crate::functions::graphics::parse_color(c).is_some())
    {
      call(
        "Polygon",
        vec![polygon, rule("VertexColors", Expr::List(colors.into()))],
      )
    } else {
      call("Polygon", vec![polygon])
    };
    primitives.push(Expr::List(vec![color, polygon].into()));
  }
  let plot = graphics3d(
    vec![vertices.complex(primitives)],
    opts.graphics_options(vol, true),
  );
  let plot = evaluate_expr_to_expr(&plot)?;
  Ok(with_legend(plot, opts, (lo, hi), None))
}

/// The part of the convex polygon `poly` (with values) where the value is
/// at least (`keep_above`) or at most `level`, by Sutherland–Hodgman.
fn clip(
  poly: &[([f64; 3], f64)],
  level: f64,
  keep_above: bool,
) -> Vec<([f64; 3], f64)> {
  let inside = |v: f64| if keep_above { v >= level } else { v <= level };
  let mut out = Vec::with_capacity(poly.len() + 2);
  for k in 0..poly.len() {
    let (pa, va) = poly[k];
    let (pb, vb) = poly[(k + 1) % poly.len()];
    if inside(va) {
      out.push((pa, va));
    }
    if inside(va) != inside(vb) {
      let t = (level - va) / (vb - va);
      let p = [0, 1, 2].map(|d| pa[d] + (pb[d] - pa[d]) * t);
      out.push((p, level));
    }
  }
  out
}

/// `SliceContourPlot3D[f, surf, {x, …}, {y, …}, {z, …}]`.
pub fn slice_contour_plot3d_ast(
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  match slice_setup("SliceContourPlot3D", args)? {
    Some((vol, opts, facets)) => slice_contour(&vol, &opts, &facets).map(Some),
    None => Ok(None),
  }
}

/// `ListSliceContourPlot3D[array, surf]`: the contour bands of the array's
/// values, interpolated linearly, on the slice surfaces `surf` (by default
/// the three center planes).
pub fn list_slice_contour_plot3d_ast(
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  match list_slice_setup(args) {
    Some((vol, opts, facets)) => slice_contour(&vol, &opts, &facets).map(Some),
    None => Ok(None),
  }
}

fn slice_contour(
  vol: &Volume,
  opts: &PlotOptions,
  facets: &[Facet],
) -> Result<Expr, InterpreterError> {
  let (lo, hi) = value_range(facets).unwrap_or((0.0, 1.0));
  let levels = resolve_contour_levels(&opts.contours, lo, hi);
  let mut bounds = vec![lo];
  bounds.extend(levels.iter().copied());
  bounds.push(hi);
  let band_of =
    |v: f64| bounds[1..bounds.len() - 1].partition_point(|&l| l <= v);
  let mut bands: Vec<Vec<Vec<[f64; 3]>>> = vec![Vec::new(); bounds.len() - 1];
  for facet in facets {
    let first = band_of(facet.values[0]);
    if facet.values.iter().all(|&v| band_of(v) == first) {
      bands[first].push(facet.points.clone());
      continue;
    }
    let poly: Vec<([f64; 3], f64)> = facet
      .points
      .iter()
      .copied()
      .zip(facet.values.iter().copied())
      .collect();
    for (b, band) in bands.iter_mut().enumerate() {
      let mut piece = poly.clone();
      if b > 0 {
        piece = clip(&piece, bounds[b], true);
      }
      if b + 1 < bounds.len() - 1 {
        piece = clip(&piece, bounds[b + 1], false);
      }
      if piece.len() >= 3 {
        band.push(piece.into_iter().map(|(p, _)| p).collect());
      }
    }
  }
  let mut vertices = Vertices::default();
  let mut primitives = Vec::new();
  // Band k of the n + 1 bands takes the color at k/(n + 2) (exactly, as
  // a rational) of the color function's scale.
  let band_count = bands.len() as i128;
  let mut band_colors = Vec::with_capacity(bands.len());
  for (b, polygons) in bands.iter().enumerate() {
    let t = evaluate_expr_to_expr(&call(
      "Rational",
      vec![Expr::Integer(b as i128 + 1), Expr::Integer(band_count + 1)],
    ))?;
    let t = if opts.scaling {
      t
    } else {
      Expr::Real(lo + (hi - lo) * (b as f64 + 1.0) / (band_count as f64 + 1.0))
    };
    let color = opts.colors.at_expr(t);
    band_colors.push(color.clone());
    if polygons.is_empty() {
      continue;
    }
    let polys: Vec<Expr> =
      polygons.iter().map(|p| vertices.polygon(p)).collect();
    primitives.push(Expr::List(
      vec![color, call("Polygon", vec![Expr::List(polys.into())])].into(),
    ));
  }
  let plot = graphics3d(
    vec![vertices.complex(primitives)],
    opts.graphics_options(vol, true),
  );
  let plot = evaluate_expr_to_expr(&plot)?;
  Ok(with_legend(
    plot,
    opts,
    (lo, hi),
    Some((&levels, band_colors)),
  ))
}

/// The histogram bins (`(start, end, bin count)` runs of 20-ish bins)
/// that the automatic `OpacityFunction` makes nearly transparent.
fn automatic_opacity_bands(values: &[f64]) -> Vec<(usize, usize, usize)> {
  let finite: Vec<f64> =
    values.iter().copied().filter(|v| v.is_finite()).collect();
  let Ok(histogram) = evaluate_expr_to_expr(&call(
    "HistogramList",
    vec![reals(&finite), Expr::Integer(20)],
  )) else {
    return Vec::new();
  };
  let Expr::List(parts) = &histogram else {
    return Vec::new();
  };
  let Some(Expr::List(counts)) = parts.get(1) else {
    return Vec::new();
  };
  let counts: Vec<f64> = counts.iter().filter_map(try_eval_to_f64).collect();
  let total: f64 = counts.iter().sum();
  if total <= 0.0 {
    return Vec::new();
  }
  // Ordering[..., All, Greater] breaks equal-count ties by decreasing index.
  let mut order: Vec<usize> = (0..counts.len()).collect();
  order
    .sort_by(|&a, &b| counts[b].total_cmp(&counts[a]).then_with(|| b.cmp(&a)));
  let mut selected = vec![false; counts.len()];
  let mut covered = 0.0;
  for i in order {
    selected[i] = true;
    covered += counts[i];
    if covered / total >= 0.8 {
      break;
    }
  }
  let mut bands = Vec::new();
  let mut i = 0;
  while i < selected.len() {
    if !selected[i] {
      i += 1;
      continue;
    }
    let start = i;
    while i < selected.len() && selected[i] {
      i += 1;
    }
    bands.push((start, i, selected.len()));
  }
  bands
}

/// `DensityPlot3D[f, {x, …}, {y, …}, {z, …}]`: the values sampled on an
/// `n × n × n` grid (51 per side by default), mapped to `[1/2, 1]` and
/// stored, `z`-layer by `y`-row, in a `Raster3D` spanning the box. Its
/// `ColorFunction` shows the upper half of that scale through the plot's
/// color function and leaves the lower half transparent.
pub fn density_plot3d_ast(
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  // Fewer than three iterators, and no `vars ∈ region`.
  let positional = args
    .iter()
    .take_while(|a| !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
    .count();
  if positional < 4 {
    if (2..4).contains(&positional)
      && !matches!(&args[1], Expr::FunctionCall { name, .. } if name == "Element")
    {
      crate::emit_message(
        "DensityPlot3D::invlvar: A sequence of variables of the form {x, \
         xmin, xmax} or vars ∈ region is expected beyond position 1.",
      );
    }
    return Ok(None);
  }
  reset_scalar_3d_cache();
  let mut vol = Volume::parse(&args[1..4], "DensityPlot3D")?;
  let opts = PlotOptions::parse(&args[4..]);
  vol.region.clone_from(&opts.region);
  let names = vol.var_names();
  let body =
    crate::functions::plot::resolve_indirect_plot_body(&args[0], &names)
      .unwrap_or_else(|| args[0].clone());
  let n = opts.plot_points.unwrap_or(51).min(101);
  let source = Source::Function(&body);
  let values = sample_volume(&vol, &source, [n; 3]);
  density(&vol, &opts, [n; 3], &values).map(Some)
}

/// `ListDensityPlot3D[array]`: the array's values (resampled linearly
/// when `PlotPoints` asks for another resolution) drawn as `DensityPlot3D`
/// draws its samples.
pub fn list_density_plot3d_ast(
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let Some((grid, vol, opts, _)) = list_setup(args, false) else {
    return Ok(None);
  };
  let dims = match opts.plot_points {
    Some(n) => [n.min(101); 3],
    None => grid.dims,
  };
  let values = if dims == grid.dims && vol.region.is_none() {
    grid.values.clone()
  } else {
    sample_volume(&vol, &Source::Data(&grid), dims)
  };
  density(&vol, &opts, dims, &values).map(Some)
}

/// `source` on the evenly spaced `nx × ny × nz` grid spanning the box,
/// laid out as a `Grid`'s values (`NaN` where there is no value).
fn sample_volume(vol: &Volume, source: &Source, dims: [usize; 3]) -> Vec<f64> {
  let [nx, ny, nz] = dims;
  let mut values = vec![f64::NAN; nx * ny * nz];
  for k in 0..nz {
    for j in 0..ny {
      for i in 0..nx {
        let p = [
          vol.sample(0, i, nx),
          vol.sample(1, j, ny),
          vol.sample(2, k, nz),
        ];
        if let Some(v) = vol.value(source, p) {
          values[(k * ny + j) * nx + i] = v;
        }
      }
    }
  }
  values
}

/// The `Raster3D` picture of `values`, sampled on the `dims` grid spanning
/// the box.
fn density(
  vol: &Volume,
  opts: &PlotOptions,
  [nx, ny, nz]: [usize; 3],
  values: &[f64],
) -> Result<Expr, InterpreterError> {
  let (lo, hi) = values
    .iter()
    .filter(|v| v.is_finite())
    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
      (lo.min(v), hi.max(v))
    });
  let mapped = |v: f64| {
    if !v.is_finite() {
      0.0
    } else if hi > lo {
      0.5 + 0.5 * (v - lo) / (hi - lo)
    } else {
      0.75
    }
  };
  let data = Expr::List(
    (0..nz)
      .map(|k| {
        Expr::List(
          (0..ny)
            .map(|j| {
              Expr::List(
                (0..nx)
                  .map(|i| Expr::Real(mapped(values[(k * ny + j) * nx + i])))
                  .collect(),
              )
            })
            .collect(),
        )
      })
      .collect(),
  );
  // `If[#1 >= 0.5, Opacity[o, colors[-1. + 2. #1]], RGBColor[0, 0, 0, 0]] &`
  let rescaled = call(
    "Plus",
    vec![
      Expr::Real(-1.0),
      call("Times", vec![Expr::Real(2.0), Expr::Slot(1)]),
    ],
  );
  let colors = match &opts.colors {
    Colors::Function(f) => f.clone(),
    other => call("ColorData", vec![other.as_expr()]),
  };
  let raw_value = call(
    "Plus",
    vec![
      Expr::Real(lo),
      call("Times", vec![Expr::Real(hi - lo), rescaled.clone()]),
    ],
  );
  let opacity = if let Some(f) = &opts.opacity_function {
    Expr::CurriedCall {
      func: Box::new(f.clone()),
      args: vec![if opts.opacity_scaling {
        rescaled.clone()
      } else {
        raw_value.clone()
      }],
    }
  } else {
    // Wolfram makes the most populated histogram bins transparent until
    // they cover at least 80% of the samples; sparse bands form the shell.
    let bands = automatic_opacity_bands(values)
      .into_iter()
      .map(|(lo, hi, n)| {
        let ratio = |i| {
          call(
            "Rational",
            vec![Expr::Integer(i as i128), Expr::Integer(n as i128)],
          )
        };
        Expr::Comparison {
          operands: vec![ratio(lo), rescaled.clone(), ratio(hi)],
          operators: vec![ComparisonOp::LessEqual, ComparisonOp::Less],
        }
      })
      .collect::<Vec<_>>();
    if bands.is_empty() {
      Expr::Real(0.5)
    } else {
      call(
        "If",
        vec![call("Or", bands), Expr::Real(0.01), Expr::Real(0.5)],
      )
    }
  };
  let color_function = Expr::Function {
    body: Box::new(call(
      "If",
      vec![
        Expr::Comparison {
          operands: vec![Expr::Slot(1), Expr::Real(0.5)],
          operators: vec![ComparisonOp::GreaterEqual],
        },
        call(
          "Opacity",
          vec![
            opacity,
            Expr::CurriedCall {
              func: Box::new(colors),
              args: vec![if opts.scaling { rescaled } else { raw_value }],
            },
          ],
        ),
        call("RGBColor", vec![Expr::Integer(0); 4]),
      ],
    )),
  };
  let raster = call(
    "Raster3D",
    vec![
      data,
      Expr::List(
        vec![
          reals(&[vol.lo[0], vol.lo[1], vol.lo[2]]),
          reals(&[vol.hi[0], vol.hi[1], vol.hi[2]]),
        ]
        .into(),
      ),
      rule("ColorFunction", color_function),
    ],
  );
  let mut graphics_opts = opts.graphics_options(vol, false);
  graphics_opts.retain(|o| {
    !matches!(o, Expr::Rule { pattern, .. }
      if matches!(pattern.as_ref(), Expr::Identifier(k) if k == "Lighting"))
  });
  let plot = graphics3d(vec![raster, Expr::List(vec![].into())], graphics_opts);
  let plot = evaluate_expr_to_expr(&plot)?;
  Ok(with_legend(plot, opts, (lo, hi), None))
}

#[cfg(test)]
mod opacity_tests {
  use super::*;

  #[test]
  fn explicit_automatic_opacity_uses_the_default_transfer_function() {
    crate::clear_state();
    assert_eq!(crate::interpret("SameQ[DensityPlot3D[x+y-z,{x,0,1},{y,0,1},{z,0,1},PlotPoints->3],DensityPlot3D[x+y-z,{x,0,1},{y,0,1},{z,0,1},PlotPoints->3,OpacityFunction->Automatic]]").unwrap(), "True");
  }

  #[test]
  fn automatic_opacity_uses_eighty_percent_histogram_coverage() {
    let values: Vec<f64> = (0..8)
      .flat_map(|i| std::iter::repeat_n(-1.0 + 2.0 * i as f64 / 7.0, 64))
      .collect();
    assert_eq!(
      automatic_opacity_bands(&values),
      vec![(2, 4, 12), (5, 7, 12), (8, 10, 12), (11, 12, 12)]
    );
    let mut quadratic = Vec::new();
    for i in 0..10 {
      for j in 0..10 {
        for k in 0..10 {
          let x = -1.0 + 2.0 * i as f64 / 9.0;
          let y = -1.0 + 2.0 * j as f64 / 9.0;
          let z = -1.0 + 2.0 * k as f64 / 9.0;
          quadratic.push(x * x + y * y - z * z);
        }
      }
    }
    assert_eq!(automatic_opacity_bands(&quadratic), vec![(3, 11, 15)]);
  }
}
