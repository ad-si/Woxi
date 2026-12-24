//! The legacy `WorldPlot`` package: `WorldPlot[{database, colorfunction},
//! options]` draws the countries of a database as filled polygons, with the
//! globe turned by `WorldRotation`, cut to `WorldRange` and mapped onto the
//! plane by `WorldProjection`.
//!
//! The package measures positions in minutes of arc: a projection is a
//! function `f[lat, lon]` of the latitude and longitude in minutes giving the
//! `{x, y}` point it draws, and the default `Equirectangular` simply gives
//! `{lon, lat}`. Rotations, ranges and grid spacings are given in degrees.
//!
//! The coastlines are those of the embedded Natural Earth 1:110m countries
//! (see `geographics.rs`), so the outlines differ in detail from the
//! package's own database.

use super::*;
use crate::functions::geographics::{Ring, world_country_polygons};
use crate::functions::list_helpers_ast::apply_func_to_args;
use crate::functions::math_ast::try_eval_to_f64;

const CONTEXT: &str = "WorldPlot`";

/// The symbols the package exports that Woxi implements.
pub const EXPORTS: &[&str] = &[
  "Equirectangular",
  "World",
  "WorldBackground",
  "WorldBorders",
  "WorldFrame",
  "WorldGrid",
  "WorldGridStyle",
  "WorldPlot",
  "WorldProjection",
  "WorldRange",
  "WorldRotation",
];

/// The name of a package symbol without its context, or `None` for a
/// symbol of another package.
fn package_symbol(name: &str) -> Option<&str> {
  match name.strip_prefix(CONTEXT) {
    Some(short) => Some(short),
    None if !name.contains('`') => Some(name),
    None => None,
  }
}

fn is_package_symbol(expr: &Expr, short: &str) -> bool {
  matches!(expr, Expr::Identifier(n) if package_symbol(n) == Some(short))
}

fn real(x: f64) -> Expr {
  Expr::Real(x)
}

fn point(x: f64, y: f64) -> Expr {
  Expr::List(vec![real(x), real(y)].into())
}

/// The options of a `WorldPlot` call, with the package's defaults.
struct Options {
  projection: Option<Expr>,
  rotation: [f64; 3],
  /// `((lat_min, lat_max), (lon_min, lon_max))` in degrees.
  range: ((f64, f64), (f64, f64)),
  background: Option<Expr>,
  borders: Option<Expr>,
  frame: Option<Expr>,
  /// `(lat_step, lon_step)` in degrees.
  grid: Option<(f64, f64)>,
  grid_style: Expr,
}

impl Default for Options {
  fn default() -> Self {
    Options {
      projection: None,
      rotation: [0.0, 0.0, 0.0],
      range: ((-90.0, 90.0), (-180.0, 180.0)),
      background: None,
      borders: Some(call("GrayLevel", vec![Expr::Integer(0)])),
      frame: Some(call("GrayLevel", vec![Expr::Integer(0)])),
      grid: Some((30.0, 30.0)),
      grid_style: call("GrayLevel", vec![Expr::Real(0.5)]),
    }
  }
}

fn is_none(expr: &Expr) -> bool {
  matches!(expr, Expr::Identifier(n) if n == "None")
}

/// A style option's value: `None` turns the part off, a list of
/// directives stays a list, anything else is one directive.
fn style_option(value: &Expr) -> Option<Expr> {
  (!is_none(value)).then(|| value.clone())
}

fn numbers(expr: &Expr) -> Option<Vec<f64>> {
  match expr {
    Expr::List(items) => items.iter().map(try_eval_to_f64).collect(),
    _ => None,
  }
}

fn parse_options(opts: &[Expr]) -> Option<Options> {
  let mut options = Options::default();
  for opt in opts {
    let (Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    }) = opt
    else {
      return None;
    };
    let Expr::Identifier(name) = pattern.as_ref() else {
      return None;
    };
    let value = replacement.as_ref();
    match package_symbol(name)? {
      "WorldProjection" => options.projection = Some(value.clone()),
      "WorldRotation" => {
        let r = numbers(value)?;
        let [a, b, c] = r[..] else {
          return None;
        };
        options.rotation = [a, b, c];
      }
      "WorldRange" => {
        let Expr::List(rows) = value else {
          return None;
        };
        let [lat, lon] = &rows[..] else {
          return None;
        };
        let (lat, lon) = (numbers(lat)?, numbers(lon)?);
        let (&[lat0, lat1], &[lon0, lon1]) = (&lat[..], &lon[..]) else {
          return None;
        };
        options.range = (
          (lat0.min(lat1), lat0.max(lat1)),
          (lon0.min(lon1), lon0.max(lon1)),
        );
      }
      "WorldBackground" => options.background = style_option(value),
      "WorldBorders" => options.borders = style_option(value),
      "WorldFrame" => options.frame = style_option(value),
      "WorldGrid" => {
        options.grid = if is_none(value) {
          None
        } else if let Some(step) = try_eval_to_f64(value) {
          Some((step, step))
        } else {
          let steps = numbers(value)?;
          let [lat, lon] = steps[..] else {
            return None;
          };
          Some((lat, lon))
        };
        if options.grid.is_some_and(|(a, b)| a <= 0.0 || b <= 0.0) {
          return None;
        }
      }
      "WorldGridStyle" => options.grid_style = value.clone(),
      _ => return None,
    }
  }
  Some(options)
}

/// Turn the globe by `{lat, lon, twist}` degrees: the point at latitude
/// `lat` and longitude `lon` moves to the center of the map, and the map is
/// then turned by `twist` about that center. Returns the new
/// `(lat, lon)` in degrees.
fn rotate(rotation: [f64; 3], lat: f64, lon: f64) -> (f64, f64) {
  let [a, b, c] = rotation;
  if a == 0.0 && c == 0.0 {
    return (lat, lon - b);
  }
  let (phi, lambda) = (lat.to_radians(), (lon - b).to_radians());
  let (x, y, z) = (
    phi.cos() * lambda.cos(),
    phi.cos() * lambda.sin(),
    phi.sin(),
  );
  // Tilt the center's latitude down to the equator (about the y axis).
  let (sa, ca) = a.to_radians().sin_cos();
  let (x, z) = (x * ca + z * sa, -x * sa + z * ca);
  // Twist about the axis through the center (the x axis).
  let (sc, cc) = c.to_radians().sin_cos();
  let (y, z) = (y * cc - z * sc, y * sc + z * cc);
  (
    z.clamp(-1.0, 1.0).asin().to_degrees(),
    y.atan2(x).to_degrees(),
  )
}

/// Cut a closed ring of `(lon, lat)` points to the half plane where
/// `inside` holds, interpolating where an edge crosses its border
/// (Sutherland–Hodgman).
fn clip_ring(
  ring: &[(f64, f64)],
  inside: impl Fn((f64, f64)) -> bool,
  cross: impl Fn((f64, f64), (f64, f64)) -> (f64, f64),
) -> Vec<(f64, f64)> {
  let mut out = Vec::with_capacity(ring.len());
  for (i, &cur) in ring.iter().enumerate() {
    let prev = ring[(i + ring.len() - 1) % ring.len()];
    match (inside(prev), inside(cur)) {
      (true, true) => out.push(cur),
      (true, false) => out.push(cross(prev, cur)),
      (false, true) => {
        out.push(cross(prev, cur));
        out.push(cur);
      }
      (false, false) => {}
    }
  }
  out
}

/// Cut a closed ring of `(lon, lat)` points to the box of `range`.
fn clip_to_range(
  ring: &[(f64, f64)],
  ((lat0, lat1), (lon0, lon1)): ((f64, f64), (f64, f64)),
) -> Vec<(f64, f64)> {
  let at_lon = |lon: f64| {
    move |p: (f64, f64), q: (f64, f64)| {
      let t = (lon - p.0) / (q.0 - p.0);
      (lon, p.1 + t * (q.1 - p.1))
    }
  };
  let at_lat = |lat: f64| {
    move |p: (f64, f64), q: (f64, f64)| {
      let t = (lat - p.1) / (q.1 - p.1);
      (p.0 + t * (q.0 - p.0), lat)
    }
  };
  let ring = clip_ring(ring, |p| p.0 >= lon0, at_lon(lon0));
  let ring = clip_ring(&ring, |p| p.0 <= lon1, at_lon(lon1));
  let ring = clip_ring(&ring, |p| p.1 >= lat0, at_lat(lat0));
  clip_ring(&ring, |p| p.1 <= lat1, at_lat(lat1))
}

/// The pieces of a country outline on the turned globe, as rings of
/// `(lon, lat)` degrees within the range. The turned outline is followed
/// without jumping where it crosses the date line, then cut out of the
/// range once for each copy of the globe it reaches into, so a country the
/// map's edge runs through shows on both sides.
fn turned_pieces(ring: &Ring, options: &Options) -> Vec<Vec<(f64, f64)>> {
  let mut turned: Vec<(f64, f64)> = Vec::with_capacity(ring.len());
  for &(lon, lat) in ring {
    let (lat, mut lon) = rotate(options.rotation, lat as f64, lon as f64);
    if let Some(&(prev, _)) = turned.last() {
      lon += 360.0 * ((prev - lon) / 360.0).round();
    }
    turned.push((lon, lat));
  }
  if turned.len() < 3 {
    return Vec::new();
  }
  let (lo, hi) = turned
    .iter()
    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
      (lo.min(p.0), hi.max(p.0))
    });
  let (lon0, lon1) = options.range.1;
  let first = ((lon0 - hi) / 360.0).floor() as i64;
  let last = ((lon1 - lo) / 360.0).ceil() as i64;
  (first..=last)
    .filter_map(|k| {
      let shift = 360.0 * k as f64;
      let shifted: Vec<(f64, f64)> = turned
        .iter()
        .map(|&(lon, lat)| (lon + shift, lat))
        .collect();
      let piece = clip_to_range(&shifted, options.range);
      (piece.len() >= 3).then_some(piece)
    })
    .collect()
}

/// Projects `(lon, lat)` degrees onto the plane.
struct Projector<'a> {
  projection: Option<&'a Expr>,
}

impl Projector<'_> {
  fn project(&self, (lon, lat): (f64, f64)) -> Option<(f64, f64)> {
    let (lat, lon) = (lat * 60.0, lon * 60.0);
    let Some(f) = self
      .projection
      .filter(|f| !is_package_symbol(f, "Equirectangular"))
    else {
      return Some((lon, lat));
    };
    let result = apply_func_to_args(f, &[real(lat), real(lon)]).ok()?;
    let xy = numbers(&result)?;
    let [x, y] = xy[..] else {
      return None;
    };
    (x.is_finite() && y.is_finite()).then_some((x, y))
  }

  fn points(&self, ring: &[(f64, f64)]) -> Vec<Expr> {
    ring
      .iter()
      .filter_map(|&p| self.project(p))
      .map(|(x, y)| point(x, y))
      .collect()
  }
}

/// The border of the range, `(lon, lat)` degrees traced a degree at a time
/// so it bends with the projection.
fn range_outline(
  ((lat0, lat1), (lon0, lon1)): ((f64, f64), (f64, f64)),
) -> Vec<(f64, f64)> {
  let steps = |a: f64, b: f64| ((b - a).abs().ceil() as usize).max(1);
  let mut out = Vec::new();
  let (n_lon, n_lat) = (steps(lon0, lon1), steps(lat0, lat1));
  for i in 0..n_lon {
    out.push((lon0 + (lon1 - lon0) * i as f64 / n_lon as f64, lat0));
  }
  for i in 0..n_lat {
    out.push((lon1, lat0 + (lat1 - lat0) * i as f64 / n_lat as f64));
  }
  for i in 0..n_lon {
    out.push((lon1 - (lon1 - lon0) * i as f64 / n_lon as f64, lat1));
  }
  for i in 0..n_lat {
    out.push((lon0, lat1 - (lat1 - lat0) * i as f64 / n_lat as f64));
  }
  out
}

/// The grid lines of the range: parallels and meridians at the multiples
/// of the steps (in degrees) inside it, traced a degree at a time.
fn grid_lines(
  ((lat0, lat1), (lon0, lon1)): ((f64, f64), (f64, f64)),
  (lat_step, lon_step): (f64, f64),
) -> Vec<Vec<(f64, f64)>> {
  let multiples = |lo: f64, hi: f64, step: f64| {
    let first = (lo / step).ceil() as i64;
    let last = (hi / step).floor() as i64;
    (first..=last).map(move |k| k as f64 * step)
  };
  let trace = |a: f64, b: f64| {
    let n = ((b - a).abs().ceil() as usize).max(1);
    (0..=n).map(move |i| a + (b - a) * i as f64 / n as f64)
  };
  let mut lines = Vec::new();
  for lat in multiples(lat0, lat1, lat_step) {
    lines.push(trace(lon0, lon1).map(|lon| (lon, lat)).collect());
  }
  for lon in multiples(lon0, lon1, lon_step) {
    lines.push(trace(lat0, lat1).map(|lat| (lon, lat)).collect());
  }
  lines
}

/// `{directives…, primitives…}`: the primitives drawn in a style given as one
/// directive or as a list of them.
fn styled(style: &Expr, primitives: Vec<Expr>) -> Expr {
  let mut scope = match style {
    Expr::List(directives) => directives.to_vec(),
    directive => vec![directive.clone()],
  };
  scope.extend(primitives);
  Expr::List(scope.into())
}

/// `WorldPlot[database]`, `WorldPlot[{database, colorfunction}, options]`.
/// The database is `World` (every country) or a list of country names;
/// the color function is given each country's name and gives the
/// directive its polygons are filled with (white when there is none).
pub fn world_plot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let original = || Ok(unevaluated(&format!("{CONTEXT}WorldPlot"), args));
  if !crate::packages_list().iter().any(|p| p == CONTEXT) {
    return original();
  }
  let Some((spec, opts)) = args.split_first() else {
    return original();
  };
  let Some(options) = parse_options(opts) else {
    return original();
  };
  let (database, color_function) = match spec {
    Expr::List(items)
      if items.len() == 2
        && (is_package_symbol(&items[0], "World")
          || matches!(items[0], Expr::List(_))) =>
    {
      (&items[0], Some(&items[1]))
    }
    other => (other, None),
  };
  let countries: Vec<(String, &[crate::functions::geographics::Polygon])> =
    if is_package_symbol(database, "World") {
      world_country_polygons()
    } else if let Expr::List(names) = database {
      let mut found = Vec::new();
      for name in names {
        let Expr::String(name) = name else {
          return original();
        };
        let Some(polys) = crate::functions::geographics::country_polygons(name)
        else {
          return original();
        };
        found.push((name.clone(), polys));
      }
      found
    } else {
      return original();
    };

  let projector = Projector {
    projection: options.projection.as_ref(),
  };
  let mut primitives = Vec::new();
  let outline = projector.points(&range_outline(options.range));
  if let Some(background) = &options.background {
    primitives.push(styled(
      background,
      vec![call("Polygon", vec![Expr::List(outline.clone().into())])],
    ));
  }
  if let Some(steps) = options.grid {
    let grid = grid_lines(options.range, steps)
      .iter()
      .map(|line| call("Line", vec![Expr::List(projector.points(line).into())]))
      .collect();
    primitives.push(styled(&options.grid_style, grid));
  }
  let mut borders = Vec::new();
  for (name, polygons) in countries {
    let fill = match color_function {
      Some(f) => apply_func_to_args(f, &[Expr::String(name)])?,
      None => call("GrayLevel", vec![Expr::Integer(1)]),
    };
    let mut country = vec![fill];
    for ring in polygons.iter().filter_map(|p| p.first()) {
      for piece in turned_pieces(ring, &options) {
        let pts = projector.points(&piece);
        if pts.len() < 3 {
          continue;
        }
        let mut closed = pts.clone();
        closed.push(pts[0].clone());
        borders.push(call("Line", vec![Expr::List(closed.into())]));
        country.push(call("Polygon", vec![Expr::List(pts.into())]));
      }
    }
    if country.len() > 1 {
      primitives.push(Expr::List(country.into()));
    }
  }
  if let Some(style) = &options.borders {
    primitives.push(styled(style, borders));
  }
  if let Some(style) = &options.frame
    && let Some(first) = outline.first()
  {
    let mut closed = outline.clone();
    closed.push(first.clone());
    primitives.push(styled(
      style,
      vec![call("Line", vec![Expr::List(closed.into())])],
    ));
  }
  Ok(call(
    "Graphics",
    vec![
      Expr::List(primitives.into()),
      Expr::Rule {
        pattern: Box::new(Expr::Identifier("AspectRatio".to_string())),
        replacement: Box::new(Expr::Identifier("Automatic".to_string())),
      },
    ],
  ))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn longitude_turn_shifts_longitudes() {
    let (lat, lon) = rotate([0.0, 30.0, 0.0], 10.0, 50.0);
    assert!((lat - 10.0).abs() < 1e-12 && (lon - 20.0).abs() < 1e-12);
  }

  #[test]
  fn tilt_moves_the_center_to_the_origin() {
    let (lat, lon) = rotate([40.0, 20.0, 0.0], 40.0, 20.0);
    assert!(lat.abs() < 1e-9 && lon.abs() < 1e-9);
  }

  #[test]
  fn a_ring_across_the_edge_shows_on_both_sides() {
    let options = Options {
      rotation: [0.0, 0.0, 0.0],
      ..Options::default()
    };
    let ring: Ring =
      vec![(170.0, 0.0), (190.0, 0.0), (190.0, 10.0), (170.0, 10.0)];
    let pieces = turned_pieces(&ring, &options);
    assert_eq!(pieces.len(), 2);
    for piece in pieces {
      assert!(
        piece
          .iter()
          .all(|&(lon, _)| (-180.0..=180.0).contains(&lon))
      );
    }
  }
}
