//! The legacy `WorldPlot\`` package (Wolfram Language 2–5), which
//! Demonstrations written before `CountryData` and `GeoGraphics` still load.
//!
//! `WorldPlot[{countries, shading}, opts]` draws each country of a list of
//! names as `Tooltip[{shading[name], {piece, …}}, name]`, one piece per
//! landmass (`{}` when it lies outside `WorldRange`, a `Polygon` or a list of
//! them when the range or the date line cuts it). The outlines are the
//! Natural Earth 1:110m countries Woxi also uses for `GeoGraphics`.
//!
//! As in the package, positions are handed to the projection in minutes of
//! arc, `projection[lat, lon]`, which gives the planar `{x, y}` point. Before
//! projecting, the globe is turned by `WorldRotation -> {lat, lon, rot}` (the
//! point `{lat, lon}` comes to the center and the globe then turns `rot`
//! degrees about it) and cut to `WorldRange -> {{latmin, latmax}, {lonmin,
//! lonmax}}` (in degrees).

use crate::InterpreterError;
use crate::evaluator::evaluate_expr_to_expr;
use crate::functions::math_ast::try_eval_to_f64;
use crate::helpers::{call, call1, rule_expr, str_expr};
use crate::syntax::Expr;

const CTX: &str = "WorldPlot`";

/// The symbols the package exports that Woxi implements, created when it is
/// loaded so their bare names read as the package's.
pub const EXPORTS: &[&str] = &[
  "Equirectangular",
  "RandomColors",
  "RandomGrays",
  "World",
  "WorldBackground",
  "WorldFrame",
  "WorldGrid",
  "WorldPlot",
  "WorldProjection",
  "WorldRange",
  "WorldRotation",
];

/// Called when the package is loaded: `World` is the list of every country.
pub fn on_load() {
  let names: Vec<Expr> = crate::functions::geographics::world_country_names()
    .into_iter()
    .map(str_expr)
    .collect();
  crate::ENV.with(|e| {
    e.borrow_mut().insert(
      format!("{CTX}World"),
      crate::StoredValue::ExprVal(Expr::List(names.into())),
    );
  });
}

/// Dispatch for `WorldPlot\`name[args]`; `None` for other names.
pub fn world_plot_ast(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let short = name.strip_prefix(CTX)?;
  let result = match (short, args) {
    ("WorldPlot", [_, ..]) => world_plot(args),
    ("Equirectangular", [lat, lon]) => {
      Ok(Some(Expr::List(vec![lon.clone(), lat.clone()].into())))
    }
    ("RandomGrays", [_]) => {
      evaluate_expr_to_expr(&call1("GrayLevel", call("RandomReal", vec![])))
        .map(Some)
    }
    ("RandomColors", [_]) => evaluate_expr_to_expr(&call(
      "RGBColor",
      vec![
        call("RandomReal", vec![]),
        call("RandomReal", vec![]),
        call("RandomReal", vec![]),
      ],
    ))
    .map(Some),
    _ => return None,
  };
  Some(
    result
      .map(|r| r.unwrap_or_else(|| crate::helpers::unevaluated(name, args))),
  )
}

/// `opts` flattened (nested option lists are spliced in), or `None` if some
/// entry is not a rule.
fn flat_options(opts: &[Expr]) -> Option<Vec<Expr>> {
  let mut out = Vec::new();
  for o in opts {
    match o {
      Expr::List(items) => out.extend(flat_options(items)?),
      _ if crate::evaluator::dispatch::list_operations::as_rule(o)
        .is_some() =>
      {
        out.push(o.clone());
      }
      _ => return None,
    }
  }
  Some(out)
}

fn short_name(e: &Expr) -> Option<&str> {
  match e {
    Expr::Identifier(n) => Some(n.rsplit('`').next().unwrap_or(n)),
    _ => None,
  }
}

/// The value given for option `name` (in any context).
fn option<'a>(opts: &'a [Expr], name: &str) -> Option<&'a Expr> {
  opts.iter().find_map(|o| {
    crate::evaluator::dispatch::list_operations::as_rule(o)
      .filter(|(k, _)| short_name(k) == Some(name))
      .map(|(_, v)| v)
  })
}

fn is_named(e: Option<&Expr>, names: &[&str]) -> bool {
  e.and_then(short_name).is_some_and(|n| names.contains(&n))
}

fn numbers(e: &Expr) -> Option<Vec<f64>> {
  let Expr::List(items) = e else { return None };
  items.iter().map(try_eval_to_f64).collect()
}

/// A position on the globe: `(lon, lat)` in degrees.
type LonLat = (f64, f64);

/// How the globe is turned before it is projected.
struct Rotation {
  lat: f64,
  lon: f64,
  rot: f64,
}

impl Rotation {
  fn apply(&self, (lon, lat): LonLat) -> LonLat {
    if self.lat == 0.0 && self.rot == 0.0 {
      return (wrap_lon(lon - self.lon), lat);
    }
    let (lon, lat) = ((lon - self.lon).to_radians(), lat.to_radians());
    let (x, y, z) = (lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin());
    // Bring latitude `self.lat` on the central meridian to the equator ...
    let a = self.lat.to_radians();
    let (x, z) = (x * a.cos() + z * a.sin(), z * a.cos() - x * a.sin());
    // ... then turn about the axis through the center.
    let c = self.rot.to_radians();
    let (y, z) = (y * c.cos() - z * c.sin(), y * c.sin() + z * c.cos());
    (
      y.atan2(x).to_degrees(),
      z.clamp(-1.0, 1.0).asin().to_degrees(),
    )
  }
}

fn wrap_lon(lon: f64) -> f64 {
  let w = (lon + 180.0).rem_euclid(360.0) - 180.0;
  if w == -180.0 && lon > 0.0 { 180.0 } else { w }
}

/// The window of the globe that is drawn, in degrees.
#[derive(Clone, Copy)]
struct Range {
  lat: (f64, f64),
  lon: (f64, f64),
}

/// `ring` (closed or not) cut to `range`, split where it crosses the date
/// line: one ring per visible piece.
fn clip_ring(ring: &[LonLat], range: Range) -> Vec<Vec<LonLat>> {
  if ring.len() < 3 {
    return Vec::new();
  }
  // Unwrap the longitudes so the ring is continuous across the date line.
  let mut pts: Vec<LonLat> = Vec::with_capacity(ring.len() + 3);
  for &(lon, lat) in ring {
    let lon = match pts.last() {
      Some(&(prev, _)) => prev + wrap_lon(lon - prev),
      None => lon,
    };
    pts.push((lon, lat));
  }
  let (first, last) = (pts[0], pts[pts.len() - 1]);
  let end = last.0 + wrap_lon(first.0 - last.0);
  let winding = end - first.0;
  if winding.abs() > 180.0 {
    // The ring goes once around a pole (Antarctica): close it over the pole.
    let mean_lat = pts.iter().map(|p| p.1).sum::<f64>() / pts.len() as f64;
    let pole = if mean_lat < 0.0 { -90.0 } else { 90.0 };
    pts.push((end, first.1));
    pts.push((end, pole));
    pts.push((first.0, pole));
  }
  let (mn, mx) = pts
    .iter()
    .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), p| {
      (a.min(p.0), b.max(p.0))
    });
  let lon_lo = range.lon.0.max(-180.0);
  let lon_hi = range.lon.1.min(180.0);
  let mut out = Vec::new();
  let k_lo = ((mn - 180.0) / 360.0).ceil() as i64;
  let k_hi = ((mx + 180.0) / 360.0).floor() as i64;
  for k in k_lo..=k_hi {
    let shift = 360.0 * k as f64;
    let shifted: Vec<LonLat> =
      pts.iter().map(|&(lon, lat)| (lon - shift, lat)).collect();
    let clipped = clip_to_box(shifted, (lon_lo, lon_hi), range.lat);
    if clipped.len() >= 3 && area(&clipped).abs() > 1e-12 {
      out.push(densify_box_edges(clipped, (lon_lo, lon_hi), range.lat));
    }
  }
  out
}

/// The signed area of a polygon (zero for a sliver along a window edge).
fn area(pts: &[LonLat]) -> f64 {
  let n = pts.len();
  (0..n)
    .map(|i| {
      let (a, b) = (pts[i], pts[(i + 1) % n]);
      a.0 * b.1 - b.0 * a.1
    })
    .sum::<f64>()
    / 2.0
}

/// Sutherland–Hodgman clipping of a polygon to a lon/lat box.
fn clip_to_box(
  mut pts: Vec<LonLat>,
  lon: (f64, f64),
  lat: (f64, f64),
) -> Vec<LonLat> {
  // (axis, bound, keep-below): axis 0 is longitude, 1 latitude.
  let edges = [
    (0, lon.0, false),
    (0, lon.1, true),
    (1, lat.0, false),
    (1, lat.1, true),
  ];
  for (axis, bound, below) in edges {
    if pts.is_empty() {
      break;
    }
    let coord = |p: &LonLat| if axis == 0 { p.0 } else { p.1 };
    let inside = |p: &LonLat| {
      if below {
        coord(p) <= bound
      } else {
        coord(p) >= bound
      }
    };
    let mut next = Vec::with_capacity(pts.len() + 4);
    for i in 0..pts.len() {
      let cur = pts[i];
      let prev = pts[(i + pts.len() - 1) % pts.len()];
      let crossing = || {
        let t = (bound - coord(&prev)) / (coord(&cur) - coord(&prev));
        let p = (prev.0 + t * (cur.0 - prev.0), prev.1 + t * (cur.1 - prev.1));
        if axis == 0 {
          (bound, p.1)
        } else {
          (p.0, bound)
        }
      };
      match (inside(&prev), inside(&cur)) {
        (true, true) => next.push(cur),
        (true, false) => next.push(crossing()),
        (false, true) => {
          next.push(crossing());
          next.push(cur);
        }
        (false, false) => {}
      }
    }
    pts = next;
  }
  pts
}

/// Points every degree along the parts of a clipped ring that follow the
/// box's edges, so they keep their shape under a curved projection.
fn densify_box_edges(
  pts: Vec<LonLat>,
  lon: (f64, f64),
  lat: (f64, f64),
) -> Vec<LonLat> {
  let on = |v: f64, b: f64| (v - b).abs() < 1e-9;
  let mut out = Vec::with_capacity(pts.len());
  for i in 0..pts.len() {
    let a = pts[i];
    let b = pts[(i + 1) % pts.len()];
    out.push(a);
    let along_edge = (on(a.0, lon.0) && on(b.0, lon.0))
      || (on(a.0, lon.1) && on(b.0, lon.1))
      || (on(a.1, lat.0) && on(b.1, lat.0))
      || (on(a.1, lat.1) && on(b.1, lat.1));
    if along_edge {
      let steps = (a.0 - b.0).abs().max((a.1 - b.1).abs()).floor() as usize;
      for s in 1..steps {
        let t = s as f64 / steps as f64;
        out.push((a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1)));
      }
    }
  }
  out
}

/// Positions every degree from `a` to `b` (both included).
fn sampled(a: LonLat, b: LonLat) -> Vec<LonLat> {
  let steps = ((a.0 - b.0).abs().max((a.1 - b.1).abs()).ceil() as usize).max(1);
  (0..=steps)
    .map(|s| {
      let t = s as f64 / steps as f64;
      (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1))
    })
    .collect()
}

/// Collects the positions to project, so the projection is applied to all of
/// them in one evaluation.
#[derive(Default)]
struct Batch {
  points: Vec<LonLat>,
}

impl Batch {
  fn add(&mut self, pts: &[LonLat]) -> std::ops::Range<usize> {
    let start = self.points.len();
    self.points.extend_from_slice(pts);
    start..self.points.len()
  }

  /// The projected points, or `None` when the projection does not give a
  /// numeric `{x, y}` for every position.
  fn project(&self, projection: Option<&Expr>) -> Option<Vec<(f64, f64)>> {
    let builtin = projection.is_none_or(
      |p| matches!(p, Expr::Identifier(n) if n == "WorldPlot`Equirectangular"),
    );
    if builtin {
      return Some(
        self
          .points
          .iter()
          .map(|&(lon, lat)| (lon * 60.0, lat * 60.0))
          .collect(),
      );
    }
    let args: Vec<Expr> = self
      .points
      .iter()
      .map(|&(lon, lat)| {
        Expr::List(vec![Expr::Real(lat * 60.0), Expr::Real(lon * 60.0)].into())
      })
      .collect();
    let mapped = evaluate_expr_to_expr(&call(
      "Apply",
      vec![
        projection?.clone(),
        Expr::List(args.into()),
        Expr::List(vec![Expr::Integer(1)].into()),
      ],
    ))
    .ok()?;
    let Expr::List(items) = &mapped else {
      return None;
    };
    items
      .iter()
      .map(|e| match numbers(e)?.as_slice() {
        [x, y] => Some((*x, *y)),
        _ => None,
      })
      .collect()
  }
}

fn point_list(pts: &[(f64, f64)]) -> Expr {
  Expr::List(
    pts
      .iter()
      .map(|&(x, y)| Expr::List(vec![Expr::Real(x), Expr::Real(y)].into()))
      .collect::<Vec<_>>()
      .into(),
  )
}

/// One country: its name, its color (if shaded) and, per landmass, the
/// projected-point ranges of its visible pieces.
struct CountryPlan {
  name: String,
  color: Option<Expr>,
  landmasses: Vec<Vec<std::ops::Range<usize>>>,
}

/// `WorldPlot[countries | {countries, shading}, opts]`.
fn world_plot(args: &[Expr]) -> Result<Option<Expr>, InterpreterError> {
  let (data, opts) = args.split_first().expect("non-empty");
  let Some(opts) = flat_options(opts) else {
    return Ok(None);
  };
  let names_of = |e: &Expr| -> Option<Vec<String>> {
    let Expr::List(items) = e else { return None };
    items
      .iter()
      .map(|n| match n {
        Expr::String(s) => Some(s.clone()),
        _ => None,
      })
      .collect()
  };
  let (names, shading) = match data {
    Expr::List(items) if items.len() == 2 && names_of(&items[0]).is_some() => {
      (names_of(&items[0]).unwrap_or_default(), Some(&items[1]))
    }
    _ => match names_of(data) {
      Some(names) => (names, None),
      None => return Ok(None),
    },
  };

  let rotation = match option(&opts, "WorldRotation").map(numbers) {
    None => Rotation {
      lat: 0.0,
      lon: 0.0,
      rot: 0.0,
    },
    Some(Some(v)) if v.len() == 3 => Rotation {
      lat: v[0],
      lon: v[1],
      rot: v[2],
    },
    Some(_) => return Ok(None),
  };
  let range = match option(&opts, "WorldRange") {
    None => Range {
      lat: (-90.0, 90.0),
      lon: (-180.0, 180.0),
    },
    Some(Expr::List(rows)) if rows.len() == 2 => {
      match (numbers(&rows[0]), numbers(&rows[1])) {
        (Some(la), Some(lo)) if la.len() == 2 && lo.len() == 2 => Range {
          lat: (la[0].min(la[1]), la[0].max(la[1])),
          lon: (lo[0].min(lo[1]), lo[0].max(lo[1])),
        },
        _ => return Ok(None),
      }
    }
    Some(_) => return Ok(None),
  };

  let mut batch = Batch::default();
  let mut countries = Vec::with_capacity(names.len());
  for name in names {
    let Some(rings) = crate::functions::geographics::named_country_rings(&name)
    else {
      continue;
    };
    let landmasses = rings
      .iter()
      .map(|ring| {
        let turned: Vec<LonLat> = ring
          .iter()
          .map(|&(lon, lat)| rotation.apply((lon as f64, lat as f64)))
          .collect();
        clip_ring(&turned, range)
          .iter()
          .map(|piece| batch.add(piece))
          .collect()
      })
      .collect();
    let color = match shading {
      Some(f) => Some(evaluate_expr_to_expr(&Expr::CurriedCall {
        func: Box::new(f.clone()),
        args: vec![str_expr(&name)],
      })?),
      None => None,
    };
    countries.push(CountryPlan {
      name,
      color,
      landmasses,
    });
  }

  // The outline of the window, drawn around (or filled behind) the map.
  let (lo, hi) = (range.lon.0.max(-180.0), range.lon.1.min(180.0));
  let (south, north) = range.lat;
  let mut outline: Vec<LonLat> = Vec::new();
  for (a, b) in [
    ((lo, south), (hi, south)),
    ((hi, south), (hi, north)),
    ((hi, north), (lo, north)),
    ((lo, north), (lo, south)),
  ] {
    let mut side = sampled(a, b);
    side.pop();
    outline.extend(side);
  }
  outline.push((lo, south));
  let background = option(&opts, "WorldBackground")
    .filter(|b| !is_named(Some(b), &["None", "Automatic"]))
    .map(|b| (b.clone(), batch.add(&outline)));
  let frame = (!is_named(option(&opts, "WorldFrame"), &["None", "False"]))
    .then(|| batch.add(&outline));

  // Meridians and parallels every `WorldGrid` degrees (30 by default).
  let grid_step = match option(&opts, "WorldGrid") {
    None => Some(30.0),
    Some(g) if is_named(Some(g), &["None", "False"]) => None,
    Some(g) => match try_eval_to_f64(g) {
      Some(s) if s > 0.0 => Some(s),
      _ => return Ok(None),
    },
  };
  let mut grid = Vec::new();
  if let Some(step) = grid_step {
    let multiples = |a: f64, b: f64| {
      let first = (a / step).ceil() as i64;
      let last = (b / step).floor() as i64;
      (first..=last).map(move |k| k as f64 * step)
    };
    for lon in multiples(lo, hi) {
      grid.push(batch.add(&sampled((lon, south), (lon, north))));
    }
    for lat in multiples(south, north) {
      grid.push(batch.add(&sampled((lo, lat), (hi, lat))));
    }
  }

  let Some(projected) = batch.project(option(&opts, "WorldProjection")) else {
    return Ok(None);
  };
  let pts = |r: &std::ops::Range<usize>| point_list(&projected[r.clone()]);

  let mut behind = Vec::new();
  if let Some((color, r)) = &background {
    behind.push(Expr::List(
      vec![color.clone(), call1("Polygon", pts(r))].into(),
    ));
  }
  behind.extend(grid.iter().map(|r| call1("Line", pts(r))));

  let shapes: Vec<Expr> = countries
    .iter()
    .map(|c| {
      let pieces: Vec<Expr> = c
        .landmasses
        .iter()
        .map(|ranges| {
          let mut drawn: Vec<Expr> = ranges
            .iter()
            .map(|r| {
              if let Some(_) = c.color {
                call1("Polygon", pts(r))
              } else {
                let mut ring = projected[r.clone()].to_vec();
                ring.push(ring[0]);
                call1("Line", point_list(&ring))
              }
            })
            .collect();
          match drawn.len() {
            1 => drawn.pop().unwrap_or_else(|| Expr::List(vec![].into())),
            _ => Expr::List(drawn.into()),
          }
        })
        .collect();
      let mut styled = Vec::new();
      if let Some(color) = &c.color {
        styled.push(color.clone());
      }
      styled.push(Expr::List(pieces.into()));
      call(
        "Tooltip",
        vec![Expr::List(styled.into()), str_expr(&c.name)],
      )
    })
    .collect();

  let in_front: Vec<Expr> =
    frame.iter().map(|r| call1("Line", pts(r))).collect();

  let mut graphics_opts: Vec<Expr> = opts
    .iter()
    .filter(|o| {
      crate::evaluator::dispatch::list_operations::as_rule(o)
        .and_then(|(k, _)| short_name(k))
        .is_none_or(|n| !n.starts_with("World"))
    })
    .cloned()
    .collect();
  if option(&graphics_opts, "AspectRatio").is_none() {
    graphics_opts.push(rule_expr(
      Expr::Identifier("AspectRatio".into()),
      Expr::Identifier("Automatic".into()),
    ));
  }
  let mut gargs = vec![Expr::List(
    vec![
      Expr::List(behind.into()),
      Expr::List(shapes.into()),
      Expr::List(in_front.into()),
    ]
    .into(),
  )];
  gargs.extend(graphics_opts);
  Ok(Some(call("Graphics", gargs)))
}

#[cfg(test)]
mod tests {
  use super::*;

  fn full() -> Range {
    Range {
      lat: (-90.0, 90.0),
      lon: (-180.0, 180.0),
    }
  }

  #[test]
  fn ring_across_the_date_line_is_split() {
    let ring = [(170.0, 0.0), (-170.0, 0.0), (-170.0, 10.0), (170.0, 10.0)];
    let pieces = clip_ring(&ring, full());
    assert_eq!(pieces.len(), 2);
    for piece in &pieces {
      let (mn, mx) = piece
        .iter()
        .fold((f64::MAX, f64::MIN), |(a, b), p| (a.min(p.0), b.max(p.0)));
      assert!(mx - mn <= 10.0 + 1e-9, "{piece:?}");
    }
  }

  #[test]
  fn ring_around_the_pole_is_closed_over_it() {
    let ring: Vec<LonLat> =
      (0..36).map(|k| (-180.0 + 10.0 * k as f64, -70.0)).collect();
    let pieces = clip_ring(&ring, full());
    assert_eq!(pieces.len(), 1);
    assert!(pieces[0].iter().any(|p| p.1 == -90.0));
  }

  #[test]
  fn rotation_about_the_axis_shifts_longitudes() {
    let r = Rotation {
      lat: 0.0,
      lon: 30.0,
      rot: 0.0,
    };
    assert_eq!(r.apply((40.0, 10.0)), (10.0, 10.0));
    assert_eq!(r.apply((-170.0, 0.0)), (160.0, 0.0));
    let tilted = Rotation {
      lat: 90.0,
      lon: 0.0,
      rot: 0.0,
    };
    let (_, lat) = tilted.apply((0.0, 90.0));
    assert!(lat.abs() < 1e-9);
  }
}
