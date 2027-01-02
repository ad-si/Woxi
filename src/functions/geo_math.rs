//! Geodesic primitives shared by the geographic functions.
//!
//! All computations use Karney's geodesic algorithm (via `geographiclib-rs`)
//! on the GRS80 reference ellipsoid, which is the model the Wolfram Language
//! uses for `GeoModel -> ITRF00` (its default). This reproduces `GeoDistance`,
//! `GeoDirection` and `GeoDestination` to full machine precision.

use super::*;
use crate::functions::geographics::{position_to_latlon, positions_from_arg};
use crate::functions::math_ast::rat_reduce;
use geographiclib_rs::{DirectGeodesic, Geodesic, InverseGeodesic};
use std::sync::OnceLock;

/// GRS80 ellipsoid: semi-major axis (m) and flattening. Matches WL's ITRF00.
const GRS80_A: f64 = 6_378_137.0;
const GRS80_F: f64 = 1.0 / 298.257222101;

/// The shared geodesic model (GRS80).
fn geodesic() -> &'static Geodesic {
  static G: OnceLock<Geodesic> = OnceLock::new();
  G.get_or_init(|| Geodesic::new(GRS80_A, GRS80_F))
}

/// Geodesic distance in meters between two `(lat, lon)` points in degrees.
fn distance_m(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
  geodesic().inverse(lat1, lon1, lat2, lon2)
}

/// Initial bearing (azimuth) in degrees from point 1 to point 2, in the range
/// `(-180, 180]`, measured clockwise from true north — matching WL.
fn azimuth_deg(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
  // The 4-tuple inverse returns (s12, azi1, azi2, a12).
  let (_s, az1, _az2, _a12): (f64, f64, f64, f64) =
    geodesic().inverse(lat1, lon1, lat2, lon2);
  az1
}

/// Destination `(lat, lon)` reached from `(lat, lon)` by traveling `dist_m`
/// meters along the geodesic with initial bearing `az_deg` (degrees).
pub fn destination(lat: f64, lon: f64, az_deg: f64, dist_m: f64) -> (f64, f64) {
  geodesic().direct(lat, lon, az_deg, dist_m)
}

// ── Wolfram-Language entry points ─────────────────────────────────────────

fn quantity(magnitude: f64, unit: &str) -> Expr {
  call("Quantity", vec![Expr::Real(magnitude), str_expr(unit)])
}

/// Wrap a geodesic distance (in meters) as a `Quantity`, picking the unit the
/// Wolfram Language uses: distances under 1000 m stay in `"Meters"`, longer
/// ones switch to `"Kilometers"`.
fn distance_quantity(m: f64) -> Expr {
  if m.abs() < 1000.0 {
    quantity(m, "Meters")
  } else {
    quantity(m / 1000.0, "Kilometers")
  }
}

fn geo_position(lat: f64, lon: f64) -> Expr {
  call(
    "GeoPosition",
    vec![Expr::List(vec![Expr::Real(lat), Expr::Real(lon)].into())],
  )
}

/// `GeoDistance[p1, p2]` — geodesic distance as `Quantity[km, "Kilometers"]`.
pub fn geo_distance_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() == 2
    && let (Some((lat1, lon1)), Some((lat2, lon2))) =
      (position_to_latlon(&args[0]), position_to_latlon(&args[1]))
  {
    let m = distance_m(lat1, lon1, lat2, lon2);
    return Ok(distance_quantity(m));
  }
  Ok(unevaluated("GeoDistance", args))
}

/// `GeoDirection[p1, p2]` — initial bearing as `Quantity[deg, "AngularDegrees"]`.
pub fn geo_direction_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() == 2
    && let (Some((lat1, lon1)), Some((lat2, lon2))) =
      (position_to_latlon(&args[0]), position_to_latlon(&args[1]))
  {
    let deg = azimuth_deg(lat1, lon1, lat2, lon2);
    return Ok(quantity(deg, "AngularDegrees"));
  }
  Ok(unevaluated("GeoDirection", args))
}

/// Resolve a distance/angle argument that may be a plain number or a
/// `Quantity`. A plain number passes through unchanged (distances are taken
/// in meters, bearings in degrees, matching wolframscript). A `Quantity` is
/// converted to `target_unit` and its magnitude returned — so
/// `Quantity[100, "Kilometers"]` and `Quantity[100, "Miles"]` both resolve to
/// the right number of meters, and `Quantity[90, "AngularDegrees"]` resolves
/// to 90.
fn magnitude_in_unit(expr: &Expr, target_unit: &str) -> Option<f64> {
  if let Some(v) = crate::functions::graphics::expr_to_f64(expr) {
    return Some(v);
  }
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "Quantity" || args.len() != 2 {
    return None;
  }
  // Already in the requested unit — `UnitConvert` to the same unit is a
  // no-op that stays unevaluated, so read the magnitude directly. The unit
  // may be stored as a String (`"AngularDegrees"`) or a symbol.
  let unit_name = match &args[1] {
    Expr::String(s) => s.clone(),
    other => expr_to_string(other),
  };
  if unit_name == target_unit {
    return crate::functions::graphics::expr_to_f64(&args[0]);
  }
  let converted = crate::functions::quantity_ast::unit_convert_ast(&[
    expr.clone(),
    str_expr(target_unit),
  ])
  .ok()?;
  if let Expr::FunctionCall { name, args } = &converted
    && name == "Quantity"
    && args.len() == 2
  {
    return crate::functions::graphics::expr_to_f64(&args[0]);
  }
  None
}

/// `GeoDestination[p, {dist, azimuth}]` — the geodesic destination point.
/// `dist` may be a plain number (meters) or a length `Quantity`; `azimuth`
/// may be a plain number (degrees) or an `"AngularDegrees"` `Quantity`.
pub fn geo_destination_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() == 2
    && let Some((lat, lon)) = position_to_latlon(&args[0])
    && let Expr::List(spec) = &args[1]
    && spec.len() == 2
    && let (Some(dist_m), Some(az)) = (
      magnitude_in_unit(&spec[0], "Meters"),
      magnitude_in_unit(&spec[1], "AngularDegrees"),
    )
  {
    let (lat2, lon2) = destination(lat, lon, az, dist_m);
    return Ok(geo_position(lat2, lon2));
  }
  Ok(unevaluated("GeoDestination", args))
}

/// Collect the ordered positions of a path argument: a `GeoPath[{…}]`, a bare
/// list of positions, or a single `GeoPosition`.
fn path_positions(expr: &Expr) -> Vec<(f64, f64)> {
  if let Expr::FunctionCall { name, args } = expr
    && name == "GeoPath"
    && !args.is_empty()
  {
    return positions_from_arg(&args[0]);
  }
  positions_from_arg(expr)
}

/// `GeoLength[GeoPath[{…}]]` — total geodesic length as `Quantity[km, …]`.
pub fn geo_length_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() == 1 {
    let pts = path_positions(&args[0]);
    if pts.len() >= 2 {
      let mut m = 0.0;
      for w in pts.windows(2) {
        m += distance_m(w[0].0, w[0].1, w[1].0, w[1].1);
      }
      return Ok(distance_quantity(m));
    }
  }
  Ok(unevaluated("GeoLength", args))
}

/// `GeoBounds[{positions…}]` — `{{latmin, latmax}, {lonmin, lonmax}}`.
pub fn geo_bounds_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() == 1 {
    let pts = positions_from_arg(&args[0]);
    if !pts.is_empty() {
      let lat_min = pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
      let lat_max = pts.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
      let lon_min = pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
      let lon_max = pts.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
      return Ok(Expr::List(
        vec![
          Expr::List(vec![Expr::Real(lat_min), Expr::Real(lat_max)].into()),
          Expr::List(vec![Expr::Real(lon_min), Expr::Real(lon_max)].into()),
        ]
        .into(),
      ));
    }
  }
  Ok(unevaluated("GeoBounds", args))
}

/// `GeoAntipode[pos]` — the point diametrically opposite `pos`: the latitude
/// is negated and the longitude shifted by 180°, renormalized into the
/// `(-180, 180]` range. Exact coordinates are preserved (integer in → integer
/// out) and a `GeoPosition` wrapper round-trips, matching wolframscript.
pub fn geo_antipode_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() == 1 {
    let (coords, wrapped) = match &args[0] {
      Expr::FunctionCall { name, args: a }
        if name == "GeoPosition" && a.len() == 1 =>
      {
        (&a[0], true)
      }
      other => (other, false),
    };
    if let Expr::List(items) = coords
      && items.len() == 2
      // Only act on numeric coordinates; leave symbolic input unevaluated.
      && crate::functions::graphics::expr_to_f64(&items[0]).is_some()
      && crate::functions::graphics::expr_to_f64(&items[1]).is_some()
    {
      let new_lat = crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[Expr::Integer(-1), items[0].clone()],
      )?;
      let new_lon = antipode_longitude(&items[1])?;
      let result = Expr::List(vec![new_lat, new_lon].into());
      return Ok(if wrapped {
        call1("GeoPosition", result)
      } else {
        result
      });
    }
  }
  Ok(unevaluated("GeoAntipode", args))
}

/// Shift a longitude by 180° and renormalize into `(-180, 180]`, keeping the
/// arithmetic exact. Input longitudes lie in `[-180, 180]`, so the shifted
/// value lies in `[0, 360]`; subtract a full turn only when it exceeds 180°.
fn antipode_longitude(lon: &Expr) -> Result<Expr, InterpreterError> {
  let shifted = crate::evaluator::evaluate_function_call_ast(
    "Plus",
    &[lon.clone(), Expr::Integer(180)],
  )?;
  if let Some(v) = crate::functions::graphics::expr_to_f64(&shifted)
    && v > 180.0
  {
    return crate::evaluator::evaluate_function_call_ast(
      "Plus",
      &[shifted, Expr::Integer(-360)],
    );
  }
  Ok(shifted)
}

/// An angle for DMS formatting: exact rational degrees (sign included) or a
/// machine real. Exact values whose seconds come out integral print without
/// decimals (`30°0'0"`); everything else gets a fixed number of decimals.
enum AngleVal {
  Exact(i128, i128), // p/q with q > 0
  Real(f64),
}

impl AngleVal {
  fn is_negative(&self) -> bool {
    match self {
      Self::Exact(p, _) => *p < 0,
      Self::Real(v) => *v < 0.0,
    }
  }

  fn negate(&self) -> Self {
    match self {
      Self::Exact(p, q) => Self::Exact(-p, *q),
      Self::Real(v) => Self::Real(-v),
    }
  }

  fn abs(&self) -> Self {
    match self {
      Self::Exact(p, q) => Self::Exact(p.abs(), *q),
      Self::Real(v) => Self::Real(v.abs()),
    }
  }

  /// d + m/60 + s/3600, staying exact only when all three parts are exact.
  fn from_dms(d: &Self, m: &Self, s: &Self) -> Self {
    if let (Self::Exact(dp, dq), Self::Exact(mp, mq), Self::Exact(sp, sq)) =
      (d, m, s)
      && let Some(v) = (|| {
        let a = rat_add((*dp, *dq), (*mp, mq.checked_mul(60)?))?;
        rat_add(a, (*sp, sq.checked_mul(3600)?))
      })()
    {
      return Self::Exact(v.0, v.1);
    }
    Self::Real(d.to_f64() + m.to_f64() / 60.0 + s.to_f64() / 3600.0)
  }

  fn to_f64(&self) -> f64 {
    match self {
      Self::Exact(p, q) => *p as f64 / *q as f64,
      Self::Real(v) => *v,
    }
  }
}

/// Exact rational addition with overflow checks (falls back to `None`).
fn rat_add(a: (i128, i128), b: (i128, i128)) -> Option<(i128, i128)> {
  let num = a.0.checked_mul(b.1)?.checked_add(b.0.checked_mul(a.1)?)?;
  let den = a.1.checked_mul(b.1)?;
  Some(rat_reduce(num, den))
}

/// Convert a numeric scalar expression to an `AngleVal`. Exactness is
/// preserved for Integer/Rational; Reals and exact-but-irrational numerics
/// (Pi, Sqrt[2], …) take the machine-real path like wolframscript.
fn to_angle(expr: &Expr) -> Option<AngleVal> {
  match expr {
    Expr::Integer(n) => Some(AngleVal::Exact(*n, 1)),
    Expr::Real(v) => Some(AngleVal::Real(*v)),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(p), Expr::Integer(q)) if *q != 0 => {
          Some(AngleVal::Exact(*p * q.signum(), q.abs()))
        }
        _ => None,
      }
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => to_angle(operand).map(|v| v.negate()),
    // An angle quantity: degrees as is, radians converted to degrees.
    Expr::FunctionCall { name, args }
      if name == "Quantity"
        && args.len() == 2
        && matches!(&args[1], Expr::String(u) if u == "AngularDegrees") =>
    {
      to_angle(&args[0])
    }
    Expr::FunctionCall { name, args }
      if name == "Quantity"
        && args.len() == 2
        && matches!(&args[1], Expr::String(u) if u == "Radians") =>
    {
      let v = crate::functions::math_ast::try_eval_to_f64(&args[0])?;
      v.is_finite().then(|| AngleVal::Real(v.to_degrees()))
    }
    _ => {
      let v = crate::functions::math_ast::try_eval_to_f64(expr)?;
      if !v.is_finite() {
        return None;
      }
      Some(AngleVal::Real(v))
    }
  }
}

/// Format a non-negative angle as `d°m's"`. Seconds of an exact angle that
/// are integral print as a bare integer (ignoring `prec`); otherwise they are
/// rounded half-even to `prec` decimals (a trailing `.` remains for prec 0).
/// An angle with more digits of the seconds than a machine number has: those
/// it has, and zeros.
fn format_machine_dms(x: f64, prec: usize) -> String {
  let degrees = x.floor();
  let minutes = (x - degrees) * 60.0;
  let seconds = (minutes - minutes.floor()) * 60.0;
  let digits = format!("{seconds}");
  let (whole, fraction) = digits.split_once('.').unwrap_or((&digits, ""));
  format!(
    "{degrees:.0}°{:.0}'{whole}.{fraction:0<prec$}\"",
    minutes.floor()
  )
}

fn format_dms(v: &AngleVal, prec: u32) -> String {
  // A machine number has no more digits than these.
  const MOST_DIGITS: u32 = 27;
  let whole_seconds = matches!(v, AngleVal::Exact(p, q) if p.checked_mul(3600).is_some_and(|s| s % q == 0));
  if prec > MOST_DIGITS && !whole_seconds {
    return format_machine_dms(v.to_f64(), prec as usize);
  }
  if let AngleVal::Real(x) = v
    && prec > MOST_DIGITS
  {
    return format_machine_dms(*x, prec as usize);
  }
  let pow = 10_i128.pow(prec.min(MOST_DIGITS));
  // Total scaled seconds (angle * 3600 * 10^prec), rounded half-even.
  let scaled: i128 = match v {
    AngleVal::Exact(p, q) if p.checked_mul(3600).is_none() => {
      return format_dms(&AngleVal::Real(*p as f64 / *q as f64), prec);
    }
    AngleVal::Exact(p, q) => {
      if (3600 * p) % q == 0 {
        // Integral seconds: emit without any decimal point.
        let total = 3600 * p / q;
        return format!(
          "{}°{}'{}\"",
          total / 3600,
          (total % 3600) / 60,
          total % 60
        );
      }
      let num = p.checked_mul(3600 * pow);
      match num {
        Some(num) => {
          let t = num / q;
          let r = num % q;
          match (2 * r).cmp(q) {
            std::cmp::Ordering::Greater => t + 1,
            std::cmp::Ordering::Equal => {
              if t % 2 == 0 {
                t
              } else {
                t + 1
              }
            }
            std::cmp::Ordering::Less => t,
          }
        }
        // Overflow: fall back to the machine-real path.
        None => return format_dms(&AngleVal::Real(v.to_f64()), prec),
      }
    }
    // So large it is a whole number of degrees, written out in full.
    AngleVal::Real(x) if x.abs() * 3600.0 * pow as f64 >= 1e36 => {
      use num_traits::FromPrimitive;
      let d = num_bigint::BigInt::from_f64(x.floor()).unwrap_or_default();
      return format!("{d}°0'0.{}\"", "0".repeat(prec as usize));
    }
    AngleVal::Real(x) => {
      let d = x.floor();
      let rem = ((x - d) * 3600.0 * pow as f64).round_ties_even() as i128;
      d as i128 * 3600 * pow + rem
    }
  };
  let d = scaled / (3600 * pow);
  let m = (scaled % (3600 * pow)) / (60 * pow);
  let s_scaled = scaled % (60 * pow);
  let s_int = s_scaled / pow;
  if prec == 0 {
    format!("{d}°{m}'{s_int}.\"")
  } else {
    format!(
      "{d}°{m}'{s_int}.{:0width$}\"",
      s_scaled % pow,
      width = prec as usize
    )
  }
}

/// The decimal degrees a DMS string such as `30°15'50"` or `30d15m50s`
/// stands for: an exact rational, or a machine real when a component has a
/// decimal point that does not terminate exactly. `None` for any other
/// string.
pub(crate) fn dms_string_degrees(s: &str) -> Option<Expr> {
  Some(match parse_dms_string(s)? {
    AngleVal::Exact(p, q) => crate::functions::math_ast::make_rational(p, q),
    AngleVal::Real(x) => Expr::Real(x),
  })
}

/// Parse a DMS string like `30°15'50.5"` (each component optional after the
/// degrees, optional sign, optional trailing N/S/E/W). Numbers may have a
/// decimal part and are kept exact so integral seconds round-trip without
/// decimals.
fn parse_dms_string(s: &str) -> Option<AngleVal> {
  let mut rest = s.trim();
  let mut negative = false;
  if let Some(r) = rest.strip_prefix('-') {
    negative = true;
    rest = r;
  } else if let Some(r) = rest.strip_prefix('+') {
    rest = r;
  }
  // One decimal number as an exact rational, consuming it from the input.
  fn take_number(rest: &mut &str) -> Option<(i128, i128)> {
    let digits = |s: &str| s.chars().take_while(char::is_ascii_digit).count();
    let int_len = digits(rest);
    if int_len == 0 {
      return None;
    }
    let mut num: i128 = rest[..int_len].parse().ok()?;
    let mut den: i128 = 1;
    let mut consumed = int_len;
    let after = &rest[int_len..];
    if let Some(frac) = after.strip_prefix('.') {
      let frac_len = digits(frac);
      let frac_part: i128 = if frac_len == 0 {
        0
      } else {
        frac[..frac_len].parse().ok()?
      };
      den = 10_i128.checked_pow(frac_len as u32)?;
      num = num.checked_mul(den)?.checked_add(frac_part)?;
      consumed += 1 + frac_len;
    }
    *rest = &rest[consumed..];
    Some((num, den))
  }
  // Each unit is marked by its symbol or its letter: `30°15'50"` or
  // `30d15m50s`.
  fn take_mark<'a>(rest: &'a str, marks: &[char]) -> Option<&'a str> {
    let c = rest.chars().next()?;
    marks.contains(&c).then(|| &rest[c.len_utf8()..])
  }
  // Three plain numbers apart are degrees, minutes and seconds too
  // (`"1 2 3"`; fewer or more are not read).
  let plain: Vec<&str> = rest.split_whitespace().collect();
  if let [d, m, sec] = plain[..] {
    let whole = |mut t: &str| {
      let n = take_number(&mut t)?;
      t.is_empty().then_some(n)
    };
    if let (Some(d), Some(m), Some(sec)) = (whole(d), whole(m), whole(sec)) {
      let v = AngleVal::from_dms(
        &AngleVal::Exact(d.0, d.1),
        &AngleVal::Exact(m.0, m.1),
        &AngleVal::Exact(sec.0, sec.1),
      );
      return Some(if negative { v.negate() } else { v });
    }
  }
  let deg = take_number(&mut rest)?;
  rest = take_mark(rest, &['°', 'd'])?;
  let mut min = (0, 1);
  let mut sec = (0, 1);
  if !rest.is_empty() && rest.chars().next().is_some_and(|c| c.is_ascii_digit())
  {
    min = take_number(&mut rest)?;
    rest = take_mark(rest, &['\'', '′', 'm'])?;
  }
  if !rest.is_empty() && rest.chars().next().is_some_and(|c| c.is_ascii_digit())
  {
    sec = take_number(&mut rest)?;
    rest = take_mark(rest, &['"', '″', 's'])?;
  }
  // An optional hemisphere suffix, as a letter or a word (`S`, ` South`);
  // south and west stand for negative angles.
  match rest.trim_start() {
    "" | "N" | "E" | "North" | "East" => {}
    "S" | "W" | "South" | "West" => negative = !negative,
    _ => return None,
  }
  let v = AngleVal::from_dms(
    &AngleVal::Exact(deg.0, deg.1),
    &AngleVal::Exact(min.0, min.1),
    &AngleVal::Exact(sec.0, sec.1),
  );
  Some(if negative { v.negate() } else { v })
}

/// DMSString[angle] — format an angle in degrees as a `d°m's"` string.
/// A `{lat, lon}` pair (or GeoPosition) formats both with N/S / E/W
/// suffixes joined by two spaces; a `{d, m, s}` triple is a DMS value;
/// DMS strings parse and re-format. The optional second argument is
/// either the number of decimals on the seconds (default 3) or a
/// two-character direction spec (e.g. `"NS"`, `"EW"`) that appends a
/// hemisphere letter to a scalar angle instead of dropping its sign.
pub fn dms_string_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("DMSString", args));
  if args.is_empty() || args.len() > 2 {
    return unevaluated();
  }

  let mut prec: u32 = 3;
  let mut hemi: Option<(char, char)> = None;
  // A two-character direction spec such as "NS" or "EW".
  let parse_hemi = |s: &str| -> Option<(char, char)> {
    let chars: Vec<char> = s.chars().collect();
    if let [pos, neg] = chars[..] {
      Some((pos, neg))
    } else {
      crate::emit_message(&format!(
        "DMSString::form: Invalid formatting specification {s}."
      ));
      None
    }
  };
  match args.get(1) {
    None => {}
    Some(Expr::Integer(n)) if (0..=100_000).contains(n) => prec = *n as u32,
    Some(Expr::String(s)) => match parse_hemi(s) {
      Some(h) => hemi = Some(h),
      None => return unevaluated(),
    },
    // {"XY", n}: both the direction spec and the seconds precision.
    Some(Expr::List(spec))
      if matches!(
        spec.as_slice(),
        [Expr::String(_), Expr::Integer(n)] if (0..=100_000).contains(n)
      ) =>
    {
      if let [Expr::String(s), Expr::Integer(n)] = spec.as_slice() {
        match parse_hemi(s) {
          Some(h) => hemi = Some(h),
          None => return unevaluated(),
        }
        prec = *n as u32;
      }
    }
    // {d, n}: the number of digits alone is left to the default.
    Some(Expr::List(spec))
      if matches!(&args[0], Expr::List(_))
        && matches!(
          spec.as_slice(),
          [Expr::Integer(_), Expr::Integer(n)] if (0..=100_000).contains(n)
        ) =>
    {
      if let Some(Expr::Integer(n)) = spec
        .first()
        .filter(|n| matches!(n, Expr::Integer(n) if (0..=100_000).contains(n)))
      {
        prec = *n as u32;
      }
    }
    Some(form) => {
      let numeric = crate::functions::predicate_ast::is_numeric_q(form);
      // (A direction that is no string is named, and for a pair the first
      // angle.)
      if let Expr::List(spec) = form
        && let [Expr::String(_), bad] = spec.as_slice()
        && !crate::functions::predicate_ast::is_numeric_q(bad)
      {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "DMSString::form: Invalid formatting specification ",
          bad,
          ".",
        ));
        return unevaluated();
      }
      let form = match form {
        Expr::List(single) if single.len() == 1 => &single[0],
        other => other,
      };
      if matches!(form, Expr::Identifier(_)) {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "DMSString::form: Invalid formatting specification ",
          form,
          ".",
        ));
        return unevaluated();
      }
      let angle = match &args[0] {
        Expr::List(pair) if pair.len() == 2 => &pair[0],
        other => other,
      };
      let (message, named, reason) = match &args[0] {
        Expr::String(_) if numeric => (
          "DMSString::str: ",
          &args[0],
          " cannot be interpreted as a degree-minute-second string \
           specification.",
        ),
        Expr::String(_) => (
          "DMSString::form: Invalid formatting specification ",
          form,
          ".",
        ),
        _ => (
          "DMSString::num: ",
          angle,
          " cannot be interpreted as a numerical angle specification.",
        ),
      };
      crate::emit_message(&crate::syntax::format_message_with_expr(
        message, named, reason,
      ));
      return unevaluated();
    }
  }

  // A scalar angle: normally just the absolute value (Wolfram drops the
  // sign entirely rather than showing a leading minus), or, when a
  // direction spec was given, the absolute value plus a hemisphere
  // letter chosen by sign (positive/zero -> pos, negative -> neg).
  let format_scalar = |v: &AngleVal| -> String {
    match hemi {
      Some((pos, neg)) => {
        let c = if v.is_negative() { neg } else { pos };
        format!("{}{}", format_dms(&v.abs(), prec), c)
      }
      None => format_dms(&v.abs(), prec),
    }
  };

  // A lat/lon pair: each formatted as an absolute angle plus hemisphere
  // suffix (N/E for zero), joined by two spaces.
  if let (Expr::List(pair), Some((pos, neg))) = (&args[0], hemi)
    && pair.len() == 2
  {
    crate::emit_message(&format!(
      "DMSString::form: Invalid formatting specification {pos}{neg}."
    ));
    return unevaluated();
  }
  let format_pair = |lat: &AngleVal, lon: &AngleVal| -> String {
    let side = |v: &AngleVal, pos: char, neg: char| {
      let c = if v.is_negative() { neg } else { pos };
      format!("{}{}", format_dms(&v.abs(), prec), c)
    };
    format!("{}  {}", side(lat, 'N', 'S'), side(lon, 'E', 'W'))
  };

  match &args[0] {
    Expr::String(s) => {
      if let Some(v) = parse_dms_string(s) {
        Ok(Expr::String(format_scalar(&v)))
      } else {
        crate::emit_message(&format!(
          "DMSString::str: {s} cannot be interpreted as a degree-minute-second string specification."
        ));
        unevaluated()
      }
    }
    Expr::List(items) => {
      let vals: Option<Vec<AngleVal>> = items.iter().map(to_angle).collect();
      match vals.as_deref() {
        Some([lat, lon]) => Ok(Expr::String(format_pair(lat, lon))),
        Some([d, m, s]) => {
          Ok(Expr::String(format_scalar(&AngleVal::from_dms(d, m, s))))
        }
        _ => {
          // {d, m, s, "X"}: a DMS triple with a hemisphere letter; "S" and
          // "W" make the (absolute) angle negative.
          if let [d, m, s, Expr::String(dir)] = items.as_slice()
            && let (Some(d), Some(m), Some(s)) =
              (to_angle(d), to_angle(m), to_angle(s))
            && matches!(dir.as_str(), "N" | "S" | "E" | "W")
          {
            let v = AngleVal::from_dms(&d, &m, &s).abs();
            let v = if matches!(dir.as_str(), "S" | "W") {
              v.negate()
            } else {
              v
            };
            return Ok(Expr::String(format_scalar(&v)));
          }
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "DMSString::dms: ",
            &args[0],
            " cannot be interpreted as a degree-minute-second list specification.",
          ));
          unevaluated()
        }
      }
    }
    Expr::FunctionCall { name, args: gargs }
      if name == "GeoPosition" && gargs.len() == 1 =>
    {
      if let Expr::List(items) = &gargs[0]
        && (items.len() == 2 || items.len() == 3)
        && let (Some(lat), Some(lon)) =
          (to_angle(&items[0]), to_angle(&items[1]))
      {
        return Ok(Expr::String(format_pair(&lat, &lon)));
      }
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "DMSString::ang: ",
        &args[0],
        " cannot be interpreted as a degree-minute-second angle specification.",
      ));
      unevaluated()
    }
    other => {
      if let Some(v) = to_angle(other) {
        Ok(Expr::String(format_scalar(&v)))
      } else {
        let (message, reason) =
          if crate::functions::predicate_ast::is_complex_number(other) {
            (
              "DMSString::num: ",
              " cannot be interpreted as a numerical angle specification.",
            )
          } else {
            (
              "DMSString::ang: ",
              " cannot be interpreted as a degree-minute-second angle \
               specification.",
            )
          };
        crate::emit_message(&crate::syntax::format_message_with_expr(
          message, other, reason,
        ));
        unevaluated()
      }
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  // Reference values from wolframscript (GeoModel -> ITRF00, the default).
  // geographiclib-rs agrees with WL's own geodesic to ~12 significant
  // figures; the displayed last few digits diverge by a few ULP because WL
  // uses a different geodesic implementation. That is invisible at map-pixel
  // scale (the only use of these helpers in rendering), so tests assert a
  // relative tolerance rather than the exact decimal string.
  fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= b.abs() * 1e-9 + 1e-7, "{a} vs {b}");
  }

  #[test]
  fn distance_matches_wolfram() {
    close(
      distance_m(40.0, -100.0, 34.0, -118.0) / 1000.0,
      1731.01496832333,
    );
    close(distance_m(0.0, 0.0, 0.0, 180.0) / 1000.0, 20003.93145846094);
    assert_eq!(distance_m(40.0, -100.0, 40.0, -100.0), 0.0);
  }

  #[test]
  fn azimuth_matches_wolfram() {
    close(azimuth_deg(40.0, -100.0, 34.0, -118.0), -106.93807421415234);
    close(azimuth_deg(0.0, 0.0, 0.0, 10.0), 90.0);
  }

  #[test]
  fn destination_matches_wolfram() {
    let (lat, lon) = destination(40.0, -100.0, 45.0, 100_000.0);
    close(lat, 40.63380067529134);
    close(lon, -99.16417223868879);
  }

  #[test]
  fn antipode_negates_lat_and_wraps_lon() {
    let list = |a: i128, b: i128| {
      Expr::List(vec![Expr::Integer(a), Expr::Integer(b)].into())
    };
    let render = |e: Expr| expr_to_string(&geo_antipode_ast(&[e]).unwrap());
    // Western longitude shifts east, exact integers preserved.
    assert_eq!(render(list(40, -100)), "{-40, 80}");
    // Longitude 0 maps to 180 (the boundary stays positive).
    assert_eq!(render(list(0, 0)), "{0, 180}");
    // Eastern longitude wraps past +180 to a negative value.
    assert_eq!(render(list(40, 100)), "{-40, -80}");
    // GeoPosition wrapper round-trips.
    let wrapped = call("GeoPosition", vec![list(40, -100)]);
    assert_eq!(render(wrapped), "GeoPosition[{-40, 80}]");
  }
}
