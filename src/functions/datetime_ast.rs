//! AST-native date/time functions.

use super::*;

/// Parse an ISO-style date/time string into its integer components, e.g.
/// `"2024-03-15"` → `{2024, 3, 15}` and `"2024-03-15 14:30:00"` →
/// `{2024, 3, 15, 14, 30, 0}`. The date and time may be separated by a space or
/// `T`. Returns `None` for anything that is not a plain `Y[-M[-D]][ HH:MM:SS]`
/// string (e.g. natural-language dates), so the caller can leave it unparsed.
pub fn parse_iso_date_components(s: &str) -> Option<Vec<Expr>> {
  let s = s.trim();
  if s.is_empty() {
    return None;
  }
  let (date_part, time_part) = match s.find(['T', ' ']) {
    Some(i) => (&s[..i], Some(s[i + 1..].trim())),
    None => (s, None),
  };

  // Date: YYYY[-MM[-DD]] with each field a positive integer in range.
  let mut comps: Vec<i64> = Vec::new();
  for piece in date_part.split('-') {
    comps.push(piece.trim().parse::<i64>().ok()?);
  }
  let valid_date = match comps.as_slice() {
    [y] => (1..=9999).contains(y),
    [y, m] => (1..=9999).contains(y) && (1..=12).contains(m),
    [y, m, d] => {
      (1..=9999).contains(y) && (1..=12).contains(m) && (1..=31).contains(d)
    }
    _ => false,
  };
  if !valid_date {
    return None;
  }

  // Time: HH[:MM[:SS]] — only meaningful with a full Y-M-D date.
  if let Some(t) = time_part {
    if comps.len() != 3 || t.is_empty() {
      return None;
    }
    for piece in t.split(':') {
      // Seconds may be fractional; truncate toward zero.
      comps.push(piece.trim().parse::<f64>().ok()? as i64);
    }
  }

  Some(
    comps
      .into_iter()
      .map(|n| Expr::Integer(n as i128))
      .collect(),
  )
}

fn is_leap_year(year: i64) -> bool {
  (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

pub(crate) fn days_in_month(year: i64, month: i64) -> i64 {
  match month {
    1 => 31,
    2 => {
      if is_leap_year(year) {
        29
      } else {
        28
      }
    }
    3 => 31,
    4 => 30,
    5 => 31,
    6 => 30,
    7 => 31,
    8 => 31,
    9 => 30,
    10 => 31,
    11 => 30,
    12 => 31,
    _ => 30,
  }
}

fn days_in_year(year: i64) -> i64 {
  if is_leap_year(year) { 366 } else { 365 }
}

/// Normalize the components of a DateObject date list the way wolframscript
/// does: out-of-range values carry into the next-larger unit, cascading from
/// seconds up through minutes, hours, days, and months (so
/// `{2026, 13, 45}` becomes `{2027, 2, 14}` and `{2026, 1, 0}` rolls back to
/// `{2025, 12, 31}`). Only the final component (the seconds of a 6-element
/// list) may be a Real; it keeps its type. Returns `None` — leaving the list
/// untouched — when the shape or component types don't qualify.
pub(crate) fn normalize_date_components(items: &[Expr]) -> Option<Vec<Expr>> {
  if items.is_empty() || items.len() > 6 {
    return None;
  }
  let as_i64 = |e: &Expr| -> Option<i64> {
    match e {
      Expr::Integer(n) => i64::try_from(*n).ok(),
      _ => None,
    }
  };
  let mut y = as_i64(&items[0])?;
  let mut mo = items.get(1).map_or(Some(1), as_i64)?;
  let mut d = match items {
    // A fraction of the last day is dropped.
    [_, _, day] => crate::functions::math_ast::expr_to_rational(day)
      .and_then(|(n, d)| i64::try_from(n.div_euclid(d)).ok())?,
    _ => items.get(2).map_or(Some(1), as_i64)?,
  };
  let mut h = items.get(3).map_or(Some(0), as_i64)?;
  let mut mi = items.get(4).map_or(Some(0), as_i64)?;
  let (mut s, s_is_real) = match items.get(5) {
    None => (0.0, false),
    Some(Expr::Integer(n)) => (i64::try_from(*n).ok()? as f64, false),
    Some(Expr::Real(v)) if v.is_finite() => (*v, true),
    Some(_) => return None,
  };

  // Carry each unit into the next-larger one, smallest first.
  let s_carry = (s / 60.0).floor() as i64;
  s -= 60.0 * s_carry as f64;
  mi += s_carry;
  h += mi.div_euclid(60);
  mi = mi.rem_euclid(60);
  d += h.div_euclid(24);
  h = h.rem_euclid(24);
  // Months before days: the month determines each month's length.
  y += (mo - 1).div_euclid(12);
  mo = (mo - 1).rem_euclid(12) + 1;
  while d > days_in_month(y, mo) {
    d -= days_in_month(y, mo);
    mo += 1;
    if mo > 12 {
      mo = 1;
      y += 1;
    }
  }
  while d < 1 {
    mo -= 1;
    if mo < 1 {
      mo = 12;
      y -= 1;
    }
    d += days_in_month(y, mo);
  }

  let ints = [y, mo, d, h, mi];
  let mut out: Vec<Expr> = ints[..items.len().min(5)]
    .iter()
    .map(|&n| Expr::Integer(n as i128))
    .collect();
  if items.len() == 6 {
    out.push(if s_is_real {
      Expr::Real(s)
    } else {
      Expr::Integer(s as i128)
    });
  }
  Some(out)
}

/// DayCount[d1, d2, weekday]: count occurrences of `weekday` in the interval
/// between the two dates, excluding the earlier endpoint and including the
/// later (half-open `(min, max]`). Symmetric for reversed dates. Returns None
/// when an argument can't be interpreted (caller leaves it unevaluated).
pub fn day_count_weekday_ast(
  d1: &Expr,
  d2: &Expr,
  weekday: &Expr,
) -> Option<Expr> {
  let targets = match weekday {
    Expr::List(_) => None,
    _ => day_type_indices(weekday),
  };
  let Some(targets) = targets else {
    unknown_day_type("DayCount", weekday);
    return None;
  };
  let ymd = |e: &Expr| -> Option<(i64, i64, i64)> {
    let c = extract_date_components(e)?;
    Some((
      *c.first()? as i64,
      c.get(1).map_or(1, |v| *v as i64),
      c.get(2).map_or(1, |v| *v as i64),
    ))
  };
  let (y1, m1, dd1) = ymd(d1)?;
  let (y2, m2, dd2) = ymd(d2)?;
  let abs1 = date_to_absolute_days(y1, m1, dd1);
  let abs2 = date_to_absolute_days(y2, m2, dd2);
  let dow1 = day_of_week(y1, m1, dd1);
  let dow2 = day_of_week(y2, m2, dd2);
  let (lo, hi, lo_dow) = if abs1 <= abs2 {
    (abs1, abs2, dow1)
  } else {
    (abs2, abs1, dow2)
  };
  let n = hi - lo; // number of days in (lo, hi]
  // Count k in [1, n] with (lo_dow + k) ≡ target (mod 7), i.e. k ≡ r (mod 7).
  let count: i64 = targets
    .iter()
    .map(|target| {
      let r = (target - lo_dow).rem_euclid(7);
      if r == 0 {
        n / 7
      } else if r <= n {
        (n - r) / 7 + 1
      } else {
        0
      }
    })
    .sum();
  Some(Expr::Integer(count as i128))
}

/// Convert a date {y,m,d} to absolute days since 1900-01-01 (day 0)
fn date_to_absolute_days(year: i64, month: i64, day: i64) -> i64 {
  // Months outside 1..=12 roll the year over, in either direction, so that
  // e.g. month 0 is the previous December and month 25 is January two years on.
  // In i128: a month saturated to i64::MIN must not overflow `month - 1`.
  let zero_based = month as i128 - 1;
  let year = year as i128 + zero_based.div_euclid(12);
  let month = zero_based.rem_euclid(12) + 1;
  // Closed form (proleptic Gregorian, 400-year eras) instead of summing year
  // lengths one by one, which never finished for a year like 10^20.
  let days = days_from_civil(year, month, 1) - days_from_civil(1900, 1, 1)
    + (day as i128 - 1);
  days.clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

/// Days from 1970-01-01 to the first-of-month-normalized date
/// `{year, month, day}` in the proleptic Gregorian calendar (Hinnant's
/// `days_from_civil`).
fn days_from_civil(year: i128, month: i128, day: i128) -> i128 {
  let y = if month <= 2 { year - 1 } else { year };
  let era = y.div_euclid(400);
  let yoe = y - era * 400;
  let mp = (month + 9) % 12;
  let doy = (153 * mp + 2) / 5 + day - 1;
  let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  era * 146097 + doe - 719468
}

/// Inverse of [`days_from_civil`]: the `{year, month, day}` that lies `z`
/// days after 1970-01-01.
fn civil_from_days(z: i128) -> (i128, i128, i128) {
  let z = z + 719468;
  let era = z.div_euclid(146097);
  let doe = z - era * 146097;
  let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  let mp = (5 * doy + 2) / 153;
  let day = doy - (153 * mp + 2) / 5 + 1;
  let month = if mp < 10 { mp + 3 } else { mp - 9 };
  let year = yoe + era * 400 + i128::from(month <= 2);
  (year, month, day)
}

/// Julian Day Number (JDN) for a proleptic-Gregorian calendar date. Standard
/// integer-arithmetic conversion; exact for year >= 1 (the range where the
/// truncating division matches floor division).
fn gregorian_to_jdn(year: i64, month: i64, day: i64) -> i64 {
  let a = (14 - month) / 12;
  let y = year + 4800 - a;
  let m = month + 12 * a - 3;
  day + (153 * m + 2) / 5 + 365 * y + y / 4 - y / 100 + y / 400 - 32045
}

/// Convert a Julian Day Number back to a Julian-calendar {year, month, day}.
fn jdn_to_julian(jdn: i64) -> (i64, i64, i64) {
  let c = jdn + 32082;
  let d = (4 * c + 3) / 1461;
  let e = c - (1461 * d) / 4;
  let m = (5 * e + 2) / 153;
  let day = e - (153 * m + 2) / 5 + 1;
  let month = m + 3 - 12 * (m / 10);
  let year = d - 4800 + m / 10;
  (year, month, day)
}

/// CalendarConvert[dateobj, calendar] — reinterpret a (Gregorian) DateObject
/// in another calendar system. Currently the Julian calendar is supported
/// (plus the Gregorian identity). The source must be a Gregorian DateObject
/// (the default); a DateObject already tagged with a non-Gregorian calendar
/// stays unevaluated, matching wolframscript. Non-Julian target calendars are
/// left unevaluated.
pub fn calendar_convert_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("CalendarConvert", args));
  if args.len() != 2 {
    return unevaluated();
  }
  fn token(e: &Expr) -> Option<&str> {
    match e {
      Expr::String(s) => Some(s.as_str()),
      Expr::Identifier(s) => Some(s.as_str()),
      _ => None,
    }
  }
  let Some(target) = token(&args[1]) else {
    return unevaluated();
  };

  // The source must be a DateObject whose date list is the first element.
  let Expr::FunctionCall { name, args: dargs } = &args[0] else {
    return unevaluated();
  };
  if name != "DateObject" || dargs.is_empty() {
    return unevaluated();
  }
  let Expr::List(items) = &dargs[0] else {
    return unevaluated();
  };
  if items.is_empty() {
    return unevaluated();
  }

  // Recognized calendar and granularity tags among the trailing DateObject
  // elements. A non-Gregorian source calendar isn't supported → unevaluated.
  let is_calendar = |s: &str| {
    matches!(
      s,
      "Gregorian"
        | "Julian"
        | "Islamic"
        | "Hebrew"
        | "Jewish"
        | "Coptic"
        | "Persian"
        | "ArithmeticPersian"
        | "Ethiopic"
        | "Chinese"
        | "Mayan"
    )
  };
  let is_granularity = |s: &str| {
    matches!(
      s,
      "Year"
        | "Quarter"
        | "Month"
        | "Week"
        | "Day"
        | "Hour"
        | "Minute"
        | "Second"
        | "Instant"
    )
  };
  let mut granularity = "Day";
  for a in &dargs[1..] {
    if let Some(t) = token(a) {
      if is_calendar(t) && t != "Gregorian" {
        return unevaluated();
      }
      if is_granularity(t) {
        granularity = match t {
          "Year" => "Year",
          "Quarter" => "Quarter",
          "Month" => "Month",
          "Week" => "Week",
          "Day" => "Day",
          "Hour" => "Hour",
          "Minute" => "Minute",
          "Second" => "Second",
          _ => "Instant",
        };
      }
    }
  }

  let as_i64 = |e: &Expr| -> Option<i64> {
    if let Expr::Integer(n) = e {
      i64::try_from(*n).ok()
    } else {
      None
    }
  };
  let Some(y) = as_i64(&items[0]) else {
    return unevaluated();
  };
  let m = items.get(1).and_then(as_i64).unwrap_or(1);
  let d = items.get(2).and_then(as_i64).unwrap_or(1);

  let make_date = |yy: i64, mm: i64, dd: i64, calendar: Option<&str>| {
    let mut oargs = vec![
      Expr::List(
        vec![
          Expr::Integer(yy as i128),
          Expr::Integer(mm as i128),
          Expr::Integer(dd as i128),
        ]
        .into(),
      ),
      str_expr(granularity),
    ];
    if let Some(cal) = calendar {
      oargs.push(str_expr(cal));
    }
    Ok(call("DateObject", oargs))
  };

  match target {
    "Gregorian" => make_date(y, m, d, None),
    "Julian" => {
      let (jy, jm, jd) = jdn_to_julian(gregorian_to_jdn(y, m, d));
      make_date(jy, jm, jd, Some("Julian"))
    }
    _ => unevaluated(),
  }
}

/// Convert absolute days since 1900-01-01 to {year, month, day}
fn absolute_days_to_date(days: i64) -> (i64, i64, i64) {
  let (year, month, day) =
    civil_from_days(days as i128 + days_from_civil(1900, 1, 1));
  (
    year.clamp(i64::MIN as i128, i64::MAX as i128) as i64,
    month as i64,
    day as i64,
  )
}

/// Convert {y,m,d,h,min,sec} to total seconds since 1900-01-01 00:00:00
pub(crate) fn date_to_absolute_seconds(
  year: i64,
  month: i64,
  day: i64,
  hour: i64,
  minute: i64,
  second: f64,
) -> f64 {
  let total_days = date_to_absolute_days(year, month, day);
  (total_days as f64) * 86400.0
    + (hour as f64) * 3600.0
    + (minute as f64) * 60.0
    + second
}

/// Convert total seconds to {year, month, day, hour, minute, second}
pub(crate) fn absolute_seconds_to_date(
  total_seconds: f64,
) -> (i64, i64, i64, i64, i64, f64) {
  let total_days = (total_seconds / 86400.0).floor() as i64;
  let remaining = total_seconds - (total_days as f64) * 86400.0;

  let (year, month, day) = absolute_days_to_date(total_days);

  let hour = (remaining / 3600.0).floor() as i64;
  let remaining = remaining - (hour as f64) * 3600.0;
  let minute = (remaining / 60.0).floor() as i64;
  let second = remaining - (minute as f64) * 60.0;

  (year, month, day, hour, minute, second)
}

/// Normalize a date list, handling fractional days, overflow months, etc.
/// Input: {y, m, d, h, min, sec} where some values can be fractional or out of range
fn normalize_date(components: &[f64]) -> (i64, i64, i64, i64, i64, f64) {
  let year = if components.is_empty() {
    1900
  } else {
    components[0] as i64
  };
  let month = if components.len() > 1 {
    components[1]
  } else {
    1.0
  };
  let day = if components.len() > 2 {
    components[2]
  } else {
    1.0
  };
  let hour = if components.len() > 3 {
    components[3]
  } else {
    0.0
  };
  let minute = if components.len() > 4 {
    components[4]
  } else {
    0.0
  };
  let second = if components.len() > 5 {
    components[5]
  } else {
    0.0
  };

  // The Gregorian calendar repeats every 400 years (146097 days, a whole
  // number of weeks), so the date is normalized in the cycle starting at
  // 2000 and shifted back: the seconds round trip below stays exact for
  // any year instead of losing precision (or overflowing) far from 1900.
  let cycle_shift = year.div_euclid(400) * 400 - 2000;
  // Integer months roll into years in one step, whatever their size.
  let whole_month = month.floor() as i64;
  let frac_month = month - month.floor();
  let y = year - cycle_shift + (whole_month - 1).div_euclid(12);
  let m = (whole_month - 1).rem_euclid(12) + 1;

  // Convert fractional month to days
  let extra_days_from_month = frac_month * (days_in_month(y, m) as f64);

  let total_seconds = date_to_absolute_seconds(
    y,
    m,
    1,
    0,
    0,
    (day - 1.0 + extra_days_from_month) * 86400.0
      + hour * 3600.0
      + minute * 60.0
      + second,
  );

  let (ny, nm, nd, nh, nmin, nsec) = absolute_seconds_to_date(total_seconds);
  (ny.saturating_add(cycle_shift), nm, nd, nh, nmin, nsec)
}

/// Extract a date component list from an Expr
pub(crate) fn extract_date_components(expr: &Expr) -> Option<Vec<f64>> {
  match expr {
    Expr::List(items) => {
      let mut components = Vec::new();
      for item in items {
        let evaluated = crate::evaluator::evaluate_expr_to_expr(item).ok()?;
        match &evaluated {
          // Only a day and the parts after it can be fractions.
          Expr::Real(f) if components.len() < 2 && f.fract() != 0.0 => {
            return None;
          }
          // Components travel as f64; one beyond 2^53 would silently lose
          // digits (and a year that large saturates the day arithmetic), so
          // such a date is not read at all.
          Expr::Integer(n) if n.unsigned_abs() > 1 << 53 => return None,
          Expr::Integer(n) => components.push(*n as f64),
          Expr::Real(f) => components.push(*f),
          day if components.len() >= 2 => {
            let (n, d) = crate::functions::math_ast::expr_to_rational(day)?;
            components.push(n as f64 / d as f64);
          }
          _ => return None,
        }
      }
      Some(components)
    }
    // DateObject[{y, m, d, ...}, ...] — extract the date list from first arg
    Expr::FunctionCall { name, args }
      if name == "DateObject" && !args.is_empty() =>
    {
      extract_date_components(&args[0])
    }
    // A date string: "2012-01-01", "Jan 1 2012", "Wed 4 Jan 2012 00:00:00".
    Expr::String(text) => {
      if let Some(parts) = parse_iso_date_components(text) {
        return extract_date_components(&Expr::List(parts.into()));
      }
      let (y, m, d) = parse_date_string(text)?;
      Some(vec![y as f64, m as f64, d as f64])
    }
    _ => None,
  }
}

/// Parse a natural language date string like "6 June 1991"
pub(crate) fn parse_date_string(s: &str) -> Option<(i64, i64, i64)> {
  let months = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
  ];

  // Parse a day token, stripping a trailing comma and any ordinal suffix
  // ("4", "8th," and "1st" all yield the numeric day).
  let parse_day = |tok: &str| -> Option<i64> {
    let t = tok.trim_end_matches(',');
    let t = t
      .strip_suffix("st")
      .or_else(|| t.strip_suffix("nd"))
      .or_else(|| t.strip_suffix("rd"))
      .or_else(|| t.strip_suffix("th"))
      .unwrap_or(t);
    t.parse::<i64>().ok()
  };

  // Letters and digits written together are separate tokens: "Jan1" is
  // "Jan 1". A two-digit year is in this century or the last ("26" is
  // 2026, "85" is 1985), and a date without a year is in the current one.
  let mut tokens: Vec<String> = Vec::new();
  for word in s.split(|c: char| c.is_whitespace() || c == ',') {
    // A clock time ("00:00:00") does not change the day.
    if word.contains(':') {
      continue;
    }
    let mut cur = String::new();
    for c in word.chars() {
      if cur
        .chars()
        .last()
        .is_some_and(|l| l.is_ascii_digit() != c.is_ascii_digit())
      {
        tokens.push(std::mem::take(&mut cur));
      }
      cur.push(c);
    }
    if !cur.is_empty() {
      tokens.push(cur);
    }
  }
  // An ordinal suffix belongs to its number: "21st" stays one token.
  let mut merged: Vec<String> = Vec::new();
  for tok in tokens {
    if matches!(tok.to_lowercase().as_str(), "st" | "nd" | "rd" | "th")
      && merged
        .last()
        .is_some_and(|p| p.chars().all(|c| c.is_ascii_digit()))
    {
      merged.last_mut().unwrap().push_str(&tok);
    } else {
      merged.push(tok);
    }
  }
  // A weekday name and a clock time ("Wed 4 Jan 2012 00:00:00", the way
  // DateString writes a date) do not change the day.
  let weekdays = [
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
  ];
  let tokens: Vec<String> = merged
    .into_iter()
    .filter(|tok| {
      let lower = tok.to_lowercase();
      !(lower.len() >= 3 && weekdays.iter().any(|w| w.starts_with(&*lower)))
    })
    .collect();
  let year_of = |tok: &str| -> Option<i64> {
    if !tok.chars().all(|c| c.is_ascii_digit()) {
      return None;
    }
    let y = tok.parse::<i64>().ok()?;
    Some(if tok.len() == 2 {
      if y >= 69 { 1900 + y } else { 2000 + y }
    } else {
      y
    })
  };
  let is_month = |tok: &str| {
    tok.len() >= 3
      && tok.chars().all(char::is_alphabetic)
      && months.iter().any(|m| m.starts_with(&*tok.to_lowercase()))
  };
  let month_of = |tok: &str| {
    let lower = tok.to_lowercase();
    months
      .iter()
      .position(|m| m.starts_with(&*lower))
      .map(|i| i as i64 + 1)
  };
  let current_year = || {
    #[cfg(not(target_arch = "wasm32"))]
    {
      use chrono::Datelike;
      chrono::Local::now().year() as i64
    }
    #[cfg(target_arch = "wasm32")]
    {
      js_sys::Date::new_0().get_full_year() as i64
    }
  };
  let toks: Vec<&str> = tokens.iter().map(String::as_str).collect();
  // A number that cannot be a day of the month (four digits, or past 31)
  // is the year: "2023 March 5", "March 2023" (the first of the month).
  let is_long_year = |tok: &str| {
    tok.chars().all(|c| c.is_ascii_digit())
      && (tok.len() >= 3 || tok.parse::<i64>().is_ok_and(|v| v > 31))
  };
  match toks.as_slice() {
    [y, m, d] if is_long_year(y) && is_month(m) && !is_month(d) => {
      if let (Some(day), Some(month), Some(year)) =
        (parse_day(d), month_of(m), year_of(y))
      {
        return Some((year, month, day));
      }
    }
    [m, y] | [y, m] if is_month(m) && is_long_year(y) => {
      if let (Some(month), Some(year)) = (month_of(m), year_of(y)) {
        return Some((year, month, 1));
      }
    }
    _ => {}
  }
  match toks.as_slice() {
    [d, m, y] | [m, d, y] if is_month(m) && !is_month(d) => {
      if let (Some(day), Some(month), Some(year)) =
        (parse_day(d), month_of(m), year_of(y))
      {
        return Some((year, month, day));
      }
    }
    [d, m] | [m, d] if is_month(m) && !is_month(d) => {
      if let (Some(day), Some(month)) = (parse_day(d), month_of(m)) {
        return Some((current_year(), month, day));
      }
    }
    _ => {}
  }

  let parts: Vec<&str> = s.split_whitespace().collect();
  if parts.len() == 3 {
    // Try "Day Month Year" format
    if let Some(day) = parse_day(parts[0]) {
      let month_lower = parts[1].to_lowercase();
      if let Some(month_idx) =
        months.iter().position(|m| m.starts_with(&*month_lower))
        && let Ok(year) = parts[2].parse::<i64>()
      {
        return Some((year, (month_idx + 1) as i64, day));
      }
    }
    // Try "Month Day Year" format
    let month_lower = parts[0].to_lowercase();
    if let Some(month_idx) =
      months.iter().position(|m| m.starts_with(&*month_lower))
      && let Some(day) = parse_day(parts[1])
      && let Ok(year) = parts[2].parse::<i64>()
    {
      return Some((year, (month_idx + 1) as i64, day));
    }
  }

  // Try common date formats: DD/MM/YYYY, MM/DD/YYYY, YYYY-MM-DD
  let s = s.trim();

  // Try YYYY-MM-DD
  if s.len() >= 10 && s.chars().nth(4) == Some('-') {
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() >= 3
      && let (Ok(y), Ok(m), Ok(d)) = (
        parts[0].parse::<i64>(),
        parts[1].parse::<i64>(),
        parts[2].parse::<i64>(),
      )
      && (1..=12).contains(&m)
      && (1..=31).contains(&d)
    {
      return Some((y, m, d));
    }
  }

  // Try DD/MM/YYYY
  for sep in &['/', '-', '.'] {
    let parts: Vec<&str> = s.split(*sep).collect();
    if parts.len() == 3
      && let (Ok(a), Ok(b), Ok(c)) = (
        parts[0].parse::<i64>(),
        parts[1].parse::<i64>(),
        parts[2].parse::<i64>(),
      )
    {
      // If c > 31 it's likely the year
      if c > 31 {
        // a/b/c = day/month/year
        if a > 12 {
          return Some((c, b, a)); // day/month/year with day > 12
        }
        return Some((c, b, a)); // Assume day/month/year
      }
    }
  }

  None
}

/// Parse a date string using a format specification
fn parse_date_with_format(
  date_str: &str,
  format: &[String],
) -> Option<(i64, i64, i64)> {
  let mut pos = 0;
  let bytes = date_str.as_bytes();
  let mut day: Option<i64> = None;
  let mut month: Option<i64> = None;
  let mut year: Option<i64> = None;

  for spec in format {
    // Skip non-digit separators before reading a numeric field
    if matches!(spec.as_str(), "Day" | "Month" | "Year" | "YearShort") {
      while pos < bytes.len() && !bytes[pos].is_ascii_digit() {
        pos += 1;
      }
    }
    match spec.as_str() {
      "Day" => {
        // Read digits
        let start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
          pos += 1;
        }
        if start < pos {
          day = Some(date_str[start..pos].parse().ok()?);
        }
      }
      "Month" => {
        let start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
          pos += 1;
        }
        if start < pos {
          month = Some(date_str[start..pos].parse().ok()?);
        }
      }
      "Year" => {
        let start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
          pos += 1;
        }
        if start < pos {
          year = Some(date_str[start..pos].parse().ok()?);
        }
      }
      "YearShort" => {
        let start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
          pos += 1;
        }
        if start < pos {
          let short_year: i64 = date_str[start..pos].parse().ok()?;
          year = Some(if short_year >= 69 {
            1900 + short_year
          } else {
            2000 + short_year
          });
        }
      }
      _ => {
        // Literal separator — skip matching characters
        let sep = spec.as_bytes();
        for &b in sep {
          if pos < bytes.len() && bytes[pos] == b {
            pos += 1;
          } else if pos < bytes.len() && !bytes[pos].is_ascii_digit() {
            // Skip any non-digit separator character
            pos += 1;
          }
        }
      }
    }
  }

  Some((year.unwrap_or(1900), month.unwrap_or(1), day.unwrap_or(1)))
}

/// Day of week for a given date (0=Monday, 1=Tuesday, ..., 6=Sunday)
pub(crate) fn day_of_week(year: i64, month: i64, day: i64) -> i64 {
  // Zeller's / Tomohiko Sakamoto's algorithm
  let t = [0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4];
  // Weekdays repeat every 400 years, so a year in [2000, 2400) with the same
  // cycle position gives the same answer without overflowing for huge years
  // or truncating the wrong way for negative ones.
  // Wolfram has no year zero: year -n is n BC, astronomical year 1 - n.
  let astronomical = if year < 0 { year + 1 } else { year };
  let mut y = 2000 + astronomical.rem_euclid(400);
  if month < 3 {
    y -= 1;
  }
  let dow = (y + y / 4 - y / 100 + y / 400 + t[(month - 1) as usize] + day) % 7;
  // Result: 0=Sunday, 1=Monday, ...
  // Convert to: 0=Monday, 1=Tuesday, ..., 6=Sunday
  (dow + 6) % 7
}

fn day_name(dow: i64) -> &'static str {
  match dow {
    0 => "Monday",
    1 => "Tuesday",
    2 => "Wednesday",
    3 => "Thursday",
    4 => "Friday",
    5 => "Saturday",
    6 => "Sunday",
    _ => "Monday",
  }
}

fn day_name_short(dow: i64) -> &'static str {
  match dow {
    0 => "Mon",
    1 => "Tue",
    2 => "Wed",
    3 => "Thu",
    4 => "Fri",
    5 => "Sat",
    6 => "Sun",
    _ => "Mon",
  }
}

fn month_name(month: i64) -> &'static str {
  match month {
    1 => "January",
    2 => "February",
    3 => "March",
    4 => "April",
    5 => "May",
    6 => "June",
    7 => "July",
    8 => "August",
    9 => "September",
    10 => "October",
    11 => "November",
    12 => "December",
    _ => "January",
  }
}

fn month_name_short(month: i64) -> &'static str {
  match month {
    1 => "Jan",
    2 => "Feb",
    3 => "Mar",
    4 => "Apr",
    5 => "May",
    6 => "Jun",
    7 => "Jul",
    8 => "Aug",
    9 => "Sep",
    10 => "Oct",
    11 => "Nov",
    12 => "Dec",
    _ => "Jan",
  }
}

/// AbsoluteTime[] or AbsoluteTime[date]
pub fn absolute_time_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Current time, in seconds since the Wolfram epoch of 1900-01-01.
  let now = || {
    use web_time::{SystemTime, UNIX_EPOCH};
    let unix_secs = SystemTime::now()
      .duration_since(UNIX_EPOCH)
      .unwrap_or_default()
      .as_secs_f64();
    // Unix epoch is 1970-01-01; Wolfram epoch is 1900-01-01
    // Difference: 70 years = 2208988800 seconds (accounting for leap years)
    Expr::Real(unix_secs + 2208988800.0)
  };

  if args.is_empty() {
    return Ok(now());
  }

  // AbsoluteTime[date, TimeZone -> tz] takes the date in $TimeZone and
  // counts the seconds on the clock of zone tz: 3 hours more for zone 3
  // than for zone 0.
  if let [date, opt] = args
    && let Some((Expr::Identifier(o), zone, _)) =
      crate::functions::expr_form::rule_parts(opt)
    && o == "TimeZone"
  {
    let unevaluated = || Ok(unevaluated("AbsoluteTime", args));
    let zone = crate::evaluator::evaluate_expr_to_expr(zone)?;
    let date = crate::evaluator::evaluate_expr_to_expr(date)?;
    let absolute = absolute_time_ast(std::slice::from_ref(&date))?;
    let Some(seconds) = try_eval_to_f64(&absolute) else {
      return unevaluated();
    };
    let Some(local) = local_time_zone_hours() else {
      return unevaluated();
    };
    let Some(offset) = extract_date_components(&date)
      .and_then(|c| zone_offset_hours(&zone, &c, true))
    else {
      return unevaluated();
    };
    let shifted = seconds + (offset - local) * 3600.0;
    return Ok(
      if matches!(absolute, Expr::Integer(_)) && shifted.fract() == 0.0 {
        Expr::Integer(shifted as i128)
      } else {
        Expr::Real(shifted)
      },
    );
  }

  if args.len() != 1 {
    return Ok(unevaluated("AbsoluteTime", args));
  }

  let arg = crate::evaluator::evaluate_expr_to_expr(&args[0])?;

  // An empty date list carries no components at all, so every field falls back
  // to its default: the current time, exactly like the zero-argument form.
  if matches!(&arg, Expr::List(items) if items.is_empty()) {
    return Ok(now());
  }

  // A DateObject carries its own granularity, calendar and time zone. Reduce
  // it to a plain date list first and take the absolute time of that.
  if matches!(&arg, Expr::FunctionCall { name, .. } if name == "DateObject") {
    let list = date_list_ast(std::slice::from_ref(&arg))?;
    if matches!(&list, Expr::List(_)) {
      return absolute_time_ast(&[list]);
    }
  }

  match &arg {
    Expr::List(_) => {
      if let Some(components) = extract_date_components(&arg) {
        let year = components[0] as i64;
        let month = if components.len() > 1 {
          components[1] as i64
        } else {
          1
        };
        let day = if components.len() > 2 {
          components[2] as i64
        } else {
          1
        };
        let hour = if components.len() > 3 {
          components[3] as i64
        } else {
          0
        };
        let minute = if components.len() > 4 {
          components[4] as i64
        } else {
          0
        };
        let second = if components.len() > 5 {
          components[5]
        } else {
          0.0
        };
        let total =
          date_to_absolute_seconds(year, month, day, hour, minute, second);
        // Integer date components always produce an integer result
        if total == total.floor() {
          Ok(Expr::Integer(total as i128))
        } else {
          Ok(Expr::Real(total))
        }
      } else {
        // Might be a date string with format spec
        // AbsoluteTime[{"string", {"format", ...}}]
        if let Expr::List(items) = &arg
          && items.len() == 2
          && let Expr::String(date_str) = &items[0]
          && let Expr::List(fmt_items) = &items[1]
        {
          let format: Vec<String> = fmt_items
            .iter()
            .filter_map(|item| {
              if let Expr::String(s) = item {
                Some(s.clone())
              } else {
                None
              }
            })
            .collect();
          if let Some((y, m, d)) = parse_date_with_format(date_str, &format) {
            let total = date_to_absolute_seconds(y, m, d, 0, 0, 0.0);
            return Ok(Expr::Real(total));
          }
        }
        Ok(call1("AbsoluteTime", arg))
      }
    }
    Expr::String(s) => {
      if let Some((y, m, d)) = parse_date_string(s) {
        let total = date_to_absolute_seconds(y, m, d, 0, 0, 0.0);
        Ok(Expr::Integer(total as i128))
      } else {
        // Other date strings (e.g. "2022-12-1") through DateList's reader.
        let list = date_list_ast(std::slice::from_ref(&arg))?;
        if matches!(&list, Expr::List(_)) {
          return absolute_time_ast(&[list]);
        }
        Ok(call1("AbsoluteTime", arg))
      }
    }
    Expr::Integer(n) => {
      // AbsoluteTime[n] returns n (already absolute time)
      Ok(Expr::Integer(*n))
    }
    _ => Ok(call1("AbsoluteTime", arg)),
  }
}

/// The value of `$TimeZone` in hours.
fn local_time_zone_hours() -> Option<f64> {
  let local = crate::evaluator::evaluate_expr_to_expr(&Expr::Identifier(
    "$TimeZone".to_string(),
  ))
  .ok()?;
  try_eval_to_f64(&local)
}

/// DateList[n] — convert absolute seconds to {y,m,d,h,min,sec.}
/// DateList[{y,m,d,...}] — normalize a date list
/// DateList["string"] — parse a date string
pub fn date_list_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  date_list(args, true)
}

/// [`date_list_ast`] for a call of `DateList` itself, which reports what it
/// cannot read (unless `quiet`).
pub fn date_list(args: &[Expr], quiet: bool) -> Result<Expr, InterpreterError> {
  // `TimeZone -> tz` expresses the date (read in $TimeZone) in zone `tz`.
  if let Some((last, rest)) = args.split_last()
    && let Expr::Rule {
      pattern,
      replacement,
    } = last
    && matches!(pattern.as_ref(), Expr::Identifier(n) if n == "TimeZone")
  {
    let date = date_list(rest, quiet)?;
    let target = crate::evaluator::evaluate_expr_to_expr(replacement)?;
    let Some(local) = local_time_zone_hours() else {
      return Ok(unevaluated("DateList", args));
    };
    if !matches!(date, Expr::List(_)) {
      return Ok(unevaluated("DateList", args));
    }
    let absolute = absolute_time_ast(&[date])?;
    let Some(seconds) = try_eval_to_f64(&absolute) else {
      return Ok(unevaluated("DateList", args));
    };
    // A named zone's offset is the one in force at that instant (in UTC).
    let utc = date_list_ast(&[Expr::Real(seconds - local * 3600.0)])?;
    let Some(target) = extract_date_components(&utc)
      .and_then(|c| zone_offset_hours(&target, &c, false))
    else {
      return Ok(unevaluated("DateList", args));
    };
    return date_list_ast(&[Expr::Real(seconds + (target - local) * 3600.0)]);
  }
  if args.is_empty() {
    // Current date
    return absolute_time_ast(&[]).and_then(|t| date_list_ast(&[t]));
  }

  if args.len() != 1 {
    return Ok(unevaluated("DateList", args));
  }

  let arg = crate::evaluator::evaluate_expr_to_expr(&args[0])?;

  // An empty date list carries no components at all, so it means "now" —
  // the same as `DateList[]`.
  if matches!(&arg, Expr::List(items) if items.is_empty()) {
    return absolute_time_ast(&[]).and_then(|t| date_list_ast(&[t]));
  }

  let unreadable = || {
    if quiet {
      return Ok(call1("DateList", arg.clone()));
    }
    crate::emit_message(&crate::syntax::format_message_slots(
      if matches!(&arg, Expr::String(_)) {
        "DateList::str: String {} cannot be interpreted as a date in format \
         Automatic."
      } else {
        "DateList::arg: Argument {} cannot be interpreted as a date or time \
         input."
      },
      &[&arg],
    ));
    Ok(call1("DateList", arg.clone()))
  };
  match &arg {
    Expr::List(items) if items.len() > 6 => unreadable(),
    Expr::Integer(n) => {
      let (y, m, d, h, min, sec) = absolute_seconds_to_date(*n as f64);
      Ok(make_date_list(y, m, d, h, min, sec))
    }
    Expr::Real(f) => {
      let (y, m, d, h, min, sec) = absolute_seconds_to_date(*f);
      Ok(make_date_list(y, m, d, h, min, sec))
    }
    Expr::List(_) => {
      if let Some(components) = extract_date_components(&arg) {
        let (y, m, d, h, min, sec) = normalize_date(&components);
        Ok(make_date_list(y, m, d, h, min, sec))
      } else {
        // Might be a date string with format spec
        if let Expr::List(items) = &arg
          && items.len() == 2
          && let Expr::String(date_str) = &items[0]
          && let Expr::List(fmt_items) = &items[1]
        {
          let format: Vec<String> = fmt_items
            .iter()
            .filter_map(|item| {
              if let Expr::String(s) = item {
                Some(s.clone())
              } else {
                None
              }
            })
            .collect();
          if let Some((y, m, d)) = parse_date_with_format(date_str, &format) {
            return Ok(make_date_list(y, m, d, 0, 0, 0.0));
          }
          return Ok(call1("DateList", arg));
        }
        unreadable()
      }
    }
    Expr::String(s) => {
      // The ISO parser also handles an optional time part
      // ("2022-11-23 14:30:00"); fall back to the date-only parser for other
      // numeric layouts (DD/MM/YYYY, …).
      if let Some(comps) = parse_iso_date_components(s) {
        let get = |i: usize, default: i64| -> i64 {
          match comps.get(i) {
            Some(Expr::Integer(n)) => *n as i64,
            _ => default,
          }
        };
        return Ok(make_date_list(
          get(0, 1900),
          get(1, 1),
          get(2, 1),
          get(3, 0),
          get(4, 0),
          get(5, 0) as f64,
        ));
      }
      if let Some((y, m, d)) = parse_date_string(s) {
        Ok(make_date_list(y, m, d, 0, 0, 0.0))
      } else {
        unreadable()
      }
    }
    Expr::FunctionCall {
      name,
      args: fn_args,
    } if name == "DateObject" && !fn_args.is_empty() => {
      if let Some(date_list) = resolve_date_to_list(&arg) {
        Ok(date_list)
      } else {
        Ok(call1("DateList", arg))
      }
    }
    _ => unreadable(),
  }
}

fn make_date_list(y: i64, m: i64, d: i64, h: i64, min: i64, sec: f64) -> Expr {
  // Keep the raw f64 seconds: wolframscript exposes the floating-point
  // residual from converting the date to absolute seconds and back (e.g.
  // `46.019999980926514` for `{2003, 5, 0.5, 0.1, 0.767}`).
  Expr::List(
    vec![
      Expr::Integer(y as i128),
      Expr::Integer(m as i128),
      Expr::Integer(d as i128),
      Expr::Integer(h as i128),
      Expr::Integer(min as i128),
      Expr::Real(sec),
    ]
    .into(),
  )
}

/// DatePlus[date, n] — add n days to a date
/// DatePlus[date, {{n1, "unit1"}, ...}] — add with units
/// The start and end instants of the period a `DateObject` covers. The end is
/// the start of the following period, so a `"Month"` object runs to the first
/// of the next month. Sub-day granularities keep the zero UTC offset; the
/// coarser ones report no time zone at all, like wolframscript.
fn date_object_interval_bounds(obj_args: &[Expr]) -> Option<Expr> {
  let Some(Expr::List(items)) = obj_args.first() else {
    return None;
  };
  let granularity = match obj_args.get(1) {
    Some(Expr::String(g)) => g.as_str(),
    _ => return None,
  };
  let mut start = [0i64; 6];
  let defaults = [0, 1, 1, 0, 0, 0];
  for i in 0..6 {
    start[i] = match items.get(i) {
      Some(Expr::Integer(n)) => *n as i64,
      Some(Expr::Real(r)) => *r as i64,
      _ => defaults[i],
    };
  }
  let mut end = start;
  match granularity {
    "Year" => end[0] += 1,
    "Month" => end[1] += 1,
    "Day" => end[2] += 1,
    "Hour" => end[3] += 1,
    "Minute" => end[4] += 1,
    "Second" | "Instant" => end[5] += 1,
    _ => return None,
  }
  // Roll the incremented component back into range (December → next January).
  let normalized = |c: [i64; 6]| -> Vec<Expr> {
    let raw: Vec<Expr> = c.iter().map(|v| Expr::Integer(*v as i128)).collect();
    let fixed = normalize_date_components(&raw).unwrap_or(raw);
    let mut out: Vec<Expr> = fixed.into_iter().take(6).collect();
    // The seconds slot of an instant is a real, as wolframscript prints it.
    if let Some(last) = out.get_mut(5)
      && let Expr::Integer(n) = last
    {
      *last = Expr::Real(*n as f64);
    }
    out
  };
  let time_zone = if matches!(granularity, "Year" | "Month" | "Day") {
    id_expr("None")
  } else {
    Expr::Real(0.0)
  };
  let instant = |components: Vec<Expr>| {
    call(
      "DateObject",
      vec![
        Expr::List(components.into()),
        str_expr("Instant"),
        str_expr("Gregorian"),
        time_zone.clone(),
      ],
    )
  };
  Some(Expr::List(
    vec![instant(normalized(start)), instant(normalized(end))].into(),
  ))
}

/// DateBounds[{date1, date2, …}] — the earliest and latest of the dates,
/// returned in their original representation (DateObjects stay DateObjects,
/// date lists stay date lists). Dates are ordered by their padded calendar
/// components (year, month, day, hour, minute, second).
pub fn date_bounds_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("DateBounds", args));
  // A single DateObject is an interval of its own granularity: its bounds are
  // the instant it starts at and the one the next period starts at.
  if let Expr::FunctionCall { name, args: obj } = &args[0]
    && name == "DateObject"
    && let Some(bounds) = date_object_interval_bounds(obj)
  {
    return Ok(bounds);
  }
  let Expr::List(items) = &args[0] else {
    return unevaluated();
  };
  if items.is_empty() {
    return unevaluated();
  }
  // Order key: calendar components padded to {y, m=1, d=1, 0, 0, 0}.
  let key = |e: &Expr| -> Option<[f64; 6]> {
    let c = extract_date_components(e)?;
    let mut k = [0.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    for (i, v) in c.iter().enumerate().take(6) {
      k[i] = *v;
    }
    Some(k)
  };
  let keys: Option<Vec<[f64; 6]>> = items.iter().map(key).collect();
  let Some(keys) = keys else {
    return unevaluated();
  };
  let (mut min_i, mut max_i) = (0usize, 0usize);
  for i in 1..keys.len() {
    if keys[i]
      .partial_cmp(&keys[min_i])
      .is_some_and(|o| o == std::cmp::Ordering::Less)
    {
      min_i = i;
    }
    if keys[i]
      .partial_cmp(&keys[max_i])
      .is_some_and(|o| o == std::cmp::Ordering::Greater)
    {
      max_i = i;
    }
  }
  Ok(Expr::List(
    vec![items[min_i].clone(), items[max_i].clone()].into(),
  ))
}

/// Absolute-seconds ordering key for a date specification. Bare numbers are
/// already absolute times; date lists / DateObjects convert through their
/// calendar components (missing month/day default to 1, times to 0).
fn date_order_key(e: &Expr) -> Option<f64> {
  match e {
    Expr::Integer(n) => Some(*n as f64),
    Expr::Real(f) => Some(*f),
    _ => {
      let c = extract_date_components(e)?;
      let mut k = [0.0, 1.0, 1.0, 0.0, 0.0, 0.0];
      for (i, v) in c.iter().enumerate().take(6) {
        k[i] = *v;
      }
      Some(date_to_absolute_seconds(
        k[0] as i64,
        k[1] as i64,
        k[2] as i64,
        k[3] as i64,
        k[4] as i64,
        k[5],
      ))
    }
  }
}

/// Number of DateObject components corresponding to a granularity tag.
fn granularity_component_count(gran: &str) -> usize {
  match gran {
    "Year" => 1,
    "Quarter" | "Month" => 2,
    "Week" | "Day" => 3,
    "Hour" => 4,
    "Minute" => 5,
    _ => 6, // Second, Instant
  }
}

/// End (want_max) or start point of a DateInterval, as a DateObject at the
/// interval's granularity. Handles one or more `{start, end}` ranges.
fn date_interval_endpoint(iargs: &[Expr], want_max: bool) -> Option<Expr> {
  let Expr::List(ranges) = &iargs[0] else {
    return None;
  };
  let granularity = match iargs.get(1) {
    Some(Expr::Identifier(g) | Expr::String(g)) => g.clone(),
    _ => "Day".to_string(),
  };
  let ncomp = granularity_component_count(&granularity);

  let mut best: Option<(f64, Vec<f64>)> = None;
  for r in ranges {
    let Expr::List(pair) = r else {
      return None;
    };
    if pair.len() != 2 {
      return None;
    }
    let endpoint = if want_max { &pair[1] } else { &pair[0] };
    let c = extract_date_components(endpoint)?;
    let t = date_order_key(endpoint)?;
    let better = match &best {
      None => true,
      Some((bt, _)) => {
        if want_max {
          t > *bt
        } else {
          t < *bt
        }
      }
    };
    if better {
      best = Some((t, c));
    }
  }
  let (_, comps) = best?;
  let trimmed: Vec<Expr> = comps
    .iter()
    .take(ncomp)
    .map(|v| {
      if v.fract() == 0.0 {
        Expr::Integer(*v as i128)
      } else {
        Expr::Real(*v)
      }
    })
    .collect();
  Some(call(
    "DateObject",
    vec![Expr::List(trimmed.into()), Expr::String(granularity)],
  ))
}

/// MaxDate[{d1, d2, …}] / MinDate[...] give the latest / earliest date,
/// preserving each element's original form. A DateInterval argument yields its
/// end / start point as a DateObject at the interval's granularity.
pub fn max_min_date_ast(
  args: &[Expr],
  want_max: bool,
) -> Result<Expr, InterpreterError> {
  let head = if want_max { "MaxDate" } else { "MinDate" };
  let unevaluated = || Ok(unevaluated(head, args));
  if args.is_empty() || args.len() > 2 {
    return unevaluated();
  }
  let not_dates = |shown: &Expr| {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{head}::arg: Argument "),
      shown,
      " is not a list of date specifications or a recognized data \
       structure with dates.",
    ));
    unevaluated()
  };
  match &args[0] {
    // An association is searched by its values.
    Expr::Association(pairs) if args.len() == 1 => {
      let values: Vec<Expr> = pairs.iter().map(|(_, v)| v.clone()).collect();
      if values.is_empty()
        || !values.iter().all(|v| date_order_key(v).is_some())
      {
        return not_dates(&Expr::List(values.into()));
      }
      max_min_date_ast(&[Expr::List(values.into())], want_max)
    }
    // The two-argument form is only checked for its data.
    Expr::List(_) if args.len() == 2 => unevaluated(),
    Expr::List(items) => {
      let keys: Option<Vec<f64>> = items.iter().map(date_order_key).collect();
      let Some(keys) = keys.filter(|k| !k.is_empty()) else {
        return not_dates(&args[0]);
      };
      let mut best = 0usize;
      for i in 1..keys.len() {
        let want = if want_max {
          std::cmp::Ordering::Greater
        } else {
          std::cmp::Ordering::Less
        };
        if keys[i].partial_cmp(&keys[best]).is_some_and(|o| o == want) {
          best = i;
        }
      }
      Ok(items[best].clone())
    }
    Expr::FunctionCall { name, args: iargs }
      if name == "DateInterval" && !iargs.is_empty() && args.len() == 1 =>
    {
      date_interval_endpoint(iargs, want_max).map_or_else(unevaluated, Ok)
    }
    // What holds no dates is named.
    other
      if !matches!(other, Expr::FunctionCall { name, .. } if matches!(
        name.as_str(),
        "TimeSeries" | "TemporalData" | "EventSeries" | "DateObject"
      )) =>
    {
      not_dates(other)
    }
    _ => unevaluated(),
  }
}

/// TimeZoneConvert[date, tz] — convert a DateObject between time zones.
/// Numeric offsets work everywhere; named IANA zones resolve through
/// chrono-tz (CLI builds only — the WASM build leaves named zones
/// unevaluated). One-argument form converts to $TimeZone (0.).
pub fn time_zone_convert_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("TimeZoneConvert", args));
  if args.is_empty() || args.len() > 2 {
    return unevaluated();
  }

  // A zone is an offset or a zone name; a symbol or a complex number is
  // neither. Both arguments are reported before giving up.
  let bad_zone = args.get(1).filter(|tz| {
    !matches!(tz, Expr::String(_))
      && !matches!(tz, Expr::Identifier(s) if s == "Automatic")
      && !matches!(
        crate::functions::math_ast::try_eval_to_f64(tz),
        Some(v) if v.is_finite()
      )
      && (matches!(tz, Expr::Identifier(_))
        || crate::functions::predicate_ast::is_numeric_q(tz))
  });
  let date = match &args[0] {
    Expr::FunctionCall { name, args: dargs }
      if name == "DateObject" && !dargs.is_empty() =>
    {
      Some(dargs)
    }
    _ => None,
  };
  if date.is_none() {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "TimeZoneConvert::nodobj: First argument ",
      &args[0],
      " in TimeZoneConvert is not a DateObject.",
    ));
  }
  if let Some(tz) = bad_zone {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "TimeZoneConvert::notz: Argument ",
      tz,
      " in TimeZoneConvert is not a valid TimeZone specification.",
    ));
  }
  let Some(dargs) = date.filter(|_| bad_zone.is_none()) else {
    return unevaluated();
  };
  let Expr::List(components) = &dargs[0] else {
    return unevaluated();
  };

  // Source zone: canonical 4th argument, or a TimeZone -> tz rule, or 0.
  let mut source_tz = Expr::Real(0.0);
  if dargs.len() == 4 && !matches!(&dargs[3], Expr::Rule { .. }) {
    source_tz = dargs[3].clone();
  } else {
    for a in dargs.iter().skip(1) {
      if let Expr::Rule {
        pattern,
        replacement,
      } = a
        && matches!(pattern.as_ref(), Expr::Identifier(p) if p == "TimeZone")
      {
        source_tz = (**replacement).clone();
      }
    }
  }
  // Granularity and calendar to copy into the result.
  let granularity = match dargs.get(1) {
    Some(Expr::Identifier(g) | Expr::String(g)) => g.clone(),
    _ => {
      if components.len() >= 4 {
        "Instant".to_string()
      } else {
        ["Year", "Month", "Day"][components.len() - 1].to_string()
      }
    }
  };
  let calendar = match dargs.get(2) {
    Some(Expr::Identifier(c) | Expr::String(c)) => c.clone(),
    _ => "Gregorian".to_string(),
  };

  let target_tz = args.get(1).cloned().unwrap_or(Expr::Real(0.0));
  // Displayed zone value: numeric offsets print as Reals, names stay.
  let tz_display = |tz: &Expr| -> Option<Expr> {
    match tz {
      Expr::Integer(n) => Some(Expr::Real(*n as f64)),
      Expr::Real(v) => Some(Expr::Real(*v)),
      Expr::String(name) => {
        zone_exists(name).then(|| Expr::String(name.clone()))
      }
      _ => None,
    }
  };
  let Some(target_display) = tz_display(&target_tz) else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "DateObject::zone: Time zone specification ",
      &target_tz,
      " should be a real number, integer or time zone string.",
    ));
    return unevaluated();
  };

  let rebuild = |list: Vec<Expr>, tz: Expr| -> Expr {
    call(
      "DateObject",
      vec![
        Expr::List(list.into()),
        Expr::String(granularity.clone()),
        Expr::String(calendar.clone()),
        tz,
      ],
    )
  };

  // Date-granularity objects only swap the zone label.
  if components.len() <= 3 {
    return Ok(rebuild(components.to_vec(), target_display));
  }

  // Numeric components for offset resolution.
  let as_f64 = |e: &Expr| -> Option<f64> {
    match e {
      Expr::Integer(n) => Some(*n as f64),
      Expr::Real(v) => Some(*v),
      _ => None,
    }
  };
  let nums: Vec<f64> = match components.iter().map(as_f64).collect() {
    Some(v) => v,
    None => return unevaluated(),
  };

  let Some(source_offset) = zone_offset_hours(&source_tz, &nums, true) else {
    return unevaluated();
  };
  let utc: Vec<f64> = {
    let mut u = nums.clone();
    while u.len() < 6 {
      u.push(0.0);
    }
    u[5] -= source_offset * 3600.0;
    u
  };
  let Some(target_offset) = zone_offset_hours(&target_tz, &utc, false) else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "DateObject::zone: Time zone specification ",
      &target_tz,
      " should be a real number, integer or time zone string.",
    ));
    return unevaluated();
  };

  let shift = ((target_offset - source_offset) * 3600.0).round() as i64;
  let mut list: Vec<Expr> = components.to_vec();
  while list.len() < 6 {
    list.push(Expr::Integer(0));
  }
  // Add the shift to the seconds component, preserving its Real-ness.
  list[5] = match &list[5] {
    Expr::Integer(n) => Expr::Integer(n + shift as i128),
    Expr::Real(v) => Expr::Real(v + shift as f64),
    other => other.clone(),
  };
  let Some(normalized) = normalize_date_components(&list) else {
    return unevaluated();
  };
  Ok(rebuild(normalized, target_display))
}

/// Whether a named IANA zone exists (always false in WASM builds).
#[cfg(all(feature = "cli", not(target_arch = "wasm32")))]
fn zone_exists(name: &str) -> bool {
  name.parse::<chrono_tz::Tz>().is_ok()
}
#[cfg(not(all(feature = "cli", not(target_arch = "wasm32"))))]
fn zone_exists(_name: &str) -> bool {
  false
}

/// Whether a zone name is definitely invalid. Only decidable on CLI builds
/// (which bundle the chrono-tz database); WASM builds return false so a
/// possibly-valid name stays silently unevaluated instead of erroring.
#[cfg(all(feature = "cli", not(target_arch = "wasm32")))]
pub(crate) fn zone_name_invalid(name: &str) -> bool {
  !zone_exists(name)
}
#[cfg(not(all(feature = "cli", not(target_arch = "wasm32"))))]
pub(crate) fn zone_name_invalid(_name: &str) -> bool {
  false
}

/// UTC offset in hours of a named IANA zone at a reference date (a
/// date-like expression) or, when `date` is None, at the current instant.
/// Returns None when the zone database is unavailable (WASM), the name is
/// unknown, or the date can't be resolved.
#[cfg(all(feature = "cli", not(target_arch = "wasm32")))]
pub(crate) fn named_zone_offset_at(
  name: &str,
  date: Option<&Expr>,
) -> Option<f64> {
  let comps: Vec<f64> = if let Some(d) = date {
    extract_date_components(d)?
  } else {
    use chrono::{Datelike, Timelike};
    let now = chrono::Utc::now();
    vec![
      now.year() as f64,
      now.month() as f64,
      now.day() as f64,
      now.hour() as f64,
      now.minute() as f64,
      now.second() as f64,
    ]
  };
  named_zone_offset(name, &comps, false)
}
#[cfg(not(all(feature = "cli", not(target_arch = "wasm32"))))]
pub(crate) fn named_zone_offset_at(
  _name: &str,
  _date: Option<&Expr>,
) -> Option<f64> {
  None
}

/// UTC offset in hours for a zone spec. For named zones, `local` selects
/// whether the components are zone-local wall time (source side) or UTC
/// (target side).
fn zone_offset_hours(
  tz: &Expr,
  components: &[f64],
  local: bool,
) -> Option<f64> {
  match tz {
    Expr::Integer(n) => Some(*n as f64),
    Expr::Real(v) => Some(*v),
    Expr::String(name) => named_zone_offset(name, components, local),
    _ => None,
  }
}

#[cfg(all(feature = "cli", not(target_arch = "wasm32")))]
fn named_zone_offset(name: &str, c: &[f64], local: bool) -> Option<f64> {
  use chrono::{Offset, TimeZone};
  let tz: chrono_tz::Tz = name.parse().ok()?;
  let (y, mo, d) = (
    c[0] as i32,
    c.get(1).copied().unwrap_or(1.0) as u32,
    c.get(2).copied().unwrap_or(1.0) as u32,
  );
  let h = c.get(3).copied().unwrap_or(0.0);
  let mi = c.get(4).copied().unwrap_or(0.0);
  let sec = c.get(5).copied().unwrap_or(0.0);
  // Roll sub-day components into whole seconds from midnight; the date
  // itself may need normalizing when the UTC shift crossed midnight.
  let total = (h * 3600.0 + mi * 60.0 + sec).floor() as i64;
  let date = chrono::NaiveDate::from_ymd_opt(y, mo, d)?;
  let datetime = date.and_hms_opt(0, 0, 0)? + chrono::Duration::seconds(total);
  let offset_secs = if local {
    tz.from_local_datetime(&datetime)
      .earliest()?
      .offset()
      .fix()
      .local_minus_utc()
  } else {
    tz.offset_from_utc_datetime(&datetime)
      .fix()
      .local_minus_utc()
  };
  Some(offset_secs as f64 / 3600.0)
}
#[cfg(not(all(feature = "cli", not(target_arch = "wasm32"))))]
fn named_zone_offset(_name: &str, _c: &[f64], _local: bool) -> Option<f64> {
  None
}

/// The `(hours, minutes, seconds)` of the first clock time ("12:30:05") in a
/// date string.
fn clock_time_of(text: &str) -> Option<Vec<f64>> {
  let word = text
    .split(|c: char| c.is_whitespace() || c == 'T')
    .find(|w| w.contains(':'))?;
  let mut parts = word
    .split(':')
    .map(|p| p.parse::<f64>().ok())
    .collect::<Option<Vec<f64>>>()?;
  parts.resize(3, 0.0);
  Some(parts)
}

fn is_sub_day_unit(unit: &str) -> bool {
  matches!(
    unit.to_ascii_lowercase().trim_end_matches('s'),
    "hour" | "minute" | "second"
  )
}

/// A `DatePlus` increment as `(amount, unit)` pairs: `{n, "unit"}`, a list
/// of such pairs, or `Quantity[n, "unit"]`. `None` for anything else.
fn parse_increments(delta: &Expr) -> Option<Vec<(f64, String)>> {
  let number = |e: &Expr| match e {
    Expr::Integer(n) => Some(*n as f64),
    Expr::Real(f) => Some(*f),
    _ => None,
  };
  let unit = |e: &Expr| match e {
    Expr::String(s) | Expr::Identifier(s) => Some(s.clone()),
    _ => None,
  };
  let pair = |e: &Expr| match e {
    Expr::List(p) if p.len() == 2 => Some((number(&p[0])?, unit(&p[1])?)),
    Expr::FunctionCall { name, args }
      if name == "Quantity" && args.len() == 2 =>
    {
      Some((number(&args[0])?, unit(&args[1])?))
    }
    _ => None,
  };
  match delta {
    Expr::Integer(_) | Expr::Real(_) => {
      Some(vec![(number(delta)?, "Day".to_string())])
    }
    Expr::List(items) => match pair(delta) {
      Some(single) => Some(vec![single]),
      None => items.iter().map(pair).collect(),
    },
    _ => Some(vec![pair(delta)?]),
  }
}

/// Adds increments to a date with a time of day. Years and months move the
/// calendar fields (clamping the day); days, weeks, hours, minutes and
/// seconds move the absolute time.
fn date_plus_with_time(
  components: &[f64],
  increments: &[(f64, String)],
  real_seconds: bool,
) -> Expr {
  let get = |i: usize| components.get(i).copied().unwrap_or(0.0);
  let mut y = components[0] as i64;
  let mut m = if components.len() > 1 {
    get(1) as i64
  } else {
    1
  };
  let mut d = if components.len() > 2 {
    get(2) as i64
  } else {
    1
  };
  let mut secs = get(3) * 3600.0 + get(4) * 60.0 + get(5);
  for (n, unit) in increments {
    let lower = unit.to_ascii_lowercase();
    let seconds = match lower.trim_end_matches('s') {
      "year" | "month" => {
        let per_unit = if lower.starts_with("year") { 12 } else { 1 };
        let whole_units = n.trunc() as i64;
        let fraction = n - n.trunc();
        (y, m, d) = add_months_clamped(y, m, d, whole_units * per_unit);
        if fraction == 0.0 {
          continue;
        }
        // A fractional year or month covers that fraction of the span
        // from the current date to the same date one unit later (or
        // earlier, for a negative fraction).
        let step = if fraction < 0.0 { -per_unit } else { per_unit };
        let (ny, nm, nd) = add_months_clamped(y, m, d, step);
        let span = (date_to_absolute_days(ny, nm, nd)
          - date_to_absolute_days(y, m, d))
        .abs() as f64;
        fraction * span * 86400.0
      }
      "week" => n * 604800.0,
      "day" => n * 86400.0,
      "hour" => n * 3600.0,
      "minute" => n * 60.0,
      "second" => *n,
      _ => 0.0,
    };
    secs += seconds;
    let carry = (secs / 86400.0).floor();
    secs -= carry * 86400.0;
    (y, m, d) =
      absolute_days_to_date(date_to_absolute_days(y, m, d) + carry as i64);
  }
  let whole = secs.floor() as i64;
  let (hour, minute) = (whole / 3600, whole % 3600 / 60);
  let second = secs - (whole / 60 * 60) as f64;
  // The result is as long as the date it was given, and longer only as far
  // as the clock fields that came out nonzero (`{2026, 12, 31}` plus 25
  // hours is `{2027, 1, 1, 1}`, plus 24 hours stays `{2027, 1, 1}`). A
  // fractional clock field in the date spreads over the full date list.
  let fractional_clock = components.iter().skip(3).any(|c| c.fract() != 0.0);
  let mut len = if fractional_clock {
    6
  } else {
    components.len().max(3)
  };
  if second != 0.0 {
    len = 6;
  } else if minute != 0 {
    len = len.max(5);
  } else if hour != 0 {
    len = len.max(4);
  }
  // Seconds stay exact unless the date carried inexact seconds or the sum
  // has a fractional second.
  let seconds = if real_seconds || second.fract() != 0.0 {
    Expr::Real(second)
  } else {
    Expr::Integer(second as i128)
  };
  let fields = [
    Expr::Integer(y as i128),
    Expr::Integer(m as i128),
    Expr::Integer(d as i128),
    Expr::Integer(hour as i128),
    Expr::Integer(minute as i128),
    seconds,
  ];
  Expr::List(fields[..len].to_vec().into())
}

/// The part of a `DatePlus` increment that is none: the unit of an
/// `{n, unit}` pair that names no calendar unit, or the whole increment
/// when it is no number, quantity or list of pairs.
fn unrecognized_increment(delta: &Expr) -> Option<&Expr> {
  fn calendar_unit(u: &str) -> bool {
    let u = u.strip_suffix('s').unwrap_or(u);
    matches!(
      u,
      "Year"
        | "Quarter"
        | "Month"
        | "Week"
        | "Day"
        | "Hour"
        | "Minute"
        | "Second"
        | "Decade"
        | "Century"
        | "Centurie"
        | "Millennium"
        | "Millennia"
        | "BusinessDay"
        | "Weekday"
        | "Weekend"
        | "Monday"
        | "Tuesday"
        | "Wednesday"
        | "Thursday"
        | "Friday"
        | "Saturday"
        | "Sunday"
    ) || u.starts_with("Year")
  }
  // `Some(None)` for a valid pair, `Some(Some(unit))` for a pair with an
  // unknown unit, `None` for no pair.
  fn pair(e: &Expr) -> Option<Option<&Expr>> {
    let Expr::List(p) = e else { return None };
    let [n, unit] = p.as_slice() else { return None };
    if !crate::functions::predicate_ast::is_numeric_q(n) {
      return None;
    }
    match unit {
      Expr::String(u) | Expr::Identifier(u) => {
        Some((!calendar_unit(u)).then_some(unit))
      }
      _ => None,
    }
  }
  match delta {
    _ if crate::functions::predicate_ast::is_numeric_q(delta) => None,
    Expr::FunctionCall { name, .. } if name == "Quantity" => None,
    Expr::List(items) => {
      if let Some(bad) = pair(delta) {
        return bad;
      }
      for item in items {
        match item {
          Expr::FunctionCall { name, .. } if name == "Quantity" => {}
          _ => match pair(item) {
            Some(None) => {}
            Some(Some(bad)) => return Some(bad),
            None => return Some(delta),
          },
        }
      }
      None
    }
    _ => Some(delta),
  }
}

pub fn date_plus_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Ok(unevaluated("DatePlus", args));
  }

  let date_arg = crate::evaluator::evaluate_expr_to_expr(&args[0])?;
  let delta_arg = crate::evaluator::evaluate_expr_to_expr(&args[1])?;

  if let Some(bad) = unrecognized_increment(&delta_arg) {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text("DatePlus::inc: ".to_string()),
      crate::syntax::MessagePiece::Expr(bad),
      crate::syntax::MessagePiece::Text(
        " is not a recognized calendar increment specification for DatePlus."
          .to_string(),
      ),
    ]));
    return Ok(unevaluated("DatePlus", args));
  }

  // A number is an absolute time and stays one: `DatePlus[0, 1]` is 86400.
  let seconds = crate::functions::math_ast::expr_to_rational(&date_arg)
    .is_some()
    || matches!(&date_arg, Expr::Real(_));
  if seconds {
    let whole = crate::evaluator::evaluate_function_call_ast(
      "Floor",
      std::slice::from_ref(&date_arg),
    )?;
    let absolute = |e: &Expr| {
      crate::evaluator::evaluate_function_call_ast(
        "AbsoluteTime",
        std::slice::from_ref(e),
      )
    };
    let start = date_list_ast(std::slice::from_ref(&whole))?;
    let moved = date_plus_ast(&[start, delta_arg.clone()])?;
    if !matches!(moved, Expr::List(_)) {
      return Ok(call("DatePlus", vec![date_arg, delta_arg]));
    }
    let shift = crate::evaluator::evaluate_function_call_ast(
      "Round",
      &[minus2(absolute(&moved)?, whole)],
    )?;
    return crate::evaluator::evaluate_function_call_ast(
      "Plus",
      &[date_arg, shift],
    );
  }

  let no_date = match &date_arg {
    Expr::Association(_) => true,
    Expr::List(items) => items.iter().any(|i| {
      !matches!(i, Expr::Integer(_) | Expr::Real(_) | Expr::String(_))
        && crate::functions::math_ast::try_eval_to_f64(i).is_none()
    }),
    Expr::Constant(_) => true,
    other => is_uninterpretable_date_spec(other),
  };
  if no_date || matches!(&date_arg, Expr::List(items) if items.is_empty()) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "DatePlus::date: Expression ",
      &date_arg,
      " cannot be interpreted as a date specification.",
    ));
    return Ok(unevaluated("DatePlus", args));
  }

  // A date string comes back as a date string, in DateString's form:
  // DatePlus["Jan 1 2012", 3] is "Wed 4 Jan 2012 00:00:00".
  if let Expr::String(text) = &date_arg
    && let Some(mut components) = extract_date_components(&date_arg)
  {
    // The clock time of "Tue 27 Oct 2026 12:30:05" is part of the date.
    if components.len() == 3
      && let Some(clock) = clock_time_of(text)
    {
      components.extend(clock);
    }
    let list = Expr::List(
      components
        .iter()
        .map(|c| {
          if c.fract() == 0.0 {
            Expr::Integer(*c as i128)
          } else {
            Expr::Real(*c)
          }
        })
        .collect(),
    );
    let moved = date_plus_ast(&[list, delta_arg.clone()])?;
    if matches!(moved, Expr::List(_)) {
      return crate::evaluator::evaluate_function_call_ast(
        "DateString",
        &[moved],
      );
    }
    return Ok(moved);
  }

  // Track whether the input is a DateObject so we can wrap the result
  let input_is_date_object = matches!(&date_arg, Expr::FunctionCall { name, .. } if name == "DateObject");

  let Some(components) = extract_date_components(&date_arg) else {
    return Ok(call("DatePlus", vec![date_arg, delta_arg]));
  };
  // A date needs at least a year; an empty specification has none, and
  // indexing it used to abort the whole evaluation.
  if components.is_empty() {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "DatePlus::date: Expression ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(&date_arg),
      crate::syntax::MessagePiece::Text(
        " cannot be interpreted as a date specification.".to_string(),
      ),
    ]));
    return Ok(unevaluated("DatePlus", args));
  }

  let year = components[0] as i64;
  let month = if components.len() > 1 {
    components[1] as i64
  } else {
    1
  };
  let day = if components.len() > 2 {
    components[2] as i64
  } else {
    1
  };
  let input_len = components.len();

  // Seconds stay inexact when the date had inexact seconds or an inexact
  // number of seconds is added: `{2., "Second"}` gives `2.`, while
  // `{0.5, "Minute"}` is an exact 30 seconds.
  fn real_seconds_increment(e: &Expr) -> bool {
    match e {
      Expr::List(items) => match items.as_slice() {
        [Expr::Real(_), Expr::String(u) | Expr::Identifier(u)] => {
          u.starts_with("Second")
        }
        _ => items.iter().any(real_seconds_increment),
      },
      Expr::FunctionCall { name, args } if name == "Quantity" => {
        matches!(args.as_slice(), [Expr::Real(_), Expr::String(u)]
          if u.starts_with("Second"))
      }
      _ => false,
    }
  }
  let date_list = match &date_arg {
    Expr::FunctionCall { name, args } if name == "DateObject" => args.first(),
    other => Some(other),
  };
  // An increment past 10^15 units leaves the calendar arithmetic's
  // integer range; such a call stays as it is.
  if parse_increments(&delta_arg)
    .is_some_and(|incs| incs.iter().any(|(n, _)| n.abs() >= 1e15))
    || matches!(&delta_arg, Expr::BigInteger(_))
  {
    return Ok(unevaluated("DatePlus", args));
  }
  let real_seconds = matches!(date_list, Some(Expr::List(items))
    if matches!(items.get(5), Some(Expr::Real(_))))
    || real_seconds_increment(&delta_arg);

  // A date with a clock time, or an increment in hours, minutes or seconds,
  // moves through the time of day too.
  if !input_is_date_object
    && let Some(increments) = parse_increments(&delta_arg)
    && (components.len() > 3
      || increments
        .iter()
        .any(|(n, unit)| is_sub_day_unit(unit) || n.fract() != 0.0))
  {
    return Ok(date_plus_with_time(&components, &increments, real_seconds));
  }
  // A DateObject with a clock time (an "Instant") moves through the time
  // of day as well and keeps its granularity, calendar and time zone.
  if input_is_date_object
    && components.len() > 3
    && let Some(increments) = parse_increments(&delta_arg)
    && let Expr::FunctionCall { args: dargs, .. } = &date_arg
    && let moved @ Expr::List(_) =
      date_plus_with_time(&components, &increments, real_seconds)
  {
    let mut new_args = vec![moved];
    new_args.extend(dargs.iter().skip(1).cloned());
    return Ok(call("DateObject", new_args));
  }

  // Calculate total days to add
  let total_days = match &delta_arg {
    Expr::Integer(n) => *n as i64,
    Expr::Real(f) => *f as i64,
    Expr::List(items) => {
      // A delta is either a single {n, "unit"} pair or a list of such pairs
      // ({{1, "Month"}, {-1, "Day"}}). Normalize to a list of pairs, then
      // apply each in order to a running date so that, e.g.,
      // {{1, "Month"}, {-1, "Day"}} adds a month then subtracts a day (the
      // last day of the month). Month/Year increments adjust calendar fields
      // (clamping the day to the new month length); Day/Week increments shift
      // by absolute days.
      let unit_of = |e: &Expr| -> Option<String> {
        match e {
          Expr::String(s) | Expr::Identifier(s) => Some(s.clone()),
          _ => None,
        }
      };
      let pairs: Vec<(i64, String)> = if items.len() == 2
        && matches!(&items[0], Expr::Integer(_) | Expr::Real(_))
        && unit_of(&items[1]).is_some()
      {
        // Single {n, "unit"} pair.
        let n = match &items[0] {
          Expr::Integer(n) => *n as i64,
          Expr::Real(f) => *f as i64,
          _ => 0,
        };
        vec![(n, unit_of(&items[1]).unwrap())]
      } else {
        // List of {n, "unit"} pairs.
        items
          .iter()
          .filter_map(|item| match item {
            Expr::List(pair) if pair.len() == 2 => {
              let n = match &pair[0] {
                Expr::Integer(n) => *n as i64,
                Expr::Real(f) => *f as i64,
                _ => 0,
              };
              unit_of(&pair[1]).map(|u| (n, u))
            }
            _ => None,
          })
          .collect()
      };

      let mut y = year;
      let mut m = month;
      let mut d = day;
      for (n, unit) in &pairs {
        let n = *n;
        // Units accept singular and plural spellings ("Day"/"Days").
        match unit.to_ascii_lowercase().trim_end_matches('s') {
          "day" | "week" => {
            let shift = if unit.to_ascii_lowercase().starts_with("week") {
              n * 7
            } else {
              n
            };
            let abs = date_to_absolute_days(y, m, d) + shift;
            let (ny, nm, nd) = absolute_days_to_date(abs);
            y = ny;
            m = nm;
            d = nd;
          }
          "month" => {
            m += n;
            while m > 12 {
              m -= 12;
              y += 1;
            }
            while m < 1 {
              m += 12;
              y -= 1;
            }
            d = d.min(days_in_month(y, m));
          }
          "year" | "quarter" | "decade" | "century" | "centurie"
          | "millennium" | "millennia" => {
            let lower = unit.to_ascii_lowercase();
            if lower.starts_with("quarter") {
              m += 3 * n;
              y += (m - 1).div_euclid(12);
              m = (m - 1).rem_euclid(12) + 1;
            } else {
              y += n
                * match lower.chars().next() {
                  Some('d') => 10,
                  Some('c') => 100,
                  Some('m') => 1000,
                  _ => 1,
                };
            }
            d = d.min(days_in_month(y, m));
          }
          // Steps to the next (or previous) day of a kind: a weekday, a
          // weekend day or a named day of the week.
          other => {
            // 2020-01-01 was a Wednesday; Monday is 0.
            let reference = date_to_absolute_days(2020, 1, 1);
            let weekday = |abs: i64| (abs - reference + 2).rem_euclid(7);
            let named = [
              "monday",
              "tuesday",
              "wednesday",
              "thursday",
              "friday",
              "saturday",
              "sunday",
            ]
            .iter()
            .position(|day| *day == other);
            let wanted = |abs: i64| match other {
              "businessday" | "weekday" => weekday(abs) < 5,
              "weekend" => weekday(abs) >= 5,
              _ => named.is_some_and(|k| weekday(abs) == k as i64),
            };
            if named.is_none()
              && !matches!(other, "businessday" | "weekday" | "weekend")
            {
              continue;
            }
            let mut abs = date_to_absolute_days(y, m, d);
            let step = n.signum();
            for _ in 0..n.abs() {
              abs += step;
              while !wanted(abs) {
                abs += step;
              }
            }
            let (ny, nm, nd) = absolute_days_to_date(abs);
            y = ny;
            m = nm;
            d = nd;
          }
        }
      }
      return Ok(make_date_result(y, m, d, input_len, input_is_date_object));
    }
    // Quantity[n, "unit"] — treat as a single {n, "unit"} pair
    Expr::FunctionCall {
      name: fname,
      args: qargs,
    } if fname == "Quantity" && qargs.len() == 2 => {
      let n = match &qargs[0] {
        Expr::Integer(n) => *n as i64,
        Expr::Real(f) => *f as i64,
        _ => 0,
      };
      let unit = match &qargs[1] {
        Expr::String(s) => s.clone(),
        Expr::Identifier(s) => s.clone(),
        _ => String::new(),
      };
      match unit.as_str() {
        "Day" | "Days" | "days" | "day" => n,
        "Week" | "Weeks" | "weeks" | "week" => n * 7,
        "Month" | "Months" | "months" | "month" => {
          let mut new_month = month + n;
          let mut new_year = year;
          while new_month > 12 {
            new_month -= 12;
            new_year += 1;
          }
          while new_month < 1 {
            new_month += 12;
            new_year -= 1;
          }
          let new_day = day.min(days_in_month(new_year, new_month));
          return Ok(make_date_result(
            new_year,
            new_month,
            new_day,
            input_len,
            input_is_date_object,
          ));
        }
        "Year" | "Years" | "years" | "year" => {
          let new_year = year + n;
          let new_day = day.min(days_in_month(new_year, month));
          return Ok(make_date_result(
            new_year,
            month,
            new_day,
            input_len,
            input_is_date_object,
          ));
        }
        // Sub-day time units are valid calendar increments in Wolfram, but
        // Woxi does not yet carry the time-of-day component, so it keeps the
        // (approximate) day-based behavior rather than rejecting them.
        "Hour" | "Hours" | "hour" | "hours" | "Minute" | "Minutes"
        | "minute" | "minutes" | "Second" | "Seconds" | "second"
        | "seconds" => n,
        // Any other unit (e.g. "Meters", "Kilograms") is not a calendar
        // increment: emit the incompatible-unit messages and stay unevaluated,
        // rather than silently treating the magnitude as a number of days.
        _ => {
          crate::emit_message(&format!(
            "UnitConvert::compat: {unit} and MixedUnit[{{Years, Months, Days, \
             Hours, Minutes, Seconds}}] are incompatible units."
          ));
          crate::emit_message(&format!(
            "DatePlus::inc: {} is not a recognized calendar increment \
             specification for DatePlus.",
            quantity_increment_text(&qargs[0], &unit)
          ));
          return Ok(call("DatePlus", vec![date_arg, delta_arg]));
        }
      }
    }
    _ => {
      return Ok(call("DatePlus", vec![date_arg, delta_arg]));
    }
  };

  let abs_days = date_to_absolute_days(year, month, day) + total_days;
  let (ny, nm, nd) = absolute_days_to_date(abs_days);
  Ok(make_date_result(
    ny,
    nm,
    nd,
    input_len,
    input_is_date_object,
  ))
}

/// Renders a `Quantity` magnitude and unit the way Wolfram names it in the
/// `DatePlus::inc` message: the lowercased unit, singular when the magnitude
/// is exactly 1 and plural otherwise, e.g. `5 meters`, `1 meter`.
fn quantity_increment_text(magnitude: &Expr, unit: &str) -> String {
  let unit_lower = unit.to_ascii_lowercase();
  let is_one = matches!(magnitude, Expr::Integer(1));
  let word = if is_one {
    unit_lower
      .strip_suffix('s')
      .unwrap_or(&unit_lower)
      .to_string()
  } else if unit_lower.ends_with('s') {
    unit_lower
  } else {
    format!("{unit_lower}s")
  };
  format!("{} {}", expr_to_string(magnitude), word)
}

fn make_date_result(
  y: i64,
  m: i64,
  d: i64,
  input_len: usize,
  as_date_object: bool,
) -> Expr {
  if as_date_object {
    call(
      "DateObject",
      vec![
        Expr::List(
          vec![
            Expr::Integer(y as i128),
            Expr::Integer(m as i128),
            Expr::Integer(d as i128),
          ]
          .into(),
        ),
        str_expr("Day"),
      ],
    )
  } else if input_len <= 3 {
    Expr::List(
      vec![
        Expr::Integer(y as i128),
        Expr::Integer(m as i128),
        Expr::Integer(d as i128),
      ]
      .into(),
    )
  } else {
    make_date_list(y, m, d, 0, 0, 0.0)
  }
}

/// Advance `(y, m, d)` by `k` months, clamping the day to the last valid day
/// of the resulting month (matching DatePlus / Wolfram calendar arithmetic).
/// `k` may be negative.
fn add_months_clamped(y: i64, m: i64, d: i64, k: i64) -> (i64, i64, i64) {
  let total = (m - 1) + k;
  let new_y = y + total.div_euclid(12);
  let new_m = total.rem_euclid(12) + 1;
  let new_d = d.min(days_in_month(new_y, new_m));
  (new_y, new_m, new_d)
}

/// DateDifference[date1, date2] — difference in days
/// DateDifference[date1, date2, "unit"] — difference in given unit
/// A date argument that Wolfram reports as un-interpretable via a `::date`
/// message: a bare symbol or an arbitrary (non date-producing) function call.
/// Numbers, strings and lists are left to the normal date extractors.
fn is_uninterpretable_date_spec(e: &Expr) -> bool {
  match e {
    Expr::Rule { .. }
    | Expr::RuleDelayed { .. }
    | Expr::Function { .. }
    | Expr::NamedFunction { .. } => true,
    // A date list names at least its year.
    Expr::List(items) => {
      items.is_empty()
        || (items.len() <= 6
          && items.iter().any(|i| matches!(i, Expr::Integer(_)))
          && items.iter().any(|i| {
            matches!(i, Expr::Identifier(n) if n != "Automatic")
          }))
        || items.iter().any(|i| {
          crate::functions::predicate_ast::is_numeric_q(i)
            && !crate::syntax::contains_inexact(i)
            && crate::functions::math_ast::expr_to_rational(i).is_none()
        })
        // Only days and what is below them come in fractions.
        || items.iter().take(2).any(|i| {
          crate::functions::math_ast::try_eval_to_f64(i)
            .is_some_and(|v| v.fract() != 0.0)
        })
    }
    Expr::Identifier(name) => {
      !matches!(name.as_str(), "Today" | "Now" | "Yesterday" | "Tomorrow")
    }
    Expr::FunctionCall { name, .. } => !matches!(
      name.as_str(),
      "DateObject"
        | "DateList"
        | "DateString"
        | "AbsoluteTime"
        | "FromAbsoluteTime"
        | "FromUnixTime"
        | "TimeObject"
        | "Today"
        | "Now"
        | "Yesterday"
        | "Tomorrow"
        | "Quantity"
    ),
    _ => false,
  }
}

/// If any of the given date-position arguments (evaluated) cannot be
/// interpreted as a date specification and is clearly non-date (a symbol or an
/// arbitrary function call), emit the `head::date` message for the first such
/// argument and return the whole call `head[args...]` unevaluated. Returns
/// `None` when every date argument looks interpretable, so the caller can
/// proceed with its normal computation. Mirrors Wolfram, which reports the
/// first un-interpretable date and leaves the expression unevaluated.
pub fn date_spec_error(
  head: &str,
  args: &[Expr],
  date_args: &[Expr],
) -> Option<Expr> {
  // Every argument that is no date is reported, as in wolframscript
  // (`DateDifference[x, y]` names both).
  let mut failed = false;
  // Text that names no date.
  let is_unreadable = |e: &Expr| {
    matches!(e, Expr::String(_))
      && matches!(head, "DayCount" | "DayRange" | "DateDifference")
      && crate::quietly(|| date_list_ast(std::slice::from_ref(e)))
        .is_ok_and(|parsed| !matches!(parsed, Expr::List(_)))
  };
  if head == "DateDifference" {
    for text in date_args.iter().filter(|a| is_unreadable(a)) {
      crate::emit_message(&crate::syntax::format_message_slots(
        "DateDifference::str: -- Message text not found -- ({}) (Automatic)",
        &[text],
      ));
    }
    // After a date, text can be an increment as well.
    if let [first, second] = date_args
      && args.len() == 2
      && is_unreadable(second)
      && !is_unreadable(first)
      && !is_uninterpretable_date_spec(first)
    {
      crate::emit_message(&crate::syntax::format_message_slots(
        "DateDifference::inc: {} is not a recognized calendar increment \
         specification for DateDifference.",
        &[second],
      ));
      return Some(unevaluated(head, args));
    }
  }
  for a in date_args {
    let ev =
      crate::evaluator::evaluate_expr_to_expr(a).unwrap_or_else(|_| a.clone());
    if is_uninterpretable_date_spec(&ev) || is_unreadable(&ev) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{head}::date: Expression "),
        &ev,
        " cannot be interpreted as a date specification.",
      ));
      failed = true;
    }
  }
  failed.then(|| unevaluated(head, args))
}

pub fn date_difference_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // An option DateDifference does not have (after the first date).
  if let Some(unknown) = args.iter().skip(1).find_map(|a| match a {
    Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
      match pattern.as_ref() {
        Expr::Identifier(n) | Expr::String(n)
          if !matches!(
            n.as_str(),
            "CalendarType" | "DayCountConvention" | "Method"
          ) =>
        {
          Some(n.clone())
        }
        _ => None,
      }
    }
    _ => None,
  }) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("DateDifference::optx: Unknown option {unknown} in "),
      &unevaluated("DateDifference", args),
      ".",
    ));
    return Ok(unevaluated("DateDifference", args));
  }
  // A lone date is measured from today.
  if let [date] = args {
    if let Some(unevaluated) = date_spec_error("DateDifference", args, args) {
      return Ok(unevaluated);
    }
    return date_difference_ast(&[
      Expr::Identifier("Today".to_string()),
      date.clone(),
    ]);
  }
  if args.len() > 3 {
    return Ok(unevaluated("DateDifference", args));
  }
  // `DateDifference[date, units]` with a list of unit names (`{}` among
  // them) measures from today to `date`.
  if args.len() == 2 {
    let second = crate::evaluator::evaluate_expr_to_expr(&args[1])?;
    if let Expr::List(items) = &second
      && items.iter().all(|u| matches!(u, Expr::String(_)))
    {
      if let Some(unevaluated) =
        date_spec_error("DateDifference", args, &args[..1])
      {
        return Ok(unevaluated);
      }
      return date_difference_ast(&[
        Expr::Identifier("Today".to_string()),
        args[0].clone(),
        second,
      ]);
    }
  }

  if let Some(unevaluated) = date_spec_error("DateDifference", args, &args[..2])
  {
    return Ok(unevaluated);
  }

  // A number is an absolute time: seconds since the start of 1900.
  let as_date = |e: Expr| -> Expr {
    let seconds = match &e {
      Expr::Integer(n) if n.unsigned_abs() <= 1 << 53 => *n as f64,
      Expr::Real(f) if f.is_finite() => *f,
      _ => return e,
    };
    let (y, mo, d, h, mi, sec) = absolute_seconds_to_date(seconds);
    let sec = match &e {
      Expr::Integer(_) => Expr::Integer(sec.round() as i128),
      _ => Expr::Real(sec),
    };
    Expr::List(
      vec![
        Expr::Integer(y as i128),
        Expr::Integer(mo as i128),
        Expr::Integer(d as i128),
        Expr::Integer(h as i128),
        Expr::Integer(mi as i128),
        sec,
      ]
      .into(),
    )
  };
  let date1 = as_date(crate::evaluator::evaluate_expr_to_expr(&args[0])?);
  let date2 = as_date(crate::evaluator::evaluate_expr_to_expr(&args[1])?);

  let Some(c1) = extract_date_components(&date1) else {
    return Ok(unevaluated("DateDifference", args));
  };
  let Some(c2) = extract_date_components(&date2) else {
    return Ok(unevaluated("DateDifference", args));
  };

  // A date with a machine-real component makes every fraction a machine
  // real; exact dates give exact sub-week fractions (`1641/4` days).
  let inexact = contains_machine_real(&date1) || contains_machine_real(&date2);
  let units = match args.get(2) {
    None => Expr::List(vec![].into()),
    Some(u) => crate::evaluator::evaluate_expr_to_expr(u)?,
  };
  let unit_names: Vec<&Expr> = match &units {
    Expr::List(items) => items.iter().collect(),
    other => vec![other],
  };
  if let Some(bad) = unit_names.iter().find(|u| match u {
    Expr::String(s) => !is_date_difference_unit(s),
    _ => false,
  }) {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("DateDifference::inc: ".to_string()),
crate::syntax::MessagePiece::Expr(bad),
crate::syntax::MessagePiece::Text(" is not a recognized calendar increment specification for DateDifference.".to_string()),
]));
    return Ok(unevaluated("DateDifference", args));
  }
  Ok(
    date_difference_in_units(&c1, &c2, &units, inexact)
      .unwrap_or_else(|| unevaluated_date_difference(&c1, &c2, &units)),
  )
}

/// Whether a machine real appears anywhere in `e`.
fn contains_machine_real(e: &Expr) -> bool {
  match e {
    Expr::Real(_) => true,
    Expr::List(items) => items.iter().any(contains_machine_real),
    Expr::FunctionCall { args, .. } => args.iter().any(contains_machine_real),
    _ => false,
  }
}

/// A `DateDifference` unit: a number of calendar months (`Year`, `Month`)
/// or of seconds, its rank (largest first) and its plural name.
#[derive(Clone, Copy)]
enum DateDiffStep {
  Months(i64),
  Millis(i64),
}

fn date_difference_unit(name: &str) -> Option<(usize, DateDiffStep, &str)> {
  Some(match name {
    "Year" => (0, DateDiffStep::Months(12), "Years"),
    "Quarter" => (1, DateDiffStep::Months(3), "QuarterYears"),
    "Month" => (2, DateDiffStep::Months(1), "Months"),
    "Week" => (3, DateDiffStep::Millis(WEEK_MS), "Weeks"),
    "Day" => (4, DateDiffStep::Millis(86_400_000), "Days"),
    "Hour" => (5, DateDiffStep::Millis(3_600_000), "Hours"),
    "Minute" => (6, DateDiffStep::Millis(60_000), "Minutes"),
    "Second" => (7, DateDiffStep::Millis(1_000), "Seconds"),
    "Millisecond" => (8, DateDiffStep::Millis(1), "Milliseconds"),
    _ => return None,
  })
}

const WEEK_MS: i64 = 604_800_000;

/// The units wolframscript measures in years and scales: a decade is the
/// `"Year"` result times 0.1.
fn date_difference_year_multiple(name: &str) -> Option<(f64, &str)> {
  Some(match name {
    "Decade" => (10.0, "Decades"),
    "Century" => (100.0, "Centuries"),
    "Millennium" => (1000.0, "Millennia"),
    _ => return None,
  })
}

/// Whether `name` is a unit `DateDifference` takes.
fn is_date_difference_unit(name: &str) -> bool {
  date_difference_unit(name).is_some()
    || date_difference_year_multiple(name).is_some()
}

/// `date2 − date1` in `units`: a unit name, a list of them (`{}` is days)
/// or `None` for a unit it does not know.
///
/// As in wolframscript the units are taken largest first. Every unit but
/// the last takes whole steps from `date1` towards `date2`; calendar steps
/// are months added to `date1`'s own day, clamped to the month's end. The
/// last unit takes the rest: a calendar unit as whole steps plus the
/// remainder over the length of the step that begins where they end, a
/// fixed one as the remaining time over its length — exact below a week
/// unless a week or an inexact date came before.
fn date_difference_in_units(
  c1: &[f64],
  c2: &[f64],
  units: &Expr,
  inexact: bool,
) -> Option<Expr> {
  let names: Vec<String> = match units {
    Expr::String(s) | Expr::Identifier(s) => vec![s.clone()],
    Expr::List(items) if items.is_empty() => vec!["Day".to_string()],
    Expr::List(items) => items
      .iter()
      .map(|u| match u {
        Expr::String(s) | Expr::Identifier(s) => Some(s.clone()),
        _ => None,
      })
      .collect::<Option<_>>()?,
    _ => return None,
  };
  if let [name] = names.as_slice()
    && let Some((years, plural)) = date_difference_year_multiple(name)
  {
    let in_years = date_difference_in_units(
      c1,
      c2,
      &Expr::String("Year".to_string()),
      inexact,
    )?;
    let Expr::FunctionCall { args, .. } = &in_years else {
      return None;
    };
    // Scaled by the reciprocal, as wolframscript rounds it.
    let v =
      crate::functions::math_ast::try_eval_to_f64(&args[0])? * (1.0 / years);
    let v = if v == v.floor() && v.abs() < 1e18 {
      Expr::Integer(v as i128)
    } else {
      Expr::Real(v)
    };
    return Some(call("Quantity", vec![v, str_expr(plural)]));
  }
  let mut steps = names
    .iter()
    .map(|n| date_difference_unit(n))
    .collect::<Option<Vec<_>>>()?;
  steps.sort_by_key(|(rank, ..)| *rank);
  let mixed = steps.len() > 1;

  let part =
    |c: &[f64], i: usize, default: f64| c.get(i).copied().unwrap_or(default);
  let (y1, m1, d1) = (
    c1[0] as i64,
    part(c1, 1, 1.0) as i64,
    part(c1, 2, 1.0) as i64,
  );
  // A fractional day, hour or minute carries on into the smaller ones
  // (`{2026, 1, 1.5}` is noon).
  let fraction = |v: f64| v - v.trunc();
  let at_seconds = |c: &[f64]| {
    date_to_absolute_seconds(
      c[0] as i64,
      part(c, 1, 1.0) as i64,
      part(c, 2, 1.0) as i64,
      part(c, 3, 0.0) as i64,
      part(c, 4, 0.0) as i64,
      part(c, 5, 0.0),
    ) + fraction(part(c, 2, 1.0)) * 86400.0
      + fraction(part(c, 3, 0.0)) * 3600.0
      + fraction(part(c, 4, 0.0)) * 60.0
  };
  let t1 = at_seconds(c1);
  let t2 = at_seconds(c2);
  // `date1` moved by `n` calendar months, keeping its time of day.
  let day1 = date_to_absolute_days(y1, m1, d1);
  let after_months = |n: i64| {
    let (y, m, d) = add_months_clamped(y1, m1, d1, n);
    t1 + (date_to_absolute_days(y, m, d) - day1) as f64 * 86400.0
  };
  let sign: i64 = if t2 >= t1 { 1 } else { -1 };
  let past = |t: f64| (t - t2) * sign as f64 > 0.0;

  let real_or_int = |v: f64| {
    if v == v.floor() && v.abs() < 1e18 {
      Expr::Integer(v as i128)
    } else {
      Expr::Real(v)
    }
  };
  let mut months = 0i64; // calendar months taken
  let mut now = t1;
  let mut after_week = inexact;
  let mut magnitudes = Vec::with_capacity(steps.len());
  let last = steps.len() - 1;
  for (i, (_, step, _)) in steps.iter().enumerate() {
    match *step {
      DateDiffStep::Months(len) => {
        // Whole steps: start below the count an average month gives and
        // walk up to the last one that does not pass `date2`.
        let avg = 30.436875 * 86400.0 * len as f64;
        let mut k = (((t2 - now).abs() / avg).floor() as i64 - 2).max(0);
        while k > 0 && past(after_months(months + sign * k * len)) {
          k -= 1;
        }
        while !past(after_months(months + sign * (k + 1) * len)) {
          k += 1;
        }
        let taken = months + sign * k * len;
        if i == last {
          let start = after_months(taken);
          let period = after_months(taken + len) - start;
          magnitudes
            .push(real_or_int((sign * k) as f64 + (t2 - start) / period));
        } else {
          magnitudes.push(Expr::Integer((sign * k) as i128));
          months = taken;
          now = after_months(months);
        }
      }
      DateDiffStep::Millis(len) => {
        let rest = (t2 - now) * 1000.0;
        if i == last {
          magnitudes.push(
            if after_week || len == WEEK_MS || rest != rest.trunc() {
              real_or_int(rest / len as f64)
            } else {
              crate::functions::math_ast::make_rational(
                rest as i128,
                len as i128,
              )
            },
          );
        } else {
          let count = (rest / len as f64).trunc();
          magnitudes.push(real_or_int(count));
          now += count * len as f64 / 1000.0;
          after_week |= len == WEEK_MS;
        }
      }
    }
  }
  let plurals: Vec<Expr> = steps.iter().map(|(_, _, p)| str_expr(p)).collect();
  Some(if mixed {
    call(
      "Quantity",
      vec![
        call1("MixedMagnitude", Expr::List(magnitudes.into())),
        call1("MixedUnit", Expr::List(plurals.into())),
      ],
    )
  } else {
    call(
      "Quantity",
      vec![magnitudes.remove(0), plurals.into_iter().next()?],
    )
  })
}

fn unevaluated_date_difference(c1: &[f64], c2: &[f64], units: &Expr) -> Expr {
  let to_list = |c: &[f64]| -> Expr {
    Expr::List(
      c.iter()
        .map(|&v| {
          if v == v.floor() {
            Expr::Integer(v as i128)
          } else {
            Expr::Real(v)
          }
        })
        .collect(),
    )
  };
  call(
    "DateDifference",
    vec![to_list(c1), to_list(c2), units.clone()],
  )
}

/// True if `s` is a recognized DateString format name — either a compound
/// named format ("ISODate", "DateTime", …) or a single format element
/// ("Year", "DayName", "Hour12", …). Used so `DateString[fmt]` formats the
/// current date.
fn is_known_date_format(s: &str) -> bool {
  matches!(
    s,
    "ISODateTime"
      | "ISODate"
      | "DateTime"
      | "DateTimeShort"
      | "Date"
      | "DateShort"
      | "Time"
  ) || is_date_format_element(s)
}

/// True if `s` is a single format element that `DateString` replaces by a
/// date component; any other string in a format list is a literal separator.
fn is_date_format_element(s: &str) -> bool {
  matches!(
    s,
    "Year"
      | "YearShort"
      | "ISOYear"
      | "Month"
      | "MonthShort"
      | "MonthName"
      | "MonthNameShort"
      | "MonthNameInitial"
      | "Day"
      | "DayShort"
      | "DayName"
      | "DayNameShort"
      | "DayNameInitial"
      | "Hour"
      | "Hour24"
      | "HourShort"
      | "Hour24Short"
      | "Hour12"
      | "Hour12Short"
      | "AMPM"
      | "AMPMLowerCase"
      | "Minute"
      | "MinuteShort"
      | "Second"
      | "SecondShort"
      | "ISOWeekDay"
      | "ISOWeekDate"
      | "Week"
      | "WeekShort"
      | "Quarter"
      | "QuarterName"
      | "QuarterNameShort"
  )
}

/// True for a list of strings, which is a format specification rather than a
/// date: format elements and literal separator strings, e.g.
/// `{"Hour", ":", "Minute"}`. Such a list with no date formats the current
/// date; one with no format element at all is just its literal text
/// (`DateString[{"a", ":"}]` is `"a:"`).
fn is_format_list(e: &Expr) -> bool {
  matches!(e, Expr::List(items)
    if !items.is_empty() && items.iter().all(|i| matches!(i, Expr::String(_))))
}

/// A year as the date formats write it: a year before the common era as
/// `5 BC`.
fn display_year(y: i64) -> String {
  if y < 0 {
    format!("{} BC", -y)
  } else {
    y.to_string()
  }
}

/// A year as the ISO formats write it: at least four digits, signed before
/// the common era (`0005`, `-0005`).
fn iso_year(y: i64) -> String {
  if y < 0 {
    format!("-{:04}", -y)
  } else {
    format!("{y:04}")
  }
}

/// The format `$DateStringFormat` was set to, when it differs from its
/// default `{"DateTimeShort"}`: `DateString` without an explicit format
/// then formats with it (`$DateStringFormat = {"Hour", ":", "Minute"}`
/// makes `DateString[t]` read `"01:02"`).
fn custom_date_string_format() -> Option<Expr> {
  let fmt = crate::evaluator::evaluate_expr_to_expr(&Expr::Identifier(
    "$DateStringFormat".to_string(),
  ))
  .ok()?;
  let is_default = match &fmt {
    Expr::List(items) => {
      matches!(items.as_slice(), [Expr::String(s)] if s == "DateTimeShort")
    }
    Expr::String(s) => s == "DateTimeShort",
    _ => return None,
  };
  (!is_default).then_some(fmt)
}

/// DateString[date, format] — format a date as a string
pub fn date_string_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // DateString[{elements...}] formats the current date.
  if let [list] = args
    && is_format_list(list)
  {
    return date_string_ast(&[
      Expr::Identifier("Now".to_string()),
      list.clone(),
    ]);
  }
  // `TimeZone -> tz` expresses the date in zone `tz` before formatting:
  // DateString[date, fmt, TimeZone -> tz] and DateString[fmt, TimeZone -> tz]
  // (the latter formats the current date).
  if let Some((last, rest)) = args.split_last()
    && let Expr::Rule { pattern, .. } = last
    && matches!(pattern.as_ref(), Expr::Identifier(n) if n == "TimeZone")
  {
    let (date_args, fmt_args): (&[Expr], &[Expr]) = match rest {
      [] => (&[], &[]),
      [Expr::String(f)] if is_known_date_format(f) => (&[], rest),
      [list] if is_format_list(list) => (&[], rest),
      _ => (&rest[..1], &rest[1..]),
    };
    let mut dl_args = date_args.to_vec();
    dl_args.push(last.clone());
    let date_list = date_list_ast(&dl_args)?;
    if !matches!(date_list, Expr::List(_)) {
      return Ok(unevaluated("DateString", args));
    }
    let mut new_args = vec![date_list];
    new_args.extend(fmt_args.iter().cloned());
    return date_string_ast(&new_args);
  }
  if args.is_empty()
    || (args.len() == 1
      && matches!(&args[0], Expr::Identifier(s) if s == "Now"))
  {
    // Current date/time
    let abs_time = absolute_time_ast(&[])?;
    let date_list = date_list_ast(&[abs_time])?;
    if let Some(fmt) = custom_date_string_format() {
      return date_string_ast(&[date_list, fmt]);
    }
    if let Some(c) = extract_date_components(&date_list) {
      let (y, m, d, h, min, sec) = normalize_date(&c);
      let dow = day_of_week(y, m, d);
      return Ok(Expr::String(format!(
        "{} {} {} {} {:02}:{:02}:{:02}",
        day_name_short(dow),
        d,
        month_name_short(m),
        y,
        h,
        min,
        sec as i64
      )));
    }
  }

  let date_arg = crate::evaluator::evaluate_expr_to_expr(&args[0])?;

  // Handle Now
  if matches!(&date_arg, Expr::Identifier(s) if s == "Now") {
    return date_string_ast(&[]);
  }

  // A numeric first argument is an absolute time (seconds since 1900-01-01).
  // Convert it to a date list and re-dispatch, so DateString[3155673600]
  // yields "Sat 1 Jan 2000 00:00:00" like wolframscript.
  if matches!(
    &date_arg,
    Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_)
  ) {
    let date_list = date_list_ast(std::slice::from_ref(&date_arg))?;
    let mut new_args = vec![date_list];
    new_args.extend(args[1..].iter().cloned());
    return date_string_ast(&new_args);
  }

  // DateString[fmt] with a single string argument: if `fmt` is a recognized
  // date-format name (e.g. "ISODate", "DateTime", "Year"), it formats the
  // CURRENT date, i.e. DateString[fmt] == DateString[Now, fmt]. Any other
  // string is returned unchanged (matching wolframscript, e.g.
  // DateString["hello"] -> "hello").
  if args.len() == 1
    && let Expr::String(s) = &date_arg
  {
    if is_known_date_format(s) {
      let abs_time = absolute_time_ast(&[])?;
      let date_list = date_list_ast(&[abs_time])?;
      return date_string_ast(&[date_list, args[0].clone()]);
    }
    return Ok(Expr::String(s.clone()));
  }

  // DateString[dateString, fmt]: read the string as a date first.
  if args.len() >= 2
    && let Expr::String(_) = &date_arg
    && let Some(components) = extract_date_components(&date_arg)
  {
    let list = Expr::List(
      components
        .iter()
        .map(|c| Expr::Integer(*c as i128))
        .collect(),
    );
    let mut new_args = vec![list];
    new_args.extend(args[1..].iter().cloned());
    return date_string_ast(&new_args);
  }

  // A DateObject or TimeObject holds its components and their granularity
  // ("Day", "Instant", "Hour", …). A time of day has no date of its own.
  let object = match &date_arg {
    Expr::FunctionCall { name, args: parts }
      if (name == "DateObject" || name == "TimeObject")
        && !parts.is_empty() =>
    {
      Some((name == "TimeObject", parts))
    }
    _ => None,
  };
  let is_time = matches!(object, Some((true, _)));
  let granularity = object.and_then(|(_, parts)| match parts.get(1) {
    Some(Expr::String(g) | Expr::Identifier(g)) => Some(g.as_str()),
    _ => None,
  });
  let on_a_day = match object {
    Some((true, parts)) => {
      let Expr::List(time) = &parts[0] else {
        return Ok(unevaluated("DateString", args));
      };
      let mut date =
        vec![Expr::Integer(1900), Expr::Integer(1), Expr::Integer(1)];
      date.extend(time.iter().cloned());
      date.resize(6, Expr::Integer(0));
      Some(Expr::List(date.into()))
    }
    _ => None,
  };
  let date_expr = match (&on_a_day, object) {
    (Some(date), _) => date,
    (None, Some((_, parts))) => &parts[0],
    (None, None) => &date_arg,
  };

  let components = match extract_date_components(date_expr) {
    Some(c) => c,
    None => {
      // Try parsing a date string like "2025-09-24" or "6 June 1991"
      if let Expr::String(s) = date_expr {
        if let Some((y, m, d)) = parse_date_string(s) {
          vec![y as f64, m as f64, d as f64, 0.0, 0.0, 0.0]
        } else {
          return Ok(unevaluated("DateString", args));
        }
      } else {
        return Ok(unevaluated("DateString", args));
      }
    }
  };

  let (y, m, d, h, min, sec) = normalize_date(&components);

  if args.len() == 1
    && let Some(fmt) = custom_date_string_format()
  {
    return date_string_ast(&[date_expr.clone(), fmt]);
  }

  if args.len() == 1 {
    // The default format shows a date as finely as it is given; a plain
    // list counts as an instant.
    let day = format!(
      "{} {} {} {}",
      day_name_short(day_of_week(y, m, d)),
      d,
      month_name_short(m),
      display_year(y)
    );
    let time = match granularity {
      Some("Year") => return Ok(Expr::String(display_year(y))),
      Some("Month") => {
        return Ok(Expr::String(format!(
          "{} {}",
          month_name_short(m),
          display_year(y)
        )));
      }
      Some("Hour") => {
        format!("{} {}", (h + 11) % 12 + 1, if h < 12 { "am" } else { "pm" })
      }
      Some("Minute") => format!("{h:02}:{min:02}"),
      None | Some("Second" | "Instant") => {
        format!("{h:02}:{min:02}:{:02}", sec as i64)
      }
      Some(_) => return Ok(Expr::String(day)),
    };
    return Ok(Expr::String(if is_time {
      time
    } else {
      format!("{day} {time}")
    }));
  }

  let fmt_arg = crate::evaluator::evaluate_expr_to_expr(&args[1])?;
  let format_specs = match &fmt_arg {
    Expr::List(items) => items.clone(),
    Expr::String(s) => {
      // Named date format specifications — handle directly for correct padding
      let dow = day_of_week(y, m, d);
      match s.as_str() {
        "ISODateTime" => {
          return Ok(Expr::String(format!(
            "{}-{:02}-{:02}T{:02}:{:02}:{:02}",
            iso_year(y),
            m,
            d,
            h,
            min,
            sec as i64
          )));
        }
        "ISODate" => {
          return Ok(Expr::String(format!("{}-{m:02}-{d:02}", iso_year(y))));
        }
        "DateTime" => {
          return Ok(Expr::String(format!(
            "{} {} {} {} {:02}:{:02}:{:02}",
            day_name(dow),
            d,
            month_name(m),
            display_year(y),
            h,
            min,
            sec as i64
          )));
        }
        "DateTimeShort" => {
          return Ok(Expr::String(format!(
            "{} {} {} {} {:02}:{:02}:{:02}",
            day_name_short(dow),
            d,
            month_name_short(m),
            display_year(y),
            h,
            min,
            sec as i64
          )));
        }
        "Date" => {
          return Ok(Expr::String(format!(
            "{} {} {} {}",
            day_name(dow),
            d,
            month_name(m),
            display_year(y)
          )));
        }
        "DateShort" => {
          return Ok(Expr::String(format!(
            "{} {} {} {}",
            day_name_short(dow),
            d,
            month_name_short(m),
            display_year(y)
          )));
        }
        "Time" => {
          return Ok(Expr::String(format!(
            "{:02}:{:02}:{:02}",
            h, min, sec as i64
          )));
        }
        // Single format element as a string (e.g. DateString[Now, "Year"])
        _ => vec![Expr::String(s.clone())],
      }
      .into()
    }
    _ => {
      return Ok(unevaluated("DateString", args));
    }
  };

  let mut result = String::new();
  for spec in &format_specs {
    if let Expr::String(s) = spec {
      match s.as_str() {
        "Year" => result.push_str(&display_year(y)),
        "YearShort" => result.push_str(&format!("{:02}", y.abs() % 100)),
        "Month" => result.push_str(&format!("{m:02}")),
        "MonthName" => result.push_str(month_name(m)),
        "MonthNameShort" => result.push_str(month_name_short(m)),
        "Day" => result.push_str(&format!("{d:02}")),
        "DayName" => result.push_str(day_name(day_of_week(y, m, d))),
        "DayNameShort" => result.push_str(day_name_short(day_of_week(y, m, d))),
        // "Hour" is the 24-hour clock by default; "Hour24" is its explicit
        // 2-digit form.
        "Hour" | "Hour24" => result.push_str(&format!("{h:02}")),
        "Minute" => result.push_str(&format!("{min:02}")),
        "Second" => result.push_str(&format!("{:02}", sec as i64)),
        // ISO day of the week: Monday = 1, ..., Sunday = 7.
        "ISOWeekDay" => {
          result.push_str(&format!("{}", day_of_week(y, m, d) + 1));
        }
        // "Short" variants omit the leading zero.
        "MonthShort" => result.push_str(&format!("{m}")),
        "DayShort" => result.push_str(&format!("{d}")),
        "HourShort" | "Hour24Short" => result.push_str(&format!("{h}")),
        "MinuteShort" => result.push_str(&format!("{min}")),
        "SecondShort" => result.push_str(&format!("{}", sec as i64)),
        // 12-hour clock: 0 and 12 both map to 12, 13..23 map to 1..11.
        "Hour12" => {
          result.push_str(&format!("{:02}", (h + 11).rem_euclid(12) + 1));
        }
        "Hour12Short" => {
          result.push_str(&format!("{}", (h + 11).rem_euclid(12) + 1));
        }
        "AMPM" => result.push_str(if h < 12 { "AM" } else { "PM" }),
        "AMPMLowerCase" => result.push_str(if h < 12 { "am" } else { "pm" }),
        "Quarter" => result.push_str(&format!("{}", (m - 1) / 3 + 1)),
        "QuarterName" => {
          result.push_str(&format!("Quarter {}", (m - 1) / 3 + 1));
        }
        "QuarterNameShort" => result.push_str(&format!("Q{}", (m - 1) / 3 + 1)),
        // The ISO-8601 week date: <ISO year>-W<week>-<weekday>, so
        // 2024-12-31 is "2025-W01-2".
        "ISOWeekDate" => result.push_str(&format!(
          "{}-W{:02}-{}",
          iso_week_year(y, m, d),
          iso_week(y, m, d),
          day_of_week(y, m, d) + 1
        )),
        // wolframscript's "ISOYear" is the calendar year, not the ISO
        // week-numbering one — 2024-12-31 gives "2024" even though its week
        // belongs to ISO year 2025.
        "ISOYear" => result.push_str(&iso_year(y)),
        // Both week forms are the zero-padded ISO week number.
        "Week" | "WeekShort" => {
          result.push_str(&format!("{:02}", iso_week(y, m, d)));
        }
        // Just the first letter of the English name.
        "MonthNameInitial" => result.push_str(&month_name(m)[..1]),
        "DayNameInitial" => {
          result.push_str(&day_name(day_of_week(y, m, d))[..1]);
        }
        _ => result.push_str(s), // literal separator
      }
    }
  }

  Ok(Expr::String(result))
}

/// DayName[] - the current day of the week
/// DayName[date] - the day of the week for any date specification that
/// `DateList` understands: a date list (possibly partial, like `{2024, 2}`),
/// a `DateObject`, a date string, an absolute time in seconds, or one of
/// `Today`/`Now`/`Yesterday`/`Tomorrow`.
pub fn day_name_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Arguments beyond the date are options (calendar settings, which Woxi
  // ignores since only the Gregorian calendar is supported); a non-rule
  // there is reported as `nonopt`, like wolframscript.
  if let Some(bad) = args.iter().skip(1).find(|a| {
    !matches!(
      a,
      Expr::Rule { .. } | Expr::RuleDelayed { .. } | Expr::List(_)
    )
  }) {
    let call = unevaluated("DayName", args);
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "DayName::nonopt: Options expected (instead of ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(bad),
      crate::syntax::MessagePiece::Text(") beyond position 1 in ".to_string()),
      crate::syntax::MessagePiece::Expr(&call),
      crate::syntax::MessagePiece::Text(
        ". An option must be a rule or a list of rules.".to_string(),
      ),
    ]));
    return Ok(call);
  }

  // `DayName[]` and `DayName[{}]` both mean "today".
  let spec = match args.first() {
    Some(a) => crate::evaluator::evaluate_expr_to_expr(a)?,
    None => Expr::List(Vec::new().into()),
  };

  let today = matches!(&spec, Expr::List(items) if items.is_empty());
  if !today
    && let Some(unevaluated) =
      date_spec_error("DayName", args, std::slice::from_ref(&spec))
  {
    return Ok(unevaluated);
  }

  // Every accepted spec is normalized through DateList, which returns
  // `{y, m, d, h, min, sec}`; anything it cannot parse is not a date.
  let components = match date_list_ast(std::slice::from_ref(&spec)) {
    Ok(list) => extract_date_components(&list).filter(|c| c.len() >= 3),
    Err(_) => None,
  };
  let Some(components) = components else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "DayName::date: Expression ",
      &spec,
      " cannot be interpreted as a date specification.",
    ));
    return Ok(unevaluated("DayName", args));
  };

  let dow = day_of_week(
    components[0] as i64,
    components[1] as i64,
    components[2] as i64,
  );
  Ok(id_expr(day_name(dow)))
}

/// Day of the year (1–366) for a Gregorian date.
fn day_of_year(year: i64, month: i64, day: i64) -> i64 {
  let mut doy = day;
  for m in 1..month {
    doy += days_in_month(year, m);
  }
  doy
}

/// Number of ISO-8601 weeks in a year (52 or 53).
fn iso_weeks_in_year(year: i64) -> i64 {
  let p = |y: i64| ((y + y / 4 - y / 100 + y / 400) % 7 + 7) % 7;
  if p(year) == 4 || p(year - 1) == 3 {
    53
  } else {
    52
  }
}

/// ISO-8601 week number of a Gregorian date.
fn iso_week(year: i64, month: i64, day: i64) -> i64 {
  let doy = day_of_year(year, month, day);
  // ISO weekday: Monday = 1 … Sunday = 7 (day_of_week returns Monday = 0).
  let iso_weekday = day_of_week(year, month, day) + 1;
  let week = (doy - iso_weekday + 10) / 7;
  if week < 1 {
    iso_weeks_in_year(year - 1)
  } else if week > iso_weeks_in_year(year) {
    1
  } else {
    week
  }
}

/// ISO-8601 week-numbering year of a Gregorian date. Differs from the calendar
/// year near January 1 / December 31 (e.g. 2023-01-01 belongs to ISO year
/// 2022, week 52).
fn iso_week_year(year: i64, month: i64, day: i64) -> i64 {
  let doy = day_of_year(year, month, day);
  let iso_weekday = day_of_week(year, month, day) + 1;
  let week = (doy - iso_weekday + 10) / 7;
  if week < 1 {
    year - 1
  } else if week > iso_weeks_in_year(year) {
    year + 1
  } else {
    year
  }
}

/// DateValue[date, property] — a named component of a date.
pub fn date_value_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("DateValue", args));
  if args.len() != 2 {
    return unevaluated();
  }
  // A number is an absolute time.
  let resolved = if matches!(&args[0], Expr::Integer(_) | Expr::Real(_)) {
    date_list_ast(&args[..1])
      .ok()
      .filter(|d| matches!(d, Expr::List(_)))
  } else {
    resolve_date_to_list(&args[0])
  };
  let Some(date_list) = resolved else {
    // Each element named in a list is looked up apart.
    if let Expr::List(elements) = &args[1] {
      return elements
        .iter()
        .map(|e| date_value_ast(&[args[0].clone(), e.clone()]))
        .collect::<Result<Vec<_>, _>>()
        .map(|v| Expr::List(v.into()));
    }
    // (The message has no closing period.)
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "DateValue::arg: Argument ",
      &args[0],
      " cannot be interpreted as a date or time input",
    ));
    return unevaluated();
  };
  let Some(comps) = extract_date_components(&date_list) else {
    return unevaluated();
  };
  if comps.len() < 3 {
    return unevaluated();
  }
  let y = comps[0] as i64;
  let mo = comps[1] as i64;
  let d = comps[2] as i64;
  let h = comps.get(3).map_or(0, |v| *v as i64);
  let mi = comps.get(4).map_or(0, |v| *v as i64);
  let sec = comps.get(5).map_or(0, |v| *v as i64);

  let property = |prop: &str| -> Option<Expr> {
    let int = |n: i64| Expr::Integer(n as i128);
    Some(match prop {
      "Year" => int(y),
      "Month" => int(mo),
      "Day" => int(d),
      "Hour" => int(h),
      "Minute" => int(mi),
      "Second" => int(sec),
      // "…Short" component forms. For most fields these equal the plain
      // integer component (the "Short" only suppresses zero-padding in
      // DateString), but "YearShort" is the year modulo 100.
      "YearShort" => int(y.rem_euclid(100)),
      "MonthShort" => int(mo),
      "DayShort" => int(d),
      "HourShort" => int(h),
      "MinuteShort" => int(mi),
      "SecondShort" => int(sec),
      // 12-hour clock: 0 and 12 both map to 12, 13..23 map to 1..11.
      "Hour12" => int((h + 11).rem_euclid(12) + 1),
      "AMPM" => str_expr(if h < 12 { "AM" } else { "PM" }),
      // DayName is a Symbol (`Saturday`), not a String — matching `DayName[…]`
      // and wolframscript. The other name keys (MonthName, *Short) are Strings.
      "DayName" => id_expr(day_name(day_of_week(y, mo, d))),
      "MonthName" => str_expr(month_name(mo)),
      "MonthNameShort" => str_expr(month_name_short(mo)),
      "DayNameShort" => str_expr(day_name_short(day_of_week(y, mo, d))),
      "Quarter" => int((mo - 1) / 3 + 1),
      // The ISO 8601 ordinal date counts calendar days from the start of the
      // year (1..366), the same value as DayOfYear.
      "DayOfYear" | "ISOYearDay" => int(day_of_year(y, mo, d)),
      "ISOWeekDay" => int(day_of_week(y, mo, d) + 1),
      "Week" | "WeekShort" => int(iso_week(y, mo, d)),
      "ISOWeek" => int(iso_week(y, mo, d)),
      "ISOWeekYear" => int(iso_week_year(y, mo, d)),
      "QuarterName" => Expr::String(format!("Quarter {}", (mo - 1) / 3 + 1)),
      "QuarterNameShort" => Expr::String(format!("Q{}", (mo - 1) / 3 + 1)),
      // Just the first letter of the English name.
      "MonthNameInitial" => str_expr(&month_name(mo)[..1]),
      "DayNameInitial" => str_expr(&day_name(day_of_week(y, mo, d))[..1]),
      _ => return None,
    })
  };

  match &args[1] {
    Expr::String(prop) => property(prop).map_or_else(unevaluated, Ok),
    Expr::List(props) => {
      let mut values = Vec::with_capacity(props.len());
      for p in props {
        match p {
          Expr::String(s) => match property(s) {
            Some(v) => values.push(v),
            None => return unevaluated(),
          },
          _ => return unevaluated(),
        }
      }
      Ok(Expr::List(values.into()))
    }
    _ => unevaluated(),
  }
}

/// DayMatchQ[date, daytype] — whether a date matches a day-of-week
/// specification. Supports the weekday names (as symbols or strings) and the
/// string categories "Weekday"/"Weekend". Calendar-dependent specs
/// ("BusinessDay", "Holiday"), bare category symbols, and lists are left
/// unevaluated, matching Wolfram.
pub fn day_match_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("DayMatchQ", args));
  if args.len() != 2 {
    return unevaluated();
  }
  // What is no date falls on no day of the week.
  let weekday = matches!(&args[1], Expr::Identifier(s) | Expr::String(s)
    if WEEKDAY_NAMES.contains(&s.as_str()))
    || matches!(&args[1], Expr::String(s) if s == "Weekend" || s == "Weekday");
  if weekday && matches!(&args[0], Expr::List(parts) if parts.is_empty()) {
    return Ok(bool_expr(false));
  }
  let Some(date_list) = resolve_date_to_list(&args[0]) else {
    return if weekday {
      Ok(bool_expr(false))
    } else {
      unevaluated()
    };
  };
  let Some(comps) = extract_date_components(&date_list) else {
    return unevaluated();
  };
  if comps.len() < 3 {
    return unevaluated();
  }
  // day_of_week: Monday = 0 … Sunday = 6.
  let dow = day_of_week(comps[0] as i64, comps[1] as i64, comps[2] as i64);
  let weekday_name = day_name(dow);

  const DAY_NAMES: [&str; 7] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
  ];

  let boolean = |b: bool| Ok(bool_expr(b));

  match &args[1] {
    // A weekday name (symbol or string) matches that day of the week.
    Expr::Identifier(s) | Expr::String(s)
      if DAY_NAMES.contains(&s.as_str()) =>
    {
      boolean(s == weekday_name)
    }
    // String-only categories.
    Expr::String(s) if s == "Weekend" => boolean(dow >= 5),
    Expr::String(s) if s == "Weekday" => boolean(dow <= 4),
    _ => unevaluated(),
  }
}

/// The seven weekday names, indexed to match `day_of_week` (Monday = 0).
const WEEKDAY_NAMES: [&str; 7] = [
  "Monday",
  "Tuesday",
  "Wednesday",
  "Thursday",
  "Friday",
  "Saturday",
  "Sunday",
];

/// The time-zone offset a `DateObject` carries, if any. A DateObject built from
/// a date-time list (e.g. `DateObject[{2024, 7, 8, 14, 30}]`) canonicalizes to
/// the 4-argument form `DateObject[list, granularity, calendar, tz]`; a
/// date-only object has no time zone. `DayRound` retains the calendar and time
/// zone of such an input, so the rounded result reads
/// `DateObject[{…}, Day, Gregorian, 0.]` rather than the bare `…, Day` form.
fn date_object_timezone(expr: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "DateObject" || args.len() < 4 {
    return None;
  }
  match &args[3] {
    tz @ (Expr::Real(_) | Expr::Integer(_)) => Some(tz.clone()),
    _ => None,
  }
}

/// Build the `DateObject` result of a DayRound, carrying the calendar and time
/// zone (`Day, Gregorian, tz`) when the input object had one, otherwise the
/// bare `DateObject[{…}, Day]` form.
fn day_round_result(
  y: i128,
  m: i128,
  d: i128,
  tz: Option<Expr>,
) -> Result<Expr, InterpreterError> {
  let mut date_args = vec![Expr::List(
    vec![Expr::Integer(y), Expr::Integer(m), Expr::Integer(d)].into(),
  )];
  if let Some(tz) = tz {
    date_args.push(str_expr("Day"));
    date_args.push(str_expr("Gregorian"));
    date_args.push(tz);
  }
  crate::evaluator::evaluate_expr_to_expr(&call("DateObject", date_args))
}

/// DayRound[date, daytype] — round `date` to the nearest day of the given day
/// type using the default next-day convention (the next occurrence on or after
/// `date`). Returns a `DateObject[…, Day]`. Supports weekday names (symbol or
/// string) and the calendar classes "Day", "Weekday", and "Weekend"; holiday-
/// dependent classes (e.g. "BusinessDay") and the 3-argument rounding form are
/// left unevaluated.
pub fn day_round_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("DayRound", args));
  // DayRound[date] — floor the date to its containing day, returning a
  // DateObject with Day granularity (the daytype defaults to every day).
  if args.len() == 1 {
    // A real number is an absolute time.
    let date = if matches!(
      &args[0],
      Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(_, _)
    ) && let Some(secs) =
      crate::functions::math_ast::try_eval_to_f64(&args[0])
    {
      date_list_ast(&[Expr::Real(secs)])?
    } else {
      args[0].clone()
    };
    let comps =
      resolve_date_to_list(&date).and_then(|d| extract_date_components(&d));
    let Some(mut comps) = comps.filter(|c| !c.is_empty()) else {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "DayRound::date: Expression ",
        &args[0],
        " cannot be interpreted as a date specification.",
      ));
      return unevaluated();
    };
    // Missing months and days are the first ones.
    while comps.len() < 3 {
      comps.push(1.0);
    }
    return day_round_result(
      comps[0] as i128,
      comps[1] as i128,
      comps[2] as i128,
      date_object_timezone(&args[0]),
    );
  }
  if args.len() != 2 {
    return unevaluated();
  }
  // Both the date and the day type are checked, the date first.
  let known_day_type = match &args[1] {
    Expr::String(_) => true,
    Expr::Identifier(t) => {
      matches!(
        t.as_str(),
        "Day" | "Weekday" | "Weekend" | "BusinessDay" | "Holiday"
      ) || WEEKDAY_NAMES.iter().any(|n| n == t)
    }
    _ => false,
  };
  let date_list = resolve_date_to_list(&args[0]);
  if date_list.is_none() {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "DayRound::date: Expression ",
      &args[0],
      " cannot be interpreted as a date specification.",
    ));
  }
  if !known_day_type {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "DayRound::dtype: Unrecognized day type specification ",
      &args[1],
      ".",
    ));
    return unevaluated();
  }
  let (Expr::Identifier(daytype) | Expr::String(daytype)) = &args[1] else {
    return unevaluated();
  };
  let Some(date_list) = date_list else {
    return unevaluated();
  };
  let Some(comps) = extract_date_components(&date_list) else {
    return unevaluated();
  };
  if comps.len() < 3 {
    return unevaluated();
  }
  let (y, m, d) = (comps[0] as i64, comps[1] as i64, comps[2] as i64);
  // day_of_week gives 0 = Monday … 4 = Friday, 5 = Saturday, 6 = Sunday.
  let current_dow = day_of_week(y, m, d);
  // Days to advance onto the next day of the requested type on or after `date`.
  // The day-type classes "Day"/"Weekday"/"Weekend" and any weekday name are
  // supported; holiday-dependent classes (e.g. "BusinessDay") are not.
  let days_forward = if daytype == "Day" {
    0
  } else if daytype == "Weekday" {
    (0i64..7).find(|k| (current_dow + k) % 7 <= 4).unwrap()
  } else if daytype == "Weekend" {
    (0i64..7).find(|k| (current_dow + k) % 7 >= 5).unwrap()
  } else if let Some(target_dow) =
    WEEKDAY_NAMES.iter().position(|n| n == daytype)
  {
    (target_dow as i64 - current_dow).rem_euclid(7)
  } else {
    return unevaluated();
  };
  let (ny, nm, nd) =
    absolute_days_to_date(date_to_absolute_days(y, m, d) + days_forward);

  // Build the DateObject, retaining the input object's calendar and time zone
  // (`Day, Gregorian, tz`) when it carried one.
  day_round_result(
    ny as i128,
    nm as i128,
    nd as i128,
    date_object_timezone(&args[0]),
  )
}

/// The first second of the unit of `granularity` that holds the second `t`
/// (counted from absolute day 0), and that of the next unit.
fn unit_around(t: i64, granularity: &str) -> Option<(i64, i64)> {
  const DAY: i64 = 86400;
  let fixed = |length: i64| {
    let start = t.div_euclid(length) * length;
    (start, start + length)
  };
  let day = t.div_euclid(DAY);
  let (y, m, _) = absolute_days_to_date(day);
  let years = |count: i64| {
    let first = y.div_euclid(count) * count;
    let start = |year: i64| date_to_absolute_days(year, 1, 1) * DAY;
    (start(first), start(first + count))
  };
  let months = |count: i64| {
    let first = (m - 1) / count * count + 1;
    let start = |month: i64| {
      let (year, month) = (y + (month - 1) / 12, (month - 1) % 12 + 1);
      date_to_absolute_days(year, month, 1) * DAY
    };
    (start(first), start(first + count))
  };
  Some(match granularity {
    "Second" => (t, t + 1),
    "Minute" => fixed(60),
    "Hour" => fixed(3600),
    "Day" => fixed(DAY),
    // Weeks begin on Mondays.
    "Week" => {
      let start = (day - weekday_of_day(day)) * DAY;
      (start, start + 7 * DAY)
    }
    "Month" => months(1),
    "Quarter" => months(3),
    "Year" => years(1),
    "Decade" => years(10),
    "Century" => years(100),
    "Millennium" => years(1000),
    _ => return None,
  })
}

/// The weekday of an absolute day, Monday being 0.
fn weekday_of_day(day: i64) -> i64 {
  let (y, m, d) = absolute_days_to_date(day);
  day_of_week(y, m, d)
}

/// Whether a day is of the given type: a weekday's name, or a class of days.
/// `None` for no such type.
fn is_day_of_type(day: i64, kind: &str) -> Option<bool> {
  Some(match kind {
    "Weekday" => weekday_of_day(day) < 5,
    "Weekend" => weekday_of_day(day) >= 5,
    "BeginningOfMonth" => absolute_days_to_date(day).2 == 1,
    "EndOfMonth" => absolute_days_to_date(day + 1).2 == 1,
    name => weekday_of_day(day) == weekday_index(name)?,
  })
}

/// `NextDate[date, unit]` and `PreviousDate[date, unit]`: the first unit of a
/// granularity (or day of a type) that begins at the end of the period `date`
/// names or later, or the last one that ends before the period begins. Without
/// a date, the present one.
pub fn neighboring_date_ast(
  name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let forward = name == "NextDate";
  let unevaluated = || Ok(unevaluated(name, args));
  let (date, unit) = match args {
    [unit] => (
      crate::evaluator::evaluate_expr_to_expr(&id_expr("Now"))?,
      unit,
    ),
    [date, unit] => (date.clone(), unit),
    _ => return unevaluated(),
  };
  // Weekdays are symbols, too, granularities only strings.
  let is_weekday = |s: &str| WEEKDAY_NAMES.contains(&s);
  let unit_name = match unit {
    Expr::String(s) => s.as_str(),
    Expr::Identifier(s) if is_weekday(s) => s.as_str(),
    _ => "",
  };
  let day_type = is_day_of_type(0, unit_name).is_some();
  if !day_type && unit_around(0, unit_name).is_none() {
    let known = matches!(unit_name, "Instant" | "BusinessDay" | "Holiday")
      || matches!(unit, Expr::Identifier(s) if s == "Automatic");
    if !known && !matches!(unit, Expr::List(_) | Expr::FunctionCall { .. }) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{name}::ngran: "),
        unit,
        " is not a recognized date granularity specification.",
      ));
    }
    return unevaluated();
  }

  let Some(components) = extract_date_components(&date) else {
    return unevaluated();
  };
  let at =
    |i: usize, default: f64| components.get(i).copied().unwrap_or(default);
  let day = date_to_absolute_days(
    at(0, 0.0) as i64,
    at(1, 1.0) as i64,
    at(2, 1.0) as i64,
  );
  let second = at(3, 0.0) * 3600.0 + at(4, 0.0) * 60.0 + at(5, 0.0);
  let start = day * 86400 + second.floor() as i64;
  // The period the date stands for: `{2024, 5}` is a month.
  let stated = match &date {
    Expr::List(items) => granularity_from_component_count(items.len()),
    Expr::FunctionCall { name, args } if name == "DateObject" => {
      match args.get(1) {
        Some(Expr::String(granularity)) => granularity.as_str(),
        _ => "Instant",
      }
    }
    _ if components.len() <= 3 => "Day",
    _ => "Instant",
  };
  let (period_start, period_end) =
    unit_around(start, stated).unwrap_or((start, start + 1));

  let zone = match &date {
    Expr::FunctionCall { name, args } if name == "DateObject" => {
      match args.as_slice() {
        [_, _, _, zone, ..] => Some(zone.clone()),
        _ => Some(id_expr("None")),
      }
    }
    _ => None,
  };
  let date_object = |list: Vec<i64>, granularity: &str| {
    let list = list
      .into_iter()
      .map(|n| Expr::Integer(i128::from(n)))
      .collect();
    let mut object =
      vec![Expr::List(list), Expr::String(granularity.to_string())];
    // Units shorter than a day are in a time zone.
    if let Some(zone) = &zone
      && matches!(granularity, "Hour" | "Minute" | "Second")
    {
      object.push(Expr::String("Gregorian".to_string()));
      object.push(zone.clone());
    }
    crate::evaluator::evaluate_expr_to_expr(&call("DateObject", object))
  };
  if day_type {
    let step = if forward { 1 } else { -1 };
    let mut day = period_start.div_euclid(86400) + step;
    while is_day_of_type(day, unit_name) != Some(true) {
      day += step;
    }
    let (y, m, d) = absolute_days_to_date(day);
    return date_object(vec![y, m, d], "Day");
  }
  let around = |t: i64| unit_around(t, unit_name).unwrap_or((t, t + 1));
  let found = if forward {
    let (begin, end) = around(period_end);
    if begin == period_end { begin } else { end }
  } else {
    around(around(period_start).0 - 1).0
  };
  let (y, m, d) = absolute_days_to_date(found.div_euclid(86400));
  let time = found.rem_euclid(86400);
  let mut list = vec![y, m, d, time / 3600, time / 60 % 60, time % 60];
  list.truncate(match unit_name {
    "Year" | "Decade" | "Century" | "Millennium" => 1,
    "Month" | "Quarter" => 2,
    "Hour" => 4,
    "Minute" => 5,
    "Second" => 6,
    _ => 3,
  });
  date_object(list, unit_name)
}

/// Resolve a date expression (date list, date string, DateObject) to a
/// normalized {year, month, day, hour, min, sec} Expr::List.
/// Returns None if the expression cannot be interpreted as a date.
pub fn resolve_date_to_list(expr: &Expr) -> Option<Expr> {
  let evaluated = crate::evaluator::evaluate_expr_to_expr(expr).ok()?;
  match &evaluated {
    Expr::List(_) => {
      let components = extract_date_components(&evaluated)?;
      let (y, m, d, h, min, sec) = normalize_date(&components);
      Some(make_date_list(y, m, d, h, min, sec))
    }
    Expr::String(s) => {
      let (y, m, d) = parse_date_string(s)?;
      Some(make_date_list(y, m, d, 0, 0, 0.0))
    }
    Expr::FunctionCall { name, args }
      if name == "DateObject" && !args.is_empty() =>
    {
      // DateObject[{y, m, d, ...}] — extract the date list
      resolve_date_to_list(&args[0])
    }
    _ => None,
  }
}

/// A numeric ordering key for a `DateObject` (absolute seconds since the epoch)
/// or a `TimeObject` (seconds since midnight), tagged with a kind (0 = date,
/// 1 = time) so the two domains are never ordered against each other. Used by
/// the `<`/`>`/`<=`/`>=` comparisons and Max/Min. Returns None for anything else.
pub fn datetime_order_key(e: &Expr) -> Option<(f64, u8)> {
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  if name == "DateObject" {
    let resolved = resolve_date_to_list(e)?;
    let Expr::List(items) = &resolved else {
      return None;
    };
    let nums: Vec<f64> = items
      .iter()
      .map(|it| match it {
        Expr::Integer(n) => Some(*n as f64),
        Expr::Real(r) => Some(*r),
        _ => None,
      })
      .collect::<Option<Vec<_>>>()?;
    let g = |i: usize, d: f64| nums.get(i).copied().unwrap_or(d);
    return Some((
      date_to_absolute_seconds(
        g(0, 0.0) as i64,
        g(1, 1.0) as i64,
        g(2, 1.0) as i64,
        g(3, 0.0) as i64,
        g(4, 0.0) as i64,
        g(5, 0.0),
      ),
      0,
    ));
  }
  if name == "TimeObject"
    && !args.is_empty()
    && let Expr::List(items) = &args[0]
    && (1..=3).contains(&items.len())
  {
    let mut comps = Vec::with_capacity(items.len());
    for it in items {
      comps.push(match it {
        Expr::Integer(n) => *n as f64,
        Expr::Real(r) => *r,
        _ => return None,
      });
    }
    let secs = comps.first().copied().unwrap_or(0.0) * 3600.0
      + comps.get(1).copied().unwrap_or(0.0) * 60.0
      + comps.get(2).copied().unwrap_or(0.0);
    return Some((secs, 1));
  }
  None
}

// ─── DayPlus ────────────────────────────────────────────────────────

/// DayPlus[date, n] - adds n days to a date and returns DateObject
/// DayPlus[date, n, "BusinessDay"] - adds n business days (Mon-Fri)
pub fn day_plus_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 3 {
    return Ok(unevaluated("DayPlus", args));
  }

  let date_arg = crate::evaluator::evaluate_expr_to_expr(&args[0])?;
  let n_arg = crate::evaluator::evaluate_expr_to_expr(&args[1])?;

  let days = match &n_arg {
    Expr::Integer(n) => Some(*n as i64),
    _ => None,
  };
  let refuse_days = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "DayPlus::nint: Invalid day increment specification ",
      &n_arg,
      "; value must be an integer.",
    ));
  };

  // A date needs at least a year; an empty specification has none, and
  // indexing it used to abort the whole evaluation. A date object Woxi
  // cannot read is left alone rather than reported.
  let components = extract_date_components(&date_arg).unwrap_or_default();
  if components.is_empty()
    && matches!(&date_arg, Expr::FunctionCall { name, .. }
      if !is_uninterpretable_date_spec(&call(name, vec![])))
  {
    return Ok(unevaluated("DayPlus", args));
  }
  // (The number of days is checked first.)
  if components.is_empty()
    && days.is_none()
    && !matches!(&date_arg, Expr::Identifier(_))
  {
    refuse_days();
    return Ok(unevaluated("DayPlus", args));
  }
  if components.is_empty() {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "DayPlus::date: Expression ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(&date_arg),
      crate::syntax::MessagePiece::Text(
        " cannot be interpreted as a date specification.".to_string(),
      ),
    ]));
    if days.is_none() {
      refuse_days();
    }
    return Ok(unevaluated("DayPlus", args));
  }

  let year = components[0] as i64;
  let month = if components.len() > 1 {
    components[1] as i64
  } else {
    1
  };
  let day = if components.len() > 2 {
    components[2] as i64
  } else {
    1
  };

  let Some(n) = days else {
    refuse_days();
    return Ok(unevaluated("DayPlus", args));
  };

  // Check for "BusinessDay" mode
  let is_business = args.len() == 3
    && matches!(&args[2], Expr::String(s) if s == "BusinessDay");

  let (ny, nm, nd) = if is_business {
    // Add business days (skip weekends)
    let mut abs = date_to_absolute_days(year, month, day);
    let step = if n >= 0 { 1 } else { -1 };
    let mut remaining = n.abs();
    while remaining > 0 {
      abs += step;
      let (y, m, d) = absolute_days_to_date(abs);
      let dow = day_of_week(y, m, d);
      // Skip Saturday (5) and Sunday (6) — dow uses 0=Monday convention
      if dow != 5 && dow != 6 {
        remaining -= 1;
      }
    }
    absolute_days_to_date(abs)
  } else {
    let abs = date_to_absolute_days(year, month, day) + n;
    absolute_days_to_date(abs)
  };

  // Return DateObject[{y, m, d}, Day]
  Ok(call(
    "DateObject",
    vec![
      Expr::List(
        vec![
          Expr::Integer(ny as i128),
          Expr::Integer(nm as i128),
          Expr::Integer(nd as i128),
        ]
        .into(),
      ),
      str_expr("Day"),
    ],
  ))
}

// ─── DayRange ───────────────────────────────────────────────────────

/// DayRange[date1, date2] — list of DateObject "Day" values from date1 to date2.
/// If date1 > date2 the order is normalized so the range is always ascending.
///
/// Note: the three-argument day-type form (e.g. "BusinessDay") is intentionally
/// left unevaluated. wolframscript's day-type filtering is holiday-aware (it
/// consults CalendarData, so e.g. New Year's Day is excluded from
/// "BusinessDay"), which cannot be reproduced without that data. Producing a
/// non-holiday-aware result would diverge from wolframscript.
/// Map a weekday symbol name to `day_of_week`'s index (0=Monday … 6=Sunday).
/// The days of the week of a day type, `Monday` being 0: a day, or the
/// strings `"Weekday"` and `"Weekend"`.
fn day_type_indices(kind: &Expr) -> Option<Vec<i64>> {
  match kind {
    Expr::String(s) if s == "Weekday" => Some((0..5).collect()),
    Expr::String(s) if s == "Weekend" => Some(vec![5, 6]),
    Expr::Identifier(s) | Expr::Constant(s) | Expr::String(s) => {
      weekday_index(s).map(|i| vec![i])
    }
    Expr::List(items) => {
      let days: Option<Vec<Vec<i64>>> =
        items.iter().map(day_type_indices).collect();
      Some(days?.concat())
    }
    _ => None,
  }
}

fn unknown_day_type(head: &str, kind: &Expr) {
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("{head}::dtype: Unrecognized day type specification "),
    kind,
    ".",
  ));
}

pub(crate) fn weekday_index(name: &str) -> Option<i64> {
  match name {
    "Monday" => Some(0),
    "Tuesday" => Some(1),
    "Wednesday" => Some(2),
    "Thursday" => Some(3),
    "Friday" => Some(4),
    "Saturday" => Some(5),
    "Sunday" => Some(6),
    _ => None,
  }
}

pub fn day_range_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 && args.len() != 3 {
    return Ok(unevaluated("DayRange", args));
  }

  // Optional 3rd argument: a weekday (or list of weekdays) to keep, e.g.
  // `DayRange[start, end, Sunday]`.
  let weekday_filter: Option<Vec<i64>> = if args.len() == 3 {
    let spec = crate::evaluator::evaluate_expr_to_expr(&args[2])?;
    let Some(days) = day_type_indices(&spec) else {
      unknown_day_type("DayRange", &spec);
      return Ok(unevaluated("DayRange", args));
    };
    Some(days)
  } else {
    None
  };

  let start_arg = crate::evaluator::evaluate_expr_to_expr(&args[0])?;
  let end_arg = crate::evaluator::evaluate_expr_to_expr(&args[1])?;

  // Accept partial date specs: `{y}` and `{y, m}` default the missing month
  // and day to 1, matching wolframscript (`DayRange[{2013, 1}, …]`).
  let pad_date = |c: Vec<f64>| -> Option<Vec<f64>> {
    if c.is_empty() {
      return None;
    }
    let mut out = c;
    while out.len() < 3 {
      out.push(1.0);
    }
    Some(out)
  };
  if let Some(unevaluated) =
    date_spec_error("DayRange", args, &args[..args.len().min(2)])
  {
    return Ok(unevaluated);
  }
  let unevaluated = || Ok(unevaluated("DayRange", args));

  let Some(start_comp) = extract_date_components(&start_arg).and_then(pad_date)
  else {
    return unevaluated();
  };
  let Some(end_comp) = extract_date_components(&end_arg).and_then(pad_date)
  else {
    return unevaluated();
  };

  let mut abs_start = date_to_absolute_days(
    start_comp[0] as i64,
    start_comp[1] as i64,
    start_comp[2] as i64,
  );
  let mut abs_end = date_to_absolute_days(
    end_comp[0] as i64,
    end_comp[1] as i64,
    end_comp[2] as i64,
  );

  // Normalize so the range is always ascending.
  if abs_start > abs_end {
    std::mem::swap(&mut abs_start, &mut abs_end);
  }

  let mut result = Vec::new();
  let mut abs = abs_start;
  while abs <= abs_end {
    let (y, m, d) = absolute_days_to_date(abs);
    let keep = match &weekday_filter {
      Some(idxs) => idxs.contains(&day_of_week(y, m, d)),
      None => true,
    };
    if keep {
      result.push(call(
        "DateObject",
        vec![
          Expr::List(
            vec![
              Expr::Integer(y as i128),
              Expr::Integer(m as i128),
              Expr::Integer(d as i128),
            ]
            .into(),
          ),
          str_expr("Day"),
        ],
      ));
    }
    abs += 1;
  }

  Ok(Expr::List(result.into()))
}

/// TimeObject[{h}] / TimeObject[{h, m}] / TimeObject[{h, m, s}]
///
/// Normalizes a time-of-day list and tags it with a granularity, matching
/// wolframscript:
///   * `{h}`       → `TimeObject[{h}, Hour]`     (whole hours)
///   * `{h, m}`    → `TimeObject[{h, m}, Minute]` (whole minutes)
///   * `{h, m, s}` → `TimeObject[{h, m, s}, Instant]` (fractional seconds kept)
///
/// Components carry over (75 minutes → +1 hour, 15 minutes) and the whole
/// time wraps modulo 24 hours, so `{25, 30}` becomes `{1, 30}` and `{-1, 30}`
/// becomes `{23, 30}`. The precision of the least-significant field is set by
/// the granularity: hours and minutes are truncated to whole numbers, while
/// the Instant form keeps a fractional seconds value.
pub fn time_object_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("TimeObject", args));

  // The time list, then optionally a granularity (a unit name, or
  // Automatic for the one the list's length gives) and a time zone, whose
  // number is made approximate. Option forms (TimeZone, string parsing, …)
  // fall through unevaluated.
  if args.is_empty() || args.len() > 3 {
    return unevaluated();
  }
  let requested: Option<&str> = match args.get(1) {
    None => None,
    Some(Expr::String(g))
      if matches!(g.as_str(), "Hour" | "Minute" | "Second" | "Instant") =>
    {
      Some(g.as_str())
    }
    Some(Expr::Identifier(a)) if a == "Automatic" => None,
    Some(_) => return unevaluated(),
  };
  let zone = match args.get(2) {
    None => None,
    Some(z) if crate::functions::predicate_ast::is_numeric_q(z) => {
      match crate::functions::math_ast::try_eval_to_f64(z) {
        Some(v) => Some(Expr::Real(v)),
        None => return unevaluated(),
      }
    }
    Some(z @ Expr::String(_)) => Some(z.clone()),
    Some(_) => return unevaluated(),
  };

  let arg = crate::evaluator::evaluate_expr_to_expr(&args[0])?;
  let items = match &arg {
    Expr::List(items) if !items.is_empty() && items.len() <= 3 => items,
    _ => return unevaluated(),
  };

  let mut comps: Vec<f64> = Vec::with_capacity(items.len());
  for item in items {
    match item {
      Expr::Integer(n) => comps.push(*n as f64),
      Expr::Real(r) => comps.push(*r),
      _ => return unevaluated(),
    }
  }
  let n = comps.len();

  // Total seconds since midnight, then wrap into a single day.
  let mut total = comps.first().copied().unwrap_or(0.0) * 3600.0
    + comps.get(1).copied().unwrap_or(0.0) * 60.0
    + comps.get(2).copied().unwrap_or(0.0);
  total = total.rem_euclid(86400.0);

  // Build a field that is an Integer when whole and a Real otherwise.
  let field = |v: f64| -> Expr {
    if v.fract() == 0.0 {
      Expr::Integer(v as i128)
    } else {
      Expr::Real(v)
    }
  };

  let granularity_rank = |g: &str| match g {
    "Hour" => 1,
    "Minute" => 2,
    "Second" => 3,
    _ => 4,
  };
  let rank = requested.map_or(n.min(3) + usize::from(n >= 3), granularity_rank);
  let (fields, granularity): (Vec<Expr>, &str) = match rank {
    1 => {
      let h = (total / 3600.0).floor();
      (vec![Expr::Integer(h as i128)], "Hour")
    }
    2 => {
      let total_min = (total / 60.0).floor();
      let h = (total_min / 60.0).floor();
      let m = total_min - h * 60.0;
      (
        vec![Expr::Integer(h as i128), Expr::Integer(m as i128)],
        "Minute",
      )
    }
    // Whole seconds.
    3 => {
      let total_s = total.floor();
      let h = (total_s / 3600.0).floor();
      let rem = total_s - h * 3600.0;
      let m = (rem / 60.0).floor();
      (
        vec![
          Expr::Integer(h as i128),
          Expr::Integer(m as i128),
          Expr::Integer((rem - m * 60.0) as i128),
        ],
        "Second",
      )
    }
    _ => {
      let h = (total / 3600.0).floor();
      let rem = total - h * 3600.0;
      let m = (rem / 60.0).floor();
      let s = rem - m * 60.0;
      (
        vec![Expr::Integer(h as i128), Expr::Integer(m as i128), field(s)],
        "Instant",
      )
    }
  };

  let mut parts = vec![Expr::List(fields.into()), str_expr(granularity)];
  parts.extend(zone);
  Ok(call("TimeObject", parts))
}

/// DateRange[start, end] / DateRange[start, end, increment]
///
/// Returns the list of dates from `start` to `end` (inclusive), each rendered
/// as a six-element date list `{y, m, d, h, min, sec.}` (the seconds field is
/// always a Real, matching wolframscript). The default increment is one day.
///
/// The increment may be a bare integer (interpreted as days), a `Quantity[n,
/// unit]` (units "Seconds", "Minutes", "Hours", "Days", "Weeks", "Months",
/// "Years"), or a string unit name (increment of one). "Months" and "Years"
/// step by the calendar; the other units step by a fixed number of seconds.
/// If `start` is after `end` the result is the empty list.
pub fn date_range_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("DateRange", args));

  if args.len() != 2 && args.len() != 3 {
    return unevaluated();
  }

  // (Evaluated already: their messages are not repeated.)
  let start_arg =
    crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(&args[0]))?;
  let end_arg =
    crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(&args[1]))?;

  // Pad a partial date spec to six components {y, m, d, h, min, sec}.
  let pad_full = |c: Vec<f64>| -> Option<[f64; 6]> {
    if c.is_empty() {
      return None;
    }
    let mut out = [0.0_f64; 6];
    out[1] = 1.0; // default month
    out[2] = 1.0; // default day
    for (i, v) in c.into_iter().take(6).enumerate() {
      out[i] = v;
    }
    Some(out)
  };

  let Some(start) = extract_date_components(&start_arg).and_then(pad_full)
  else {
    return unevaluated();
  };
  let Some(end) = extract_date_components(&end_arg).and_then(pad_full) else {
    return unevaluated();
  };

  // Parse the optional increment into either a fixed number of seconds or a
  // calendar step expressed as (months, years).
  enum Step {
    Seconds(f64),
    Calendar { months: i64 },
  }

  let unit_to_step = |unit: &str, qty: f64| -> Option<Step> {
    match unit {
      "Second" | "Seconds" => Some(Step::Seconds(qty)),
      "Minute" | "Minutes" => Some(Step::Seconds(qty * 60.0)),
      "Hour" | "Hours" => Some(Step::Seconds(qty * 3600.0)),
      "Day" | "Days" => Some(Step::Seconds(qty * 86400.0)),
      "Week" | "Weeks" => Some(Step::Seconds(qty * 7.0 * 86400.0)),
      "Month" | "Months" => Some(Step::Calendar { months: qty as i64 }),
      "Year" | "Years" => Some(Step::Calendar {
        months: qty as i64 * 12,
      }),
      _ => None,
    }
  };

  let step = if args.len() == 3 {
    let inc = crate::evaluator::evaluate_expr_to_expr(&args[2])?;
    match &inc {
      // Bare integer/real → number of days.
      Expr::Integer(n) => Step::Seconds(*n as f64 * 86400.0),
      Expr::Real(r) => Step::Seconds(*r * 86400.0),
      // String unit name → step of one of that unit.
      Expr::String(u) => match unit_to_step(u, 1.0) {
        Some(s) => s,
        None => return unevaluated(),
      },
      // Quantity[n, "Unit"]
      Expr::FunctionCall { name, args: qargs }
        if name == "Quantity" && qargs.len() == 2 =>
      {
        let qty = match &qargs[0] {
          Expr::Integer(n) => *n as f64,
          Expr::Real(r) => *r,
          _ => return unevaluated(),
        };
        let unit = match &qargs[1] {
          Expr::String(u) => u.clone(),
          _ => return unevaluated(),
        };
        match unit_to_step(&unit, qty) {
          Some(s) => s,
          None => return unevaluated(),
        }
      }
      _ => return unevaluated(),
    }
  } else {
    Step::Seconds(86400.0)
  };

  let make_elem = |y: i64, m: i64, d: i64, h: i64, min: i64, sec: f64| {
    Expr::List(
      vec![
        Expr::Integer(y as i128),
        Expr::Integer(m as i128),
        Expr::Integer(d as i128),
        Expr::Integer(h as i128),
        Expr::Integer(min as i128),
        Expr::Real(sec),
      ]
      .into(),
    )
  };

  let start_secs = date_to_absolute_seconds(
    start[0] as i64,
    start[1] as i64,
    start[2] as i64,
    start[3] as i64,
    start[4] as i64,
    start[5],
  );
  let end_secs = date_to_absolute_seconds(
    end[0] as i64,
    end[1] as i64,
    end[2] as i64,
    end[3] as i64,
    end[4] as i64,
    end[5],
  );

  let mut result = Vec::new();

  match step {
    Step::Seconds(step_secs) => {
      if step_secs <= 0.0 {
        return unevaluated();
      }
      // Guard against pathologically large ranges.
      let count = ((end_secs - start_secs) / step_secs).floor();
      if count > 1_000_000.0 {
        return unevaluated();
      }
      let mut secs = start_secs;
      while secs <= end_secs + 1e-6 {
        let (y, m, d, h, min, sec) = absolute_seconds_to_date(secs);
        result.push(make_elem(y, m, d, h, min, sec));
        secs += step_secs;
      }
    }
    Step::Calendar { months } => {
      if months <= 0 {
        return unevaluated();
      }
      // Step by whole months, preserving the day/time of `start` and clamping
      // the day to the number of days available in the target month.
      let base_y = start[0] as i64;
      let base_m0 = start[1] as i64 - 1; // zero-based month index
      let base_d = start[2] as i64;
      let h = start[3] as i64;
      let min = start[4] as i64;
      let sec = start[5];
      let mut k: i64 = 0;
      loop {
        let total_m0 = base_m0 + k * months;
        let y = base_y + total_m0.div_euclid(12);
        let m = total_m0.rem_euclid(12) + 1;
        let d = base_d.min(days_in_month(y, m));
        let secs = date_to_absolute_seconds(y, m, d, h, min, sec);
        if secs > end_secs + 1e-6 {
          break;
        }
        result.push(make_elem(y, m, d, h, min, sec));
        k += 1;
        if k > 1_000_000 {
          return unevaluated();
        }
      }
    }
  }

  Ok(Expr::List(result.into()))
}

/// JulianDate[] / JulianDate[{y, m, d, h, min, s}] - Julian date of the
/// current instant or of a proleptic-Gregorian date list. Wolfram has
/// no input year zero: 0 and -1 both denote 1 BC (astronomical year 0),
/// so negative years shift by one. Date lists are taken as-is with no
/// time-zone adjustment, matching wolframscript.
pub fn julian_date_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = |args: &[Expr]| unevaluated("JulianDate", args);
  let say_arg = |e: &Expr| {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text("JulianDate::arg: Argument ".into()),
      crate::syntax::MessagePiece::Expr(e),
      crate::syntax::MessagePiece::Text(
        " cannot be interpreted as a date or time input.".into(),
      ),
    ]));
  };

  if let Some(option) = args.iter().skip(1).find(|a| {
    matches!(a, Expr::Rule { pattern, .. }
      if matches!(pattern.as_ref(), Expr::Identifier(_)))
  }) && let Expr::Rule { pattern, .. } = option
  {
    crate::emit_message(&format!(
      "JulianDate::optx: Unknown option {} in {}.",
      crate::syntax::expr_to_output(pattern),
      crate::syntax::expr_to_output(&unevaluated(args))
    ));
    return Ok(unevaluated(args));
  }
  // JulianDate["variant", date]: the Julian date less the variant's epoch;
  // an unknown variant holds the call silently.
  if let [Expr::String(variant), date] = args {
    let Some(offset) = julian_variant_offset(variant) else {
      return Ok(unevaluated(args));
    };
    let jd = julian_date_ast(std::slice::from_ref(date))?;
    return Ok(match jd {
      Expr::Real(v) => Expr::Real(v - offset),
      _ => unevaluated(args),
    });
  }
  if let [Expr::String(text)] = args {
    // A bare variant is the current instant in it.
    if let Some(offset) = julian_variant_offset(text) {
      return Ok(match julian_date_ast(&[])? {
        Expr::Real(v) => Expr::Real(v - offset),
        _ => unevaluated(args),
      });
    }
    let list = date_list_ast(std::slice::from_ref(&args[0]))?;
    if matches!(list, Expr::List(_)) {
      return julian_date_ast(&[list]);
    }
    crate::emit_message(&format!(
      "JulianDate::jdtp: Argument {text} is not a recognized Julian date \
       variant."
    ));
    return Ok(unevaluated(args));
  }
  // A number is an absolute time: seconds since 1900-01-01 00:00 UT.
  if let [t] = args
    && matches!(t, Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_))
    && let Some(secs) = crate::functions::math_ast::try_eval_to_f64(t)
  {
    return Ok(Expr::Real(2415020.5 + secs / 86400.0));
  }

  if args.is_empty() {
    use web_time::{SystemTime, UNIX_EPOCH};
    let unix = SystemTime::now()
      .duration_since(UNIX_EPOCH)
      .map_or(0.0, |d| d.as_secs_f64());
    return Ok(Expr::Real(2440587.5 + unix / 86400.0));
  }
  if args.len() != 1 {
    return Ok(unevaluated(args));
  }

  // A DateObject argument contributes its component list directly (all
  // Woxi date instants carry TimeZone 0, matching JulianDate's UTC base).
  if let Expr::FunctionCall { name, args: dargs } = &args[0]
    && name == "DateObject"
    && !dargs.is_empty()
    && matches!(&dargs[0], Expr::List(_))
  {
    return julian_date_ast(std::slice::from_ref(&dargs[0]));
  }

  let items = match &args[0] {
    Expr::List(items) if !items.is_empty() && items.len() <= 6 => items,
    other => {
      say_arg(other);
      return Ok(unevaluated(args));
    }
  };
  let mut parts: Vec<f64> = Vec::with_capacity(6);
  for item in items {
    match item {
      Expr::Integer(v) => parts.push(*v as f64),
      Expr::Real(v) => parts.push(*v),
      Expr::FunctionCall { name, args } if name == "Rational" => {
        match (&args[0], &args[1]) {
          (Expr::Integer(p), Expr::Integer(q)) if *q != 0 => {
            parts.push(*p as f64 / *q as f64);
          }
          _ => return Ok(unevaluated(&[Expr::List(items.clone())])),
        }
      }
      _ => {
        say_arg(&args[0]);
        return Ok(unevaluated(&[Expr::List(items.clone())]));
      }
    }
  }
  while parts.len() < 3 {
    parts.push(1.0);
  }
  while parts.len() < 6 {
    parts.push(0.0);
  }

  // Proleptic Gregorian JDN (floor divisions for negative years), exact in
  // integers. A component too large for that (a year of 10^30 is
  // legitimate input) takes the same formula in floating point.
  let jdn_exact = || -> Option<i128> {
    let int =
      |v: f64| (v.is_finite() && v.abs() < 1e36).then(|| v.trunc() as i128);
    let y_input = int(parts[0])?;
    // No input year zero: 0 and -1 are both 1 BC (astronomical 0)
    let y = if y_input < 0 { y_input + 1 } else { y_input };
    let (m, d) = (int(parts[1])?, int(parts[2])?);
    let a = (14 - m).div_euclid(12);
    let y2 = y.checked_add(4800 - a)?;
    let m2 = m.checked_add(12 * a - 3)?;
    let days = 365i128.checked_mul(y2)?.checked_add(
      y2.div_euclid(4) - y2.div_euclid(100) + y2.div_euclid(400),
    )?;
    d.checked_add(m2.checked_mul(153)?.checked_add(2)?.div_euclid(5))?
      .checked_add(days)?
      .checked_sub(32045)
  };
  let jdn = jdn_exact().map_or_else(
    || {
      let y = parts[0].trunc();
      let y = if y < 0.0 { y + 1.0 } else { y };
      let (m, d) = (parts[1].trunc(), parts[2].trunc());
      let a = (14.0 - m).div_euclid(12.0);
      let y2 = y + 4800.0 - a;
      let m2 = m + 12.0 * a - 3.0;
      d + (153.0 * m2 + 2.0).div_euclid(5.0) + 365.0 * y2 + y2.div_euclid(4.0)
        - y2.div_euclid(100.0)
        + y2.div_euclid(400.0)
        - 32045.0
    },
    |jdn| jdn as f64,
  );

  // Single division keeps the float rounding identical to wolframscript
  let seconds = (parts[3] - 12.0) * 3600.0 + parts[4] * 60.0 + parts[5];
  Ok(Expr::Real(jdn + seconds / 86400.0))
}

// ─── MidDate ────────────────────────────────────────────────────────

/// Calendar granularity names accepted by MidDate's second argument and
/// carried by DateObject/DateInterval expressions.
fn is_granularity_name(s: &str) -> bool {
  matches!(
    s,
    "Year"
      | "Quarter"
      | "Month"
      | "Week"
      | "Day"
      | "Hour"
      | "Minute"
      | "Second"
      | "Instant"
  )
}

/// The granularity implied by the number of components in a raw date list,
/// mirroring DateObject's tagging (1 → Year, …, 6 → Instant).
fn granularity_from_component_count(len: usize) -> &'static str {
  match len {
    1 => "Year",
    2 => "Month",
    3 => "Day",
    4 => "Hour",
    5 => "Minute",
    _ => "Instant",
  }
}

/// The real span in seconds of one granularity unit starting at the given
/// calendar date (a "Month" at 2024-02 is 29 days, at 2024-04 is 30).
fn granularity_actual_seconds(y: i64, m: i64, gran: &str) -> f64 {
  match gran {
    "Year" => days_in_year(y) as f64 * 86400.0,
    "Quarter" => {
      let qm = (m - 1) / 3 * 3 + 1;
      (days_in_month(y, qm)
        + days_in_month(y, qm + 1)
        + days_in_month(y, qm + 2)) as f64
        * 86400.0
    }
    "Month" => days_in_month(y, m) as f64 * 86400.0,
    "Week" => 7.0 * 86400.0,
    "Day" => 86400.0,
    "Hour" => 3600.0,
    "Minute" => 60.0,
    "Second" => 1.0,
    _ => 0.0, // "Instant"
  }
}

/// The average span in seconds of one granularity unit, used as the weight
/// in MidDate's default "GranularMean" method: all months weigh the mean
/// Gregorian month (30.436875 days) regardless of their actual length.
fn granularity_nominal_seconds(gran: &str) -> f64 {
  match gran {
    "Year" => 365.2425 * 86400.0,
    "Quarter" => 365.2425 / 4.0 * 86400.0,
    "Month" => 30.436875 * 86400.0,
    "Week" => 7.0 * 86400.0,
    "Day" => 86400.0,
    "Hour" => 3600.0,
    "Minute" => 60.0,
    "Second" => 1.0,
    _ => 0.0, // "Instant"
  }
}

/// The implicit interval covered by a raw component list with the given (or
/// implied) granularity, as (start, end, nominal_weight) in absolute seconds.
fn date_component_interval(
  list: &Expr,
  gran: Option<&str>,
) -> Option<(f64, f64, f64)> {
  let comps = extract_date_components(list)?;
  if comps.is_empty() {
    return None;
  }
  let gran = gran.map_or_else(
    || granularity_from_component_count(comps.len()).to_string(),
    str::to_string,
  );
  let mut y = comps[0] as i64;
  let mut m = if comps.len() > 1 { comps[1] as i64 } else { 1 };
  let mut d = if comps.len() > 2 { comps[2] as i64 } else { 1 };
  let h = if comps.len() > 3 { comps[3] as i64 } else { 0 };
  let mi = if comps.len() > 4 { comps[4] as i64 } else { 0 };
  let s = if comps.len() > 5 { comps[5] } else { 0.0 };
  match gran.as_str() {
    // A Week-granular date denotes the week containing it, starting Monday.
    "Week" => {
      let abs = date_to_absolute_days(y, m, d) - day_of_week(y, m, d);
      let (ny, nm, nd) = absolute_days_to_date(abs);
      y = ny;
      m = nm;
      d = nd;
    }
    // A Quarter-granular date denotes the quarter containing its month.
    "Quarter" => {
      m = (m - 1) / 3 * 3 + 1;
      d = 1;
    }
    _ => {}
  }
  let start = date_to_absolute_seconds(y, m, d, h, mi, s);
  let end = start + granularity_actual_seconds(y, m, &gran);
  Some((start, end, granularity_nominal_seconds(&gran)))
}

/// The implicit time interval covered by a single date specification
/// (DateObject, DateInterval, date list, or date string), as
/// (start, end, nominal_weight) in absolute seconds since 1900-01-01.
fn date_spec_interval(expr: &Expr) -> Option<(f64, f64, f64)> {
  let evaluated = crate::evaluator::evaluate_expr_to_expr(expr).ok()?;
  match &evaluated {
    // Canonical form: DateInterval[{{start, end}, …}, gran, cal, tz].
    // The interval runs from the start of its first date to the *end* of
    // its last granular unit (a Day interval covers the whole end day).
    Expr::FunctionCall { name, args }
      if name == "DateInterval" && !args.is_empty() =>
    {
      let gran = match args.get(1) {
        Some(Expr::String(g) | Expr::Identifier(g))
          if is_granularity_name(g) =>
        {
          g.clone()
        }
        _ => "Day".to_string(),
      };
      let Expr::List(pairs) = &args[0] else {
        return None;
      };
      let mut lo = f64::INFINITY;
      let mut hi = f64::NEG_INFINITY;
      for pair in pairs {
        let Expr::List(se) = pair else {
          return None;
        };
        if se.len() != 2 {
          return None;
        }
        let (start, _, _) = date_component_interval(&se[0], Some(&gran))?;
        let (_, end, _) = date_component_interval(&se[1], Some(&gran))?;
        lo = lo.min(start);
        hi = hi.max(end);
      }
      if !lo.is_finite() || !hi.is_finite() {
        return None;
      }
      Some((lo, hi, hi - lo))
    }
    Expr::FunctionCall { name, args }
      if name == "DateObject" && !args.is_empty() =>
    {
      let gran = match args.get(1) {
        Some(Expr::String(g) | Expr::Identifier(g))
          if is_granularity_name(g) =>
        {
          Some(g.as_str())
        }
        _ => None,
      };
      date_component_interval(&args[0], gran)
    }
    Expr::List(_) => date_component_interval(&evaluated, None),
    Expr::String(s) => {
      let (y, m, d) = parse_date_string(s)?;
      let start = date_to_absolute_seconds(y, m, d, 0, 0, 0.0);
      Some((start, start + 86400.0, 86400.0))
    }
    _ => None,
  }
}

/// Build the DateObject for an instant truncated to the given granularity.
fn instant_to_granular_date_object(
  seconds: f64,
  gran: &str,
  whole_seconds_exact: bool,
) -> Expr {
  // Round to microseconds so float noise cannot flip a calendar boundary.
  let seconds = (seconds * 1e6).round() / 1e6;
  let (y, m, d, h, mi, s) = absolute_seconds_to_date(seconds);
  let int = |v: i64| Expr::Integer(v as i128);
  let with_time_zone = |fields: Vec<Expr>, gran: &str| {
    call(
      "DateObject",
      vec![
        Expr::List(fields.into()),
        str_expr(gran),
        str_expr("Gregorian"),
        Expr::Real(0.0),
      ],
    )
  };
  let date_only = |fields: Vec<Expr>, gran: &str| {
    call(
      "DateObject",
      vec![Expr::List(fields.into()), str_expr(gran)],
    )
  };
  match gran {
    "Year" => date_only(vec![int(y)], "Year"),
    "Quarter" => date_only(vec![int(y), int((m - 1) / 3 * 3 + 1)], "Quarter"),
    "Month" => date_only(vec![int(y), int(m)], "Month"),
    "Week" => {
      let abs = date_to_absolute_days(y, m, d) - day_of_week(y, m, d);
      let (wy, wm, wd) = absolute_days_to_date(abs);
      date_only(vec![int(wy), int(wm), int(wd)], "Week")
    }
    "Day" => date_only(vec![int(y), int(m), int(d)], "Day"),
    "Hour" => with_time_zone(vec![int(y), int(m), int(d), int(h)], "Hour"),
    "Minute" => {
      with_time_zone(vec![int(y), int(m), int(d), int(h), int(mi)], "Minute")
    }
    "Second" => with_time_zone(
      vec![
        int(y),
        int(m),
        int(d),
        int(h),
        int(mi),
        int(s.floor() as i64),
      ],
      "Second",
    ),
    // Averaging a *collection* of dates, wolframscript reports a midpoint
    // that lands on a whole second as an exact integer; the midpoint of a
    // single date keeps its real spelling even when whole.
    _ => {
      let secs = if whole_seconds_exact && s.fract() == 0.0 && s.abs() < 1e15 {
        int(s as i64)
      } else {
        Expr::Real(s)
      };
      with_time_zone(
        vec![int(y), int(m), int(d), int(h), int(mi), secs],
        "Instant",
      )
    }
  }
}

/// MidDate[datespec] — the instant at the middle of the implicit interval
///   covered by a date (a "Month" date covers its whole month, and so on).
/// MidDate[{date1, date2, …}] — the mean of the dates' interval midpoints,
///   weighted by the nominal length of each date's granularity (Wolfram's
///   default "GranularMean" method); instants get an unweighted mean.
/// MidDate[dateint] — the midpoint of a DateInterval.
/// MidDate[datespec, gran] — the result truncated to calendar granularity
///   gran ("Year", "Quarter", "Month", "Week", "Day", "Hour", "Minute",
///   "Second", or "Instant").
/// MidDate[datespec, gran, x] — the date at fraction x (instead of 1/2) of
///   the interval; for a list of dates x spans their overall bounds.
pub fn mid_date_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("MidDate", args));
  if args.is_empty() || args.len() > 3 {
    return unevaluated();
  }

  // A fraction that is no number in [0, 1] is reported before anything
  // else.
  if let Some(x) = args.get(2)
    && crate::functions::math_ast::try_eval_to_f64(x)
      .is_none_or(|v| !(0.0..=1.0).contains(&v))
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "MidDate::nquan: The fraction specification ",
      x,
      " should be a number between 0 and 1.",
    ));
    return unevaluated();
  }

  let out_gran: Option<String> = match args.get(1) {
    None => None,
    Some(g) => match &crate::evaluator::evaluate_expr_to_expr(g)? {
      Expr::String(s) | Expr::Identifier(s) if is_granularity_name(s) => {
        Some(s.clone())
      }
      Expr::Identifier(s) if s == "Automatic" => None,
      // (wolframscript names MinDate, whose granularity reader it shares.)
      g @ (Expr::Identifier(_) | Expr::String(_)) => {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "MinDate::ngran: ",
          g,
          " is not a recognized date granularity specification.",
        ));
        return unevaluated();
      }
      _ => return unevaluated(),
    },
  };

  let fraction: Option<f64> = match args.get(2) {
    None => None,
    Some(x) => match &crate::evaluator::evaluate_expr_to_expr(x)? {
      Expr::Integer(n) => Some(*n as f64),
      Expr::Real(r) => Some(*r),
      Expr::FunctionCall { name, args: rargs }
        if name == "Rational" && rargs.len() == 2 =>
      {
        match (&rargs[0], &rargs[1]) {
          (Expr::Integer(p), Expr::Integer(q)) if *q != 0 => {
            Some(*p as f64 / *q as f64)
          }
          _ => return unevaluated(),
        }
      }
      _ => return unevaluated(),
    },
  };

  let date_arg = crate::evaluator::evaluate_expr_to_expr(&args[0])?;

  // A list argument is a collection of dates unless every element is a
  // number, in which case it is a single date list like {2024, 10, 1}.
  let mut collection = true;
  let specs: Vec<Expr> = match &date_arg {
    Expr::List(items)
      if !items.is_empty()
        && !items
          .iter()
          .all(|e| matches!(e, Expr::Integer(_) | Expr::Real(_))) =>
    {
      items.to_vec()
    }
    Expr::Association(pairs) if !pairs.is_empty() => {
      pairs.iter().map(|(_, v)| v.clone()).collect()
    }
    other => {
      collection = false;
      vec![other.clone()]
    }
  };

  let mut intervals: Vec<(f64, f64, f64)> = Vec::with_capacity(specs.len());
  for spec in &specs {
    match date_spec_interval(spec) {
      Some(iv) => intervals.push(iv),
      None => return unevaluated(),
    }
  }

  let point = if let Some(x) = fraction {
    // Fraction x of the overall bounds (for a single date, its interval).
    let lo = intervals
      .iter()
      .map(|iv| iv.0)
      .fold(f64::INFINITY, f64::min);
    let hi = intervals
      .iter()
      .map(|iv| iv.1)
      .fold(f64::NEG_INFINITY, f64::max);
    lo + x * (hi - lo)
  } else if intervals.len() == 1 {
    let (start, end, _) = intervals[0];
    f64::midpoint(start, end)
  } else {
    // "GranularMean": midpoints weighted by nominal granularity length.
    let total_weight: f64 = intervals.iter().map(|iv| iv.2).sum();
    if total_weight > 0.0 {
      intervals
        .iter()
        .map(|(s, e, w)| (s + e) / 2.0 * w)
        .sum::<f64>()
        / total_weight
    } else {
      // All instants: plain mean.
      intervals.iter().map(|(s, e, _)| (s + e) / 2.0).sum::<f64>()
        / intervals.len() as f64
    }
  };

  Ok(instant_to_granular_date_object(
    point,
    out_gran.as_deref().unwrap_or("Instant"),
    collection,
  ))
}

// ── Notebook-style DateObject panel ─────────────────────────────────────

/// Render `DateObject[…]` as the framed date panel Wolfram notebooks show:
/// a small calendar icon followed by the formatted date text and — for
/// instants carrying an explicit numeric time zone — a muted `GMT±h`
/// suffix. Returns `None` when the date cannot be formatted (symbolic
/// components), so those stay symbolic.
pub fn date_object_panel_svg(expr: &Expr) -> Option<String> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "DateObject" {
    return None;
  }
  let text = match date_string_ast(std::slice::from_ref(expr)) {
    Ok(Expr::String(ref s)) => s.clone(),
    _ => return None,
  };

  // Time-zone suffix, shown only when the date has a time of day and an
  // explicit numeric zone (like the notebook's `… 16:37:38 GMT+0`).
  let tz_label = match (args.first(), args.last()) {
    (Some(Expr::List(comps)), Some(tz))
      if args.len() >= 2 && comps.len() >= 4 =>
    {
      crate::functions::math_ast::try_eval_to_f64(tz).map(|z| {
        if z == z.trunc() {
          format!("GMT{}{}", if z < 0.0 { "-" } else { "+" }, z.abs() as i64)
        } else {
          format!("GMT{}{}", if z < 0.0 { "-" } else { "+" }, z.abs())
        }
      })
    }
    _ => None,
  };

  let theme = crate::functions::graphics::theme();
  let font_size = 14.0;
  // Atkinson Hyperlegible Mono (the monospace face all visual hosts map
  // `monospace` to) advances 0.632 em per glyph.
  let char_w = font_size * 0.632;
  let tz_font_size = 11.0;
  let tz_char_w = char_w * tz_font_size / font_size;
  let pad_x = 10.0;
  let icon_w = 14.0;
  let gap = 7.0;
  let height = 30.0;

  let text_w = text.chars().count() as f64 * char_w;
  let tz_w = tz_label
    .as_ref()
    .map_or(0.0, |t| 5.0 + t.chars().count() as f64 * tz_char_w);
  let width = (2.0 * pad_x + icon_w + gap + text_w + tz_w).ceil();

  let mut svg = format!(
    "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" \
     viewBox=\"0 0 {width} {height}\">",
  );
  // Panel frame
  svg.push_str(&format!(
    "<rect x=\"0.5\" y=\"0.5\" width=\"{}\" height=\"{}\" rx=\"4\" \
     fill=\"{}\" stroke=\"{}\"/>",
    width - 1.0,
    height - 1.0,
    theme.table_header_bg,
    theme.framed_border,
  ));
  // Calendar icon: body, header separator, and two binder rings
  let ix = pad_x;
  let iy = (height - 14.0) / 2.0;
  svg.push_str(&format!(
    "<g stroke=\"{c}\" stroke-width=\"1.2\" fill=\"none\">\
     <rect x=\"{bx:.1}\" y=\"{by:.1}\" width=\"13\" height=\"11.5\" rx=\"1.5\"/>\
     <line x1=\"{bx:.1}\" y1=\"{hy:.1}\" x2=\"{bx2:.1}\" y2=\"{hy:.1}\"/>\
     <line x1=\"{r1:.1}\" y1=\"{ry:.1}\" x2=\"{r1:.1}\" y2=\"{ry2:.1}\"/>\
     <line x1=\"{r2:.1}\" y1=\"{ry:.1}\" x2=\"{r2:.1}\" y2=\"{ry2:.1}\"/>\
     </g>",
    c = theme.text_secondary,
    bx = ix + 0.5,
    by = iy + 2.5,
    bx2 = ix + 13.5,
    hy = iy + 5.5,
    r1 = ix + 4.0,
    r2 = ix + 10.0,
    ry = iy + 0.5,
    ry2 = iy + 4.0,
  ));
  // Date text (dates contain no XML-special characters). The time-zone
  // label rides along as a tspan so it always starts right after the date
  // glyphs, whatever monospace face the host actually resolves.
  let tx = pad_x + icon_w + gap;
  let tz_span = tz_label.map_or_default(|tz| {
    format!(
      "<tspan dx=\"5\" font-size=\"{tz_font_size}\" fill=\"{}\">{}</tspan>",
      theme.text_muted, tz,
    )
  });
  svg.push_str(&format!(
    "<text x=\"{tx:.1}\" y=\"{ty:.1}\" font-family=\"monospace\" \
     font-size=\"{font_size}\" fill=\"{}\" xml:space=\"preserve\">{}{}</text>",
    theme.text_primary,
    text,
    tz_span,
    ty = height / 2.0 + font_size * 0.35,
  ));
  svg.push_str("</svg>");
  Some(svg)
}

/// DateWithinQ[container, date] — True when `date`'s calendar span lies
/// inside `container`'s span. Spans are half-open, so the instant at a day's
/// closing midnight is not within that day, while its opening midnight is.
/// Instant containers (and TimeObject arguments) stay silently unevaluated;
/// non-date arguments emit `::arg` and echo.
pub fn date_within_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("DateWithinQ", args));
  if args.len() != 2 {
    return unevaluated();
  }

  // Numeric calendar components of a date list (padded to y, mo, d, h, mi, s).
  fn comps(items: &[Expr]) -> Option<(i64, i64, i64, i64, i64, f64)> {
    if items.is_empty() || items.len() > 6 {
      return None;
    }
    let mut c = [0.0f64; 6];
    for (i, item) in items.iter().enumerate() {
      c[i] = match item {
        // As in extract_date_components: a component past 2^53 is not read
        // (it saturated the day arithmetic).
        Expr::Integer(n) if n.unsigned_abs() > 1 << 53 => return None,
        Expr::Integer(n) => *n as f64,
        Expr::Real(v) if v.abs() < 9.007_199_254_740_992e15 => *v,
        _ => return None,
      };
    }
    Some((
      c[0] as i64,
      if items.len() > 1 { c[1] as i64 } else { 1 },
      if items.len() > 2 { c[2] as i64 } else { 1 },
      if items.len() > 3 { c[3] as i64 } else { 0 },
      if items.len() > 4 { c[4] as i64 } else { 0 },
      if items.len() > 5 { c[5] } else { 0.0 },
    ))
  }

  // The instant that closes a span given its opening components and the
  // granularity level (1 = year … 6 = second/instant).
  fn unit_end(
    (y, mo, d, h, mi, s): (i64, i64, i64, i64, i64, f64),
    level: usize,
  ) -> f64 {
    match level {
      1 => date_to_absolute_seconds(y + 1, 1, 1, 0, 0, 0.0),
      2 => {
        let (ny, nm) = if mo == 12 { (y + 1, 1) } else { (y, mo + 1) };
        date_to_absolute_seconds(ny, nm, 1, 0, 0, 0.0)
      }
      3 => date_to_absolute_seconds(y, mo, d, h, mi, s) + 86400.0,
      4 => date_to_absolute_seconds(y, mo, d, h, mi, s) + 3600.0,
      5 => date_to_absolute_seconds(y, mo, d, h, mi, s) + 60.0,
      _ => date_to_absolute_seconds(y, mo, d, h, mi, s), // instant: a point
    }
  }

  // A DateInterval's granularity label mapped to its level.
  fn granularity_level(e: Option<&Expr>) -> usize {
    let name = match e {
      Some(Expr::String(s)) => s.as_str(),
      Some(Expr::Identifier(s)) => s.as_str(),
      _ => "Day",
    };
    match name {
      "Year" => 1,
      "Month" | "Quarter" | "Week" => 2,
      "Hour" => 4,
      "Minute" => 5,
      "Second" | "Instant" => 6,
      _ => 3,
    }
  }

  // The half-open [start, end) span of a DateObject (by component-list length)
  // or the overall span of a DateInterval (first sub-interval start … last
  // sub-interval end).
  fn span(e: &Expr) -> Option<(f64, f64)> {
    let Expr::FunctionCall { name, args } = e else {
      return None;
    };
    match name.as_str() {
      "DateObject" if !args.is_empty() => {
        let Expr::List(items) = &args[0] else {
          return None;
        };
        let c = comps(items)?;
        let start = date_to_absolute_seconds(c.0, c.1, c.2, c.3, c.4, c.5);
        Some((start, unit_end(c, items.len())))
      }
      "DateInterval" if !args.is_empty() => {
        let Expr::List(pairs) = &args[0] else {
          return None;
        };
        let level = granularity_level(args.get(1));
        let (mut min_start, mut max_end) = (f64::INFINITY, f64::NEG_INFINITY);
        for pair in pairs {
          let Expr::List(ends) = pair else {
            return None;
          };
          if ends.len() != 2 {
            return None;
          }
          let (Expr::List(sl), Expr::List(el)) = (&ends[0], &ends[1]) else {
            return None;
          };
          let sc = comps(sl)?;
          let ec = comps(el)?;
          let start =
            date_to_absolute_seconds(sc.0, sc.1, sc.2, sc.3, sc.4, sc.5);
          min_start = min_start.min(start);
          max_end = max_end.max(unit_end(ec, level));
        }
        if min_start.is_infinite() {
          return None;
        }
        Some((min_start, max_end))
      }
      _ => None,
    }
  }

  // Date-like but unresolvable arguments (TimeObject, instant containers)
  // stay silently unevaluated, matching wolframscript.
  let is_time_object = |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "TimeObject");
  if is_time_object(&args[0]) || is_time_object(&args[1]) {
    return unevaluated();
  }
  let arg_error = |e: &Expr| {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "DateWithinQ::arg: Argument ",
      e,
      " is not a valid date object expression.",
    ));
  };
  // Both arguments are reported.
  let first = span(&args[0]);
  let second = span(&args[1]);
  if first.is_none() {
    arg_error(&args[0]);
  }
  if second.is_none() {
    arg_error(&args[1]);
  }
  let (Some((s1, e1)), Some((s2, e2))) = (first, second) else {
    return unevaluated();
  };
  // An instant container is a point; wolframscript leaves those calls
  // unevaluated rather than answering.
  if s1 == e1 {
    return unevaluated();
  }
  let within = s2 >= s1 && e2 <= e1 && s2 < e1;
  Ok(bool_expr(within))
}

/// DateSelect[list, crit] — the dates of `list` for which `crit[date]` is
/// True (exactly Select). DateSelect[DateInterval[...], crit] first enumerates
/// the interval's constituent days (Day granularity) as DateObjects. Other
/// granularities and non-list/interval arguments are left unevaluated.
pub fn date_select_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("DateSelect", args));
  if args.len() != 2 {
    return unevaluated();
  }

  // Build the list of candidate dates.
  let list = match &args[0] {
    Expr::List(_) => args[0].clone(),
    Expr::FunctionCall { name, args: dargs }
      if name == "DateInterval" && dargs.len() >= 2 =>
    {
      // Only Day-granularity intervals are enumerated here.
      let is_day = matches!(&dargs[1], Expr::String(s) if s == "Day")
        || matches!(&dargs[1], Expr::Identifier(s) if s == "Day");
      if !is_day {
        return unevaluated();
      }
      let Expr::List(pairs) = &dargs[0] else {
        return unevaluated();
      };
      // Read the first three (y, m, d) components of a date list.
      let ymd = |e: &Expr| -> Option<(i64, i64, i64)> {
        let Expr::List(c) = e else { return None };
        if c.len() < 3 {
          return None;
        }
        let g = |x: &Expr| match x {
          Expr::Integer(n) => Some(*n as i64),
          Expr::Real(v) => Some(*v as i64),
          _ => None,
        };
        Some((g(&c[0])?, g(&c[1])?, g(&c[2])?))
      };
      let mut days: Vec<Expr> = Vec::new();
      for pair in pairs {
        let Expr::List(ends) = pair else {
          return unevaluated();
        };
        if ends.len() != 2 {
          return unevaluated();
        }
        let (Some(s), Some(e)) = (ymd(&ends[0]), ymd(&ends[1])) else {
          return unevaluated();
        };
        let start = date_to_absolute_days(s.0, s.1, s.2);
        let end = date_to_absolute_days(e.0, e.1, e.2);
        for abs in start..=end {
          let (y, m, d) = absolute_days_to_date(abs);
          let obj = crate::evaluator::evaluate_expr_to_expr(&call1(
            "DateObject",
            Expr::List(
              vec![
                Expr::Integer(y as i128),
                Expr::Integer(m as i128),
                Expr::Integer(d as i128),
              ]
              .into(),
            ),
          ))?;
          days.push(obj);
        }
      }
      Expr::List(days.into())
    }
    _ => return unevaluated(),
  };

  // A named slot in the criterion (`#Month`, `#Day`, …) reads that
  // property of the date: rewrite `Slot["p"]` to `DateValue[#, "p"]`.
  let crit = crate::evaluator::evaluate_expr_to_expr(&Expr::ReplaceAll {
    expr: Box::new(args[1].clone()),
    rules: Box::new(Expr::RuleDelayed {
      pattern: Box::new(call1(
        "Slot",
        Expr::Pattern {
          name: "k".to_string(),
          head: Some("String".to_string()),
          blank_type: 1,
        },
      )),
      replacement: Box::new(call(
        "DateValue",
        vec![Expr::Slot(1), Expr::Identifier("k".to_string())],
      )),
    }),
  })?;
  // Filtering is exactly Select.
  crate::evaluator::evaluate_expr_to_expr(&call("Select", vec![list, crit]))
}

/// DateOverlapsQ[date1, date2] — True when the calendar spans of two
/// DateObjects or DateIntervals share a common sub-span. Spans are half-open
/// [start, end) in absolute seconds, so adjacent calendar units (e.g. two
/// consecutive days) do not overlap, while intervals that share an interior
/// unit do. Non-date arguments (or instant points) stay unevaluated.
pub fn date_overlaps_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("DateOverlapsQ", args));
  if args.len() != 2 {
    return unevaluated();
  }

  // Numeric calendar components of a date list (padded to y, mo, d, h, mi, s).
  fn components(list: &[Expr]) -> Option<(i64, i64, i64, i64, i64, f64)> {
    if list.is_empty() || list.len() > 6 {
      return None;
    }
    let mut c = [0.0f64; 6];
    for (i, item) in list.iter().enumerate() {
      c[i] = match item {
        Expr::Integer(n) => *n as f64,
        Expr::Real(v) => *v,
        _ => return None,
      };
    }
    Some((
      c[0] as i64,
      if list.len() > 1 { c[1] as i64 } else { 1 },
      if list.len() > 2 { c[2] as i64 } else { 1 },
      if list.len() > 3 { c[3] as i64 } else { 0 },
      if list.len() > 4 { c[4] as i64 } else { 0 },
      if list.len() > 5 { c[5] } else { 0.0 },
    ))
  }

  // The instant that closes a span, given its opening components and the
  // granularity level (1 = year … 6 = second).
  fn end_of_unit(
    (y, mo, d, h, mi, s): (i64, i64, i64, i64, i64, f64),
    level: usize,
  ) -> f64 {
    match level {
      1 => date_to_absolute_seconds(y + 1, 1, 1, 0, 0, 0.0),
      2 => {
        let (ny, nm) = if mo == 12 { (y + 1, 1) } else { (y, mo + 1) };
        date_to_absolute_seconds(ny, nm, 1, 0, 0, 0.0)
      }
      3 => date_to_absolute_seconds(y, mo, d, h, mi, s) + 86400.0,
      4 => date_to_absolute_seconds(y, mo, d, h, mi, s) + 3600.0,
      5 => date_to_absolute_seconds(y, mo, d, h, mi, s) + 60.0,
      _ => date_to_absolute_seconds(y, mo, d, h, mi, s) + 1.0,
    }
  }

  // Map a granularity label to its level.
  fn granularity_level(e: Option<&Expr>) -> usize {
    let name = match e {
      Some(Expr::String(s)) => s.as_str(),
      Some(Expr::Identifier(s)) => s.as_str(),
      _ => "Day",
    };
    match name {
      "Year" => 1,
      "Month" | "Quarter" | "Week" => 2,
      "Hour" => 4,
      "Minute" => 5,
      "Second" | "Instant" => 6,
      _ => 3, // Day (default)
    }
  }

  // All half-open spans covered by a DateObject (one) or DateInterval (one
  // per sub-interval). `None` for anything that is not such an object.
  fn spans(e: &Expr) -> Option<Vec<(f64, f64)>> {
    let Expr::FunctionCall { name, args } = e else {
      return None;
    };
    match name.as_str() {
      "DateObject" if !args.is_empty() => {
        let Expr::List(items) = &args[0] else {
          return None;
        };
        let comps = components(items)?;
        let start = date_to_absolute_seconds(
          comps.0, comps.1, comps.2, comps.3, comps.4, comps.5,
        );
        Some(vec![(start, end_of_unit(comps, items.len()))])
      }
      "DateInterval" if !args.is_empty() => {
        let Expr::List(pairs) = &args[0] else {
          return None;
        };
        let level = granularity_level(args.get(1));
        let mut out = Vec::new();
        for pair in pairs {
          let Expr::List(ends) = pair else {
            return None;
          };
          if ends.len() != 2 {
            return None;
          }
          let (Expr::List(sl), Expr::List(el)) = (&ends[0], &ends[1]) else {
            return None;
          };
          let sc = components(sl)?;
          let ec = components(el)?;
          let start =
            date_to_absolute_seconds(sc.0, sc.1, sc.2, sc.3, sc.4, sc.5);
          out.push((start, end_of_unit(ec, level)));
        }
        if out.is_empty() {
          return None;
        }
        Some(out)
      }
      _ => None,
    }
  }

  let arg_error = |e: &Expr| {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "DateOverlapsQ::arg: Argument ",
      e,
      " is not a valid date object expression.",
    ));
  };
  // When either is no date, each argument other than a DateObject is
  // reported, a DateInterval among them.
  let (Some(a), Some(b)) = (spans(&args[0]), spans(&args[1])) else {
    for arg in args {
      let date_object = matches!(arg, Expr::FunctionCall { name, .. }
        if name == "DateObject")
        && spans(arg).is_some();
      if !date_object {
        arg_error(arg);
      }
    }
    return unevaluated();
  };
  // Two half-open spans overlap when they share positive-length interior.
  let overlaps = a
    .iter()
    .any(|&(s1, e1)| b.iter().any(|&(s2, e2)| s1.max(s2) < e1.min(e2)));
  Ok(bool_expr(overlaps))
}

/// FromJulianDate[jd] — the DateObject instant of a Julian date (days
/// since noon on -4714-11-24, proleptic Gregorian). Exact input gives
/// exact time components (integer seconds when whole); Real input gives a
/// Real seconds component. Non-numeric arguments emit ::arg.
/// FromJulianDate["type", jd, TimeZone -> tz] and FromJulianDate[jd,
/// TimeZone -> tz]: a modified ("Modified", JD − 2400000.5) or reduced
/// ("Reduced", JD − 2400000) Julian date is shifted back to a Julian date,
/// and the date is given in time zone tz (hours ahead of UT).
pub fn from_julian_date_general_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("FromJulianDate", args));
  let (pos, opts) = crate::evaluator::dispatch::split_trailing_options(args);
  let (offset, jd) = match pos {
    [jd] => (Expr::Integer(0), jd),
    [variant, jd] => match variant {
      Expr::String(t) if julian_variant_offset(t).is_some() => {
        (julian_variant_epoch(t), jd)
      }
      other => {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(
            "FromJulianDate::jdtp: Argument ".into(),
          ),
          crate::syntax::MessagePiece::Expr(other),
          crate::syntax::MessagePiece::Text(
            " is not a recognized Julian date variant.".into(),
          ),
        ]));
        return unevaluated();
      }
    },
    _ => return unevaluated(),
  };
  let mut tz: Option<Expr> = None;
  for (name, value) in &opts {
    match name.as_str() {
      "TimeZone" if matches!(value, Expr::Integer(_) | Expr::Real(_)) => {
        tz = Some(value.clone());
      }
      _ => return unevaluated(),
    }
  }
  let mut shifted = vec![jd.clone(), offset];
  if let Some(z) = &tz {
    shifted.push(times(vec![
      z.clone(),
      call("Rational", vec![Expr::Integer(1), Expr::Integer(24)]),
    ]));
  }
  let jd = crate::evaluator::evaluate_expr_to_expr(&plus(shifted))?;
  let result = from_julian_date_ast(std::slice::from_ref(&jd))?;
  match (&result, tz) {
    (Expr::FunctionCall { name, args: dargs }, Some(z))
      if name == "DateObject" && dargs.len() == 4 =>
    {
      let mut dargs = dargs.to_vec();
      dargs[3] = Expr::Real(
        crate::functions::math_ast::try_eval_to_f64(&z).unwrap_or(0.0),
      );
      Ok(call("DateObject", dargs))
    }
    (Expr::FunctionCall { name, .. }, _) if name == "FromJulianDate" => {
      unevaluated()
    }
    _ => Ok(result.clone()),
  }
}

/// The Julian date at which a Julian date variant counts zero
/// (wolframscript-verified; "Julian" itself is no variant).
fn julian_variant_epoch(variant: &str) -> Expr {
  let half =
    |n: i128| call("Rational", vec![Expr::Integer(n), Expr::Integer(2)]);
  match variant {
    "Modified" => half(4800001),
    "Reduced" => Expr::Integer(2400000),
    "Truncated" => half(4880001),
    "Dublin" => Expr::Integer(2415020),
    "CNES" => half(4866565),
    "CCSDS" => half(4872409),
    _ => Expr::Integer(0),
  }
}

fn julian_variant_offset(variant: &str) -> Option<f64> {
  match variant {
    "Modified" => Some(2400000.5),
    "Reduced" => Some(2400000.0),
    "Truncated" => Some(2440000.5),
    "Dublin" => Some(2415020.0),
    "CNES" => Some(2433282.5),
    "CCSDS" => Some(2436204.5),
    _ => None,
  }
}

pub fn from_julian_date_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("FromJulianDate", args));
  if args.len() != 1 {
    return unevaluated();
  }
  // jd as exact (num, den) plus realness; reals convert via their exact
  // binary fraction so the calendar arithmetic is exact either way.
  let (num, den, is_real): (i128, i128, bool) = match &args[0] {
    Expr::Integer(n) => (*n, 1, false),
    Expr::FunctionCall { name, args: ra }
      if name == "Rational" && ra.len() == 2 =>
    {
      match (&ra[0], &ra[1]) {
        (Expr::Integer(p), Expr::Integer(q)) if *q > 0 => (*p, *q, false),
        _ => return unevaluated(),
      }
    }
    Expr::Real(v) if v.is_finite() => {
      let bits = v.to_bits();
      let sign = if bits >> 63 == 0 { 1i128 } else { -1 };
      let exp = ((bits >> 52) & 0x7ff) as i64;
      let frac = (bits & ((1u64 << 52) - 1)) as i128;
      let (m, e2) = if exp == 0 {
        (frac, -1074i64)
      } else {
        (frac + (1i128 << 52), exp - 1075)
      };
      if *v == 0.0 {
        (0, 1, true)
      } else if (0..70).contains(&e2) {
        (sign * (m << e2), 1, true)
      } else if e2 < 0 && e2 > -100 {
        (sign * m, 1i128 << (-e2), true)
      } else {
        return unevaluated();
      }
    }
    _ => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "FromJulianDate::arg: Argument ",
        &args[0],
        " cannot be interpreted as a Julian date input.",
      ));
      return unevaluated();
    }
  };

  // Split jd + 1/2 into whole days (the Julian day number at the civil
  // date) and the fraction of the day since midnight.
  let shifted_num = num
    .checked_mul(2)
    .and_then(|x| x.checked_add(den))
    .map(|x| (x, den * 2));
  let Some((sn, sd)) = shifted_num else {
    return unevaluated();
  };
  let days = sn.div_euclid(sd);
  let frac_num = sn.rem_euclid(sd); // fraction = frac_num / sd of a day

  // Fliegel–Van Flandern: Julian day number → proleptic Gregorian date.
  let jdn = days;
  let a = jdn + 68569;
  let b = (4 * a).div_euclid(146097);
  let c = a - (146097 * b + 3).div_euclid(4);
  let d = (4000 * (c + 1)).div_euclid(1461001);
  let e = c - (1461 * d).div_euclid(4) + 31;
  let m = (80 * e).div_euclid(2447);
  let day = e - (2447 * m).div_euclid(80);
  let f = m.div_euclid(11);
  let month = m + 2 - 12 * f;
  let mut year = 100 * (b - 49) + d + f;
  // Fliegel–Van Flandern yields astronomical years (with a year 0);
  // wolframscript's DateObject uses historical numbering, so astronomical
  // 0 is -1, -4713 is -4714, and so on.
  if year <= 0 {
    year -= 1;
  }

  // Time of day from the exact fraction: seconds = frac * 86400.
  let total_secs_num = frac_num * 86400; // / sd
  let whole_secs = total_secs_num.div_euclid(sd);
  let rem_num = total_secs_num.rem_euclid(sd);
  let hour = whole_secs.div_euclid(3600);
  let minute = (whole_secs.rem_euclid(3600)).div_euclid(60);
  let sec_whole = whole_secs.rem_euclid(60);
  let second: Expr = if is_real {
    Expr::Real(sec_whole as f64 + rem_num as f64 / sd as f64)
  } else if rem_num == 0 {
    Expr::Integer(sec_whole)
  } else {
    let g = {
      let (mut x, mut y) = (rem_num, sd);
      while y != 0 {
        (x, y) = (y, x % y);
      }
      x.max(1)
    };
    crate::evaluator::evaluate_expr_to_expr(&plus(vec![
      Expr::Integer(sec_whole),
      call(
        "Rational",
        vec![Expr::Integer(rem_num / g), Expr::Integer(sd / g)],
      ),
    ]))?
  };

  Ok(call(
    "DateObject",
    vec![
      Expr::List(
        vec![
          Expr::Integer(year),
          Expr::Integer(month),
          Expr::Integer(day),
          Expr::Integer(hour),
          Expr::Integer(minute),
          second,
        ]
        .into(),
      ),
      str_expr("Instant"),
      str_expr("Gregorian"),
      Expr::Real(0.0),
    ],
  ))
}

/// `Clock[]`, `Clock[tmax]`, `Clock[{tmin, tmax}]`, `Clock[{tmin, tmax, dt}]`,
/// each optionally followed by a period. Outside `Dynamic` a clock does not
/// tick: like wolframscript, the kernel answers its starting value `tmin`,
/// exactly as written (`Clock[{2, 5}, 3]` is 2, `Clock[{a, b}]` is `a`). The
/// period — by default `tmax - tmin` — has to be a finite positive number,
/// else `Clock::period` is reported (the value is still `tmin`). An iterator
/// of the wrong length reports `Clock::vals` and stays unevaluated.
///
/// While a live widget runs its body it says how long the clock has been
/// going ([`crate::set_clock_time`]); the clock then shows where it has got
/// to in its cycle, and asks to be shown again.
pub fn clock_ast(args: &[Expr]) -> Option<Expr> {
  let (tmin, tmax) = match args.first() {
    None => (Expr::Integer(0), Expr::Integer(1)),
    Some(Expr::List(items)) if items.len() == 2 || items.len() == 3 => {
      (items[0].clone(), items[1].clone())
    }
    Some(spec @ Expr::List(_)) => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Clock::vals: Clock called with illegal iterator values, ",
        spec,
        ".",
      ));
      return None;
    }
    Some(max) => (Expr::Integer(0), max.clone()),
  };
  let period = match args.get(1) {
    Some(p) => p.clone(),
    None => crate::functions::math_ast::plus_ast(&[
      tmax.clone(),
      crate::functions::math_ast::times_ast(&[Expr::Integer(-1), tmin.clone()])
        .ok()?,
    ])
    .ok()?,
  };
  let numeric =
    crate::evaluator::evaluate_function_call_ast("N", &[period]).ok()?;
  let finite_positive = matches!(&numeric, Expr::Real(x) if x.is_finite() && *x > 0.0)
    || matches!(&numeric, Expr::Integer(n) if *n > 0);
  if !finite_positive {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Clock::period: Clock period ",
      &numeric,
      " is not a finite positive number.",
    ));
  } else if let Some(elapsed) = crate::clock_time() {
    let number = crate::functions::math_ast::try_eval_to_f64;
    let step = match args.first() {
      Some(Expr::List(items)) => items.get(2).and_then(number),
      _ => None,
    };
    if let (Some(lo), Some(hi), Some(period)) =
      (number(&tmin), number(&tmax), number(&numeric))
    {
      crate::request_timed_refresh(0.0);
      let along = (hi - lo) * (elapsed / period).rem_euclid(1.0);
      let along = match step {
        Some(dt) if dt != 0.0 => (along / dt).floor() * dt,
        _ => along,
      };
      return Some(Expr::Real(lo + along));
    }
  }
  Some(tmin)
}
