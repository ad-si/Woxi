//! Astronomical computation functions (MoonPhase, SunPosition, Sunrise, …).
//!
//! All ephemerides are computed from the algorithms in Jean Meeus,
//! "Astronomical Algorithms" (2nd edition): solar coordinates (ch. 25),
//! lunar coordinates (ch. 47, truncated ELP-2000/82), nutation and
//! obliquity (ch. 22), sidereal time (ch. 12), rise/set times (ch. 15),
//! illuminated fraction (ch. 48), lunar phases (ch. 49), and eclipses
//! (ch. 54). Accuracy is on the order of arcseconds for the Sun, ~10″
//! for the Moon, and better than a minute for phase and eclipse times —
//! wolframscript uses full ephemerides, so the last displayed digit can
//! differ.
//!
//! Following Woxi's datetime convention, all date arguments are read as
//! UTC instants and all returned DateObjects carry TimeZone 0 (matching
//! `$TimeZone`), whereas wolframscript localizes to the geo location's
//! time zone.

use super::*;
use crate::functions::datetime_ast::{
  absolute_seconds_to_date, date_to_absolute_seconds, extract_date_components,
  resolve_date_to_list,
};

// ─── Angle helpers ──────────────────────────────────────────────────

const DEG: f64 = std::f64::consts::PI / 180.0;

/// One astronomical unit in kilometres (IAU 2012).
const AU_KM: f64 = 149_597_870.7;

/// Earth's equatorial radius in kilometres (IAU 1976), and the
/// polar/equatorial axis ratio used for the observer's geocentric
/// coordinates (Meeus ch. 11).
const EARTH_RADIUS_KM: f64 = 6378.14;
const EARTH_FLATTENING_RATIO: f64 = 0.99664719;

// Every transcendental below goes through `libm` rather than the `f64`
// methods: the platform libms round the last ULP differently (macOS vs
// glibc vs MSVC), which moved the final digit of an altitude or an
// eclipse time depending on where the tests ran. libm is pure Rust and
// therefore bit-identical everywhere, including wasm32.
fn sin_d(x: f64) -> f64 {
  libm::sin(x * DEG)
}
fn cos_d(x: f64) -> f64 {
  libm::cos(x * DEG)
}
fn tan_d(x: f64) -> f64 {
  libm::tan(x * DEG)
}

/// Reduce an angle in degrees to [0, 360).
fn norm360(x: f64) -> f64 {
  x.rem_euclid(360.0)
}

// ─── Time scales ────────────────────────────────────────────────────

/// JD of the Woxi absolute-time epoch 1900-01-01 00:00 UTC.
const JD_1900: f64 = 2415020.5;

/// Absolute seconds (Woxi's AbsoluteTime, seconds since 1900) → Julian date.
fn abs_seconds_to_jd(abs: f64) -> f64 {
  JD_1900 + abs / 86400.0
}

fn jd_to_abs_seconds(jd: f64) -> f64 {
  (jd - JD_1900) * 86400.0
}

/// Current instant as a Julian date (UTC).
fn now_jd() -> f64 {
  use web_time::{SystemTime, UNIX_EPOCH};
  let unix = SystemTime::now()
    .duration_since(UNIX_EPOCH)
    .map_or(0.0, |d| d.as_secs_f64());
  2440587.5 + unix / 86400.0
}

/// ΔT = TT − UT1 in seconds, from the piecewise polynomial fits of
/// Espenak & Meeus (2006) used by the NASA eclipse pages. `year` is a
/// decimal year.
fn delta_t_seconds(year: f64) -> f64 {
  let y = year;
  if y < -500.0 {
    let u = (y - 1820.0) / 100.0;
    -20.0 + 32.0 * u * u
  } else if y < 500.0 {
    let u = y / 100.0;
    10583.6
      + u
        * (-1014.41
          + u
            * (33.78311
              + u
                * (-5.952053
                  + u * (-0.1798452 + u * (0.022174192 + u * 0.0090316521)))))
  } else if y < 1600.0 {
    let u = (y - 1000.0) / 100.0;
    1574.2
      + u
        * (-556.01
          + u
            * (71.23472
              + u
                * (0.319781
                  + u * (-0.8503463 + u * (-0.005050998 + u * 0.0083572073)))))
  } else if y < 1700.0 {
    let t = y - 1600.0;
    120.0 + t * (-0.9808 + t * (-0.01532 + t / 7129.0))
  } else if y < 1800.0 {
    let t = y - 1700.0;
    8.83 + t * (0.1603 + t * (-0.0059285 + t * (0.00013336 - t / 1174000.0)))
  } else if y < 1860.0 {
    let t = y - 1800.0;
    13.72
      + t
        * (-0.332447
          + t
            * (0.0068612
              + t
                * (0.0041116
                  + t
                    * (-0.00037436
                      + t
                        * (0.0000121272
                          + t * (-0.0000001699 + t * 0.000000000875))))))
  } else if y < 1900.0 {
    let t = y - 1860.0;
    7.62
      + t
        * (0.5737
          + t
            * (-0.251754
              + t * (0.01680668 + t * (-0.0004473624 + t / 233174.0))))
  } else if y < 1920.0 {
    let t = y - 1900.0;
    -2.79 + t * (1.494119 + t * (-0.0598939 + t * (0.0061966 - t * 0.000197)))
  } else if y < 1941.0 {
    let t = y - 1920.0;
    21.20 + t * (0.84493 + t * (-0.076100 + t * 0.0020936))
  } else if y < 1961.0 {
    let t = y - 1950.0;
    29.07 + t * (0.407 + t * (-1.0 / 233.0 + t / 2547.0))
  } else if y < 1986.0 {
    let t = y - 1975.0;
    45.45 + t * (1.067 + t * (-1.0 / 260.0 - t / 718.0))
  } else if y < 2005.0 {
    let t = y - 2000.0;
    63.86
      + t
        * (0.3345
          + t
            * (-0.060374
              + t * (0.0017275 + t * (0.000651814 + t * 0.00002373599))))
  } else if y < 2050.0 {
    let t = y - 2000.0;
    62.92 + t * (0.32217 + t * 0.005589)
  } else if y < 2150.0 {
    let u = (y - 1820.0) / 100.0;
    -20.0 + 32.0 * u * u - 0.5628 * (2150.0 - y)
  } else {
    let u = (y - 1820.0) / 100.0;
    -20.0 + 32.0 * u * u
  }
}

/// Decimal year of a Julian date.
fn jd_to_decimal_year(jd: f64) -> f64 {
  2000.0 + (jd - 2451544.5) / 365.2425
}

/// UTC Julian date → Julian ephemeris date (TT).
fn jd_utc_to_jde(jd: f64) -> f64 {
  jd + delta_t_seconds(jd_to_decimal_year(jd)) / 86400.0
}

/// Julian ephemeris date (TT) → UTC Julian date.
fn jde_to_jd_utc(jde: f64) -> f64 {
  jde - delta_t_seconds(jd_to_decimal_year(jde)) / 86400.0
}

// ─── Nutation and obliquity (Meeus ch. 22) ──────────────────────────

/// Nutation in longitude and obliquity (degrees), main terms (~0.5″).
fn nutation(t: f64) -> (f64, f64) {
  // Longitude of the ascending node of the Moon's mean orbit
  let omega = 125.04452 - 1934.136261 * t + 0.0020708 * t * t;
  // Mean longitudes of Sun and Moon
  let l_sun = 280.4665 + 36000.7698 * t;
  let l_moon = 218.3165 + 481267.8813 * t;
  let dpsi = (-17.20 * sin_d(omega)
    - 1.32 * sin_d(2.0 * l_sun)
    - 0.23 * sin_d(2.0 * l_moon)
    + 0.21 * sin_d(2.0 * omega))
    / 3600.0;
  let deps = (9.20 * cos_d(omega)
    + 0.57 * cos_d(2.0 * l_sun)
    + 0.10 * cos_d(2.0 * l_moon)
    - 0.09 * cos_d(2.0 * omega))
    / 3600.0;
  (dpsi, deps)
}

/// Mean obliquity of the ecliptic in degrees (Meeus 22.2).
fn mean_obliquity(t: f64) -> f64 {
  23.0 + 26.0 / 60.0 + 21.448 / 3600.0
    - (46.8150 * t + 0.00059 * t * t - 0.001813 * t * t * t) / 3600.0
}

// ─── Solar coordinates (Meeus ch. 25) ───────────────────────────────

/// Geometric mean and apparent solar longitude plus distance.
/// Returns (apparent λ in degrees, true geometric λ, distance in AU)
/// for a Julian ephemeris date.
fn sun_coordinates(jde: f64) -> (f64, f64, f64) {
  let t = (jde - 2451545.0) / 36525.0;
  let l0 = 280.46646 + 36000.76983 * t + 0.0003032 * t * t;
  let m = 357.52911 + 35999.05029 * t - 0.0001537 * t * t;
  let e = 0.016708634 - 0.000042037 * t - 0.0000001267 * t * t;
  let c = (1.914602 - 0.004817 * t - 0.000014 * t * t) * sin_d(m)
    + (0.019993 - 0.000101 * t) * sin_d(2.0 * m)
    + 0.000289 * sin_d(3.0 * m);
  let true_lon = l0 + c;
  let nu = m + c;
  let r = 1.000001018 * (1.0 - e * e) / (1.0 + e * cos_d(nu));
  let omega = 125.04 - 1934.136 * t;
  let apparent = true_lon - 0.00569 - 0.00478 * sin_d(omega);
  (norm360(apparent), norm360(true_lon), r)
}

/// Apparent right ascension and declination of the Sun in degrees.
fn sun_ra_dec(jde: f64) -> (f64, f64) {
  let t = (jde - 2451545.0) / 36525.0;
  let (lambda, _, _) = sun_coordinates(jde);
  let (_, deps) = nutation(t);
  // Apparent positions use the true obliquity; the 0.00256 cos Ω term of
  // Meeus 25.8 is folded into deps well enough at this accuracy.
  let eps = mean_obliquity(t) + deps;
  let ra =
    norm360(libm::atan2(cos_d(eps) * sin_d(lambda), cos_d(lambda)) / DEG);
  let dec = libm::asin(sin_d(eps) * sin_d(lambda)) / DEG;
  (ra, dec)
}

// ─── Lunar coordinates (Meeus ch. 47) ───────────────────────────────

/// Periodic terms for the Moon's longitude (Σl, 1e-6 deg) and distance
/// (Σr, 1e-3 km): multiples of (D, M, M′, F) with both coefficients.
#[rustfmt::skip]
const MOON_LR: [(i8, i8, i8, i8, i64, i64); 60] = [
  (0, 0, 1, 0, 6288774, -20905355),
  (2, 0, -1, 0, 1274027, -3699111),
  (2, 0, 0, 0, 658314, -2955968),
  (0, 0, 2, 0, 213618, -569925),
  (0, 1, 0, 0, -185116, 48888),
  (0, 0, 0, 2, -114332, -3149),
  (2, 0, -2, 0, 58793, 246158),
  (2, -1, -1, 0, 57066, -152138),
  (2, 0, 1, 0, 53322, -170733),
  (2, -1, 0, 0, 45758, -204586),
  (0, 1, -1, 0, -40923, -129620),
  (1, 0, 0, 0, -34720, 108743),
  (0, 1, 1, 0, -30383, 104755),
  (2, 0, 0, -2, 15327, 10321),
  (0, 0, 1, 2, -12528, 0),
  (0, 0, 1, -2, 10980, 79661),
  (4, 0, -1, 0, 10675, -34782),
  (0, 0, 3, 0, 10034, -23210),
  (4, 0, -2, 0, 8548, -21636),
  (2, 1, -1, 0, -7888, 24208),
  (2, 1, 0, 0, -6766, 30824),
  (1, 0, -1, 0, -5163, -8379),
  (1, 1, 0, 0, 4987, -16675),
  (2, -1, 1, 0, 4036, -12831),
  (2, 0, 2, 0, 3994, -10445),
  (4, 0, 0, 0, 3861, -11650),
  (2, 0, -3, 0, 3665, 14403),
  (0, 1, -2, 0, -2689, -7003),
  (2, 0, -1, 2, -2602, 0),
  (2, -1, -2, 0, 2390, 10056),
  (1, 0, 1, 0, -2348, 6322),
  (2, -2, 0, 0, 2236, -9884),
  (0, 1, 2, 0, -2120, 5751),
  (0, 2, 0, 0, -2069, 0),
  (2, -2, -1, 0, 2048, -4950),
  (2, 0, 1, -2, -1773, 4130),
  (2, 0, 0, 2, -1595, 0),
  (4, -1, -1, 0, 1215, -3958),
  (0, 0, 2, 2, -1110, 0),
  (3, 0, -1, 0, -892, 3258),
  (2, 1, 1, 0, -810, 2616),
  (4, -1, -2, 0, 759, -1897),
  (0, 2, -1, 0, -713, -2117),
  (2, 2, -1, 0, -700, 2354),
  (2, 1, -2, 0, 691, 0),
  (2, -1, 0, -2, 596, 0),
  (4, 0, 1, 0, 549, -1423),
  (0, 0, 4, 0, 537, -1117),
  (4, -1, 0, 0, 520, -1571),
  (1, 0, -2, 0, -487, -1739),
  (2, 1, 0, -2, -399, 0),
  (0, 0, 2, -2, -381, -4421),
  (1, 1, 1, 0, 351, 0),
  (3, 0, -2, 0, -340, 0),
  (4, 0, -3, 0, 330, 0),
  (2, -1, 2, 0, 327, 0),
  (0, 2, 1, 0, -323, 1165),
  (1, 1, -1, 0, 299, 0),
  (2, 0, 3, 0, 294, 0),
  (2, 0, -1, -2, 0, 8752),
];

/// Periodic terms for the Moon's latitude (Σb, 1e-6 deg).
#[rustfmt::skip]
const MOON_B: [(i8, i8, i8, i8, i64); 60] = [
  (0, 0, 0, 1, 5128122),
  (0, 0, 1, 1, 280602),
  (0, 0, 1, -1, 277693),
  (2, 0, 0, -1, 173237),
  (2, 0, -1, 1, 55413),
  (2, 0, -1, -1, 46271),
  (2, 0, 0, 1, 32573),
  (0, 0, 2, 1, 17198),
  (2, 0, 1, -1, 9266),
  (0, 0, 2, -1, 8822),
  (2, -1, 0, -1, 8216),
  (2, 0, -2, -1, 4324),
  (2, 0, 1, 1, 4200),
  (2, 1, 0, -1, -3359),
  (2, -1, -1, 1, 2463),
  (2, -1, 0, 1, 2211),
  (2, -1, -1, -1, 2065),
  (0, 1, -1, -1, -1870),
  (4, 0, -1, -1, 1828),
  (0, 1, 0, 1, -1794),
  (0, 0, 0, 3, -1749),
  (0, 1, -1, 1, -1565),
  (1, 0, 0, 1, -1491),
  (0, 1, 1, 1, -1475),
  (0, 1, 1, -1, -1410),
  (0, 1, 0, -1, -1344),
  (1, 0, 0, -1, -1335),
  (0, 0, 3, 1, 1107),
  (4, 0, 0, -1, 1021),
  (4, 0, -1, 1, 833),
  (0, 0, 1, -3, 777),
  (4, 0, -2, 1, 671),
  (2, 0, 0, -3, 607),
  (2, 0, 2, -1, 596),
  (2, -1, 1, -1, 491),
  (2, 0, -2, 1, -451),
  (0, 0, 3, -1, 439),
  (2, 0, 2, 1, 422),
  (2, 0, -3, -1, 421),
  (2, 1, -1, 1, -366),
  (2, 1, 0, 1, -351),
  (4, 0, 0, 1, 331),
  (2, -1, 1, 1, 315),
  (2, -2, 0, -1, 302),
  (0, 0, 1, 3, -283),
  (2, 1, 1, -1, -229),
  (1, 1, 0, -1, 223),
  (1, 1, 0, 1, 223),
  (0, 1, -2, -1, -220),
  (2, 1, -1, -1, -220),
  (1, 0, 1, 1, -185),
  (2, -1, -2, -1, 181),
  (0, 1, 2, 1, -177),
  (4, 0, -2, -1, 176),
  (4, -1, -1, -1, 166),
  (1, 0, 1, -1, -164),
  (4, 0, 1, -1, 132),
  (1, 0, -1, -1, -119),
  (4, -1, 0, -1, 115),
  (2, -2, 0, 1, 107),
];

/// Geocentric ecliptic longitude, latitude (degrees, apparent — nutation
/// included in the longitude) and distance (km) of the Moon.
fn moon_coordinates(jde: f64) -> (f64, f64, f64) {
  let t = (jde - 2451545.0) / 36525.0;
  let t2 = t * t;
  let t3 = t2 * t;
  let t4 = t3 * t;

  // Mean longitude, elongation, anomalies, argument of latitude
  let lp = norm360(
    218.3164477 + 481267.88123421 * t - 0.0015786 * t2 + t3 / 538841.0
      - t4 / 65194000.0,
  );
  let d = norm360(
    297.8501921 + 445267.1114034 * t - 0.0018819 * t2 + t3 / 545868.0
      - t4 / 113065000.0,
  );
  let m =
    norm360(357.5291092 + 35999.0502909 * t - 0.0001536 * t2 + t3 / 24490000.0);
  let mp = norm360(
    134.9633964 + 477198.8675055 * t + 0.0087414 * t2 + t3 / 69699.0
      - t4 / 14712000.0,
  );
  let f = norm360(
    93.2720950 + 483202.0175233 * t - 0.0036539 * t2 - t3 / 3526000.0
      + t4 / 863310000.0,
  );

  let a1 = norm360(119.75 + 131.849 * t);
  let a2 = norm360(53.09 + 479264.290 * t);
  let a3 = norm360(313.45 + 481266.484 * t);
  let e = 1.0 - 0.002516 * t - 0.0000074 * t2;

  let mut sum_l = 0.0;
  let mut sum_r = 0.0;
  for &(cd, cm, cmp, cf, sl, sr) in &MOON_LR {
    let arg = cd as f64 * d + cm as f64 * m + cmp as f64 * mp + cf as f64 * f;
    let e_factor = match cm.abs() {
      1 => e,
      2 => e * e,
      _ => 1.0,
    };
    sum_l += sl as f64 * e_factor * sin_d(arg);
    sum_r += sr as f64 * e_factor * cos_d(arg);
  }
  sum_l += 3958.0 * sin_d(a1) + 1962.0 * sin_d(lp - f) + 318.0 * sin_d(a2);

  let mut sum_b = 0.0;
  for &(cd, cm, cmp, cf, sb) in &MOON_B {
    let arg = cd as f64 * d + cm as f64 * m + cmp as f64 * mp + cf as f64 * f;
    let e_factor = match cm.abs() {
      1 => e,
      2 => e * e,
      _ => 1.0,
    };
    sum_b += sb as f64 * e_factor * sin_d(arg);
  }
  sum_b += -2235.0 * sin_d(lp)
    + 382.0 * sin_d(a3)
    + 175.0 * sin_d(a1 - f)
    + 175.0 * sin_d(a1 + f)
    + 127.0 * sin_d(lp - mp)
    - 115.0 * sin_d(lp + mp);

  let (dpsi, _) = nutation(t);
  let lambda = norm360(lp + sum_l / 1_000_000.0 + dpsi);
  let beta = sum_b / 1_000_000.0;
  let delta = 385000.56 + sum_r / 1000.0;
  (lambda, beta, delta)
}

/// Apparent right ascension and declination of the Moon in degrees.
fn moon_ra_dec(jde: f64) -> (f64, f64) {
  let t = (jde - 2451545.0) / 36525.0;
  let (lambda, beta, _) = moon_coordinates(jde);
  let (_, deps) = nutation(t);
  let eps = mean_obliquity(t) + deps;
  ecliptic_to_equatorial(lambda, beta, eps)
}

/// Apparent (α, δ) in degrees plus the geocentric distance in km — the
/// extra datum the topocentric correction needs.
fn moon_ra_dec_dist(jde: f64) -> (f64, f64, f64) {
  let (ra, dec) = moon_ra_dec(jde);
  let (_, _, delta) = moon_coordinates(jde);
  (ra, dec, delta)
}

/// Same for the Sun, whose distance comes back in astronomical units.
fn sun_ra_dec_dist(jde: f64) -> (f64, f64, f64) {
  let (ra, dec) = sun_ra_dec(jde);
  let (_, _, r_au) = sun_coordinates(jde);
  (ra, dec, r_au * AU_KM)
}

/// Ecliptic (λ, β) → equatorial (α, δ), all in degrees.
fn ecliptic_to_equatorial(lambda: f64, beta: f64, eps: f64) -> (f64, f64) {
  let ra = libm::atan2(
    sin_d(lambda) * cos_d(eps) - tan_d(beta) * sin_d(eps),
    cos_d(lambda),
  ) / DEG;
  let dec = libm::asin(
    sin_d(beta) * cos_d(eps) + cos_d(beta) * sin_d(eps) * sin_d(lambda),
  ) / DEG;
  (norm360(ra), dec)
}

// ─── Sidereal time and horizontal coordinates ───────────────────────

/// Mean sidereal time at Greenwich in degrees (Meeus 12.4).
fn gmst_deg(jd_ut: f64) -> f64 {
  let t = (jd_ut - 2451545.0) / 36525.0;
  norm360(
    280.46061837 + 360.98564736629 * (jd_ut - 2451545.0) + 0.000387933 * t * t
      - t * t * t / 38710000.0,
  )
}

/// Apparent sidereal time at Greenwich in degrees (mean + equation of
/// the equinoxes).
fn apparent_gst_deg(jd_ut: f64) -> f64 {
  let t = (jd_ut - 2451545.0) / 36525.0;
  let (dpsi, deps) = nutation(t);
  let eps = mean_obliquity(t) + deps;
  norm360(gmst_deg(jd_ut) + dpsi * cos_d(eps))
}

/// Atmospheric refraction in degrees to add to a true altitude to get
/// the apparent one (Meeus 16.4, standard 1010 mbar / 10 °C air). The
/// formula only means anything for a body at or above the horizon.
fn refraction_deg(true_altitude: f64) -> f64 {
  if true_altitude < -1.0 {
    return 0.0;
  }
  let arcminutes = 1.02 / tan_d(true_altitude + 10.3 / (true_altitude + 5.11));
  arcminutes / 60.0
}

/// Geocentric (α, δ) → topocentric, as seen from sea level at
/// (lat, lon) at UTC Julian date `jd_ut` (Meeus 40.6). `distance_km` is
/// the body's geocentric distance; the shift is about a degree for the
/// Moon and nine arcseconds for the Sun.
fn topocentric_ra_dec(
  ra: f64,
  dec: f64,
  distance_km: f64,
  lat: f64,
  lon: f64,
  jd_ut: f64,
) -> (f64, f64) {
  let u = libm::atan(EARTH_FLATTENING_RATIO * tan_d(lat)) / DEG;
  let rho_sin_phi = EARTH_FLATTENING_RATIO * sin_d(u);
  let rho_cos_phi = cos_d(u);
  let sin_pi = EARTH_RADIUS_KM / distance_km;
  let h = apparent_gst_deg(jd_ut) + lon - ra; // local hour angle
  let denom = cos_d(dec) - rho_cos_phi * sin_pi * cos_d(h);
  let delta_ra = libm::atan2(-rho_cos_phi * sin_pi * sin_d(h), denom) / DEG;
  let dec_topo =
    libm::atan2((sin_d(dec) - rho_sin_phi * sin_pi) * cos_d(delta_ra), denom)
      / DEG;
  (norm360(ra + delta_ra), dec_topo)
}

/// Equatorial (α, δ) → horizontal (azimuth from North through East,
/// altitude), all in degrees, for an observer at (lat, lon) — east
/// longitudes positive — at UTC Julian date `jd_ut`.
fn equatorial_to_horizontal(
  ra: f64,
  dec: f64,
  lat: f64,
  lon: f64,
  jd_ut: f64,
) -> (f64, f64) {
  let lst = apparent_gst_deg(jd_ut) + lon;
  let h = lst - ra; // local hour angle
  let alt =
    libm::asin(sin_d(lat) * sin_d(dec) + cos_d(lat) * cos_d(dec) * cos_d(h))
      / DEG;
  // Meeus measures azimuth from South; add 180° for the from-North
  // convention used by SunPosition.
  let az_south =
    libm::atan2(sin_d(h), cos_d(h) * sin_d(lat) - tan_d(dec) * cos_d(lat))
      / DEG;
  (norm360(az_south + 180.0), alt)
}

// ─── Lunar phases (Meeus ch. 49) ────────────────────────────────────

/// Phase selector: 0 = new, 1 = first quarter, 2 = full, 3 = last quarter.
#[derive(Clone, Copy, PartialEq)]
pub enum Phase {
  New = 0,
  FirstQuarter = 1,
  Full = 2,
  LastQuarter = 3,
}

/// JDE (TT) of the lunar phase at series index k (k integer for new
/// moons; the phase adds its quarter offset internally).
fn phase_jde(k_int: f64, phase: Phase) -> f64 {
  let k = k_int + (phase as i64 as f64) * 0.25;
  let t = k / 1236.85;
  let t2 = t * t;
  let t3 = t2 * t;
  let t4 = t3 * t;

  let mut jde = 2451550.09766 + 29.530588861 * k + 0.00015437 * t2
    - 0.000000150 * t3
    + 0.00000000073 * t4;

  let e = 1.0 - 0.002516 * t - 0.0000074 * t2;
  let m = norm360(2.5534 + 29.10535670 * k - 0.0000014 * t2 - 0.00000011 * t3);
  let mp = norm360(
    201.5643 + 385.81693528 * k + 0.0107582 * t2 + 0.00001238 * t3
      - 0.000000058 * t4,
  );
  let f = norm360(
    160.7108 + 390.67050284 * k - 0.0016118 * t2 - 0.00000227 * t3
      + 0.000000011 * t4,
  );
  let om =
    norm360(124.7746 - 1.56375588 * k + 0.0020672 * t2 + 0.00000215 * t3);

  match phase {
    Phase::New => {
      jde += -0.40720 * sin_d(mp)
        + 0.17241 * e * sin_d(m)
        + 0.01608 * sin_d(2.0 * mp)
        + 0.01039 * sin_d(2.0 * f)
        + 0.00739 * e * sin_d(mp - m)
        - 0.00514 * e * sin_d(mp + m)
        + 0.00208 * e * e * sin_d(2.0 * m)
        - 0.00111 * sin_d(mp - 2.0 * f)
        - 0.00057 * sin_d(mp + 2.0 * f)
        + 0.00056 * e * sin_d(2.0 * mp + m)
        - 0.00042 * sin_d(3.0 * mp)
        + 0.00042 * e * sin_d(m + 2.0 * f)
        + 0.00038 * e * sin_d(m - 2.0 * f)
        - 0.00024 * e * sin_d(2.0 * mp - m)
        - 0.00017 * sin_d(om)
        - 0.00007 * sin_d(mp + 2.0 * m)
        + 0.00004 * sin_d(2.0 * mp - 2.0 * f)
        + 0.00004 * sin_d(3.0 * m)
        + 0.00003 * sin_d(mp + m - 2.0 * f)
        + 0.00003 * sin_d(2.0 * mp + 2.0 * f)
        - 0.00003 * sin_d(mp + m + 2.0 * f)
        + 0.00003 * sin_d(mp - m + 2.0 * f)
        - 0.00002 * sin_d(mp - m - 2.0 * f)
        - 0.00002 * sin_d(3.0 * mp + m)
        + 0.00002 * sin_d(4.0 * mp);
    }
    Phase::Full => {
      jde += -0.40614 * sin_d(mp)
        + 0.17302 * e * sin_d(m)
        + 0.01614 * sin_d(2.0 * mp)
        + 0.01043 * sin_d(2.0 * f)
        + 0.00734 * e * sin_d(mp - m)
        - 0.00514 * e * sin_d(mp + m)
        + 0.00209 * e * e * sin_d(2.0 * m)
        - 0.00111 * sin_d(mp - 2.0 * f)
        - 0.00057 * sin_d(mp + 2.0 * f)
        + 0.00056 * e * sin_d(2.0 * mp + m)
        - 0.00042 * sin_d(3.0 * mp)
        + 0.00042 * e * sin_d(m + 2.0 * f)
        + 0.00038 * e * sin_d(m - 2.0 * f)
        - 0.00024 * e * sin_d(2.0 * mp - m)
        - 0.00017 * sin_d(om)
        - 0.00007 * sin_d(mp + 2.0 * m)
        + 0.00004 * sin_d(2.0 * mp - 2.0 * f)
        + 0.00004 * sin_d(3.0 * m)
        + 0.00003 * sin_d(mp + m - 2.0 * f)
        + 0.00003 * sin_d(2.0 * mp + 2.0 * f)
        - 0.00003 * sin_d(mp + m + 2.0 * f)
        + 0.00003 * sin_d(mp - m + 2.0 * f)
        - 0.00002 * sin_d(mp - m - 2.0 * f)
        - 0.00002 * sin_d(3.0 * mp + m)
        + 0.00002 * sin_d(4.0 * mp);
    }
    Phase::FirstQuarter | Phase::LastQuarter => {
      jde += -0.62801 * sin_d(mp) + 0.17172 * e * sin_d(m)
        - 0.01183 * e * sin_d(mp + m)
        + 0.00862 * sin_d(2.0 * mp)
        + 0.00804 * sin_d(2.0 * f)
        + 0.00454 * e * sin_d(mp - m)
        + 0.00204 * e * e * sin_d(2.0 * m)
        - 0.00180 * sin_d(mp - 2.0 * f)
        - 0.00070 * sin_d(mp + 2.0 * f)
        - 0.00040 * sin_d(3.0 * mp)
        - 0.00034 * e * sin_d(2.0 * mp - m)
        + 0.00032 * e * sin_d(m + 2.0 * f)
        + 0.00032 * e * sin_d(m - 2.0 * f)
        - 0.00028 * e * e * sin_d(mp + 2.0 * m)
        + 0.00027 * e * sin_d(2.0 * mp + m)
        - 0.00017 * sin_d(om)
        - 0.00005 * sin_d(mp - m - 2.0 * f)
        + 0.00004 * sin_d(2.0 * mp + 2.0 * f)
        - 0.00004 * sin_d(mp + m + 2.0 * f)
        + 0.00004 * sin_d(mp - 2.0 * m)
        + 0.00003 * sin_d(mp + m - 2.0 * f)
        + 0.00003 * sin_d(3.0 * m)
        + 0.00002 * sin_d(2.0 * mp - 2.0 * f)
        + 0.00002 * sin_d(mp - m + 2.0 * f)
        - 0.00002 * sin_d(3.0 * mp + m);
      let w = 0.00306 - 0.00038 * e * cos_d(m) + 0.00026 * cos_d(mp)
        - 0.00002 * cos_d(mp - m)
        + 0.00002 * cos_d(mp + m)
        + 0.00002 * cos_d(2.0 * f);
      jde += if matches!(phase, Phase::FirstQuarter) {
        w
      } else {
        -w
      };
    }
  }

  // Planetary perturbation terms (all phases).
  #[rustfmt::skip]
  let planetary: [(f64, f64, f64); 14] = [
    (0.000325, 299.77, 0.107408),
    (0.000165, 251.88, 0.016321),
    (0.000164, 251.83, 26.651886),
    (0.000126, 349.42, 36.412478),
    (0.000110, 84.66, 18.206239),
    (0.000062, 141.74, 53.303771),
    (0.000060, 207.14, 2.453732),
    (0.000056, 154.84, 7.306860),
    (0.000047, 34.52, 27.261239),
    (0.000042, 207.19, 0.121824),
    (0.000040, 291.34, 1.844379),
    (0.000037, 161.72, 24.198154),
    (0.000035, 239.56, 25.513099),
    (0.000023, 331.55, 3.592518),
  ];
  // The first term's argument includes the T² correction (A1 of ch. 49).
  jde +=
    planetary[0].0 * sin_d(planetary[0].1 + planetary[0].2 * k - 0.009173 * t2);
  for &(amp, a, b) in planetary.iter().skip(1) {
    jde += amp * sin_d(a + b * k);
  }
  jde
}

/// UTC Julian date of the first occurrence of `phase` strictly after
/// the UTC Julian date `jd`.
fn next_phase_jd(jd: f64, phase: Phase) -> f64 {
  let year = jd_to_decimal_year(jd);
  let k_guess = ((year - 2000.0) * 12.3685).floor() - 2.0;
  let mut k = k_guess;
  loop {
    let jde = phase_jde(k, phase);
    let jd_event = jde_to_jd_utc(jde);
    if jd_event > jd {
      return jd_event;
    }
    k += 1.0;
  }
}

/// The Julian date (UTC) of the last occurrence of `phase` before `jd`.
fn previous_phase_jd(jd: f64, phase: Phase) -> f64 {
  let year = jd_to_decimal_year(jd);
  let mut k = ((year - 2000.0) * 12.3685).floor() + 2.0;
  loop {
    let jd_event = jde_to_jd_utc(phase_jde(k, phase));
    if jd_event < jd {
      return jd_event;
    }
    k -= 1.0;
  }
}

// ─── Illuminated fraction (Meeus ch. 48) ────────────────────────────

/// Illuminated fraction of the Moon's disk and the signed elongation
/// (moon − sun apparent longitude, degrees in [0, 360)); the elongation
/// determines waxing (< 180) vs waning (> 180).
fn moon_illumination(jde: f64) -> (f64, f64) {
  let (lambda_m, beta_m, delta) = moon_coordinates(jde);
  let (lambda_s, _, r_au) = sun_coordinates(jde);
  let r = r_au * 149597870.7; // km

  // Geocentric elongation (Meeus 48.2)
  let cos_psi = cos_d(beta_m) * cos_d(lambda_m - lambda_s);
  let psi = libm::acos(cos_psi.clamp(-1.0, 1.0));
  // Phase angle (48.3)
  let i = libm::atan2(r * libm::sin(psi), delta - r * libm::cos(psi));
  let frac = f64::midpoint(1.0, libm::cos(i));
  (frac, norm360(lambda_m - lambda_s))
}

// ─── Eclipses (Meeus ch. 54) ────────────────────────────────────────

pub enum SolarEclipseKind {
  Partial,
  Annular,
  Total,
  Hybrid,
}

pub enum LunarEclipseKind {
  Penumbral,
  Partial,
  Total,
}

/// Eclipse test at lunation index k (integer → solar at new moon,
/// half-integer → lunar at full moon). Returns the JDE of greatest
/// eclipse plus gamma and u when an eclipse occurs.
fn eclipse_at_k(k: f64) -> Option<(f64, f64, f64)> {
  let t = k / 1236.85;
  let t2 = t * t;
  let t3 = t2 * t;
  let t4 = t3 * t;

  let f = norm360(
    160.7108 + 390.67050284 * k - 0.0016118 * t2 - 0.00000227 * t3
      + 0.000000011 * t4,
  );
  // No eclipse when the Moon is too far from the node.
  if sin_d(f).abs() > 0.36 {
    return None;
  }

  let e = 1.0 - 0.002516 * t - 0.0000074 * t2;
  let m = norm360(2.5534 + 29.10535670 * k - 0.0000014 * t2 - 0.00000011 * t3);
  let mp = norm360(
    201.5643 + 385.81693528 * k + 0.0107582 * t2 + 0.00001238 * t3
      - 0.000000058 * t4,
  );
  let om =
    norm360(124.7746 - 1.56375588 * k + 0.0020672 * t2 + 0.00000215 * t3);
  let f1 = f - 0.02665 * sin_d(om);
  let a1 = norm360(299.77 + 0.107408 * k - 0.009173 * t2);

  let mut jde = 2451550.09766 + 29.530588861 * k + 0.00015437 * t2
    - 0.000000150 * t3
    + 0.00000000073 * t4;

  let is_solar = k.fract().abs() < 0.25; // integer k → new moon
  jde += if is_solar {
    -0.4075 * sin_d(mp) + 0.1721 * e * sin_d(m)
  } else {
    -0.4065 * sin_d(mp) + 0.1727 * e * sin_d(m)
  };
  jde += 0.0161 * sin_d(2.0 * mp) - 0.0097 * sin_d(2.0 * f1)
    + 0.0073 * e * sin_d(mp - m)
    - 0.0050 * e * sin_d(mp + m)
    - 0.0023 * sin_d(mp - 2.0 * f1)
    + 0.0021 * e * sin_d(2.0 * m)
    + 0.0012 * sin_d(mp + 2.0 * f1)
    + 0.0006 * e * sin_d(2.0 * mp + m)
    - 0.0004 * sin_d(3.0 * mp)
    - 0.0003 * e * sin_d(m + 2.0 * f1)
    + 0.0003 * sin_d(a1)
    - 0.0002 * e * sin_d(m - 2.0 * f1)
    - 0.0002 * e * sin_d(2.0 * mp - m)
    - 0.0002 * sin_d(om);

  let p = 0.2070 * e * sin_d(m) + 0.0024 * e * sin_d(2.0 * m)
    - 0.0392 * sin_d(mp)
    + 0.0116 * sin_d(2.0 * mp)
    - 0.0073 * e * sin_d(mp + m)
    + 0.0067 * e * sin_d(mp - m)
    + 0.0118 * sin_d(2.0 * f1);
  let q = 5.2207 - 0.0048 * e * cos_d(m) + 0.0020 * e * cos_d(2.0 * m)
    - 0.3299 * cos_d(mp)
    - 0.0060 * e * cos_d(mp + m)
    + 0.0041 * e * cos_d(mp - m);
  let w = cos_d(f1).abs();
  let gamma = (p * cos_d(f1) + q * sin_d(f1)) * (1.0 - 0.0048 * w);
  let u = 0.0059 + 0.0046 * e * cos_d(m) - 0.0182 * cos_d(mp)
    + 0.0004 * cos_d(2.0 * mp)
    - 0.0005 * cos_d(m + mp);

  Some((jde, gamma, u))
}

/// Next solar eclipse strictly after the UTC Julian date `jd`:
/// (UTC JD of greatest eclipse, kind).
fn next_solar_eclipse(jd: f64) -> (f64, SolarEclipseKind) {
  let year = jd_to_decimal_year(jd);
  let mut k = ((year - 2000.0) * 12.3685).floor() - 2.0;
  loop {
    if let Some((jde, gamma, u)) = eclipse_at_k(k) {
      let jd_event = jde_to_jd_utc(jde);
      let ag = gamma.abs();
      if jd_event > jd && ag <= 1.5433 + u {
        let kind = if ag < 0.9972 {
          if u < 0.0 {
            SolarEclipseKind::Total
          } else if u > 0.0047 {
            SolarEclipseKind::Annular
          } else {
            let omega = 0.00464 * (1.0 - gamma * gamma).max(0.0).sqrt();
            if u < omega {
              SolarEclipseKind::Hybrid
            } else {
              SolarEclipseKind::Annular
            }
          }
        } else {
          SolarEclipseKind::Partial
        };
        return (jd_event, kind);
      }
    }
    k += 1.0;
  }
}

/// Next lunar eclipse strictly after the UTC Julian date `jd`.
fn next_lunar_eclipse(jd: f64) -> (f64, LunarEclipseKind) {
  let year = jd_to_decimal_year(jd);
  let mut k = ((year - 2000.0) * 12.3685).floor() - 2.0 + 0.5;
  loop {
    if let Some((jde, gamma, u)) = eclipse_at_k(k) {
      let jd_event = jde_to_jd_utc(jde);
      let ag = gamma.abs();
      let mag_umbral = (1.0128 - u - ag) / 0.5450;
      let mag_penumbral = (1.5573 + u - ag) / 0.5450;
      if jd_event > jd && mag_penumbral > 0.0 {
        let kind = if mag_umbral >= 1.0 {
          LunarEclipseKind::Total
        } else if mag_umbral > 0.0 {
          LunarEclipseKind::Partial
        } else {
          LunarEclipseKind::Penumbral
        };
        return (jd_event, kind);
      }
    }
    k += 1.0;
  }
}

// ─── Rise and set (Meeus ch. 15) ────────────────────────────────────

/// Standard altitude of the Sun's center at rise/set: refraction plus
/// semidiameter (−50′).
const SUN_RISE_SET_ALTITUDE: f64 = -0.8333;

/// UTC Julian dates of sunrise and sunset (and transit) for the UTC
/// calendar day containing `jd_day` (any instant of that day). Returns
/// None for polar day/night (the Sun never crosses the horizon).
fn sun_rise_set(jd_day: f64, lat: f64, lon: f64) -> Option<(f64, f64)> {
  // Midnight UT of the target day
  let jd0 = (jd_day - 0.5).floor() + 0.5;
  let theta0 = apparent_gst_deg(jd0);

  // Solar coordinates at midnight of day-1, day, day+1 for interpolation
  let coords = |offset: f64| sun_ra_dec(jd_utc_to_jde(jd0 + offset));
  let (ra_m, dec_m) = coords(-1.0);
  let (ra_0, dec_0) = coords(0.0);
  let (ra_p, dec_p) = coords(1.0);

  let h0 = SUN_RISE_SET_ALTITUDE;
  let cos_h =
    (sin_d(h0) - sin_d(lat) * sin_d(dec_0)) / (cos_d(lat) * cos_d(dec_0));
  if !(-1.0..=1.0).contains(&cos_h) {
    return None;
  }
  let big_h0 = libm::acos(cos_h) / DEG;

  // Meeus uses west longitudes positive; ours are east-positive.
  let mut m0 = (ra_0 - lon - theta0) / 360.0;
  m0 -= m0.floor(); // transit fraction of day in [0,1)
  let mut m1 = m0 - big_h0 / 360.0; // rise
  let mut m2 = m0 + big_h0 / 360.0; // set

  // Interpolate α and δ at fraction m of the day (unwrap RA around 360°).
  let interp = |y1: f64, y2: f64, y3: f64, n: f64| {
    let a = y2 - y1;
    let b = y3 - y2;
    let c = b - a;
    y2 + n / 2.0 * (a + b + n * c)
  };
  let unwrap = |prev: f64, x: f64| {
    let mut x = x;
    while x - prev > 180.0 {
      x -= 360.0;
    }
    while x - prev < -180.0 {
      x += 360.0;
    }
    x
  };
  let ra_0u = unwrap(ra_m, ra_0);
  let ra_pu = unwrap(ra_0u, ra_p);

  for m in [&mut m1, &mut m2] {
    for _ in 0..2 {
      // The α/δ samples are taken at 0h UT of each day (ΔT is already
      // applied inside jd_utc_to_jde), so the interpolation factor is
      // the UT day fraction itself.
      let n = *m;
      let theta = norm360(theta0 + 360.985647 * *m);
      let ra = interp(ra_m, ra_0u, ra_pu, n);
      let dec = interp(dec_m, dec_0, dec_p, n);
      let h = norm360(theta + lon - ra); // local hour angle
      let h_signed = if h > 180.0 { h - 360.0 } else { h };
      let alt = libm::asin(
        sin_d(lat) * sin_d(dec) + cos_d(lat) * cos_d(dec) * cos_d(h_signed),
      ) / DEG;
      let dm = (alt - h0) / (360.0 * cos_d(dec) * cos_d(lat) * sin_d(h_signed));
      *m += dm;
    }
  }

  Some((jd0 + m1, jd0 + m2))
}

// ─── Argument parsing ───────────────────────────────────────────────

fn expr_to_f64(e: &Expr) -> Option<f64> {
  match e {
    Expr::Integer(n) => Some(*n as f64),
    Expr::Real(v) => Some(*v),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(p), Expr::Integer(q)) if *q != 0 => {
          Some(*p as f64 / *q as f64)
        }
        _ => None,
      }
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => expr_to_f64(operand).map(|v| -v),
    _ => None,
  }
}

/// A location argument: `GeoPosition[{lat, lon(, h)}]` or a bare
/// `{lat, lon}` pair. Returns (lat, lon) in degrees, east positive.
fn parse_location(expr: &Expr) -> Option<(f64, f64)> {
  let coords = match expr {
    Expr::FunctionCall { name, args }
      if name == "GeoPosition" && args.len() == 1 =>
    {
      &args[0]
    }
    other => other,
  };
  if let Expr::List(items) = coords
    && (items.len() == 2 || items.len() == 3)
  {
    let lat = expr_to_f64(&items[0])?;
    let lon = expr_to_f64(&items[1])?;
    if (-90.0..=90.0).contains(&lat) && (-360.0..=360.0).contains(&lon) {
      return Some((lat, lon));
    }
  }
  None
}

/// Whether an argument looks like a location (GeoPosition wrapper or a
/// numeric pair in latitude range). Two-element numeric lists are read
/// as {lat, lon}; longer lists as date lists.
fn is_location_arg(expr: &Expr) -> bool {
  match expr {
    Expr::FunctionCall { name, .. } if name == "GeoPosition" => true,
    Expr::List(items) if items.len() == 2 => parse_location(expr).is_some(),
    _ => false,
  }
}

/// A date argument (date list, DateObject, date string, or `Now`) →
/// UTC Julian date.
fn parse_date_arg(expr: &Expr) -> Option<f64> {
  if let Expr::Identifier(name) = expr
    && name == "Now"
  {
    return Some(now_jd());
  }
  let list = resolve_date_to_list(expr)?;
  let components = extract_date_components(&list)?;
  let mut c = components;
  while c.len() < 3 {
    c.push(1.0);
  }
  while c.len() < 6 {
    c.push(0.0);
  }
  let abs = date_to_absolute_seconds(
    c[0] as i64,
    c[1] as i64,
    c[2] as i64,
    c[3] as i64,
    c[4] as i64,
    c[5],
  );
  Some(abs_seconds_to_jd(abs - 3600.0 * time_zone_hours(expr)))
}

/// The time zone a `DateObject` carries, in hours from UTC; dates without a
/// numeric one are UTC.
fn time_zone_hours(date: &Expr) -> f64 {
  let Ok(Expr::FunctionCall { name, args }) =
    &crate::evaluator::evaluate_expr_to_expr(date)
  else {
    return 0.0;
  };
  if name != "DateObject" {
    return 0.0;
  }
  let option = args.iter().find_map(|arg| match arg {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(s) if s == "TimeZone") => {
      Some(replacement.as_ref())
    }
    _ => None,
  });
  option
    .or(args.get(3))
    .and_then(crate::functions::math_ast::try_eval_to_f64)
    .unwrap_or(0.0)
}

/// Split leading positional args into (location, date): [loc] → date
/// defaults to now; [loc, date]. Returns None when no explicit location
/// is given (it can't be defaulted) or the args don't fit that shape.
fn parse_location_date(args: &[Expr]) -> Option<((f64, f64), f64)> {
  // The location can never be defaulted: without internet access
  // $GeoLocation is Missing["NotAvailable"], so any call that omits an
  // explicit location stays unevaluated (wolframscript emits Fn::geoloc).
  // Only the date defaults (to now).
  match args {
    [one] if is_location_arg(one) => Some((parse_location(one)?, now_jd())),
    [loc, date] => Some((parse_location(loc)?, parse_date_arg(date)?)),
    _ => None,
  }
}

// ─── Result builders ────────────────────────────────────────────────

/// DateObject[{y, m, d, h, min, s}, "Instant", "Gregorian", 0.] for a
/// UTC Julian date, with Real seconds.
fn date_object_instant(jd: f64) -> Expr {
  let abs = jd_to_abs_seconds(jd);
  let (y, m, d, h, min, s) = absolute_seconds_to_date(abs);
  // Sub-millisecond digits are ephemeris noise; keep the output stable.
  let s = (s * 1000.0).round() / 1000.0;
  call(
    "DateObject",
    vec![
      Expr::List(
        vec![
          Expr::Integer(y as i128),
          Expr::Integer(m as i128),
          Expr::Integer(d as i128),
          Expr::Integer(h as i128),
          Expr::Integer(min as i128),
          Expr::Real(s),
        ]
        .into(),
      ),
      str_expr("Instant"),
      str_expr("Gregorian"),
      Expr::Real(0.0),
    ],
  )
}

fn angle_quantity(deg: f64) -> Expr {
  call(
    "Quantity",
    vec![Expr::Real(deg), str_expr("AngularDegrees")],
  )
}

/// Right ascension is reported in hours, not degrees — the same unit
/// `SiderealTime` uses.
fn right_ascension_quantity(hours: f64) -> Expr {
  call(
    "Quantity",
    vec![Expr::Real(hours), str_expr("HoursOfRightAscension")],
  )
}

// ─── MoonPhase ──────────────────────────────────────────────────────

/// Phase name from the Sun→Moon elongation, using 45°-wide sectors
/// centered on the principal phases.
fn phase_entity_name(elongation: f64) -> &'static str {
  let sector = ((elongation + 22.5) / 45.0).floor() as i64 % 8;
  match sector {
    0 => "New",
    1 => "WaxingCrescent",
    2 => "FirstQuarter",
    3 => "WaxingGibbous",
    4 => "Full",
    5 => "WaningGibbous",
    6 => "LastQuarter",
    _ => "WaningCrescent",
  }
}

/// MoonPhase[] / MoonPhase[date] / MoonPhase[date, property] — the
/// illuminated fraction of the Moon's disk ("Fraction", the default)
/// or the phase name as a MoonPhase entity ("Name").
pub fn moon_phase_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // A lone string is a property only when it names one; otherwise it is
  // read as a date string.
  let is_property = |s: &str| matches!(s, "Fraction" | "Name");
  let (date_args, property): (&[Expr], &str) = match args {
    [] => (&[], "Fraction"),
    [Expr::String(p)] if is_property(p) => (&[], p.as_str()),
    [date] => (std::slice::from_ref(date), "Fraction"),
    [date, Expr::String(p)] => (std::slice::from_ref(date), p.as_str()),
    _ => return Ok(unevaluated("MoonPhase", args)),
  };
  let jd = match date_args {
    [] => now_jd(),
    [date] => match parse_date_arg(date) {
      Some(jd) => jd,
      None => return Ok(unevaluated("MoonPhase", args)),
    },
    _ => unreachable!(),
  };
  let (fraction, elongation) = moon_illumination(jd_utc_to_jde(jd));
  match property {
    "Fraction" => Ok(Expr::Real(fraction)),
    "Name" => Ok(call(
      "Entity",
      vec![
        str_expr("MoonPhase"),
        str_expr(phase_entity_name(elongation)),
      ],
    )),
    _ => Ok(unevaluated("MoonPhase", args)),
  }
}

/// NewMoon[] / NewMoon[date] — the DateObject of the first new moon
/// after the date (default: now).
pub fn new_moon_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  Ok(next_phase_function("NewMoon", Phase::New, args))
}

/// FullMoon[] / FullMoon[date] — the first full moon after the date.
pub fn full_moon_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  Ok(next_phase_function("FullMoon", Phase::Full, args))
}

/// The options of NewMoon, FullMoon and MoonPhaseDate.
struct MoonPhaseOptions {
  /// Search after (1) or before (-1) the date.
  direction: i8,
  /// The zone the resulting DateObject is expressed in, in hours.
  time_zone: f64,
  /// Give only the day of the event.
  day_granularity: bool,
}

impl MoonPhaseOptions {
  fn phase_jd(&self, jd: f64, phase: Phase) -> f64 {
    if self.direction < 0 {
      previous_phase_jd(jd, phase)
    } else {
      next_phase_jd(jd, phase)
    }
  }

  fn date_object(&self, jd: f64) -> Expr {
    let instant = date_object_instant(jd + self.time_zone / 24.0);
    let Expr::FunctionCall { args, .. } = &instant else {
      return instant;
    };
    let mut parts = args.to_vec();
    if self.day_granularity
      && let Expr::List(components) = &parts[0]
    {
      parts[0] = Expr::List(components[..3].to_vec().into());
      parts[1] = str_expr("Day");
    }
    parts[3] = Expr::Real(self.time_zone);
    call("DateObject", parts)
  }
}

/// Split trailing `TimeDirection`, `TimeZone`, `DateGranularity` and `Method`
/// options off the positional arguments. `None` for any other option or an
/// unsupported value.
fn split_moon_phase_options(
  args: &[Expr],
) -> Option<(Vec<Expr>, MoonPhaseOptions)> {
  let mut options = MoonPhaseOptions {
    direction: 1,
    time_zone: 0.0,
    day_granularity: false,
  };
  let mut positional = Vec::new();
  for arg in args {
    let Some((Expr::Identifier(name), value, _)) =
      crate::functions::expr_form::rule_parts(arg)
    else {
      positional.push(arg.clone());
      continue;
    };
    let value = crate::evaluator::evaluate_expr_to_expr(value).ok()?;
    match (name.as_str(), &value) {
      ("TimeDirection", Expr::Integer(d)) if *d == 1 || *d == -1 => {
        options.direction = *d as i8;
      }
      ("TimeZone", zone) => {
        options.time_zone = crate::functions::math_ast::try_eval_to_f64(zone)?;
      }
      ("DateGranularity", Expr::String(g)) if g == "Day" || g == "Instant" => {
        options.day_granularity = g == "Day";
      }
      // The phases are computed from the ecliptic longitudes of the Sun and
      // the Moon.
      ("Method", Expr::String(m)) if m == "EclipticLongitude" => {}
      _ => return None,
    }
  }
  Some((positional, options))
}

fn next_phase_function(name: &str, phase: Phase, all_args: &[Expr]) -> Expr {
  let Some((args, options)) = split_moon_phase_options(all_args) else {
    return unevaluated(name, all_args);
  };
  let jd = match args.as_slice() {
    [] => now_jd(),
    [date] => match parse_date_arg(date) {
      Some(jd) => jd,
      None => {
        return crate::functions::datetime_ast::date_spec_error(
          name,
          all_args,
          std::slice::from_ref(date),
        )
        .unwrap_or_else(|| unevaluated(name, all_args));
      }
    },
    _ => return unevaluated(name, all_args),
  };
  options.date_object(options.phase_jd(jd, phase))
}

/// MoonPhaseDate[] / MoonPhaseDate[date] / MoonPhaseDate[date, phase] —
/// the date of the next principal lunar phase after `date` (default:
/// now); with a phase (string or MoonPhase entity), the next occurrence
/// of that phase.
pub fn moon_phase_date_ast(
  all_args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let Some((args, options)) = split_moon_phase_options(all_args) else {
    return Ok(unevaluated("MoonPhaseDate", all_args));
  };
  let args = args.as_slice();
  let (date_arg, phase_arg) = match args {
    [] => (None, None),
    // A lone argument is always read as a phase spec (as in Wolfram): a
    // date-only call has no phase to look for and stays unevaluated.
    [one] if phase_from_expr(one).is_some() => (None, Some(one)),
    [_] => return Ok(unevaluated("MoonPhaseDate", all_args)),
    [date, phase] => (Some(date), Some(phase)),
    _ => return Ok(unevaluated("MoonPhaseDate", all_args)),
  };
  let jd = match date_arg {
    None => now_jd(),
    Some(date) => match parse_date_arg(date) {
      Some(jd) => jd,
      None => return Ok(unevaluated("MoonPhaseDate", all_args)),
    },
  };
  let result = match phase_arg {
    None => {
      // Next principal phase of any kind
      [
        Phase::New,
        Phase::FirstQuarter,
        Phase::Full,
        Phase::LastQuarter,
      ]
      .into_iter()
      .map(|p| options.phase_jd(jd, p))
      .fold(None, |best: Option<f64>, t| match best {
        Some(b) if (t - jd).abs() >= (b - jd).abs() => Some(b),
        _ => Some(t),
      })
      .unwrap_or(jd)
    }
    Some(p) => match phase_from_expr(p) {
      Some(phase) => options.phase_jd(jd, phase),
      None => return Ok(unevaluated("MoonPhaseDate", all_args)),
    },
  };
  Ok(options.date_object(result))
}

/// A phase spec: "New"/"NewMoon", "FirstQuarter", "Full"/"FullMoon",
/// "LastQuarter"/"ThirdQuarter", possibly wrapped in
/// Entity["MoonPhase", …].
fn phase_from_expr(expr: &Expr) -> Option<Phase> {
  let name = match expr {
    Expr::String(s) => s.as_str(),
    Expr::FunctionCall { name, args }
      if name == "Entity" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::String(ty), Expr::String(n)) if ty == "MoonPhase" => n.as_str(),
        _ => return None,
      }
    }
    _ => return None,
  };
  match name {
    "New" | "NewMoon" => Some(Phase::New),
    "FirstQuarter" | "FirstQuarterMoon" => Some(Phase::FirstQuarter),
    "Full" | "FullMoon" => Some(Phase::Full),
    "LastQuarter" | "ThirdQuarter" | "LastQuarterMoon" => {
      Some(Phase::LastQuarter)
    }
    _ => None,
  }
}

// ─── SunPosition / MoonPosition ─────────────────────────────────────

/// The CelestialSystem option value from trailing Rule args, plus the
/// positional args with options stripped. Only "Horizon" (default) and
/// "Equatorial" are supported.
fn split_celestial_options(args: &[Expr]) -> (Vec<Expr>, String) {
  let mut positional = Vec::new();
  let mut system = "Horizon".to_string();
  for arg in args {
    if let Expr::Rule {
      pattern,
      replacement,
    } = arg
      && matches!(&**pattern, Expr::Identifier(n) if n == "CelestialSystem")
    {
      if let Expr::String(s) = &**replacement {
        system.clone_from(s);
      }
      continue;
    }
    positional.push(arg.clone());
  }
  (positional, system)
}

fn body_position_ast(
  name: &str,
  ra_dec_dist: fn(f64) -> (f64, f64, f64),
  args: &[Expr],
) -> Expr {
  let (positional, system) = split_celestial_options(args);
  let Some(((lat, lon), jd)) = parse_location_date(&positional) else {
    return unevaluated(name, args);
  };
  let (ra_geo, dec_geo, distance) = ra_dec_dist(jd_utc_to_jde(jd));
  // Both systems are reported as seen from the observer, so the Moon's
  // ~1° parallax shows up in its right ascension as well as its altitude.
  let (ra, dec) = topocentric_ra_dec(ra_geo, dec_geo, distance, lat, lon, jd);
  match system.as_str() {
    "Equatorial" => Expr::List(
      vec![right_ascension_quantity(ra / 15.0), angle_quantity(dec)].into(),
    ),
    "Horizon" => {
      let (az, alt) = equatorial_to_horizontal(ra, dec, lat, lon, jd);
      // The altitude is the apparent one: what an observer sees through
      // the atmosphere, lifted above the geometric altitude by refraction.
      Expr::List(
        vec![
          angle_quantity(az),
          angle_quantity(alt + refraction_deg(alt)),
        ]
        .into(),
      )
    }
    _ => unevaluated(name, args),
  }
}

/// SunPosition[loc?, date?] — azimuth/altitude of the Sun (or
/// RA/declination with CelestialSystem -> "Equatorial").
pub fn sun_position_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  Ok(body_position_ast("SunPosition", sun_ra_dec_dist, args))
}

/// MoonPosition[loc?, date?] — azimuth/altitude of the Moon.
pub fn moon_position_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  Ok(body_position_ast("MoonPosition", moon_ra_dec_dist, args))
}

// ─── SiderealTime ───────────────────────────────────────────────────

/// SiderealTime[loc?, date?] — local apparent sidereal time as
/// Quantity[MixedMagnitude[{h, m, s}], MixedUnit[{…OfRightAscension}]].
pub fn sidereal_time_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let Some(((_, lon), jd)) = parse_location_date(args) else {
    return Ok(unevaluated("SiderealTime", args));
  };
  let lst_hours = norm360(apparent_gst_deg(jd) + lon) / 15.0;
  let h = lst_hours.floor();
  let m = ((lst_hours - h) * 60.0).floor();
  let s = ((lst_hours - h) * 60.0 - m) * 60.0;
  // Guard against 60.0000 seconds from rounding at display precision.
  let s = (s * 10000.0).round() / 10000.0;
  let (s, m, h) = if s >= 60.0 {
    (s - 60.0, m + 1.0, h)
  } else {
    (s, m, h)
  };
  let (m, h) = if m >= 60.0 {
    (m - 60.0, h + 1.0)
  } else {
    (m, h)
  };
  let h = if h >= 24.0 { h - 24.0 } else { h };
  Ok(call(
    "Quantity",
    vec![
      call1(
        "MixedMagnitude",
        Expr::List(
          vec![
            Expr::Integer(h as i128),
            Expr::Integer(m as i128),
            Expr::Real(s),
          ]
          .into(),
        ),
      ),
      call1(
        "MixedUnit",
        Expr::List(
          vec![
            str_expr("HoursOfRightAscension"),
            str_expr("MinutesOfRightAscension"),
            str_expr("SecondsOfRightAscension"),
          ]
          .into(),
        ),
      ),
    ],
  ))
}

// ─── Sunrise / Sunset / DaylightQ ───────────────────────────────────

fn sun_event_ast(name: &str, rise: bool, args: &[Expr]) -> Expr {
  let Some(((lat, lon), jd)) = parse_location_date(args) else {
    return unevaluated(name, args);
  };
  let explicit_date =
    matches!(args, [d] if !is_location_arg(d)) || args.len() == 2;

  if explicit_date {
    // The event on the given UTC calendar day
    match sun_rise_set(jd, lat, lon) {
      Some((r, s)) => date_object_instant(if rise { r } else { s }),
      None => call1("Missing", str_expr("NotApplicable")),
    }
  } else {
    // No date given: the next event after now (skipping polar
    // day/night periods, bounded by a full year).
    for day in 0..366 {
      if let Some((r, s)) = sun_rise_set(jd + day as f64, lat, lon) {
        let event = if rise { r } else { s };
        if event > jd {
          return date_object_instant(event);
        }
        // Event already passed today; the loop moves on to the next day.
      }
    }
    call1("Missing", str_expr("NotApplicable"))
  }
}

/// Sunrise[loc?, date?] — with a date, the sunrise of that day; without,
/// the next sunrise, as a UTC instant.
pub fn sunrise_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  Ok(sun_event_ast("Sunrise", true, args))
}

/// Sunset[loc?, date?] — like Sunrise for the evening crossing.
pub fn sunset_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  Ok(sun_event_ast("Sunset", false, args))
}

/// DaylightQ[loc?, date?] — whether the Sun is up (above the standard
/// −50′ rise/set altitude) at the location and time.
pub fn daylight_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let Some(((lat, lon), jd)) = parse_location_date(args) else {
    return Ok(unevaluated("DaylightQ", args));
  };
  let (ra, dec) = sun_ra_dec(jd_utc_to_jde(jd));
  let (_, alt) = equatorial_to_horizontal(ra, dec, lat, lon, jd);
  Ok(bool_expr(alt > SUN_RISE_SET_ALTITUDE))
}

// ─── SolarEclipse / LunarEclipse ────────────────────────────────────

/// Positional args and the "Type"/"MaximumEclipseDate" property for the
/// eclipse functions.
fn eclipse_args(args: &[Expr]) -> Option<(Option<&Expr>, &str)> {
  // A lone string is a property only when it names one; otherwise it is
  // read as a date string.
  let is_property = |s: &str| matches!(s, "Type" | "MaximumEclipseDate");
  match args {
    [] => Some((None, "MaximumEclipseDate")),
    [Expr::String(p)] if is_property(p) => Some((None, p.as_str())),
    [date] => Some((Some(date), "MaximumEclipseDate")),
    [date, Expr::String(p)] => Some((Some(date), p.as_str())),
    _ => None,
  }
}

/// SolarEclipse[date?, property?] — the next solar eclipse after the
/// date (default now): its time of greatest eclipse, or its "Type"
/// ("Partial" | "Annular" | "Total" | "Hybrid").
pub fn solar_eclipse_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let Some((date_arg, property)) = eclipse_args(args) else {
    return Ok(unevaluated("SolarEclipse", args));
  };
  let jd = match date_arg {
    None => now_jd(),
    Some(date) => match parse_date_arg(date) {
      Some(jd) => jd,
      None => return Ok(unevaluated("SolarEclipse", args)),
    },
  };
  let (jd_max, kind) = next_solar_eclipse(jd);
  match property {
    "MaximumEclipseDate" => Ok(date_object_instant(jd_max)),
    "Type" => Ok(eclipse_type_entity(match kind {
      SolarEclipseKind::Partial => "Partial",
      SolarEclipseKind::Annular => "Annular",
      SolarEclipseKind::Total => "Total",
      SolarEclipseKind::Hybrid => "Hybrid",
    })),
    _ => Ok(unevaluated("SolarEclipse", args)),
  }
}

/// The eclipse "Type" property as an `Entity["EclipseType", …]`, matching
/// Wolfram's classification value.
fn eclipse_type_entity(kind: &str) -> Expr {
  call("Entity", vec![str_expr("EclipseType"), str_expr(kind)])
}

/// LunarEclipse[date?, property?] — the next lunar eclipse after the
/// date: its time of greatest eclipse, or its "Type"
/// ("Penumbral" | "Partial" | "Total").
pub fn lunar_eclipse_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let Some((date_arg, property)) = eclipse_args(args) else {
    return Ok(unevaluated("LunarEclipse", args));
  };
  let jd = match date_arg {
    None => now_jd(),
    Some(date) => match parse_date_arg(date) {
      Some(jd) => jd,
      None => return Ok(unevaluated("LunarEclipse", args)),
    },
  };
  let (jd_max, kind) = next_lunar_eclipse(jd);
  match property {
    "MaximumEclipseDate" => Ok(date_object_instant(jd_max)),
    "Type" => Ok(eclipse_type_entity(match kind {
      LunarEclipseKind::Penumbral => "Penumbral",
      LunarEclipseKind::Partial => "Partial",
      LunarEclipseKind::Total => "Total",
    })),
    _ => Ok(unevaluated("LunarEclipse", args)),
  }
}

// ─── AstronomicalData ───────────────────────────────────────────────
//
// Heliocentric planet positions come from E. M. Standish's "Keplerian
// Elements for Approximate Positions of the Major Planets" (JPL/Caltech,
// 1800 AD–2050 AD table): each element is a J2000.0 value plus a rate
// per Julian century, solved through the usual two-body Kepler equation.
// This is a two-body approximation (arcminute-level accuracy) — real
// AstronomicalData draws on JPL's numerically integrated DE ephemerides,
// so positions here diverge from wolframscript's beyond a handful of
// significant digits, same as the Meeus-based Sun/Moon functions above.

/// One planet's mean orbital elements at J2000.0 and their rate of
/// change per Julian century: semi-major axis (AU), eccentricity,
/// inclination, mean longitude, longitude of perihelion, longitude of
/// the ascending node (angles in degrees).
struct PlanetElements {
  name: &'static str,
  a: (f64, f64),
  e: (f64, f64),
  i: (f64, f64),
  l: (f64, f64),
  long_peri: (f64, f64),
  long_node: (f64, f64),
}

const PLANET_ELEMENTS: [PlanetElements; 9] = [
  PlanetElements {
    name: "Mercury",
    a: (0.387_098_93, 0.000_000_66),
    e: (0.205_630_69, 0.000_002_527),
    i: (7.004_986_5, -0.005_951_6),
    l: (252.250_906_0, 149_474.072_215_9),
    long_peri: (77.457_796_1, 0.159_705_2),
    long_node: (48.330_961_1, -0.125_609_3),
  },
  PlanetElements {
    name: "Venus",
    a: (0.723_329_82, 0.000_000_92),
    e: (0.006_771_92, -0.000_047_65),
    i: (3.394_662_0, -0.000_857_1),
    l: (181.979_801_0, 58_519.213_030_0),
    long_peri: (131.602_467_0, 0.004_768_8),
    long_node: (76.679_920_0, -0.278_007_1),
  },
  PlanetElements {
    name: "Earth",
    a: (1.000_001_02, 0.000_001_86),
    e: (0.016_710_22, -0.000_042_04),
    i: (0.0, -0.013_502_9),
    l: (100.464_442_0, 35_999.372_851_0),
    long_peri: (102.937_348_0, 0.322_539_0),
    long_node: (0.0, 0.0),
  },
  PlanetElements {
    name: "Mars",
    a: (1.523_679_35, 0.000_001_47),
    e: (0.093_400_65, 0.000_090_484),
    i: (1.849_726_0, -0.008_147_9),
    l: (355.433_275_0, 19_141.696_402_1),
    long_peri: (336.060_234_0, 0.443_897_0),
    long_node: (49.559_539_0, -0.292_566_9),
  },
  PlanetElements {
    name: "Jupiter",
    a: (5.202_602_9, -0.000_004_88),
    e: (0.048_497_85, 0.000_163_244),
    i: (1.303_270_0, -0.001_965_3),
    l: (34.351_484_0, 3_036.302_776_0),
    long_peri: (14.331_309_0, 0.213_766_0),
    long_node: (100.464_441_0, 0.176_682_1),
  },
  PlanetElements {
    name: "Saturn",
    a: (9.554_909_0, -0.000_552_41),
    e: (0.055_508_62, -0.000_346_818),
    i: (2.488_878_0, 0.002_509_5),
    l: (50.077_471_0, 1_223.509_884_0),
    long_peri: (93.056_787_0, -0.301_919_5),
    long_node: (113.665_524_0, -0.259_302_2),
  },
  PlanetElements {
    name: "Uranus",
    a: (19.218_446_0, -0.000_195_71),
    e: (0.046_294_36, -0.000_026_75),
    i: (0.773_196_0, -0.001_618_5),
    l: (314.055_005_0, 429.864_048_0),
    long_peri: (173.005_159_0, 0.406_320_0),
    long_node: (74.005_947_0, 0.041_112_9),
  },
  PlanetElements {
    name: "Neptune",
    a: (30.110_386_9, -0.000_170_35),
    e: (0.008_997_04, 0.000_006_33),
    i: (1.769_952_0, -0.009_509_1),
    l: (304.348_665_0, 219.884_636_0),
    long_peri: (48.123_691_0, -0.019_824_4),
    long_node: (131.784_057_0, -0.006_177_4),
  },
  PlanetElements {
    name: "Pluto",
    a: (39.481_686_9, -0.000_313_82),
    e: (0.248_807_66, 0.000_051_70),
    i: (17.141_75, 0.000_004_82),
    l: (238.928_803_0, 145.207_729_2),
    long_peri: (224.134_861_0, -0.041_811_9),
    long_node: (110.303_809_0, -0.011_213_5),
  },
];

/// The eccentric anomaly `E` (degrees) solving Kepler's equation
/// `E - e_deg sin E = M` for a mean anomaly `M` (degrees).
fn solve_kepler(m_deg: f64, e: f64) -> f64 {
  let m = ((m_deg + 180.0).rem_euclid(360.0)) - 180.0;
  let e_deg = e.to_degrees();
  let mut ecc = m + e_deg * sin_d(m);
  for _ in 0..20 {
    let delta_m = m - (ecc - e_deg * sin_d(ecc));
    let delta_e = delta_m / (1.0 - e * cos_d(ecc));
    ecc += delta_e;
    if delta_e.abs() < 1e-9 {
      break;
    }
  }
  ecc
}

/// Heliocentric ecliptic (J2000 mean equinox) position of a planet, in
/// metres, at the given TT-ish Julian ephemeris day.
fn planet_heliocentric_position_m(
  planet: &PlanetElements,
  jde: f64,
) -> (f64, f64, f64) {
  let t = (jde - 2_451_545.0) / 36_525.0;
  let a = planet.a.0 + planet.a.1 * t;
  let e = planet.e.0 + planet.e.1 * t;
  let i = planet.i.0 + planet.i.1 * t;
  let l = planet.l.0 + planet.l.1 * t;
  let long_peri = planet.long_peri.0 + planet.long_peri.1 * t;
  let long_node = planet.long_node.0 + planet.long_node.1 * t;

  let m = l - long_peri;
  let ecc = solve_kepler(m, e);

  // Position in the orbital plane.
  let x_orb = a * (cos_d(ecc) - e);
  let y_orb = a * (1.0 - e * e).sqrt() * sin_d(ecc);

  let arg_peri = long_peri - long_node;
  let (sw, cw) = (sin_d(arg_peri), cos_d(arg_peri));
  let (so, co) = (sin_d(long_node), cos_d(long_node));
  let (si, ci) = (sin_d(i), cos_d(i));

  let x = (cw * co - sw * so * ci) * x_orb + (-sw * co - cw * so * ci) * y_orb;
  let y = (cw * so + sw * co * ci) * x_orb + (-sw * so + cw * co * ci) * y_orb;
  let z = (sw * si) * x_orb + (cw * si) * y_orb;

  let au_m = AU_KM * 1000.0;
  (x * au_m, y * au_m, z * au_m)
}

fn planet_by_name(name: &str) -> Option<&'static PlanetElements> {
  PLANET_ELEMENTS.iter().find(|p| p.name == name)
}

/// A property spec `{"Position", date?}`: the date defaults to now.
fn position_property_date(spec: &[Expr]) -> Option<f64> {
  match spec {
    [Expr::String(p)] if p == "Position" => Some(now_jd()),
    [Expr::String(p), date] if p == "Position" => parse_date_arg(date),
    _ => None,
  }
}

/// `AstronomicalData` in the classic (pre-Entity) calling convention:
///
/// - `AstronomicalData["Classes"]` lists the classes of objects and
///   `AstronomicalData[class]` the objects of one;
/// - `AstronomicalData["Properties"]`, `AstronomicalData[class,
///   "Properties"]` and `AstronomicalData[name, "Properties"]` list
///   property names;
/// - `AstronomicalData[n]` for `n` from 1 to 9 names the nth major body
///   counting outward from the Sun (Mercury … Pluto) and
///   `AstronomicalData[name]` gives an object's standard name;
/// - `AstronomicalData[name, property]` is a property's value, with
///   `{"Position", date}` the heliocentric ecliptic position of a planet
///   in meters at a date.
pub fn astronomical_data_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let known = match args {
    [Expr::Integer(n)] if (1..=9).contains(n) => {
      Some(str_expr(PLANET_ELEMENTS[(*n - 1) as usize].name))
    }
    [Expr::String(s)] if s == "Classes" => {
      Some(string_list(ASTRONOMICAL_CLASSES))
    }
    [Expr::String(s)] if s == "Properties" => {
      let mut names: Vec<&str> = ASTRONOMICAL_CLASSES
        .iter()
        .flat_map(|class| class_properties(class))
        .collect();
      names.sort_unstable();
      names.dedup();
      Some(string_list(&names))
    }
    [Expr::String(s)] => class_members(s)
      .or_else(|| CelestialObject::by_name(s).map(|o| o.standard_name())),
    [Expr::String(s), Expr::String(p)] if p == "Properties" => {
      let class = if ASTRONOMICAL_CLASSES.contains(&s.as_str()) {
        Some(s.as_str())
      } else {
        CelestialObject::by_name(s).map(|o| o.class())
      };
      class.map(|c| string_list(&class_properties(c)))
    }
    [Expr::String(name), Expr::String(property)] => {
      CelestialObject::by_name(name).and_then(|o| o.property(property))
    }
    [Expr::String(name), Expr::List(spec)] => planet_by_name(name)
      .zip(position_property_date(spec))
      .map(|(planet, jd)| planet_position(planet, jd)),
    _ => None,
  };
  Ok(known.unwrap_or_else(|| unevaluated("AstronomicalData", args)))
}

/// Heliocentric ecliptic position in meters at the Julian date `jd` (UTC).
fn planet_position(planet: &PlanetElements, jd: f64) -> Expr {
  let (x, y, z) = planet_heliocentric_position_m(planet, jd_utc_to_jde(jd));
  Expr::List(vec![Expr::Real(x), Expr::Real(y), Expr::Real(z)].into())
}

fn string_list(names: &[&str]) -> Expr {
  Expr::List(names.iter().map(|n| str_expr(n)).collect::<Vec<_>>().into())
}

/// The classes `AstronomicalData["Classes"]` lists: those there is bundled
/// data for.
const ASTRONOMICAL_CLASSES: &[&str] = &[
  "DwarfPlanet",
  "NakedEyeStar",
  "Planet",
  "PlanetaryMoon",
  "StarBrightest10",
  "StarBrightest100",
];

/// The objects of a class, by standard name. A table over a class asks for
/// this list once per row, so it is built only once per thread.
fn class_members(class: &str) -> Option<Expr> {
  thread_local! {
    static MEMBERS: std::cell::RefCell<
      std::collections::HashMap<&'static str, Expr>,
    > = std::cell::RefCell::default();
  }
  let class = *ASTRONOMICAL_CLASSES.iter().find(|c| **c == class)?;
  if let Some(known) = MEMBERS.with_borrow(|m| m.get(class).cloned()) {
    return Some(known);
  }
  let brightest = |n: usize| {
    let mut stars: Vec<&Star> = star_catalog().stars.iter().take(n).collect();
    stars.sort_by(|a, b| a.mean_magnitude().total_cmp(&b.mean_magnitude()));
    std::iter::once("Sun".to_string())
      .chain(stars.iter().map(|s| s.canonical_name()))
      .take(n)
      .collect::<Vec<_>>()
  };
  let names: Vec<String> = match class {
    "NakedEyeStar" => star_catalog()
      .stars
      .iter()
      .filter(|s| s.vmag <= NAKED_EYE_LIMIT)
      .map(Star::canonical_name)
      .collect(),
    "StarBrightest10" => brightest(10),
    "StarBrightest100" => brightest(100),
    _ => solar_system()
      .iter()
      .filter(|b| b.class == class)
      .map(|b| b.name.to_string())
      .collect(),
  };
  let mut items: crate::ExprList = names
    .into_iter()
    .map(Expr::String)
    .collect::<Vec<_>>()
    .into();
  // The clones handed out share one storage.
  items.share();
  let list = Expr::List(items);
  MEMBERS.with_borrow_mut(|m| m.insert(class, list.clone()));
  Some(list)
}

/// The names of the properties known for some object of a class, sorted.
fn class_properties(class: &str) -> Vec<&'static str> {
  let mut names: Vec<&'static str> = match class {
    "Planet" | "DwarfPlanet" | "PlanetaryMoon" => {
      let bodies = || solar_system().iter().filter(|b| b.class == class);
      SOLAR_SYSTEM_PROPERTIES
        .iter()
        .map(|(name, _)| *name)
        .filter(|name| {
          bodies().any(|b| {
            b.property(name).is_some_and(|value| {
              !matches!(&value, Expr::FunctionCall { name, .. }
                if name == "Missing")
            })
          })
        })
        .collect()
    }
    _ => STAR_PROPERTIES.to_vec(),
  };
  names.sort_unstable();
  names
}

/// Anything `AstronomicalData` knows by name.
enum CelestialObject {
  Sun,
  Star(&'static Star),
  Body(&'static SolarSystemBody),
}

impl CelestialObject {
  fn by_name(name: &str) -> Option<Self> {
    if name == "Sun" {
      return Some(Self::Sun);
    }
    solar_system()
      .iter()
      .find(|b| b.name == name || b.display_name == name)
      .map(Self::Body)
      .or_else(|| star_by_name(name).map(Self::Star))
  }

  fn standard_name(&self) -> Expr {
    match self {
      Self::Sun => str_expr("Sun"),
      Self::Star(star) => Expr::String(star.canonical_name()),
      Self::Body(body) => str_expr(body.name),
    }
  }

  /// A class the object is in, for looking up its property names.
  fn class(&self) -> &'static str {
    match self {
      Self::Sun | Self::Star(_) => "NakedEyeStar",
      Self::Body(body) => body.class,
    }
  }

  fn property(&self, property: &str) -> Option<Expr> {
    match self {
      Self::Sun => sun_property(property),
      Self::Star(star) => star.property(property),
      Self::Body(body) => body.property(property),
    }
  }
}

// ─── Planets, dwarf planets and moons ────────────────────────────────
//
// The table (crates/woxi-data/resources/solar_system.tsv.gz, built by
// scripts/gen_solar_system_data.py) holds JPL's physical parameters,
// satellite elements and discovery years, and small NASA pictures. The
// planets' own orbits come from `PLANET_ELEMENTS`.

struct SolarSystemBody {
  class: &'static str,
  /// The name the body is addressed by (`"S2003J2"`).
  name: &'static str,
  /// The name as it is written (`"S/2003 J 2"`).
  display_name: &'static str,
  orbit_center: &'static str,
  /// Measured values in SI units and degrees.
  values: Vec<(&'static str, f64)>,
  /// A base64 JPEG, or empty.
  image: &'static str,
}

/// The properties of a solar system body with the unit of each, empty for
/// a value that is not a quantity.
const SOLAR_SYSTEM_PROPERTIES: &[(&str, &str)] = &[
  ("AbsoluteMagnitude", ""),
  ("Albedo", ""),
  ("Apoapsis", "Meters"),
  ("Density", "Kilograms/Meters^3"),
  ("Diameter", "Meters"),
  ("DiscoveryYear", ""),
  ("Eccentricity", ""),
  ("EquatorialDiameter", "Meters"),
  ("EquatorialRadius", "Meters"),
  ("EscapeVelocity", "Meters/Seconds"),
  ("Gravity", "Meters/Seconds^2"),
  ("Image", ""),
  ("Inclination", "AngularDegrees"),
  ("Mass", "Kilograms"),
  ("Name", ""),
  ("ObjectType", ""),
  ("Obliquity", "AngularDegrees"),
  ("OrbitCenter", ""),
  ("OrbitPeriod", "Seconds"),
  ("OrbitPeriodYears", "Years"),
  ("Periapsis", "Meters"),
  ("Position", ""),
  ("Radius", "Meters"),
  ("RotationPeriod", "Seconds"),
  ("Satellites", ""),
  ("SemimajorAxis", "Meters"),
  ("SurfaceArea", "Meters^2"),
  ("Volume", "Meters^3"),
];

/// The unit expression written `Kilograms/Meters^3`.
fn unit_expr(unit: &str) -> Expr {
  let power = |factor: &str| match factor.split_once('^') {
    Some((base, exponent)) => Expr::BinaryOp {
      op: BinaryOperator::Power,
      left: Box::new(str_expr(base)),
      right: Box::new(Expr::Integer(exponent.parse().unwrap_or(1))),
    },
    None => str_expr(factor),
  };
  match unit.split_once('/') {
    Some((numerator, denominator)) => Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left: Box::new(power(numerator)),
      right: Box::new(power(denominator)),
    },
    None => power(unit),
  }
}

fn missing(reason: &str) -> Expr {
  call("Missing", vec![str_expr(reason)])
}

fn solar_system() -> &'static [SolarSystemBody] {
  static BODIES: std::sync::LazyLock<Vec<SolarSystemBody>> =
    std::sync::LazyLock::new(|| {
      gunzip_static(woxi_data::SOLAR_SYSTEM_TSV_GZ)
        .lines()
        .filter_map(|line| {
          let f: Vec<&'static str> = line.split('\t').collect();
          let [class, name, display_name, orbit_center, values, image] =
            f.as_slice()
          else {
            return None;
          };
          Some(SolarSystemBody {
            class,
            name,
            display_name,
            orbit_center,
            values: values
              .split(' ')
              .filter_map(|pair| {
                let (key, value) = pair.split_once('=')?;
                Some((key, value.parse().ok()?))
              })
              .collect(),
            image,
          })
        })
        .collect()
    });
  &BODIES
}

impl SolarSystemBody {
  /// A numeric property in SI units (degrees for angles): a tabulated one,
  /// or one that follows from those.
  fn value(&self, property: &str) -> Option<f64> {
    if let Some((_, v)) = self.values.iter().find(|(k, _)| *k == property) {
      return Some(*v);
    }
    let elements = || planet_by_name(self.name);
    match property {
      "SemimajorAxis" => elements().map(|p| p.a.0 * AU_KM * 1000.0),
      "Eccentricity" => elements().map(|p| p.e.0),
      "Inclination" => elements().map(|p| p.i.0),
      "Apoapsis" => {
        Some(self.value("SemimajorAxis")? * (1.0 + self.value("Eccentricity")?))
      }
      "Periapsis" => {
        Some(self.value("SemimajorAxis")? * (1.0 - self.value("Eccentricity")?))
      }
      "OrbitPeriodYears" => {
        Some(self.value("OrbitPeriod")? / (365.25 * 86_400.0))
      }
      "Diameter" => Some(2.0 * self.value("Radius")?),
      "EquatorialDiameter" => Some(2.0 * self.value("EquatorialRadius")?),
      // Of the sphere with the mean radius.
      "SurfaceArea" => {
        Some(4.0 * std::f64::consts::PI * self.value("Radius")?.powi(2))
      }
      "Volume" => {
        Some(4.0 / 3.0 * std::f64::consts::PI * self.value("Radius")?.powi(3))
      }
      _ => None,
    }
  }

  /// The value of a property, `Missing["NotAvailable"]` where it is not
  /// known for this body, `None` when there is no such property.
  fn property(&self, property: &str) -> Option<Expr> {
    let (_, unit) = SOLAR_SYSTEM_PROPERTIES
      .iter()
      .find(|(name, _)| *name == property)?;
    let known = match property {
      "Name" => Some(str_expr(self.display_name)),
      "ObjectType" => Some(str_expr(self.class)),
      "OrbitCenter" => Some(str_expr(self.orbit_center)),
      "Image" => self.picture(),
      "Position" => {
        planet_by_name(self.name).map(|p| planet_position(p, now_jd()))
      }
      "Satellites" => self.satellites(),
      "DiscoveryYear" => self.value(property).map(|v| Expr::Integer(v as i128)),
      _ => self.value(property).map(|v| {
        if unit.is_empty() {
          Expr::Real(v)
        } else {
          call("Quantity", vec![Expr::Real(v), unit_expr(unit)])
        }
      }),
    };
    Some(known.unwrap_or_else(|| missing("NotAvailable")))
  }

  fn picture(&self) -> Option<Expr> {
    use base64::Engine;
    if self.image.is_empty() {
      return None;
    }
    let jpeg = base64::engine::general_purpose::STANDARD
      .decode(self.image)
      .ok()?;
    crate::functions::image_ast::import_image_from_bytes(&jpeg).ok()
  }

  /// The moons, from the closest one outward. Only the planets and Pluto
  /// have their moons in the table.
  fn satellites(&self) -> Option<Expr> {
    let moons: Vec<&str> = solar_system()
      .iter()
      .filter(|b| b.class == "PlanetaryMoon" && b.orbit_center == self.name)
      .map(|b| b.name)
      .collect();
    (self.class == "Planet" || !moons.is_empty()).then(|| string_list(&moons))
  }
}

// ─── Stars ───────────────────────────────────────────────────────────
//
// The star table (crates/woxi-data/resources/star_data.tsv.gz, built by
// scripts/gen_star_data.py) holds every Hipparcos star brighter than
// V = 6.5 plus all fainter named ones, brightest first, with J2000.0
// positions. A star is addressed by its proper name ("Deneb"), its
// Bayer or Flamsteed designation in Mathematica's spelling
// ("Iota1Cygni", "61Cygni") or its Hipparcos number ("HIP46733").

/// The faintest apparent magnitude counted as a naked-eye star.
const NAKED_EYE_LIMIT: f64 = 6.5;

struct Star {
  hip: u32,
  ra_hours: f64,
  dec_deg: f64,
  vmag: f64,
  names: Vec<&'static str>,
}

impl Star {
  /// The proper name, else the Bayer or Flamsteed designation, else the
  /// Hipparcos designation. A name a moon has too (Atlas) is the moon's,
  /// so the star goes by its next one and every name leads to one object.
  fn canonical_name(&self) -> String {
    let taken = |name: &str| solar_system().iter().any(|b| b.name == name);
    match self.names.iter().find(|name| !taken(name)) {
      Some(name) => (*name).to_string(),
      None => format!("HIP{}", self.hip),
    }
  }

  /// A classic (pre-Entity) property value: plain numbers in the
  /// catalog's units — right ascension in decimal hours, declination in
  /// degrees.
  fn property(&self, property: &str) -> Option<Expr> {
    match property {
      "Name" => Some(Expr::String(spaced_name(&self.canonical_name()))),
      "ObjectType" => Some(str_expr("Star")),
      "Constellation" => Some(
        self
          .constellation()
          .map_or_else(|| missing("NotAvailable"), str_expr),
      ),
      "RightAscension" => Some(Expr::Real(self.ra_hours)),
      "Declination" => Some(Expr::Real(self.dec_deg)),
      "ApparentMagnitude" => Some(Expr::Real(self.vmag)),
      "HipparcosNumber" => Some(Expr::Integer(self.hip as i128)),
      _ => None,
    }
  }
}

impl Star {
  /// The magnitude averaged over the variation. Of the brightest stars only
  /// Betelgeuse varies enough for its catalog value to misplace it: its
  /// mean V of 0.42 (SIMBAD) puts it before Achernar.
  fn mean_magnitude(&self) -> f64 {
    if self.canonical_name() == "Betelgeuse" {
      0.42
    } else {
      self.vmag
    }
  }

  /// The constellation, read off the star's Bayer or Flamsteed designation:
  /// a Greek letter or number before the constellation's genitive.
  fn constellation(&self) -> Option<&'static str> {
    self.names.iter().find_map(|name| {
      CONSTELLATION_GENITIVES
        .iter()
        .find(|(genitive, _)| {
          name.strip_suffix(genitive).is_some_and(|prefix| {
            let letter = prefix.trim_end_matches(|c: char| c.is_ascii_digit());
            !prefix.is_empty()
              && (letter.is_empty() || GREEK_LETTERS.contains(&letter))
          })
        })
        .map(|(_, constellation)| *constellation)
    })
  }
}

/// A run-together name as it is written: `"RigelKentaurusA"` is
/// "Rigel Kentaurus A".
fn spaced_name(name: &str) -> String {
  let mut spaced = String::with_capacity(name.len() + 2);
  let mut previous = ' ';
  for c in name.chars() {
    if c.is_uppercase() && (previous.is_lowercase() || previous.is_numeric()) {
      spaced.push(' ');
    }
    spaced.push(c);
    previous = c;
  }
  spaced
}

/// The properties of a star, sorted.
const STAR_PROPERTIES: &[&str] = &[
  "ApparentMagnitude",
  "Constellation",
  "Declination",
  "HipparcosNumber",
  "Name",
  "ObjectType",
  "RightAscension",
];

/// The properties of the Sun as a star; its place in the sky is today's.
fn sun_property(property: &str) -> Option<Expr> {
  let jde = jd_utc_to_jde(now_jd());
  match property {
    "Name" => Some(str_expr("Sun")),
    "ObjectType" => Some(str_expr("Star")),
    "ApparentMagnitude" => Some(Expr::Real(-26.74)),
    "RightAscension" => Some(Expr::Real(sun_ra_dec(jde).0 / 15.0)),
    "Declination" => Some(Expr::Real(sun_ra_dec(jde).1)),
    "Constellation" => Some(str_expr(sun_constellation(jde))),
    "HipparcosNumber" => Some(missing("NotApplicable")),
    _ => None,
  }
}

/// The J2000.0 ecliptic longitudes at which the ecliptic enters each
/// constellation (IAU boundaries).
const ECLIPTIC_CONSTELLATIONS: [(f64, &str); 13] = [
  (29.09, "Aries"),
  (53.47, "Taurus"),
  (90.43, "Gemini"),
  (118.26, "Cancer"),
  (138.18, "Leo"),
  (174.15, "Virgo"),
  (217.80, "Libra"),
  (241.14, "Scorpius"),
  (248.04, "Ophiuchus"),
  (266.61, "Sagittarius"),
  (299.71, "Capricornus"),
  (327.89, "Aquarius"),
  (351.57, "Pisces"),
];

/// The constellation the Sun stands in at a Julian ephemeris day.
fn sun_constellation(jde: f64) -> &'static str {
  // The Sun's longitude is measured from the equinox of date, which moves
  // by 1.397° per century against the stars.
  let precession = 1.396_971 * (jde - 2_451_545.0) / 36_525.0;
  let longitude = norm360(sun_coordinates(jde).0 - precession);
  ECLIPTIC_CONSTELLATIONS
    .iter()
    .rev()
    .find(|(start, _)| longitude >= *start)
    .map_or("Pisces", |(_, name)| *name)
}

const GREEK_LETTERS: [&str; 24] = [
  "Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta", "Iota",
  "Kappa", "Lambda", "Mu", "Nu", "Xi", "Omicron", "Pi", "Rho", "Sigma", "Tau",
  "Upsilon", "Phi", "Chi", "Psi", "Omega",
];

/// The genitive a star designation carries, and the constellation it is of.
const CONSTELLATION_GENITIVES: &[(&str, &str)] = &[
  ("Andromedae", "Andromeda"),
  ("Antliae", "Antlia"),
  ("Apodis", "Apus"),
  ("Aquarii", "Aquarius"),
  ("Aquilae", "Aquila"),
  ("Arae", "Ara"),
  ("Arietis", "Aries"),
  ("Aurigae", "Auriga"),
  ("Bootis", "Bootes"),
  ("Caeli", "Caelum"),
  ("Camelopardalis", "Camelopardalis"),
  ("Cancri", "Cancer"),
  ("CanumVenaticorum", "CanesVenatici"),
  ("CanisMajoris", "CanisMajor"),
  ("CanisMinoris", "CanisMinor"),
  ("Capricorni", "Capricornus"),
  ("Carinae", "Carina"),
  ("Cassiopeiae", "Cassiopeia"),
  ("Centauri", "Centaurus"),
  ("Cephei", "Cepheus"),
  ("Ceti", "Cetus"),
  ("Chamaeleontis", "Chamaeleon"),
  ("Circini", "Circinus"),
  ("Columbae", "Columba"),
  ("ComaeBerenices", "ComaBerenices"),
  ("CoronaeAustralis", "CoronaAustralis"),
  ("CoronaeBorealis", "CoronaBorealis"),
  ("Corvi", "Corvus"),
  ("Crateris", "Crater"),
  ("Crucis", "Crux"),
  ("Cygni", "Cygnus"),
  ("Delphini", "Delphinus"),
  ("Doradus", "Dorado"),
  ("Draconis", "Draco"),
  ("Equulei", "Equuleus"),
  ("Eridani", "Eridanus"),
  ("Fornacis", "Fornax"),
  ("Geminorum", "Gemini"),
  ("Gruis", "Grus"),
  ("Herculis", "Hercules"),
  ("Horologii", "Horologium"),
  ("Hydrae", "Hydra"),
  ("Hydri", "Hydrus"),
  ("Indi", "Indus"),
  ("Lacertae", "Lacerta"),
  ("Leonis", "Leo"),
  ("LeonisMinoris", "LeoMinor"),
  ("Leporis", "Lepus"),
  ("Librae", "Libra"),
  ("Lupi", "Lupus"),
  ("Lyncis", "Lynx"),
  ("Lyrae", "Lyra"),
  ("Mensae", "Mensa"),
  ("Microscopii", "Microscopium"),
  ("Monocerotis", "Monoceros"),
  ("Muscae", "Musca"),
  ("Normae", "Norma"),
  ("Octantis", "Octans"),
  ("Ophiuchi", "Ophiuchus"),
  ("Orionis", "Orion"),
  ("Pavonis", "Pavo"),
  ("Pegasi", "Pegasus"),
  ("Persei", "Perseus"),
  ("Phoenicis", "Phoenix"),
  ("Pictoris", "Pictor"),
  ("Piscium", "Pisces"),
  ("PiscisAustrini", "PiscisAustrinus"),
  ("Puppis", "Puppis"),
  ("Pyxidis", "Pyxis"),
  ("Reticulii", "Reticulum"),
  ("Sagittae", "Sagitta"),
  ("Sagittarii", "Sagittarius"),
  ("Scorpii", "Scorpius"),
  ("Sculptoris", "Sculptor"),
  ("Scuti", "Scutum"),
  ("Serpentis", "Serpens"),
  ("Sextantis", "Sextans"),
  ("Tauri", "Taurus"),
  ("Telescopii", "Telescopium"),
  ("Trianguli", "Triangulum"),
  ("TrianguliAustralis", "TriangulumAustrale"),
  ("Tucanae", "Tucana"),
  ("UrsaeMajoris", "UrsaMajor"),
  ("UrsaeMinoris", "UrsaMinor"),
  ("Velorum", "Vela"),
  ("Virginis", "Virgo"),
  ("Volantis", "Volans"),
  ("Vulpeculae", "Vulpecula"),
];

/// The text of a gzipped resource, unpacked once for the whole run.
fn gunzip_static(bytes: &[u8]) -> &'static str {
  use std::io::Read;
  let mut text = String::new();
  flate2::read::GzDecoder::new(bytes)
    .read_to_string(&mut text)
    .expect("bundled resource is valid gzip");
  Box::leak(text.into_boxed_str())
}

struct StarCatalog {
  stars: Vec<Star>,
  by_name: std::collections::HashMap<&'static str, usize>,
  by_hip: std::collections::HashMap<u32, usize>,
}

fn star_catalog() -> &'static StarCatalog {
  static CATALOG: std::sync::LazyLock<StarCatalog> =
    std::sync::LazyLock::new(|| {
      let stars: Vec<Star> = gunzip_static(woxi_data::STAR_DATA_TSV_GZ)
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .filter_map(|line| {
          let f: Vec<&'static str> = line.split('\t').collect();
          let [hip, ra, dec, vmag, names] = f.as_slice() else {
            return None;
          };
          Some(Star {
            hip: hip.parse().ok()?,
            ra_hours: ra.parse().ok()?,
            dec_deg: dec.parse().ok()?,
            vmag: vmag.parse().ok()?,
            names: names.split(',').filter(|n| !n.is_empty()).collect(),
          })
        })
        .collect();
      let mut by_name = std::collections::HashMap::new();
      let mut by_hip = std::collections::HashMap::new();
      for (i, star) in stars.iter().enumerate() {
        by_hip.insert(star.hip, i);
        for name in &star.names {
          // Rows are sorted brightest first, so a designation shared by
          // two catalog entries resolves to the brighter one.
          by_name.entry(*name).or_insert(i);
        }
      }
      StarCatalog {
        stars,
        by_name,
        by_hip,
      }
    });
  &CATALOG
}

fn star_by_name(name: &str) -> Option<&'static Star> {
  let catalog = star_catalog();
  let index = match name.strip_prefix("HIP") {
    Some(digits)
      if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) =>
    {
      *catalog.by_hip.get(&digits.parse().ok()?)?
    }
    _ => *catalog.by_name.get(name)?,
  };
  catalog.stars.get(index)
}

/// Mean orbital elements of the minor planets the Entity knowledge base
/// is asked about most: semi-major axis (AU) and eccentricity.
const MINOR_PLANET_ELEMENTS: [(&str, f64, f64); 3] = [
  ("Ceres", 2.769_165_2, 0.076_009_1),
  ("Juno", 2.670_87, 0.256_41),
  ("Pluto", 39.481_686_9, 0.248_807_66),
];

fn au_quantity(v: f64) -> Expr {
  call(
    "Quantity",
    vec![Expr::Real(v), str_expr("AstronomicalUnit")],
  )
}

// Knowledgebase measurements are separate from the secular J2000 orbital
// elements used by the two-body ephemeris above. Preserve their precision
// instead of replacing them with the ephemeris's machine approximations.
///
/// The periods are the sidereal ones; Kepler's third law with the mean
/// semi-major axis of the elements above is 0.3% off for the outer planets.
struct OrbitalProperty {
  body: (&'static str, &'static str),
  property: &'static str,
  digits: &'static str,
  precision: f64,
  /// Empty for a plain number.
  unit: &'static str,
}

const fn orbital_property(
  body: (&'static str, &'static str),
  property: &'static str,
  digits: &'static str,
  precision: f64,
  unit: &'static str,
) -> OrbitalProperty {
  OrbitalProperty {
    body,
    property,
    digits,
    precision,
    unit,
  }
}

const ORBITAL_ENTITY_PROPERTIES: &[OrbitalProperty] = &[
  orbital_property(("Planet", "Mars"), "Eccentricity", "0.09341233", 8.0, ""),
  orbital_property(
    ("Planet", "Mars"),
    "SemimajorAxis",
    "1.5236623099083345189",
    8.99956592252068,
    "AstronomicalUnit",
  ),
  orbital_property(
    ("MinorPlanet", "Ceres"),
    "SemimajorAxis",
    "2.7666197369118376039998152928255223797",
    11.523565137563514,
    "AstronomicalUnit",
  ),
  orbital_property(
    ("Planet", "Mercury"),
    "OrbitPeriod",
    "87.9692571749999999962",
    7.0,
    "Days",
  ),
  orbital_property(
    ("Planet", "Venus"),
    "OrbitPeriod",
    "224.7007992150000000002",
    8.0,
    "Days",
  ),
  orbital_property(
    ("Planet", "Earth"),
    "OrbitPeriod",
    "365.2563553499999999961",
    8.0,
    "Days",
  ),
  orbital_property(
    ("Planet", "Mars"),
    "OrbitPeriod",
    "1.8808476",
    8.0,
    "JulianYears",
  ),
  orbital_property(
    ("Planet", "Jupiter"),
    "OrbitPeriod",
    "11.862615",
    8.0,
    "JulianYears",
  ),
  orbital_property(
    ("Planet", "Saturn"),
    "OrbitPeriod",
    "29.447498",
    8.0,
    "JulianYears",
  ),
  orbital_property(
    ("Planet", "Uranus"),
    "OrbitPeriod",
    "84.016846",
    8.0,
    "JulianYears",
  ),
  orbital_property(
    ("Planet", "Neptune"),
    "OrbitPeriod",
    "164.79132",
    8.0,
    "JulianYears",
  ),
  orbital_property(
    ("MinorPlanet", "Ceres"),
    "OrbitPeriod",
    "4.6018494711903597422",
    4.9999998626640485,
    "JulianYears",
  ),
];

/// Period of a massless body at 1 AU from the Sun, in days.
const GAUSSIAN_YEAR_DAYS: f64 = 365.256_898_3;

/// Orbital properties of `Entity["Planet", name]` and
/// `Entity["MinorPlanet", name]`: `"SemimajorAxis"`, `"Eccentricity"`,
/// `"OrbitPeriod"` and, for the major planets,
/// `"HelioCoordinates"` (the two-body position now, in AU).
pub fn solar_system_body_property(
  type_name: &str,
  name: &str,
  property: &str,
) -> Option<Expr> {
  if let Some(known) = ORBITAL_ENTITY_PROPERTIES
    .iter()
    .find(|p| p.body == (type_name, name) && p.property == property)
  {
    let value = Expr::BigFloat(known.digits.to_string(), known.precision);
    return Some(if known.unit.is_empty() {
      value
    } else {
      call("Quantity", vec![value, str_expr(known.unit)])
    });
  }
  let (a, e) = match type_name {
    "Planet" => {
      let p = planet_by_name(name).filter(|p| p.name != "Pluto")?;
      (p.a.0, p.e.0)
    }
    "MinorPlanet" => {
      let (_, a, e) = MINOR_PLANET_ELEMENTS.iter().find(|m| m.0 == name)?;
      (*a, *e)
    }
    _ => return None,
  };
  match property {
    "SemimajorAxis" => Some(au_quantity(a)),
    "Eccentricity" => Some(Expr::Real(e)),
    // For a body of negligible mass, by Kepler's third law.
    "OrbitPeriod" => Some(call(
      "Quantity",
      vec![
        Expr::Real(a.powf(1.5) * GAUSSIAN_YEAR_DAYS / 365.25),
        str_expr("JulianYears"),
      ],
    )),
    "HelioCoordinates" => helio_coordinates(name, now_jd()),
    _ => None,
  }
}

/// `"HelioCoordinates"` of a planet, qualified by `"Date" -> date`.
pub fn planet_helio_coordinates_at(name: &str, date: &Expr) -> Option<Expr> {
  helio_coordinates(name, parse_date_arg(date)?)
}

/// The two-body position of a planet at the Julian date `jd` (UTC), in AU.
fn helio_coordinates(name: &str, jd: f64) -> Option<Expr> {
  let planet = planet_by_name(name).filter(|p| p.name != "Pluto")?;
  let (x, y, z) = planet_heliocentric_position_m(planet, jd_utc_to_jde(jd));
  let au_m = AU_KM * 1000.0;
  Some(Expr::List(
    vec![
      au_quantity(x / au_m),
      au_quantity(y / au_m),
      au_quantity(z / au_m),
    ]
    .into(),
  ))
}

// ─── Reference tests against Meeus's worked examples ────────────────

#[cfg(test)]
mod tests {
  use super::*;

  /// Known heliocentric distances (AU) at well-documented epochs,
  /// independent of wolframscript: Earth is a touch past perihelion on
  /// 2000-01-01 (perihelion is early January), so its Sun distance is
  /// close to its minimum (~0.9833 AU); every planet's distance must
  /// also stay within its published perihelion/aphelion bounds at any
  /// date, which is a property of the ellipse rather than of the date.
  #[test]
  fn earth_distance_near_2000_perihelion() {
    let jde = 2_451_545.0; // 2000-01-01 12:00 TT
    let earth = planet_by_name("Earth").unwrap();
    let (x, y, z) = planet_heliocentric_position_m(earth, jde);
    let au_m = AU_KM * 1000.0;
    let dist_au = (x * x + y * y + z * z).sqrt() / au_m;
    assert!(
      (dist_au - 0.9833).abs() < 0.005,
      "Earth-Sun distance = {dist_au} AU"
    );
  }

  #[test]
  fn planet_distances_stay_within_orbital_bounds() {
    // (perihelion, aphelion) in AU, from published orbital elements.
    let bounds = [
      ("Mercury", 0.307, 0.467),
      ("Venus", 0.718, 0.728),
      ("Earth", 0.983, 1.017),
      ("Mars", 1.381, 1.666),
      ("Jupiter", 4.950, 5.457),
      ("Saturn", 9.041, 10.124),
      ("Uranus", 18.286, 20.096),
      ("Neptune", 29.81, 30.33),
      ("Pluto", 29.658, 49.305),
    ];
    let au_m = AU_KM * 1000.0;
    for (name, peri, apo) in bounds {
      let planet = planet_by_name(name).unwrap();
      // Sample across two centuries; the ellipse's bounds don't depend
      // on the date, only on where along it the planet currently sits.
      for year_offset in [0.0, 25.0, 50.0, 100.0, 150.0, 200.0] {
        let jde = 2_451_545.0 + year_offset * 365.25;
        let (x, y, z) = planet_heliocentric_position_m(planet, jde);
        let dist_au = (x * x + y * y + z * z).sqrt() / au_m;
        assert!(
          dist_au > peri - 0.01 && dist_au < apo + 0.01,
          "{name} at +{year_offset}y: {dist_au} AU outside [{peri}, {apo}]"
        );
      }
    }
  }

  /// Meeus example 25.a: the Sun on 1992 October 13.0 TD.
  #[test]
  fn sun_position_meeus_25a() {
    let jde = 2448908.5;
    let (lambda, _, r) = sun_coordinates(jde);
    assert!((lambda - 199.90895).abs() < 0.0002, "λ = {lambda}");
    // The truncated series' R differs from the VSOP87 value (0.99760853)
    // by ~5e-5 AU; check against the low-accuracy method's own result.
    assert!((r - 0.9976620).abs() < 0.00001, "R = {r}");
    let (ra, dec) = sun_ra_dec(jde);
    assert!((ra - 198.38083).abs() < 0.001, "α = {ra}");
    assert!((dec - -7.78507).abs() < 0.001, "δ = {dec}");
  }

  /// Meeus example 47.a: the Moon on 1992 April 12.0 TD.
  #[test]
  fn moon_position_meeus_47a() {
    let jde = 2448724.5;
    let (lambda, beta, delta) = moon_coordinates(jde);
    // λ includes nutation (apparent longitude): 133.167265°
    assert!((lambda - 133.167265).abs() < 0.001, "λ = {lambda}");
    assert!((beta - -3.229126).abs() < 0.001, "β = {beta}");
    assert!((delta - 368409.7).abs() < 10.0, "Δ = {delta}");
  }

  /// Meeus example 49.a: the new moon of 1977 February 18.
  #[test]
  fn new_moon_meeus_49a() {
    let jde = phase_jde(-283.0, Phase::New);
    assert!((jde - 2443192.65118).abs() < 0.0005, "JDE = {jde}");
  }

  /// Meeus example 49.b: the last quarter of 2044 January 21.
  #[test]
  fn last_quarter_meeus_49b() {
    let jde = phase_jde(544.0, Phase::LastQuarter);
    assert!((jde - 2467636.49186).abs() < 0.0005, "JDE = {jde}");
  }

  /// Meeus example 54.a: the partial solar eclipse of 1993 May 21.
  #[test]
  fn solar_eclipse_meeus_54a() {
    let (jde, gamma, _) = eclipse_at_k(-82.0).expect("eclipse expected");
    // Greatest eclipse 1993 May 21 at 14:20:14 TD
    assert!((jde - 2449129.0974).abs() < 0.001, "JDE = {jde}");
    assert!((gamma - 1.1348).abs() < 0.001, "γ = {gamma}");
  }

  /// Meeus example 54.b: the total lunar eclipse of 1997 September 16.
  #[test]
  fn lunar_eclipse_meeus_54b() {
    let (jde, gamma, u) = eclipse_at_k(-28.5).expect("eclipse expected");
    // Greatest eclipse 1997 September 16 at 18:47 TD
    assert!((jde - 2450708.2831).abs() < 0.001, "JDE = {jde}");
    assert!((gamma - -0.3791).abs() < 0.001, "γ = {gamma}");
    let mag = (1.0128 - u - gamma.abs()) / 0.5450;
    assert!((mag - 1.1868).abs() < 0.01, "magnitude = {mag}");
  }

  /// Meeus example 12.b: apparent sidereal time on 1987 April 10.0 UT.
  #[test]
  fn sidereal_time_meeus_12a() {
    let jd = 2446895.5;
    let gmst = gmst_deg(jd);
    // 13h 10m 46.3668s = 197.693195°
    assert!((gmst - 197.693195).abs() < 0.0001, "GMST = {gmst}");
  }
}
