use super::*;

// Astronomical computations are checked against dates with well-known
// ephemeris values (eclipses, phases, solstice positions). All results
// follow Woxi's datetime convention: UTC instants, TimeZone 0.
//
// The full-precision literals below are exact for every platform because
// the ephemerides go through `libm` rather than the platform's own
// transcendentals — the macOS/glibc/MSVC ULP differences used to move the
// last digit of an altitude, so the same assert passed locally and failed
// on CI (see the comment above `sin_d` in src/functions/astronomy_ast.rs).

mod moon_phase {
  use super::*;

  #[test]
  fn moon_phase_fraction() {
    // Waxing gibbous halfway between first quarter (Jan 18) and full
    // moon (Jan 25)
    assert_eq!(
      interpret("MoonPhase[DateObject[{2024, 1, 20, 12, 0, 0}]]").unwrap(),
      "0.7431388863547354"
    );
  }

  #[test]
  fn moon_phase_fraction_near_full() {
    assert_eq!(
      interpret("MoonPhase[{2024, 1, 25}]").unwrap(),
      "0.9928330914826304"
    );
  }

  #[test]
  fn moon_phase_names() {
    // 2024 January: new moon 11th, first quarter 18th, full 25th;
    // last quarter Feb 2
    for (date, name) in [
      ("{2024, 1, 11, 12, 0, 0}", "New"),
      ("{2024, 1, 14, 12, 0, 0}", "WaxingCrescent"),
      ("{2024, 1, 18, 4, 0, 0}", "FirstQuarter"),
      ("{2024, 1, 20, 12, 0, 0}", "WaxingGibbous"),
      ("{2024, 1, 25, 18, 0, 0}", "Full"),
      ("{2024, 2, 2, 12, 0, 0}", "LastQuarter"),
    ] {
      assert_eq!(
        interpret(&format!("MoonPhase[DateObject[{date}], \"Name\"]")).unwrap(),
        format!("Entity[MoonPhase, {name}]"),
        "phase name at {date}"
      );
    }
  }

  #[test]
  fn moon_phase_wrong_args_unevaluated() {
    assert_eq!(
      interpret("MoonPhase[1, 2, 3]").unwrap(),
      "MoonPhase[1, 2, 3]"
    );
  }
}

mod phase_dates {
  use super::*;

  #[test]
  fn new_moon_after_date() {
    // The new moon of the 2024 April 8 total solar eclipse (18:21 UTC)
    assert_eq!(
      interpret("NewMoon[DateObject[{2024, 4, 1}]]").unwrap(),
      "DateObject[{2024, 4, 8, 18, 20, 48.057}, Instant, Gregorian, 0.]"
    );
  }

  #[test]
  fn full_moon_after_date() {
    // Full moon of 2024 January 25, 17:54 UTC
    assert_eq!(
      interpret("FullMoon[DateObject[{2024, 1, 1}]]").unwrap(),
      "DateObject[{2024, 1, 25, 17, 53, 56.243}, Instant, Gregorian, 0.]"
    );
  }

  #[test]
  fn moon_phase_date_with_phase_string() {
    // Full moon of 2024 April 23, 23:49 UTC
    assert_eq!(
      interpret("MoonPhaseDate[DateObject[{2024, 4, 1}], \"FullMoon\"]")
        .unwrap(),
      "DateObject[{2024, 4, 23, 23, 48, 58.794}, Instant, Gregorian, 0.]"
    );
  }

  #[test]
  fn moon_phase_date_with_entity() {
    assert_eq!(
      interpret(
        "MoonPhaseDate[DateObject[{2024, 4, 1}], Entity[\"MoonPhase\", \
         \"FirstQuarter\"]]"
      )
      .unwrap(),
      "DateObject[{2024, 4, 15, 19, 13, 2.637}, Instant, Gregorian, 0.]"
    );
  }

  #[test]
  fn moon_phase_date_lone_date_is_invalid_phase() {
    // A lone argument is read as a phase spec, so a bare date is not a
    // valid phase and the call stays unevaluated (as in Wolfram).
    assert_eq!(
      interpret("MoonPhaseDate[DateObject[{2024, 4, 9}]]").unwrap(),
      "MoonPhaseDate[DateObject[{2024, 4, 9}, Day]]"
    );
  }
}

mod positions {
  use super::*;

  #[test]
  fn sun_position_summer_solstice() {
    // Local solar noon at the default location on the June solstice:
    // the Sun stands almost due south near its maximum altitude
    assert_eq!(
      interpret(
        "SunPosition[GeoPosition[{40.11, -88.24}], \
         DateObject[{2024, 6, 21, 18, 0, 0}]]"
      )
      .unwrap(),
      "{Quantity[184.03630805505904, AngularDegrees], \
       Quantity[73.29603980924757, AngularDegrees]}"
    );
  }

  #[test]
  fn sun_position_equatorial_at_equinox() {
    // Hours after the 2024 March equinox (03:06 UTC), RA and
    // declination are barely past zero
    assert_eq!(
      interpret(
        "SunPosition[GeoPosition[{40.11, -88.24}], \
         DateObject[{2024, 3, 20, 12, 0, 0}], \
         CelestialSystem -> \"Equatorial\"]"
      )
      .unwrap(),
      "{Quantity[0.02278659255310904, HoursOfRightAscension], \
       Quantity[0.1457965638028984, AngularDegrees]}"
    );
  }

  #[test]
  fn sun_position_bare_lat_lon_list() {
    assert_eq!(
      interpret(
        "SunPosition[{52.52, 13.405}, DateObject[{2024, 12, 21, 12, 0, 0}]]"
      )
      .unwrap(),
      "{Quantity[193.00948969195917, AngularDegrees], \
       Quantity[13.155723958468359, AngularDegrees]}"
    );
  }

  #[test]
  fn moon_position_horizon() {
    assert_eq!(
      interpret(
        "MoonPosition[GeoPosition[{40.11, -88.24}], \
         DateObject[{2024, 6, 21, 6, 0, 0}]]"
      )
      .unwrap(),
      "{Quantity[191.86509647088562, AngularDegrees], \
       Quantity[20.31778106205714, AngularDegrees]}"
    );
  }

  #[test]
  fn moon_position_equatorial() {
    assert_eq!(
      interpret(
        "MoonPosition[GeoPosition[{0, 0}], DateObject[{2024, 1, 1, 0, 0, \
         0}], CelestialSystem -> \"Equatorial\"]"
      )
      .unwrap(),
      "{Quantity[10.661265955494441, HoursOfRightAscension], \
       Quantity[12.728319567993056, AngularDegrees]}"
    );
  }
}

mod sidereal_time {
  use super::*;

  #[test]
  fn sidereal_time_meeus_example() {
    // Meeus example 12.b: apparent sidereal time at Greenwich on
    // 1987 April 10.0 UT is 13h 10m 46.1351s
    assert_eq!(
      interpret(
        "SiderealTime[GeoPosition[{0, 0}], DateObject[{1987, 4, \
                 10}]]"
      )
      .unwrap(),
      "Quantity[MixedMagnitude[{13, 10, 46.1306}], \
       MixedUnit[{HoursOfRightAscension, MinutesOfRightAscension, \
       SecondsOfRightAscension}]]"
    );
  }

  #[test]
  fn sidereal_time_with_longitude() {
    assert_eq!(
      interpret(
        "SiderealTime[GeoPosition[{40.11, -88.24}], \
         DateObject[{2024, 6, 21, 18, 0, 0}]]"
      )
      .unwrap(),
      "Quantity[MixedMagnitude[{6, 8, 43.7647}], \
       MixedUnit[{HoursOfRightAscension, MinutesOfRightAscension, \
       SecondsOfRightAscension}]]"
    );
  }
}

mod rise_set {
  use super::*;

  #[test]
  fn sunrise_berlin_june_solstice() {
    // Berlin 2024-06-21: sunrise 04:43 CEST = 02:43 UTC
    assert_eq!(
      interpret(
        "Sunrise[GeoPosition[{52.52, 13.405}], DateObject[{2024, 6, 21}]]"
      )
      .unwrap(),
      "DateObject[{2024, 6, 21, 2, 43, 11.247}, Instant, Gregorian, 0.]"
    );
  }

  #[test]
  fn sunset_berlin_june_solstice() {
    // Berlin 2024-06-21: sunset 21:33 CEST = 19:33 UTC
    assert_eq!(
      interpret(
        "Sunset[GeoPosition[{52.52, 13.405}], DateObject[{2024, 6, 21}]]"
      )
      .unwrap(),
      "DateObject[{2024, 6, 21, 19, 33, 23.726}, Instant, Gregorian, 0.]"
    );
  }

  #[test]
  fn sunrise_with_date_list() {
    // Berlin 2024-12-21: sunrise 08:15 CET = 07:15 UTC
    assert_eq!(
      interpret("Sunrise[GeoPosition[{52.52, 13.405}], {2024, 12, 21}]")
        .unwrap(),
      "DateObject[{2024, 12, 21, 7, 15, 9.207}, Instant, Gregorian, 0.]"
    );
  }

  #[test]
  fn sunset_equator_equinox() {
    // On the equator at the equinox the Sun sets ~6h04m after local
    // solar noon (12:07 UTC at longitude 0)
    assert_eq!(
      interpret("Sunset[{0, 0}, {2024, 3, 20}]").unwrap(),
      "DateObject[{2024, 3, 20, 18, 10, 34.488}, Instant, Gregorian, 0.]"
    );
  }

  #[test]
  fn sunrise_polar_night_missing() {
    // Svalbard around the December solstice: the Sun never rises
    assert_eq!(
      interpret(
        "Sunrise[GeoPosition[{78.22, 15.63}], DateObject[{2024, 12, 21}]]"
      )
      .unwrap(),
      "Missing[NotApplicable]"
    );
  }

  #[test]
  fn daylight_q() {
    assert_eq!(
      interpret(
        "DaylightQ[GeoPosition[{52.52, 13.405}], \
         DateObject[{2024, 6, 21, 12, 0, 0}]]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "DaylightQ[GeoPosition[{52.52, 13.405}], \
         DateObject[{2024, 6, 21, 23, 0, 0}]]"
      )
      .unwrap(),
      "False"
    );
  }
}

mod eclipses {
  use super::*;

  #[test]
  fn solar_eclipse_2024_total() {
    // Total solar eclipse of 2024 April 8, greatest eclipse 18:17:21 UTC
    assert_eq!(
      interpret("SolarEclipse[DateObject[{2024, 4, 1}]]").unwrap(),
      "DateObject[{2024, 4, 8, 18, 17, 41.163}, Instant, Gregorian, 0.]"
    );
    assert_eq!(
      interpret("SolarEclipse[DateObject[{2024, 4, 1}], \"Type\"]").unwrap(),
      "Entity[EclipseType, Total]"
    );
  }

  #[test]
  fn solar_eclipse_types() {
    // 2023 Oct 14: annular; 2025 Sep 21: partial; 2013 Nov 3: hybrid
    assert_eq!(
      interpret("SolarEclipse[DateObject[{2023, 10, 1}], \"Type\"]").unwrap(),
      "Entity[EclipseType, Annular]"
    );
    assert_eq!(
      interpret("SolarEclipse[DateObject[{2025, 9, 1}], \"Type\"]").unwrap(),
      "Entity[EclipseType, Partial]"
    );
    assert_eq!(
      interpret("SolarEclipse[DateObject[{2013, 10, 20}], \"Type\"]").unwrap(),
      "Entity[EclipseType, Hybrid]"
    );
  }

  #[test]
  fn lunar_eclipse_2025_total() {
    // Total lunar eclipse of 2025 March 14, greatest eclipse 06:58 UTC
    assert_eq!(
      interpret("LunarEclipse[DateObject[{2025, 1, 1}]]").unwrap(),
      "DateObject[{2025, 3, 14, 6, 59, 22.768}, Instant, Gregorian, 0.]"
    );
    assert_eq!(
      interpret("LunarEclipse[DateObject[{2025, 1, 1}], \"Type\"]").unwrap(),
      "Entity[EclipseType, Total]"
    );
  }

  #[test]
  fn lunar_eclipse_types() {
    // 2024 Mar 25: penumbral; 2024 Sep 18: partial
    assert_eq!(
      interpret("LunarEclipse[DateObject[{2024, 3, 1}], \"Type\"]").unwrap(),
      "Entity[EclipseType, Penumbral]"
    );
    assert_eq!(
      interpret("LunarEclipse[DateObject[{2024, 9, 1}], \"Type\"]").unwrap(),
      "Entity[EclipseType, Partial]"
    );
  }
}

mod geo_location {
  use super::*;

  #[test]
  fn geo_location_unavailable_without_internet() {
    // Determining the location needs a GeoIP lookup; with no internet
    // access wolframscript returns Missing["NotAvailable"] rather than
    // inventing a location, and Woxi (offline) matches that.
    assert_eq!(interpret("$GeoLocation").unwrap(), "Missing[NotAvailable]");
  }

  #[test]
  fn location_defaulting_functions_stay_unevaluated() {
    // No explicit location and no $GeoLocation to fall back on: the call
    // stays unevaluated (wolframscript emits Fn::geoloc offline).
    assert_eq!(
      interpret("Sunrise[DateObject[{2024, 6, 21}]]").unwrap(),
      "Sunrise[DateObject[{2024, 6, 21}, Day]]"
    );
    assert_eq!(
      interpret("SunPosition[DateObject[{2024, 6, 21, 12, 0, 0}]]").unwrap(),
      "SunPosition[DateObject[{2024, 6, 21, 12, 0, 0}, Instant, Gregorian, \
       0.]]"
    );
  }

  #[test]
  fn planet_entity_orbital_properties() {
    assert_eq!(
      interpret(r#"Entity["Planet", "Mars"]["Eccentricity"]"#).unwrap(),
      "0.09341233`8."
    );
    assert_eq!(
      interpret(r#"Entity["Planet", "Mars"]["SemimajorAxis"]"#).unwrap(),
      "Quantity[1.5236623099083345189`8.99956592252068, AstronomicalUnit]"
    );
    assert_eq!(
      interpret(
        r#"EntityValue[Entity["MinorPlanet", "Ceres"], "SemimajorAxis"]"#
      )
      .unwrap(),
      "Quantity[2.7666197369118376039998152928255223797`11.523565137563514, AstronomicalUnit]"
    );
    for (planet, period) in [
      ("Mercury", "87.9692571749999999962`7., Days"),
      ("Earth", "365.2563553499999999961`8., Days"),
      ("Mars", "1.8808476`8., JulianYears"),
      ("Jupiter", "11.862615`8., JulianYears"),
      ("Saturn", "29.447498`8., JulianYears"),
      ("Uranus", "84.016846`8., JulianYears"),
      ("Neptune", "164.79132`8., JulianYears"),
    ] {
      assert_eq!(
        interpret(&format!(r#"Entity["Planet", "{planet}"]["OrbitPeriod"]"#))
          .unwrap(),
        format!("Quantity[{period}]")
      );
    }
    assert_eq!(
      interpret(r#"UnitConvert[Quantity[1, "JulianYears"], "Days"]"#).unwrap(),
      "Quantity[1461/4, Days]"
    );
    assert_eq!(
      interpret(r#"Length[Entity["Planet", "Earth"]["HelioCoordinates"]]"#)
        .unwrap(),
      "3"
    );
  }
}

mod geo_styling {
  use super::*;

  /// Regression: the inert GeoStyling directive (as saved in a GeoGraphics'
  /// `GeoBackground` option) was reported as unimplemented.
  #[test]
  fn geo_styling_stays_inert_without_warning() {
    clear_state();
    assert_eq!(
      interpret(
        r#"ToString[{GeoStyling["StreetMap"], GeoStyling[Red]}, InputForm]"#
      )
      .unwrap(),
      r#"{GeoStyling["StreetMap"], GeoStyling[RGBColor[1, 0, 0]]}"#
    );
    let warnings = woxi::get_captured_warnings();
    assert!(
      !warnings.iter().any(|w| w.contains("not yet implemented")),
      "unexpected unimplemented warning: {warnings:?}"
    );
  }
}

mod star_data {
  use super::*;

  // Classic (pre-Entity) AstronomicalData star properties: plain numbers,
  // right ascension in decimal hours and declination in degrees (J2000.0,
  // Hipparcos positions).

  #[test]
  fn right_ascension_and_declination() {
    assert_eq!(
      interpret("AstronomicalData[\"Deneb\", \"RightAscension\"]").unwrap(),
      "20.690532"
    );
    assert_eq!(
      interpret("AstronomicalData[\"Deneb\", \"Declination\"]").unwrap(),
      "45.28034"
    );
    assert_eq!(
      interpret("AstronomicalData[\"Polaris\", \"Declination\"]").unwrap(),
      "89.26411"
    );
  }

  #[test]
  fn proper_bayer_flamsteed_and_hipparcos_names_agree() {
    for name in ["Deneb", "AlphaCygni", "50Cygni", "HIP102098"] {
      assert_eq!(
        interpret(&format!("AstronomicalData[\"{name}\"]")).unwrap(),
        "Deneb",
        "{name}"
      );
    }
    assert_eq!(
      interpret("AstronomicalData[\"50Cygni\", \"ApparentMagnitude\"]")
        .unwrap(),
      "1.25"
    );
  }

  #[test]
  fn traditional_names_and_superscripted_bayer_letters() {
    // Mathematica's traditional spellings resolve to the same star as the
    // IAU name or Bayer designation.
    assert_eq!(
      interpret(
        "AstronomicalData[\"Shedir\", \"HipparcosNumber\"] == \
         AstronomicalData[\"Schedar\", \"HipparcosNumber\"] == \
         AstronomicalData[\"AlphaCassiopeiae\", \"HipparcosNumber\"]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("AstronomicalData[\"Pi3Orionis\", \"Name\"]").unwrap(),
      "Tabit"
    );
  }

  #[test]
  fn naked_eye_stars_brightest_first() {
    assert_eq!(
      interpret("Take[AstronomicalData[\"NakedEyeStar\"], 6]").unwrap(),
      "{Sirius, Canopus, Arcturus, RigelKentaurusA, Vega, Capella}"
    );
    assert_eq!(
      interpret(
        "AllTrue[AstronomicalData[#, \"ApparentMagnitude\"] & /@ \
         AstronomicalData[\"NakedEyeStar\"], # <= 6.5 &]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn star_positions_to_cartesian() {
    // The unit vector of a star, the way a celestial-sphere plot uses
    // them: Polaris sits almost exactly at the north celestial pole.
    assert_eq!(
      interpret(
        "With[{ra = AstronomicalData[\"Polaris\", \"RightAscension\"], \
         dec = AstronomicalData[\"Polaris\", \"Declination\"]}, \
         Round[{Cos[15 ra Degree] Cos[dec Degree], \
         Sin[15 ra Degree] Cos[dec Degree], Sin[dec Degree]}, 0.01]]"
      )
      .unwrap(),
      "{0.01, 0.01, 1.}"
    );
  }

  #[test]
  fn unknown_star_or_property_stays_unevaluated() {
    assert_eq!(
      interpret("AstronomicalData[\"NoSuchStar\", \"Declination\"]").unwrap(),
      "AstronomicalData[NoSuchStar, Declination]"
    );
    assert_eq!(
      interpret("AstronomicalData[\"Deneb\", \"NoSuchProperty\"]").unwrap(),
      "AstronomicalData[Deneb, NoSuchProperty]"
    );
    assert_eq!(
      interpret("AstronomicalData[\"HIP0\"]").unwrap(),
      "AstronomicalData[HIP0]"
    );
  }
}

mod entity_property_qualifiers {
  use super::*;

  /// The coordinates of a planet at `date` are within 0.003 AU of
  /// wolframscript's, which is what the two-body model reaches.
  fn assert_position(code: &str, reference: &str) {
    clear_state();
    assert_eq!(
      interpret(&format!(
        r#"Max[Abs[QuantityMagnitude[{code}, "AstronomicalUnit"] - {reference}]] < 0.003"#
      ))
      .unwrap(),
      "True",
      "{code}"
    );
  }

  #[test]
  fn date_of_helio_coordinates() {
    let property = |date: &str| {
      format!(
        r#"EntityProperty["Planet", "HelioCoordinates", {{"Date" -> DateObject[{date}]}}]"#
      )
    };
    let jupiter = r#"Entity["Planet", "Jupiter"]"#;
    let mars = r#"Entity["Planet", "Mars"]"#;
    let mars_reference = "{1.104241910706717, -0.8344819613359566, -0.0446297}";
    assert_position(
      &format!("EntityValue[{jupiter}, {}]", property("{2024, 4, 17}")),
      "{2.838121806698639, 4.125350737694586, -0.08086764579685322}",
    );
    assert_position(
      &format!("EntityValue[{jupiter}, {}]", property("{2020, 1, 1}")),
      "{0.5515135698271783, -5.198395303037579, 0.009596212539045641}",
    );
    assert_position(
      &format!("{mars}[{}]", property("{2024, 4, 17}")),
      mars_reference,
    );
    assert_position(
      &format!(
        "EntityValue[{mars}, {}]",
        property("{2024, 4, 17, 6, 0, 0}, TimeZone -> 6")
      ),
      mars_reference,
    );
  }

  #[test]
  fn time_zone_of_a_date() {
    clear_state();
    let at = |date: &str| {
      interpret(&format!(
        r#"EntityValue[Entity["Planet", "Mars"], EntityProperty["Planet", "HelioCoordinates", {{"Date" -> DateObject[{date}]}}]]"#
      ))
      .unwrap()
    };
    assert_eq!(
      at("{2024, 4, 17, 6, 0, 0}, TimeZone -> 6"),
      at("{2024, 4, 17, 0, 0, 0}, TimeZone -> 0")
    );
    assert_ne!(
      at("{2024, 4, 17, 6, 0, 0}, TimeZone -> 6"),
      at("{2024, 4, 17, 6, 0, 0}, TimeZone -> 0")
    );
  }

  #[test]
  fn qualifiers_are_never_dropped() {
    for (code, expected) in [
      // Only the current figure is known here.
      (
        r#"EntityValue[Entity["Country", "Japan"], EntityProperty["Country", "Population", {"Date" -> DateObject[{1500}]}]]"#,
        "Missing[NotAvailable]",
      ),
      (
        r#"EntityValue[Entity["Country", "Japan"], EntityProperty["Country", "Population", {"Foo" -> 3}]]"#,
        "Missing[UnknownProperty, {Country, Population, {Foo -> 3}}]",
      ),
      (
        r#"EntityValue[Entity["Planet", "Mars"], EntityProperty["Planet", "OrbitPeriod", {"Date" -> DateObject[{2024, 4, 17}]}]]"#,
        "Missing[UnknownProperty, {Planet, OrbitPeriod, {Date -> DateObject[{2024, 4, 17}, Day]}}]",
      ),
      (
        r#"EntityValue[Entity["Planet", "Mars"], EntityProperty["Planet", "OrbitPeriod", {}]]"#,
        "Quantity[1.8808476`8., JulianYears]",
      ),
    ] {
      clear_state();
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }
}

mod astronomical_classes {
  use super::*;

  fn eval(code: &str) -> String {
    interpret(code).unwrap()
  }

  #[test]
  fn classes_list_their_objects() {
    assert_eq!(
      eval("AstronomicalData[\"Classes\"]"),
      "{DwarfPlanet, NakedEyeStar, Planet, PlanetaryMoon, StarBrightest10, \
       StarBrightest100}"
    );
    assert_eq!(
      eval("AstronomicalData[\"Planet\"]"),
      "{Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune}"
    );
    assert_eq!(
      eval("AstronomicalData[\"StarBrightest10\"]"),
      "{Sun, Sirius, Canopus, Arcturus, RigelKentaurusA, Vega, Capella, \
       Rigel, Procyon, Betelgeuse}"
    );
    assert_eq!(
      eval("Length[AstronomicalData[\"StarBrightest100\"]]"),
      "100"
    );
    assert_eq!(
      eval("Take[AstronomicalData[\"PlanetaryMoon\"], 5]"),
      "{Moon, Phobos, Deimos, Metis, Adrastea}"
    );
  }

  /// Every property a class lists has a value (possibly `Missing`) for each
  /// of its objects, and every class is non-empty.
  #[test]
  fn listed_properties_evaluate_for_every_object() {
    assert_eq!(
      eval(
        "AllTrue[{\"Planet\", \"DwarfPlanet\", \"StarBrightest10\"}, \
         Function[c, FreeQ[Outer[AstronomicalData, AstronomicalData[c], \
         AstronomicalData[c, \"Properties\"]], AstronomicalData]]]"
      ),
      "True"
    );
    assert_eq!(
      eval(
        "SubsetQ[AstronomicalData[\"Properties\"], \
         AstronomicalData[\"PlanetaryMoon\", \"Properties\"]]"
      ),
      "True"
    );
    assert_eq!(
      eval(
        "AstronomicalData[\"Mars\", \"Properties\"] === \
         AstronomicalData[\"Planet\", \"Properties\"]"
      ),
      "True"
    );
  }

  #[test]
  fn physical_properties_are_si_quantities() {
    assert_eq!(
      eval("AstronomicalData[\"Jupiter\", \"Gravity\"]"),
      "Quantity[24.79, Meters/Seconds^2]"
    );
    assert_eq!(
      eval("AstronomicalData[\"Earth\", \"Radius\"]"),
      eval("Quantity[6371008.4, \"Meters\"]")
    );
    assert_eq!(
      eval(
        "AstronomicalData[\"Earth\", \"Diameter\"] == \
         2 AstronomicalData[\"Earth\", \"Radius\"]"
      ),
      "True"
    );
  }

  /// The tabulated gravity and density agree with mass and radius.
  #[test]
  fn moon_properties_are_consistent() {
    assert_eq!(
      eval(
        "With[{m = QuantityMagnitude[AstronomicalData[\"Titan\", \"Mass\"]], \
         r = QuantityMagnitude[AstronomicalData[\"Titan\", \"Radius\"]]}, \
         {Abs[6.6743*^-11 m/r^2/QuantityMagnitude[AstronomicalData[\"Titan\", \
         \"Gravity\"]] - 1] < 0.001, Abs[m/(4/3 Pi r^3)/QuantityMagnitude[\
         AstronomicalData[\"Titan\", \"Density\"]] - 1] < 0.001}]"
      ),
      "{True, True}"
    );
  }

  #[test]
  fn satellites_from_the_closest_outward() {
    assert_eq!(
      eval(
        "AstronomicalData[#, \"Satellites\"] & /@ {\"Venus\", \"Earth\", \"Mars\"}"
      ),
      "{{}, {Moon}, {Phobos, Deimos}}"
    );
    assert_eq!(
      eval("Take[AstronomicalData[\"Jupiter\", \"Satellites\"], 8]"),
      "{Metis, Adrastea, Amalthea, Thebe, Io, Europa, Ganymede, Callisto}"
    );
    assert_eq!(
      eval("AstronomicalData[\"Titan\", \"OrbitCenter\"]"),
      "Saturn"
    );
  }

  /// Atlas is a moon of Saturn and a star of the Pleiades: the moon has the
  /// name, and the star is listed and found under its designation.
  #[test]
  fn a_name_shared_by_a_moon_and_a_star_is_the_moons() {
    assert_eq!(
      eval("AstronomicalData[\"Atlas\", \"OrbitCenter\"]"),
      "Saturn"
    );
    assert_eq!(eval("AstronomicalData[\"27Tauri\"]"), "27Tauri");
    assert_eq!(
      eval("MemberQ[AstronomicalData[\"NakedEyeStar\"], \"Atlas\"]"),
      "False"
    );
  }

  /// A provisional designation is addressed run together and written with
  /// its slash and blanks.
  #[test]
  fn names_and_missing_values() {
    assert_eq!(
      eval("AstronomicalData[\"S2003J2\", \"Name\"]"),
      "S/2003 J 2"
    );
    assert_eq!(eval("AstronomicalData[\"S/2003 J 2\"]"), "S2003J2");
    assert_eq!(
      eval("AstronomicalData[\"RigelKentaurusA\", \"Name\"]"),
      "Rigel Kentaurus A"
    );
    assert_eq!(
      eval("AstronomicalData[\"S2003J2\", \"Mass\"]"),
      "Missing[NotAvailable]"
    );
    assert_eq!(
      eval("AstronomicalData[\"Mars\", \"NoSuchProperty\"]"),
      "AstronomicalData[Mars, NoSuchProperty]"
    );
  }

  #[test]
  fn constellations_from_designations() {
    assert_eq!(
      eval(
        "AstronomicalData[#, \"Constellation\"] & /@ {\"Sirius\", \
         \"Procyon\", \"Vega\", \"RigelKentaurusA\", \"Capella\"}"
      ),
      "{CanisMajor, CanisMinor, Lyra, Centaurus, Auriga}"
    );
    // The Sun is always in one of the 13 constellations of the ecliptic.
    assert_eq!(
      eval(
        "MemberQ[{\"Aries\", \"Taurus\", \"Gemini\", \"Cancer\", \"Leo\", \
         \"Virgo\", \"Libra\", \"Scorpius\", \"Ophiuchus\", \"Sagittarius\", \
         \"Capricornus\", \"Aquarius\", \"Pisces\"}, \
         AstronomicalData[\"Sun\", \"Constellation\"]]"
      ),
      "True"
    );
  }

  #[test]
  fn pictures_are_images() {
    assert_eq!(
      eval(
        "Union[ImageDimensions[AstronomicalData[#, \"Image\"]] & /@ \
         AstronomicalData[\"Planet\"]]"
      ),
      "{{120, 120}}"
    );
  }
}

mod formatted_grid_cells {
  use super::*;

  fn svg_width(code: &str) -> f64 {
    let svg = interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap();
    let start = svg.find("width=\"").unwrap() + 7;
    svg[start..].split('"').next().unwrap().parse().unwrap()
  }

  /// A number format around a picture leaves the picture: it used to print
  /// `-Image-`.
  #[test]
  fn number_form_of_an_image_draws_the_image() {
    for form in ["NumberForm", "PaddedForm"] {
      for cell in [
        format!("{form}[Image[{{{{0, 1}}, {{1, 0}}}}], {{4, 2}}]"),
        format!("Text[{form}[Image[{{{{0, 1}}, {{1, 0}}}}], {{4, 2}}]]"),
      ] {
        for code in [cell.clone(), format!("Grid[{{{{\"a\", {cell}}}}}]")] {
          let svg =
            interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap();
          assert!(svg.contains("<image"), "{code}");
          assert!(!svg.contains("-Image-"), "{code}");
        }
      }
    }
  }

  /// Each number of a formatted list raises its own exponent; the exponents
  /// used to be printed in front of the list.
  #[test]
  fn number_form_of_a_list_in_scientific_notation() {
    for code in [
      "Text[NumberForm[{1.234*^9, 2.5, -5.678*^10}, {4, 2}]]",
      "Grid[{{\"a\", Text[NumberForm[{1.234*^9, 2.5, -5.678*^10}, {4, 2}]]}}]",
    ] {
      let svg = interpret(&format!("ExportString[{code}, \"SVG\"]")).unwrap();
      let raised = |e: &str| {
        format!(
          "10<tspan baseline-shift=\"super\" font-size=\"70%\">{e}</tspan>"
        )
      };
      assert!(svg.contains(&format!("{{1.23 × {}", raised("9"))), "{code}");
      assert!(
        svg.contains(&format!(", 2.50, -5.68 × {}}}", raised("10"))),
        "{code}"
      );
    }
  }

  /// The column is as wide as the typeset `3.70 m/s²`, not as the source
  /// text of its `NumberForm[Quantity[…], …]`.
  #[test]
  fn formatted_quantity_column_is_as_wide_as_its_text() {
    let quantity = "Quantity[3.71, \"Meters\"/\"Seconds\"^2]";
    assert_eq!(
      svg_width(&format!("Grid[{{{{NumberForm[{quantity}, {{4, 2}}]}}}}]")),
      svg_width(&format!("Grid[{{{{{quantity}}}}}]"))
    );
  }
}
