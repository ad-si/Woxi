use super::*;

// ─── Construction ───────────────────────────────────────────────────────────

#[test]
fn quantity_two_args() {
  assert_eq!(
    interpret("Quantity[3, \"Meters\"]").unwrap(),
    "Quantity[3, Meters]"
  );
}

#[test]
fn quantity_one_arg() {
  assert_eq!(
    interpret("Quantity[\"Meters\"]").unwrap(),
    "Quantity[1, Meters]"
  );
}

#[test]
fn quantity_one_numeric_arg_is_unkunit() {
  // A bare number is not a valid unit: Quantity[2] must stay unevaluated and
  // emit Quantity::unkunit (NOT become Quantity[1, 2]).
  assert_eq!(interpret("Quantity[2]").unwrap(), "Quantity[2]");
  assert_eq!(interpret("Quantity[2.5]").unwrap(), "Quantity[2.5]");
  let r = interpret_with_stdout("Quantity[2]").unwrap();
  assert_eq!(r.result, "Quantity[2]");
  assert!(
    r.warnings.iter().any(|w| w.contains(
      "Quantity::unkunit: Unable to interpret unit specification 2."
    )),
    "expected unkunit message, got: {:?}",
    r.warnings
  );
}

#[test]
fn quantity_zero_magnitude() {
  assert_eq!(
    interpret("Quantity[0, \"Meters\"]").unwrap(),
    "Quantity[0, Meters]"
  );
}

#[test]
fn quantity_rational_magnitude() {
  assert_eq!(
    interpret("Quantity[1/3, \"Meters\"]").unwrap(),
    "Quantity[1/3, Meters]"
  );
}

#[test]
fn quantity_real_magnitude() {
  assert_eq!(
    interpret("Quantity[2.5, \"Meters\"]").unwrap(),
    "Quantity[2.5, Meters]"
  );
}

#[test]
fn quantity_unit_normalized_to_identifier() {
  // Unit name is shown as an identifier (without quotes) in output
  let result = interpret("Quantity[1, \"Kilometers\"]").unwrap();
  assert!(result.contains("Kilometers"));
}

// ─── Lowercase unit names ───────────────────────────────────────────────────

#[test]
fn quantity_lowercase_days() {
  assert_eq!(
    interpret("Quantity[7, \"days\"]").unwrap(),
    "Quantity[7, Days]"
  );
}

#[test]
fn quantity_lowercase_weeks() {
  assert_eq!(
    interpret("Quantity[2, \"weeks\"]").unwrap(),
    "Quantity[2, Weeks]"
  );
}

#[test]
fn quantity_lowercase_addition() {
  assert_eq!(
    interpret("Quantity[7, \"days\"] + Quantity[2, \"weeks\"]").unwrap(),
    "Quantity[21, Days]"
  );
}

#[test]
fn quantity_lowercase_meters() {
  assert_eq!(
    interpret("Quantity[5, \"meters\"]").unwrap(),
    "Quantity[5, Meters]"
  );
}

#[test]
fn quantity_lowercase_kilometers() {
  // Adding km + m picks the smaller unit (meters) to match Mathematica.
  assert_eq!(
    interpret("Quantity[1, \"kilometers\"] + Quantity[500, \"meters\"]")
      .unwrap(),
    "Quantity[1500, Meters]"
  );
}

#[test]
fn quantity_lowercase_hours_minutes() {
  // Adding hours + minutes picks the smaller unit (minutes).
  assert_eq!(
    interpret("Quantity[3, \"hours\"] + Quantity[30, \"minutes\"]").unwrap(),
    "Quantity[210, Minutes]"
  );
}

// ─── Compound units ─────────────────────────────────────────────────────────

#[test]
fn quantity_compound_divide_unit() {
  assert_eq!(
    interpret("Quantity[60, \"Miles\"/\"Hours\"]").unwrap(),
    "Quantity[60, Miles/Hours]"
  );
}

#[test]
fn quantity_compound_power_unit() {
  assert_eq!(
    interpret("Quantity[1, \"Meters\"/\"Seconds\"^2]").unwrap(),
    "Quantity[1, Meters/Seconds^2]"
  );
}

// ─── Same-unit addition ─────────────────────────────────────────────────────

#[test]
fn quantity_add_same_unit() {
  assert_eq!(
    interpret("Quantity[3, \"Meters\"] + Quantity[2, \"Meters\"]").unwrap(),
    "Quantity[5, Meters]"
  );
}

#[test]
fn quantity_subtract_same_unit() {
  assert_eq!(
    interpret("Quantity[3, \"Meters\"] - Quantity[1, \"Meters\"]").unwrap(),
    "Quantity[2, Meters]"
  );
}

// ─── Cross-unit addition ────────────────────────────────────────────────────

#[test]
fn quantity_add_compatible_units() {
  assert_eq!(
    interpret("Quantity[3, \"Meters\"] + Quantity[2, \"Kilometers\"]").unwrap(),
    "Quantity[2003, Meters]"
  );
}

#[test]
fn quantity_add_picks_smaller_unit_order_independent() {
  // Result unit is picked by SI scale, not argument order: meter + cm = cm.
  assert_eq!(
    interpret("Quantity[6, \"meter\"] + Quantity[3, \"centimeter\"]").unwrap(),
    "Quantity[603, Centimeters]"
  );
  assert_eq!(
    interpret("Quantity[3, \"centimeter\"] + Quantity[6, \"meter\"]").unwrap(),
    "Quantity[603, Centimeters]"
  );
}

#[test]
fn quantity_add_picks_smaller_unit_gram_vs_kilogram() {
  assert_eq!(
    interpret("Quantity[1, \"kilogram\"] + Quantity[500, \"gram\"]").unwrap(),
    "Quantity[1500, Grams]"
  );
}

#[test]
fn quantity_add_incompatible_units_canonically_ordered() {
  // Incompatible units stay unevaluated inside Plus, but the operands are
  // sorted canonically (magnitude first): 3 < 6 ⇒ Seconds precedes Meters.
  assert_eq!(
    interpret("Quantity[6, \"meter\"] + Quantity[3, \"second\"]").unwrap(),
    "Quantity[3, Seconds] + Quantity[6, Meters]"
  );
  assert_eq!(
    interpret("Quantity[3, \"seconds\"] + Quantity[6, \"meters\"]").unwrap(),
    "Quantity[3, Seconds] + Quantity[6, Meters]"
  );
}

#[test]
fn quantity_add_incompatible_units() {
  // Should return unevaluated (plus an error message on stderr)
  let result =
    interpret("Quantity[3, \"Meters\"] + Quantity[2, \"Seconds\"]").unwrap();
  assert!(result.contains("Quantity"));
  assert!(result.contains("Plus") || result.contains('+'));
}

// ─── Mixed addition (Quantity + number) ─────────────────────────────────────

#[test]
fn quantity_add_with_number() {
  let result = interpret("Quantity[3, \"Meters\"] + 5").unwrap();
  assert_eq!(result, "5 + Quantity[3, Meters]");
}

/// An exact 0 is the identity of Plus whatever the unit, so a running sum
/// that starts from 0 keeps its Quantity.
#[test]
fn quantity_plus_exact_zero() {
  assert_eq!(
    interpret("Quantity[3, \"Meters\"] + 0").unwrap(),
    "Quantity[3, Meters]"
  );
  assert_eq!(
    interpret("0 + Quantity[2.5, \"USDollars\"/\"Years\"]").unwrap(),
    "Quantity[2.5, USDollars/Years]"
  );
  assert_eq!(
    interpret("Total[{0, Quantity[1, \"Meters\"], Quantity[2, \"Meters\"]}]")
      .unwrap(),
    "Quantity[3, Meters]"
  );
  assert_eq!(
    interpret("x + 0 + Quantity[3, \"Meters\"]").unwrap(),
    "x + Quantity[3, Meters]"
  );
}

/// A dimensioned Quantity does not compare with a number, not even 0:
/// wolframscript leaves the comparison unevaluated, so a sort by `>` keeps
/// such a pair in place.
#[test]
fn quantity_does_not_compare_with_a_number() {
  assert_eq!(
    interpret("Quantity[3, \"Meters\"] > 0").unwrap(),
    "Quantity[3, Meters] > 0"
  );
  assert_eq!(
    interpret("0 < Quantity[2, \"Seconds\"]").unwrap(),
    "0 < Quantity[2, Seconds]"
  );
  assert_eq!(
    interpret(
      "Sort[{Quantity[2., \"Meters\"], 0, Quantity[5., \"Meters\"]}, #1 > #2 &]"
    )
    .unwrap(),
    "{Quantity[2., Meters], 0, Quantity[5., Meters]}"
  );
  assert_eq!(
    interpret("Quantity[3, \"Meters\"] > 1").unwrap(),
    "Quantity[3, Meters] > 1"
  );
}

/// A dimensionless Quantity is the number it stands for.
#[test]
fn dimensionless_quantity_compares_with_a_number() {
  assert_eq!(
    interpret(
      "{Quantity[1, \"Percent\"] < 1/2, Quantity[50, \"Percent\"] == 0.5, \
       1/100 == Quantity[1, \"Percent\"], Quantity[1, \"Percent\"] > 0, \
       Quantity[1, \"Percent\"] != 1/100}"
    )
    .unwrap(),
    "{True, True, True, True, False}"
  );
}

/// Next to plain numbers, a dimensionless Quantity joins their sum as the
/// number it stands for; with only quantities (or symbols) it stays one.
#[test]
fn dimensionless_quantity_adds_to_a_number() {
  assert_eq!(
    interpret(
      "{1 - Quantity[25, \"Percent\"], 1 - Quantity[0, \"Percent\"], \
       Quantity[50, \"Percent\"] + 0.5, \
       Quantity[50, \"Percent\"] + Quantity[10, \"Percent\"], \
       x + Quantity[50, \"Percent\"], 1 + Quantity[2, \"Meters\"]}"
    )
    .unwrap(),
    "{3/4, 1, 1., Quantity[60, Percent], x + Quantity[50, Percent], \
     1 + Quantity[2, Meters]}"
  );
}

// ─── Scalar multiplication ──────────────────────────────────────────────────

#[test]
fn quantity_multiply_by_scalar() {
  assert_eq!(
    interpret("Quantity[3, \"Meters\"] * 5").unwrap(),
    "Quantity[15, Meters]"
  );
}

#[test]
fn quantity_scalar_times_quantity() {
  assert_eq!(
    interpret("2 * Quantity[3, \"Meters\"]").unwrap(),
    "Quantity[6, Meters]"
  );
}

// ─── Quantity × Quantity ────────────────────────────────────────────────────

#[test]
fn quantity_multiply_different_units() {
  assert_eq!(
    interpret("Quantity[3, \"Meters\"] * Quantity[2, \"Seconds\"]").unwrap(),
    "Quantity[6, Meters*Seconds]"
  );
}

// The factors of a compound product unit are ordered alphabetically by name,
// matching wolframscript (e.g. Watts*Hours displays as Hours*Watts),
// independent of the operand order.
#[test]
fn quantity_multiply_alphabetical_unit_order() {
  assert_eq!(
    interpret("Quantity[100, \"Watts\"] * Quantity[2, \"Hours\"]").unwrap(),
    "Quantity[200, Hours*Watts]"
  );
  assert_eq!(
    interpret("Quantity[1, \"Hours\"] * Quantity[1, \"Watts\"]").unwrap(),
    "Quantity[1, Hours*Watts]"
  );
  assert_eq!(
    interpret("Quantity[1, \"Volts\"] * Quantity[1, \"Amperes\"]").unwrap(),
    "Quantity[1, Amperes*Volts]"
  );
}

// ─── Unary functions thread through the magnitude ───────────────────────────

// Abs/Floor/Ceiling/Round/IntegerPart/Re/Im/Conjugate apply to the magnitude
// and keep the unit; Sign reduces to the dimensionless sign.
#[test]
fn quantity_unary_keeps_unit() {
  assert_eq!(
    interpret("Abs[Quantity[-5, \"Meters\"]]").unwrap(),
    "Quantity[5, Meters]"
  );
  assert_eq!(
    interpret("Floor[Quantity[5.7, \"Meters\"]]").unwrap(),
    "Quantity[5, Meters]"
  );
  assert_eq!(
    interpret("Ceiling[Quantity[5.2, \"Meters\"]]").unwrap(),
    "Quantity[6, Meters]"
  );
  assert_eq!(
    interpret("Round[Quantity[5.6, \"Meters\"]]").unwrap(),
    "Quantity[6, Meters]"
  );
  assert_eq!(
    interpret("IntegerPart[Quantity[5.7, \"Meters\"]]").unwrap(),
    "Quantity[5, Meters]"
  );
  // Abs of a complex magnitude collapses to its modulus, keeping the unit.
  assert_eq!(
    interpret("Abs[Quantity[3 - 4 I, \"Meters\"]]").unwrap(),
    "Quantity[5, Meters]"
  );
}

#[test]
fn quantity_sign_is_dimensionless() {
  assert_eq!(interpret("Sign[Quantity[-5, \"Meters\"]]").unwrap(), "-1");
  assert_eq!(interpret("Sign[Quantity[5, \"Meters\"]]").unwrap(), "1");
}

// Mod over two compatible quantities converts the dividend to the divisor's
// unit, takes the modulus, and returns the result in the divisor's unit.
#[test]
fn quantity_mod_same_unit() {
  assert_eq!(
    interpret("Mod[Quantity[7, \"Meters\"], Quantity[3, \"Meters\"]]").unwrap(),
    "Quantity[1, Meters]"
  );
  // Wolfram's Mod is non-negative.
  assert_eq!(
    interpret("Mod[Quantity[-7, \"Meters\"], Quantity[3, \"Meters\"]]")
      .unwrap(),
    "Quantity[2, Meters]"
  );
}

#[test]
fn quantity_mod_converts_to_divisor_unit() {
  // 7 m = 700 cm; 700 mod 300 = 100, returned in centimeters.
  assert_eq!(
    interpret("Mod[Quantity[7, \"Meters\"], Quantity[300, \"Centimeters\"]]")
      .unwrap(),
    "Quantity[100, Centimeters]"
  );
}

#[test]
fn quantity_mod_incompatible_units_unevaluated() {
  assert_eq!(
    interpret("Mod[Quantity[7, \"Meters\"], Quantity[2, \"Seconds\"]]")
      .unwrap(),
    "Mod[Quantity[7, Meters], Quantity[2, Seconds]]"
  );
}

// Sign predicates test the magnitude and return a Boolean.
#[test]
fn quantity_sign_predicates() {
  assert_eq!(
    interpret("Positive[Quantity[5, \"Meters\"]]").unwrap(),
    "True"
  );
  assert_eq!(
    interpret("Positive[Quantity[-5, \"Meters\"]]").unwrap(),
    "False"
  );
  assert_eq!(
    interpret("Negative[Quantity[-3, \"Meters\"]]").unwrap(),
    "True"
  );
  assert_eq!(
    interpret("NonNegative[Quantity[0, \"Meters\"]]").unwrap(),
    "True"
  );
  assert_eq!(
    interpret("NonPositive[Quantity[-1, \"Meters\"]]").unwrap(),
    "True"
  );
}

// Max/Min over quantities compare magnitudes after unit conversion and return
// the winning quantity in its original unit.
#[test]
fn quantity_max_min_same_unit() {
  assert_eq!(
    interpret("Max[Quantity[1, \"Meters\"], Quantity[2, \"Meters\"]]").unwrap(),
    "Quantity[2, Meters]"
  );
  assert_eq!(
    interpret("Min[Quantity[1, \"Meters\"], Quantity[2, \"Meters\"]]").unwrap(),
    "Quantity[1, Meters]"
  );
  // List argument form.
  assert_eq!(
    interpret("Max[{Quantity[1, \"Meters\"], Quantity[2, \"Meters\"]}]")
      .unwrap(),
    "Quantity[2, Meters]"
  );
}

#[test]
fn quantity_max_min_mixed_units() {
  // 1 m > 50 cm, returned in its original unit.
  assert_eq!(
    interpret("Max[Quantity[1, \"Meters\"], Quantity[50, \"Centimeters\"]]")
      .unwrap(),
    "Quantity[1, Meters]"
  );
  assert_eq!(
    interpret("Min[Quantity[1, \"Meters\"], Quantity[50, \"Centimeters\"]]")
      .unwrap(),
    "Quantity[50, Centimeters]"
  );
}

#[test]
fn quantity_max_incompatible_units_unevaluated() {
  // Length vs time cannot be compared, so the call stays unevaluated.
  assert_eq!(
    interpret("Max[Quantity[1, \"Meters\"], Quantity[2, \"Seconds\"]]")
      .unwrap(),
    "Max[Quantity[1, Meters], Quantity[2, Seconds]]"
  );
}

// ─── Division ───────────────────────────────────────────────────────────────

#[test]
fn quantity_divide_different_units() {
  assert_eq!(
    interpret("Quantity[10, \"Meters\"] / Quantity[2, \"Seconds\"]").unwrap(),
    "Quantity[5, Meters/Seconds]"
  );
}

#[test]
fn quantity_divide_same_units() {
  assert_eq!(
    interpret("Quantity[10, \"Meters\"] / Quantity[2, \"Meters\"]").unwrap(),
    "5"
  );
}

#[test]
fn quantity_divide_by_scalar() {
  assert_eq!(
    interpret("Quantity[10, \"Meters\"] / 2").unwrap(),
    "Quantity[5, Meters]"
  );
}

// ─── Power ──────────────────────────────────────────────────────────────────

#[test]
fn quantity_power() {
  assert_eq!(
    interpret("Quantity[3, \"Meters\"]^2").unwrap(),
    "Quantity[9, Meters^2]"
  );
}

// ─── QuantityMagnitude ──────────────────────────────────────────────────────

#[test]
fn quantity_magnitude_basic() {
  assert_eq!(
    interpret("QuantityMagnitude[Quantity[5, \"Meters\"]]").unwrap(),
    "5"
  );
}

#[test]
fn quantity_magnitude_with_conversion() {
  assert_eq!(
    interpret("QuantityMagnitude[Quantity[1, \"Kilometers\"], \"Meters\"]")
      .unwrap(),
    "1000"
  );
}

#[test]
fn quantity_magnitude_of_plain_number() {
  assert_eq!(interpret("QuantityMagnitude[0.1]").unwrap(), "0.1");
  assert_eq!(interpret("QuantityMagnitude[7]").unwrap(), "7");
  assert_eq!(interpret("QuantityMagnitude[3/4]").unwrap(), "3/4");
  assert_eq!(interpret("QuantityMagnitude[1.0] - 0.05").unwrap(), "0.95");
  assert_eq!(
    interpret("QuantityMagnitude[{1, 2.5}]").unwrap(),
    "{1, 2.5}"
  );
}

// ─── QuantityUnit ───────────────────────────────────────────────────────────

#[test]
fn quantity_unit_basic() {
  assert_eq!(
    interpret("QuantityUnit[Quantity[5, \"Meters\"]]").unwrap(),
    "Meters"
  );
}

// ─── QuantityQ ──────────────────────────────────────────────────────────────

#[test]
fn quantity_q_true() {
  assert_eq!(
    interpret("QuantityQ[Quantity[5, \"Meters\"]]").unwrap(),
    "True"
  );
}

#[test]
fn quantity_q_false() {
  assert_eq!(interpret("QuantityQ[5]").unwrap(), "False");
}

#[test]
fn quantity_q_unknown_unit_false() {
  // 'Maters' isn't a known unit, so Quantity[3, "Maters"] fails QuantityQ —
  // matching wolframscript's stricter behavior.
  assert_eq!(
    interpret(r#"QuantityQ[Quantity[3, "Maters"]]"#).unwrap(),
    "False"
  );
}

#[test]
fn quantity_q_count_percent_and_money_units() {
  assert_eq!(
    interpret(
      r#"QuantityQ /@ {Quantity[3, "People"], Quantity[3, "Percent"], Quantity[3, "USDollars"], Quantity[3, "People"/"Kilometers"^2]}"#
    )
    .unwrap(),
    "{True, True, True, True}"
  );
  assert_eq!(
    interpret(r#"UnitDimensions /@ {"People", "USDollars", "Percent"}"#)
      .unwrap(),
    "{{{PersonUnit, 1}}, {{MoneyUnit, 1}}, {}}"
  );
  assert_eq!(
    interpret(r#"UnitConvert[Quantity[50, "Percent"]]"#).unwrap(),
    "1/2"
  );
  assert_eq!(
    interpret(r#"UnitConvert[Quantity[3, "Meters"/"Kilometers"]]"#).unwrap(),
    "3/1000"
  );
}

/// Any SI prefix on an SI unit is a known unit; non-SI units only take
/// the prefixes Wolfram lists for them (`Picofeet` is not a unit).
#[test]
fn si_prefixed_units() {
  assert_eq!(
    interpret(
      r#"KnownUnitQ /@ {"Picometers", "Gigawatts", "Kiloelectronvolts", "Femtoseconds", "Picofeet", "PicoMeters"}"#
    )
    .unwrap(),
    "{True, True, True, True, False, False}"
  );
  assert_eq!(
    interpret(r#"UnitConvert[Quantity[3, "Picometers"]]"#).unwrap(),
    "Quantity[3/1000000000000, Meters]"
  );
  assert_eq!(
    interpret(r#"UnitConvert[Quantity[1, "Picometers"], "Nanometers"]"#)
      .unwrap(),
    "Quantity[1/1000, Nanometers]"
  );
  assert_eq!(
    interpret(r#"UnitConvert[Quantity[5, "Kiloelectronvolts"]]"#).unwrap(),
    "Quantity[801088317/1000000000000000000000000, (Kilograms*Meters^2)/Seconds^2]"
  );
}

#[test]
fn quantity_q_compound_known_unit_true() {
  assert_eq!(
    interpret(r#"QuantityQ[Quantity[3, "Meters"/"Seconds"]]"#).unwrap(),
    "True"
  );
}

#[test]
fn quantity_q_bare_identifier_unit_false() {
  // Bare symbols (not strings) are not valid unit specifications in Wolfram —
  // Quantity[2, Second] stays unevaluated and QuantityQ returns False.
  assert_eq!(
    interpret("QuantityQ[Quantity[2, Second]]").unwrap(),
    "False"
  );
  assert_eq!(
    interpret("QuantityQ[Quantity[2, Seconds]]").unwrap(),
    "False"
  );
  assert_eq!(
    interpret("QuantityQ[Quantity[2, Meters]]").unwrap(),
    "False"
  );
}

#[test]
fn quantity_bare_identifier_unit_preserved() {
  // Bare identifiers should be preserved as-is, not coerced to canonical strings.
  assert_eq!(
    interpret("Quantity[2, Second]").unwrap(),
    "Quantity[2, Second]"
  );
  assert_eq!(
    interpret("Quantity[2, Meters]").unwrap(),
    "Quantity[2, Meters]"
  );
}

// ─── CompatibleUnitQ ────────────────────────────────────────────────────────

#[test]
fn compatible_unit_q_true() {
  assert_eq!(
    interpret(
      "CompatibleUnitQ[Quantity[1, \"Meters\"], Quantity[1, \"Kilometers\"]]"
    )
    .unwrap(),
    "True"
  );
}

#[test]
fn compatible_unit_q_false() {
  assert_eq!(
    interpret(
      "CompatibleUnitQ[Quantity[1, \"Meters\"], Quantity[1, \"Seconds\"]]"
    )
    .unwrap(),
    "False"
  );
}

// ─── UnitConvert ────────────────────────────────────────────────────────────

#[test]
fn unit_convert_km_to_m() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Kilometers\"], \"Meters\"]").unwrap(),
    "Quantity[1000, Meters]"
  );
}

// More time / mass / length units with exact SI definitions. Note Decade and
// Century use the Gregorian year, not the 365-day "Years" unit, and Month is a
// 365-day year / 12.
#[test]
fn more_si_units() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Fortnights\"], \"Days\"]").unwrap(),
    "Quantity[14, Days]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Months\"], \"Seconds\"]").unwrap(),
    "Quantity[2628000, Seconds]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Decades\"], \"Years\"]").unwrap(),
    "Quantity[146097/14600, Years]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Chains\"], \"Feet\"]").unwrap(),
    "Quantity[66, Feet]"
  );
  // A stone is 14 pounds.
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Stones\"], \"Pounds\"]").unwrap(),
    "Quantity[14, Pounds]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Slugs\"], \"Kilograms\"]").unwrap(),
    "Quantity[8896443230521/609600000000, Kilograms]"
  );
}

// Information units (Bytes / Bits): decimal prefixes are powers of 1000,
// binary prefixes (Kibi-, …) powers of 1024, and a Byte is 8 Bits. The SI base
// is the Bit (matching wolframscript), so a bare UnitConvert lands on Bits.
#[test]
fn information_units() {
  // Previously Bytes and Kilobytes were treated as incompatible.
  assert_eq!(
    interpret("Quantity[1, \"Bytes\"] + Quantity[1, \"Kilobytes\"]").unwrap(),
    "Quantity[1001, Bytes]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Kilobytes\"], \"Bytes\"]").unwrap(),
    "Quantity[1000, Bytes]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Megabytes\"], \"Bytes\"]").unwrap(),
    "Quantity[1000000, Bytes]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Kibibytes\"], \"Bytes\"]").unwrap(),
    "Quantity[1024, Bytes]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Bits\"], \"Bytes\"]").unwrap(),
    "Quantity[1/8, Bytes]"
  );
  // Bare UnitConvert lands on the SI base, Bits (1 Byte = 8 Bits).
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Bytes\"]]").unwrap(),
    "Quantity[8, Bits]"
  );
  assert_eq!(
    interpret(
      "CompatibleUnitQ[Quantity[1, \"Bytes\"], Quantity[1, \"Kilobytes\"]]"
    )
    .unwrap(),
    "True"
  );
}

// Additional mass / force / power / time units with exact SI definitions.
#[test]
fn misc_si_units() {
  // 1 carat = 0.2 g.
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Carats\"], \"Grams\"]").unwrap(),
    "Quantity[1/5, Grams]"
  );
  // 1 lbf = 4.4482216152605 N (exact rational).
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"PoundsForce\"], \"Newtons\"]")
      .unwrap(),
    "Quantity[8896443230521/2000000000000, Newtons]"
  );
  // 1 mechanical horsepower = 745.69987158227022 W.
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Horsepower\"], \"Watts\"]").unwrap(),
    "Quantity[37284993579113511/50000000000000, Watts]"
  );
  // wolframscript's year is exactly 365 days.
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Years\"], \"Days\"]").unwrap(),
    "Quantity[365, Days]"
  );
  assert_eq!(
    interpret(
      "CompatibleUnitQ[Quantity[1, \"Horsepower\"], Quantity[1, \"Watts\"]]"
    )
    .unwrap(),
    "True"
  );
}

// Astronomical / less-common length units, with exact SI definitions.
#[test]
fn lightyears_to_meters() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Lightyears\"], \"Meters\"]").unwrap(),
    "Quantity[9460730472580800, Meters]"
  );
}

#[test]
fn astronomical_unit_to_meters() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"AstronomicalUnit\"], \"Meters\"]")
      .unwrap(),
    "Quantity[149597870700, Meters]"
  );
}

#[test]
fn angstroms_to_meters() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Angstroms\"], \"Meters\"]").unwrap(),
    "Quantity[1/10000000000, Meters]"
  );
}

#[test]
fn furlongs_to_miles() {
  // 8 furlongs == 1 mile.
  assert_eq!(
    interpret("UnitConvert[Quantity[8, \"Furlongs\"], \"Miles\"]").unwrap(),
    "Quantity[1, Miles]"
  );
}

// Input spelling/case variants canonicalize to the Wolfram display name.
#[test]
fn new_units_display_canonical_name() {
  assert_eq!(
    interpret("Quantity[1, \"Lightyear\"]").unwrap(),
    "Quantity[1, LightYears]"
  );
  assert_eq!(
    interpret("Quantity[1, \"Angstrom\"]").unwrap(),
    "Quantity[1, Angstroms]"
  );
  assert_eq!(
    interpret("Quantity[2, \"Furlong\"]").unwrap(),
    "Quantity[2, Furlongs]"
  );
}

// One-argument UnitConvert converts to SI base units. Volume is Length^3, so
// the SI base of a volume unit is Meters^3 (not Liters).
#[test]
fn unit_convert_one_arg_to_si_base() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Liters\"]]").unwrap(),
    "Quantity[1/1000, Meters^3]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Hours\"]]").unwrap(),
    "Quantity[3600, Seconds]"
  );
}

#[test]
fn unit_convert_dimensionless_number_passes_through() {
  // A dimensionless numeric argument is already converted: it passes through
  // unchanged (matching wolframscript). This is what makes a ratio of
  // commensurate quantities reduce to a bare number.
  assert_eq!(interpret("UnitConvert[60]").unwrap(), "60");
  assert_eq!(interpret("UnitConvert[3/2]").unwrap(), "3/2");
  assert_eq!(interpret("UnitConvert[Pi]").unwrap(), "Pi");
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Hours\"]/Quantity[1, \"Minutes\"]]")
      .unwrap(),
    "60"
  );
  // Symbolic and non-numeric arguments (including Infinity) stay unevaluated.
  assert_eq!(interpret("UnitConvert[x]").unwrap(), "UnitConvert[x]");
  assert_eq!(
    interpret("UnitConvert[Infinity]").unwrap(),
    "UnitConvert[Infinity]"
  );
}

// Derived SI units display their compound base with Wolfram-matching
// parenthesization: product numerators and product denominators are grouped,
// so a/(b*c) and (a*b)/c render unambiguously.
#[test]
fn unit_convert_derived_unit_display() {
  // Single numerator, product denominator → a/(b*c).
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Bars\"]]").unwrap(),
    "Quantity[100000, Kilograms/(Meters*Seconds^2)]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Pascals\"]]").unwrap(),
    "Quantity[1, Kilograms/(Meters*Seconds^2)]"
  );
  // Product numerator, single denominator → (a*b)/c.
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Newtons\"]]").unwrap(),
    "Quantity[1, (Kilograms*Meters)/Seconds^2]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Joules\"]]").unwrap(),
    "Quantity[1, (Kilograms*Meters^2)/Seconds^2]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Watts\"]]").unwrap(),
    "Quantity[1, (Kilograms*Meters^2)/Seconds^3]"
  );
}

// Volume units (Length^3) interconvert with Meters^3 and with each other.
#[test]
fn unit_convert_volume_units() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Liters\"], \"Meters\"^3]").unwrap(),
    "Quantity[1/1000, Meters^3]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[1000, \"Milliliters\"], \"Liters\"]")
      .unwrap(),
    "Quantity[1, Liters]"
  );
  assert_eq!(
    interpret("UnitDimensions[Quantity[1, \"Liters\"]]").unwrap(),
    "{{LengthUnit, 3}}"
  );
}

// Area units (Length^2). Hectares and Acres are genuine named units kept
// as-is; "SquareMeters"/"SquareKilometers" are aliases that canonicalize to
// a squared length (Meters^2 / Kilometers^2), matching Wolfram.
#[test]
fn unit_convert_area_units() {
  // Named area units convert to the SI base Meters^2.
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Acres\"]]").unwrap(),
    "Quantity[316160658/78125, Meters^2]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Hectares\"]]").unwrap(),
    "Quantity[10000, Meters^2]"
  );
  // "Square…" aliases canonicalize on construction.
  assert_eq!(
    interpret("Quantity[1, \"SquareMeters\"]").unwrap(),
    "Quantity[1, Meters^2]"
  );
  assert_eq!(
    interpret("Quantity[3, \"SquareKilometers\"]").unwrap(),
    "Quantity[3, Kilometers^2]"
  );
  assert_eq!(
    interpret("QuantityUnit[Quantity[1, \"SquareMeters\"]]").unwrap(),
    "Meters^2"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"SquareKilometers\"]]").unwrap(),
    "Quantity[1000000, Meters^2]"
  );
  // Interconvert between area units.
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Hectares\"], \"SquareMeters\"]")
      .unwrap(),
    "Quantity[10000, Meters^2]"
  );
  assert_eq!(
    interpret(
      "UnitConvert[Quantity[5, \"SquareMeters\"], \"SquareKilometers\"]"
    )
    .unwrap(),
    "Quantity[1/200000, Kilometers^2]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[2.5, \"Acres\"], \"Hectares\"]").unwrap(),
    "Quantity[1.0117141055999999, Hectares]"
  );
  assert_eq!(
    interpret("UnitDimensions[Quantity[1, \"Acres\"]]").unwrap(),
    "{{LengthUnit, 2}}"
  );
  assert_eq!(
    interpret(
      "CompatibleUnitQ[Quantity[1, \"Acres\"], Quantity[1, \"Hectares\"]]"
    )
    .unwrap(),
    "True"
  );
}

#[test]
fn unit_convert_cm_to_m() {
  assert_eq!(
    interpret("UnitConvert[Quantity[100, \"Centimeters\"], \"Meters\"]")
      .unwrap(),
    "Quantity[1, Meters]"
  );
}

#[test]
fn unit_convert_hours_to_seconds() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Hours\"], \"Seconds\"]").unwrap(),
    "Quantity[3600, Seconds]"
  );
}

#[test]
fn unit_convert_minutes_to_seconds() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Minutes\"], \"Seconds\"]").unwrap(),
    "Quantity[60, Seconds]"
  );
}

#[test]
fn unit_convert_kg_to_g() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Kilograms\"], \"Grams\"]").unwrap(),
    "Quantity[1000, Grams]"
  );
}

#[test]
fn unit_convert_liters_to_ml() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Liters\"], \"Milliliters\"]").unwrap(),
    "Quantity[1000, Milliliters]"
  );
}

#[test]
fn unit_convert_feet_to_meters() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Feet\"], \"Meters\"]").unwrap(),
    "Quantity[381/1250, Meters]"
  );
}

#[test]
fn unit_convert_inches_to_cm() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Inches\"], \"Centimeters\"]").unwrap(),
    "Quantity[127/50, Centimeters]"
  );
}

#[test]
fn unit_convert_miles_to_km() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Miles\"], \"Kilometers\"]").unwrap(),
    "Quantity[25146/15625, Kilometers]"
  );
}

#[test]
fn unit_convert_miles_to_m() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Miles\"], \"Meters\"]").unwrap(),
    "Quantity[201168/125, Meters]"
  );
}

#[test]
fn unit_convert_pounds_to_kg() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Pounds\"], \"Kilograms\"]").unwrap(),
    "Quantity[45359237/100000000, Kilograms]"
  );
}

// Regression: the magnitude-scaling used to compute `(f * numer) / denom`,
// which introduced a ULP-sized error (1.7236510059999999 instead of
// 1.723651006). Collapsing `numer/denom` to f64 first matches wolframscript.
#[test]
fn unit_convert_real_pounds_rounding() {
  assert_eq!(
    interpret("UnitConvert[Quantity[3.8, \"Pounds\"]]").unwrap(),
    "Quantity[1.723651006, Kilograms]"
  );
}

// ─── Temperature (affine) conversions ───────────────────────────────────────

#[test]
fn temperature_unit_names_canonicalize() {
  // Temperature aliases canonicalize to their Wolfram output spelling at
  // Quantity construction time.
  assert_eq!(
    interpret("Quantity[100, \"Celsius\"]").unwrap(),
    "Quantity[100, DegreesCelsius]"
  );
  assert_eq!(
    interpret("Quantity[32, \"Fahrenheit\"]").unwrap(),
    "Quantity[32, DegreesFahrenheit]"
  );
  assert_eq!(
    interpret("Quantity[100, \"Kelvin\"]").unwrap(),
    "Quantity[100, Kelvins]"
  );
  // Already-canonical names are unchanged.
  assert_eq!(
    interpret("Quantity[100, \"DegreesCelsius\"]").unwrap(),
    "Quantity[100, DegreesCelsius]"
  );
  // QuantityUnit reflects the canonical name.
  assert_eq!(
    interpret("QuantityUnit[Quantity[5, \"Celsius\"]]").unwrap(),
    "DegreesCelsius"
  );
}

#[test]
fn unit_convert_celsius_to_kelvin() {
  assert_eq!(
    interpret("UnitConvert[Quantity[100, \"Celsius\"], \"Kelvin\"]").unwrap(),
    "Quantity[7463/20, Kelvins]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[0, \"Celsius\"], \"Kelvin\"]").unwrap(),
    "Quantity[5463/20, Kelvins]"
  );
}

#[test]
fn unit_convert_kelvin_to_celsius_real() {
  assert_eq!(
    interpret("UnitConvert[Quantity[273.15, \"Kelvin\"], \"Celsius\"]")
      .unwrap(),
    "Quantity[0., DegreesCelsius]"
  );
}

#[test]
fn unit_convert_fahrenheit_celsius() {
  assert_eq!(
    interpret("UnitConvert[Quantity[32, \"Fahrenheit\"], \"Celsius\"]")
      .unwrap(),
    "Quantity[0, DegreesCelsius]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[212, \"Fahrenheit\"], \"Celsius\"]")
      .unwrap(),
    "Quantity[100, DegreesCelsius]"
  );
}

#[test]
fn unit_convert_celsius_to_fahrenheit() {
  assert_eq!(
    interpret("UnitConvert[Quantity[100, \"Celsius\"], \"Fahrenheit\"]")
      .unwrap(),
    "Quantity[212, DegreesFahrenheit]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[37, \"Celsius\"], \"Fahrenheit\"]")
      .unwrap(),
    "Quantity[493/5, DegreesFahrenheit]"
  );
}

#[test]
fn unit_convert_fahrenheit_to_kelvin() {
  assert_eq!(
    interpret("UnitConvert[Quantity[100, \"Fahrenheit\"], \"Kelvin\"]")
      .unwrap(),
    "Quantity[55967/180, Kelvins]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[0, \"Kelvin\"], \"Fahrenheit\"]").unwrap(),
    "Quantity[-45967/100, DegreesFahrenheit]"
  );
}

// The 1-argument form converts to the SI base, Kelvin.
#[test]
fn unit_convert_celsius_one_arg() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Celsius\"]]").unwrap(),
    "Quantity[5483/20, Kelvins]"
  );
}

// ─── Comparisons ────────────────────────────────────────────────────────────

#[test]
fn quantity_greater_same_unit() {
  assert_eq!(
    interpret("Quantity[5, \"Meters\"] > Quantity[3, \"Meters\"]").unwrap(),
    "True"
  );
}

#[test]
fn quantity_less_same_unit() {
  assert_eq!(
    interpret("Quantity[3, \"Meters\"] < Quantity[5, \"Meters\"]").unwrap(),
    "True"
  );
}

#[test]
fn quantity_equal_same_unit() {
  assert_eq!(
    interpret("Quantity[5, \"Meters\"] == Quantity[5, \"Meters\"]").unwrap(),
    "True"
  );
}

#[test]
fn quantity_greater_cross_unit() {
  assert_eq!(
    interpret("Quantity[1, \"Kilometers\"] > Quantity[500, \"Meters\"]")
      .unwrap(),
    "True"
  );
}

#[test]
fn quantity_less_cross_unit() {
  assert_eq!(
    interpret("Quantity[500, \"Meters\"] < Quantity[1, \"Kilometers\"]")
      .unwrap(),
    "True"
  );
}

// ─── Compound unit simplification ──────────────────────────────────────────

#[test]
fn quantity_divide_speed_by_time() {
  // km/h divided by Seconds → Kilometers/Seconds^2
  // (merges Hours and Seconds into Seconds)
  let result = interpret(
    "Quantity[100, \"Kilometers\"/\"Hours\"] / Quantity[3.2, \"Seconds\"]",
  )
  .unwrap();
  assert_eq!(
    result,
    "Quantity[0.008680555555555556, Kilometers/Seconds^2]"
  );
}

#[test]
fn quantity_multiply_accel_by_time() {
  // Kilometers/Seconds^2 * Days → Kilometers/Seconds
  let result = interpret(
    "Quantity[0.008680555555555556, \"Kilometers\"/\"Seconds\"^2] * Quantity[10, \"Days\"]",
  )
  .unwrap();
  assert_eq!(result, "Quantity[7500., Kilometers/Seconds]");
}

// ─── Compound UnitConvert ─────────────────────────────────────────────────

#[test]
fn unit_convert_compound_km_s_to_km_h() {
  assert_eq!(
    interpret(
      "UnitConvert[Quantity[7500, \"Kilometers\"/\"Seconds\"], \"Kilometers\"/\"Hours\"]"
    )
    .unwrap(),
    "Quantity[27000000, Kilometers/Hours]"
  );
}

#[test]
fn unit_convert_m_s_to_km_h() {
  assert_eq!(
    interpret(
      "UnitConvert[Quantity[1, \"Meters\"/\"Seconds\"], \"Kilometers\"/\"Hours\"]"
    )
    .unwrap(),
    "Quantity[18/5, Kilometers/Hours]"
  );
}

// ─── Unit abbreviations ───────────────────────────────────────────────────

#[test]
fn quantity_abbreviation_km_h() {
  assert_eq!(
    interpret("Quantity[1, \"km/h\"]").unwrap(),
    "Quantity[1, Kilometers/Hours]"
  );
}

#[test]
fn quantity_abbreviation_m_s() {
  assert_eq!(
    interpret("Quantity[1, \"m/s\"]").unwrap(),
    "Quantity[1, Meters/Seconds]"
  );
}

#[test]
fn quantity_abbreviation_mph() {
  assert_eq!(
    interpret("Quantity[1, \"mph\"]").unwrap(),
    "Quantity[1, Miles/Hours]"
  );
}

#[test]
fn unit_convert_with_abbreviation_target() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Meters\"/\"Seconds\"], \"km/h\"]")
      .unwrap(),
    "Quantity[18/5, Kilometers/Hours]"
  );
}

// ─── StandardAccelerationOfGravity ────────────────────────────────────────

#[test]
fn unit_convert_standard_gravity() {
  // 9.80665 m/s^2 by definition (AsimovsLadderOfPhysicalConstants).
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"StandardAccelerationOfGravity\"]]")
      .unwrap(),
    "Quantity[196133/20000, Meters/Seconds^2]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[1., \"StandardAccelerationOfGravity\"]]")
      .unwrap(),
    "Quantity[9.80665, Meters/Seconds^2]"
  );
}

// ─── SpeedOfLight ─────────────────────────────────────────────────────────

#[test]
fn unit_convert_speed_of_light_to_m_s() {
  assert_eq!(
    interpret(
      "UnitConvert[Quantity[1, \"SpeedOfLight\"], \"Meters\"/\"Seconds\"]"
    )
    .unwrap(),
    "Quantity[299792458, Meters/Seconds]"
  );
}

#[test]
fn unit_convert_speed_of_light_to_km_h() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"SpeedOfLight\"], \"km/h\"]").unwrap(),
    "Quantity[5396264244/5, Kilometers/Hours]"
  );
}

#[test]
fn speed_of_light_times_unit_keeps_constant() {
  // The constant's magnitude must not be dropped when its base units cancel.
  assert_eq!(
    interpret("Quantity[1, \"SpeedOfLight\"] Quantity[2, \"Seconds\"]")
      .unwrap(),
    "Quantity[2, Seconds*SpeedOfLight]"
  );
  assert_eq!(
    interpret(
      "UnitConvert[Quantity[1, \"SpeedOfLight\"] Quantity[2, \"Hours\"]]"
    )
    .unwrap(),
    "Quantity[2158505697600, Meters]"
  );
  assert_eq!(
    interpret("Quantity[3, \"SpeedOfLight\"]/Quantity[1, \"SpeedOfLight\"]")
      .unwrap(),
    "3"
  );
}

// ─── Exact SI constants ───────────────────────────────────────────────────

#[test]
fn unit_convert_exact_si_constants() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"AvogadroConstant\"]]").unwrap(),
    "Quantity[602214076000000000000000, Moles^(-1)]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[1., \"AvogadroConstant\"]]").unwrap(),
    "Quantity[6.02214076*^23, Moles^(-1)]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"BoltzmannConstant\"]]").unwrap(),
    "Quantity[1380649/100000000000000000000000000000, \
     (Kilograms*Meters^2)/(Kelvins*Seconds^2)]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"ElementaryCharge\"]]").unwrap(),
    "Quantity[801088317/5000000000000000000000000000, Amperes*Seconds]"
  );
  assert_eq!(
    interpret(
      "UnitConvert[Quantity[1, \"BoltzmannConstant\"] Quantity[300, \"Kelvins\"]]"
    )
    .unwrap(),
    "Quantity[4141947/1000000000000000000000000000, \
     (Kilograms*Meters^2)/Seconds^2]"
  );
}

// ─── Planck, magnetic and electric constants ─────────────────────────────
// Their SI factors overflow i128 (10^42) or carry a power of Pi.

#[test]
fn unit_convert_planck_constants() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"PlanckConstant\"]]").unwrap(),
    "Quantity[132521403/200000000000000000000000000000000000000000, \
     (Kilograms*Meters^2)/Seconds]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"ReducedPlanckConstant\"]]").unwrap(),
    "Quantity[132521403/(400000000000000000000000000000000000000000*Pi), \
     (Kilograms*Meters^2)/Seconds]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[2., \"ReducedPlanckConstant\"]]").unwrap(),
    "Quantity[2.109143635292313*^-34, (Kilograms*Meters^2)/Seconds]"
  );
}

#[test]
fn unit_convert_magnetic_and_electric_constants() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"MagneticConstant\"]]").unwrap(),
    "Quantity[Pi/2500000, (Kilograms*Meters)/(Amperes^2*Seconds^2)]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[\"ElectricConstant\"]]").unwrap(),
    "Quantity[625000/(22468879468420441*Pi), \
     (Amperes^2*Seconds^4)/(Kilograms*Meters^3)]"
  );
}

#[test]
fn unit_convert_reduced_planck_constant_cancels_pi() {
  // hbar c / eV in angstroms keeps the 1/Pi of hbar.
  assert_eq!(
    interpret(
      "UnitConvert[Quantity[1, \"ReducedPlanckConstant\"] \
       Quantity[1, \"SpeedOfLight\"]/Quantity[1, \"Electronvolts\"], \
       \"Angstroms\"]"
    )
    .unwrap(),
    "Quantity[6621486190496429/(1068117756000*Pi), Angstroms]"
  );
  // An angular frequency 2 Pi c/lambda in eV/hbar: the Pis cancel.
  assert_eq!(
    interpret(
      "UnitConvert[2 Pi Quantity[\"SpeedOfLight\"]/Quantity[800, \"Nanometers\"], \
       \"Electronvolts\"/\"ReducedPlanckConstant\"]"
    )
    .unwrap(),
    "Quantity[6621486190496429/4272471024000000, \
     Electronvolts/ReducedPlanckConstant]"
  );
}

#[test]
fn unit_convert_to_quantity_target_uses_its_unit() {
  assert_eq!(
    interpret("UnitConvert[Quantity[3, \"Kilometers\"], Quantity[\"Meters\"]]")
      .unwrap(),
    "Quantity[3000, Meters]"
  );
  assert_eq!(
    interpret(
      "UnitConvert[2 Pi Quantity[\"SpeedOfLight\"]/Quantity[800, \"Nanometers\"], \
       1/Quantity[1, \"ReducedPlanckConstant\"/\"Electronvolts\"]]"
    )
    .unwrap(),
    "Quantity[6621486190496429/4272471024000000, \
     Electronvolts/ReducedPlanckConstant]"
  );
}

#[test]
fn kelvins_in_compound_units() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Joules\"/\"Kelvins\"]]").unwrap(),
    "Quantity[1, (Kilograms*Meters^2)/(Kelvins*Seconds^2)]"
  );
  assert_eq!(
    interpret(
      "CompatibleUnitQ[Quantity[1, \"Kelvins\"], Quantity[1, \"DegreesCelsius\"]]"
    )
    .unwrap(),
    "True"
  );
}

// ─── UnitConvert with compound string target ──────────────────────────────

#[test]
fn unit_convert_compound_string_target() {
  // Wolfram doesn't recognize compound expressions with bare symbols as units.
  // Kilometers/Seconds^2 (unquoted) returns unevaluated.
  assert_eq!(
    interpret(
      "UnitConvert[Quantity[1, Kilometers/Seconds^2], \"Meters/Seconds^2\"]"
    )
    .unwrap(),
    "UnitConvert[Quantity[1, Kilometers/Seconds^2], Meters/Seconds^2]"
  );
}

#[test]
fn unit_convert_acceleration_from_velocity() {
  // Full acceleration calculation: 100 km/h in 3.2 seconds
  // Use compound expression "Meters"/"Seconds"^2 (not string "Meters/Seconds^2"
  // which wolframscript can't parse)
  assert_eq!(
    interpret(
      r#"v0 = Quantity[0, "km/h"]; v1 = Quantity[100, "km/h"]; t1 = Quantity[3.2, "Seconds"]; UnitConvert[(v1 - v0) / t1, "Meters"/"Seconds"^2]"#
    )
    .unwrap(),
    "Quantity[8.680555555555555, Meters/Seconds^2]"
  );
}

// ─── Compound unit addition ───────────────────────────────────────────────

#[test]
fn quantity_add_compound_compatible() {
  // km/h + m/s should add (both are velocity)
  let result = interpret(
    "Quantity[1, \"Kilometers\"/\"Hours\"] + Quantity[1, \"Meters\"/\"Seconds\"]",
  )
  .unwrap();
  // Result should be in Kilometers/Hours
  assert!(result.contains("Kilometers"));
  assert!(result.contains("Hours"));
}

// ─── Compound unit comparison ─────────────────────────────────────────────

#[test]
fn quantity_compare_compound_units() {
  assert_eq!(
    interpret(
      "Quantity[100, \"Kilometers\"/\"Hours\"] > Quantity[10, \"Meters\"/\"Seconds\"]"
    )
    .unwrap(),
    "True"
  );
}

// ─── CompatibleUnitQ with compound units ──────────────────────────────────

#[test]
fn compatible_unit_q_compound() {
  assert_eq!(
    interpret(
      "CompatibleUnitQ[Quantity[1, \"Kilometers\"/\"Hours\"], Quantity[1, \"Meters\"/\"Seconds\"]]"
    )
    .unwrap(),
    "True"
  );
}

#[test]
fn compatible_unit_q_compound_false() {
  assert_eq!(
    interpret(
      "CompatibleUnitQ[Quantity[1, \"Kilometers\"/\"Hours\"], Quantity[1, \"Meters\"]]"
    )
    .unwrap(),
    "False"
  );
}

// ─── CamelCase "Per" compound units ────────────────────────────────────────

#[test]
fn quantity_kilometers_per_hour() {
  assert_eq!(
    interpret("Quantity[45, \"KilometersPerHour\"]").unwrap(),
    "Quantity[45, Kilometers/Hours]"
  );
}

#[test]
fn quantity_meters_per_second() {
  assert_eq!(
    interpret("Quantity[100, \"MetersPerSecond\"]").unwrap(),
    "Quantity[100, Meters/Seconds]"
  );
}

#[test]
fn quantity_miles_per_hour() {
  assert_eq!(
    interpret("Quantity[60, \"MilesPerHour\"]").unwrap(),
    "Quantity[60, Miles/Hours]"
  );
}

#[test]
fn unit_convert_per_unit_times_time() {
  // Quantity[45, km/h] * Quantity[42, min] → Quantity[63/2, km]
  assert_eq!(
    interpret(
      "UnitConvert[Quantity[45, \"KilometersPerHour\"] * Quantity[42, \"Minutes\"], \"Kilometers\"]"
    )
    .unwrap(),
    "Quantity[63/2, Kilometers]"
  );
}

#[test]
fn unit_convert_meters_per_second_squared() {
  assert_eq!(
    interpret("Quantity[10, \"MetersPerSecondSquared\"]").unwrap(),
    "Quantity[10, Meters/Seconds^2]"
  );
}

// ─── Electrical & energy units ───────────────────────────────────────────

#[test]
fn unit_convert_joules_to_millijoules() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Joules\"], \"Millijoules\"]").unwrap(),
    "Quantity[1000, Millijoules]"
  );
}

#[test]
fn unit_convert_kwh_to_joules() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"KilowattHours\"], \"Joules\"]")
      .unwrap(),
    "Quantity[3600000, Joules]"
  );
}

#[test]
fn unit_convert_kwh_abbreviation_to_joules() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"kWh\"], \"Joules\"]").unwrap(),
    "Quantity[3600000, Joules]"
  );
}

#[test]
fn quantity_kwh_display() {
  assert_eq!(
    interpret("Quantity[1, \"KilowattHours\"]").unwrap(),
    "Quantity[1, Hours*Kilowatts]"
  );
  assert_eq!(
    interpret("Quantity[1, \"kWh\"]").unwrap(),
    "Quantity[1, Hours*Kilowatts]"
  );
  assert_eq!(
    interpret("Quantity[1, \"WattHours\"]").unwrap(),
    "Quantity[1, Hours*Watts]"
  );
  assert_eq!(
    interpret("Quantity[1, \"Wh\"]").unwrap(),
    "Quantity[1, Hours*Watts]"
  );
}

#[test]
fn unit_convert_microfarads_volts_squared_to_millijoules() {
  assert_eq!(
    interpret(
      "c = Quantity[100, \"Microfarads\"]; u = Quantity[6.0, \"Volts\"]; energy = 1/2 * c * u^2; UnitConvert[energy, \"Millijoules\"]"
    ).unwrap(),
    "Quantity[1.8, Millijoules]"
  );
}

#[test]
fn unit_convert_amps_times_volts_to_watts() {
  assert_eq!(
    interpret(
      "UnitConvert[Quantity[5, \"Amperes\"] * Quantity[10, \"Volts\"], \"Watts\"]"
    ).unwrap(),
    "Quantity[50, Watts]"
  );
}

#[test]
fn compatible_unit_q_energy_units() {
  assert_eq!(
    interpret(
      "CompatibleUnitQ[Quantity[1, \"Microfarads\"*\"Volts\"^2], Quantity[1, \"Joules\"]]"
    ).unwrap(),
    "True"
  );
}

#[test]
fn unit_convert_kilowatts_hours_to_joules() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Kilowatts\"*\"Hours\"], \"Joules\"]")
      .unwrap(),
    "Quantity[3600000, Joules]"
  );
}

#[test]
fn unit_convert_volts_amps_to_watts() {
  // V * A = W (Ohm's law power)
  assert_eq!(
    interpret("UnitConvert[Quantity[220, \"Volts\"*\"Amperes\"], \"Watts\"]")
      .unwrap(),
    "Quantity[220, Watts]"
  );
}

#[test]
fn quantity_ohms_law() {
  // V = I * R → Quantity[5, "Amperes"] * Quantity[100, "Ohms"] = Quantity[500, Volts]
  assert_eq!(
    interpret(
      "UnitConvert[Quantity[5, \"Amperes\"] * Quantity[100, \"Ohms\"], \"Volts\"]"
    ).unwrap(),
    "Quantity[500, Volts]"
  );
}

// ─── Sqrt / Power with rational exponents on Quantities ──────────────────────

#[test]
fn quantity_sqrt_squared_unit() {
  // Sqrt[Quantity[4, Seconds^2]] → Quantity[2, Seconds]
  assert_eq!(
    interpret("Sqrt[Quantity[4, \"Seconds\"^2]]").unwrap(),
    "Quantity[2, Seconds]"
  );
}

#[test]
fn quantity_sqrt_simple_unit() {
  // Sqrt[Quantity[9.0, Meters^2]] → Quantity[3., Meters]
  assert_eq!(
    interpret("Sqrt[Quantity[9.0, \"Meters\"^2]]").unwrap(),
    "Quantity[3., Meters]"
  );
}

#[test]
fn quantity_power_half_squared_unit() {
  // Power[Quantity[4, Seconds^2], 1/2] → Quantity[2, Seconds]
  assert_eq!(
    interpret("Power[Quantity[4, \"Seconds\"^2], 1/2]").unwrap(),
    "Quantity[2, Seconds]"
  );
}

#[test]
fn quantity_power_half_compound_unit() {
  // Power[Quantity[4, Meters/Seconds^2], 1/2] → Quantity[2, Sqrt[Meters]/Seconds] (matching wolframscript)
  assert_eq!(
    interpret("Power[Quantity[4, \"Meters\"/\"Seconds\"^2], 1/2]").unwrap(),
    "Quantity[2, Sqrt[Meters]/Seconds]"
  );
}

#[test]
fn quantity_sqrt_free_fall() {
  // Full free-fall physics example:
  // h=100m, g=9.81 m/s², fallzeit = Sqrt[2h/g], v = g*fallzeit
  // UnitConvert[v, km/h] should give ~159.46 km/h
  let code = r#"
    h = Quantity[100, "Meters"];
    g = Quantity[9.81, "Meters"/"Seconds"^2];
    fallzeit = Sqrt[2 h/g];
    endgeschwindigkeit = g*fallzeit;
    UnitConvert[endgeschwindigkeit, "Kilometers"/"Hours"]
  "#;
  let result = interpret(code).unwrap();
  // Extract magnitude and verify it's approximately 159.46
  assert!(
    result.starts_with("Quantity["),
    "Expected Quantity, got: {result}"
  );
  assert!(
    result.ends_with("Kilometers/Hours]"),
    "Expected km/h unit, got: {result}"
  );
  let mag_str = result
    .strip_prefix("Quantity[")
    .unwrap()
    .strip_suffix(", Kilometers/Hours]")
    .unwrap();
  let mag: f64 = mag_str.parse().unwrap();
  assert!((mag - 159.46).abs() < 0.1, "Expected ~159.46, got: {mag}");
}

#[test]
fn quantity_power_integer_still_works() {
  // Verify integer powers still work correctly
  assert_eq!(
    interpret("Quantity[3, \"Meters\"]^2").unwrap(),
    "Quantity[9, Meters^2]"
  );
}

#[test]
fn quantity_power_third() {
  // Quantity[8, Meters^3]^(1/3) → Quantity[2, Meters]
  assert_eq!(
    interpret("Power[Quantity[8, \"Meters\"^3], 1/3]").unwrap(),
    "Quantity[2, Meters]"
  );
}

#[test]
fn quantity_real_exponent_no_parens() {
  // A Real exponent in a Quantity unit renders without parentheses,
  // matching wolframscript: Watts^0.24, not Watts^(0.24).
  assert_eq!(
    interpret(r#"Quantity[4., "watt"]^(.24)"#).unwrap(),
    "Quantity[1.3947436663504054, Watts^0.24]"
  );
}

#[test]
fn quantity_rational_exponent_keeps_parens() {
  // A Rational exponent prints as `n/d` so it needs parens to disambiguate
  // from `Watts^n / d`. Wolfram displays it as Watts^(1/3).
  assert_eq!(
    interpret(r#"Quantity[8, "Meters"^3]^(1/3)"#).unwrap(),
    "Quantity[2, Meters]"
  );
  // Confirm the parens form on a unit that doesn't simplify away.
  assert_eq!(
    interpret(r#"Quantity[4., "watt"]^(1/3)"#).unwrap(),
    "Quantity[1.5874010519681994, Watts^(1/3)]"
  );
}

// ─── Extended units: Time ──────────────────────────────────────────────────

#[test]
fn unit_convert_seconds_to_milliseconds() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Seconds\"], \"Milliseconds\"]")
      .unwrap(),
    "Quantity[1000, Milliseconds]"
  );
}

#[test]
fn unit_convert_milliseconds_to_microseconds() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Milliseconds\"], \"Microseconds\"]")
      .unwrap(),
    "Quantity[1000, Microseconds]"
  );
}

#[test]
fn unit_convert_microseconds_to_nanoseconds() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Microseconds\"], \"Nanoseconds\"]")
      .unwrap(),
    "Quantity[1000, Nanoseconds]"
  );
}

#[test]
fn unit_convert_weeks_to_days() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Weeks\"], \"Days\"]").unwrap(),
    "Quantity[7, Days]"
  );
}

#[test]
fn unit_convert_weeks_to_hours() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Weeks\"], \"Hours\"]").unwrap(),
    "Quantity[168, Hours]"
  );
}

// ─── Extended units: Length ─────────────────────────────────────────────────

#[test]
fn unit_convert_millimeters_to_micrometers() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Millimeters\"], \"Micrometers\"]")
      .unwrap(),
    "Quantity[1000, Micrometers]"
  );
}

#[test]
fn unit_convert_micrometers_to_nanometers() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Micrometers\"], \"Nanometers\"]")
      .unwrap(),
    "Quantity[1000, Nanometers]"
  );
}

#[test]
fn unit_convert_nautical_miles_to_meters() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"NauticalMiles\"], \"Meters\"]")
      .unwrap(),
    "Quantity[1852, Meters]"
  );
}

#[test]
fn unit_convert_nautical_miles_to_kilometers() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"NauticalMiles\"], \"Kilometers\"]")
      .unwrap(),
    "Quantity[463/250, Kilometers]"
  );
}

// ─── Extended units: Mass ──────────────────────────────────────────────────

#[test]
fn unit_convert_tonnes_to_kilograms() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Tonnes\"], \"Kilograms\"]").unwrap(),
    "Quantity[1000, Kilograms]"
  );
}

#[test]
fn unit_convert_pounds_to_ounces() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Pounds\"], \"Ounces\"]").unwrap(),
    "Quantity[16, Ounces]"
  );
}

#[test]
fn unit_convert_ounces_to_grams() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Ounces\"], \"Grams\"]").unwrap(),
    "Quantity[45359237/1600000, Grams]"
  );
}

// ─── Extended units: Pressure ──────────────────────────────────────────────

#[test]
fn unit_convert_bars_to_pascals() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Bars\"], \"Pascals\"]").unwrap(),
    "Quantity[100000, Pascals]"
  );
}

#[test]
fn unit_convert_atmospheres_to_pascals() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Atmospheres\"], \"Pascals\"]")
      .unwrap(),
    "Quantity[101325, Pascals]"
  );
}

#[test]
fn unit_convert_atmospheres_to_bars() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Atmospheres\"], \"Bars\"]").unwrap(),
    "Quantity[4053/4000, Bars]"
  );
}

// ─── Extended units: Force ─────────────────────────────────────────────────

#[test]
fn unit_convert_newtons_to_dynes() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Newtons\"], \"Dynes\"]").unwrap(),
    "Quantity[100000, Dynes]"
  );
}

#[test]
fn unit_convert_dynes_to_newtons() {
  assert_eq!(
    interpret("UnitConvert[Quantity[100, \"Dynes\"], \"Newtons\"]").unwrap(),
    "Quantity[1/1000, Newtons]"
  );
}

#[test]
fn unit_convert_dynes_to_si() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Dynes\"]]").unwrap(),
    "Quantity[1/100000, (Kilograms*Meters)/Seconds^2]"
  );
}

#[test]
fn quantity_add_dynes_and_newtons() {
  assert_eq!(
    interpret("Quantity[5, \"Dynes\"] + Quantity[3, \"Newtons\"]").unwrap(),
    "Quantity[300005, Dynes]"
  );
}

// ─── Extended units: Energy ────────────────────────────────────────────────

#[test]
fn unit_convert_calories_to_joules() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Calories\"], \"Joules\"]").unwrap(),
    "Quantity[4184, Joules]"
  );
}

#[test]
fn unit_convert_kilocalories_to_joules() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Kilocalories\"], \"Joules\"]")
      .unwrap(),
    "Quantity[4184, Joules]"
  );
}

#[test]
fn unit_convert_kilocalories_to_calories() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Kilocalories\"], \"Calories\"]")
      .unwrap(),
    "Quantity[1, DietaryCalories]"
  );
}

#[test]
fn unit_convert_electronvolts_to_joules() {
  let result =
    interpret("UnitConvert[Quantity[1, \"ElectronVolts\"], \"Joules\"]")
      .unwrap();
  assert!(result.starts_with("Quantity["));
  assert!(result.ends_with(", Joules]"));
  // 1 eV = 1.602176634e-19 J
  let mag_str = result
    .strip_prefix("Quantity[")
    .unwrap()
    .strip_suffix(", Joules]")
    .unwrap();
  // It should be a rational: 1602176634/10000000000000000000000000000
  assert!(mag_str.contains('/'), "Expected rational, got: {mag_str}");
}

// ─── Extended units: Frequency ─────────────────────────────────────────────

#[test]
fn unit_convert_kilohertz_to_hertz() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Kilohertz\"], \"Hertz\"]").unwrap(),
    "Quantity[1000, Hertz]"
  );
}

#[test]
fn unit_convert_megahertz_to_hertz() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Megahertz\"], \"Hertz\"]").unwrap(),
    "Quantity[1000000, Hertz]"
  );
}

#[test]
fn unit_convert_gigahertz_to_megahertz() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Gigahertz\"], \"Megahertz\"]")
      .unwrap(),
    "Quantity[1000, Megahertz]"
  );
}

#[test]
fn unit_convert_gigahertz_to_hertz() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Gigahertz\"], \"Hertz\"]").unwrap(),
    "Quantity[1000000000, Hertz]"
  );
}

// ─── Extended units: Magnetic flux density ─────────────────────────────────

#[test]
fn unit_convert_teslas_to_milliteslas() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Teslas\"], \"Milliteslas\"]").unwrap(),
    "Quantity[1000, Milliteslas]"
  );
}

#[test]
fn unit_convert_milliteslas_to_teslas() {
  assert_eq!(
    interpret("UnitConvert[Quantity[500, \"Milliteslas\"], \"Teslas\"]")
      .unwrap(),
    "Quantity[1/2, Teslas]"
  );
}

// ─── Extended units: Speed (Knots) ─────────────────────────────────────────

#[test]
fn unit_convert_knots_to_km_h() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Knots\"], \"Kilometers\"/\"Hours\"]")
      .unwrap(),
    "Quantity[463/250, Kilometers/Hours]"
  );
}

#[test]
fn unit_convert_km_h_to_knots() {
  // 1 km/h = 250/463 knots
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Kilometers\"/\"Hours\"], \"Knots\"]")
      .unwrap(),
    "Quantity[250/463, Knots]"
  );
}

#[test]
fn unit_convert_knots_to_m_s() {
  // 1 knot = 1852/3600 m/s
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Knots\"], \"Meters\"/\"Seconds\"]")
      .unwrap(),
    "Quantity[463/900, Meters/Seconds]"
  );
}

// ─── Extended units: Abbreviations ─────────────────────────────────────────

#[test]
fn quantity_abbreviation_ms() {
  // String abbreviations are preserved as-is in display
  // (wolframscript under Quiet does not expand them)
  assert_eq!(
    interpret("Quantity[500, \"ms\"]").unwrap(),
    "Quantity[500, Milliseconds]"
  );
}

#[test]
fn quantity_abbreviation_us() {
  assert_eq!(
    interpret("Quantity[100, \"us\"]").unwrap(),
    "Quantity[100, Microseconds]"
  );
}

#[test]
fn quantity_abbreviation_ns() {
  assert_eq!(
    interpret("Quantity[50, \"ns\"]").unwrap(),
    "Quantity[50, Nanoseconds]"
  );
}

#[test]
fn quantity_abbreviation_um() {
  assert_eq!(
    interpret("Quantity[10, \"um\"]").unwrap(),
    "Quantity[10, Micrometers]"
  );
}

#[test]
fn quantity_abbreviation_nm() {
  assert_eq!(
    interpret("Quantity[550, \"nm\"]").unwrap(),
    "Quantity[550, Nanometers]"
  );
}

#[test]
fn quantity_abbreviation_nmi() {
  assert_eq!(
    interpret("Quantity[1, \"nmi\"]").unwrap(),
    "Quantity[1, NauticalMiles]"
  );
}

#[test]
fn quantity_abbreviation_t() {
  assert_eq!(
    interpret("Quantity[5, \"t\"]").unwrap(),
    "Quantity[5, MetricTons]"
  );
}

#[test]
fn quantity_abbreviation_oz() {
  assert_eq!(
    interpret("Quantity[8, \"oz\"]").unwrap(),
    "Quantity[8, Ounces]"
  );
}

#[test]
fn quantity_abbreviation_bar() {
  assert_eq!(
    interpret("Quantity[1, \"bar\"]").unwrap(),
    "Quantity[1, Bars]"
  );
}

#[test]
fn quantity_abbreviation_atm() {
  assert_eq!(
    interpret("Quantity[1, \"atm\"]").unwrap(),
    "Quantity[1, Atmospheres]"
  );
}

#[test]
fn quantity_abbreviation_cal() {
  assert_eq!(
    interpret("Quantity[100, \"cal\"]").unwrap(),
    "Quantity[100, ThermochemicalCalories]"
  );
}

#[test]
fn quantity_abbreviation_kcal() {
  assert_eq!(
    interpret("Quantity[2, \"kcal\"]").unwrap(),
    "Quantity[2, ThermochemicalKilocalories]"
  );
}

#[test]
fn quantity_abbreviation_ev() {
  assert_eq!(
    interpret("Quantity[1, \"eV\"]").unwrap(),
    "Quantity[1, Electronvolts]"
  );
}

#[test]
fn quantity_abbreviation_hz() {
  assert_eq!(
    interpret("Quantity[440, \"Hz\"]").unwrap(),
    "Quantity[440, Hertz]"
  );
}

#[test]
fn quantity_abbreviation_khz() {
  assert_eq!(
    interpret("Quantity[10, \"kHz\"]").unwrap(),
    "Quantity[10, Kilohertz]"
  );
}

#[test]
fn quantity_abbreviation_mhz() {
  assert_eq!(
    interpret("Quantity[2400, \"MHz\"]").unwrap(),
    "Quantity[2400, Megahertz]"
  );
}

#[test]
fn quantity_abbreviation_ghz() {
  assert_eq!(
    interpret("Quantity[5, \"GHz\"]").unwrap(),
    "Quantity[5, Gigahertz]"
  );
}

#[test]
fn quantity_abbreviation_tesla() {
  assert_eq!(
    interpret("Quantity[1, \"T\"]").unwrap(),
    "Quantity[1, Teslas]"
  );
}

#[test]
fn quantity_abbreviation_mt() {
  assert_eq!(
    interpret("Quantity[50, \"mT\"]").unwrap(),
    "Quantity[50, Milliteslas]"
  );
}

#[test]
fn quantity_abbreviation_kn() {
  assert_eq!(
    interpret("Quantity[30, \"kn\"]").unwrap(),
    "Quantity[30, Knots]"
  );
}

#[test]
fn quantity_abbreviation_kt() {
  assert_eq!(
    interpret("Quantity[30, \"kt\"]").unwrap(),
    "Quantity[30, MetricKilotons]"
  );
}

// ─── Cross-category compatibility ──────────────────────────────────────────

#[test]
fn compatible_unit_q_hertz_inverse_seconds() {
  // Hertz has dimension Time^-1, same as 1/Seconds
  assert_eq!(
    interpret(
      "CompatibleUnitQ[Quantity[1, \"Hertz\"], Quantity[1, 1/\"Seconds\"]]"
    )
    .unwrap(),
    "True"
  );
}

#[test]
fn compatible_unit_q_bars_pascals() {
  assert_eq!(
    interpret(
      "CompatibleUnitQ[Quantity[1, \"Bars\"], Quantity[1, \"Pascals\"]]"
    )
    .unwrap(),
    "True"
  );
}

#[test]
fn compatible_unit_q_calories_joules() {
  assert_eq!(
    interpret(
      "CompatibleUnitQ[Quantity[1, \"Calories\"], Quantity[1, \"Joules\"]]"
    )
    .unwrap(),
    "True"
  );
}

#[test]
fn compatible_unit_q_knots_m_per_s() {
  assert_eq!(
    interpret(
      "CompatibleUnitQ[Quantity[1, \"Knots\"], Quantity[1, \"Meters\"/\"Seconds\"]]"
    )
    .unwrap(),
    "True"
  );
}

// ─── Singular unit normalization ─────────────────────────────────────────────

#[test]
fn quantity_singular_meter() {
  assert_eq!(
    interpret("Quantity[5, \"Meter\"]").unwrap(),
    "Quantity[5, Meters]"
  );
}

#[test]
fn quantity_singular_second() {
  assert_eq!(
    interpret("Quantity[10, \"Second\"]").unwrap(),
    "Quantity[10, Seconds]"
  );
}

#[test]
fn quantity_singular_compound() {
  assert_eq!(
    interpret("Quantity[12.345, \"Meter\"/\"Second\"]").unwrap(),
    "Quantity[12.345, Meters/Seconds]"
  );
}

#[test]
fn quantity_singular_foot() {
  assert_eq!(
    interpret("Quantity[100, \"Foot\"]").unwrap(),
    "Quantity[100, Feet]"
  );
}

#[test]
fn quantity_singular_inch() {
  assert_eq!(
    interpret("Quantity[5, \"Inch\"]").unwrap(),
    "Quantity[5, Inches]"
  );
}

#[test]
fn quantity_singular_henry() {
  assert_eq!(
    interpret("Quantity[3, \"Henry\"]").unwrap(),
    "Quantity[3, Henries]"
  );
}

#[test]
fn quantity_singular_mole() {
  // "Mole" canonicalizes to the plural "Moles" (amount of substance).
  assert_eq!(
    interpret("Quantity[1, \"Mole\"]").unwrap(),
    "Quantity[1, Moles]"
  );
  assert_eq!(
    interpret("N[Quantity[1, \"Mole\"]]").unwrap(),
    "Quantity[1., Moles]"
  );
}

#[test]
fn quantity_mole_arithmetic_and_convert() {
  assert_eq!(
    interpret("Quantity[3, \"Mole\"] + Quantity[2, \"Mole\"]").unwrap(),
    "Quantity[5, Moles]"
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[1000, \"Millimoles\"], \"Moles\"]")
      .unwrap(),
    "Quantity[1, Moles]"
  );
}

#[test]
fn quantity_mole_dimensions() {
  assert_eq!(
    interpret("UnitDimensions[Quantity[1, \"Moles\"]]").unwrap(),
    "{{AmountUnit, 1}}"
  );
}

// ─── SVG rendering (playground) ─────────────────────────────────────────────

#[test]
fn quantity_svg_simple_unit() {
  clear_state();
  let result = interpret_with_stdout("Quantity[5, \"Meters\"]").unwrap();
  assert_eq!(result.result, "5 m");
  let svg = result.output_svg.expect("Quantity should produce SVG");
  assert!(
    svg.contains(">5</text>") && svg.contains(">m</text>"),
    "SVG should show abbreviated unit: {svg}"
  );
}

#[test]
fn quantity_svg_compound_divide() {
  clear_state();
  let result =
    interpret_with_stdout("Quantity[12.345, \"Meters\"/\"Seconds\"]").unwrap();
  assert_eq!(result.result, "12.345 m/s");
  let svg = result.output_svg.expect("Quantity should produce SVG");
  assert!(
    svg.contains(">m</text>") && svg.contains(">s</text>"),
    "SVG should show abbreviated compound unit: {svg}"
  );
}

#[test]
fn quantity_svg_power_unit() {
  clear_state();
  let result =
    interpret_with_stdout("Quantity[9.8, \"Meters\"/\"Seconds\"^2]").unwrap();
  assert_eq!(result.result, "9.8 m/s^2");
  let svg = result.output_svg.expect("Quantity should produce SVG");
  assert!(
    svg.contains(">m</text>") && svg.contains(">s</text>"),
    "SVG should show abbreviated unit: {svg}"
  );
  assert!(
    svg.contains(">2</text>"),
    "SVG should contain exponent: {svg}"
  );
}

#[test]
fn quantity_svg_kilogram() {
  clear_state();
  let result = interpret_with_stdout("Quantity[70, \"Kilograms\"]").unwrap();
  assert_eq!(result.result, "70 kg");
  let svg = result.output_svg.expect("Quantity should produce SVG");
  assert!(svg.contains(">kg</text>"), "SVG should show 'kg': {svg}");
}

#[test]
fn quantity_svg_days_plural() {
  clear_state();
  let result = interpret_with_stdout("Quantity[21, \"Days\"]").unwrap();
  assert_eq!(result.result, "21 days");
  let svg = result.output_svg.expect("Quantity should produce SVG");
  assert!(
    svg.contains(">days</text>"),
    "SVG should show 'days': {svg}"
  );
}

#[test]
fn quantity_svg_days_singular() {
  clear_state();
  let result = interpret_with_stdout("Quantity[1, \"Days\"]").unwrap();
  assert_eq!(result.result, "1 day");
  let svg = result.output_svg.expect("Quantity should produce SVG");
  assert!(svg.contains(">day</text>"), "SVG should show 'day': {svg}");
}

#[test]
fn quantity_svg_singular_compound() {
  clear_state();
  let result =
    interpret_with_stdout("Quantity[12.345, \"Meter\"/\"Second\"]").unwrap();
  assert_eq!(result.result, "12.345 m/s");
}

// ─── Box representation for Quantity ─────────────────────────────────────────

#[test]
fn quantity_box_simple_unit() {
  assert_eq!(
    interpret("ToBoxes[Quantity[5, \"Meters\"]]").unwrap(),
    "RowBox[{5,  , m}]"
  );
}

#[test]
fn quantity_box_compound_divide() {
  // Wolfram emits a trailing backtick on machine-precision floats inside
  // box output (e.g. `12.345\``), matching MakeBoxes/ToBoxes precision marker.
  assert_eq!(
    interpret("ToBoxes[Quantity[12.345, \"Meters\"/\"Seconds\"]]").unwrap(),
    "RowBox[{12.345`,  , RowBox[{m, /, s}]}]"
  );
}

#[test]
fn quantity_box_power_unit() {
  let result =
    interpret("ToBoxes[Quantity[9.8, \"Meters\"/\"Seconds\"^2]]").unwrap();
  assert!(
    result.contains("SuperscriptBox"),
    "Power unit box should contain SuperscriptBox: {result}"
  );
  assert!(
    result.contains("FractionBox") || result.contains('/'),
    "Compound unit box should show division: {result}"
  );
}

#[test]
fn quantity_box_kilogram() {
  assert_eq!(
    interpret("ToBoxes[Quantity[70, \"Kilograms\"]]").unwrap(),
    "RowBox[{70,  , kg}]"
  );
}

#[test]
fn quantity_box_days_plural() {
  assert_eq!(
    interpret("ToBoxes[Quantity[21, \"Days\"]]").unwrap(),
    "RowBox[{21,  , days}]"
  );
}

#[test]
fn quantity_box_days_singular() {
  assert_eq!(
    interpret("ToBoxes[Quantity[1, \"Days\"]]").unwrap(),
    "RowBox[{1,  , day}]"
  );
}

// ─── UnitConvert with singular unit names ───────────────────────────────────

#[test]
fn unit_convert_singular_target_kilometer_hour() {
  assert_eq!(
    interpret(
      "UnitConvert[Quantity[12.345, \"Meter\"/\"Second\"], \"Kilometer\"/\"Hour\"]"
    )
    .unwrap(),
    "Quantity[44.442, Kilometers/Hours]"
  );
}

#[test]
fn unit_convert_singular_target_foot() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Meters\"], \"Foot\"]").unwrap(),
    "Quantity[1250/381, Feet]"
  );
}

#[test]
fn unit_convert_singular_target_inch() {
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Meters\"], \"Inch\"]").unwrap(),
    "Quantity[5000/127, Inches]"
  );
}

#[test]
fn unit_convert_all_target_formats_m_s_to_km_h() {
  // All of these should produce the same result
  let expected = "Quantity[44.442, Kilometers/Hours]";
  assert_eq!(
    interpret(
      "UnitConvert[Quantity[12.345, \"Meter\"/\"Second\"], \"Kilometers\"/\"Hours\"]"
    )
    .unwrap(),
    expected
  );
  assert_eq!(
    interpret(
      "UnitConvert[Quantity[12.345, \"Meter\"/\"Second\"], \"Kilometer\"/\"Hour\"]"
    )
    .unwrap(),
    expected
  );
  assert_eq!(
    interpret(
      "UnitConvert[Quantity[12.345, \"Meter\"/\"Second\"], \"km\"/\"h\"]"
    )
    .unwrap(),
    expected
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[12.345, \"Meter\"/\"Second\"], \"km/h\"]")
      .unwrap(),
    expected
  );
  assert_eq!(
    interpret("UnitConvert[Quantity[12.345, \"Meter\"/\"Second\"], \"kph\"]")
      .unwrap(),
    expected
  );
}

#[test]
fn unit_convert_singular_target_playground_display() {
  clear_state();
  let result = interpret_with_stdout(
    "UnitConvert[Quantity[12.345, \"Meter\"/\"Second\"], \"Kilometer\"/\"Hour\"]",
  )
  .unwrap();
  assert_eq!(result.result, "44.442 km/h");
}

/// Regression tests for Gigapascals, Megapascals, Kilopascals unit support
#[test]
fn gigapascals_to_pascals() {
  clear_state();
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Gigapascals\"], \"Pascals\"]")
      .unwrap(),
    "Quantity[1000000000, Pascals]"
  );
}

#[test]
fn megapascals_to_pascals() {
  clear_state();
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Megapascals\"], \"Pascals\"]")
      .unwrap(),
    "Quantity[1000000, Pascals]"
  );
}

#[test]
fn kilopascals_to_pascals() {
  clear_state();
  assert_eq!(
    interpret("UnitConvert[Quantity[1, \"Kilopascals\"], \"Pascals\"]")
      .unwrap(),
    "Quantity[1000, Pascals]"
  );
}

#[test]
fn gigapascals_200_to_pascals() {
  clear_state();
  assert_eq!(
    interpret("UnitConvert[Quantity[200, \"Gigapascals\"], \"Pascals\"]")
      .unwrap(),
    "Quantity[200000000000, Pascals]"
  );
}

// ─── IndependentUnit ──────────────────────────────────────────────────────────

#[test]
fn independent_unit_basic() {
  assert_eq!(
    interpret("IndependentUnit[\"Foo\"]").unwrap(),
    "IndependentUnit[Foo]"
  );
}

#[test]
fn independent_unit_head() {
  assert_eq!(
    interpret("Head[IndependentUnit[\"Foo\"]]").unwrap(),
    "IndependentUnit"
  );
}

#[test]
fn independent_unit_with_quantity() {
  assert_eq!(
    interpret("Quantity[3, IndependentUnit[Foo]]").unwrap(),
    "Quantity[3, IndependentUnit[Foo]]"
  );
}

// ─── DatedUnit ──────────────────────────────────────────────────────────────

#[test]
fn dated_unit_basic() {
  assert_eq!(
    interpret(r#"DatedUnit["USDollars", 1990]"#).unwrap(),
    "DatedUnit[USDollars, 1990]"
  );
}

#[test]
fn dated_unit_symbolic() {
  assert_eq!(
    interpret(r#"DatedUnit["Euros", 2020]"#).unwrap(),
    "DatedUnit[Euros, 2020]"
  );
}

#[test]
fn dated_unit_with_quantity() {
  assert_eq!(
    interpret(r#"Quantity[100, DatedUnit["USDollars", 1990]]"#).unwrap(),
    "Quantity[100, DatedUnit[USDollars, 1990]]"
  );
}

#[test]
fn dated_unit_single_arg() {
  assert_eq!(
    interpret(r#"DatedUnit["USDollars"]"#).unwrap(),
    "DatedUnit[USDollars]"
  );
}

// ─── QuantityDistribution ───────────────────────────────────────────────────

#[test]
fn quantity_distribution_inert() {
  assert_eq!(
    interpret(r#"QuantityDistribution[NormalDistribution[0, 1], "Meters"]"#)
      .unwrap(),
    "QuantityDistribution[NormalDistribution[0, 1], Meters]"
  );
}

#[test]
fn quantity_distribution_mean() {
  assert_eq!(
    interpret(
      r#"Mean[QuantityDistribution[NormalDistribution[0, 1], "Meters"]]"#
    )
    .unwrap(),
    "Quantity[0, Meters]"
  );
}

#[test]
fn quantity_distribution_mean_exponential() {
  assert_eq!(
    interpret(
      r#"Mean[QuantityDistribution[ExponentialDistribution[2], "Seconds"]]"#
    )
    .unwrap(),
    "Quantity[1/2, Seconds]"
  );
}

#[test]
fn quantity_distribution_variance() {
  assert_eq!(
    interpret(
      r#"Variance[QuantityDistribution[NormalDistribution[0, 1], "Meters"]]"#
    )
    .unwrap(),
    "Quantity[1, Meters^2]"
  );
}

#[test]
fn quantity_distribution_variance_exponential() {
  assert_eq!(
    interpret(
      r#"Variance[QuantityDistribution[ExponentialDistribution[2], "Seconds"]]"#
    )
    .unwrap(),
    "Quantity[1/4, Seconds^2]"
  );
}

#[test]
fn quantity_with_integer_unit_multiplies() {
  assert_eq!(interpret("Quantity[2, 3]").unwrap(), "6");
}

#[test]
fn quantity_with_rational_unit_multiplies() {
  assert_eq!(interpret("Quantity[2, 3/2]").unwrap(), "3");
}

#[test]
fn quantity_with_real_unit_multiplies() {
  assert_eq!(interpret("Quantity[2, 1.5]").unwrap(), "3.");
}

#[test]
fn quantity_with_unit_one_keeps_magnitude() {
  assert_eq!(interpret("Quantity[3/2, 1]").unwrap(), "3/2");
}

#[test]
fn quantity_unit_threads_over_list_from_quantity() {
  assert_eq!(
    interpret(r#"QuantityUnit[Quantity[{10,20}, "Meters"]]"#).unwrap(),
    "{Meters, Meters}"
  );
}

#[test]
fn quantity_unit_threads_over_list_of_quantities() {
  assert_eq!(
    interpret(r#"QuantityUnit[{Quantity[1, "m"], Quantity[2, "s"]}]"#).unwrap(),
    "{Meters, Seconds}"
  );
}

#[test]
fn unit_convert_one_arg_miles_to_meters() {
  assert_eq!(
    interpret(r#"UnitConvert[Quantity[5.2, "miles"]]"#).unwrap(),
    "Quantity[8368.588800000001, Meters]"
  );
}

#[test]
fn unit_convert_one_arg_hour_to_seconds() {
  assert_eq!(
    interpret(r#"UnitConvert[Quantity[1, "hour"]]"#).unwrap(),
    "Quantity[3600, Seconds]"
  );
}

#[test]
fn unit_convert_one_arg_centimeters_to_meters() {
  assert_eq!(
    interpret(r#"UnitConvert[Quantity[100, "centimeter"]]"#).unwrap(),
    "Quantity[1, Meters]"
  );
}

#[test]
fn unit_convert_one_arg_grams_to_kilograms() {
  assert_eq!(
    interpret(r#"UnitConvert[Quantity[1000, "gram"]]"#).unwrap(),
    "Quantity[1, Kilograms]"
  );
}

#[test]
fn known_unit_q_canonical_plural_true() {
  assert_eq!(interpret(r#"KnownUnitQ["Feet"]"#).unwrap(), "True");
  assert_eq!(interpret(r#"KnownUnitQ["Meters"]"#).unwrap(), "True");
  assert_eq!(interpret(r#"KnownUnitQ["Kilograms"]"#).unwrap(), "True");
}

#[test]
fn known_unit_q_singular_false() {
  // Wolframscript treats singular forms as unknown.
  assert_eq!(interpret(r#"KnownUnitQ["Foot"]"#).unwrap(), "False");
  assert_eq!(interpret(r#"KnownUnitQ["Meter"]"#).unwrap(), "False");
}

#[test]
fn known_unit_q_unknown_string_false() {
  assert_eq!(interpret(r#"KnownUnitQ["Foo"]"#).unwrap(), "False");
}

#[test]
fn known_unit_q_compound_true() {
  assert_eq!(
    interpret(r#"KnownUnitQ["Meters"/"Seconds"^2]"#).unwrap(),
    "True"
  );
  assert_eq!(
    interpret(r#"KnownUnitQ["Meters"*"Seconds"]"#).unwrap(),
    "True"
  );
}

#[test]
fn known_unit_q_compound_lowercase_false() {
  // Lowercase names don't count in Wolfram (mathics is more lenient).
  assert_eq!(
    interpret(r#"KnownUnitQ["meter"^2/"second"]"#).unwrap(),
    "False"
  );
}

#[test]
fn known_unit_q_dimensionless_one() {
  assert_eq!(interpret("KnownUnitQ[1]").unwrap(), "True");
}

#[test]
fn known_unit_q_other_numbers_false() {
  assert_eq!(interpret("KnownUnitQ[2]").unwrap(), "False");
  assert_eq!(interpret("KnownUnitQ[3.14]").unwrap(), "False");
  assert_eq!(interpret("KnownUnitQ[1/2]").unwrap(), "False");
}

mod cases {
  use super::super::case_helpers::assert_case;

  #[test]
  fn known_unit_q_1() {
    assert_case(r#"KnownUnitQ["Feet"]"#, r#"True"#);
  }
  #[test]
  fn known_unit_q_2() {
    assert_case(r#"KnownUnitQ["Feet"]; KnownUnitQ["Foo"]"#, r#"False"#);
  }
  #[test]
  fn known_unit_q_3() {
    assert_case(
      r#"KnownUnitQ["Feet"]; KnownUnitQ["Foo"]; KnownUnitQ["meter"^2/"second"]"#,
      r#"False"#,
    );
  }
  #[test]
  fn quantity_1() {
    assert_case(r#"Quantity["Kilogram"]"#, r#"Quantity[1, "Kilograms"]"#);
  }
  #[test]
  fn quantity_2() {
    assert_case(
      r#"Quantity["Kilogram"]; Quantity[10, "Meters"]"#,
      r#"Quantity[10, "Meters"]"#,
    );
  }
  #[test]
  fn quantity_3() {
    assert_case(
      r#"Quantity["Kilogram"]; Quantity[10, "Meters"]; Quantity[{10, 20}, "Meters"]"#,
      r#"{Quantity[10, "Meters"], Quantity[20, "Meters"]}"#,
    );
  }
  #[test]
  fn quantity_4() {
    assert_case(
      r#"Quantity["Kilogram"]; Quantity[10, "Meters"]; Quantity[{10, 20}, "Meters"]; Quantity[2, 3/2]"#,
      r#"3"#,
    );
  }
  #[test]
  fn quantity_q_1() {
    assert_case(
      r#"Quantity["Kilogram"]; Quantity[10, "Meters"]; Quantity[{10, 20}, "Meters"]; Quantity[2, 3/2]; QuantityQ[Quantity[2, Second]]"#,
      r#"False"#,
    );
  }
  #[test]
  fn quantity_5() {
    assert_case(
      r#"Quantity["Kilogram"]; Quantity[10, "Meters"]; Quantity[{10, 20}, "Meters"]; Quantity[2, 3/2]; QuantityQ[Quantity[2, Second]]; Quantity[3, "centimeter"] / Quantity[2, "second"]^2"#,
      r#"Quantity[3/4, "Centimeters"/"Seconds"^2]"#,
    );
  }
  #[test]
  fn quantity_6() {
    assert_case(
      r#"Quantity["Kilogram"]; Quantity[10, "Meters"]; Quantity[{10, 20}, "Meters"]; Quantity[2, 3/2]; QuantityQ[Quantity[2, Second]]; Quantity[3, "centimeter"] / Quantity[2, "second"]^2; Quantity[3, "centimeter"] Quantity[2, "meter"]"#,
      r#"Quantity[3/50, "Meters"^2]"#,
    );
  }
  #[test]
  fn quantity_7() {
    assert_case(
      r#"Quantity["Kilogram"]; Quantity[10, "Meters"]; Quantity[{10, 20}, "Meters"]; Quantity[2, 3/2]; QuantityQ[Quantity[2, Second]]; Quantity[3, "centimeter"] / Quantity[2, "second"]^2; Quantity[3, "centimeter"] Quantity[2, "meter"]; Quantity[6, "meter"] + Quantity[3, "centimeter"]"#,
      r#"Quantity[603, "Centimeters"]"#,
    );
  }
  #[test]
  fn quantity_magnitude_1() {
    assert_case(r#"QuantityMagnitude[Quantity["Kilogram"]]"#, r#"1"#);
  }
  #[test]
  fn quantity_magnitude_2() {
    assert_case(
      r#"QuantityMagnitude[Quantity["Kilogram"]]; QuantityMagnitude[Quantity[10, "Meters"]]"#,
      r#"10"#,
    );
  }
  #[test]
  fn quantity_magnitude_3() {
    assert_case(
      r#"QuantityMagnitude[Quantity["Kilogram"]]; QuantityMagnitude[Quantity[10, "Meters"]]; QuantityMagnitude[Quantity[{10,20}, "Meters"]]"#,
      r#"{10, 20}"#,
    );
  }
  #[test]
  fn quantity_q_2() {
    assert_case(r#"QuantityQ[Quantity[3, "Meters"]]"#, r#"True"#);
  }
  #[test]
  fn quantity_unit_1() {
    assert_case(r#"QuantityUnit[Quantity["Kilogram"]]"#, r#""Kilograms""#);
  }
  #[test]
  fn quantity_unit_2() {
    assert_case(
      r#"QuantityUnit[Quantity["Kilogram"]]; QuantityUnit[Quantity[10, "Meters"]]"#,
      r#""Meters""#,
    );
  }
  #[test]
  fn quantity_unit_3() {
    assert_case(
      r#"QuantityUnit[Quantity["Kilogram"]]; QuantityUnit[Quantity[10, "Meters"]]; QuantityUnit[Quantity[{10,20}, "Meters"]]"#,
      r#"{"Meters", "Meters"}"#,
    );
  }
  #[test]
  fn unit_convert_1() {
    assert_case(
      r#"UnitConvert[Quantity[5.2, "miles"], "kilometers"]"#,
      r#"Quantity[8.368588800000001, "Kilometers"]"#,
    );
  }
  #[test]
  fn unit_convert_2() {
    assert_case(
      r#"UnitConvert[Quantity[5.2, "miles"], "kilometers"]; UnitConvert[Quantity[3.8, "Pounds"]]"#,
      r#"Quantity[1.723651006, "Kilograms"]"#,
    );
  }
  #[test]
  fn quantity_8() {
    assert_case(r#"Quantity[10, Meters]"#, r#"Quantity[10, Meters]"#);
  }
  #[test]
  fn quantity_9() {
    assert_case(
      r#"Quantity[4., "watt"]^(1/2)"#,
      r#"Quantity[2., Sqrt["Watts"]]"#,
    );
  }
  #[test]
  fn quantity_10() {
    assert_case(
      r#"Quantity[4., "watt"]^(1/3)"#,
      r#"Quantity[1.5874010519681994, "Watts"^(1/3)]"#,
    );
  }
  #[test]
  fn quantity_11() {
    assert_case(
      r#"Quantity[4., "watt"]^(.24)"#,
      r#"Quantity[1.3947436663504054, "Watts"^0.24]"#,
    );
  }
}

// ─── UnitDimensions ─────────────────────────────────────────────────────────

#[test]
fn unit_dimensions_base_units() {
  assert_eq!(
    interpret("UnitDimensions[\"Meters\"]").unwrap(),
    "{{LengthUnit, 1}}"
  );
  assert_eq!(
    interpret("UnitDimensions[\"Kilograms\"]").unwrap(),
    "{{MassUnit, 1}}"
  );
  assert_eq!(
    interpret("UnitDimensions[\"Seconds\"]").unwrap(),
    "{{TimeUnit, 1}}"
  );
  assert_eq!(
    interpret("UnitDimensions[\"Amperes\"]").unwrap(),
    "{{ElectricCurrentUnit, 1}}"
  );
}

// Derived units decompose, ordered alphabetically by dimension name.
#[test]
fn unit_dimensions_derived_units() {
  assert_eq!(
    interpret("UnitDimensions[\"Newtons\"]").unwrap(),
    "{{LengthUnit, 1}, {MassUnit, 1}, {TimeUnit, -2}}"
  );
  assert_eq!(
    interpret("UnitDimensions[\"Joules\"]").unwrap(),
    "{{LengthUnit, 2}, {MassUnit, 1}, {TimeUnit, -2}}"
  );
}

// Volume folds into LengthUnit cubed.
#[test]
fn unit_dimensions_volume_is_length_cubed() {
  assert_eq!(
    interpret("UnitDimensions[\"Liters\"]").unwrap(),
    "{{LengthUnit, 3}}"
  );
}

// Temperature scales are a separate dimension.
#[test]
fn unit_dimensions_temperature() {
  assert_eq!(
    interpret("UnitDimensions[\"Kelvins\"]").unwrap(),
    "{{TemperatureUnit, 1}}"
  );
  assert_eq!(
    interpret("UnitDimensions[\"Celsius\"]").unwrap(),
    "{{TemperatureUnit, 1}}"
  );
  // The dimension name is a String, not a bare symbol (matches wolframscript).
  assert_eq!(
    interpret("ToString[UnitDimensions[\"Kelvins\"], InputForm]").unwrap(),
    "{{\"TemperatureUnit\", 1}}"
  );
}

#[test]
fn unit_dimensions_compound_and_quantity() {
  assert_eq!(
    interpret("UnitDimensions[\"Meters\"/\"Seconds\"]").unwrap(),
    "{{LengthUnit, 1}, {TimeUnit, -1}}"
  );
  assert_eq!(
    interpret("UnitDimensions[Quantity[1, \"Newtons\"]]").unwrap(),
    "{{LengthUnit, 1}, {MassUnit, 1}, {TimeUnit, -2}}"
  );
}

mod temperature_arithmetic {
  use super::*;

  fn input_form(code: &str) -> String {
    interpret(&format!("InputForm[{code}]")).unwrap()
  }

  fn q(m: &str, u: &str) -> String {
    format!("Quantity[{m}, \"{u}\"]")
  }

  // The difference of two temperatures on an offset scale is a temperature
  // difference; it used to be an absolute temperature, 273.15 K off once
  // converted.
  #[test]
  fn difference_of_temperatures_is_a_difference() {
    let c = "DegreesCelsius";
    let f = "DegreesFahrenheit";
    assert_eq!(
      input_form(&format!("{} - {}", q("60", c), q("15", c))),
      "InputForm[Quantity[45, DegreesCelsiusDifference]]"
    );
    assert_eq!(
      input_form(&format!(
        "UnitConvert[{} - {}, \"Kelvins\"]",
        q("60", c),
        q("15", c)
      )),
      "InputForm[Quantity[45, Kelvins]]"
    );
    assert_eq!(
      input_form(&format!("{} - {}", q("60", f), q("15", f))),
      "InputForm[Quantity[45, DegreesFahrenheitDifference]]"
    );
    assert_eq!(
      input_form(&format!("{} - {}", q("60", c), q("15", f))),
      "InputForm[Quantity[625/9, DegreesCelsiusDifference]]"
    );
    assert_eq!(
      input_form(&format!("{} - {}", q("1.5", c), q("1", c))),
      "InputForm[Quantity[0.5, DegreesCelsiusDifference]]"
    );
    assert_eq!(
      input_form(&format!("{} + (-2) {}", q("60", c), q("15", c))),
      "InputForm[Quantity[30, DegreesCelsiusDifference]]"
    );
    assert_eq!(
      input_form(&format!("{} - {}", q("a", c), q("b", c))),
      "InputForm[Quantity[a - b, DegreesCelsiusDifference]]"
    );
  }

  #[test]
  fn differences_convert_linearly() {
    assert_eq!(
      input_form(&format!(
        "UnitConvert[{}, \"Kelvins\"]",
        q("45", "DegreesCelsiusDifference")
      )),
      "InputForm[Quantity[45, Kelvins]]"
    );
    assert_eq!(
      input_form(&format!(
        "UnitConvert[{}, \"DegreesCelsiusDifference\"]",
        q("9", "DegreesFahrenheitDifference")
      )),
      "InputForm[Quantity[5, DegreesCelsiusDifference]]"
    );
    assert_eq!(
      input_form(&format!(
        "UnitConvert[{}, \"DegreesCelsiusDifference\"]",
        q("45", "Kelvins")
      )),
      "InputForm[Quantity[45, DegreesCelsiusDifference]]"
    );
    assert_eq!(
      input_form(&format!(
        "{} + {}",
        q("1", "DegreesCelsiusDifference"),
        q("1", "DegreesFahrenheitDifference")
      )),
      "InputForm[Quantity[14/9, Kelvins]]"
    );
  }

  #[test]
  fn shifting_adding_and_scaling_temperatures() {
    let c = "DegreesCelsius";
    // A difference (or kelvins) shifts a temperature on its own scale.
    assert_eq!(
      input_form(&format!(
        "{} + {}",
        q("60", c),
        q("15", "DegreesCelsiusDifference")
      )),
      "InputForm[Quantity[75, DegreesCelsius]]"
    );
    assert_eq!(
      input_form(&format!("{} - {}", q("60", c), q("15", "Kelvins"))),
      "InputForm[Quantity[45, DegreesCelsius]]"
    );
    assert_eq!(
      input_form(&format!("{} - {}", q("60", "Kelvins"), q("15", c))),
      "InputForm[-Quantity[-45, DegreesCelsius]]"
    );
    // Two temperatures sum in kelvins.
    assert_eq!(
      input_form(&format!("{} + {}", q("60", c), q("15", c))),
      "InputForm[Quantity[6213/10, Kelvins]]"
    );
    // A negated temperature stays negated; a positive multiple is the
    // absolute temperature scaled.
    assert_eq!(
      input_form(&format!("-{}", q("15", c))),
      "InputForm[-Quantity[15, DegreesCelsius]]"
    );
    assert_eq!(
      input_form(&format!("-2 {}", q("15", c))),
      "InputForm[-Quantity[30, DegreesCelsius]]"
    );
    assert_eq!(
      input_form(&format!("2 {}", q("45", c))),
      "InputForm[Quantity[6363/10, Kelvins]]"
    );
    assert_eq!(
      input_form(&format!("{}/{}", q("60", c), q("2", "Seconds"))),
      "InputForm[Quantity[6663/40, Kelvins/Seconds]]"
    );
  }
}

mod compound_unit_input_form {
  use super::*;

  // A negative exponent moves to a denominator even when the factors are
  // strings, which is what a compound unit is made of.
  #[test]
  fn a_string_product_prints_as_a_quotient() {
    assert_eq!(
      interpret(r#"ToString[InputForm["a"/"b"]]"#).unwrap(),
      r#""a"/"b""#
    );
    assert_eq!(
      interpret(r#"ToString[InputForm["a"*"b"^-2]]"#).unwrap(),
      r#""a"/"b"^2"#
    );
    assert_eq!(
      interpret(r#"ToString[InputForm["a"*"b"*"c"^-1]]"#).unwrap(),
      r#"("a"*"b")/"c""#
    );
    assert_eq!(
      interpret(r#"ToString[InputForm[2*"b"^-1]]"#).unwrap(),
      r#"2/"b""#
    );
    assert_eq!(
      interpret(r#"ToString[InputForm[-"a"/"b"]]"#).unwrap(),
      r#"-("a"/"b")"#
    );
  }

  // A string on either side of the product is enough.
  #[test]
  fn mixed_string_and_symbol_products() {
    assert_eq!(
      interpret(r#"ToString[InputForm[x*"b"^-1]]"#).unwrap(),
      r#"x/"b""#
    );
    assert_eq!(
      interpret(r#"ToString[InputForm["a"*y^-1]]"#).unwrap(),
      r#""a"/y"#
    );
  }

  // A lone negative power stays a power, with its exponent parenthesized.
  #[test]
  fn a_lone_negative_power_keeps_its_form() {
    assert_eq!(
      interpret(r#"ToString[InputForm["b"^-1]]"#).unwrap(),
      r#""b"^(-1)"#
    );
    assert_eq!(
      interpret(r#"ToString[InputForm["b"^2]]"#).unwrap(),
      r#""b"^2"#
    );
  }

  // The unit of a Quantity is written the same way.
  #[test]
  fn quantity_units_print_as_quotients() {
    assert_eq!(
      interpret(r#"ToString[InputForm[Quantity[1, "Meters"/"Seconds"]]]"#)
        .unwrap(),
      r#"Quantity[1, "Meters"/"Seconds"]"#
    );
    assert_eq!(
      interpret(r#"ToString[InputForm[Quantity[1, "Seconds"^-1]]]"#).unwrap(),
      r#"Quantity[1, "Seconds"^(-1)]"#
    );
    assert_eq!(
      interpret(r#"ToString[InputForm[Quantity[1, "Meters"^2/"Seconds"]]]"#)
        .unwrap(),
      r#"Quantity[1, "Meters"^2/"Seconds"]"#
    );
    assert_eq!(
      interpret(
        r#"ToString[InputForm[Quantity[1, "Meters"/("Seconds"*"Kilograms")]]]"#
      )
      .unwrap(),
      r#"Quantity[1, "Meters"/("Kilograms"*"Seconds")]"#
    );
    // A product of units keeps its product form.
    assert_eq!(
      interpret(r#"ToString[InputForm[Quantity[1, "Meters"*"Seconds"]]]"#)
        .unwrap(),
      r#"Quantity[1, "Meters"*"Seconds"]"#
    );
  }

  #[test]
  fn converted_compound_units_print_as_quotients() {
    assert_eq!(
      interpret(
        r#"ToString[InputForm[UnitConvert[Quantity[1, "Meters"/"Seconds"], "Kilometers"/"Hours"]]]"#
      )
      .unwrap(),
      r#"Quantity[18/5, "Kilometers"/"Hours"]"#
    );
  }
}

/// `ToString` spells a unit out ("3 meters") and `TextString` abbreviates it
/// ("3 m"); the script-mode echo keeps the `Quantity[3, Meters]` wrapper.
mod quantity_text_forms {
  use super::*;

  #[test]
  fn to_string_spells_the_unit_out() {
    clear_state();
    for (code, expected) in [
      (r#"ToString[Quantity[3, "Meters"]]"#, "3 meters"),
      (r#"ToString[Quantity[1, "Meters"]]"#, "1 meter"),
      // Irregular plurals read correctly in both directions.
      (r#"ToString[Quantity[1, "Feet"]]"#, "1 foot"),
      (r#"ToString[Quantity[3, "Feet"]]"#, "3 feet"),
      (r#"ToString[Quantity[3, "Inches"]]"#, "3 inches"),
      (r#"ToString[Quantity[1, "Henries"]]"#, "1 henry"),
      (r#"ToString[Quantity[1, "Hertz"]]"#, "1 hertz"),
      // A CamelCase name becomes words; an acronym keeps its capitals and a
      // proper noun its own.
      (
        r#"ToString[Quantity[1, "NauticalMiles"]]"#,
        "1 nautical mile",
      ),
      (r#"ToString[Quantity[1, "MetricTons"]]"#, "1 metric ton"),
      (r#"ToString[Quantity[3, "USDollars"]]"#, "3 US dollars"),
      (
        r#"ToString[Quantity[1, "DegreesCelsius"]]"#,
        "1 degree Celsius",
      ),
      (
        r#"ToString[Quantity[3, "ThermochemicalCalories"]]"#,
        "3 thermochemical calories",
      ),
      (r#"ToString[Quantity[2.5, "Kilograms"]]"#, "2.5 kilograms"),
      (r#"ToString[Quantity[-2, "Meters"]]"#, "-2 meters"),
      // The one-argument form has magnitude 1.
      (r#"ToString[Quantity["Meters"]]"#, "1 meter"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn text_string_abbreviates_the_unit() {
    clear_state();
    for (code, expected) in [
      (r#"TextString[Quantity[3, "Meters"]]"#, "3 m"),
      (r#"TextString[Quantity[2.5, "Kilograms"]]"#, "2.5 kg"),
      (r#"TextString[Quantity[3, "Feet"]]"#, "3 ft"),
      (r#"TextString[Quantity[5, "Seconds"]]"#, "5 s"),
      (r#"TextString[Quantity[3, "Hours"]]"#, "3 h"),
      (r#"TextString[Quantity[3, "Amperes"]]"#, "3 A"),
      (r#"TextString[Quantity[1, "DegreesCelsius"]]"#, "1 \u{b0}C"),
      // A unit with no abbreviation of its own keeps its words.
      (r#"TextString[Quantity[3, "Days"]]"#, "3 days"),
      // The TextString number rules apply to the magnitude.
      (r#"TextString[Quantity[1/2, "Meters"]]"#, "0.5 m"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn a_currency_or_percent_attaches_to_the_magnitude() {
    clear_state();
    assert_eq!(
      interpret(r#"TextString[Quantity[2.5, "USDollars"]]"#).unwrap(),
      "$2.5"
    );
    assert_eq!(
      interpret(r#"TextString[Quantity[1, "Percent"]]"#).unwrap(),
      "1%"
    );
    assert_eq!(
      interpret(r#"ToString[Quantity[1, "USDollars"]]"#).unwrap(),
      "1 US dollar"
    );
    // In a quotient the symbol stays on the magnitude and the rest is spelled
    // out.
    assert_eq!(
      interpret(r#"TextString[Quantity[3, "USDollars"/"Hours"]]"#).unwrap(),
      "$3 per hour"
    );
  }

  #[test]
  fn compound_units_read_as_a_phrase() {
    clear_state();
    for (code, expected) in [
      (
        r#"ToString[Quantity[3, "Meters"/"Seconds"]]"#,
        "3 meters per second",
      ),
      (r#"TextString[Quantity[3, "Meters"/"Seconds"]]"#, "3 m/s"),
      (
        r#"ToString[Quantity[1, "Meters"/"Seconds"]]"#,
        "1 meter per second",
      ),
      (r#"TextString[Quantity[3, "Kilometers"/"Hours"]]"#, "3 km/h"),
      // An exponent reads as a word, and then even TextString spells the
      // whole phrase out.
      (r#"ToString[Quantity[3, "Meters"^2]]"#, "3 meters squared"),
      (r#"TextString[Quantity[3, "Meters"^3]]"#, "3 meters cubed"),
      (
        r#"TextString[Quantity[3, "Meters"/"Seconds"^2]]"#,
        "3 meters per second squared",
      ),
      // A product pluralizes only its last factor.
      (
        r#"ToString[Quantity[3, "Newtons" "Meters"]]"#,
        "3 meter newtons",
      ),
      (
        r#"ToString[Quantity[3, "Kilograms" "Meters"^2/"Seconds"^2]]"#,
        "3 kilogram meters squared per second squared",
      ),
      // A reciprocal unit spells its denominator out in both forms.
      (
        r#"ToString[Quantity[3, 1/"Seconds"]]"#,
        "3 reciprocal seconds",
      ),
      (r#"TextString[Quantity[3, 1/"Seconds"]]"#, "3 per second"),
    ] {
      assert_eq!(interpret(code).unwrap(), expected, "{code}");
    }
  }

  #[test]
  fn an_exact_fraction_keeps_its_two_dimensional_layout() {
    clear_state();
    assert_eq!(
      interpret(r#"ToString[Quantity[1/2, "Meters"]]"#).unwrap(),
      "1\n- meters\n2"
    );
    assert_eq!(
      interpret(r#"ToString[UnitConvert[Quantity[1, "Meters"], "Feet"]]"#)
        .unwrap(),
      "1250\n---- feet\n381"
    );
  }

  #[test]
  fn a_list_of_quantities_renders_element_wise() {
    clear_state();
    assert_eq!(
      interpret(r#"ToString[{Quantity[1, "Meters"], Quantity[2, "Feet"]}]"#)
        .unwrap(),
      "{1 meter, 2 feet}"
    );
    assert_eq!(
      interpret(r#"TextString[{Quantity[1, "Meters"], Quantity[2, "Feet"]}]"#)
        .unwrap(),
      "{1 m, 2 ft}"
    );
    // InputForm keeps the wrapper, quoted unit included.
    assert_eq!(
      interpret(r#"ToString[Quantity[3, "Meters"], InputForm]"#).unwrap(),
      "Quantity[3, \"Meters\"]"
    );
  }
}

mod quantity_array {
  use super::*;

  const QA: &str = r#"QuantityArray[StructuredArray`StructuredData[{3}, {{1, 2.5, 3}, "Meters", {{1}}}]]"#;

  #[test]
  fn canonical_form_normalizes_to_quantities() {
    clear_state();
    assert_eq!(
      interpret(&format!("ToString[Normal[{QA}], InputForm]")).unwrap(),
      r#"{Quantity[1, "Meters"], Quantity[2.5, "Meters"], Quantity[3, "Meters"]}"#
    );
  }

  #[test]
  fn matrix_form_normalizes_element_wise() {
    clear_state();
    assert_eq!(
      interpret(
        r#"ToString[Normal[QuantityArray[StructuredArray`StructuredData[{2, 2}, {{{1, 2}, {3, 4}}, "Seconds", {{1, 2}}}]]], InputForm]"#
      )
      .unwrap(),
      r#"{{Quantity[1, "Seconds"], Quantity[2, "Seconds"]}, {Quantity[3, "Seconds"], Quantity[4, "Seconds"]}}"#
    );
  }

  #[test]
  fn length_counts_the_elements() {
    clear_state();
    assert_eq!(interpret(&format!("Length[{QA}]")).unwrap(), "3");
  }

  /// Regression: the canonical form was reported as an unimplemented
  /// built-in function.
  #[test]
  fn canonical_form_is_inert_without_warning() {
    clear_state();
    assert_eq!(interpret(&format!("Head[{QA}]")).unwrap(), "QuantityArray");
    let warnings = woxi::get_captured_warnings();
    assert!(
      !warnings.iter().any(|w| w.contains("not yet implemented")),
      "unexpected unimplemented warning: {warnings:?}"
    );
  }
}

mod equal_incompatible_dimensions {
  use super::*;

  // wolframscript leaves a comparison whose dimensions cannot match
  // unevaluated: `Equal::nord2` against a nonzero number, no message
  // against zero, `Equal::nordq` for incompatible units (also under `!=`).
  #[test]
  fn dimensioned_quantity_against_a_number_stays_unevaluated() {
    assert_eq!(
      interpret("Quantity[7620, \"Days\"] == Pi").unwrap(),
      "Quantity[7620, Days] == Pi"
    );
    assert_eq!(
      interpret("Quantity[3, \"Meters\"] == 3").unwrap(),
      "Quantity[3, Meters] == 3"
    );
    assert_eq!(
      interpret("2.5 == Quantity[2.5, \"Seconds\"]").unwrap(),
      "2.5 == Quantity[2.5, Seconds]"
    );
    assert_eq!(
      interpret("Quantity[3, \"Meters\"] != 2").unwrap(),
      "Quantity[3, Meters] != 2"
    );
    assert_eq!(
      interpret("Quantity[3, \"Meters\"] == 0").unwrap(),
      "Quantity[3, Meters] == 0"
    );
  }

  #[test]
  fn messages() {
    let r = interpret_with_stdout(
      "{Quantity[5, \"Days\"] == Pi, Quantity[3, \"Meters\"] == 0, \
       Quantity[1, \"Meters\"] == Quantity[3, \"Seconds\"]}",
    )
    .unwrap();
    assert_eq!(
      r.warnings,
      vec![
        "Equal::nord2: Comparison of 5 days and Pi is invalid.".to_string(),
        "Equal::nordq: Invalid comparison of quantities 1 meter and 3 \
         seconds with incompatible units."
          .to_string(),
      ]
    );
  }

  #[test]
  fn incompatible_units_stay_unevaluated() {
    assert_eq!(
      interpret("Quantity[3, \"Meters\"] == Quantity[3, \"Seconds\"]").unwrap(),
      "Quantity[3, Meters] == Quantity[3, Seconds]"
    );
    assert_eq!(
      interpret("Quantity[3, \"Meters\"] != Quantity[3, \"Seconds\"]").unwrap(),
      "Quantity[3, Meters] != Quantity[3, Seconds]"
    );
    // Compatible units still convert before comparing.
    assert_eq!(
      interpret("Quantity[3, \"Meters\"] == Quantity[300, \"Centimeters\"]")
        .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("Quantity[3, \"Meters\"] != Quantity[30, \"Centimeters\"]")
        .unwrap(),
      "True"
    );
  }

  #[test]
  fn an_if_on_the_comparison_stays_unevaluated() {
    assert_eq!(
      interpret("If[Quantity[5, \"Days\"] == Pi, 1, 2]").unwrap(),
      "If[Quantity[5, Days] == Pi, 1, 2]"
    );
  }

  #[test]
  fn symbolic_operands_stay_unevaluated() {
    assert_eq!(
      interpret("Quantity[3, \"Meters\"] == x").unwrap(),
      "Quantity[3, Meters] == x"
    );
    assert_eq!(
      interpret("Quantity[a, \"Meters\"] == 2").unwrap(),
      "Quantity[a, Meters] == 2"
    );
  }
}
