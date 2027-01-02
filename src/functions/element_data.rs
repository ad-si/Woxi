use super::*;

/// Data for a single element.
struct Element {
  atomic_number: i128,
  standard_name: &'static str,
  abbreviation: &'static str,
  atomic_weight: &'static str,
  group: Option<i128>,
  period: i128,
  block: &'static str,
  electronegativity: Option<f64>,
  melting_point: Option<f64>,
  boiling_point: Option<f64>,
  atomic_radius: Option<f64>,
  electron_configuration: &'static [&'static [u8]],
}

/// Atomic weight precisions from Wolfram Language for Z=1..118
static ATOMIC_WEIGHT_PRECISIONS: &[f64] = &[
  5.0, 7.0, 3.0, 8.0, 4.0, 5.0, 5.0, 5.0, 11.0, 6.0, // 1-10
  10.0, 5.0, 9.0, 5.0, 11.0, 4.0, 4.0, 4.0, 6.0, 5.0, // 11-20
  8.0, 5.0, 6.0, 6.0, 8.0, 5.0, 8.0, 6.0, 5.0, 4.0, // 21-30
  5.0, 5.0, 8.0, 5.0, 5.0, 5.0, 6.0, 4.0, 8.0, 5.0, // 31-40
  7.0, 4.0, 2.0, 5.0, 8.0, 5.0, 7.0, 6.0, 6.0, 6.0, // 41-50
  6.0, 5.0, 8.0, 6.0, 11.0, 6.0, 8.0, 6.0, 8.0, 6.0, // 51-60
  3.0, 5.0, 6.0, 5.0, 9.0, 6.0, 9.0, 6.0, 9.0, 6.0, // 61-70
  7.0, 6.0, 8.0, 5.0, 6.0, 5.0, 6.0, 6.0, 9.0, 6.0, // 71-80
  5.0, 4.0, 8.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 7.0, // 81-90
  8.0, 8.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, // 91-100
  3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, // 101-110
  3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, // 111-118
];

/// Specific heats (J/(kg K)), fusion heats (kJ/mol) and vaporization heats
/// (kJ/mol) for Z=1..118, as tabulated by the Wolfram element data
/// (`None` where no value is available). Kept as strings so the number of
/// significant digits gives the precision of the returned quantity.
static SPECIFIC_HEATS: [Option<&str>; 118] = [
  Some("14300"),
  Some("5193.1"),
  Some("3570"),
  Some("1820"),
  Some("1030"),
  Some("710"),
  Some("1040"),
  Some("919"),
  Some("824"),
  Some("1030"), // 1-10
  Some("1230"),
  Some("1020"),
  Some("904"),
  Some("710"),
  Some("769.7"),
  Some("705"),
  Some("478.2"),
  Some("520.33"),
  Some("757"),
  Some("631"), // 11-20
  Some("567"),
  Some("520"),
  Some("489"),
  Some("448"),
  Some("479"),
  Some("449"),
  Some("421"),
  Some("445"),
  Some("384.4"),
  Some("388"), // 21-30
  Some("371"),
  Some("321.4"),
  Some("328"),
  Some("321.2"),
  Some("947.3"),
  Some("248.05"),
  Some("364"),
  Some("300"),
  Some("298"),
  Some("278"), // 31-40
  Some("265"),
  Some("251"),
  Some("63"),
  Some("238"),
  Some("240"),
  Some("240"),
  Some("235"),
  Some("230"),
  Some("233"),
  Some("217"), // 41-50
  Some("207"),
  Some("201"),
  Some("429"),
  Some("158.32"),
  Some("242"),
  Some("205"),
  Some("195"),
  Some("192"),
  Some("193"),
  Some("190"), // 51-60
  None,
  Some("196"),
  Some("182"),
  Some("240"),
  Some("182"),
  Some("167"),
  Some("165"),
  Some("168"),
  Some("160"),
  Some("154"), // 61-70
  Some("154"),
  Some("144"),
  Some("140"),
  Some("132"),
  Some("137"),
  Some("130"),
  Some("131"),
  Some("133"),
  Some("129.1"),
  Some("139.5"), // 71-80
  Some("129"),
  Some("127"),
  Some("122"),
  None,
  None,
  Some("93.65"),
  None,
  Some("92"),
  Some("120"),
  Some("118"), // 81-90
  Some("99.1"),
  Some("116"),
  None,
  None,
  None,
  None,
  None,
  None,
  None,
  None, // 91-100
  None,
  None,
  None,
  None,
  None,
  None,
  None,
  None,
  None,
  None, // 101-110
  None,
  None,
  None,
  None,
  None,
  None,
  None,
  None, // 111-118
];

static FUSION_HEATS: [Option<&str>; 118] = [
  Some("0.558"),
  Some("0.02"),
  Some("3"),
  Some("7.95"),
  Some("50"),
  Some("105"),
  Some("0.36"),
  Some("0.222"),
  Some("0.26"),
  Some("0.34"), // 1-10
  Some("2.6"),
  Some("8.7"),
  Some("10.7"),
  Some("50.2"),
  Some("0.64"),
  Some("1.73"),
  Some("3.2"),
  Some("1.18"),
  Some("2.33"),
  Some("8.54"), // 11-20
  Some("16"),
  Some("18.7"),
  Some("22.8"),
  Some("20.5"),
  Some("13.2"),
  Some("13.8"),
  Some("16.2"),
  Some("17.2"),
  Some("13.1"),
  Some("7.35"), // 21-30
  Some("5.59"),
  Some("31.8"),
  Some("27.7"),
  Some("5.4"),
  Some("5.8"),
  Some("1.64"),
  Some("2.19"),
  Some("8"),
  Some("11.4"),
  Some("21"), // 31-40
  Some("26.8"),
  Some("36"),
  Some("23"),
  Some("25.7"),
  Some("21.7"),
  Some("16.7"),
  Some("11.3"),
  Some("6.3"),
  Some("3.26"),
  Some("7"), // 41-50
  Some("19.7"),
  Some("17.5"),
  Some("7.76"),
  Some("2.3"),
  Some("2.09"),
  Some("8"),
  Some("6.3"),
  Some("5.5"),
  Some("6.9"),
  Some("7.1"), // 51-60
  Some("7.7"),
  Some("8.5"),
  Some("9.3"),
  Some("10"),
  Some("10.8"),
  Some("11.1"),
  Some("17"),
  Some("19.9"),
  Some("16.8"),
  Some("7.7"), // 61-70
  Some("22"),
  Some("25.5"),
  Some("36"),
  Some("35"),
  Some("33"),
  Some("31"),
  Some("26"),
  Some("20"),
  Some("12.5"),
  Some("2.29"), // 71-80
  Some("4.2"),
  Some("4.77"),
  Some("10.9"),
  Some("13"),
  Some("6"),
  Some("3"),
  Some("2"),
  Some("8"),
  Some("14"),
  Some("16"), // 81-90
  Some("15"),
  Some("14"),
  Some("10"),
  None,
  None,
  None,
  None,
  None,
  None,
  None, // 91-100
  None,
  None,
  None,
  None,
  None,
  None,
  None,
  None,
  None,
  None, // 101-110
  None,
  None,
  None,
  None,
  None,
  None,
  None,
  None, // 111-118
];

static VAPORIZATION_HEATS: [Option<&str>; 118] = [
  Some("0.452"),
  Some("0.083"),
  Some("147"),
  Some("297"),
  Some("507"),
  Some("715"),
  Some("2.79"),
  Some("3.41"),
  Some("3.27"),
  Some("1.75"), // 1-10
  Some("97.7"),
  Some("128"),
  Some("293"),
  Some("359"),
  Some("12.4"),
  Some("9.8"),
  Some("10.2"),
  Some("6.5"),
  Some("76.9"),
  Some("155"), // 11-20
  Some("318"),
  Some("425"),
  Some("453"),
  Some("339"),
  Some("220"),
  Some("347"),
  Some("375"),
  Some("378"),
  Some("300"),
  Some("119"), // 21-30
  Some("256"),
  Some("334"),
  Some("32.4"),
  Some("26"),
  Some("14.8"),
  Some("9.02"),
  Some("71"),
  Some("137"),
  Some("380"),
  Some("580"), // 31-40
  Some("690"),
  Some("600"),
  Some("550"),
  Some("580"),
  Some("495"),
  Some("380"),
  Some("255"),
  Some("100"),
  Some("230"),
  Some("290"), // 41-50
  Some("67"),
  Some("48"),
  Some("20.9"),
  Some("12.64"),
  Some("64"),
  Some("140"),
  Some("400"),
  Some("350"),
  Some("330"),
  Some("285"), // 51-60
  Some("290"),
  Some("175"),
  Some("175"),
  Some("305"),
  Some("295"),
  Some("280"),
  Some("265"),
  Some("285"),
  Some("250"),
  Some("160"), // 61-70
  Some("415"),
  Some("630"),
  Some("736"),
  Some("800"),
  Some("705"),
  Some("630"),
  Some("560"),
  Some("490"),
  Some("330"),
  Some("59.2"), // 71-80
  Some("165"),
  Some("178"),
  Some("160"),
  Some("100"),
  Some("40"),
  Some("17"),
  Some("64"),
  Some("125"),
  Some("400"),
  Some("530"), // 81-90
  Some("470"),
  Some("420"),
  Some("335"),
  Some("325"),
  None,
  None,
  None,
  None,
  None,
  None, // 91-100
  None,
  None,
  None,
  None,
  None,
  None,
  None,
  None,
  None,
  None, // 101-110
  None,
  None,
  None,
  None,
  None,
  None,
  None,
  None, // 111-118
];

pub(crate) fn make_quantity(magnitude: Expr, unit: &str) -> Expr {
  call("Quantity", vec![magnitude, str_expr(unit)])
}

fn make_bigfloat(value: f64, precision: f64) -> Expr {
  Expr::BigFloat(
    format_real_for_precision(value, precision as usize),
    precision,
  )
}

/// Format a real number using its shortest round-trip representation
/// (Rust's `{}` uses Ryu), so e.g. `3823.15_f64` prints as `3823.15`
/// rather than the IEEE-754 expansion `3823.150000000000091`. The
/// precision marker the caller appends covers significance separately.
fn format_real_for_precision(value: f64, _sig_digits: usize) -> String {
  if value == 0.0 {
    return "0.".to_string();
  }
  let s = format!("{value}");
  if s.contains('.') { s } else { format!("{s}.") }
}

fn missing_not_available() -> Expr {
  call1("Missing", str_expr("NotAvailable"))
}

fn missing_not_applicable() -> Expr {
  call1("Missing", str_expr("NotApplicable"))
}

static ELEMENTS: &[Element] = &[
  Element {
    atomic_number: 1,
    standard_name: "Hydrogen",
    abbreviation: "H",
    atomic_weight: "1.008",
    group: Some(1),
    period: 1,
    block: "s",
    electronegativity: Some(2.2),
    melting_point: Some(-259.14),
    boiling_point: Some(-252.87),
    atomic_radius: Some(53.0),
    electron_configuration: &[&[1]],
  },
  Element {
    atomic_number: 2,
    standard_name: "Helium",
    abbreviation: "He",
    atomic_weight: "4.002602",
    group: Some(18),
    period: 1,
    block: "s",
    electronegativity: None,
    melting_point: None,
    boiling_point: Some(-268.93),
    atomic_radius: Some(31.0),
    electron_configuration: &[&[2]],
  },
  Element {
    atomic_number: 3,
    standard_name: "Lithium",
    abbreviation: "Li",
    atomic_weight: "6.94",
    group: Some(1),
    period: 2,
    block: "s",
    electronegativity: Some(0.98),
    melting_point: Some(180.54),
    boiling_point: Some(1342.0),
    atomic_radius: Some(167.0),
    electron_configuration: &[&[2], &[1]],
  },
  Element {
    atomic_number: 4,
    standard_name: "Beryllium",
    abbreviation: "Be",
    atomic_weight: "9.0121831",
    group: Some(2),
    period: 2,
    block: "s",
    electronegativity: Some(1.57),
    melting_point: Some(1287.0),
    boiling_point: Some(2470.0),
    atomic_radius: Some(112.0),
    electron_configuration: &[&[2], &[2]],
  },
  Element {
    atomic_number: 5,
    standard_name: "Boron",
    abbreviation: "B",
    atomic_weight: "10.81",
    group: Some(13),
    period: 2,
    block: "p",
    electronegativity: Some(2.04),
    melting_point: Some(2075.0),
    boiling_point: Some(4000.0),
    atomic_radius: Some(87.0),
    electron_configuration: &[&[2], &[2, 1]],
  },
  Element {
    atomic_number: 6,
    standard_name: "Carbon",
    abbreviation: "C",
    atomic_weight: "12.011",
    group: Some(14),
    period: 2,
    block: "p",
    electronegativity: Some(2.55),
    melting_point: Some(3550.0),
    boiling_point: Some(4027.0),
    atomic_radius: Some(67.0),
    electron_configuration: &[&[2], &[2, 2]],
  },
  Element {
    atomic_number: 7,
    standard_name: "Nitrogen",
    abbreviation: "N",
    atomic_weight: "14.007",
    group: Some(15),
    period: 2,
    block: "p",
    electronegativity: Some(3.04),
    melting_point: Some(-210.1),
    boiling_point: Some(-195.79),
    atomic_radius: Some(56.0),
    electron_configuration: &[&[2], &[2, 3]],
  },
  Element {
    atomic_number: 8,
    standard_name: "Oxygen",
    abbreviation: "O",
    atomic_weight: "15.999",
    group: Some(16),
    period: 2,
    block: "p",
    electronegativity: Some(3.44),
    melting_point: Some(-218.3),
    boiling_point: Some(-182.9),
    atomic_radius: Some(48.0),
    electron_configuration: &[&[2], &[2, 4]],
  },
  Element {
    atomic_number: 9,
    standard_name: "Fluorine",
    abbreviation: "F",
    atomic_weight: "18.998403162",
    group: Some(17),
    period: 2,
    block: "p",
    electronegativity: Some(3.98),
    melting_point: Some(-219.6),
    boiling_point: Some(-188.12),
    atomic_radius: Some(42.0),
    electron_configuration: &[&[2], &[2, 5]],
  },
  Element {
    atomic_number: 10,
    standard_name: "Neon",
    abbreviation: "Ne",
    atomic_weight: "20.1797",
    group: Some(18),
    period: 2,
    block: "p",
    electronegativity: None,
    melting_point: Some(-248.59),
    boiling_point: Some(-246.08),
    atomic_radius: Some(38.0),
    electron_configuration: &[&[2], &[2, 6]],
  },
  Element {
    atomic_number: 11,
    standard_name: "Sodium",
    abbreviation: "Na",
    atomic_weight: "22.98976928",
    group: Some(1),
    period: 3,
    block: "s",
    electronegativity: Some(0.93),
    melting_point: Some(97.72),
    boiling_point: Some(883.0),
    atomic_radius: Some(190.0),
    electron_configuration: &[&[2], &[2, 6], &[1]],
  },
  Element {
    atomic_number: 12,
    standard_name: "Magnesium",
    abbreviation: "Mg",
    atomic_weight: "24.305",
    group: Some(2),
    period: 3,
    block: "s",
    electronegativity: Some(1.31),
    melting_point: Some(650.0),
    boiling_point: Some(1090.0),
    atomic_radius: Some(145.0),
    electron_configuration: &[&[2], &[2, 6], &[2]],
  },
  Element {
    atomic_number: 13,
    standard_name: "Aluminum",
    abbreviation: "Al",
    atomic_weight: "26.9815384",
    group: Some(13),
    period: 3,
    block: "p",
    electronegativity: Some(1.61),
    melting_point: Some(660.32),
    boiling_point: Some(2519.0),
    atomic_radius: Some(118.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 1]],
  },
  Element {
    atomic_number: 14,
    standard_name: "Silicon",
    abbreviation: "Si",
    atomic_weight: "28.085",
    group: Some(14),
    period: 3,
    block: "p",
    electronegativity: Some(1.9),
    melting_point: Some(1414.0),
    boiling_point: Some(2900.0),
    atomic_radius: Some(111.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 2]],
  },
  Element {
    atomic_number: 15,
    standard_name: "Phosphorus",
    abbreviation: "P",
    atomic_weight: "30.973761998",
    group: Some(15),
    period: 3,
    block: "p",
    electronegativity: Some(2.19),
    melting_point: Some(44.2),
    boiling_point: Some(280.5),
    atomic_radius: Some(98.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 3]],
  },
  Element {
    atomic_number: 16,
    standard_name: "Sulfur",
    abbreviation: "S",
    atomic_weight: "32.06",
    group: Some(16),
    period: 3,
    block: "p",
    electronegativity: Some(2.58),
    melting_point: Some(115.21),
    boiling_point: Some(444.72),
    atomic_radius: Some(88.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 4]],
  },
  Element {
    atomic_number: 17,
    standard_name: "Chlorine",
    abbreviation: "Cl",
    atomic_weight: "35.45",
    group: Some(17),
    period: 3,
    block: "p",
    electronegativity: Some(3.16),
    melting_point: Some(-101.5),
    boiling_point: Some(-34.04),
    atomic_radius: Some(79.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 5]],
  },
  Element {
    atomic_number: 18,
    standard_name: "Argon",
    abbreviation: "Ar",
    atomic_weight: "39.95",
    group: Some(18),
    period: 3,
    block: "p",
    electronegativity: None,
    melting_point: Some(-189.3),
    boiling_point: Some(-185.8),
    atomic_radius: Some(71.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6]],
  },
  Element {
    atomic_number: 19,
    standard_name: "Potassium",
    abbreviation: "K",
    atomic_weight: "39.0983",
    group: Some(1),
    period: 4,
    block: "s",
    electronegativity: Some(0.82),
    melting_point: Some(63.38),
    boiling_point: Some(759.0),
    atomic_radius: Some(243.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6], &[1]],
  },
  Element {
    atomic_number: 20,
    standard_name: "Calcium",
    abbreviation: "Ca",
    atomic_weight: "40.078",
    group: Some(2),
    period: 4,
    block: "s",
    electronegativity: Some(1.0),
    melting_point: Some(842.0),
    boiling_point: Some(1484.0),
    atomic_radius: Some(194.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6], &[2]],
  },
  Element {
    atomic_number: 21,
    standard_name: "Scandium",
    abbreviation: "Sc",
    atomic_weight: "44.955907",
    group: Some(3),
    period: 4,
    block: "d",
    electronegativity: Some(1.36),
    melting_point: Some(1541.0),
    boiling_point: Some(2830.0),
    atomic_radius: Some(184.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 1], &[2]],
  },
  Element {
    atomic_number: 22,
    standard_name: "Titanium",
    abbreviation: "Ti",
    atomic_weight: "47.867",
    group: Some(4),
    period: 4,
    block: "d",
    electronegativity: Some(1.54),
    melting_point: Some(1668.0),
    boiling_point: Some(3287.0),
    atomic_radius: Some(176.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 2], &[2]],
  },
  Element {
    atomic_number: 23,
    standard_name: "Vanadium",
    abbreviation: "V",
    atomic_weight: "50.9415",
    group: Some(5),
    period: 4,
    block: "d",
    electronegativity: Some(1.63),
    melting_point: Some(1910.0),
    boiling_point: Some(3407.0),
    atomic_radius: Some(171.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 3], &[2]],
  },
  Element {
    atomic_number: 24,
    standard_name: "Chromium",
    abbreviation: "Cr",
    atomic_weight: "51.9961",
    group: Some(6),
    period: 4,
    block: "d",
    electronegativity: Some(1.66),
    melting_point: Some(1907.0),
    boiling_point: Some(2671.0),
    atomic_radius: Some(166.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 5], &[1]],
  },
  Element {
    atomic_number: 25,
    standard_name: "Manganese",
    abbreviation: "Mn",
    atomic_weight: "54.938043",
    group: Some(7),
    period: 4,
    block: "d",
    electronegativity: Some(1.55),
    melting_point: Some(1246.0),
    boiling_point: Some(2061.0),
    atomic_radius: Some(161.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 5], &[2]],
  },
  Element {
    atomic_number: 26,
    standard_name: "Iron",
    abbreviation: "Fe",
    atomic_weight: "55.845",
    group: Some(8),
    period: 4,
    block: "d",
    electronegativity: Some(1.83),
    melting_point: Some(1538.0),
    boiling_point: Some(2861.0),
    atomic_radius: Some(156.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 6], &[2]],
  },
  Element {
    atomic_number: 27,
    standard_name: "Cobalt",
    abbreviation: "Co",
    atomic_weight: "58.933194",
    group: Some(9),
    period: 4,
    block: "d",
    electronegativity: Some(1.88),
    melting_point: Some(1495.0),
    boiling_point: Some(2927.0),
    atomic_radius: Some(152.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 7], &[2]],
  },
  Element {
    atomic_number: 28,
    standard_name: "Nickel",
    abbreviation: "Ni",
    atomic_weight: "58.6934",
    group: Some(10),
    period: 4,
    block: "d",
    electronegativity: Some(1.91),
    melting_point: Some(1455.0),
    boiling_point: Some(2913.0),
    atomic_radius: Some(149.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 8], &[2]],
  },
  Element {
    atomic_number: 29,
    standard_name: "Copper",
    abbreviation: "Cu",
    atomic_weight: "63.546",
    group: Some(11),
    period: 4,
    block: "d",
    electronegativity: Some(1.9),
    melting_point: Some(1084.62),
    boiling_point: Some(2562.0),
    atomic_radius: Some(145.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[1]],
  },
  Element {
    atomic_number: 30,
    standard_name: "Zinc",
    abbreviation: "Zn",
    atomic_weight: "65.38",
    group: Some(12),
    period: 4,
    block: "d",
    electronegativity: Some(1.65),
    melting_point: Some(419.53),
    boiling_point: Some(907.0),
    atomic_radius: Some(142.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2]],
  },
  Element {
    atomic_number: 31,
    standard_name: "Gallium",
    abbreviation: "Ga",
    atomic_weight: "69.723",
    group: Some(13),
    period: 4,
    block: "p",
    electronegativity: Some(1.81),
    melting_point: Some(29.76),
    boiling_point: Some(2204.0),
    atomic_radius: Some(136.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 1]],
  },
  Element {
    atomic_number: 32,
    standard_name: "Germanium",
    abbreviation: "Ge",
    atomic_weight: "72.63",
    group: Some(14),
    period: 4,
    block: "p",
    electronegativity: Some(2.01),
    melting_point: Some(938.3),
    boiling_point: Some(2820.0),
    atomic_radius: Some(125.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 2]],
  },
  Element {
    atomic_number: 33,
    standard_name: "Arsenic",
    abbreviation: "As",
    atomic_weight: "74.921595",
    group: Some(15),
    period: 4,
    block: "p",
    electronegativity: Some(2.18),
    melting_point: Some(817.0),
    boiling_point: Some(614.0),
    atomic_radius: Some(114.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 3]],
  },
  Element {
    atomic_number: 34,
    standard_name: "Selenium",
    abbreviation: "Se",
    atomic_weight: "78.971",
    group: Some(16),
    period: 4,
    block: "p",
    electronegativity: Some(2.55),
    melting_point: Some(221.0),
    boiling_point: Some(685.0),
    atomic_radius: Some(103.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 4]],
  },
  Element {
    atomic_number: 35,
    standard_name: "Bromine",
    abbreviation: "Br",
    atomic_weight: "79.904",
    group: Some(17),
    period: 4,
    block: "p",
    electronegativity: Some(2.96),
    melting_point: Some(-7.3),
    boiling_point: Some(59.0),
    atomic_radius: Some(94.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 5]],
  },
  Element {
    atomic_number: 36,
    standard_name: "Krypton",
    abbreviation: "Kr",
    atomic_weight: "83.798",
    group: Some(18),
    period: 4,
    block: "p",
    electronegativity: Some(3.0),
    melting_point: Some(-157.36),
    boiling_point: Some(-153.22),
    atomic_radius: Some(88.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 6]],
  },
  Element {
    atomic_number: 37,
    standard_name: "Rubidium",
    abbreviation: "Rb",
    atomic_weight: "85.4678",
    group: Some(1),
    period: 5,
    block: "s",
    electronegativity: Some(0.82),
    melting_point: Some(39.31),
    boiling_point: Some(688.0),
    atomic_radius: Some(265.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 6], &[1]],
  },
  Element {
    atomic_number: 38,
    standard_name: "Strontium",
    abbreviation: "Sr",
    atomic_weight: "87.62",
    group: Some(2),
    period: 5,
    block: "s",
    electronegativity: Some(0.95),
    melting_point: Some(777.0),
    boiling_point: Some(1382.0),
    atomic_radius: Some(219.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 6], &[2]],
  },
  Element {
    atomic_number: 39,
    standard_name: "Yttrium",
    abbreviation: "Y",
    atomic_weight: "88.905838",
    group: Some(3),
    period: 5,
    block: "d",
    electronegativity: Some(1.22),
    melting_point: Some(1526.0),
    boiling_point: Some(3345.0),
    atomic_radius: Some(212.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 6, 1], &[2]],
  },
  Element {
    atomic_number: 40,
    standard_name: "Zirconium",
    abbreviation: "Zr",
    atomic_weight: "91.224",
    group: Some(4),
    period: 5,
    block: "d",
    electronegativity: Some(1.33),
    melting_point: Some(1855.0),
    boiling_point: Some(4409.0),
    atomic_radius: Some(206.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 6, 2], &[2]],
  },
  Element {
    atomic_number: 41,
    standard_name: "Niobium",
    abbreviation: "Nb",
    atomic_weight: "92.90637",
    group: Some(5),
    period: 5,
    block: "d",
    electronegativity: Some(1.6),
    melting_point: Some(2477.0),
    boiling_point: Some(4744.0),
    atomic_radius: Some(198.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 6, 4], &[1]],
  },
  Element {
    atomic_number: 42,
    standard_name: "Molybdenum",
    abbreviation: "Mo",
    atomic_weight: "95.95",
    group: Some(6),
    period: 5,
    block: "d",
    electronegativity: Some(2.16),
    melting_point: Some(2623.0),
    boiling_point: Some(4639.0),
    atomic_radius: Some(190.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 6, 5], &[1]],
  },
  Element {
    atomic_number: 43,
    standard_name: "Technetium",
    abbreviation: "Tc",
    atomic_weight: "97.",
    group: Some(7),
    period: 5,
    block: "d",
    electronegativity: Some(1.9),
    melting_point: Some(2157.0),
    boiling_point: Some(4265.0),
    atomic_radius: Some(183.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 6, 5], &[2]],
  },
  Element {
    atomic_number: 44,
    standard_name: "Ruthenium",
    abbreviation: "Ru",
    atomic_weight: "101.07",
    group: Some(8),
    period: 5,
    block: "d",
    electronegativity: Some(2.2),
    melting_point: Some(2334.0),
    boiling_point: Some(4150.0),
    atomic_radius: Some(178.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 6, 7], &[1]],
  },
  Element {
    atomic_number: 45,
    standard_name: "Rhodium",
    abbreviation: "Rh",
    atomic_weight: "102.90549",
    group: Some(9),
    period: 5,
    block: "d",
    electronegativity: Some(2.28),
    melting_point: Some(1964.0),
    boiling_point: Some(3695.0),
    atomic_radius: Some(173.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 6, 8], &[1]],
  },
  Element {
    atomic_number: 46,
    standard_name: "Palladium",
    abbreviation: "Pd",
    atomic_weight: "106.42",
    group: Some(10),
    period: 5,
    block: "d",
    electronegativity: Some(2.2),
    melting_point: Some(1554.9),
    boiling_point: Some(2963.0),
    atomic_radius: Some(169.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 6, 10]],
  },
  Element {
    atomic_number: 47,
    standard_name: "Silver",
    abbreviation: "Ag",
    atomic_weight: "107.8682",
    group: Some(11),
    period: 5,
    block: "d",
    electronegativity: Some(1.93),
    melting_point: Some(961.78),
    boiling_point: Some(2162.0),
    atomic_radius: Some(165.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 6, 10], &[1]],
  },
  Element {
    atomic_number: 48,
    standard_name: "Cadmium",
    abbreviation: "Cd",
    atomic_weight: "112.414",
    group: Some(12),
    period: 5,
    block: "d",
    electronegativity: Some(1.69),
    melting_point: Some(321.07),
    boiling_point: Some(767.0),
    atomic_radius: Some(161.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 6, 10], &[2]],
  },
  Element {
    atomic_number: 49,
    standard_name: "Indium",
    abbreviation: "In",
    atomic_weight: "114.818",
    group: Some(13),
    period: 5,
    block: "p",
    electronegativity: Some(1.78),
    melting_point: Some(156.6),
    boiling_point: Some(2072.0),
    atomic_radius: Some(156.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 6, 10], &[2, 1]],
  },
  Element {
    atomic_number: 50,
    standard_name: "Tin",
    abbreviation: "Sn",
    atomic_weight: "118.71",
    group: Some(14),
    period: 5,
    block: "p",
    electronegativity: Some(1.96),
    melting_point: Some(231.93),
    boiling_point: Some(2602.0),
    atomic_radius: Some(145.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 6, 10], &[2, 2]],
  },
  Element {
    atomic_number: 51,
    standard_name: "Antimony",
    abbreviation: "Sb",
    atomic_weight: "121.76",
    group: Some(15),
    period: 5,
    block: "p",
    electronegativity: Some(2.05),
    melting_point: Some(630.63),
    boiling_point: Some(1587.0),
    atomic_radius: Some(133.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 6, 10], &[2, 3]],
  },
  Element {
    atomic_number: 52,
    standard_name: "Tellurium",
    abbreviation: "Te",
    atomic_weight: "127.6",
    group: Some(16),
    period: 5,
    block: "p",
    electronegativity: Some(2.1),
    melting_point: Some(449.51),
    boiling_point: Some(988.0),
    atomic_radius: Some(123.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 6, 10], &[2, 4]],
  },
  Element {
    atomic_number: 53,
    standard_name: "Iodine",
    abbreviation: "I",
    atomic_weight: "126.90447",
    group: Some(17),
    period: 5,
    block: "p",
    electronegativity: Some(2.66),
    melting_point: Some(113.7),
    boiling_point: Some(184.3),
    atomic_radius: Some(115.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 6, 10], &[2, 5]],
  },
  Element {
    atomic_number: 54,
    standard_name: "Xenon",
    abbreviation: "Xe",
    atomic_weight: "131.293",
    group: Some(18),
    period: 5,
    block: "p",
    electronegativity: Some(2.6),
    melting_point: Some(-111.8),
    boiling_point: Some(-108.0),
    atomic_radius: Some(108.0),
    electron_configuration: &[&[2], &[2, 6], &[2, 6, 10], &[2, 6, 10], &[2, 6]],
  },
  Element {
    atomic_number: 55,
    standard_name: "Cesium",
    abbreviation: "Cs",
    atomic_weight: "132.90545196",
    group: Some(1),
    period: 6,
    block: "s",
    electronegativity: Some(0.79),
    melting_point: Some(28.44),
    boiling_point: Some(671.0),
    atomic_radius: Some(298.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10],
      &[2, 6],
      &[1],
    ],
  },
  Element {
    atomic_number: 56,
    standard_name: "Barium",
    abbreviation: "Ba",
    atomic_weight: "137.327",
    group: Some(2),
    period: 6,
    block: "s",
    electronegativity: Some(0.89),
    melting_point: Some(727.0),
    boiling_point: Some(1870.0),
    atomic_radius: Some(253.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10],
      &[2, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 57,
    standard_name: "Lanthanum",
    abbreviation: "La",
    atomic_weight: "138.90547",
    group: None,
    period: 6,
    block: "f",
    electronegativity: Some(1.1),
    melting_point: Some(920.0),
    boiling_point: Some(3464.0),
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10],
      &[2, 6, 1],
      &[2],
    ],
  },
  Element {
    atomic_number: 58,
    standard_name: "Cerium",
    abbreviation: "Ce",
    atomic_weight: "140.116",
    group: None,
    period: 6,
    block: "f",
    electronegativity: Some(1.12),
    melting_point: Some(798.0),
    boiling_point: Some(3360.0),
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 1],
      &[2, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 59,
    standard_name: "Praseodymium",
    abbreviation: "Pr",
    atomic_weight: "140.90766",
    group: None,
    period: 6,
    block: "f",
    electronegativity: Some(1.13),
    melting_point: Some(931.0),
    boiling_point: Some(3290.0),
    atomic_radius: Some(247.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 3],
      &[2, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 60,
    standard_name: "Neodymium",
    abbreviation: "Nd",
    atomic_weight: "144.242",
    group: None,
    period: 6,
    block: "f",
    electronegativity: Some(1.14),
    melting_point: Some(1021.0),
    boiling_point: Some(3100.0),
    atomic_radius: Some(206.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 4],
      &[2, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 61,
    standard_name: "Promethium",
    abbreviation: "Pm",
    atomic_weight: "145.",
    group: None,
    period: 6,
    block: "f",
    electronegativity: None,
    melting_point: Some(1100.0),
    boiling_point: Some(3000.0),
    atomic_radius: Some(205.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 5],
      &[2, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 62,
    standard_name: "Samarium",
    abbreviation: "Sm",
    atomic_weight: "150.36",
    group: None,
    period: 6,
    block: "f",
    electronegativity: Some(1.17),
    melting_point: Some(1072.0),
    boiling_point: Some(1803.0),
    atomic_radius: Some(238.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 6],
      &[2, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 63,
    standard_name: "Europium",
    abbreviation: "Eu",
    atomic_weight: "151.964",
    group: None,
    period: 6,
    block: "f",
    electronegativity: None,
    melting_point: Some(822.0),
    boiling_point: Some(1527.0),
    atomic_radius: Some(231.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 7],
      &[2, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 64,
    standard_name: "Gadolinium",
    abbreviation: "Gd",
    atomic_weight: "157.25",
    group: None,
    period: 6,
    block: "f",
    electronegativity: Some(1.2),
    melting_point: Some(1313.0),
    boiling_point: Some(3250.0),
    atomic_radius: Some(233.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 7],
      &[2, 6, 1],
      &[2],
    ],
  },
  Element {
    atomic_number: 65,
    standard_name: "Terbium",
    abbreviation: "Tb",
    atomic_weight: "158.925354",
    group: None,
    period: 6,
    block: "f",
    electronegativity: None,
    melting_point: Some(1356.0),
    boiling_point: Some(3230.0),
    atomic_radius: Some(225.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 9],
      &[2, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 66,
    standard_name: "Dysprosium",
    abbreviation: "Dy",
    atomic_weight: "162.5",
    group: None,
    period: 6,
    block: "f",
    electronegativity: Some(1.22),
    melting_point: Some(1412.0),
    boiling_point: Some(2567.0),
    atomic_radius: Some(228.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 10],
      &[2, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 67,
    standard_name: "Holmium",
    abbreviation: "Ho",
    atomic_weight: "164.930329",
    group: None,
    period: 6,
    block: "f",
    electronegativity: Some(1.23),
    melting_point: Some(1474.0),
    boiling_point: Some(2700.0),
    atomic_radius: Some(226.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 11],
      &[2, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 68,
    standard_name: "Erbium",
    abbreviation: "Er",
    atomic_weight: "167.259",
    group: None,
    period: 6,
    block: "f",
    electronegativity: Some(1.24),
    melting_point: Some(1497.0),
    boiling_point: Some(2868.0),
    atomic_radius: Some(226.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 12],
      &[2, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 69,
    standard_name: "Thulium",
    abbreviation: "Tm",
    atomic_weight: "168.934219",
    group: None,
    period: 6,
    block: "f",
    electronegativity: Some(1.25),
    melting_point: Some(1545.0),
    boiling_point: Some(1950.0),
    atomic_radius: Some(222.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 13],
      &[2, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 70,
    standard_name: "Ytterbium",
    abbreviation: "Yb",
    atomic_weight: "173.045",
    group: None,
    period: 6,
    block: "f",
    electronegativity: None,
    melting_point: Some(819.0),
    boiling_point: Some(1196.0),
    atomic_radius: Some(222.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 71,
    standard_name: "Lutetium",
    abbreviation: "Lu",
    atomic_weight: "174.9668",
    group: Some(3),
    period: 6,
    block: "d",
    electronegativity: Some(1.27),
    melting_point: Some(1663.0),
    boiling_point: Some(3402.0),
    atomic_radius: Some(217.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 1],
      &[2],
    ],
  },
  Element {
    atomic_number: 72,
    standard_name: "Hafnium",
    abbreviation: "Hf",
    atomic_weight: "178.486",
    group: Some(4),
    period: 6,
    block: "d",
    electronegativity: Some(1.3),
    melting_point: Some(2233.0),
    boiling_point: Some(4603.0),
    atomic_radius: Some(208.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 2],
      &[2],
    ],
  },
  Element {
    atomic_number: 73,
    standard_name: "Tantalum",
    abbreviation: "Ta",
    atomic_weight: "180.94788",
    group: Some(5),
    period: 6,
    block: "d",
    electronegativity: Some(1.5),
    melting_point: Some(3017.0),
    boiling_point: Some(5458.0),
    atomic_radius: Some(200.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 3],
      &[2],
    ],
  },
  Element {
    atomic_number: 74,
    standard_name: "Tungsten",
    abbreviation: "W",
    atomic_weight: "183.84",
    group: Some(6),
    period: 6,
    block: "d",
    electronegativity: Some(2.36),
    melting_point: Some(3422.0),
    boiling_point: Some(5555.0),
    atomic_radius: Some(193.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 4],
      &[2],
    ],
  },
  Element {
    atomic_number: 75,
    standard_name: "Rhenium",
    abbreviation: "Re",
    atomic_weight: "186.207",
    group: Some(7),
    period: 6,
    block: "d",
    electronegativity: Some(1.9),
    melting_point: Some(3186.0),
    boiling_point: Some(5596.0),
    atomic_radius: Some(188.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 5],
      &[2],
    ],
  },
  Element {
    atomic_number: 76,
    standard_name: "Osmium",
    abbreviation: "Os",
    atomic_weight: "190.23",
    group: Some(8),
    period: 6,
    block: "d",
    electronegativity: Some(2.2),
    melting_point: Some(3033.0),
    boiling_point: Some(5012.0),
    atomic_radius: Some(185.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 77,
    standard_name: "Iridium",
    abbreviation: "Ir",
    atomic_weight: "192.217",
    group: Some(9),
    period: 6,
    block: "d",
    electronegativity: Some(2.2),
    melting_point: Some(2466.0),
    boiling_point: Some(4428.0),
    atomic_radius: Some(180.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 7],
      &[2],
    ],
  },
  Element {
    atomic_number: 78,
    standard_name: "Platinum",
    abbreviation: "Pt",
    atomic_weight: "195.084",
    group: Some(10),
    period: 6,
    block: "d",
    electronegativity: Some(2.28),
    melting_point: Some(1768.3),
    boiling_point: Some(3825.0),
    atomic_radius: Some(177.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 9],
      &[1],
    ],
  },
  Element {
    atomic_number: 79,
    standard_name: "Gold",
    abbreviation: "Au",
    atomic_weight: "196.96657",
    group: Some(11),
    period: 6,
    block: "d",
    electronegativity: Some(2.54),
    melting_point: Some(1064.18),
    boiling_point: Some(2856.0),
    atomic_radius: Some(174.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10],
      &[1],
    ],
  },
  Element {
    atomic_number: 80,
    standard_name: "Mercury",
    abbreviation: "Hg",
    atomic_weight: "200.592",
    group: Some(12),
    period: 6,
    block: "d",
    electronegativity: Some(2.0),
    melting_point: Some(-38.83),
    boiling_point: Some(356.73),
    atomic_radius: Some(171.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10],
      &[2],
    ],
  },
  Element {
    atomic_number: 81,
    standard_name: "Thallium",
    abbreviation: "Tl",
    atomic_weight: "204.38",
    group: Some(13),
    period: 6,
    block: "p",
    electronegativity: Some(1.62),
    melting_point: Some(304.0),
    boiling_point: Some(1473.0),
    atomic_radius: Some(156.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10],
      &[2, 1],
    ],
  },
  Element {
    atomic_number: 82,
    standard_name: "Lead",
    abbreviation: "Pb",
    atomic_weight: "207.2",
    group: Some(14),
    period: 6,
    block: "p",
    electronegativity: Some(2.33),
    melting_point: Some(327.46),
    boiling_point: Some(1749.0),
    atomic_radius: Some(154.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10],
      &[2, 2],
    ],
  },
  Element {
    atomic_number: 83,
    standard_name: "Bismuth",
    abbreviation: "Bi",
    atomic_weight: "208.9804",
    group: Some(15),
    period: 6,
    block: "p",
    electronegativity: Some(2.02),
    melting_point: Some(271.3),
    boiling_point: Some(1564.0),
    atomic_radius: Some(143.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10],
      &[2, 3],
    ],
  },
  Element {
    atomic_number: 84,
    standard_name: "Polonium",
    abbreviation: "Po",
    atomic_weight: "209.",
    group: Some(16),
    period: 6,
    block: "p",
    electronegativity: Some(2.0),
    melting_point: Some(254.0),
    boiling_point: Some(962.0),
    atomic_radius: Some(135.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10],
      &[2, 4],
    ],
  },
  Element {
    atomic_number: 85,
    standard_name: "Astatine",
    abbreviation: "At",
    atomic_weight: "210.",
    group: Some(17),
    period: 6,
    block: "p",
    electronegativity: Some(2.2),
    melting_point: Some(302.0),
    boiling_point: None,
    atomic_radius: Some(127.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10],
      &[2, 5],
    ],
  },
  Element {
    atomic_number: 86,
    standard_name: "Radon",
    abbreviation: "Rn",
    atomic_weight: "222.",
    group: Some(18),
    period: 6,
    block: "p",
    electronegativity: None,
    melting_point: Some(-71.0),
    boiling_point: Some(-61.7),
    atomic_radius: Some(120.0),
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10],
      &[2, 6],
    ],
  },
  Element {
    atomic_number: 87,
    standard_name: "Francium",
    abbreviation: "Fr",
    atomic_weight: "223.",
    group: Some(1),
    period: 7,
    block: "s",
    electronegativity: Some(0.7),
    melting_point: None,
    boiling_point: None,
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10],
      &[2, 6],
      &[1],
    ],
  },
  Element {
    atomic_number: 88,
    standard_name: "Radium",
    abbreviation: "Ra",
    atomic_weight: "226.",
    group: Some(2),
    period: 7,
    block: "s",
    electronegativity: Some(0.9),
    melting_point: Some(700.0),
    boiling_point: Some(1737.0),
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10],
      &[2, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 89,
    standard_name: "Actinium",
    abbreviation: "Ac",
    atomic_weight: "227.",
    group: None,
    period: 7,
    block: "f",
    electronegativity: Some(1.1),
    melting_point: Some(1050.0),
    boiling_point: Some(3200.0),
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10],
      &[2, 6, 1],
      &[2],
    ],
  },
  Element {
    atomic_number: 90,
    standard_name: "Thorium",
    abbreviation: "Th",
    atomic_weight: "232.0377",
    group: None,
    period: 7,
    block: "f",
    electronegativity: Some(1.3),
    melting_point: Some(1750.0),
    boiling_point: Some(4820.0),
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10],
      &[2, 6, 2],
      &[2],
    ],
  },
  Element {
    atomic_number: 91,
    standard_name: "Protactinium",
    abbreviation: "Pa",
    atomic_weight: "231.03588",
    group: None,
    period: 7,
    block: "f",
    electronegativity: Some(1.5),
    melting_point: Some(1572.0),
    boiling_point: Some(4000.0),
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 2],
      &[2, 6, 1],
      &[2],
    ],
  },
  Element {
    atomic_number: 92,
    standard_name: "Uranium",
    abbreviation: "U",
    atomic_weight: "238.02891",
    group: None,
    period: 7,
    block: "f",
    electronegativity: Some(1.38),
    melting_point: Some(1135.0),
    boiling_point: Some(3927.0),
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 3],
      &[2, 6, 1],
      &[2],
    ],
  },
  Element {
    atomic_number: 93,
    standard_name: "Neptunium",
    abbreviation: "Np",
    atomic_weight: "237.",
    group: None,
    period: 7,
    block: "f",
    electronegativity: Some(1.36),
    melting_point: Some(644.0),
    boiling_point: Some(4000.0),
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 4],
      &[2, 6, 1],
      &[2],
    ],
  },
  Element {
    atomic_number: 94,
    standard_name: "Plutonium",
    abbreviation: "Pu",
    atomic_weight: "244.",
    group: None,
    period: 7,
    block: "f",
    electronegativity: Some(1.28),
    melting_point: Some(640.0),
    boiling_point: Some(3230.0),
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 6],
      &[2, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 95,
    standard_name: "Americium",
    abbreviation: "Am",
    atomic_weight: "243.",
    group: None,
    period: 7,
    block: "f",
    electronegativity: Some(1.3),
    melting_point: Some(1176.0),
    boiling_point: Some(2011.0),
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 7],
      &[2, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 96,
    standard_name: "Curium",
    abbreviation: "Cm",
    atomic_weight: "247.",
    group: None,
    period: 7,
    block: "f",
    electronegativity: Some(1.3),
    melting_point: Some(1345.0),
    boiling_point: Some(3110.0),
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 7],
      &[2, 6, 1],
      &[2],
    ],
  },
  Element {
    atomic_number: 97,
    standard_name: "Berkelium",
    abbreviation: "Bk",
    atomic_weight: "247.",
    group: None,
    period: 7,
    block: "f",
    electronegativity: Some(1.3),
    melting_point: Some(1050.0),
    boiling_point: None,
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 9],
      &[2, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 98,
    standard_name: "Californium",
    abbreviation: "Cf",
    atomic_weight: "251.",
    group: None,
    period: 7,
    block: "f",
    electronegativity: Some(1.3),
    melting_point: Some(900.0),
    boiling_point: None,
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 10],
      &[2, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 99,
    standard_name: "Einsteinium",
    abbreviation: "Es",
    atomic_weight: "252.",
    group: None,
    period: 7,
    block: "f",
    electronegativity: Some(1.3),
    melting_point: Some(860.0),
    boiling_point: None,
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 11],
      &[2, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 100,
    standard_name: "Fermium",
    abbreviation: "Fm",
    atomic_weight: "257.",
    group: None,
    period: 7,
    block: "f",
    electronegativity: Some(1.3),
    melting_point: Some(1527.0),
    boiling_point: None,
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 12],
      &[2, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 101,
    standard_name: "Mendelevium",
    abbreviation: "Md",
    atomic_weight: "258.",
    group: None,
    period: 7,
    block: "f",
    electronegativity: Some(1.3),
    melting_point: Some(827.0),
    boiling_point: None,
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 13],
      &[2, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 102,
    standard_name: "Nobelium",
    abbreviation: "No",
    atomic_weight: "259.",
    group: None,
    period: 7,
    block: "f",
    electronegativity: Some(1.3),
    melting_point: Some(827.0),
    boiling_point: None,
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 14],
      &[2, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 103,
    standard_name: "Lawrencium",
    abbreviation: "Lr",
    atomic_weight: "262.",
    group: Some(3),
    period: 7,
    block: "d",
    electronegativity: None,
    melting_point: Some(1627.0),
    boiling_point: None,
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 14],
      &[2, 6, 1],
      &[2],
    ],
  },
  Element {
    atomic_number: 104,
    standard_name: "Rutherfordium",
    abbreviation: "Rf",
    atomic_weight: "267.",
    group: Some(4),
    period: 7,
    block: "d",
    electronegativity: None,
    melting_point: None,
    boiling_point: None,
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 14],
      &[2, 6, 2],
      &[2],
    ],
  },
  Element {
    atomic_number: 105,
    standard_name: "Dubnium",
    abbreviation: "Db",
    atomic_weight: "268.",
    group: Some(5),
    period: 7,
    block: "d",
    electronegativity: None,
    melting_point: None,
    boiling_point: None,
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 14],
      &[2, 6, 3],
      &[2],
    ],
  },
  Element {
    atomic_number: 106,
    standard_name: "Seaborgium",
    abbreviation: "Sg",
    atomic_weight: "269.",
    group: Some(6),
    period: 7,
    block: "d",
    electronegativity: None,
    melting_point: None,
    boiling_point: None,
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 14],
      &[2, 6, 4],
      &[2],
    ],
  },
  Element {
    atomic_number: 107,
    standard_name: "Bohrium",
    abbreviation: "Bh",
    atomic_weight: "270.",
    group: Some(7),
    period: 7,
    block: "d",
    electronegativity: None,
    melting_point: None,
    boiling_point: None,
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 14],
      &[2, 6, 5],
      &[2],
    ],
  },
  Element {
    atomic_number: 108,
    standard_name: "Hassium",
    abbreviation: "Hs",
    atomic_weight: "269.",
    group: Some(8),
    period: 7,
    block: "d",
    electronegativity: None,
    melting_point: None,
    boiling_point: None,
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 14],
      &[2, 6, 6],
      &[2],
    ],
  },
  Element {
    atomic_number: 109,
    standard_name: "Meitnerium",
    abbreviation: "Mt",
    atomic_weight: "277.",
    group: Some(9),
    period: 7,
    block: "d",
    electronegativity: None,
    melting_point: None,
    boiling_point: None,
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 14],
      &[2, 6, 7],
      &[2],
    ],
  },
  Element {
    atomic_number: 110,
    standard_name: "Darmstadtium",
    abbreviation: "Ds",
    atomic_weight: "281.",
    group: Some(10),
    period: 7,
    block: "d",
    electronegativity: None,
    melting_point: None,
    boiling_point: None,
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 14],
      &[2, 6, 8],
      &[2],
    ],
  },
  Element {
    atomic_number: 111,
    standard_name: "Roentgenium",
    abbreviation: "Rg",
    atomic_weight: "282.",
    group: Some(11),
    period: 7,
    block: "d",
    electronegativity: None,
    melting_point: None,
    boiling_point: None,
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 14],
      &[2, 6, 9],
      &[2],
    ],
  },
  Element {
    atomic_number: 112,
    standard_name: "Copernicium",
    abbreviation: "Cn",
    atomic_weight: "285.",
    group: Some(12),
    period: 7,
    block: "d",
    electronegativity: None,
    melting_point: None,
    boiling_point: None,
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 14],
      &[2, 6, 10],
      &[2],
    ],
  },
  Element {
    atomic_number: 113,
    standard_name: "Nihonium",
    abbreviation: "Nh",
    atomic_weight: "286.",
    group: Some(13),
    period: 7,
    block: "p",
    electronegativity: None,
    melting_point: None,
    boiling_point: None,
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 14],
      &[2, 6, 10],
      &[2, 1],
    ],
  },
  Element {
    atomic_number: 114,
    standard_name: "Flerovium",
    abbreviation: "Fl",
    atomic_weight: "290.",
    group: Some(14),
    period: 7,
    block: "p",
    electronegativity: None,
    melting_point: None,
    boiling_point: None,
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 14],
      &[2, 6, 10],
      &[2, 2],
    ],
  },
  Element {
    atomic_number: 115,
    standard_name: "Moscovium",
    abbreviation: "Mc",
    atomic_weight: "290.",
    group: Some(15),
    period: 7,
    block: "p",
    electronegativity: None,
    melting_point: None,
    boiling_point: None,
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 14],
      &[2, 6, 10],
      &[2, 3],
    ],
  },
  Element {
    atomic_number: 116,
    standard_name: "Livermorium",
    abbreviation: "Lv",
    atomic_weight: "293.",
    group: Some(16),
    period: 7,
    block: "p",
    electronegativity: None,
    melting_point: None,
    boiling_point: None,
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 14],
      &[2, 6, 10],
      &[2, 4],
    ],
  },
  Element {
    atomic_number: 117,
    standard_name: "Tennessine",
    abbreviation: "Ts",
    atomic_weight: "294.",
    group: Some(17),
    period: 7,
    block: "p",
    electronegativity: None,
    melting_point: None,
    boiling_point: None,
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 14],
      &[2, 6, 10],
      &[2, 5],
    ],
  },
  Element {
    atomic_number: 118,
    standard_name: "Oganesson",
    abbreviation: "Og",
    atomic_weight: "294.",
    group: Some(18),
    period: 7,
    block: "p",
    electronegativity: None,
    melting_point: None,
    boiling_point: None,
    atomic_radius: None,
    electron_configuration: &[
      &[2],
      &[2, 6],
      &[2, 6, 10],
      &[2, 6, 10, 14],
      &[2, 6, 10, 14],
      &[2, 6, 10],
      &[2, 6],
    ],
  },
];

/// Minimal per-element info needed for laying out and rendering the
/// periodic table (see `periodic_table_plot`).
pub struct ElementLayout {
  pub atomic_number: i128,
  pub abbreviation: &'static str,
  pub group: Option<i128>,
  pub period: i128,
  pub block: &'static str,
}

/// Return layout/render info for every known element (Z = 1..118).
pub fn elements_layout() -> Vec<ElementLayout> {
  ELEMENTS
    .iter()
    .map(|e| ElementLayout {
      atomic_number: e.atomic_number,
      abbreviation: e.abbreviation,
      group: e.group,
      period: e.period,
      block: e.block,
    })
    .collect()
}

/// Resolve an element identifier (atomic number, symbol, or name) to its
/// atomic number, reusing ElementData's matching rules.
pub fn resolve_atomic_number(identifier: &Expr) -> Option<i128> {
  find_element(identifier).map(|e| e.atomic_number)
}

/// Phase of an element at standard temperature and pressure: `"Gas"`,
/// `"Liquid"`, or `"Solid"`. `None` where the Wolfram Language reports
/// `Missing["NotAvailable"]` (the synthetic elements Z >= 100).
pub fn element_phase(z: i128) -> Option<&'static str> {
  match z {
    1 | 2 | 7 | 8 | 9 | 10 | 17 | 18 | 36 | 54 | 86 => Some("Gas"),
    35 | 80 => Some("Liquid"),
    3..=99 => Some("Solid"),
    _ => None,
  }
}

/// Exact-match check that `sym` is a chemical element abbreviation
/// ("C", "Cl", …). Case-sensitive: molecule atom symbols must use the
/// canonical capitalization.
pub fn is_element_abbreviation(sym: &str) -> bool {
  ELEMENTS.iter().any(|e| e.abbreviation == sym)
}

/// Abbreviation ("C", "Cl", …) of the element with the given atomic number.
pub fn abbreviation_for_atomic_number(z: i128) -> Option<&'static str> {
  if (1..=118).contains(&z) {
    Some(ELEMENTS[(z - 1) as usize].abbreviation)
  } else {
    None
  }
}

/// Resolves an element specifier — atomic number, name, abbreviation, or
/// `Entity["Element", name]` — to its atomic number and standard name.
/// `isotope_data` uses this to find an element's bundled isotopes without
/// reaching into `Element`'s private fields.
pub(crate) fn resolve_element(
  identifier: &Expr,
) -> Option<(i128, &'static str)> {
  find_element(identifier).map(|elem| (elem.atomic_number, elem.standard_name))
}

/// The atomic symbol (`"Th"`) and standard name of element `z`.
pub(crate) fn element_symbol_and_name(
  z: i128,
) -> Option<(&'static str, &'static str)> {
  ELEMENTS
    .iter()
    .find(|e| e.atomic_number == z)
    .map(|e| (e.abbreviation, e.standard_name))
}

/// The atomic number of the element whose symbol is exactly `abbreviation`
/// (case-sensitive: `"Co"` is cobalt, `"CO"` is nothing).
pub(crate) fn atomic_number_of_abbreviation(
  abbreviation: &str,
) -> Option<i128> {
  ELEMENTS
    .iter()
    .find(|e| e.abbreviation == abbreviation)
    .map(|e| e.atomic_number)
}

/// Look up an element by name (case-insensitive), abbreviation, atomic
/// number, or `Entity["Element", name]`.
fn find_element(identifier: &Expr) -> Option<&'static Element> {
  match identifier {
    Expr::Integer(n) => {
      let n = *n;
      if (1..=118).contains(&n) {
        Some(&ELEMENTS[(n - 1) as usize])
      } else {
        None
      }
    }
    Expr::String(s) => find_element_by_string(s),
    Expr::Identifier(s) => find_element_by_string(s),
    Expr::FunctionCall { name, args }
      if name == "Entity" && args.len() == 2 =>
    {
      find_element(&args[1])
    }
    _ => None,
  }
}

/// `EntityValue[Entity["Element", name], property]` bridge — looks up a
/// property by the element's (case-insensitive) name or abbreviation.
/// Returns `None` when the element itself is not found (distinct from a
/// found element lacking that property, which reports `Missing`).
pub fn element_property(name: &str, property: &str) -> Option<Expr> {
  let elem = find_element_by_string(name)?;
  get_property(elem, property)
}

/// All 118 elements as `Entity["Element", name]`, in atomic-number order —
/// the built-in "Element" `EntityList`/`EntityValue["Entities"]` knowledge base.
pub fn element_entities() -> Vec<Expr> {
  ELEMENTS
    .iter()
    .map(|elem| {
      call(
        "Entity",
        vec![str_expr("Element"), str_expr(elem.standard_name)],
      )
    })
    .collect()
}

fn find_element_by_string(s: &str) -> Option<&'static Element> {
  let lower = s.to_lowercase();
  // Try by standard name (case-insensitive)
  for elem in ELEMENTS {
    if elem.standard_name.to_lowercase() == lower {
      return Some(elem);
    }
  }
  // Try by abbreviation (case-sensitive first, then insensitive)
  for elem in ELEMENTS {
    if elem.abbreviation == s {
      return Some(elem);
    }
  }
  ELEMENTS
    .iter()
    .find(|&elem| elem.abbreviation.to_lowercase() == lower)
    .map(|v| v as _)
}

fn get_property(elem: &Element, property: &str) -> Option<Expr> {
  Some(match property {
    "Name" => Expr::String(elem.standard_name.to_lowercase()),
    "StandardName" => str_expr(elem.standard_name),
    // `"AtomicSymbol"` is an older name of the same property.
    "Abbreviation" | "AtomicSymbol" => str_expr(elem.abbreviation),
    "AtomicNumber" => Expr::Integer(elem.atomic_number),
    // "AtomicMass" is accepted as another name for the atomic weight.
    "AtomicWeight" | "AtomicMass" => {
      let prec = ATOMIC_WEIGHT_PRECISIONS[(elem.atomic_number - 1) as usize];
      make_quantity(
        Expr::BigFloat(elem.atomic_weight.to_string(), prec),
        "AtomicMassUnit",
      )
    }
    "Group" => match elem.group {
      Some(g) => Expr::Integer(g),
      None => call1("Missing", str_expr("Undefined")),
    },
    "Period" => Expr::Integer(elem.period),
    "Block" => str_expr(elem.block),
    "Electronegativity" | "ElectroNegativity" => match elem.electronegativity {
      Some(v) => {
        let prec = electronegativity_precision(v);
        make_bigfloat(v, prec)
      }
      None => missing_not_applicable(),
    },
    "MeltingPoint" => match elem.melting_point {
      Some(v) => {
        let prec = temp_precision(v);
        make_quantity(make_bigfloat(v, prec), "DegreesCelsius")
      }
      None => {
        if elem.electronegativity.is_none() && elem.melting_point.is_none() {
          missing_not_available()
        } else {
          missing_not_applicable()
        }
      }
    },
    "BoilingPoint" => match elem.boiling_point {
      Some(v) => {
        let prec = temp_precision(v);
        make_quantity(make_bigfloat(v, prec), "DegreesCelsius")
      }
      None => missing_not_available(),
    },
    "AbsoluteBoilingPoint" => match elem.boiling_point {
      Some(v) => {
        // Celsius → Kelvin. Round to 2 decimals to mask IEEE-754 drift
        // (source data has 2 decimal places).
        let kelvin = ((v + 273.15) * 100.0).round() / 100.0;
        let prec_c = temp_precision(v);
        let kelvin_prec = absolute_temp_precision(prec_c, v, kelvin);
        make_quantity(make_bigfloat(kelvin, kelvin_prec), "Kelvins")
      }
      None => missing_not_available(),
    },
    "AbsoluteMeltingPoint" => match elem.melting_point {
      Some(v) => {
        let kelvin = ((v + 273.15) * 100.0).round() / 100.0;
        let prec_c = temp_precision(v);
        let kelvin_prec = absolute_temp_precision(prec_c, v, kelvin);
        make_quantity(make_bigfloat(kelvin, kelvin_prec), "Kelvins")
      }
      None => {
        if elem.electronegativity.is_none() && elem.melting_point.is_none() {
          missing_not_available()
        } else {
          missing_not_applicable()
        }
      }
    },
    "AtomicRadius" => match elem.atomic_radius {
      Some(v) => {
        let prec = if v >= 100.0 { 3.0 } else { 2.0 };
        make_quantity(make_bigfloat(v, prec), "Picometers")
      }
      None => missing_not_available(),
    },
    "ElectronConfiguration" => {
      let shells: Vec<Expr> = elem
        .electron_configuration
        .iter()
        .map(|shell| {
          Expr::List(shell.iter().map(|&n| Expr::Integer(n as i128)).collect())
        })
        .collect();
      Expr::List(shells.into())
    }
    "ElectronConfigurationString" => format_electron_configuration_row(elem),
    "Phase" => match element_phase(elem.atomic_number) {
      Some(phase) => call(
        "Entity",
        vec![
          str_expr("MatterPhase"),
          str_expr(phase),
        ],
      ),
      None => missing_not_available(),
    },
    // Properties we recognize by name but don't yet have tabulated data for —
    // mirror Mathematica's behavior of returning Missing[NotAvailable] so
    // callers can distinguish "unknown datum" from "unrecognized property".
    "BrinellHardness"
    | "BulkModulus"
    | "CovalentRadius"
    | "CrustAbundance"
    | "Density"
    | "DiscoveryYear"
    | "ElectronAffinity"
    | "ElectronShellConfiguration"
    | "LiquidDensity"
    | "MohsHardness"
    | "PoissonRatio"
    | "Series"
    | "ShearModulus"
    | "ThermalConductivity"
    | "VanDerWaalsRadius"
    | "VickersHardness"
    | "YoungModulus"
    // Same "recognized but not tabulated" treatment, for properties kept out
    // of `SUPPORTED_PROPERTIES` alongside `StableIsotopes` below (it isn't
    // verified whether wolframscript's `ElementData["Properties"]` lists
    // them, so they stay out of that enumeration while still answering).
    | "CriticalPressure"
    | "CriticalTemperature"
    | "ElectricalConductivity"
    | "HalfLife"
    | "HumanAbundance"
    | "MeteoriteAbundance"
    | "NeutronCrossSection"
    | "NeutronMassAbsorption"
    | "OceanAbundance"
    | "SolarAbundance"
    | "ThermalExpansion"
    | "UniverseAbundance" => missing_not_available(),
    "Valence" => VALENCES
      .get(elem.atomic_number as usize - 1)
      .map_or_else(
        || call1("Missing", str_expr("Unknown")),
        |&v| Expr::Integer(i128::from(v)),
      ),
    "SpecificHeat" => tabulated_quantity(
      &SPECIFIC_HEATS,
      elem,
      call(
        "Times",
        vec![
          str_expr("Joules"),
          call("Power", vec![str_expr("Kelvins"), Expr::Integer(-1)]),
          call("Power", vec![str_expr("Kilograms"), Expr::Integer(-1)]),
        ],
      ),
    ),
    "FusionHeat" => {
      tabulated_quantity(&FUSION_HEATS, elem, kilojoules_per_mole())
    }
    "VaporizationHeat" => {
      tabulated_quantity(&VAPORIZATION_HEATS, elem, kilojoules_per_mole())
    }
    "IonizationEnergies" => ionization_energies_for(elem.atomic_number),
    // Answers directly (e.g. from the Wolfram Demonstration
    // "BindingEnergiesOfIsotopes", which calls it) but is deliberately left
    // out of `SUPPORTED_PROPERTIES`: wolframscript's own
    // `ElementData["Properties"]` doesn't list it either, so keeping it out
    // is what keeps that enumeration test verified.
    "StableIsotopes" => Expr::List(
      crate::functions::isotope_data::stable_isotope_entities(
        elem.atomic_number,
      )
      .into(),
    ),
    _ => return None,
  })
}

/// The typical valence of each element with a known one, by atomic number
/// (hydrogen first). Elements beyond bohrium have none on record.
const VALENCES: [u8; 107] = [
  1, 0, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2, 3, 4, 5, 6, 5, 0, 1, 2, 3, 4, 5, 6, 4, 3,
  4, 2, 2, 2, 3, 4, 5, 6, 5, 2, 1, 2, 3, 4, 5, 6, 6, 6, 6, 4, 1, 2, 3, 4, 5, 6,
  7, 6, 1, 2, 3, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 5, 6, 7, 6, 6, 6,
  5, 2, 3, 4, 5, 6, 7, 6, 1, 2, 3, 4, 5, 6, 6, 6, 4, 4, 4, 4, 4, 3, 3, 3, 3, 4,
  5, 6, 7,
];

/// `Quantity[value, unit]` from one of the per-element string tables, with
/// the value's significant digits as its precision, or
/// `Missing["NotAvailable"]` when the element has no tabulated value.
fn tabulated_quantity(
  table: &[Option<&str>; 118],
  elem: &Element,
  unit: Expr,
) -> Expr {
  match table[(elem.atomic_number - 1) as usize] {
    Some(value) => {
      let digits = value
        .chars()
        .filter(char::is_ascii_digit)
        .skip_while(|&c| c == '0')
        .count()
        .max(1);
      let text = if value.contains('.') {
        value.to_string()
      } else {
        format!("{value}.")
      };
      call("Quantity", vec![Expr::BigFloat(text, digits as f64), unit])
    }
    None => missing_not_available(),
  }
}

/// The unit `"Kilojoules"/"Moles"`.
fn kilojoules_per_mole() -> Expr {
  call(
    "Times",
    vec![
      str_expr("Kilojoules"),
      call("Power", vec![str_expr("Moles"), Expr::Integer(-1)]),
    ],
  )
}

/// Tabulated ionization energies for the elements where Wolframscript's
/// fixture values are needed. Returns `Missing[NotAvailable]` for any
/// element whose data isn't yet entered (most of them — extending the
/// table is a data-entry exercise).
fn ionization_energies_for(z: i128) -> Expr {
  // Values are stored as decimal strings so we preserve the full
  // wolframscript-printed digit count (more than f64 can hold).
  let entries: &[(&str, f64)] = match z {
    // Hydrogen (Z=1) ionization energy in MolarElectronvolts.
    1 => &[("13.5979217890159720235", 5.0)],
    // Carbon (Z=6) ionization energies in MolarElectronvolts. The first
    // five entries carry precision 5; the sixth uses precision 6 — both
    // matching wolframscript's printed `Quantity[…\`p, "MolarElectronvolts"]`.
    6 => &[
      ("11.260778981528851832", 5.0),
      ("24.3829807933223900782", 5.0),
      ("47.8881079467593740356", 5.0),
      ("64.4937407900226288955", 5.0),
      ("392.0906853660542969686", 5.0),
      ("489.9915765391067906686", 6.0),
    ],
    _ => return missing_not_available(),
  };
  Expr::List(
    entries
      .iter()
      .map(|&(s, p)| {
        make_quantity(Expr::BigFloat(s.to_string(), p), "MolarElectronvolts")
      })
      .collect(),
  )
}

/// Format an element's electron configuration as a string like
/// `[Ne] 3s2 3p4`. Uses the largest noble gas whose shells are a prefix of
/// the element's shells; the remainder becomes explicit `nS<count>` terms.
/// Wolframscript renders `ElementData[…, "ElectronConfigurationString"]`
/// as a `Row[…]` whose elements alternate between principal-quantum-number
/// integers (e.g. `3`) and `Superscript[Style[<letter>, Italic], <count>]`
/// for each populated subshell, prefixed by the noble-gas string when
/// applicable. We assemble the Row in the same order
/// `format_electron_configuration` builds its space-joined string —
/// shell-major: shell 1, shell 2, … with subshells s, p, d, f within
/// each shell.
fn format_electron_configuration_row(elem: &Element) -> Expr {
  let s = format_electron_configuration(elem);
  let mut parts: Vec<Expr> = Vec::new();
  for token in s.split(' ') {
    if token.is_empty() {
      continue;
    }
    if token.starts_with('[') {
      parts.push(str_expr(token));
      continue;
    }
    // Token shape: `<n><letter><count>` (e.g. `3p4`). The letter is a
    // single alpha char; everything before it is the principal quantum
    // number, everything after is the count.
    let bytes = token.as_bytes();
    let mut letter_idx = None;
    for (i, &b) in bytes.iter().enumerate() {
      if (b as char).is_ascii_alphabetic() {
        letter_idx = Some(i);
        break;
      }
    }
    let Some(li) = letter_idx else {
      parts.push(str_expr(token));
      continue;
    };
    let n_str = &token[..li];
    let letter = &token[li..=li];
    let count_str = &token[li + 1..];
    let n: i128 = n_str.parse().unwrap_or(0);
    let count: i128 = count_str.parse().unwrap_or(0);
    parts.push(Expr::Integer(n));
    parts.push(call(
      "Superscript",
      vec![
        call("Style", vec![str_expr(letter), id_expr("Italic")]),
        Expr::Integer(count),
      ],
    ));
  }
  call1("Row", Expr::List(parts.into()))
}

fn format_electron_configuration(elem: &Element) -> String {
  // Noble gases (group 18), ordered by atomic number descending.
  const NOBLE_GASES: &[(i128, &str)] = &[
    (118, "Og"),
    (86, "Rn"),
    (54, "Xe"),
    (36, "Kr"),
    (18, "Ar"),
    (10, "Ne"),
    (2, "He"),
  ];

  let elem_shells = elem.electron_configuration;

  // Find the largest noble gas whose config is a subshell-level prefix of
  // elem's config. "Subshell prefix" means for each shell of the noble gas,
  // elem's corresponding shell starts with the same subshell occupancies;
  // any shell beyond the noble gas's last is considered entirely "remaining".
  let mut prefix_sym: Option<&str> = None;
  let mut prefix_ng_shells: &[&[u8]] = &[];
  for &(z, sym) in NOBLE_GASES {
    if z >= elem.atomic_number {
      continue;
    }
    let ng_shells = ELEMENTS[(z - 1) as usize].electron_configuration;
    if ng_shells.len() > elem_shells.len() {
      continue;
    }
    // Each of the noble gas's shells must be a prefix of elem's shell.
    let is_prefix = (0..ng_shells.len()).all(|i| {
      let ng = ng_shells[i];
      let el = elem_shells[i];
      ng.len() <= el.len() && ng.iter().zip(el.iter()).all(|(a, b)| a == b)
    });
    if is_prefix {
      prefix_sym = Some(sym);
      prefix_ng_shells = ng_shells;
      break;
    }
  }

  let mut parts: Vec<String> = Vec::new();
  if let Some(sym) = prefix_sym {
    parts.push(format!("[{sym}]"));
  }
  const SUBSHELL_LETTERS: &[char] = &['s', 'p', 'd', 'f', 'g', 'h', 'i'];
  for (shell_idx, shell) in elem_shells.iter().enumerate() {
    let n = shell_idx + 1;
    let ng_shell_opt = prefix_ng_shells.get(shell_idx).copied();
    for (sub_idx, &count) in shell.iter().enumerate() {
      if count == 0 {
        continue;
      }
      // Skip subshells already covered by the noble gas prefix.
      if let Some(ng) = ng_shell_opt
        && sub_idx < ng.len()
        && ng[sub_idx] == count
      {
        continue;
      }
      let letter = SUBSHELL_LETTERS.get(sub_idx).copied().unwrap_or('?');
      parts.push(format!("{n}{letter}{count}"));
    }
  }
  parts.join(" ")
}

fn electronegativity_precision(v: f64) -> f64 {
  let frac = v - v.floor();
  if frac.abs() < 1e-10 {
    // Integer value (e.g. 1.0, 2.0, 3.0) → precision 2
    2.0
  } else if v >= 1.0 {
    // e.g. 1.9, 2.2, 3.98 → precision 3
    3.0
  } else {
    // e.g. 0.7 → 1, 0.82 → 2, 0.98 → 2
    let s = format!("{v}");
    let s = s.trim_start_matches("0.");
    s.len() as f64
  }
}

fn temp_precision(v: f64) -> f64 {
  let s = format!("{v}");
  let s_clean = s.trim_start_matches('-');
  let digits: String = s_clean.chars().filter(char::is_ascii_digit).collect();
  let digits = digits.trim_start_matches('0');
  if digits.is_empty() {
    1.0
  } else {
    let count = digits.len() as f64;
    // At least 2 digits of precision for temperatures
    if count < 2.0 { 2.0 } else { count }
  }
}

/// Convert Celsius precision into Kelvin precision after the constant
/// shift `K = C + 273.15`. Subtraction preserves absolute uncertainty,
/// so the new significant-digit count is `prec_c - log10(|C|/|K|)` —
/// matching wolframscript's `Precision[ElementData[…, "AbsoluteBoilingPoint"]]`.
fn absolute_temp_precision(prec_c: f64, celsius: f64, kelvin: f64) -> f64 {
  if kelvin.abs() < 1e-12 || celsius.abs() < 1e-12 {
    return prec_c;
  }
  prec_c - (celsius.abs().log10() - kelvin.abs().log10())
}

// Alphabetical list of property names ElementData can be queried with.
// Matches wolframscript / mathics exactly so `ElementData["Properties"]`
// returns the canonical property set.
static SUPPORTED_PROPERTIES: &[&str] = &[
  "Abbreviation",
  "AbsoluteBoilingPoint",
  "AbsoluteMeltingPoint",
  "AtomicNumber",
  "AtomicRadius",
  "AtomicWeight",
  "Block",
  "BoilingPoint",
  "BrinellHardness",
  "BulkModulus",
  "CovalentRadius",
  "CrustAbundance",
  "Density",
  "DiscoveryYear",
  "ElectroNegativity",
  "ElectronAffinity",
  "ElectronConfiguration",
  "ElectronConfigurationString",
  "ElectronShellConfiguration",
  "FusionHeat",
  "Group",
  "IonizationEnergies",
  "LiquidDensity",
  "MeltingPoint",
  "MohsHardness",
  "Name",
  "Period",
  "Phase",
  "PoissonRatio",
  "Series",
  "ShearModulus",
  "SpecificHeat",
  "StandardName",
  "ThermalConductivity",
  "VanDerWaalsRadius",
  "VaporizationHeat",
  "VickersHardness",
  "YoungModulus",
];

/// What `ElementData[elem, property, "Description"]` answers: wolframscript's
/// own name for the property, independent of the element. Sorted by
/// property, for the binary search in `property_description`. Besides the
/// canonical properties of `ElementData["Properties"]` it holds the legacy
/// names wolframscript still describes (`"Density"` is "mass density").
static PROPERTY_DESCRIPTIONS: &[(&str, &str)] = &[
  ("Abbreviation", "atomic symbol"),
  ("AdiabaticIndex", "adiabatic index"),
  ("AllotropeNames", "allotropes"),
  ("AllotropicMultiplicities", "allotropic multiplicities"),
  ("AlternateNames", "alternate names"),
  ("AtomicMass", "atomic mass"),
  ("AtomicNumber", "atomic number"),
  ("AtomicRadius", "atomic radius"),
  ("AtomicSymbol", "atomic symbol"),
  ("AtomicWeight", "atomic mass"),
  ("Block", "block"),
  ("BohrModelPlot", "Bohr model plot"),
  ("BoilingPoint", "boiling point"),
  ("BrinellHardness", "Brinell hardness"),
  ("BulkModulus", "bulk modulus"),
  ("CASNumber", "CAS number"),
  ("Color", "color"),
  ("CommonCompounds", "common compound names"),
  ("CovalentRadius", "covalent radius"),
  ("CriticalPressure", "critical pressure"),
  ("CriticalTemperature", "critical temperature"),
  ("CrustAbundance", "crust abundance"),
  ("CrustMolarAbundance", "crust molar abundance"),
  ("CrystalStructure", "Bravais lattice"),
  ("CrystalStructureImage", "lattice schematic"),
  ("CuriePoint", "Curie point"),
  (
    "DebyeCharacteristicTemperature",
    "Debye characteristic temperature",
  ),
  ("DecayMode", "decay mode"),
  ("Density", "mass density"),
  ("Discoverers", "discoverers"),
  ("DiscoveryCountries", "discovery country"),
  ("DiscoveryDate", "discovery date"),
  ("DiscoveryYear", "discovery date"),
  ("ElectricalConductivity", "electrical conductivity"),
  ("ElectricalType", "electrical type"),
  ("ElectronAffinity", "electron affinity"),
  ("ElectronConfiguration", "orbital occupation list"),
  (
    "ElectronConfigurationString",
    "electron configuration string",
  ),
  ("ElectronCount", "electron count"),
  ("ElectronShellConfiguration", "electron shell configuration"),
  ("Electronegativity", "electronegativity"),
  ("ElectronicConfiguration", "electronic configuration"),
  ("EntityClasses", "entity classes"),
  ("EntityTypeList", "entity type list"),
  ("FusionHeat", "molar heat of fusion"),
  ("GasAtomicMultiplicities", "gas atomic multiplicities"),
  ("Group", "group"),
  ("HalfLife", "half‐life"),
  ("HumanAbundance", "human abundance"),
  ("HumanMolarAbundance", "human molar abundance"),
  ("IconColor", "icon color"),
  ("Image", "image"),
  ("IonizationEnergies", "ionization energies"),
  ("IsotopeAbundances", "isotope abundances"),
  ("IsotopeHalfLives", "isotope half-lives"),
  ("IsotopeLifetimes", "isotope lifetimes"),
  ("KnownIsotopes", "known isotopes"),
  ("KnownOxidationStates", "known oxidation states"),
  ("LatticeAngles", "lattice angles"),
  ("LatticeConstants", "lattice constants"),
  ("LewisDotStructureDiagram", "Lewis dot structure"),
  ("LiquidDensity", "liquid density"),
  ("MagneticType", "magnetic type"),
  ("MassDensity", "mass density"),
  ("MassMagneticSusceptibility", "mass magnetic susceptibility"),
  ("MeltingPoint", "melting point"),
  ("Memberships", "memberships"),
  ("MeteoriteAbundance", "meteorite abundance"),
  ("MeteoriteMolarAbundance", "meteorite molar abundance"),
  ("MohsHardness", "Mohs hardness"),
  ("MolarHeatCapacity", "molar heat capacity"),
  (
    "MolarMagneticSusceptibility",
    "molar magnetic susceptibility",
  ),
  ("MolarMass", "molar mass"),
  ("MolarRadioactivity", "molar radioactivity"),
  ("MolarVolume", "molar volume"),
  ("MostCommonOxidationStates", "most common oxidation states"),
  ("Name", "name"),
  ("NeelPoint", "Néel point"),
  ("NeutronCount", "number of neutrons per isotope"),
  ("NeutronCrossSection", "neutron cross-section"),
  ("NeutronMassAbsorption", "neutron mass absorption"),
  ("NuclearDiameter", "nuclear diameter"),
  ("NuclearRadius", "nuclear radius"),
  ("OceanAbundance", "ocean abundance"),
  ("OceanMolarAbundance", "ocean molar abundance"),
  ("OrbitalOccupationList", "orbital occupation list"),
  ("Origins", "origins"),
  ("Period", "period"),
  ("Phase", "phase at STP"),
  ("PoissonRatio", "Poisson ratio"),
  ("Price", "price"),
  ("ProtonCount", "proton count"),
  ("RefractiveIndex", "refractive index"),
  ("Resistivity", "resistivity"),
  ("Series", "series"),
  ("ShearModulus", "shear modulus"),
  (
    "ShortElectronicConfiguration",
    "short electronic configuration",
  ),
  ("SolarAbundance", "solar abundance"),
  ("SolarMolarAbundance", "solar molar abundance"),
  ("SolidificationHeat", "molar heat of solidification"),
  ("SoundSpeed", "sound speed"),
  ("SpaceGroup", "space group"),
  ("SpaceGroupNumber", "IUCr space group number"),
  ("SpecificFusionHeat", "specific heat of fusion"),
  ("SpecificHeat", "specific heat capacity"),
  ("SpecificIonizationEnergies", "specific ionization energies"),
  ("SpecificRadioactivity", "specific radioactivity"),
  (
    "SpecificSolidificationHeat",
    "specific heat of solidification",
  ),
  ("StableIsotopes", "stable isotopes"),
  ("SuperconductingPoint", "superconducting point"),
  ("TensileYieldStrength", "tensile yield strength"),
  ("TermSymbol", "term symbol"),
  ("ThermalConductivity", "thermal conductivity"),
  ("ThermalExpansion", "thermal expansion"),
  ("ThresholdFrequency", "threshold frequency"),
  ("UltimateTensileStrength", "ultimate tensile strength"),
  ("UniverseAbundance", "universe abundance"),
  ("UniverseMolarAbundance", "universe molar abundance"),
  ("UnstableIsotopes", "unstable isotopes"),
  ("Valence", "valence"),
  ("ValenceElectronCount", "valence electron count"),
  ("VanDerWaalsRadius", "van der Waals radius"),
  ("VaporizationHeat", "molar heat of vaporization"),
  ("VickersHardness", "Vickers hardness"),
  (
    "VolumeMagneticSusceptibility",
    "volume magnetic susceptibility",
  ),
  ("WorkFunction", "work function"),
  ("YoungModulus", "Young modulus"),
];

/// Legacy property names wolframscript recognizes but has no description
/// for: their annotation is `Missing["UnknownType", property]`.
static UNDESCRIBED_PROPERTIES: &[&str] = &[
  "AbsoluteBoilingPoint",
  "AbsoluteMeltingPoint",
  "StandardName",
];

/// `ElementData[_, property, "Description"]`, or `None` for a property
/// wolframscript does not know.
fn property_description(property: &str) -> Option<Expr> {
  if let Ok(i) =
    PROPERTY_DESCRIPTIONS.binary_search_by(|(p, _)| (*p).cmp(property))
  {
    return Some(str_expr(PROPERTY_DESCRIPTIONS[i].1));
  }
  UNDESCRIBED_PROPERTIES
    .contains(&property)
    .then(|| call("Missing", vec![str_expr("UnknownType"), str_expr(property)]))
}

/// `ElementData::notent` for a name that is no element.
fn report_unknown_entity(entity: &Expr) {
  if let Expr::String(name) = entity {
    crate::emit_message(&format!(
      "ElementData::notent: {name} is not a known entity, class or tag for \
       ElementData. Use ElementData[] for a list of entities."
    ));
  }
}

pub fn element_data_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  match args.len() {
    0 => {
      // ElementData[] — return list of all elements as Entity expressions
      let entities: Vec<Expr> = ELEMENTS
        .iter()
        .map(|elem| {
          call(
            "Entity",
            vec![str_expr("Element"), str_expr(elem.standard_name)],
          )
        })
        .collect();
      Ok(Expr::List(entities.into()))
    }
    1 => {
      // ElementData["Properties"] or ElementData[All] or ElementData[element]
      match &args[0] {
        Expr::String(s) if s == "Properties" => {
          let props: Vec<Expr> =
            SUPPORTED_PROPERTIES.iter().map(|p| str_expr(p)).collect();
          Ok(Expr::List(props.into()))
        }
        Expr::Identifier(s) if s == "All" => {
          let entities: Vec<Expr> = ELEMENTS
            .iter()
            .map(|elem| {
              call(
                "Entity",
                vec![str_expr("Element"), str_expr(elem.standard_name)],
              )
            })
            .collect();
          Ok(Expr::List(entities.into()))
        }
        identifier => {
          // ElementData[element] returns Entity[Element, name]
          if let Some(elem) = find_element(identifier) {
            Ok(call(
              "Entity",
              vec![str_expr("Element"), str_expr(elem.standard_name)],
            ))
          } else {
            report_unknown_entity(identifier);
            Ok(unevaluated("ElementData", args))
          }
        }
      }
    }
    2 => {
      // ElementData[element, property]
      let Some(elem) = find_element(&args[0]) else {
        report_unknown_entity(&args[0]);
        return Ok(unevaluated("ElementData", args));
      };
      match &args[1] {
        Expr::String(prop) => {
          Ok(get_property(elem, prop).unwrap_or_else(|| {
            if property_description(prop).is_none() {
              crate::emit_message(&format!(
                "ElementData::notprop: {prop} is not a known property for \
               ElementData. Use ElementData[\"Properties\"] for a list of \
               properties."
              ));
            }
            unevaluated("ElementData", args)
          }))
        }
        _ => Ok(unevaluated("ElementData", args)),
      }
    }
    3 => {
      // ElementData[element, property, annotation] — an annotation *about*
      // the property itself, not a per-element datum, so the element is not
      // looked at. Only "Description" is implemented, the annotation the
      // Demonstrations site's Manipulate controls build their PopupMenu
      // labels from.
      match (&args[1], &args[2]) {
        (Expr::String(prop), Expr::String(annotation))
          if annotation == "Description" =>
        {
          Ok(property_description(prop).unwrap_or_else(|| {
            crate::emit_message(&format!(
              "ElementData::notprop: {prop} is not a known property for \
               ElementData. Use ElementData[\"Properties\"] for a list of \
               properties."
            ));
            unevaluated("ElementData", args)
          }))
        }
        _ => Ok(unevaluated("ElementData", args)),
      }
    }
    _ => Ok(unevaluated("ElementData", args)),
  }
}
