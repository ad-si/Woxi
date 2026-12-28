use super::*;
use crate::functions::element_data::resolve_element;

/// Data for a single isotope. The isotopes are the NUBASE2020 ground states
/// (`CHART`, from `crates/woxi-data/resources/isotope_data.tsv.gz`); atomic masses and
/// abundances come from NIST's "Atomic Weights and Isotopic Compositions for
/// All Elements" (the `ISOTOPES` table below) where NIST lists the isotope.
/// See `conformance_gaps.md` for the details.
#[derive(Clone, Copy)]
struct Isotope {
  atomic_number: i128,
  element_name: &'static str,
  mass_number: i128,
  /// Atomic mass in daltons (u), NIST's "Relative Atomic Mass".
  atomic_mass: f64,
  /// Natural abundance as a fraction of 1, NIST's "Isotopic Composition".
  /// `None` when NIST reports no natural occurrence.
  abundance: Option<f64>,
}

/// Mass of a free neutron in daltons (CODATA 2018).
const NEUTRON_MASS_U: f64 = 1.00866491595;
/// u → MeV/c² conversion factor (CODATA 2018): 1 u = 931.49410242 MeV/c².
const U_TO_MEV: f64 = 931.494_102_42;

// Source: NIST Atomic Weights and Isotopic Compositions for All Elements
// https://physics.nist.gov/PhysRefData/Compositions/index.html
// Relative Atomic Mass and Isotopic Composition, retrieved 2026-09-16.
static ISOTOPES: &[Isotope] = &[
  Isotope {
    atomic_number: 1,
    element_name: "Hydrogen",
    mass_number: 1,
    atomic_mass: 1.00782503223,
    abundance: Some(0.999885),
  },
  Isotope {
    atomic_number: 1,
    element_name: "Hydrogen",
    mass_number: 2,
    atomic_mass: 2.01410177812,
    abundance: Some(0.000115),
  },
  Isotope {
    atomic_number: 1,
    element_name: "Hydrogen",
    mass_number: 3,
    atomic_mass: 3.0160492779,
    abundance: None,
  },
  Isotope {
    atomic_number: 2,
    element_name: "Helium",
    mass_number: 3,
    atomic_mass: 3.0160293201,
    abundance: Some(1.34e-06),
  },
  Isotope {
    atomic_number: 2,
    element_name: "Helium",
    mass_number: 4,
    atomic_mass: 4.00260325413,
    abundance: Some(0.99999866),
  },
  Isotope {
    atomic_number: 3,
    element_name: "Lithium",
    mass_number: 6,
    atomic_mass: 6.0151228874,
    abundance: Some(0.0759),
  },
  Isotope {
    atomic_number: 3,
    element_name: "Lithium",
    mass_number: 7,
    atomic_mass: 7.0160034366,
    abundance: Some(0.9241),
  },
  Isotope {
    atomic_number: 4,
    element_name: "Beryllium",
    mass_number: 9,
    atomic_mass: 9.012183065,
    abundance: Some(1.0),
  },
  Isotope {
    atomic_number: 5,
    element_name: "Boron",
    mass_number: 10,
    atomic_mass: 10.01293695,
    abundance: Some(0.199),
  },
  Isotope {
    atomic_number: 5,
    element_name: "Boron",
    mass_number: 11,
    atomic_mass: 11.00930536,
    abundance: Some(0.801),
  },
  Isotope {
    atomic_number: 6,
    element_name: "Carbon",
    mass_number: 12,
    atomic_mass: 12.0000000,
    abundance: Some(0.9893),
  },
  Isotope {
    atomic_number: 6,
    element_name: "Carbon",
    mass_number: 13,
    atomic_mass: 13.00335483507,
    abundance: Some(0.0107),
  },
  Isotope {
    atomic_number: 6,
    element_name: "Carbon",
    mass_number: 14,
    atomic_mass: 14.0032419884,
    abundance: None,
  },
  Isotope {
    atomic_number: 7,
    element_name: "Nitrogen",
    mass_number: 14,
    atomic_mass: 14.00307400443,
    abundance: Some(0.99636),
  },
  Isotope {
    atomic_number: 7,
    element_name: "Nitrogen",
    mass_number: 15,
    atomic_mass: 15.00010889888,
    abundance: Some(0.00364),
  },
  Isotope {
    atomic_number: 8,
    element_name: "Oxygen",
    mass_number: 16,
    atomic_mass: 15.99491461957,
    abundance: Some(0.99757),
  },
  Isotope {
    atomic_number: 8,
    element_name: "Oxygen",
    mass_number: 17,
    atomic_mass: 16.99913175650,
    abundance: Some(0.00038),
  },
  Isotope {
    atomic_number: 8,
    element_name: "Oxygen",
    mass_number: 18,
    atomic_mass: 17.99915961286,
    abundance: Some(0.00205),
  },
  Isotope {
    atomic_number: 9,
    element_name: "Fluorine",
    mass_number: 19,
    atomic_mass: 18.99840316273,
    abundance: Some(1.0),
  },
  Isotope {
    atomic_number: 10,
    element_name: "Neon",
    mass_number: 20,
    atomic_mass: 19.9924401762,
    abundance: Some(0.9048),
  },
  Isotope {
    atomic_number: 10,
    element_name: "Neon",
    mass_number: 21,
    atomic_mass: 20.993846685,
    abundance: Some(0.0027),
  },
  Isotope {
    atomic_number: 10,
    element_name: "Neon",
    mass_number: 22,
    atomic_mass: 21.991385114,
    abundance: Some(0.0925),
  },
  Isotope {
    atomic_number: 11,
    element_name: "Sodium",
    mass_number: 23,
    atomic_mass: 22.9897692820,
    abundance: Some(1.0),
  },
  Isotope {
    atomic_number: 12,
    element_name: "Magnesium",
    mass_number: 24,
    atomic_mass: 23.985041697,
    abundance: Some(0.7899),
  },
  Isotope {
    atomic_number: 12,
    element_name: "Magnesium",
    mass_number: 25,
    atomic_mass: 24.985836976,
    abundance: Some(0.1),
  },
  Isotope {
    atomic_number: 12,
    element_name: "Magnesium",
    mass_number: 26,
    atomic_mass: 25.982592968,
    abundance: Some(0.1101),
  },
  Isotope {
    atomic_number: 13,
    element_name: "Aluminum",
    mass_number: 27,
    atomic_mass: 26.98153853,
    abundance: Some(1.0),
  },
  Isotope {
    atomic_number: 14,
    element_name: "Silicon",
    mass_number: 28,
    atomic_mass: 27.97692653465,
    abundance: Some(0.92223),
  },
  Isotope {
    atomic_number: 14,
    element_name: "Silicon",
    mass_number: 29,
    atomic_mass: 28.97649466490,
    abundance: Some(0.04685),
  },
  Isotope {
    atomic_number: 14,
    element_name: "Silicon",
    mass_number: 30,
    atomic_mass: 29.973770136,
    abundance: Some(0.03092),
  },
  Isotope {
    atomic_number: 15,
    element_name: "Phosphorus",
    mass_number: 31,
    atomic_mass: 30.97376199842,
    abundance: Some(1.0),
  },
  Isotope {
    atomic_number: 16,
    element_name: "Sulfur",
    mass_number: 32,
    atomic_mass: 31.9720711744,
    abundance: Some(0.9499),
  },
  Isotope {
    atomic_number: 16,
    element_name: "Sulfur",
    mass_number: 33,
    atomic_mass: 32.9714589098,
    abundance: Some(0.0075),
  },
  Isotope {
    atomic_number: 16,
    element_name: "Sulfur",
    mass_number: 34,
    atomic_mass: 33.967867004,
    abundance: Some(0.0425),
  },
  Isotope {
    atomic_number: 16,
    element_name: "Sulfur",
    mass_number: 36,
    atomic_mass: 35.96708071,
    abundance: Some(0.0001),
  },
  Isotope {
    atomic_number: 17,
    element_name: "Chlorine",
    mass_number: 35,
    atomic_mass: 34.968852682,
    abundance: Some(0.7576),
  },
  Isotope {
    atomic_number: 17,
    element_name: "Chlorine",
    mass_number: 37,
    atomic_mass: 36.965902602,
    abundance: Some(0.2424),
  },
  Isotope {
    atomic_number: 18,
    element_name: "Argon",
    mass_number: 36,
    atomic_mass: 35.967545105,
    abundance: Some(0.003336),
  },
  Isotope {
    atomic_number: 18,
    element_name: "Argon",
    mass_number: 38,
    atomic_mass: 37.96273211,
    abundance: Some(0.000629),
  },
  Isotope {
    atomic_number: 18,
    element_name: "Argon",
    mass_number: 40,
    atomic_mass: 39.9623831237,
    abundance: Some(0.996035),
  },
  Isotope {
    atomic_number: 19,
    element_name: "Potassium",
    mass_number: 39,
    atomic_mass: 38.9637064864,
    abundance: Some(0.932581),
  },
  Isotope {
    atomic_number: 19,
    element_name: "Potassium",
    mass_number: 40,
    atomic_mass: 39.963998166,
    abundance: Some(0.000117),
  },
  Isotope {
    atomic_number: 19,
    element_name: "Potassium",
    mass_number: 41,
    atomic_mass: 40.9618252579,
    abundance: Some(0.067302),
  },
  Isotope {
    atomic_number: 20,
    element_name: "Calcium",
    mass_number: 40,
    atomic_mass: 39.962590863,
    abundance: Some(0.96941),
  },
  Isotope {
    atomic_number: 20,
    element_name: "Calcium",
    mass_number: 42,
    atomic_mass: 41.95861783,
    abundance: Some(0.00647),
  },
  Isotope {
    atomic_number: 20,
    element_name: "Calcium",
    mass_number: 43,
    atomic_mass: 42.95876644,
    abundance: Some(0.00135),
  },
  Isotope {
    atomic_number: 20,
    element_name: "Calcium",
    mass_number: 44,
    atomic_mass: 43.95548156,
    abundance: Some(0.02086),
  },
  Isotope {
    atomic_number: 20,
    element_name: "Calcium",
    mass_number: 46,
    atomic_mass: 45.9536890,
    abundance: Some(4e-05),
  },
  Isotope {
    atomic_number: 20,
    element_name: "Calcium",
    mass_number: 48,
    atomic_mass: 47.95252276,
    abundance: Some(0.00187),
  },
  Isotope {
    atomic_number: 21,
    element_name: "Scandium",
    mass_number: 45,
    atomic_mass: 44.95590828,
    abundance: Some(1.0),
  },
  Isotope {
    atomic_number: 22,
    element_name: "Titanium",
    mass_number: 46,
    atomic_mass: 45.95262772,
    abundance: Some(0.0825),
  },
  Isotope {
    atomic_number: 22,
    element_name: "Titanium",
    mass_number: 47,
    atomic_mass: 46.95175879,
    abundance: Some(0.0744),
  },
  Isotope {
    atomic_number: 22,
    element_name: "Titanium",
    mass_number: 48,
    atomic_mass: 47.94794198,
    abundance: Some(0.7372),
  },
  Isotope {
    atomic_number: 22,
    element_name: "Titanium",
    mass_number: 49,
    atomic_mass: 48.94786568,
    abundance: Some(0.0541),
  },
  Isotope {
    atomic_number: 22,
    element_name: "Titanium",
    mass_number: 50,
    atomic_mass: 49.94478689,
    abundance: Some(0.0518),
  },
  Isotope {
    atomic_number: 23,
    element_name: "Vanadium",
    mass_number: 50,
    atomic_mass: 49.94715601,
    abundance: Some(0.0025),
  },
  Isotope {
    atomic_number: 23,
    element_name: "Vanadium",
    mass_number: 51,
    atomic_mass: 50.94395704,
    abundance: Some(0.9975),
  },
  Isotope {
    atomic_number: 24,
    element_name: "Chromium",
    mass_number: 50,
    atomic_mass: 49.94604183,
    abundance: Some(0.04345),
  },
  Isotope {
    atomic_number: 24,
    element_name: "Chromium",
    mass_number: 52,
    atomic_mass: 51.94050623,
    abundance: Some(0.83789),
  },
  Isotope {
    atomic_number: 24,
    element_name: "Chromium",
    mass_number: 53,
    atomic_mass: 52.94064815,
    abundance: Some(0.09501),
  },
  Isotope {
    atomic_number: 24,
    element_name: "Chromium",
    mass_number: 54,
    atomic_mass: 53.93887916,
    abundance: Some(0.02365),
  },
  Isotope {
    atomic_number: 25,
    element_name: "Manganese",
    mass_number: 55,
    atomic_mass: 54.93804391,
    abundance: Some(1.0),
  },
  Isotope {
    atomic_number: 26,
    element_name: "Iron",
    mass_number: 54,
    atomic_mass: 53.93960899,
    abundance: Some(0.05845),
  },
  Isotope {
    atomic_number: 26,
    element_name: "Iron",
    mass_number: 56,
    atomic_mass: 55.93493633,
    abundance: Some(0.91754),
  },
  Isotope {
    atomic_number: 26,
    element_name: "Iron",
    mass_number: 57,
    atomic_mass: 56.93539284,
    abundance: Some(0.02119),
  },
  Isotope {
    atomic_number: 26,
    element_name: "Iron",
    mass_number: 58,
    atomic_mass: 57.93327443,
    abundance: Some(0.00282),
  },
  Isotope {
    atomic_number: 27,
    element_name: "Cobalt",
    mass_number: 59,
    atomic_mass: 58.93319429,
    abundance: Some(1.0),
  },
  Isotope {
    atomic_number: 28,
    element_name: "Nickel",
    mass_number: 58,
    atomic_mass: 57.93534241,
    abundance: Some(0.68077),
  },
  Isotope {
    atomic_number: 28,
    element_name: "Nickel",
    mass_number: 60,
    atomic_mass: 59.93078588,
    abundance: Some(0.26223),
  },
  Isotope {
    atomic_number: 28,
    element_name: "Nickel",
    mass_number: 61,
    atomic_mass: 60.93105557,
    abundance: Some(0.011399),
  },
  Isotope {
    atomic_number: 28,
    element_name: "Nickel",
    mass_number: 62,
    atomic_mass: 61.92834537,
    abundance: Some(0.036346),
  },
  Isotope {
    atomic_number: 28,
    element_name: "Nickel",
    mass_number: 64,
    atomic_mass: 63.92796682,
    abundance: Some(0.009255),
  },
  Isotope {
    atomic_number: 29,
    element_name: "Copper",
    mass_number: 63,
    atomic_mass: 62.92959772,
    abundance: Some(0.6915),
  },
  Isotope {
    atomic_number: 29,
    element_name: "Copper",
    mass_number: 65,
    atomic_mass: 64.92778970,
    abundance: Some(0.3085),
  },
  Isotope {
    atomic_number: 30,
    element_name: "Zinc",
    mass_number: 64,
    atomic_mass: 63.92914201,
    abundance: Some(0.4917),
  },
  Isotope {
    atomic_number: 30,
    element_name: "Zinc",
    mass_number: 66,
    atomic_mass: 65.92603381,
    abundance: Some(0.2773),
  },
  Isotope {
    atomic_number: 30,
    element_name: "Zinc",
    mass_number: 67,
    atomic_mass: 66.92712775,
    abundance: Some(0.0404),
  },
  Isotope {
    atomic_number: 30,
    element_name: "Zinc",
    mass_number: 68,
    atomic_mass: 67.92484455,
    abundance: Some(0.1845),
  },
  Isotope {
    atomic_number: 30,
    element_name: "Zinc",
    mass_number: 70,
    atomic_mass: 69.9253192,
    abundance: Some(0.0061),
  },
  Isotope {
    atomic_number: 31,
    element_name: "Gallium",
    mass_number: 69,
    atomic_mass: 68.9255735,
    abundance: Some(0.60108),
  },
  Isotope {
    atomic_number: 31,
    element_name: "Gallium",
    mass_number: 71,
    atomic_mass: 70.92470258,
    abundance: Some(0.39892),
  },
  Isotope {
    atomic_number: 32,
    element_name: "Germanium",
    mass_number: 70,
    atomic_mass: 69.92424875,
    abundance: Some(0.2057),
  },
  Isotope {
    atomic_number: 32,
    element_name: "Germanium",
    mass_number: 72,
    atomic_mass: 71.922075826,
    abundance: Some(0.2745),
  },
  Isotope {
    atomic_number: 32,
    element_name: "Germanium",
    mass_number: 73,
    atomic_mass: 72.923458956,
    abundance: Some(0.0775),
  },
  Isotope {
    atomic_number: 32,
    element_name: "Germanium",
    mass_number: 74,
    atomic_mass: 73.921177761,
    abundance: Some(0.365),
  },
  Isotope {
    atomic_number: 32,
    element_name: "Germanium",
    mass_number: 76,
    atomic_mass: 75.921402726,
    abundance: Some(0.0773),
  },
  Isotope {
    atomic_number: 33,
    element_name: "Arsenic",
    mass_number: 75,
    atomic_mass: 74.92159457,
    abundance: Some(1.0),
  },
  Isotope {
    atomic_number: 34,
    element_name: "Selenium",
    mass_number: 74,
    atomic_mass: 73.922475934,
    abundance: Some(0.0089),
  },
  Isotope {
    atomic_number: 34,
    element_name: "Selenium",
    mass_number: 76,
    atomic_mass: 75.919213704,
    abundance: Some(0.0937),
  },
  Isotope {
    atomic_number: 34,
    element_name: "Selenium",
    mass_number: 77,
    atomic_mass: 76.919914154,
    abundance: Some(0.0763),
  },
  Isotope {
    atomic_number: 34,
    element_name: "Selenium",
    mass_number: 78,
    atomic_mass: 77.91730928,
    abundance: Some(0.2377),
  },
  Isotope {
    atomic_number: 34,
    element_name: "Selenium",
    mass_number: 80,
    atomic_mass: 79.9165218,
    abundance: Some(0.4961),
  },
  Isotope {
    atomic_number: 34,
    element_name: "Selenium",
    mass_number: 82,
    atomic_mass: 81.9166995,
    abundance: Some(0.0873),
  },
  Isotope {
    atomic_number: 35,
    element_name: "Bromine",
    mass_number: 79,
    atomic_mass: 78.9183376,
    abundance: Some(0.5069),
  },
  Isotope {
    atomic_number: 35,
    element_name: "Bromine",
    mass_number: 81,
    atomic_mass: 80.9162897,
    abundance: Some(0.4931),
  },
  Isotope {
    atomic_number: 36,
    element_name: "Krypton",
    mass_number: 78,
    atomic_mass: 77.92036494,
    abundance: Some(0.00355),
  },
  Isotope {
    atomic_number: 36,
    element_name: "Krypton",
    mass_number: 80,
    atomic_mass: 79.91637808,
    abundance: Some(0.02286),
  },
  Isotope {
    atomic_number: 36,
    element_name: "Krypton",
    mass_number: 82,
    atomic_mass: 81.91348273,
    abundance: Some(0.11593),
  },
  Isotope {
    atomic_number: 36,
    element_name: "Krypton",
    mass_number: 83,
    atomic_mass: 82.91412716,
    abundance: Some(0.115),
  },
  Isotope {
    atomic_number: 36,
    element_name: "Krypton",
    mass_number: 84,
    atomic_mass: 83.9114977282,
    abundance: Some(0.56987),
  },
  Isotope {
    atomic_number: 36,
    element_name: "Krypton",
    mass_number: 86,
    atomic_mass: 85.9106106269,
    abundance: Some(0.17279),
  },
  Isotope {
    atomic_number: 37,
    element_name: "Rubidium",
    mass_number: 85,
    atomic_mass: 84.9117897379,
    abundance: Some(0.7217),
  },
  Isotope {
    atomic_number: 37,
    element_name: "Rubidium",
    mass_number: 87,
    atomic_mass: 86.9091805310,
    abundance: Some(0.2783),
  },
  Isotope {
    atomic_number: 38,
    element_name: "Strontium",
    mass_number: 84,
    atomic_mass: 83.9134191,
    abundance: Some(0.0056),
  },
  Isotope {
    atomic_number: 38,
    element_name: "Strontium",
    mass_number: 86,
    atomic_mass: 85.9092606,
    abundance: Some(0.0986),
  },
  Isotope {
    atomic_number: 38,
    element_name: "Strontium",
    mass_number: 87,
    atomic_mass: 86.9088775,
    abundance: Some(0.07),
  },
  Isotope {
    atomic_number: 38,
    element_name: "Strontium",
    mass_number: 88,
    atomic_mass: 87.9056125,
    abundance: Some(0.8258),
  },
  Isotope {
    atomic_number: 39,
    element_name: "Yttrium",
    mass_number: 89,
    atomic_mass: 88.9058403,
    abundance: Some(1.0),
  },
  Isotope {
    atomic_number: 40,
    element_name: "Zirconium",
    mass_number: 90,
    atomic_mass: 89.9046977,
    abundance: Some(0.5145),
  },
  Isotope {
    atomic_number: 40,
    element_name: "Zirconium",
    mass_number: 91,
    atomic_mass: 90.9056396,
    abundance: Some(0.1122),
  },
  Isotope {
    atomic_number: 40,
    element_name: "Zirconium",
    mass_number: 92,
    atomic_mass: 91.9050347,
    abundance: Some(0.1715),
  },
  Isotope {
    atomic_number: 40,
    element_name: "Zirconium",
    mass_number: 94,
    atomic_mass: 93.9063108,
    abundance: Some(0.1738),
  },
  Isotope {
    atomic_number: 40,
    element_name: "Zirconium",
    mass_number: 96,
    atomic_mass: 95.9082714,
    abundance: Some(0.028),
  },
  Isotope {
    atomic_number: 41,
    element_name: "Niobium",
    mass_number: 93,
    atomic_mass: 92.9063730,
    abundance: Some(1.0),
  },
  Isotope {
    atomic_number: 42,
    element_name: "Molybdenum",
    mass_number: 92,
    atomic_mass: 91.90680796,
    abundance: Some(0.1453),
  },
  Isotope {
    atomic_number: 42,
    element_name: "Molybdenum",
    mass_number: 94,
    atomic_mass: 93.90508490,
    abundance: Some(0.0915),
  },
  Isotope {
    atomic_number: 42,
    element_name: "Molybdenum",
    mass_number: 95,
    atomic_mass: 94.90583877,
    abundance: Some(0.1584),
  },
  Isotope {
    atomic_number: 42,
    element_name: "Molybdenum",
    mass_number: 96,
    atomic_mass: 95.90467612,
    abundance: Some(0.1667),
  },
  Isotope {
    atomic_number: 42,
    element_name: "Molybdenum",
    mass_number: 97,
    atomic_mass: 96.90601812,
    abundance: Some(0.096),
  },
  Isotope {
    atomic_number: 42,
    element_name: "Molybdenum",
    mass_number: 98,
    atomic_mass: 97.90540482,
    abundance: Some(0.2439),
  },
  Isotope {
    atomic_number: 42,
    element_name: "Molybdenum",
    mass_number: 100,
    atomic_mass: 99.9074718,
    abundance: Some(0.0982),
  },
  Isotope {
    atomic_number: 43,
    element_name: "Technetium",
    mass_number: 97,
    atomic_mass: 96.9063667,
    abundance: None,
  },
  Isotope {
    atomic_number: 43,
    element_name: "Technetium",
    mass_number: 98,
    atomic_mass: 97.9072124,
    abundance: None,
  },
  Isotope {
    atomic_number: 43,
    element_name: "Technetium",
    mass_number: 99,
    atomic_mass: 98.9062508,
    abundance: None,
  },
  Isotope {
    atomic_number: 44,
    element_name: "Ruthenium",
    mass_number: 96,
    atomic_mass: 95.90759025,
    abundance: Some(0.0554),
  },
  Isotope {
    atomic_number: 44,
    element_name: "Ruthenium",
    mass_number: 98,
    atomic_mass: 97.9052868,
    abundance: Some(0.0187),
  },
  Isotope {
    atomic_number: 44,
    element_name: "Ruthenium",
    mass_number: 99,
    atomic_mass: 98.9059341,
    abundance: Some(0.1276),
  },
  Isotope {
    atomic_number: 44,
    element_name: "Ruthenium",
    mass_number: 100,
    atomic_mass: 99.9042143,
    abundance: Some(0.126),
  },
  Isotope {
    atomic_number: 44,
    element_name: "Ruthenium",
    mass_number: 101,
    atomic_mass: 100.9055769,
    abundance: Some(0.1706),
  },
  Isotope {
    atomic_number: 44,
    element_name: "Ruthenium",
    mass_number: 102,
    atomic_mass: 101.9043441,
    abundance: Some(0.3155),
  },
  Isotope {
    atomic_number: 44,
    element_name: "Ruthenium",
    mass_number: 104,
    atomic_mass: 103.9054275,
    abundance: Some(0.1862),
  },
  Isotope {
    atomic_number: 45,
    element_name: "Rhodium",
    mass_number: 103,
    atomic_mass: 102.9054980,
    abundance: Some(1.0),
  },
  Isotope {
    atomic_number: 46,
    element_name: "Palladium",
    mass_number: 102,
    atomic_mass: 101.9056022,
    abundance: Some(0.0102),
  },
  Isotope {
    atomic_number: 46,
    element_name: "Palladium",
    mass_number: 104,
    atomic_mass: 103.9040305,
    abundance: Some(0.1114),
  },
  Isotope {
    atomic_number: 46,
    element_name: "Palladium",
    mass_number: 105,
    atomic_mass: 104.9050796,
    abundance: Some(0.2233),
  },
  Isotope {
    atomic_number: 46,
    element_name: "Palladium",
    mass_number: 106,
    atomic_mass: 105.9034804,
    abundance: Some(0.2733),
  },
  Isotope {
    atomic_number: 46,
    element_name: "Palladium",
    mass_number: 108,
    atomic_mass: 107.9038916,
    abundance: Some(0.2646),
  },
  Isotope {
    atomic_number: 46,
    element_name: "Palladium",
    mass_number: 110,
    atomic_mass: 109.90517220,
    abundance: Some(0.1172),
  },
  Isotope {
    atomic_number: 47,
    element_name: "Silver",
    mass_number: 107,
    atomic_mass: 106.9050916,
    abundance: Some(0.51839),
  },
  Isotope {
    atomic_number: 47,
    element_name: "Silver",
    mass_number: 109,
    atomic_mass: 108.9047553,
    abundance: Some(0.48161),
  },
  Isotope {
    atomic_number: 48,
    element_name: "Cadmium",
    mass_number: 106,
    atomic_mass: 105.9064599,
    abundance: Some(0.0125),
  },
  Isotope {
    atomic_number: 48,
    element_name: "Cadmium",
    mass_number: 108,
    atomic_mass: 107.9041834,
    abundance: Some(0.0089),
  },
  Isotope {
    atomic_number: 48,
    element_name: "Cadmium",
    mass_number: 110,
    atomic_mass: 109.90300661,
    abundance: Some(0.1249),
  },
  Isotope {
    atomic_number: 48,
    element_name: "Cadmium",
    mass_number: 111,
    atomic_mass: 110.90418287,
    abundance: Some(0.128),
  },
  Isotope {
    atomic_number: 48,
    element_name: "Cadmium",
    mass_number: 112,
    atomic_mass: 111.90276287,
    abundance: Some(0.2413),
  },
  Isotope {
    atomic_number: 48,
    element_name: "Cadmium",
    mass_number: 113,
    atomic_mass: 112.90440813,
    abundance: Some(0.1222),
  },
  Isotope {
    atomic_number: 48,
    element_name: "Cadmium",
    mass_number: 114,
    atomic_mass: 113.90336509,
    abundance: Some(0.2873),
  },
  Isotope {
    atomic_number: 48,
    element_name: "Cadmium",
    mass_number: 116,
    atomic_mass: 115.90476315,
    abundance: Some(0.0749),
  },
  Isotope {
    atomic_number: 49,
    element_name: "Indium",
    mass_number: 113,
    atomic_mass: 112.90406184,
    abundance: Some(0.0429),
  },
  Isotope {
    atomic_number: 49,
    element_name: "Indium",
    mass_number: 115,
    atomic_mass: 114.903878776,
    abundance: Some(0.9571),
  },
  Isotope {
    atomic_number: 50,
    element_name: "Tin",
    mass_number: 112,
    atomic_mass: 111.90482387,
    abundance: Some(0.0097),
  },
  Isotope {
    atomic_number: 50,
    element_name: "Tin",
    mass_number: 114,
    atomic_mass: 113.9027827,
    abundance: Some(0.0066),
  },
  Isotope {
    atomic_number: 50,
    element_name: "Tin",
    mass_number: 115,
    atomic_mass: 114.903344699,
    abundance: Some(0.0034),
  },
  Isotope {
    atomic_number: 50,
    element_name: "Tin",
    mass_number: 116,
    atomic_mass: 115.90174280,
    abundance: Some(0.1454),
  },
  Isotope {
    atomic_number: 50,
    element_name: "Tin",
    mass_number: 117,
    atomic_mass: 116.90295398,
    abundance: Some(0.0768),
  },
  Isotope {
    atomic_number: 50,
    element_name: "Tin",
    mass_number: 118,
    atomic_mass: 117.90160657,
    abundance: Some(0.2422),
  },
  Isotope {
    atomic_number: 50,
    element_name: "Tin",
    mass_number: 119,
    atomic_mass: 118.90331117,
    abundance: Some(0.0859),
  },
  Isotope {
    atomic_number: 50,
    element_name: "Tin",
    mass_number: 120,
    atomic_mass: 119.90220163,
    abundance: Some(0.3258),
  },
  Isotope {
    atomic_number: 50,
    element_name: "Tin",
    mass_number: 122,
    atomic_mass: 121.9034438,
    abundance: Some(0.0463),
  },
  Isotope {
    atomic_number: 50,
    element_name: "Tin",
    mass_number: 124,
    atomic_mass: 123.9052766,
    abundance: Some(0.0579),
  },
  Isotope {
    atomic_number: 51,
    element_name: "Antimony",
    mass_number: 121,
    atomic_mass: 120.9038120,
    abundance: Some(0.5721),
  },
  Isotope {
    atomic_number: 51,
    element_name: "Antimony",
    mass_number: 123,
    atomic_mass: 122.9042132,
    abundance: Some(0.4279),
  },
  Isotope {
    atomic_number: 52,
    element_name: "Tellurium",
    mass_number: 120,
    atomic_mass: 119.9040593,
    abundance: Some(0.0009),
  },
  Isotope {
    atomic_number: 52,
    element_name: "Tellurium",
    mass_number: 122,
    atomic_mass: 121.9030435,
    abundance: Some(0.0255),
  },
  Isotope {
    atomic_number: 52,
    element_name: "Tellurium",
    mass_number: 123,
    atomic_mass: 122.9042698,
    abundance: Some(0.0089),
  },
  Isotope {
    atomic_number: 52,
    element_name: "Tellurium",
    mass_number: 124,
    atomic_mass: 123.9028171,
    abundance: Some(0.0474),
  },
  Isotope {
    atomic_number: 52,
    element_name: "Tellurium",
    mass_number: 125,
    atomic_mass: 124.9044299,
    abundance: Some(0.0707),
  },
  Isotope {
    atomic_number: 52,
    element_name: "Tellurium",
    mass_number: 126,
    atomic_mass: 125.9033109,
    abundance: Some(0.1884),
  },
  Isotope {
    atomic_number: 52,
    element_name: "Tellurium",
    mass_number: 128,
    atomic_mass: 127.90446128,
    abundance: Some(0.3174),
  },
  Isotope {
    atomic_number: 52,
    element_name: "Tellurium",
    mass_number: 130,
    atomic_mass: 129.906222748,
    abundance: Some(0.3408),
  },
  Isotope {
    atomic_number: 53,
    element_name: "Iodine",
    mass_number: 127,
    atomic_mass: 126.9044719,
    abundance: Some(1.0),
  },
  Isotope {
    atomic_number: 54,
    element_name: "Xenon",
    mass_number: 124,
    atomic_mass: 123.9058920,
    abundance: Some(0.000952),
  },
  Isotope {
    atomic_number: 54,
    element_name: "Xenon",
    mass_number: 126,
    atomic_mass: 125.9042983,
    abundance: Some(0.00089),
  },
  Isotope {
    atomic_number: 54,
    element_name: "Xenon",
    mass_number: 128,
    atomic_mass: 127.9035310,
    abundance: Some(0.019102),
  },
  Isotope {
    atomic_number: 54,
    element_name: "Xenon",
    mass_number: 129,
    atomic_mass: 128.9047808611,
    abundance: Some(0.264006),
  },
  Isotope {
    atomic_number: 54,
    element_name: "Xenon",
    mass_number: 130,
    atomic_mass: 129.903509349,
    abundance: Some(0.04071),
  },
  Isotope {
    atomic_number: 54,
    element_name: "Xenon",
    mass_number: 131,
    atomic_mass: 130.90508406,
    abundance: Some(0.212324),
  },
  Isotope {
    atomic_number: 54,
    element_name: "Xenon",
    mass_number: 132,
    atomic_mass: 131.9041550856,
    abundance: Some(0.269086),
  },
  Isotope {
    atomic_number: 54,
    element_name: "Xenon",
    mass_number: 134,
    atomic_mass: 133.90539466,
    abundance: Some(0.104357),
  },
  Isotope {
    atomic_number: 54,
    element_name: "Xenon",
    mass_number: 136,
    atomic_mass: 135.907214484,
    abundance: Some(0.088573),
  },
  Isotope {
    atomic_number: 55,
    element_name: "Cesium",
    mass_number: 133,
    atomic_mass: 132.9054519610,
    abundance: Some(1.0),
  },
  Isotope {
    atomic_number: 56,
    element_name: "Barium",
    mass_number: 130,
    atomic_mass: 129.9063207,
    abundance: Some(0.00106),
  },
  Isotope {
    atomic_number: 56,
    element_name: "Barium",
    mass_number: 132,
    atomic_mass: 131.9050611,
    abundance: Some(0.00101),
  },
  Isotope {
    atomic_number: 56,
    element_name: "Barium",
    mass_number: 134,
    atomic_mass: 133.90450818,
    abundance: Some(0.02417),
  },
  Isotope {
    atomic_number: 56,
    element_name: "Barium",
    mass_number: 135,
    atomic_mass: 134.90568838,
    abundance: Some(0.06592),
  },
  Isotope {
    atomic_number: 56,
    element_name: "Barium",
    mass_number: 136,
    atomic_mass: 135.90457573,
    abundance: Some(0.07854),
  },
  Isotope {
    atomic_number: 56,
    element_name: "Barium",
    mass_number: 137,
    atomic_mass: 136.90582714,
    abundance: Some(0.11232),
  },
  Isotope {
    atomic_number: 56,
    element_name: "Barium",
    mass_number: 138,
    atomic_mass: 137.90524700,
    abundance: Some(0.71698),
  },
  Isotope {
    atomic_number: 57,
    element_name: "Lanthanum",
    mass_number: 138,
    atomic_mass: 137.9071149,
    abundance: Some(0.0008881),
  },
  Isotope {
    atomic_number: 57,
    element_name: "Lanthanum",
    mass_number: 139,
    atomic_mass: 138.9063563,
    abundance: Some(0.9991119),
  },
  Isotope {
    atomic_number: 58,
    element_name: "Cerium",
    mass_number: 136,
    atomic_mass: 135.90712921,
    abundance: Some(0.00185),
  },
  Isotope {
    atomic_number: 58,
    element_name: "Cerium",
    mass_number: 138,
    atomic_mass: 137.905991,
    abundance: Some(0.00251),
  },
  Isotope {
    atomic_number: 58,
    element_name: "Cerium",
    mass_number: 140,
    atomic_mass: 139.9054431,
    abundance: Some(0.8845),
  },
  Isotope {
    atomic_number: 58,
    element_name: "Cerium",
    mass_number: 142,
    atomic_mass: 141.9092504,
    abundance: Some(0.11114),
  },
  Isotope {
    atomic_number: 59,
    element_name: "Praseodymium",
    mass_number: 141,
    atomic_mass: 140.9076576,
    abundance: Some(1.0),
  },
  Isotope {
    atomic_number: 60,
    element_name: "Neodymium",
    mass_number: 142,
    atomic_mass: 141.9077290,
    abundance: Some(0.27152),
  },
  Isotope {
    atomic_number: 60,
    element_name: "Neodymium",
    mass_number: 143,
    atomic_mass: 142.9098200,
    abundance: Some(0.12174),
  },
  Isotope {
    atomic_number: 60,
    element_name: "Neodymium",
    mass_number: 144,
    atomic_mass: 143.9100930,
    abundance: Some(0.23798),
  },
  Isotope {
    atomic_number: 60,
    element_name: "Neodymium",
    mass_number: 145,
    atomic_mass: 144.9125793,
    abundance: Some(0.08293),
  },
  Isotope {
    atomic_number: 60,
    element_name: "Neodymium",
    mass_number: 146,
    atomic_mass: 145.9131226,
    abundance: Some(0.17189),
  },
  Isotope {
    atomic_number: 60,
    element_name: "Neodymium",
    mass_number: 148,
    atomic_mass: 147.9168993,
    abundance: Some(0.05756),
  },
  Isotope {
    atomic_number: 60,
    element_name: "Neodymium",
    mass_number: 150,
    atomic_mass: 149.9209022,
    abundance: Some(0.05638),
  },
  Isotope {
    atomic_number: 61,
    element_name: "Promethium",
    mass_number: 145,
    atomic_mass: 144.9127559,
    abundance: None,
  },
  Isotope {
    atomic_number: 61,
    element_name: "Promethium",
    mass_number: 147,
    atomic_mass: 146.9151450,
    abundance: None,
  },
  Isotope {
    atomic_number: 62,
    element_name: "Samarium",
    mass_number: 144,
    atomic_mass: 143.9120065,
    abundance: Some(0.0307),
  },
  Isotope {
    atomic_number: 62,
    element_name: "Samarium",
    mass_number: 147,
    atomic_mass: 146.9149044,
    abundance: Some(0.1499),
  },
  Isotope {
    atomic_number: 62,
    element_name: "Samarium",
    mass_number: 148,
    atomic_mass: 147.9148292,
    abundance: Some(0.1124),
  },
  Isotope {
    atomic_number: 62,
    element_name: "Samarium",
    mass_number: 149,
    atomic_mass: 148.9171921,
    abundance: Some(0.1382),
  },
  Isotope {
    atomic_number: 62,
    element_name: "Samarium",
    mass_number: 150,
    atomic_mass: 149.9172829,
    abundance: Some(0.0738),
  },
  Isotope {
    atomic_number: 62,
    element_name: "Samarium",
    mass_number: 152,
    atomic_mass: 151.9197397,
    abundance: Some(0.2675),
  },
  Isotope {
    atomic_number: 62,
    element_name: "Samarium",
    mass_number: 154,
    atomic_mass: 153.9222169,
    abundance: Some(0.2275),
  },
  Isotope {
    atomic_number: 63,
    element_name: "Europium",
    mass_number: 151,
    atomic_mass: 150.9198578,
    abundance: Some(0.4781),
  },
  Isotope {
    atomic_number: 63,
    element_name: "Europium",
    mass_number: 153,
    atomic_mass: 152.9212380,
    abundance: Some(0.5219),
  },
  Isotope {
    atomic_number: 64,
    element_name: "Gadolinium",
    mass_number: 152,
    atomic_mass: 151.9197995,
    abundance: Some(0.002),
  },
  Isotope {
    atomic_number: 64,
    element_name: "Gadolinium",
    mass_number: 154,
    atomic_mass: 153.9208741,
    abundance: Some(0.0218),
  },
  Isotope {
    atomic_number: 64,
    element_name: "Gadolinium",
    mass_number: 155,
    atomic_mass: 154.9226305,
    abundance: Some(0.148),
  },
  Isotope {
    atomic_number: 64,
    element_name: "Gadolinium",
    mass_number: 156,
    atomic_mass: 155.9221312,
    abundance: Some(0.2047),
  },
  Isotope {
    atomic_number: 64,
    element_name: "Gadolinium",
    mass_number: 157,
    atomic_mass: 156.9239686,
    abundance: Some(0.1565),
  },
  Isotope {
    atomic_number: 64,
    element_name: "Gadolinium",
    mass_number: 158,
    atomic_mass: 157.9241123,
    abundance: Some(0.2484),
  },
  Isotope {
    atomic_number: 64,
    element_name: "Gadolinium",
    mass_number: 160,
    atomic_mass: 159.9270624,
    abundance: Some(0.2186),
  },
  Isotope {
    atomic_number: 65,
    element_name: "Terbium",
    mass_number: 159,
    atomic_mass: 158.9253547,
    abundance: Some(1.0),
  },
  Isotope {
    atomic_number: 66,
    element_name: "Dysprosium",
    mass_number: 156,
    atomic_mass: 155.9242847,
    abundance: Some(0.00056),
  },
  Isotope {
    atomic_number: 66,
    element_name: "Dysprosium",
    mass_number: 158,
    atomic_mass: 157.9244159,
    abundance: Some(0.00095),
  },
  Isotope {
    atomic_number: 66,
    element_name: "Dysprosium",
    mass_number: 160,
    atomic_mass: 159.9252046,
    abundance: Some(0.02329),
  },
  Isotope {
    atomic_number: 66,
    element_name: "Dysprosium",
    mass_number: 161,
    atomic_mass: 160.9269405,
    abundance: Some(0.18889),
  },
  Isotope {
    atomic_number: 66,
    element_name: "Dysprosium",
    mass_number: 162,
    atomic_mass: 161.9268056,
    abundance: Some(0.25475),
  },
  Isotope {
    atomic_number: 66,
    element_name: "Dysprosium",
    mass_number: 163,
    atomic_mass: 162.9287383,
    abundance: Some(0.24896),
  },
  Isotope {
    atomic_number: 66,
    element_name: "Dysprosium",
    mass_number: 164,
    atomic_mass: 163.9291819,
    abundance: Some(0.2826),
  },
  Isotope {
    atomic_number: 67,
    element_name: "Holmium",
    mass_number: 165,
    atomic_mass: 164.9303288,
    abundance: Some(1.0),
  },
  Isotope {
    atomic_number: 68,
    element_name: "Erbium",
    mass_number: 162,
    atomic_mass: 161.9287884,
    abundance: Some(0.00139),
  },
  Isotope {
    atomic_number: 68,
    element_name: "Erbium",
    mass_number: 164,
    atomic_mass: 163.9292088,
    abundance: Some(0.01601),
  },
  Isotope {
    atomic_number: 68,
    element_name: "Erbium",
    mass_number: 166,
    atomic_mass: 165.9302995,
    abundance: Some(0.33503),
  },
  Isotope {
    atomic_number: 68,
    element_name: "Erbium",
    mass_number: 167,
    atomic_mass: 166.9320546,
    abundance: Some(0.22869),
  },
  Isotope {
    atomic_number: 68,
    element_name: "Erbium",
    mass_number: 168,
    atomic_mass: 167.9323767,
    abundance: Some(0.26978),
  },
  Isotope {
    atomic_number: 68,
    element_name: "Erbium",
    mass_number: 170,
    atomic_mass: 169.9354702,
    abundance: Some(0.1491),
  },
  Isotope {
    atomic_number: 69,
    element_name: "Thulium",
    mass_number: 169,
    atomic_mass: 168.9342179,
    abundance: Some(1.0),
  },
  Isotope {
    atomic_number: 70,
    element_name: "Ytterbium",
    mass_number: 168,
    atomic_mass: 167.9338896,
    abundance: Some(0.00123),
  },
  Isotope {
    atomic_number: 70,
    element_name: "Ytterbium",
    mass_number: 170,
    atomic_mass: 169.9347664,
    abundance: Some(0.02982),
  },
  Isotope {
    atomic_number: 70,
    element_name: "Ytterbium",
    mass_number: 171,
    atomic_mass: 170.9363302,
    abundance: Some(0.1409),
  },
  Isotope {
    atomic_number: 70,
    element_name: "Ytterbium",
    mass_number: 172,
    atomic_mass: 171.9363859,
    abundance: Some(0.2168),
  },
  Isotope {
    atomic_number: 70,
    element_name: "Ytterbium",
    mass_number: 173,
    atomic_mass: 172.9382151,
    abundance: Some(0.16103),
  },
  Isotope {
    atomic_number: 70,
    element_name: "Ytterbium",
    mass_number: 174,
    atomic_mass: 173.9388664,
    abundance: Some(0.32026),
  },
  Isotope {
    atomic_number: 70,
    element_name: "Ytterbium",
    mass_number: 176,
    atomic_mass: 175.9425764,
    abundance: Some(0.12996),
  },
  Isotope {
    atomic_number: 71,
    element_name: "Lutetium",
    mass_number: 175,
    atomic_mass: 174.9407752,
    abundance: Some(0.97401),
  },
  Isotope {
    atomic_number: 71,
    element_name: "Lutetium",
    mass_number: 176,
    atomic_mass: 175.9426897,
    abundance: Some(0.02599),
  },
  Isotope {
    atomic_number: 72,
    element_name: "Hafnium",
    mass_number: 174,
    atomic_mass: 173.9400461,
    abundance: Some(0.0016),
  },
  Isotope {
    atomic_number: 72,
    element_name: "Hafnium",
    mass_number: 176,
    atomic_mass: 175.9414076,
    abundance: Some(0.0526),
  },
  Isotope {
    atomic_number: 72,
    element_name: "Hafnium",
    mass_number: 177,
    atomic_mass: 176.9432277,
    abundance: Some(0.186),
  },
  Isotope {
    atomic_number: 72,
    element_name: "Hafnium",
    mass_number: 178,
    atomic_mass: 177.9437058,
    abundance: Some(0.2728),
  },
  Isotope {
    atomic_number: 72,
    element_name: "Hafnium",
    mass_number: 179,
    atomic_mass: 178.9458232,
    abundance: Some(0.1362),
  },
  Isotope {
    atomic_number: 72,
    element_name: "Hafnium",
    mass_number: 180,
    atomic_mass: 179.9465570,
    abundance: Some(0.3508),
  },
  Isotope {
    atomic_number: 73,
    element_name: "Tantalum",
    mass_number: 180,
    atomic_mass: 179.9474648,
    abundance: Some(0.0001201),
  },
  Isotope {
    atomic_number: 73,
    element_name: "Tantalum",
    mass_number: 181,
    atomic_mass: 180.9479958,
    abundance: Some(0.9998799),
  },
  Isotope {
    atomic_number: 74,
    element_name: "Tungsten",
    mass_number: 180,
    atomic_mass: 179.9467108,
    abundance: Some(0.0012),
  },
  Isotope {
    atomic_number: 74,
    element_name: "Tungsten",
    mass_number: 182,
    atomic_mass: 181.94820394,
    abundance: Some(0.265),
  },
  Isotope {
    atomic_number: 74,
    element_name: "Tungsten",
    mass_number: 183,
    atomic_mass: 182.95022275,
    abundance: Some(0.1431),
  },
  Isotope {
    atomic_number: 74,
    element_name: "Tungsten",
    mass_number: 184,
    atomic_mass: 183.95093092,
    abundance: Some(0.3064),
  },
  Isotope {
    atomic_number: 74,
    element_name: "Tungsten",
    mass_number: 186,
    atomic_mass: 185.9543628,
    abundance: Some(0.2843),
  },
  Isotope {
    atomic_number: 75,
    element_name: "Rhenium",
    mass_number: 185,
    atomic_mass: 184.9529545,
    abundance: Some(0.374),
  },
  Isotope {
    atomic_number: 75,
    element_name: "Rhenium",
    mass_number: 187,
    atomic_mass: 186.9557501,
    abundance: Some(0.626),
  },
  Isotope {
    atomic_number: 76,
    element_name: "Osmium",
    mass_number: 184,
    atomic_mass: 183.9524885,
    abundance: Some(0.0002),
  },
  Isotope {
    atomic_number: 76,
    element_name: "Osmium",
    mass_number: 186,
    atomic_mass: 185.9538350,
    abundance: Some(0.0159),
  },
  Isotope {
    atomic_number: 76,
    element_name: "Osmium",
    mass_number: 187,
    atomic_mass: 186.9557474,
    abundance: Some(0.0196),
  },
  Isotope {
    atomic_number: 76,
    element_name: "Osmium",
    mass_number: 188,
    atomic_mass: 187.9558352,
    abundance: Some(0.1324),
  },
  Isotope {
    atomic_number: 76,
    element_name: "Osmium",
    mass_number: 189,
    atomic_mass: 188.9581442,
    abundance: Some(0.1615),
  },
  Isotope {
    atomic_number: 76,
    element_name: "Osmium",
    mass_number: 190,
    atomic_mass: 189.9584437,
    abundance: Some(0.2626),
  },
  Isotope {
    atomic_number: 76,
    element_name: "Osmium",
    mass_number: 192,
    atomic_mass: 191.9614770,
    abundance: Some(0.4078),
  },
  Isotope {
    atomic_number: 77,
    element_name: "Iridium",
    mass_number: 191,
    atomic_mass: 190.9605893,
    abundance: Some(0.373),
  },
  Isotope {
    atomic_number: 77,
    element_name: "Iridium",
    mass_number: 193,
    atomic_mass: 192.9629216,
    abundance: Some(0.627),
  },
  Isotope {
    atomic_number: 78,
    element_name: "Platinum",
    mass_number: 190,
    atomic_mass: 189.9599297,
    abundance: Some(0.00012),
  },
  Isotope {
    atomic_number: 78,
    element_name: "Platinum",
    mass_number: 192,
    atomic_mass: 191.9610387,
    abundance: Some(0.00782),
  },
  Isotope {
    atomic_number: 78,
    element_name: "Platinum",
    mass_number: 194,
    atomic_mass: 193.9626809,
    abundance: Some(0.3286),
  },
  Isotope {
    atomic_number: 78,
    element_name: "Platinum",
    mass_number: 195,
    atomic_mass: 194.9647917,
    abundance: Some(0.3378),
  },
  Isotope {
    atomic_number: 78,
    element_name: "Platinum",
    mass_number: 196,
    atomic_mass: 195.96495209,
    abundance: Some(0.2521),
  },
  Isotope {
    atomic_number: 78,
    element_name: "Platinum",
    mass_number: 198,
    atomic_mass: 197.9678949,
    abundance: Some(0.07356),
  },
  Isotope {
    atomic_number: 79,
    element_name: "Gold",
    mass_number: 197,
    atomic_mass: 196.96656879,
    abundance: Some(1.0),
  },
  Isotope {
    atomic_number: 80,
    element_name: "Mercury",
    mass_number: 196,
    atomic_mass: 195.9658326,
    abundance: Some(0.0015),
  },
  Isotope {
    atomic_number: 80,
    element_name: "Mercury",
    mass_number: 198,
    atomic_mass: 197.96676860,
    abundance: Some(0.0997),
  },
  Isotope {
    atomic_number: 80,
    element_name: "Mercury",
    mass_number: 199,
    atomic_mass: 198.96828064,
    abundance: Some(0.1687),
  },
  Isotope {
    atomic_number: 80,
    element_name: "Mercury",
    mass_number: 200,
    atomic_mass: 199.96832659,
    abundance: Some(0.231),
  },
  Isotope {
    atomic_number: 80,
    element_name: "Mercury",
    mass_number: 201,
    atomic_mass: 200.97030284,
    abundance: Some(0.1318),
  },
  Isotope {
    atomic_number: 80,
    element_name: "Mercury",
    mass_number: 202,
    atomic_mass: 201.97064340,
    abundance: Some(0.2986),
  },
  Isotope {
    atomic_number: 80,
    element_name: "Mercury",
    mass_number: 204,
    atomic_mass: 203.97349398,
    abundance: Some(0.0687),
  },
  Isotope {
    atomic_number: 81,
    element_name: "Thallium",
    mass_number: 203,
    atomic_mass: 202.9723446,
    abundance: Some(0.2952),
  },
  Isotope {
    atomic_number: 81,
    element_name: "Thallium",
    mass_number: 205,
    atomic_mass: 204.9744278,
    abundance: Some(0.7048),
  },
  Isotope {
    atomic_number: 82,
    element_name: "Lead",
    mass_number: 204,
    atomic_mass: 203.9730440,
    abundance: Some(0.014),
  },
  Isotope {
    atomic_number: 82,
    element_name: "Lead",
    mass_number: 206,
    atomic_mass: 205.9744657,
    abundance: Some(0.241),
  },
  Isotope {
    atomic_number: 82,
    element_name: "Lead",
    mass_number: 207,
    atomic_mass: 206.9758973,
    abundance: Some(0.221),
  },
  Isotope {
    atomic_number: 82,
    element_name: "Lead",
    mass_number: 208,
    atomic_mass: 207.9766525,
    abundance: Some(0.524),
  },
  Isotope {
    atomic_number: 83,
    element_name: "Bismuth",
    mass_number: 209,
    atomic_mass: 208.9803991,
    abundance: Some(1.0),
  },
  Isotope {
    atomic_number: 84,
    element_name: "Polonium",
    mass_number: 209,
    atomic_mass: 208.9824308,
    abundance: None,
  },
  Isotope {
    atomic_number: 84,
    element_name: "Polonium",
    mass_number: 210,
    atomic_mass: 209.9828741,
    abundance: None,
  },
  Isotope {
    atomic_number: 85,
    element_name: "Astatine",
    mass_number: 210,
    atomic_mass: 209.9871479,
    abundance: None,
  },
  Isotope {
    atomic_number: 85,
    element_name: "Astatine",
    mass_number: 211,
    atomic_mass: 210.9874966,
    abundance: None,
  },
  Isotope {
    atomic_number: 86,
    element_name: "Radon",
    mass_number: 211,
    atomic_mass: 210.9906011,
    abundance: None,
  },
  Isotope {
    atomic_number: 86,
    element_name: "Radon",
    mass_number: 220,
    atomic_mass: 220.0113941,
    abundance: None,
  },
  Isotope {
    atomic_number: 86,
    element_name: "Radon",
    mass_number: 222,
    atomic_mass: 222.0175782,
    abundance: None,
  },
  Isotope {
    atomic_number: 87,
    element_name: "Francium",
    mass_number: 223,
    atomic_mass: 223.0197360,
    abundance: None,
  },
  Isotope {
    atomic_number: 88,
    element_name: "Radium",
    mass_number: 223,
    atomic_mass: 223.0185023,
    abundance: None,
  },
  Isotope {
    atomic_number: 88,
    element_name: "Radium",
    mass_number: 224,
    atomic_mass: 224.0202120,
    abundance: None,
  },
  Isotope {
    atomic_number: 88,
    element_name: "Radium",
    mass_number: 226,
    atomic_mass: 226.0254103,
    abundance: None,
  },
  Isotope {
    atomic_number: 88,
    element_name: "Radium",
    mass_number: 228,
    atomic_mass: 228.0310707,
    abundance: None,
  },
  Isotope {
    atomic_number: 89,
    element_name: "Actinium",
    mass_number: 227,
    atomic_mass: 227.0277523,
    abundance: None,
  },
  Isotope {
    atomic_number: 90,
    element_name: "Thorium",
    mass_number: 230,
    atomic_mass: 230.0331341,
    abundance: None,
  },
  Isotope {
    atomic_number: 90,
    element_name: "Thorium",
    mass_number: 232,
    atomic_mass: 232.0380558,
    abundance: Some(1.0),
  },
  Isotope {
    atomic_number: 91,
    element_name: "Protactinium",
    mass_number: 231,
    atomic_mass: 231.0358842,
    abundance: Some(1.0),
  },
  Isotope {
    atomic_number: 92,
    element_name: "Uranium",
    mass_number: 233,
    atomic_mass: 233.0396355,
    abundance: None,
  },
  Isotope {
    atomic_number: 92,
    element_name: "Uranium",
    mass_number: 234,
    atomic_mass: 234.0409523,
    abundance: Some(5.4e-05),
  },
  Isotope {
    atomic_number: 92,
    element_name: "Uranium",
    mass_number: 235,
    atomic_mass: 235.0439301,
    abundance: Some(0.007204),
  },
  Isotope {
    atomic_number: 92,
    element_name: "Uranium",
    mass_number: 236,
    atomic_mass: 236.0455682,
    abundance: None,
  },
  Isotope {
    atomic_number: 92,
    element_name: "Uranium",
    mass_number: 238,
    atomic_mass: 238.0507884,
    abundance: Some(0.992742),
  },
  Isotope {
    atomic_number: 93,
    element_name: "Neptunium",
    mass_number: 236,
    atomic_mass: 236.046570,
    abundance: None,
  },
  Isotope {
    atomic_number: 93,
    element_name: "Neptunium",
    mass_number: 237,
    atomic_mass: 237.0481736,
    abundance: None,
  },
  Isotope {
    atomic_number: 94,
    element_name: "Plutonium",
    mass_number: 238,
    atomic_mass: 238.0495601,
    abundance: None,
  },
  Isotope {
    atomic_number: 94,
    element_name: "Plutonium",
    mass_number: 239,
    atomic_mass: 239.0521636,
    abundance: None,
  },
  Isotope {
    atomic_number: 94,
    element_name: "Plutonium",
    mass_number: 240,
    atomic_mass: 240.0538138,
    abundance: None,
  },
  Isotope {
    atomic_number: 94,
    element_name: "Plutonium",
    mass_number: 241,
    atomic_mass: 241.0568517,
    abundance: None,
  },
  Isotope {
    atomic_number: 94,
    element_name: "Plutonium",
    mass_number: 242,
    atomic_mass: 242.0587428,
    abundance: None,
  },
  Isotope {
    atomic_number: 94,
    element_name: "Plutonium",
    mass_number: 244,
    atomic_mass: 244.0642053,
    abundance: None,
  },
  Isotope {
    atomic_number: 95,
    element_name: "Americium",
    mass_number: 241,
    atomic_mass: 241.0568293,
    abundance: None,
  },
  Isotope {
    atomic_number: 95,
    element_name: "Americium",
    mass_number: 243,
    atomic_mass: 243.0613813,
    abundance: None,
  },
  Isotope {
    atomic_number: 96,
    element_name: "Curium",
    mass_number: 243,
    atomic_mass: 243.0613893,
    abundance: None,
  },
  Isotope {
    atomic_number: 96,
    element_name: "Curium",
    mass_number: 244,
    atomic_mass: 244.0627528,
    abundance: None,
  },
  Isotope {
    atomic_number: 96,
    element_name: "Curium",
    mass_number: 245,
    atomic_mass: 245.0654915,
    abundance: None,
  },
  Isotope {
    atomic_number: 96,
    element_name: "Curium",
    mass_number: 246,
    atomic_mass: 246.0672238,
    abundance: None,
  },
  Isotope {
    atomic_number: 96,
    element_name: "Curium",
    mass_number: 247,
    atomic_mass: 247.0703541,
    abundance: None,
  },
  Isotope {
    atomic_number: 96,
    element_name: "Curium",
    mass_number: 248,
    atomic_mass: 248.0723499,
    abundance: None,
  },
  Isotope {
    atomic_number: 97,
    element_name: "Berkelium",
    mass_number: 247,
    atomic_mass: 247.0703073,
    abundance: None,
  },
  Isotope {
    atomic_number: 97,
    element_name: "Berkelium",
    mass_number: 249,
    atomic_mass: 249.0749877,
    abundance: None,
  },
  Isotope {
    atomic_number: 98,
    element_name: "Californium",
    mass_number: 249,
    atomic_mass: 249.0748539,
    abundance: None,
  },
  Isotope {
    atomic_number: 98,
    element_name: "Californium",
    mass_number: 250,
    atomic_mass: 250.0764062,
    abundance: None,
  },
  Isotope {
    atomic_number: 98,
    element_name: "Californium",
    mass_number: 251,
    atomic_mass: 251.0795886,
    abundance: None,
  },
  Isotope {
    atomic_number: 98,
    element_name: "Californium",
    mass_number: 252,
    atomic_mass: 252.0816272,
    abundance: None,
  },
  Isotope {
    atomic_number: 99,
    element_name: "Einsteinium",
    mass_number: 252,
    atomic_mass: 252.082980,
    abundance: None,
  },
  Isotope {
    atomic_number: 100,
    element_name: "Fermium",
    mass_number: 257,
    atomic_mass: 257.0951061,
    abundance: None,
  },
  Isotope {
    atomic_number: 101,
    element_name: "Mendelevium",
    mass_number: 258,
    atomic_mass: 258.0984315,
    abundance: None,
  },
  Isotope {
    atomic_number: 101,
    element_name: "Mendelevium",
    mass_number: 260,
    atomic_mass: 260.10365,
    abundance: None,
  },
  Isotope {
    atomic_number: 102,
    element_name: "Nobelium",
    mass_number: 259,
    atomic_mass: 259.10103,
    abundance: None,
  },
  Isotope {
    atomic_number: 103,
    element_name: "Lawrencium",
    mass_number: 262,
    atomic_mass: 262.10961,
    abundance: None,
  },
  Isotope {
    atomic_number: 104,
    element_name: "Rutherfordium",
    mass_number: 267,
    atomic_mass: 267.12179,
    abundance: None,
  },
  Isotope {
    atomic_number: 105,
    element_name: "Dubnium",
    mass_number: 268,
    atomic_mass: 268.12567,
    abundance: None,
  },
  Isotope {
    atomic_number: 106,
    element_name: "Seaborgium",
    mass_number: 271,
    atomic_mass: 271.13393,
    abundance: None,
  },
  Isotope {
    atomic_number: 107,
    element_name: "Bohrium",
    mass_number: 272,
    atomic_mass: 272.13826,
    abundance: None,
  },
  Isotope {
    atomic_number: 108,
    element_name: "Hassium",
    mass_number: 270,
    atomic_mass: 270.13429,
    abundance: None,
  },
  Isotope {
    atomic_number: 109,
    element_name: "Meitnerium",
    mass_number: 276,
    atomic_mass: 276.15159,
    abundance: None,
  },
  Isotope {
    atomic_number: 110,
    element_name: "Darmstadtium",
    mass_number: 281,
    atomic_mass: 281.16451,
    abundance: None,
  },
  Isotope {
    atomic_number: 111,
    element_name: "Roentgenium",
    mass_number: 280,
    atomic_mass: 280.16514,
    abundance: None,
  },
  Isotope {
    atomic_number: 112,
    element_name: "Copernicium",
    mass_number: 285,
    atomic_mass: 285.17712,
    abundance: None,
  },
  Isotope {
    atomic_number: 113,
    element_name: "Nihonium",
    mass_number: 284,
    atomic_mass: 284.17873,
    abundance: None,
  },
  Isotope {
    atomic_number: 114,
    element_name: "Flerovium",
    mass_number: 289,
    atomic_mass: 289.19042,
    abundance: None,
  },
  Isotope {
    atomic_number: 115,
    element_name: "Moscovium",
    mass_number: 288,
    atomic_mass: 288.19274,
    abundance: None,
  },
  Isotope {
    atomic_number: 116,
    element_name: "Livermorium",
    mass_number: 293,
    atomic_mass: 293.20449,
    abundance: None,
  },
  Isotope {
    atomic_number: 117,
    element_name: "Tennessine",
    mass_number: 292,
    atomic_mass: 292.20746,
    abundance: None,
  },
  Isotope {
    atomic_number: 118,
    element_name: "Oganesson",
    mass_number: 294,
    atomic_mass: 294.21392,
    abundance: None,
  },
];
fn missing_not_available() -> Expr {
  call1("Missing", str_expr("NotAvailable"))
}

/// One ground-state nuclide of the NUBASE2020 chart
/// (`crates/woxi-data/resources/isotope_data.tsv.gz`, see `scripts/gen_isotope_data.py`).
struct ChartRow {
  /// Mass excess in keV.
  mass_excess: Option<f64>,
  /// `None` for stable nuclides; `Some(None)` when the half-life is unknown.
  half_life: Option<Option<(f64, &'static str)>>,
  /// NUBASE decay codes (`"A"`, `"B-"`, `"SF"`, …) with their branching
  /// ratio in percent when stated.
  modes: Vec<(&'static str, Option<f64>)>,
}

static CHART: std::sync::LazyLock<
  std::collections::HashMap<(i128, i128), ChartRow>,
> = std::sync::LazyLock::new(|| {
  use flate2::read::GzDecoder;
  use std::io::Read;
  let compressed = woxi_data::ISOTOPE_DATA_TSV_GZ;
  let mut text = String::new();
  GzDecoder::new(compressed)
    .read_to_string(&mut text)
    .expect("isotope_data.tsv.gz is valid gzip");
  let text: &'static str = Box::leak(text.into_boxed_str());
  let mut chart = std::collections::HashMap::new();
  for line in text.lines().filter(|l| !l.starts_with('#')) {
    let f: Vec<&'static str> = line.split('\t').collect();
    if f.len() < 6 {
      continue;
    }
    let (Ok(z), Ok(a)) = (f[0].parse::<i128>(), f[1].parse::<i128>()) else {
      continue;
    };
    let half_life = match f[3] {
      "stbl" => None,
      v => Some(
        v.trim_start_matches(['<', '>', '~'])
          .parse::<f64>()
          .ok()
          .map(|x| (x, f[4])),
      ),
    };
    let modes = f[5]
      .split(';')
      .filter(|m| !m.is_empty())
      .map(|m| {
        let end = m.find(['=', '<', '>', '~', ' ']).unwrap_or(m.len());
        let ratio = m[end..]
          .trim_start_matches(['=', '<', '>', '~'])
          .split(' ')
          .next()
          .and_then(|v| v.parse::<f64>().ok());
        (&m[..end], ratio)
      })
      .collect();
    chart.insert(
      (z, a),
      ChartRow {
        mass_excess: f[2].parse().ok(),
        half_life,
        modes,
      },
    );
  }
  chart
});

/// Every isotope: the NUBASE2020 ground states, with NIST's atomic masses
/// and abundances where NIST lists the isotope, sorted by (Z, A).
static ALL_ISOTOPES: std::sync::LazyLock<Vec<Isotope>> =
  std::sync::LazyLock::new(|| {
    let mut out: Vec<Isotope> = Vec::new();
    for (&(z, a), row) in CHART.iter() {
      let nist = ISOTOPES
        .iter()
        .find(|i| i.atomic_number == z && i.mass_number == a);
      let element_name = match nist {
        Some(i) => i.element_name,
        None => match ISOTOPES.iter().find(|i| i.atomic_number == z) {
          Some(i) => i.element_name,
          None => continue,
        },
      };
      let atomic_mass = match (nist, row.mass_excess) {
        (Some(i), _) => i.atomic_mass,
        (None, Some(me)) => a as f64 + me / (U_TO_MEV * 1000.0),
        (None, None) => a as f64,
      };
      out.push(Isotope {
        atomic_number: z,
        element_name,
        mass_number: a,
        atomic_mass,
        abundance: nist.and_then(|i| i.abundance),
      });
    }
    for i in ISOTOPES {
      if !CHART.contains_key(&(i.atomic_number, i.mass_number)) {
        out.push(Isotope { ..*i });
      }
    }
    out.sort_by_key(|i| (i.atomic_number, i.mass_number));
    out
  });

/// WL's name for a NUBASE decay code, and the change (ΔZ, ΔA) it makes;
/// `None` for the change of a fission.
fn decay_mode(code: &str) -> Option<(&'static str, Option<(i128, i128)>)> {
  Some(match code {
    "A" => ("alpha emission", Some((-2, -4))),
    "B-" => ("electron emission", Some((1, 0))),
    "B+" => ("positron emission", Some((-1, 0))),
    "EC" | "e+" => ("electron capture", Some((-1, 0))),
    "2B-" => ("double beta decay", Some((2, 0))),
    "2B+" | "2EC" => ("double beta decay", Some((-2, 0))),
    "n" => ("neutron emission", Some((0, -1))),
    "2n" => ("two-neutron emission", Some((0, -2))),
    "3n" => ("three-neutron emission", Some((0, -3))),
    "p" => ("proton emission", Some((-1, -1))),
    "2p" => ("two-proton emission", Some((-2, -2))),
    "B-n" => ("electron + delayed neutron", Some((1, -1))),
    "B-2n" => ("electron + delayed 2 neutrons", Some((1, -2))),
    "B-3n" => ("electron + delayed 3 neutrons", Some((1, -3))),
    "B-4n" => ("electron + delayed 4 neutrons", Some((1, -4))),
    "B-d" => ("electron + delayed deuteron", Some((0, -2))),
    "B-t" => ("electron + delayed triton", Some((0, -3))),
    "B-A" => ("electron + delayed \u{3b1}", Some((-1, -4))),
    "B-nA" => ("electron + delayed neutron, \u{3b1}", Some((-1, -5))),
    "B-SF" => ("electron + delayed fission", None),
    "B+p" => ("positron + delayed proton", Some((-2, -1))),
    "B+2p" => ("positron + delayed 2 protons", Some((-3, -2))),
    "B+3p" => ("positron + delayed 3 protons", Some((-4, -3))),
    "B+A" => ("positron + delayed \u{3b1}", Some((-3, -4))),
    "B+pA" => ("positron + delayed proton, \u{3b1}", Some((-4, -5))),
    "B+SF" => ("positron + delayed fission", None),
    "SF" => ("spontaneous fission", None),
    _ => {
      // Cluster emission: the code names the cluster (`"14C"`, `"24Ne"`).
      let digits: String =
        code.chars().take_while(char::is_ascii_digit).collect();
      let symbol = &code[digits.len()..];
      let a: i128 = digits.parse().ok()?;
      let z = (1..=118).find(|&z| {
        crate::functions::element_data::element_symbol_and_name(z)
          .is_some_and(|(s, _)| s == symbol)
      })?;
      ("cluster emission", Some((-z, -a)))
    }
  })
}

/// Seconds in each NUBASE half-life unit, and the WL unit it is shown in
/// with its scale (`ky` is shown as thousands of years).
fn half_life_unit(unit: &str) -> Option<(&'static str, f64)> {
  Some(match unit {
    "ys" => ("Yoctoseconds", 1.0),
    "zs" => ("Zeptoseconds", 1.0),
    "as" => ("Attoseconds", 1.0),
    "fs" => ("Femtoseconds", 1.0),
    "ps" => ("Picoseconds", 1.0),
    "ns" => ("Nanoseconds", 1.0),
    "us" => ("Microseconds", 1.0),
    "ms" => ("Milliseconds", 1.0),
    "s" => ("Seconds", 1.0),
    "m" => ("Minutes", 1.0),
    "h" => ("Hours", 1.0),
    "d" => ("Days", 1.0),
    "y" => ("Years", 1.0),
    "ky" => ("Years", 1e3),
    "My" => ("Years", 1e6),
    "Gy" => ("Years", 1e9),
    "Ty" => ("Years", 1e12),
    "Py" => ("Years", 1e15),
    "Ey" => ("Years", 1e18),
    "Zy" => ("Years", 1e21),
    "Yy" => ("Years", 1e24),
    _ => return None,
  })
}

/// The chart properties: half-life, lifetime, decay modes and daughters.
fn chart_property(iso: &Isotope, property: &str) -> Option<Expr> {
  let row = CHART.get(&(iso.atomic_number, iso.mass_number))?;
  let quantity = crate::functions::element_data::make_quantity;
  let missing = |r: &str| call1("Missing", str_expr(r));
  let modes: Vec<(
    &str,
    Option<f64>,
    Option<(&'static str, Option<(i128, i128)>)>,
  )> = row
    .modes
    .iter()
    .filter(|(c, _)| *c != "IT")
    .map(|&(c, r)| (c, r, decay_mode(c)))
    .collect();
  Some(match property {
    "HalfLife" | "Lifetime" => match row.half_life {
      None => quantity(Expr::Identifier("Infinity".to_string()), "Seconds"),
      Some(Some((value, unit))) => match half_life_unit(unit) {
        Some((wl_unit, scale)) => {
          let v = value * scale;
          let v = if property == "Lifetime" {
            v / std::f64::consts::LN_2
          } else {
            v
          };
          quantity(Expr::Real(v), wl_unit)
        }
        None => missing("Unknown"),
      },
      Some(None) => missing("Unknown"),
    },
    "Stable" => Expr::Identifier(
      if row.half_life.is_none() {
        "True"
      } else {
        "False"
      }
      .to_string(),
    ),
    "DecayModes" if row.half_life.is_none() => missing("NotApplicable"),
    "DecayModes" => Expr::List(
      modes
        .iter()
        .map(|(c, _, m)| match m {
          Some((name, _)) => str_expr(name),
          None => str_expr(c),
        })
        .collect::<Vec<_>>()
        .into(),
    ),
    "BranchingRatios" => Expr::List(
      modes
        .iter()
        .map(|(_, r, _)| match r {
          Some(r) => quantity(Expr::Real(*r), "Percent"),
          None => missing("Unknown"),
        })
        .collect::<Vec<_>>()
        .into(),
    ),
    "DecayModeSymbols" => Expr::List(
      modes
        .iter()
        .map(|(c, _, m)| decay_mode_symbol(c, *m))
        .collect::<Vec<_>>()
        .into(),
    ),
    "DecayEnergies" => Expr::List(
      modes
        .iter()
        .map(|(c, _, m)| match decay_q_value_kev(iso, c, *m) {
          Some(q) => quantity(Expr::Real(q), "Kiloelectronvolts"),
          None => missing("NotAvailable"),
        })
        .collect::<Vec<_>>()
        .into(),
    ),
    "DaughterNuclides" => Expr::List(
      modes
        .iter()
        .map(|(_, _, m)| match m {
          Some((_, Some((dz, da)))) => {
            let (z, a) = (iso.atomic_number + dz, iso.mass_number + da);
            match ALL_ISOTOPES
              .iter()
              .find(|i| i.atomic_number == z && i.mass_number == a)
            {
              Some(d) => isotope_entity(d),
              None => missing("NotAvailable"),
            }
          }
          _ => missing("Variable"),
        })
        .collect::<Vec<_>>()
        .into(),
    ),
    _ => return None,
  })
}

/// The short symbol of a NUBASE decay code as wolframscript typesets it:
/// `α`, `SF`, `ϵ` for an electron capture, `Superscript["β", "-"]`,
/// `Row[{2, Superscript["β", "-"]}]`, a delayed emission as
/// `Row[{Superscript["β", "-"], "n"}]`, and a cluster as
/// `Row[{Superscript["", "14"], "C"}]`.
fn decay_mode_symbol(
  code: &str,
  mode: Option<(&'static str, Option<(i128, i128)>)>,
) -> Expr {
  let row = |parts: Vec<Expr>| call("Row", vec![Expr::List(parts.into())]);
  let superscript = |base: &str, sign: &str| {
    call("Superscript", vec![str_expr(base), str_expr(sign)])
  };
  let cluster = |code: &str| {
    let digits: String =
      code.chars().take_while(char::is_ascii_digit).collect();
    let symbol = &code[digits.len()..];
    row(vec![superscript("", &digits), str_expr(symbol)])
  };
  if matches!(mode, Some(("cluster emission", _))) {
    return cluster(code);
  }
  if let Some((first, second)) = code.split_once('+')
    && code.starts_with(|c: char| c.is_ascii_digit())
    && !second.is_empty()
  {
    return row(vec![cluster(first), str_expr(" +"), cluster(second)]);
  }
  let greek = |s: &str| s.replace('A', "\u{3b1}");
  let (code, twice) = match code.strip_prefix('2') {
    Some(rest) if rest.starts_with(['B', 'E']) => (rest, true),
    _ => (code, false),
  };
  let (particle, emitted) = match code {
    "EC" => (str_expr("\u{3f5}"), ""),
    "e+" => (superscript("\u{3b2}", "+"), ""),
    _ => match code
      .strip_prefix("B-")
      .map(|rest| ("-", rest))
      .or_else(|| code.strip_prefix("B+").map(|rest| ("+", rest)))
    {
      Some((sign, rest)) => (superscript("\u{3b2}", sign), rest),
      None => return str_expr(&greek(code)),
    },
  };
  let mut parts = Vec::new();
  if twice {
    parts.push(Expr::Integer(2));
  }
  parts.push(particle);
  if !emitted.is_empty() {
    parts.push(str_expr(&greek(emitted)));
  }
  if parts.len() == 1 {
    parts.pop().unwrap()
  } else {
    row(parts)
  }
}

/// Atomic mass (in u) of the bundled isotope `(z, a)`.
fn isotope_mass(z: i128, a: i128) -> Option<f64> {
  ALL_ISOTOPES
    .iter()
    .find(|i| i.atomic_number == z && i.mass_number == a)
    .map(|i| i.atomic_mass)
}

/// Electron mass in u (CODATA 2018).
const ELECTRON_MASS_U: f64 = 5.485_799_090_65e-4;

/// The energy a decay releases (its Q-value) in keV, from the atomic masses
/// of parent, daughter and emitted particles:
/// `Q = (M(parent) − M(daughter) − Σ M(emitted))·c²`, with the two extra
/// electron masses a positron emission leaves behind. Fissions and the
/// β-delayed multi-step modes have no single Q-value and give `None`.
fn decay_q_value_kev(
  iso: &Isotope,
  code: &str,
  mode: Option<(&'static str, Option<(i128, i128)>)>,
) -> Option<f64> {
  let (_, Some((dz, da))) = mode? else {
    return None;
  };
  let daughter = isotope_mass(iso.atomic_number + dz, iso.mass_number + da)?;
  let emitted = match code {
    "B-" | "EC" | "2B-" | "2EC" => 0.0,
    "B+" | "e+" => 2.0 * ELECTRON_MASS_U,
    "2B+" => 4.0 * ELECTRON_MASS_U,
    "n" | "2n" | "3n" => -da as f64 * NEUTRON_MASS_U,
    "p" | "2p" => -dz as f64 * isotope_mass(1, 1)?,
    "A" => isotope_mass(2, 4)?,
    _ if code.starts_with('B') => return None,
    // A cluster emission: the cluster is the (ΔZ, ΔA) the decay removes.
    _ => isotope_mass(-dz, -da)?,
  };
  // Rounded to the eV: the masses themselves are only known to a few eV, and
  // the subtraction would otherwise show its binary noise.
  let kev = (iso.atomic_mass - daughter - emitted) * U_TO_MEV * 1000.0;
  Some((kev * 1000.0).round() / 1000.0)
}

/// Canonical isotope name Woxi's entity uses: the parent element's standard
/// name followed by the mass number, e.g. `"Carbon12"`.
fn canonical_name(iso: &Isotope) -> String {
  format!("{}{}", iso.element_name, iso.mass_number)
}

/// `EntityProperty["Isotope", name]` — how Wolfram names an isotope
/// property in `IsotopeData["Properties"]`.
fn isotope_entity_property(property: &str) -> Expr {
  call(
    "EntityProperty",
    vec![str_expr("Isotope"), str_expr(property)],
  )
}

fn isotope_entity(iso: &'static Isotope) -> Expr {
  call(
    "Entity",
    vec![str_expr("Isotope"), Expr::String(canonical_name(iso))],
  )
}

/// Resolves an isotope name: the canonical `"Uranium235"`, or the
/// element's symbol followed by the mass number, `"U235"`.
fn find_isotope_by_name(name: &str) -> Option<&'static Isotope> {
  if let Some(iso) = ALL_ISOTOPES.iter().find(|iso| canonical_name(iso) == name)
  {
    return Some(iso);
  }
  let digits = name.find(|c: char| c.is_ascii_digit())?;
  let (symbol, mass) = name.split_at(digits);
  if !mass.bytes().all(|b| b.is_ascii_digit()) || mass.starts_with('0') {
    return None;
  }
  let mass_number: i128 = mass.parse().ok()?;
  let atomic_number =
    crate::functions::element_data::atomic_number_of_abbreviation(symbol)?;
  ALL_ISOTOPES.iter().find(|iso| {
    iso.atomic_number == atomic_number && iso.mass_number == mass_number
  })
}

/// Resolves an isotope specifier: `Entity["Isotope", name]`, a bare
/// canonical name string, or `{atomicNumber, massNumber}`.
///
/// The pair form is numeric only, as in wolframscript: `IsotopeData[{6, 12}]`
/// is carbon-12, while `IsotopeData[{"Carbon", 12}]` is not a known entity
/// and stays unevaluated.
fn find_isotope(identifier: &Expr) -> Option<&'static Isotope> {
  match identifier {
    Expr::FunctionCall { name, args }
      if name == "Entity" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::String(kind), Expr::String(iso_name)) if kind == "Isotope" => {
          find_isotope_by_name(iso_name)
        }
        _ => None,
      }
    }
    Expr::String(s) => find_isotope_by_name(s),
    Expr::List(items) if items.len() == 2 => {
      let (Expr::Integer(atomic_number), Expr::Integer(mass_number)) =
        (&items[0], &items[1])
      else {
        return None;
      };
      ALL_ISOTOPES.iter().find(|iso| {
        iso.atomic_number == *atomic_number && iso.mass_number == *mass_number
      })
    }
    _ => None,
  }
}

fn isotopes_for_element(atomic_number: i128) -> Vec<&'static Isotope> {
  let mut isos: Vec<&'static Isotope> = ALL_ISOTOPES
    .iter()
    .filter(|iso| iso.atomic_number == atomic_number)
    .collect();
  isos.sort_by_key(|iso| iso.mass_number);
  isos
}

/// Nuclear binding energy **per nucleon** in MeV — what wolframscript's
/// `"BindingEnergy"` property reports (carbon-12: 7.68 MeV, not the 92.16 MeV
/// total). The total comes from the mass-excess formula
/// `BE = (Z·m(¹H) + N·m(n) − M(A,Z))·c²` and is divided by the mass number.
/// Electron binding-energy differences between the `Z` free ¹H atoms and the
/// neutral isotope are of order eV and are dropped at this MeV-scale
/// precision.
fn binding_energy_mev(iso: &Isotope) -> f64 {
  total_binding_energy_mev(iso) / iso.mass_number as f64
}

/// Total nuclear binding energy in MeV (all `A` nucleons together).
fn total_binding_energy_mev(iso: &Isotope) -> f64 {
  let hydrogen1_mass = ISOTOPES
    .iter()
    .find(|h| h.atomic_number == 1 && h.mass_number == 1)
    .map(|h| h.atomic_mass)
    .expect("hydrogen-1 is always in the bundled isotope table");
  let z = iso.atomic_number as f64;
  let n = (iso.mass_number - iso.atomic_number) as f64;
  (z * hydrogen1_mass + n * NEUTRON_MASS_U - iso.atomic_mass) * U_TO_MEV
}

// Alphabetical list of property names IsotopeData can be queried with.
static SUPPORTED_PROPERTIES: &[&str] = &[
  "AtomicMass",
  "AtomicNumber",
  "BindingEnergy",
  "BranchingRatios",
  "DaughterNuclides",
  "DecayEnergies",
  "DecayModeSymbols",
  "DecayModes",
  "FullSymbol",
  "HalfLife",
  "IsotopeAbundance",
  "Lifetime",
  "MassNumber",
  "Name",
  "NeutronNumber",
  "Stable",
  "StandardName",
  "Symbol",
];

/// A NIST isotopic composition (a fraction of 1) as a percentage, without
/// the binary noise a bare `×100` leaves behind (`0.9893 × 100` is
/// `98.92999999999999` in binary floating point, where the table's own
/// precision only justifies `98.93`). Rounds to 12 significant digits, two
/// more than the widest composition NIST tabulates.
fn percent_of_fraction(fraction: f64) -> f64 {
  let scaled = fraction * 100.0;
  if scaled == 0.0 || !scaled.is_finite() {
    return scaled;
  }
  let magnitude = scaled.abs().log10().floor();
  let factor = 10f64.powf(11.0 - magnitude);
  (scaled * factor).round() / factor
}

fn get_isotope_property(iso: &Isotope, property: &str) -> Expr {
  match property {
    "MassNumber" => Expr::Integer(iso.mass_number),
    "AtomicNumber" => Expr::Integer(iso.atomic_number),
    "NeutronNumber" => Expr::Integer(iso.mass_number - iso.atomic_number),
    "AtomicMass" => crate::functions::element_data::make_quantity(
      Expr::Real(iso.atomic_mass),
      "AtomicMassUnit",
    ),
    // wolframscript reports the natural abundance as a percentage, and as an
    // exact `0 Percent` — not a `Missing` — for an isotope that does not
    // occur naturally.
    "IsotopeAbundance" => match iso.abundance {
      Some(a) => crate::functions::element_data::make_quantity(
        Expr::Real(percent_of_fraction(a)),
        "Percent",
      ),
      None => crate::functions::element_data::make_quantity(
        Expr::Integer(0),
        "Percent",
      ),
    },
    "BindingEnergy" => crate::functions::element_data::make_quantity(
      Expr::Real(binding_energy_mev(iso)),
      "Megaelectronvolts",
    ),
    "StandardName" => Expr::String(canonical_name(iso)),
    // `Row[{Superscript["", 209], "Th"}]`, the mass number as a prescript.
    "Symbol" => match crate::functions::element_data::element_symbol_and_name(
      iso.atomic_number,
    ) {
      Some((sym, _)) => call(
        "Row",
        vec![Expr::List(
          vec![
            call(
              "Superscript",
              vec![str_expr(""), Expr::Integer(iso.mass_number)],
            ),
            str_expr(sym),
          ]
          .into(),
        )],
      ),
      None => missing_not_available(),
    },
    // A two-row grid: the mass number above and the atomic number below on
    // the left, the element symbol spanning both rows.
    "FullSymbol" => {
      match crate::functions::element_data::element_symbol_and_name(
        iso.atomic_number,
      ) {
        Some((sym, _)) => full_symbol_grid(iso, sym),
        None => missing_not_available(),
      }
    }
    "Name" => Expr::String(isotope_common_name(iso)),
    _ => chart_property(iso, property).unwrap_or_else(missing_not_available),
  }
}

/// The isotope's common English name: the lowercase element name followed
/// by the mass number (`"carbon-12"`), except for the hydrogen isotopes,
/// which have names of their own (`"protium"`, `"deuterium"`,
/// `"tritium"`).
fn isotope_common_name(iso: &Isotope) -> String {
  match (iso.atomic_number, iso.mass_number) {
    (1, 1) => "protium".to_string(),
    (1, 2) => "deuterium".to_string(),
    (1, 3) => "tritium".to_string(),
    _ => format!("{}-{}", iso.element_name.to_lowercase(), iso.mass_number),
  }
}

/// `Grid[{{Style[A, Smaller, …], sym}, {Style[Z, Smaller, …],
/// SpanFromAbove}}, Alignment -> …, Spacings -> {0, 0}]`.
fn full_symbol_grid(iso: &Isotope, sym: &str) -> Expr {
  let ident = |s: &str| Expr::Identifier(s.to_string());
  let list = |items: Vec<Expr>| Expr::List(items.into());
  let smaller = |n: i128| {
    call(
      "Style",
      vec![
        Expr::Integer(n),
        ident("Smaller"),
        crate::helpers::rule_expr(
          ident("LightDarkAutoColorRules"),
          Expr::Association(vec![(str_expr("MarkedColors"), ident("True"))]),
        ),
      ],
    )
  };
  let rows = list(vec![
    list(vec![smaller(iso.mass_number), str_expr(sym)]),
    list(vec![smaller(iso.atomic_number), ident("SpanFromAbove")]),
  ]);
  let alignment = list(vec![
    list(vec![ident("Right"), ident("Center")]),
    list(vec![ident("Center")]),
  ]);
  call(
    "Grid",
    vec![
      rows,
      crate::helpers::rule_expr(ident("Alignment"), alignment),
      crate::helpers::rule_expr(
        ident("Spacings"),
        list(vec![Expr::Integer(0), Expr::Integer(0)]),
      ),
    ],
  )
}

/// All bundled isotopes as `Entity["Isotope", name]`, sorted by (atomic
/// number, mass number) — the "All" / no-argument answer.
fn all_isotope_entities() -> Vec<Expr> {
  let mut isos: Vec<&'static Isotope> = ALL_ISOTOPES.iter().collect();
  isos.sort_by_key(|iso| (iso.atomic_number, iso.mass_number));
  isos.into_iter().map(isotope_entity).collect()
}

/// `IsotopeData::notent`, the message wolframscript prints before echoing
/// back an unrecognized isotope specifier. Strings are reported bare
/// (`Carbon24`), everything else in its printed form (`{Carbon, 12}`).
fn notent(spec: &Expr) {
  crate::emit_message(&format!(
    "IsotopeData::notent: {} is not a known entity, class or tag for \
     IsotopeData. Use IsotopeData[] for a list of entities.",
    match spec {
      Expr::String(s) => s.clone(),
      other => crate::syntax::expr_to_output(other),
    }
  ));
}

pub fn isotope_data_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  match args.len() {
    0 => Ok(Expr::List(all_isotope_entities().into())),
    1 => match &args[0] {
      // Wolfram answers a property query with `EntityProperty["Isotope", …]`
      // objects rather than bare names. It lists every property of its own
      // curated chart; Woxi lists the ones it answers.
      Expr::String(s) if s == "Properties" => {
        let props: Vec<Expr> = SUPPORTED_PROPERTIES
          .iter()
          .map(|p| isotope_entity_property(p))
          .collect();
        Ok(Expr::List(props.into()))
      }
      Expr::Identifier(s) if s == "All" => {
        Ok(Expr::List(all_isotope_entities().into()))
      }
      identifier => match resolve_element(identifier) {
        Some((atomic_number, _)) => {
          let entities: Vec<Expr> = isotopes_for_element(atomic_number)
            .into_iter()
            .map(isotope_entity)
            .collect();
          Ok(Expr::List(entities.into()))
        }
        None => {
          if let Some(iso) = find_isotope(identifier) {
            Ok(isotope_entity(iso))
          } else {
            notent(identifier);
            Ok(unevaluated("IsotopeData", args))
          }
        }
      },
    },
    2 => {
      // `IsotopeData[All, "Preload"]` is a caching hint with no return
      // value in a script context.
      if matches!(&args[0], Expr::Identifier(s) if s == "All")
        && matches!(&args[1], Expr::String(p) if p == "Preload")
      {
        return Ok(null_expr());
      }
      let Expr::String(property) = &args[1] else {
        return Ok(unevaluated("IsotopeData", args));
      };
      if let Some(iso) = find_isotope(&args[0]) {
        return Ok(get_isotope_property(iso, property));
      }
      // `IsotopeData[All, property]` maps the property over every isotope,
      // in the same order `IsotopeData[All]` lists them.
      if matches!(&args[0], Expr::Identifier(s) if s == "All") {
        let mut isos: Vec<&'static Isotope> = ALL_ISOTOPES.iter().collect();
        isos.sort_by_key(|iso| (iso.atomic_number, iso.mass_number));
        let values: Vec<Expr> = isos
          .into_iter()
          .map(|iso| get_isotope_property(iso, property))
          .collect();
        return Ok(Expr::List(values.into()));
      }
      // An element (`IsotopeData[6, "MassNumber"]`) is a *class* of
      // isotopes: the property is mapped over its isotopes.
      if let Some((atomic_number, _)) = resolve_element(&args[0]) {
        let values: Vec<Expr> = isotopes_for_element(atomic_number)
          .into_iter()
          .map(|iso| get_isotope_property(iso, property))
          .collect();
        return Ok(Expr::List(values.into()));
      }
      notent(&args[0]);
      Ok(unevaluated("IsotopeData", args))
    }
    _ => Ok(unevaluated("IsotopeData", args)),
  }
}

/// The bundled isotopes of one element as `Entity["Isotope", name]`,
/// sorted by mass number — used by `ElementData[…, "StableIsotopes"]`,
/// which shares the same NIST-sourced table.
///
/// "Stable" here means NIST reports a measured natural abundance for the
/// isotope, which is a coarser cut than true nuclear stability: long-lived
/// primordial radionuclides that still occur naturally (e.g. potassium-40,
/// thorium-232) are included, matching how these elements are
/// conventionally described in chemistry references.
pub(crate) fn stable_isotope_entities(atomic_number: i128) -> Vec<Expr> {
  isotopes_for_element(atomic_number)
    .into_iter()
    .filter(|iso| iso.abundance.is_some())
    .map(isotope_entity)
    .collect()
}
