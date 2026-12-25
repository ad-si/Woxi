//! The data tables and fonts the Woxi interpreter embeds, as byte and
//! string slices. They live in a crate of their own to keep the `woxi`
//! crate under the crates.io upload size limit; the files and how each is
//! generated are listed in the README.

/// Embeds `resources/<file>` as a byte slice.
macro_rules! resource {
  ($(#[$doc:meta])* $name:ident, $file:literal) => {
    $(#[$doc])*
    pub static $name: &[u8] = include_bytes!(concat!("../resources/", $file));
  };
}

// ─── Fonts ──────────────────────────────────────────────────────────────

resource!(
  /// Atkinson Hyperlegible Mono, regular weight.
  ATKINSON_MONO_REGULAR_TTF,
  "AtkinsonHyperlegibleMono-Regular.ttf"
);
resource!(
  /// Atkinson Hyperlegible Mono, bold weight.
  ATKINSON_MONO_BOLD_TTF,
  "AtkinsonHyperlegibleMono-Bold.ttf"
);
resource!(
  /// Atkinson Hyperlegible Mono, variable weight.
  ATKINSON_MONO_VARIABLE_TTF,
  "AtkinsonHyperlegibleMono-VariableFont_wght.ttf"
);
resource!(
  /// Atkinson Hyperlegible Next, bold weight.
  ATKINSON_NEXT_BOLD_TTF,
  "AtkinsonHyperlegibleNext-Bold.ttf"
);
resource!(
  /// Atkinson Hyperlegible Next, italic.
  ATKINSON_NEXT_ITALIC_TTF,
  "AtkinsonHyperlegibleNext-Italic.ttf"
);
resource!(
  /// Atkinson Hyperlegible Next, bold italic.
  ATKINSON_NEXT_BOLD_ITALIC_TTF,
  "AtkinsonHyperlegibleNext-BoldItalic.ttf"
);
resource!(
  /// Atkinson Hyperlegible Next, variable weight.
  ATKINSON_NEXT_VARIABLE_TTF,
  "AtkinsonHyperlegibleNext-VariableFont_wght.ttf"
);
resource!(
  /// The Leland music font (SIL OFL 1.1, see `resources/leland/`).
  LELAND_OTF,
  "leland/Leland.otf"
);

// ─── Data tables ────────────────────────────────────────────────────────

resource!(
  /// `ChemicalData` compounds (PubChem), gzipped TSV.
  CHEMICAL_DATA_TSV_GZ,
  "chemical_data.tsv.gz"
);
resource!(
  /// `CityData` world cities (GeoNames cities500), gzipped TSV.
  CITIES_TSV_GZ,
  "cities.tsv.gz"
);
resource!(
  /// `CountryData` yearly statistics (World Bank), gzipped TSV.
  COUNTRY_DATA_TSV_GZ,
  "country_data.tsv.gz"
);
resource!(
  /// `CountryData` latest indicator values (World Bank), gzipped TSV.
  COUNTRY_INDICATORS_TSV_GZ,
  "country_indicators.tsv.gz"
);
resource!(
  /// `CountryData` flag images, gzipped TSV.
  COUNTRY_FLAGS_TSV_GZ,
  "country_flags.tsv.gz"
);
resource!(
  /// `CountryData` flag descriptions (CIA World Factbook), gzipped TSV.
  COUNTRY_FLAG_DESCRIPTIONS_TSV_GZ,
  "country_flag_descriptions.tsv.gz"
);
resource!(
  /// The word list behind `DictionaryLookup` and `DictionaryWordQ`,
  /// gzipped.
  DICTIONARY_WORDS_TXT_GZ,
  "dictionary_words.txt.gz"
);
resource!(
  /// `ExampleData` metadata captured from wolframscript, gzipped TSV.
  EXAMPLE_DATA_META_TSV_GZ,
  "example_data_meta.tsv.gz"
);
resource!(
  /// The country and subdivision gazetteer behind geographic entities,
  /// gzipped TSV.
  GAZETTEER_TSV_GZ,
  "gazetteer.tsv.gz"
);
resource!(
  /// `IsotopeData` nuclides (AME2020 / NUBASE2020), gzipped TSV.
  ISOTOPE_DATA_TSV_GZ,
  "isotope_data.tsv.gz"
);
resource!(
  /// Natural Earth 1:110m country outlines.
  NE_110M_COUNTRIES_BIN,
  "ne_110m_countries.bin"
);
resource!(
  /// `ExampleData` network graphs, gzipped.
  NETWORK_GRAPHS_TXT_GZ,
  "network_graphs.txt.gz"
);
resource!(
  /// `ProteinData` proteins (UniProtKB, Gene Ontology, HGNC), gzipped
  /// TSV.
  PROTEIN_DATA_TSV_GZ,
  "protein_data.tsv.gz"
);

resource!(
  /// `AstronomicalData` stars (Hipparcos, Yale BSC5, IAU-CSN), gzipped
  /// TSV.
  STAR_DATA_TSV_GZ,
  "star_data.tsv.gz"
);

resource!(
  /// `AstronomicalData` planets, dwarf planets and moons (JPL Solar System
  /// Dynamics, NASA), gzipped TSV with the pictures as base64 JPEG.
  SOLAR_SYSTEM_TSV_GZ,
  "solar_system.tsv.gz"
);

/// The indexed color schemes behind `ColorData[n]`, as TSV.
pub static INDEXED_COLOR_SCHEMES_TSV: &str =
  include_str!("../resources/indexed_color_schemes.tsv");

/// The `CityData` identities and coordinates, as JSON.
pub static CITY_DATA_JSON: &str = include_str!("../resources/city_data.json");
