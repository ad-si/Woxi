# woxi-data

The data tables and fonts that [Woxi](https://github.com/ad-si/Woxi), an
interpreter for the Wolfram Language, embeds into its binary. They are a
crate of their own so the `woxi` crate stays under the crates.io upload size
limit. Each file in `resources/` is exposed as a `pub static` byte or string
slice; see `src/lib.rs`.

The generators live in the Woxi repository (`scripts/`). Third-party data
keeps its own license:

| File | Source |
| --- | --- |
| `chemical_data.tsv.gz` | PubChem (NCBI/NLM), public domain |
| `cities.tsv.gz` | GeoNames cities500, CC BY 4.0 |
| `country_data.tsv.gz`, `country_indicators.tsv.gz` | World Bank World Development Indicators, CC BY 4.0 |
| `country_flags.tsv.gz` | Wikimedia Commons flag images, public domain |
| `country_flag_descriptions.tsv.gz` | CIA World Factbook, public domain |
| `isotope_data.tsv.gz` | AME2020 / NUBASE2020 via IAEA AMDC, CC BY 3.0 |
| `star_data.tsv.gz` | Hipparcos (ESA) via NASA HEASARC and Yale Bright Star Catalogue, public domain; IAU-CSN star names, CC BY 4.0 |
| `solar_system.tsv.gz` | JPL Solar System Dynamics, NASA NSSDC fact sheet and NASA image library, public domain |
| `ne_110m_countries.bin` | Natural Earth, public domain |
| `protein_data.tsv.gz` | UniProtKB and Gene Ontology (CC BY 4.0), HGNC (CC0) |
| `leland/Leland.otf` | Leland music font, SIL OFL 1.1 (`leland/LICENSE.txt`) |
| `AtkinsonHyperlegible*.ttf` | Atkinson Hyperlegible fonts, SIL OFL 1.1 |
