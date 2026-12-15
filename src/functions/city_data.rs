//! Bundled city identities and properties backing CityData.
//!
//! Identity matches, labels and coordinates were verified against Wolfram
//! Engine 15.0.0. Population estimates retain the existing rounded table.
//! Property data covers the primary city of each name; secondary identity
//! matches do not borrow that primary city's coordinates or population.

use super::*;
use crate::functions::element_data::make_quantity;

#[derive(serde::Deserialize)]
struct City {
  name: String,
  label: String,
  entities: Vec<[String; 3]>,
  coordinates: [f64; 2],
  population: i64,
}

/// The verified cities of `city_data.json` first, then every other city of
/// at least 100 000 people (U.S. towns of at least 500) from GeoNames
/// (`crates/woxi-data/resources/cities.tsv.gz`, see `scripts/gen_city_data.py`).
static CITIES: std::sync::LazyLock<Vec<City>> =
  std::sync::LazyLock::new(|| {
    let mut cities: Vec<City> = serde_json::from_str(woxi_data::CITY_DATA_JSON)
      .expect("bundled city data is valid");
    use flate2::read::GzDecoder;
    use std::io::Read;
    let compressed = woxi_data::CITIES_TSV_GZ;
    let mut text = String::new();
    GzDecoder::new(compressed)
      .read_to_string(&mut text)
      .expect("cities.tsv.gz is valid gzip");
    // A verified city keeps its own (Wolfram-checked) identity.
    let verified: std::collections::HashSet<(String, String)> = cities
      .iter()
      .filter_map(|c| c.entities.first())
      .map(|e| (normalize(&e[0]), normalize(&e[2])))
      .collect();
    for line in text.lines().filter(|l| !l.starts_with('#')) {
      let f: Vec<&str> = line.split('\t').collect();
      if f.len() < 7 {
        continue;
      }
      let id = [f[0].to_string(), f[1].to_string(), f[2].to_string()];
      if verified.contains(&(normalize(&id[0]), normalize(&id[2]))) {
        continue;
      }
      let (Ok(lat), Ok(lon), Ok(population)) =
        (f[4].parse(), f[5].parse(), f[6].parse())
      else {
        continue;
      };
      cities.push(City {
        name: f[0].to_string(),
        label: if f[3].is_empty() { f[0] } else { f[3] }.to_string(),
        entities: vec![id],
        coordinates: [lat, lon],
        population,
      });
    }
    cities
  });

/// `CityData[{All, country}]`: the country's cities, largest first.
fn cities_of_country(country: &str) -> Vec<Expr> {
  let key = normalize(country);
  let mut found: Vec<(&City, &[String; 3])> = CITIES
    .iter()
    .filter_map(|c| {
      let id = c.entities.first()?;
      (normalize(&id[2]) == key).then_some((c, id))
    })
    .collect();
  found.sort_by_key(|(c, _)| std::cmp::Reverse(c.population));
  found.into_iter().map(|(_, id)| entity(id)).collect()
}

/// `CityData[{All, region, country}]`: the region's cities, largest first.
fn cities_of_region(region: &str, country: &str) -> Vec<Expr> {
  let (region, country) = (normalize(region), normalize(country));
  let mut found: Vec<(&City, &[String; 3])> = CITIES
    .iter()
    .filter_map(|c| {
      let id = c.entities.first()?;
      (normalize(&id[1]) == region && normalize(&id[2]) == country)
        .then_some((c, id))
    })
    .collect();
  found.sort_by_key(|(c, _)| std::cmp::Reverse(c.population));
  found.into_iter().map(|(_, id)| entity(id)).collect()
}

/// `CountryData[country, "Regions"]`: the administrative divisions the
/// bundled cities lie in, as `Entity["AdministrativeDivision", {r, c}]`,
/// in alphabetical order. `country` is the WL entity name.
pub fn country_regions(country: &str) -> Vec<Expr> {
  let key = normalize(country);
  let regions: std::collections::BTreeSet<&str> = CITIES
    .iter()
    .filter_map(|c| c.entities.first())
    .filter(|id| normalize(&id[2]) == key)
    .map(|id| id[1].as_str())
    .collect();
  regions
    .into_iter()
    .map(|r| {
      call(
        "Entity",
        vec![
          str_expr("AdministrativeDivision"),
          Expr::List(vec![str_expr(r), str_expr(country)].into()),
        ],
      )
    })
    .collect()
}

/// The display name of a region id (`"NewHampshire"` → `"New Hampshire"`):
/// the gazetteer's name of the subdivision of the country (given by display
/// name) whose spelling matches,
/// else the id with a space before each inner capital.
fn region_display_name(region: &str, country: &str) -> String {
  crate::functions::geographics::subdivision_names(country)
    .into_iter()
    .find(|n| normalize(n) == normalize(region))
    .map_or_else(
      || {
        let mut out = String::new();
        for (i, ch) in region.chars().enumerate() {
          if i > 0 && ch.is_uppercase() {
            out.push(' ');
          }
          out.push(ch);
        }
        out
      },
      str::to_string,
    )
}

fn normalize(s: &str) -> String {
  s.chars()
    .filter(|c| c.is_alphanumeric())
    .flat_map(char::to_lowercase)
    .collect()
}

/// A name, a {name,country}/{name,region,country} query, or a city entity.
fn city_spec(spec: &Expr) -> Option<Vec<String>> {
  match spec {
    Expr::String(s) => Some(vec![s.clone()]),
    Expr::List(items) if (2..=3).contains(&items.len()) => items
      .iter()
      .map(|e| match e {
        Expr::String(s) => Some(s.clone()),
        _ => None,
      })
      .collect(),
    Expr::FunctionCall { name, args }
      if name == "Entity"
        && args.len() == 2
        && matches!(&args[0], Expr::String(s) if s == "City") =>
    {
      city_spec(&args[1])
    }
    _ => None,
  }
}

fn matches(spec: &Expr) -> Option<Vec<(&City, &[String; 3])>> {
  let parts = city_spec(spec)?;
  let mut found = Vec::new();
  for city in CITIES.iter() {
    let alias = normalize(&parts[0]) == normalize(&city.name)
      || normalize(&parts[0]) == normalize(&city.label);
    for id in &city.entities {
      let name = alias || normalize(&parts[0]) == normalize(&id[0]);
      let matched = match parts.as_slice() {
        [_] => name,
        [_, country] => name && normalize(country) == normalize(&id[2]),
        [_, region, country] => {
          name
            && normalize(region) == normalize(&id[1])
            && normalize(country) == normalize(&id[2])
        }
        _ => false,
      };
      if matched && !found.iter().any(|(_, existing)| *existing == id) {
        found.push((city, id));
      }
    }
  }
  Some(found)
}

/// The `(latitude, longitude)` of the city a `{name, region, country}` city
/// name (or a `{name, country}`/`name` query) stands for. A region spelled
/// differently from the bundled data (`"DistritoFederal"` vs.
/// `"FederalDistrict"`) still finds the city by its name and country.
pub fn city_coordinates(name: &Expr) -> Option<(f64, f64)> {
  let primary = |spec: &Expr| {
    matches(spec)?
      .into_iter()
      .find(|(city, id)| city.entities.first() == Some(*id))
      .map(|(city, _)| (city.coordinates[0], city.coordinates[1]))
  };
  primary(name).or_else(|| match name {
    Expr::List(parts) if parts.len() == 3 => {
      primary(&Expr::List(vec![parts[0].clone(), parts[2].clone()].into()))
    }
    _ => None,
  })
}

fn entity(id: &[String; 3]) -> Expr {
  call(
    "Entity",
    vec![
      str_expr("City"),
      Expr::List(id.iter().map(|s| str_expr(s)).collect()),
    ],
  )
}

fn missing() -> Expr {
  call("Missing", vec![str_expr("NotAvailable")])
}

fn property(city: &City, id: &[String; 3], prop: &str) -> Expr {
  if prop == "Country" {
    return call("Entity", vec![str_expr("Country"), str_expr(&id[2])]);
  }
  if prop == "FullName" {
    // Names alone, so every identity of the city has one.
    let name = if normalize(&city.label) == normalize(&id[0]) {
      city.label.clone()
    } else {
      region_display_name(&id[0], "")
    };
    let country = crate::functions::country_data::record_display_name(&id[2])
      .map_or_else(|| region_display_name(&id[2], ""), str::to_string);
    let region = region_display_name(&id[1], &country);
    return str_expr(&format!("{name}, {region}, {country}"));
  }
  if city.entities.first() != Some(id) {
    return missing();
  }
  let [lat, lon] = city.coordinates;
  match prop {
    "Coordinates" => Expr::List(vec![Expr::Real(lat), Expr::Real(lon)].into()),
    "Latitude" => make_quantity(Expr::Real(lat), "AngularDegrees"),
    "Longitude" => make_quantity(Expr::Real(lon), "AngularDegrees"),
    "Population" => {
      make_quantity(Expr::Integer(i128::from(city.population)), "People")
    }
    "Name" => str_expr(&city.label),
    "Region" => str_expr(&id[1]),
    _ => call("Missing", vec![str_expr("NotAvailable"), str_expr(prop)]),
  }
}

pub fn city_data_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unchanged = || Ok(call("CityData", args.to_vec()));
  if let [Expr::List(spec)] = args
    && let [Expr::Identifier(all), country] = spec.as_slice()
    && all == "All"
  {
    let name = match country {
      Expr::String(s) => s.clone(),
      Expr::FunctionCall { name, args: ea }
        if name == "Entity" && ea.len() == 2 =>
      {
        match &ea[1] {
          Expr::String(s) => s.clone(),
          _ => return unchanged(),
        }
      }
      _ => return unchanged(),
    };
    let name = crate::functions::country_data::wl_entity_name(&name)
      .map_or(name, str::to_string);
    return Ok(Expr::List(cities_of_country(&name).into()));
  }
  // `CityData[{All, region, country}]`, the region given by name or as an
  // `Entity["AdministrativeDivision", {region, country}]`.
  if let [Expr::List(spec)] = args
    && let [Expr::Identifier(all), region, Expr::String(country)] =
      spec.as_slice()
    && all == "All"
  {
    let region = match region {
      Expr::String(s) => s.clone(),
      Expr::FunctionCall { name, args: ea }
        if name == "Entity"
          && ea.len() == 2
          && matches!(&ea[0], Expr::String(t) if t == "AdministrativeDivision") =>
      {
        match &ea[1] {
          Expr::List(parts) => match parts.first() {
            Some(Expr::String(s)) => s.clone(),
            _ => return unchanged(),
          },
          _ => return unchanged(),
        }
      }
      _ => return unchanged(),
    };
    let country = crate::functions::country_data::wl_entity_name(country)
      .map_or_else(|| country.clone(), str::to_string);
    return Ok(Expr::List(cities_of_region(&region, &country).into()));
  }
  match args {
    [spec] => {
      let Some(found) = matches(spec) else {
        return unchanged();
      };
      let mut cities: Vec<Expr> =
        found.iter().map(|(_, id)| entity(id)).collect();
      // String and two-part queries are name searches. A fully qualified
      // identity resolves directly when it names exactly one city.
      if cities.len() == 1
        && !matches!(spec, Expr::String(_))
        && !matches!(spec, Expr::List(items) if items.len() == 2)
      {
        Ok(cities.remove(0))
      } else {
        Ok(Expr::List(cities.into()))
      }
    }
    [spec, Expr::String(prop)] => match matches(spec) {
      Some(found) => Ok(
        found
          .first()
          .map_or_else(missing, |(c, id)| property(c, id, prop)),
      ),
      None => Ok(if prop == "Coordinates" {
        Expr::List(vec![missing(), missing()].into())
      } else {
        missing()
      }),
    },
    _ => unchanged(),
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn bundled_identities_and_coordinates_are_valid() {
    let mut aliases = std::collections::HashSet::new();
    assert!(!CITIES.is_empty());
    for city in CITIES.iter() {
      // Names repeat across countries; a full identity never does.
      assert!(aliases.insert(city.entities[0].join("|")), "{}", city.name);
      assert_ne!(
        city.entities.len(),
        0,
        "{} has no entity identifiers",
        city.name
      );
      assert!(
        city
          .entities
          .iter()
          .all(|id| id.iter().all(|s| !s.is_empty()))
      );
      assert!((-90.0..=90.0).contains(&city.coordinates[0]));
      assert!((-180.0..=180.0).contains(&city.coordinates[1]));
    }
  }
}
