use super::*;

mod entity_store_tests {
  use super::*;

  #[test]
  fn entity_store_creates_normalized_form() {
    clear_state();
    assert_eq!(
      interpret(
        "EntityStore[{\"Pet\" -> <|\"Entities\" -> <|\"cat1\" -> <|\"Name\" -> \"Mittens\"|>|>, \"Properties\" -> <|\"Name\" -> <||>|>|>}]"
      )
      .unwrap(),
      "EntityStore[<|Types -> <|Pet -> <|Entities -> <|cat1 -> <|Name -> Mittens|>|>, Properties -> <|Name -> <||>|>|>|>|>]"
    );
  }

  #[test]
  fn entity_register_returns_type_list() {
    clear_state();
    assert_eq!(
      interpret(
        "store = EntityStore[{\"Pet\" -> <|\"Entities\" -> <||>, \"Properties\" -> <||>|>}]; EntityRegister[store]"
      )
      .unwrap(),
      "{Pet}"
    );
  }

  #[test]
  fn entity_register_multiple_types() {
    clear_state();
    assert_eq!(
      interpret(
        "store = EntityStore[{\"Dog\" -> <|\"Entities\" -> <||>, \"Properties\" -> <||>|>, \"Cat\" -> <|\"Entities\" -> <||>, \"Properties\" -> <||>|>}]; EntityRegister[store]"
      )
      .unwrap(),
      "{Cat, Dog}"
    );
  }

  #[test]
  fn entity_value_single_property() {
    clear_state();
    assert_eq!(
      interpret(
        "store = EntityStore[{\"Pet\" -> <|\"Entities\" -> <|\"cat1\" -> <|\"Name\" -> \"Mittens\", \"Age\" -> 3|>|>, \"Properties\" -> <|\"Name\" -> <||>, \"Age\" -> <||>|>|>}]; EntityRegister[store]; EntityValue[Entity[\"Pet\", \"cat1\"], \"Name\"]"
      )
      .unwrap(),
      "Mittens"
    );
  }

  #[test]
  fn entity_value_integer_property() {
    clear_state();
    assert_eq!(
      interpret(
        "store = EntityStore[{\"Pet\" -> <|\"Entities\" -> <|\"cat1\" -> <|\"Name\" -> \"Mittens\", \"Age\" -> 3|>|>, \"Properties\" -> <|\"Name\" -> <||>, \"Age\" -> <||>|>|>}]; EntityRegister[store]; EntityValue[Entity[\"Pet\", \"cat1\"], \"Age\"]"
      )
      .unwrap(),
      "3"
    );
  }

  #[test]
  fn entity_value_multiple_properties() {
    clear_state();
    assert_eq!(
      interpret(
        "store = EntityStore[{\"Pet\" -> <|\"Entities\" -> <|\"cat1\" -> <|\"Name\" -> \"Mittens\", \"Age\" -> 3|>|>, \"Properties\" -> <|\"Name\" -> <||>, \"Age\" -> <||>|>|>}]; EntityRegister[store]; EntityValue[Entity[\"Pet\", \"cat1\"], {\"Name\", \"Age\"}]"
      )
      .unwrap(),
      "{Mittens, 3}"
    );
  }

  #[test]
  fn entity_value_multiple_entities() {
    clear_state();
    assert_eq!(
      interpret(
        "store = EntityStore[{\"Pet\" -> <|\"Entities\" -> <|\"cat1\" -> <|\"Name\" -> \"Mittens\"|>, \"dog1\" -> <|\"Name\" -> \"Rex\"|>|>, \"Properties\" -> <|\"Name\" -> <||>|>|>}]; EntityRegister[store]; EntityValue[{Entity[\"Pet\", \"cat1\"], Entity[\"Pet\", \"dog1\"]}, \"Name\"]"
      )
      .unwrap(),
      "{Mittens, Rex}"
    );
  }

  #[test]
  fn entity_value_unknown_type() {
    clear_state();
    assert_eq!(
      interpret("EntityValue[Entity[\"Nonexistent\", \"x\"], \"Name\"]")
        .unwrap(),
      "Missing[UnknownType, Nonexistent]"
    );
  }

  #[test]
  fn entity_value_type_level_properties() {
    clear_state();
    assert_eq!(
      interpret(
        "store = EntityStore[{\"Pet\" -> <|\"Entities\" -> <|\"cat1\" -> <|\"Name\" -> \"Mittens\", \"Age\" -> 3|>|>, \"Properties\" -> <|\"Name\" -> <||>, \"Age\" -> <||>|>|>}]; EntityRegister[store]; EntityValue[\"Pet\", \"Properties\"]"
      )
      .unwrap(),
      "{EntityProperty[Pet, Age], EntityProperty[Pet, Name]}"
    );
  }

  #[test]
  fn entity_list_basic() {
    clear_state();
    assert_eq!(
      interpret(
        "store = EntityStore[{\"Pet\" -> <|\"Entities\" -> <|\"cat1\" -> <|\"Name\" -> \"Mittens\"|>, \"dog1\" -> <|\"Name\" -> \"Rex\"|>|>, \"Properties\" -> <|\"Name\" -> <||>|>|>}]; EntityRegister[store]; EntityList[\"Pet\"]"
      )
      .unwrap(),
      "{Entity[Pet, cat1], Entity[Pet, dog1]}"
    );
  }

  #[test]
  fn entity_list_unknown_type() {
    clear_state();
    assert_eq!(
      interpret("EntityList[\"Nonexistent\"]").unwrap(),
      "Missing[UnknownType, Nonexistent]"
    );
  }

  #[test]
  fn entity_properties_basic() {
    clear_state();
    assert_eq!(
      interpret(
        "store = EntityStore[{\"Pet\" -> <|\"Entities\" -> <|\"cat1\" -> <|\"Name\" -> \"Mittens\", \"Age\" -> 3|>|>, \"Properties\" -> <|\"Name\" -> <||>, \"Age\" -> <||>|>|>}]; EntityRegister[store]; EntityProperties[\"Pet\"]"
      )
      .unwrap(),
      "{EntityProperty[Pet, Age], EntityProperty[Pet, Name]}"
    );
  }

  #[test]
  fn entity_property_access_shorthand() {
    clear_state();
    assert_eq!(
      interpret(
        "store = EntityStore[{\"Pet\" -> <|\"Entities\" -> <|\"cat1\" -> <|\"Name\" -> \"Mittens\", \"Age\" -> 3|>|>, \"Properties\" -> <|\"Name\" -> <||>, \"Age\" -> <||>|>|>}]; EntityRegister[store]; Entity[\"Pet\", \"cat1\"][\"Name\"]"
      )
      .unwrap(),
      "Mittens"
    );
  }

  #[test]
  fn entity_stores_lists_registered() {
    clear_state();
    assert_eq!(
      interpret(
        "store = EntityStore[{\"Pet\" -> <|\"Entities\" -> <|\"cat1\" -> <|\"Name\" -> \"Mittens\"|>|>, \"Properties\" -> <|\"Name\" -> <||>|>|>}]; EntityRegister[store]; Length[EntityStores[]]"
      )
      .unwrap(),
      "1"
    );
  }

  #[test]
  fn entity_stores_empty_initially() {
    clear_state();
    assert_eq!(interpret("EntityStores[]").unwrap(), "{}");
  }

  #[test]
  fn entity_unregister_by_type() {
    clear_state();
    assert_eq!(
      interpret(
        "store = EntityStore[{\"Pet\" -> <|\"Entities\" -> <|\"cat1\" -> <|\"Name\" -> \"Mittens\"|>|>, \"Properties\" -> <|\"Name\" -> <||>|>|>}]; EntityRegister[store]; EntityUnregister[\"Pet\"]; EntityList[\"Pet\"]"
      )
      .unwrap(),
      "Missing[UnknownType, Pet]"
    );
  }

  #[test]
  fn entity_unregister_returns_null() {
    clear_state();
    assert_eq!(
      interpret(
        "store = EntityStore[{\"Pet\" -> <|\"Entities\" -> <||>, \"Properties\" -> <||>|>}]; EntityRegister[store]; EntityUnregister[\"Pet\"]"
      )
      .unwrap(),
      "\0"
    );
  }

  #[test]
  fn entity_multiple_types_in_store() {
    clear_state();
    assert_eq!(
      interpret(
        "store = EntityStore[{\"Dog\" -> <|\"Entities\" -> <|\"d1\" -> <|\"Name\" -> \"Rex\"|>|>, \"Properties\" -> <|\"Name\" -> <||>|>|>, \"Cat\" -> <|\"Entities\" -> <|\"c1\" -> <|\"Name\" -> \"Mittens\"|>|>, \"Properties\" -> <|\"Name\" -> <||>|>|>}]; EntityRegister[store]; {EntityValue[Entity[\"Dog\", \"d1\"], \"Name\"], EntityValue[Entity[\"Cat\", \"c1\"], \"Name\"]}"
      )
      .unwrap(),
      "{Rex, Mittens}"
    );
  }

  #[test]
  fn entity_value_entity_count() {
    clear_state();
    assert_eq!(
      interpret(
        "store = EntityStore[{\"Pet\" -> <|\"Entities\" -> <|\"cat1\" -> <|\"Name\" -> \"Mittens\"|>, \"dog1\" -> <|\"Name\" -> \"Rex\"|>|>, \"Properties\" -> <|\"Name\" -> <||>|>|>}]; EntityRegister[store]; EntityValue[\"Pet\", \"EntityCount\"]"
      )
      .unwrap(),
      "2"
    );
  }

  #[test]
  fn entity_value_entities_query() {
    clear_state();
    assert_eq!(
      interpret(
        "store = EntityStore[{\"Pet\" -> <|\"Entities\" -> <|\"cat1\" -> <|\"Name\" -> \"Mittens\"|>|>, \"Properties\" -> <|\"Name\" -> <||>|>|>}]; EntityRegister[store]; EntityValue[\"Pet\", \"Entities\"]"
      )
      .unwrap(),
      "{Entity[Pet, cat1]}"
    );
  }

  #[test]
  fn entity_output_form_no_quotes() {
    clear_state();
    assert_eq!(
      interpret("Entity[\"Pet\", \"cat1\"]").unwrap(),
      "Entity[Pet, cat1]"
    );
  }

  #[test]
  fn entity_property_access_unregistered() {
    clear_state();
    assert_eq!(
      interpret("Entity[\"Pet\", \"cat1\"][\"Name\"]").unwrap(),
      "Missing[UnknownType, Pet]"
    );
  }

  #[test]
  fn entity_store_single_rule() {
    clear_state();
    assert_eq!(
      interpret(
        "store = EntityStore[\"Pet\" -> <|\"Entities\" -> <|\"cat1\" -> <|\"Name\" -> \"Mittens\"|>|>|>]; EntityRegister[store]; Entity[\"Pet\", \"cat1\"][\"Name\"]"
      )
      .unwrap(),
      "Mittens"
    );
  }

  #[test]
  fn entity_store_callable() {
    clear_state();
    assert_eq!(
      interpret(
        "store = EntityStore[\"Pet\" -> <|\"Entities\" -> <|\"Sam\" -> <|\"Age\" -> 5|>|>|>]; store[Entity[\"Pet\", \"Sam\"], \"Age\"]"
      )
      .unwrap(),
      "5"
    );
  }

  #[test]
  fn entity_class_list() {
    clear_state();
    assert_eq!(
      interpret(
        "store = EntityStore[{\"Pet\" -> <|\"Entities\" -> <||>, \"EntityClasses\" -> <|\"Dogs\" -> <|\"Entities\" -> {\"Rex\"}|>, \"Cats\" -> <|\"Entities\" -> {\"Mittens\"}|>|>|>}]; EntityRegister[store]; EntityClassList[\"Pet\"]"
      )
      .unwrap(),
      "{EntityClass[Pet, Cats], EntityClass[Pet, Dogs]}"
    );
  }

  #[test]
  fn entity_list_by_class() {
    clear_state();
    assert_eq!(
      interpret(
        "store = EntityStore[{\"Pet\" -> <|\"Entities\" -> <|\"Rex\" -> <|\"Type\" -> \"Dog\"|>, \"Mittens\" -> <|\"Type\" -> \"Cat\"|>|>, \"EntityClasses\" -> <|\"Dogs\" -> <|\"Entities\" -> {\"Rex\"}|>|>|>}]; EntityRegister[store]; EntityList[EntityClass[\"Pet\", \"Dogs\"]]"
      )
      .unwrap(),
      "{Entity[Pet, Rex]}"
    );
  }

  #[test]
  fn entity_computed_property() {
    clear_state();
    assert_eq!(
      interpret(
        "store = EntityStore[{\"Pet\" -> <|\"Entities\" -> <|\"Rex\" -> <|\"Score\" -> 10|>|>, \"Properties\" -> <|\"DoubleScore\" -> <|\"DefaultFunction\" -> (2 * #[\"Score\"] &)|>|>|>}]; EntityRegister[store]; Entity[\"Pet\", \"Rex\"][\"DoubleScore\"]"
      )
      .unwrap(),
      "20"
    );
  }

  #[test]
  fn entity_property_mutation() {
    clear_state();
    assert_eq!(
      interpret(
        "store = EntityStore[{\"Pet\" -> <|\"Entities\" -> <|\"Rex\" -> <|\"Age\" -> 3|>|>|>}]; EntityRegister[store]; Entity[\"Pet\", \"Rex\"][\"Age\"] = 5; Entity[\"Pet\", \"Rex\"][\"Age\"]"
      )
      .unwrap(),
      "5"
    );
  }

  #[test]
  fn entity_property_mutation_adds_entity() {
    clear_state();
    assert_eq!(
      interpret(
        "store = EntityStore[{\"Pet\" -> <|\"Entities\" -> <|\"Rex\" -> <|\"Age\" -> 3|>|>|>}]; EntityRegister[store]; Entity[\"Pet\", \"Scout\"][\"Age\"] = 2; EntityList[\"Pet\"]"
      )
      .unwrap(),
      "{Entity[Pet, Rex], Entity[Pet, Scout]}"
    );
  }

  #[test]
  fn association_curried_call_lookup() {
    clear_state();
    assert_eq!(
      interpret("a = <|\"x\" -> 42, \"y\" -> 99|>; f = (#[\"x\"] &); f[a]")
        .unwrap(),
      "42"
    );
  }

  #[test]
  fn association_function_slot_access() {
    clear_state();
    assert_eq!(
      interpret("f = (#[\"x\"] &); f[<|\"x\" -> 7|>]").unwrap(),
      "7"
    );
  }

  const PET_STORE: &str = r#"EntityRegister[EntityStore[{"Pet" -> <|"Entities" -> <|"cat1" -> <|"Name" -> "Mittens", "Age" -> 3|>, "dog1" -> <|"Name" -> "Rex", "Age" -> 5|>|>, "Properties" -> <|"Name" -> <||>, "Age" -> <||>|>|>}]]; "#;

  #[test]
  fn entity_value_property_association() {
    clear_state();
    interpret(PET_STORE).unwrap();
    assert_eq!(
      interpret(
        r#"EntityValue[Entity["Pet", "cat1"], {"Name", "Age"}, "PropertyAssociation"]"#
      )
      .unwrap(),
      "<|Name -> Mittens, Age -> 3|>"
    );
    assert_eq!(
      interpret(
        r#"EntityValue[{Entity["Pet", "cat1"], Entity["Pet", "dog1"]}, {"Age"}, "PropertyAssociation"]"#
      )
      .unwrap(),
      "{<|Age -> 3|>, <|Age -> 5|>}"
    );
  }

  #[test]
  fn entity_value_entity_association() {
    clear_state();
    interpret(PET_STORE).unwrap();
    assert_eq!(
      interpret(
        r#"EntityValue[{Entity["Pet", "cat1"], Entity["Pet", "dog1"]}, "Age", "EntityAssociation"]"#
      )
      .unwrap(),
      "<|Entity[Pet, cat1] -> 3, Entity[Pet, dog1] -> 5|>"
    );
    assert_eq!(
      interpret(
        r#"EntityValue[{Entity["Pet", "cat1"], Entity["Pet", "dog1"]}, {"Name", "Age"}, "EntityAssociation"]"#
      )
      .unwrap(),
      "<|Entity[Pet, cat1] -> {Mittens, 3}, Entity[Pet, dog1] -> {Rex, 5}|>"
    );
  }

  #[test]
  fn entity_value_nested_associations() {
    clear_state();
    interpret(PET_STORE).unwrap();
    assert_eq!(
      interpret(
        r#"EntityValue[{Entity["Pet", "cat1"], Entity["Pet", "dog1"]}, {"Name"}, "EntityPropertyAssociation"]"#
      )
      .unwrap(),
      "<|Entity[Pet, cat1] -> <|Name -> Mittens|>, Entity[Pet, dog1] -> <|Name -> Rex|>|>"
    );
    assert_eq!(
      interpret(
        r#"EntityValue[{Entity["Pet", "cat1"], Entity["Pet", "dog1"]}, {"Age"}, "PropertyEntityAssociation"]"#
      )
      .unwrap(),
      "<|Age -> <|Entity[Pet, cat1] -> 3, Entity[Pet, dog1] -> 5|>|>"
    );
  }

  #[test]
  fn entity_value_multiple_entities_and_properties() {
    clear_state();
    interpret(PET_STORE).unwrap();
    assert_eq!(
      interpret(
        r#"EntityValue[{Entity["Pet", "cat1"], Entity["Pet", "dog1"]}, {"Name", EntityProperty["Pet", "Age"]}]"#
      )
      .unwrap(),
      "{{Mittens, 3}, {Rex, 5}}"
    );
  }

  #[test]
  fn entity_value_unknown_association_form_stays_unevaluated() {
    clear_state();
    interpret(PET_STORE).unwrap();
    assert_eq!(
      interpret(r#"EntityValue[Entity["Pet", "cat1"], "Age", "NoSuchForm"]"#)
        .unwrap(),
      "EntityValue[Entity[Pet, cat1], Age, NoSuchForm]"
    );
  }

  /// `EntityInstance` is inert data, not an unimplemented function.
  #[test]
  fn entity_instance_is_inert() {
    clear_state();
    assert_eq!(
      interpret(
        r#"EntityInstance[Entity["Pet", "cat1"], Quantity[2, "Kilograms"]]"#
      )
      .unwrap(),
      "EntityInstance[Entity[Pet, cat1], Quantity[2, Kilograms]]"
    );
    assert_eq!(woxi::get_captured_warnings(), Vec::<String>::new());
  }

  /// An instance of an entity whose type has no data is missing the same
  /// way the entity itself is, without reporting `EntityInstance` as an
  /// unimplemented function.
  #[test]
  fn entity_value_of_instance_of_unknown_type() {
    clear_state();
    assert_eq!(
      interpret(
        r#"EntityValue[EntityInstance[Entity["NoSuchType", "x"], Quantity[8, "Ounces"]], {"A", "B"}, "PropertyAssociation"]"#
      )
      .unwrap(),
      "<|A -> Missing[UnknownType, NoSuchType], B -> Missing[UnknownType, NoSuchType]|>"
    );
    assert_eq!(woxi::get_captured_warnings(), Vec::<String>::new());
  }
}

mod canonical_name_tests {
  use super::*;

  #[test]
  fn entity_gives_its_name() {
    assert_eq!(
      interpret("CanonicalName[Entity[\"Star\", \"Sirius\"]]").unwrap(),
      "Sirius"
    );
    assert_eq!(
      interpret("StringQ[CanonicalName[Entity[\"Planet\", \"Earth\"]]]")
        .unwrap(),
      "True"
    );
  }

  #[test]
  fn qualified_entity_name_is_a_list() {
    assert_eq!(
      interpret(
        "CanonicalName[Entity[\"City\", {\"Champaign\", \"Illinois\", \
         \"UnitedStates\"}]]"
      )
      .unwrap(),
      "{Champaign, Illinois, UnitedStates}"
    );
  }

  #[test]
  fn classes_and_properties() {
    assert_eq!(
      interpret(
        "CanonicalName[{EntityClass[\"Star\", \"StarNearest100\"], \
         EntityProperty[\"Country\", \"Population\"], \
         EntityPropertyClass[\"Country\", \"Economy\"]}]"
      )
      .unwrap(),
      "{StarNearest100, Population, Economy}"
    );
  }

  #[test]
  fn nested_lists_are_mapped() {
    assert_eq!(
      interpret(
        "CanonicalName[{{Entity[\"Star\", \"Sirius\"]}, \
         {Entity[\"Star\", \"Procyon\"], Entity[\"Planet\", \"Mars\"]}}]"
      )
      .unwrap(),
      "{{Sirius}, {Procyon, Mars}}"
    );
  }

  #[test]
  fn non_entity_stays_unevaluated() {
    assert_eq!(interpret("CanonicalName[x]").unwrap(), "CanonicalName[x]");
    assert_eq!(
      interpret("CanonicalName[\"Sirius\"]").unwrap(),
      "CanonicalName[Sirius]"
    );
  }
}

mod city_data_tests {
  use super::*;

  #[test]
  fn city_coordinates_are_latitude_longitude() {
    clear_state();
    assert_eq!(
      interpret("CityData[\"Frankfurt\", \"Coordinates\"]").unwrap(),
      "{50.120000000000005, 8.68}"
    );
    assert_eq!(
      interpret("CityData[\"Sydney\", \"Coordinates\"]").unwrap(),
      "{-33.87, 151.21}"
    );
  }

  #[test]
  fn city_entity_and_properties() {
    clear_state();
    assert_eq!(
      interpret("CityData[\"Paris\"]").unwrap(),
      "{Entity[City, {Paris, IleDeFrance, France}], Entity[City, {Paris, Texas, UnitedStates}], \
       Entity[City, {Paris, Ontario, Canada}], Entity[City, {Paris, Tennessee, UnitedStates}], \
       Entity[City, {Paris, Kentucky, UnitedStates}], Entity[City, {Paris, Illinois, UnitedStates}], \
       Entity[City, {Paris, Maine, UnitedStates}], Entity[City, {Paris, NewYork, UnitedStates}], \
       Entity[City, {Paris, Arkansas, UnitedStates}], Entity[City, {Paris, Wisconsin, UnitedStates}], \
       Entity[City, {Paris, Missouri, UnitedStates}], Entity[City, {ParisGrant, Wisconsin, UnitedStates}], \
       Entity[City, {Paris, Pennsylvania, UnitedStates}], Entity[City, {Paris, Idaho, UnitedStates}]}"
    );
    assert_eq!(
      interpret("CityData[\"paris\", \"Country\"]").unwrap(),
      "Entity[Country, France]"
    );
    // `{All, country}` lists the country's bundled cities, largest first
    // (GeoNames cities of at least 100 000 people).
    assert_eq!(
      interpret("CityData[{All, \"China\"}][[;; 2]]").unwrap(),
      "{Entity[City, {Shanghai, Shanghai, China}], \
       Entity[City, {Chongqing, Chongqing, China}]}"
    );
    assert_eq!(
      interpret(
        "Length[CityData[{All, \"China\"}]] > 100 && \
         AllTrue[CityData[#, \"Population\"] & /@ \
           Take[CityData[{All, \"Japan\"}], 5], Head[#] === Quantity &]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("CityData[Entity[\"City\", {\"Berlin\", \"Berlin\", \"Germany\"}], \"Latitude\"]")
        .unwrap(),
      "Quantity[52.52, AngularDegrees]"
    );
  }

  #[test]
  fn country_regions_and_region_cities() {
    clear_state();
    // The 50 U.S. states and the District of Columbia, alphabetically.
    assert_eq!(
      interpret("CountryData[\"UnitedStates\", \"Regions\"][[;; 2]]").unwrap(),
      "{Alabama, Alaska}"
    );
    assert_eq!(
      interpret("Length[CountryData[Entity[\"Country\", \"UnitedStates\"], \"Regions\"]]")
        .unwrap(),
      "51"
    );
    // `{All, region, country}` lists the region's cities, largest first;
    // the region is a name, an AdministrativeDivision entity matches none.
    assert_eq!(
      interpret("CityData[{All, \"NewHampshire\", \"UnitedStates\"}][[;; 2]]")
        .unwrap(),
      "{Entity[City, {Manchester, NewHampshire, UnitedStates}], \
       Entity[City, {Nashua, NewHampshire, UnitedStates}]}"
    );
    assert_eq!(
      interpret(
        "CityData[{All, Entity[\"AdministrativeDivision\", \
           {\"Wyoming\", \"UnitedStates\"}], \"UnitedStates\"}] === {} && \
         AllTrue[CityData[{All, \"Wyoming\", \"UnitedStates\"}], \
           #[[2, 2]] === \"Wyoming\" &]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("CityData[{All, \"Atlantis\", \"UnitedStates\"}]").unwrap(),
      "{}"
    );
  }

  #[test]
  fn city_full_name() {
    clear_state();
    assert_eq!(
      interpret(
        "CityData[Entity[\"City\", {\"Nashua\", \"NewHampshire\", \
           \"UnitedStates\"}], \"FullName\"]"
      )
      .unwrap(),
      "Nashua, New Hampshire"
    );
    assert_eq!(
      interpret(
        "CityData[Entity[\"City\", {\"Washington\", \"DistrictOfColumbia\", \
           \"UnitedStates\"}], \"FullName\"]"
      )
      .unwrap(),
      "Washington, District of Columbia"
    );
    // A secondary identity without bundled data still has a full name.
    assert_eq!(
      interpret(
        "CityData[Entity[\"City\", {\"Washington\", \"NewHampshire\", \
           \"UnitedStates\"}], \"FullName\"]"
      )
      .unwrap(),
      "Washington, New Hampshire"
    );
  }

  #[test]
  fn unknown_city_property_is_missing() {
    clear_state();
    assert_eq!(
      interpret("CityData[\"Nowhereville\", \"Coordinates\"]").unwrap(),
      "Missing[NotAvailable]"
    );
  }

  #[test]
  fn qualified_city_names_disambiguate_the_catalog() {
    assert_eq!(
      interpret("CityData[{\"Paris\", \"Texas\", \"UnitedStates\"}]").unwrap(),
      "Entity[City, {Paris, Texas, UnitedStates}]"
    );
    assert_eq!(
      interpret("CityData[{\"Paris\", \"France\"}]").unwrap(),
      "{Entity[City, {Paris, IleDeFrance, France}]}"
    );
    assert_eq!(
      interpret("CityData[x, \"Coordinates\"]").unwrap(),
      "{Missing[NotAvailable], Missing[NotAvailable]}"
    );
  }

  #[test]
  fn bundled_names_search_all_matches_and_unknown_names_are_empty() {
    assert_eq!(interpret("Length[CityData[\"Berlin\"]]").unwrap(), "17");
    assert_eq!(
      interpret("CityData[\"Sydney\"]").unwrap(),
      "{Entity[City, {Sydney, NewSouthWales, Australia}], Entity[City, {Sydney, NovaScotia, Canada}]}"
    );
    assert_eq!(interpret("CityData[\"Nowhereville\"]").unwrap(), "{}");
    assert_eq!(
      interpret("CityData[{\"Nowhereville\", \"Texas\", \"UnitedStates\"}]")
        .unwrap(),
      "{}"
    );
    assert_eq!(
      interpret("CityData[\"Berlin\", \"Longitude\"]").unwrap(),
      "Quantity[13.38, AngularDegrees]"
    );
  }

  #[test]
  fn small_united_states_towns_are_bundled() {
    assert_eq!(
      interpret("CityData[{\"Ashland\", \"Ohio\", \"UnitedStates\"}]").unwrap(),
      "Entity[City, {Ashland, Ohio, UnitedStates}]"
    );
    assert_eq!(
      interpret("Length[CityData[{\"Ashland\", \"UnitedStates\"}]] > 10")
        .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "MatchQ[CityData[{\"Ashland\", \"Oregon\", \"UnitedStates\"}, \"Coordinates\"], {_Real, _Real}]"
      )
      .unwrap(),
      "True"
    );
  }
}

mod country_data_tests {
  use super::*;

  #[test]
  fn interpreter_country_resolves_to_entity() {
    clear_state();
    assert_eq!(
      interpret("Interpreter[\"Country\"][\"Germany\"]").unwrap(),
      "Entity[Country, Germany]"
    );
  }

  #[test]
  fn interpreter_country_resolves_aliases() {
    clear_state();
    assert_eq!(
      interpret("Interpreter[\"Country\"][\"USA\"]").unwrap(),
      "Entity[Country, UnitedStates]"
    );
    clear_state();
    assert_eq!(
      interpret("Interpreter[\"Country\"][\"Bosnia & Herzegovina\"]").unwrap(),
      "Entity[Country, BosniaHerzegovina]"
    );
  }

  #[test]
  fn interpreter_country_unknown_is_not_an_entity() {
    clear_state();
    // Non-sovereign names don't resolve, so Head is Missing (not Entity).
    assert_eq!(
      interpret("Head[Interpreter[\"Country\"][\"Scotland\"]]").unwrap(),
      "Missing"
    );
  }

  #[test]
  fn entity_value_population_is_a_quantity() {
    clear_state();
    assert_eq!(
      interpret(
        "Head[EntityValue[Entity[\"Country\", \"Germany\"], \"Population\"]]"
      )
      .unwrap(),
      "Quantity"
    );
  }

  #[test]
  fn population_in_millions_is_numeric() {
    clear_state();
    // The notebook's popMillions kernel: Quantity magnitude / 10^6.
    assert_eq!(
      interpret(
        "NumericQ[QuantityMagnitude[EntityValue[Interpreter[\"Country\"][\"Japan\"], \"Population\"]]/10.^6]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn country_data_schematic_coordinates() {
    clear_state();
    // A list of landmasses, each a list of {lat, lon} points.
    assert_eq!(
      interpret(
        "c = CountryData[\"Japan\", \"SchematicCoordinates\"]; \
         {Head[c], MatchQ[c[[1, 1]], {_Real, _Real}], \
          Depth[c], 24 < c[[1, 1, 1]] < 46}"
      )
      .unwrap(),
      "{List, True, 4, True}"
    );
    assert_eq!(
      interpret(
        "Map[Length, CountryData[\"Belgium\", \"SchematicCoordinates\"]] \
         === {Length[CountryData[\"Belgium\", \"Polygon\"][[1]]]}"
      )
      .unwrap(),
      "True"
    );
  }

  // `CountryData[c, prop, "Description"]` names the property itself, so
  // the country is not looked at. PopupMenu controls build their option
  // labels from it.
  #[test]
  fn country_data_description_annotation() {
    clear_state();
    assert_eq!(
      interpret(
        "CountryData[\"USA\", #, \"Description\"] & /@ \
         {\"GDP\", \"GDPAtParity\", \"Population\", \"AMRadioStations\", \
          \"UNNumber\", \"HIVAIDSFraction\", \"LifeExpectancy\"}"
      )
      .unwrap(),
      "{GDP, GDP at parity, population, AM radio stations, UN number, \
       HIVAIDS fraction, life expectancy}"
    );
    assert_eq!(
      interpret(
        "CountryData[\"France\", \"Area\", \"Description\"] === \
         CountryData[\"Japan\", \"Area\", \"Description\"]"
      )
      .unwrap(),
      "True"
    );
    // An unknown property stays unevaluated.
    assert_eq!(
      interpret("CountryData[\"USA\", \"NoSuchProperty\", \"Description\"]")
        .unwrap(),
      "CountryData[USA, NoSuchProperty, Description]"
    );
  }

  #[test]
  fn country_data_world_and_antarctica_schematic_coordinates() {
    clear_state();
    // The world is every landmass; Antarctica lies entirely south of -60°.
    assert_eq!(
      interpret(
        "w = CountryData[\"World\", \"SchematicCoordinates\"]; \
         a = CountryData[\"Antarctica\", \"SchematicCoordinates\"]; \
         {Head[w], Length[w] > 100, MatchQ[w[[1, 1]], {_Real, _Real}], \
          Max[a[[All, All, 1]] /. l_List :> Max[l]] < -60}"
      )
      .unwrap(),
      "{List, True, True, True}"
    );
  }

  #[test]
  fn country_data_bare_projection_name() {
    clear_state();
    assert_eq!(
      interpret(
        "CountryData[\"Belgium\", {\"Shape\", \"Mercator\"}] === \
         CountryData[\"Belgium\", {\"Shape\", {\"Mercator\", {0, 0}}}]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "p = CountryData[\"Japan\", {\"Polygon\", \"Equirectangular\"}]; \
         {Head[p], Head[p[[1]]], MatchQ[p[[1, 1, 1]], {_Real, _Real}]}"
      )
      .unwrap(),
      "{Polygon, List, True}"
    );
  }

  #[test]
  fn country_data_shape_projections() {
    clear_state();
    // Every projection yields a Graphics of polygons.
    assert_eq!(
      interpret(
        "Union[Table[Head[CountryData[\"World\", {\"Shape\", {p, {0, 0}}}]], \
         {p, {\"Albers\", \"Bonne\", {\"CylindricalEqualArea\", 0}, \
         {\"CylindricalEquidistant\", 0}, \"EckertIV\", \"EckertVI\", \
         \"Equirectangular\", \"LambertAzimuthal\", \"LambertConic\", \
         \"LambertCylindrical\", \"Mercator\", \"MillerCylindrical\", \
         \"Mollweide\", \"Orthographic\", \"Polyconic\", \"Robinson\", \
         \"Sinusoidal\", \"VanDerGrinten\", \"WinkelTripel\"}}]]"
      )
      .unwrap(),
      "{Graphics}"
    );
  }

  #[test]
  fn country_data_shape_equirectangular_is_plain_lon_lat() {
    clear_state();
    // Centered on the origin, the projected extent is in radians of lon/lat.
    assert_eq!(
      interpret(
        "pts = Flatten[CountryData[\"Egypt\", {\"Shape\", {\"Equirectangular\", {0, 0}}}][[1, All, 1]], 1]; \
         {0.4 < Min[pts[[All, 1]]] < 0.5, 0.45 < Max[pts[[All, 1]]] < 0.65}"
      )
      .unwrap(),
      "{True, True}"
    );
  }

  #[test]
  fn country_data_shape_recenters_across_the_antimeridian() {
    clear_state();
    // Centered on the Pacific, no point leaves the map and nothing is dropped
    // for a full-world cylindrical projection.
    assert_eq!(
      interpret(
        "pts = Flatten[CountryData[\"World\", {\"Shape\", {\"Equirectangular\", {0, 180}}}][[1, All, 1]], 1]; \
         {Max[Abs[pts[[All, 1]]]] <= Pi, Min[pts[[All, 1]]] < -3.1, Max[pts[[All, 1]]] > 3.1}"
      )
      .unwrap(),
      "{True, True, True}"
    );
  }

  #[test]
  fn country_data_shape_orthographic_hides_far_side() {
    clear_state();
    assert_eq!(
      interpret(
        "pts = Flatten[CountryData[\"World\", {\"Shape\", {\"Orthographic\", {0, 0}}}][[1, All, 1]], 1]; \
         Max[Norm /@ pts] <= 1.0000001"
      )
      .unwrap(),
      "True"
    );
  }

  // The further World Bank indicators carry WL's units and scale:
  // rates per year, fractions instead of percentages, people counts.
  #[test]
  fn country_data_indicator_properties() {
    clear_state();
    assert_eq!(
      interpret(
        "{QuantityUnit[CountryData[\"Germany\", \"BirthRateFraction\"]], \
          QuantityUnit[CountryData[\"Japan\", \"LifeExpectancy\"]], \
          QuantityUnit[CountryData[\"France\", \"FemalePopulation\"]], \
          QuantityUnit[CountryData[\"India\", \"AnnualBirths\"]], \
          QuantityUnit[CountryData[\"Brazil\", \"GDPAtParity\"]]}"
      )
      .unwrap(),
      "{Years^(-1), Years, People, People/Years, USDollars/Years}"
    );
    // Fractions are plain reals between 0 and 1.
    assert_eq!(
      interpret(
        "Map[With[{v = CountryData[\"Germany\", #]}, \
          {Head[v], 0 < v < 1}] &, \
          {\"PovertyFraction\", \"UnemploymentFraction\", \
           \"InfantMortalityFraction\", \"GiniIndex\"}]"
      )
      .unwrap(),
      "{{Real, True}, {Real, True}, {Real, True}, {Real, True}}"
    );
    assert_eq!(
      interpret("0 < QuantityMagnitude[CountryData[\"Niger\", \"BirthRateFraction\"]] < 0.1")
        .unwrap(),
      "True"
    );
    // Sub-populations add up to the whole.
    assert_eq!(
      interpret(
        "p = CountryData[\"Canada\", #] & /@ \
          {\"FemalePopulation\", \"FemaleChildPopulation\", \
           \"FemaleAdultPopulation\", \"FemaleElderlyPopulation\"}; \
         Abs[QuantityMagnitude[p[[1]] - Total[Rest[p]]]] < 0.01 \
           QuantityMagnitude[p[[1]]]"
      )
      .unwrap(),
      "True"
    );
    // EntityValue answers from the same table.
    assert_eq!(
      interpret(
        "EntityValue[Entity[\"Country\", \"Germany\"], \"LifeExpectancy\"] \
         === CountryData[\"Germany\", \"LifeExpectancy\"]"
      )
      .unwrap(),
      "True"
    );
    // A country without a figure, and an unknown property, give Missing.
    assert_eq!(
      interpret(
        "CountryData[\"UnitedStatesMinorOutlyingIslands\", \"BirthRateFraction\"]"
      )
      .unwrap(),
      "Missing[NotAvailable]"
    );
    // Land use, government finance, military spending, electricity and
    // HIV figures, with their units.
    assert_eq!(
      interpret(
        "QuantityUnit[CountryData[\"France\", #]] & /@ \
          {\"ArableLandArea\", \"CropsLandArea\", \"IrrigatedLandArea\", \
           \"WaterArea\", \"MilitaryExpenditures\", \"GovernmentExpenditures\", \
           \"GovernmentReceipts\", \"GovernmentSurplus\", \
           \"ElectricityConsumption\", \"HIVAIDSPopulation\"}"
      )
      .unwrap(),
      "{Kilometers^2, Kilometers^2, Kilometers^2, Kilometers^2, \
       USDollars/Years, USDollars/Years, USDollars/Years, USDollars/Years, \
       (Hours*Kilowatts)/Years, People}"
    );
    assert_eq!(
      interpret("QuantityUnit[CountryData[\"India\", \"GovernmentDebt\"]]")
        .unwrap(),
      "USDollars"
    );
    assert_eq!(
      interpret(
        "Map[With[{v = CountryData[\"Germany\", #]}, \
          {Head[v], 0 < v < 1}] &, \
          {\"ArableLandFraction\", \"CropsLandFraction\", \
           \"IrrigatedLandFraction\", \"MilitaryExpenditureFraction\"}]"
      )
      .unwrap(),
      "{{Real, True}, {Real, True}, {Real, True}, {Real, True}}"
    );
    // Parts of the area stay below the whole: arable land and water.
    assert_eq!(
      interpret(
        "And @@ Thread[QuantityMagnitude[CountryData[\"Brazil\", #]] & /@ \
          {\"ArableLandArea\", \"WaterArea\"} < \
          QuantityMagnitude[CountryData[\"Brazil\", \"Area\"]]]"
      )
      .unwrap(),
      "True"
    );
    // Pairing two indicators over all countries, dropping missing data.
    assert_eq!(
      interpret(
        "d = DeleteCases[{CountryData[#, \"PovertyFraction\"], \
           CountryData[#, \"BirthRateFraction\"]} & /@ CountryData[], \
           x_ /; !FreeQ[x, Missing]]; \
         {Length[d] > 100, Union[Head /@ d[[All, 1]]]}"
      )
      .unwrap(),
      "{True, {Real}}"
    );
  }

  // World Bank statistics under the Wolfram Language's entity names.
  #[test]
  fn country_data_statistics_and_classes() {
    clear_state();
    assert_eq!(
      interpret("CountryData[\"USA\"]").unwrap(),
      "Entity[Country, UnitedStates]"
    );
    assert_eq!(interpret("Length[CountryData[]]").unwrap(), "249");
    assert_eq!(interpret("Length[CountryData[All]]").unwrap(), "249");
    assert_eq!(
      interpret("Head[CountryData[\"Belgium\", \"LandArea\"]]").unwrap(),
      "Quantity"
    );
    // WL's Shape: Graphics[{fill, EdgeForm[Black], Polygon[{rings}]}].
    assert_eq!(
      interpret(
        "s = CountryData[\"Belgium\", \"Shape\"]; \
         {Head[s], Head[s[[1, 3]]], ArrayDepth[s[[1, 3, 1]]]}"
      )
      .unwrap(),
      "{Graphics, Polygon, 3}"
    );
    assert_eq!(
      interpret("CountryData[\"Continents\"]").unwrap(),
      "{EntityClass[Country, Africa], EntityClass[Country, Antarctica], \
       EntityClass[Country, Asia], EntityClass[Country, Europe], \
       EntityClass[Country, NorthAmerica], EntityClass[Country, Oceania], \
       EntityClass[Country, SouthAmerica]}"
    );
    assert_eq!(
      interpret("CountryData[\"UnitedStates\", \"Continent\"]").unwrap(),
      "EntityClass[Country, NorthAmerica]"
    );
    assert_eq!(
      interpret("CountryData[\"UnitedStates\", \"UNCode\"]").unwrap(),
      "USA"
    );
    assert_eq!(
      interpret("CountryData[\"UnitedStates\", {\"Population\", 2008}]")
        .unwrap(),
      "Quantity[304093966, People]"
    );
    // A statistic without a figure for that country and year is WL's bare
    // `Missing["NotAvailable"]`, so a `Missing["NotAvailable"] -> 0` rule
    // replaces it.
    assert_eq!(
      interpret("CountryData[\"Gibraltar\", {\"GDP\", 2008}]").unwrap(),
      "Missing[NotAvailable]"
    );
    assert_eq!(
      interpret(
        "CountryData[\"Gibraltar\", {\"GDP\", 2008}] /. \
         Missing[\"NotAvailable\"] -> 0"
      )
      .unwrap(),
      "0"
    );
    // Ranking all countries with a figure by a yearly statistic. (Missing
    // values replaced by 0 would not rank: a Quantity does not compare
    // with 0.)
    assert_eq!(
      interpret(
        "Take[First /@ Sort[Select[{#, CountryData[#, {\"GDP\", 2008}]} & \
         /@ CountryData[\"Countries\"], !MissingQ[#[[2]]] &], \
         #1[[2]] > #2[[2]] &], 3]"
      )
      .unwrap(),
      "{Entity[Country, UnitedStates], Entity[Country, Japan], \
       Entity[Country, China]}"
    );
    assert_eq!(
      interpret("Head[CountryData[\"Ghana\", {{\"GDP\"}, {1970, 1972}}]]")
        .unwrap(),
      "TimeSeries"
    );
    assert_eq!(
      interpret(
        "Length[CountryData[\"Africa\", \"Population\"]] == \
         Length[CountryData[\"Africa\"]]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("CountryData[\"Germany\", \"BorderingCountries\"]").unwrap(),
      "{Entity[Country, Austria], Entity[Country, Belgium], \
       Entity[Country, CzechRepublic], Entity[Country, Denmark], \
       Entity[Country, France], Entity[Country, Luxembourg], \
       Entity[Country, Netherlands], Entity[Country, Poland], \
       Entity[Country, Switzerland]}"
    );
  }

  #[test]
  fn country_data_population() {
    clear_state();
    assert_eq!(
      interpret("CountryData[\"Qatar\", \"Population\"]").unwrap(),
      "Quantity[2857822, People]"
    );
  }

  #[test]
  fn country_data_language_speaking() {
    clear_state();
    assert_eq!(
      interpret("CountryData[\"France\", \"FrenchSpeaking\"]").unwrap(),
      "True"
    );
    assert_eq!(
      interpret("CountryData[\"France\", \"GermanSpeaking\"]").unwrap(),
      "False"
    );
    assert_eq!(
      interpret(
        "CountryData[Entity[\"Country\", \"Brazil\"], \"PortugueseSpeaking\"]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn country_data_list_and_schematic_polygon() {
    clear_state();
    assert_eq!(
      interpret("MemberQ[CountryData[], Entity[\"Country\", \"Japan\"]]")
        .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "Head[CountryData[\"Japan\", \"SchematicPolygon\"]] === List || Head[CountryData[\"Japan\", \"SchematicPolygon\"]] === Polygon"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "StringContainsQ[ExportString[Graphics[{Orange, CountryData[\"Italy\", \"SchematicPolygon\"]}], \"SVG\"], \"<polygon\"]"
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn number_interpreter_threads_over_a_list() {
    assert_eq!(
      interpret("Interpreter[\"Number\"][{\"12.5\", \"3\"}]").unwrap(),
      "{12.5, 3}"
    );
    assert_eq!(interpret("Interpreter[\"Number\"][{}]").unwrap(), "{}");
  }

  #[test]
  fn country_data_classes_full_name_and_polygon() {
    clear_state();
    assert_eq!(interpret("Length[CountryData[\"EU\"]]").unwrap(), "27");
    assert_eq!(
      interpret("CountryData[\"G8\"]").unwrap(),
      "{Entity[Country, Canada], Entity[Country, France], \
       Entity[Country, Germany], Entity[Country, Italy], \
       Entity[Country, Japan], Entity[Country, Russia], \
       Entity[Country, UnitedKingdom], Entity[Country, UnitedStates]}"
    );
    assert_eq!(
      interpret("Complement[CountryData[\"G8\"], CountryData[\"G7\"]]")
        .unwrap(),
      "{Entity[Country, Russia]}"
    );
    // The euro area is a proper subset of the EU.
    assert_eq!(
      interpret(
        "{Complement[CountryData[\"EconomicAndMonetaryUnion\"], \
         CountryData[\"EU\"]], \
         MemberQ[CountryData[\"EconomicAndMonetaryUnion\"], \
         Entity[\"Country\", \"Poland\"]]}"
      )
      .unwrap(),
      "{{}, False}"
    );
    assert_eq!(
      interpret(
        "MemberQ[CountryData[\"OrganizationOfPetroleumExportingCountries\"], \
         Entity[\"Country\", \"SaudiArabia\"]]"
      )
      .unwrap(),
      "True"
    );
    // A class with a property maps it over the members.
    assert_eq!(
      interpret("CountryData[\"G7\", \"Name\"]").unwrap(),
      "{Canada, France, Germany, Italy, Japan, United Kingdom, United States}"
    );
    assert_eq!(
      interpret(
        "MemberQ[CountryData[\"EU\"], Entity[\"Country\", \"CzechRepublic\"]]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "Complement[CountryData[\"EU\"], CountryData[\"Europe\"]] === {}"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("CountryData[\"UnitedKingdom\", \"Population\"] === CountryData[\"United Kingdom\", \"Population\"]")
        .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("CountryData[\"Italy\", \"FullName\"]").unwrap(),
      "Italian Republic"
    );
    assert_eq!(
      interpret("CountryData[\"CzechRepublic\", \"FullName\"]").unwrap(),
      "Czech Republic"
    );
    assert_eq!(
      interpret(
        "CountryData[\"Italy\", \"Polygon\"] === CountryData[\"Italy\", \"SchematicPolygon\"]"
      )
      .unwrap(),
      "True"
    );
  }

  /// Overseas landmasses that are countries of their own (French Guiana)
  /// are not part of their sovereign's outline, while a country's other
  /// landmasses (Corsica, Borneo) stay.
  #[test]
  fn country_polygon_leaves_out_separately_listed_territories() {
    clear_state();
    let centers = |country: &str| {
      interpret(&format!(
        "p = CountryData[\"{country}\", \"SchematicPolygon\"]; \
         Map[Round[Mean[#[[1]]]] &, If[ListQ[p], p, {{p}}]]"
      ))
      .unwrap()
    };
    assert_eq!(centers("France"), "{{3, 47}, {9, 42}}");
    assert_eq!(centers("Malaysia"), "{{102, 4}, {115, 4}}");
  }

  /// A territory the knowledge base lists without it being a sovereign
  /// country (Greenland, Western Sahara) has an outline of its own on the
  /// map, so its geometry properties resolve like any country's.
  #[test]
  fn country_geometry_covers_non_sovereign_territories() {
    clear_state();
    for territory in [
      "Greenland",
      "WesternSahara",
      "FalklandIslands",
      "FrenchSouthernAndAntarcticLands",
      "NewCaledonia",
      "PuertoRico",
    ] {
      assert_eq!(
        interpret(&format!(
          "With[{{c = Entity[\"Country\", \"{territory}\"]}}, \
           {{Head[CountryData[c, \"SchematicPolygon\"]], \
            CountryData[\"{territory}\", \"Polygon\"] === \
              CountryData[c, \"SchematicPolygon\"], \
            Depth[CountryData[c, \"SchematicCoordinates\"]], \
            Head[CountryData[c, \"Shape\"]]}}]"
        ))
        .unwrap(),
        "{Polygon, True, 4, Graphics}",
        "{territory}"
      );
    }
    // The outline is the territory's own: it lies around its center.
    assert_eq!(
      interpret(
        "Round[Mean[First[CountryData[\"WesternSahara\", \
         \"SchematicPolygon\"]]], 5]"
      )
      .unwrap(),
      "{-10, 25}"
    );
    assert_eq!(
      interpret("CountryData[\"WesternSahara\", \"BorderingCountries\"]")
        .unwrap(),
      "{Entity[Country, Algeria], Entity[Country, Mauritania], \
       Entity[Country, Morocco]}"
    );
    // A territory too small for the map still has no outline.
    assert_eq!(
      interpret("CountryData[\"Gibraltar\", \"SchematicPolygon\"]").unwrap(),
      "Missing[NotAvailable, SchematicPolygon]"
    );
  }

  #[test]
  fn country_data_flag_is_an_image_for_every_country() {
    clear_state();
    assert_eq!(
      interpret("Union[Head /@ CountryData[All, \"Flag\"]]").unwrap(),
      "{Image}"
    );
    // Also reachable through the entity and its continent class.
    assert_eq!(
      interpret("Head[Entity[\"Country\", \"Japan\"][\"Flag\"]]").unwrap(),
      "Image"
    );
    assert_eq!(
      interpret("Union[ImageQ /@ CountryData[\"Europe\", \"Flag\"]]").unwrap(),
      "{True}"
    );
  }

  #[test]
  fn country_data_flag_description() {
    clear_state();
    // A plain-text description of the flag, through either entry point.
    assert_eq!(
      interpret("CountryData[\"France\", \"FlagDescription\"]").unwrap(),
      "three equal vertical bands of blue (left side), white, and red"
    );
    assert_eq!(
      interpret("StringQ[Entity[\"Country\", \"Japan\"][\"FlagDescription\"]]")
        .unwrap(),
      "True"
    );
    // Nearly every country has one; a territory flying another country's
    // flag without a description of its own is Missing.
    assert_eq!(
      interpret("Count[CountryData[All, \"FlagDescription\"], _String] > 230")
        .unwrap(),
      "True"
    );
    assert_eq!(
      interpret("CountryData[\"Reunion\", \"FlagDescription\"]").unwrap(),
      "Missing[NotAvailable, FlagDescription]"
    );
  }

  #[test]
  fn country_data_international_organizations() {
    clear_state();
    // The organizations a country is a member of, as strings.
    assert_eq!(
      interpret(
        "SubsetQ[CountryData[\"France\", \"InternationalOrganizations\"], \
         {\"EU\", \"NATO\", \"UN\", \"GroupOf7\"}]"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "Union[StringQ /@ \
         Entity[\"Country\", \"Japan\"][\"InternationalOrganizations\"]]"
      )
      .unwrap(),
      "{True}"
    );
    // Observers and partners are no members: France only observes the OAS.
    assert_eq!(
      interpret(
        "MemberQ[CountryData[\"France\", \"InternationalOrganizations\"], \
         \"OAS\"]"
      )
      .unwrap(),
      "False"
    );
    // Each organization appears once.
    assert_eq!(
      interpret(
        "DuplicateFreeQ /@ \
         {CountryData[\"Afghanistan\", \"InternationalOrganizations\"], \
          CountryData[\"Germany\", \"InternationalOrganizations\"]}"
      )
      .unwrap(),
      "{True, True}"
    );
    // Membership tests across all countries, as in a Venn-style comparison.
    assert_eq!(
      interpret(
        "Length[Select[CountryData[], \
         MemberQ[CountryData[#, \"InternationalOrganizations\"], \"EU\"] &]]"
      )
      .unwrap(),
      "27"
    );
    assert_eq!(
      interpret("CountryData[\"Reunion\", \"InternationalOrganizations\"]")
        .unwrap(),
      "Missing[NotAvailable, InternationalOrganizations]"
    );
  }

  #[test]
  fn country_data_flags_have_their_own_shape_and_colors() {
    clear_state();
    // Flags keep their proportions: the US flag is wider than tall,
    // Nepal's pennant taller than wide.
    assert_eq!(
      interpret(
        "{Greater @@ ImageDimensions[CountryData[\"UnitedStates\", \"Flag\"]], \
         Less @@ ImageDimensions[CountryData[\"Nepal\", \"Flag\"]]}"
      )
      .unwrap(),
      "{True, True}"
    );
    // The center of Japan's flag is red, its corner white.
    assert_eq!(
      interpret(
        "With[{d = ImageData[CountryData[\"Japan\", \"Flag\"], \"Byte\"]}, \
         {d[[Ceiling[Length[d]/2], 80, 1]] > 150 && d[[Ceiling[Length[d]/2], 80, 2]] < 100, \
          Min[d[[1, 1]]] > 200}]"
      )
      .unwrap(),
      "{True, True}"
    );
    // Different countries have different flags.
    assert_eq!(
      interpret(
        "CountryData[\"France\", \"Flag\"] =!= CountryData[\"Italy\", \"Flag\"]"
      )
      .unwrap(),
      "True"
    );
  }
}

mod interpreter_scalar_tests {
  use super::*;

  #[test]
  fn integer_from_string() {
    assert_eq!(interpret(r#"Interpreter["Integer"]["42"]"#).unwrap(), "42");
    assert_eq!(interpret(r#"Interpreter["Integer"]["-7"]"#).unwrap(), "-7");
  }

  #[test]
  fn integer_handles_bignum() {
    assert_eq!(
      interpret(r#"Interpreter["Integer"]["99999999999999999999999999"]"#)
        .unwrap(),
      "99999999999999999999999999"
    );
  }

  #[test]
  fn number_keeps_integers_and_reals() {
    assert_eq!(interpret(r#"Interpreter["Number"]["42"]"#).unwrap(), "42");
    assert_eq!(
      interpret(r#"Interpreter["Number"]["3.14"]"#).unwrap(),
      "3.14"
    );
    // Scientific notation and signs.
    assert_eq!(
      interpret(r#"Interpreter["Number"]["1e3"]"#).unwrap(),
      "1000."
    );
    assert_eq!(
      interpret(r#"Interpreter["Number"]["-3.5"]"#).unwrap(),
      "-3.5"
    );
  }

  #[test]
  fn real_always_returns_a_real() {
    assert_eq!(interpret(r#"Interpreter["Real"]["3.14"]"#).unwrap(), "3.14");
    assert_eq!(interpret(r#"Interpreter["Real"]["42"]"#).unwrap(), "42.");
  }

  #[test]
  fn boolean_parses_case_insensitively() {
    assert_eq!(
      interpret(r#"Interpreter["Boolean"]["true"]"#).unwrap(),
      "True"
    );
    assert_eq!(
      interpret(r#"Interpreter["Boolean"]["False"]"#).unwrap(),
      "False"
    );
  }

  #[test]
  fn string_returns_input() {
    assert_eq!(
      interpret(r#"Interpreter["String"]["hello"]"#).unwrap(),
      "hello"
    );
  }

  #[test]
  fn integer_passthrough_for_numeric_input() {
    assert_eq!(interpret(r#"Interpreter["Integer"][42]"#).unwrap(), "42");
  }
}

mod entity_display_name_tests {
  use super::*;
  use woxi::functions::entity_ast::register_entity_label;

  #[test]
  fn named_entity_typesets_as_its_icon() {
    clear_state();
    register_entity_label(
      "TeaBlend",
      "SmokyBreakfast",
      "smoky breakfast",
      "tea blend",
    );
    assert_eq!(
      interpret(
        r#"ToString[ToBoxes[Entity["TeaBlend", "SmokyBreakfast"]], InputForm]"#
      )
      .unwrap(),
      r#"TemplateBox[{"\"smoky breakfast\"", RowBox[{"Entity", "[", RowBox[{"\"TeaBlend\"", ",", "\"SmokyBreakfast\""}], "]"}], "\"Entity[\\\"TeaBlend\\\", \\\"SmokyBreakfast\\\"]\"", "\"tea blend\""}, "Entity"]"#
    );
  }

  /// A country of the bundled knowledge base typesets as its icon under
  /// its common name without any notebook having shown it.
  #[test]
  fn country_entity_typesets_as_its_icon() {
    clear_state();
    assert_eq!(
      interpret(
        r#"ToString[ToBoxes[Entity["Country", "UnitedKingdom"]], InputForm]"#
      )
      .unwrap(),
      r#"TemplateBox[{"\"United Kingdom\"", RowBox[{"Entity", "[", RowBox[{"\"Country\"", ",", "\"UnitedKingdom\""}], "]"}], "\"Entity[\\\"Country\\\", \\\"UnitedKingdom\\\"]\"", "\"country\""}, "Entity"]"#
    );
    // The output form still prints the entity itself.
    assert_eq!(
      interpret(r#"Entity["Country", "UnitedKingdom"]"#).unwrap(),
      "Entity[Country, UnitedKingdom]"
    );
  }

  #[test]
  fn country_entity_typesets_as_its_common_name() {
    clear_state();
    // A country is labeled with its common name without any notebook
    // having shown it before.
    assert_eq!(
      interpret(
        r#"ToString[ToBoxes[Entity["Country", "UnitedStates"]], InputForm]"#
      )
      .unwrap(),
      r#"TemplateBox[{"\"United States\"", RowBox[{"Entity", "[", RowBox[{"\"Country\"", ",", "\"UnitedStates\""}], "]"}], "\"Entity[\\\"Country\\\", \\\"UnitedStates\\\"]\"", "\"country\""}, "Entity"]"#
    );
    // As do the entities CountryData lists.
    assert_eq!(
      interpret(r#"ToBoxes[Style[First[CountryData[]], Red]][[1, 2]]"#)
        .unwrap(),
      "Entity"
    );
    // An unknown country keeps its source boxes.
    assert_eq!(
      interpret(r#"Head[ToBoxes[Entity["Country", "NoSuchLand"]]]"#).unwrap(),
      "RowBox"
    );
  }

  #[test]
  fn country_entity_draws_as_its_name_inside_styles_and_rows() {
    clear_state();
    // A styled country in a row of a grid shows its name, not its
    // `Entity[…]` source, and is measured by that name.
    assert_eq!(
      interpret(
        r#"svg = ExportString[Grid[{{Row[{Style[Entity["Country", "Peru"], Red], Entity["Country", "Chile"]}, " | "]}}], "SVG"]; {StringContainsQ[svg, ">Peru<"], StringContainsQ[svg, " | Chile<"], StringContainsQ[svg, "Entity"]}"#
      )
      .unwrap(),
      "{True, True, False}"
    );
    assert_eq!(
      interpret(
        r#"ToExpression[First[StringCases[ExportString[Style[Entity["Country", "Peru"], Red], "SVG"], "<svg width=\"" ~~ w : DigitCharacter .. ~~ "\"" :> w]]] < 60"#
      )
      .unwrap(),
      "True"
    );
  }

  #[test]
  fn unnamed_entity_keeps_its_source_boxes() {
    clear_state();
    assert_eq!(
      interpret(
        r#"ToString[ToBoxes[Entity["TeaBlend", "NoSuchBlend"]], InputForm]"#
      )
      .unwrap(),
      r#"RowBox[{"Entity", "[", RowBox[{"\"TeaBlend\"", ",", "\"NoSuchBlend\""}], "]"}]"#
    );
  }

  #[test]
  fn entity_output_form_is_unchanged_by_a_display_name() {
    clear_state();
    register_entity_label("TeaBlend", "MintyGreen", "minty green", "tea blend");
    assert_eq!(
      interpret(r#"{Entity["TeaBlend", "MintyGreen"]}"#).unwrap(),
      "{Entity[TeaBlend, MintyGreen]}"
    );
  }

  #[test]
  fn entity_icon_draws_the_name_in_a_rounded_frame() {
    clear_state();
    register_entity_label(
      "TeaBlend",
      "RoastedOolong",
      "roasted oolong",
      "tea blend",
    );
    let svg = interpret(
      r#"ExportString[{Entity["TeaBlend", "RoastedOolong"], 2}, "SVG"]"#,
    )
    .unwrap();
    assert!(svg.contains(">roasted oolong<"), "{svg}");
    assert!(!svg.contains(">Entity<"), "{svg}");
    assert!(svg.contains(r#"rx="4.0""#), "{svg}");
  }

  #[test]
  fn framed_box_line_of_a_column_draws_its_frame() {
    clear_state();
    let svg = interpret(
      r#"ExportString[Column[{DisplayForm[RowBox[{"{", FrameBox["a"], ","}]], DisplayForm[RowBox[{"b", "}"}]]}, Left], "SVG"]"#,
    )
    .unwrap();
    assert!(svg.contains("<rect"), "the frame must be drawn: {svg}");
    assert!(!svg.contains("[a]"), "{svg}");
  }

  /// The directives of a `StyleBox` shown through `DisplayForm` style its
  /// content; a bare color used to be typeset as content of its own, which
  /// dropped the color from the line.
  #[test]
  fn style_box_line_of_a_column_keeps_its_bare_color() {
    clear_state();
    let svg = interpret(
      r#"ExportString[Column[{DisplayForm[RowBox[{"a ", StyleBox["b", RGBColor[1, 0, 0]], StyleBox["c", Bold]}]]}, Left], "SVG"]"#,
    )
    .unwrap();
    assert!(
      svg.contains(r#"<tspan fill="rgb(255,0,0)">b</tspan>"#),
      "{svg}"
    );
    assert!(
      svg.contains(r#"<tspan font-weight="bold">c</tspan>"#),
      "{svg}"
    );
  }

  /// The same inside a two-dimensional box, which is laid out box by box.
  #[test]
  fn style_box_in_a_fraction_keeps_its_bare_color() {
    clear_state();
    let svg = interpret(
      r#"ExportString[DisplayForm[FractionBox[StyleBox["b", RGBColor[0, 0, 1]], "c"]], "SVG"]"#,
    )
    .unwrap();
    assert!(svg.contains("rgb(0,0,255)"), "{svg}");
  }
}
