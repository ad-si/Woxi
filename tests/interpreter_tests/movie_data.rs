use super::*;

mod movie_data_tests {
  use super::*;

  #[test]
  fn person_name_ignores_the_entity_hash_suffix() {
    clear_state();
    assert_eq!(
      interpret(r#"Entity["Person", "MiaFarrow::w9583"]["Name"]"#).unwrap(),
      "Mia Farrow"
    );
    assert_eq!(
      interpret(r#"EntityValue[Entity["Person", "MerylStreep"], "Name"]"#)
        .unwrap(),
      "Meryl Streep"
    );
  }

  #[test]
  fn movie_appearances_are_movie_entities() {
    clear_state();
    assert_eq!(
      interpret(
        r#"Union[Head /@ Entity["Person", "WoodyAllen::x224g"]["MovieAppearances"]]"#
      )
      .unwrap(),
      "{Entity}"
    );
    assert_eq!(
      interpret(
        r#"Union[First /@ Entity["Person", "KevinBacon"]["MovieAppearances"]]"#
      )
      .unwrap(),
      "{Movie}"
    );
    assert_eq!(
      interpret(
        r#"Length[Entity["Person", "RobertDeNiro"]["MovieAppearances"]] > 50"#
      )
      .unwrap(),
      "True"
    );
  }

  /// Films two people both appear in are found by intersecting their
  /// appearances and named through `Through`.
  #[test]
  fn shared_films_of_two_actors() {
    clear_state();
    assert_eq!(
      interpret(
        r#"shared = Intersection[Entity["Person", "MiaFarrow::w9583"]["MovieAppearances"], Entity["Person", "WoodyAllen::x224g"]["MovieAppearances"]]; SubsetQ[Through[shared["Name"]], {"Zelig", "Hannah and Her Sisters"}]"#
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        r#"Intersection[Entity["Person", "EmmaWatson"]["MovieAppearances"], Entity["Person", "ClintEastwood"]["MovieAppearances"]]"#
      )
      .unwrap(),
      "{}"
    );
  }

  #[test]
  fn movie_entity_properties() {
    clear_state();
    assert_eq!(
      interpret(
        r#"m = SelectFirst[Entity["Person", "MiaFarrow"]["MovieAppearances"], #["Name"] == "Zelig" &]; {m["Title"], m["Image"]}"#
      )
      .unwrap(),
      "{Zelig, Missing[NotAvailable]}"
    );
  }

  #[test]
  fn unknown_property_and_unknown_person() {
    clear_state();
    assert_eq!(
      interpret(r#"Entity["Person", "MiaFarrow"]["NoSuchProperty"]"#).unwrap(),
      "Missing[NotAvailable]"
    );
    assert_eq!(
      interpret(r#"Entity["Person", "NoSuchPersonAtAll"]["Name"]"#).unwrap(),
      "Missing[UnknownType, Person]"
    );
    assert_eq!(
      interpret(r#"Entity["Movie", "NoSuchFilm::zz"]["Name"]"#).unwrap(),
      "Missing[UnknownType, Movie]"
    );
  }

  #[test]
  fn registered_person_store_takes_precedence() {
    clear_state();
    assert_eq!(
      interpret(
        r#"EntityRegister[EntityStore["Person" -> <|"Entities" -> <|"MiaFarrow" -> <|"Name" -> "custom"|>|>|>]]; r = Entity["Person", "MiaFarrow"]["Name"]; EntityUnregister["Person"]; r"#
      )
      .unwrap(),
      "custom"
    );
  }

  /// A film typesets as the FrontEnd's entity icon showing its title.
  #[test]
  fn movie_entity_typesets_with_its_title() {
    clear_state();
    let svg = interpret(
      r#"ExportString[Row[Select[Entity["Person", "MiaFarrow"]["MovieAppearances"], #["Name"] == "Zelig" &]], "SVG"]"#,
    )
    .unwrap();
    assert!(svg.contains(">Zelig<"), "{svg}");
    assert!(!svg.contains("Movie"), "{svg}");
  }
}
