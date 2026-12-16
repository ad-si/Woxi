use super::*;

mod chemical_data_tests {
  use super::*;

  // PubChem's atom order, bond list and depiction coordinates, as
  // wolframscript reports them.
  #[test]
  fn caffeine_structure_matches_pubchem_order() {
    clear_state();
    assert_eq!(
      interpret(r#"ChemicalData["Caffeine", "VertexTypes"]"#).unwrap(),
      "{O, O, N, N, N, N, C, C, C, C, C, C, C, C, H, H, H, H, H, H, H, H, H, H}"
    );
    assert_eq!(
      interpret(r#"ChemicalData["Caffeine", "EdgeRules"][[;; 5]]"#).unwrap(),
      "{1 -> 9, 2 -> 10, 3 -> 8, 3 -> 10, 3 -> 12}"
    );
    assert_eq!(
      interpret(r#"ChemicalData["Caffeine", "EdgeTypes"][[;; 3]]"#).unwrap(),
      "{Double, Double, Single}"
    );
    assert_eq!(
      interpret(r#"ChemicalData["Caffeine", "VertexCoordinates"][[;; 2]]"#)
        .unwrap(),
      "{{373.21, 200.}, {200., -100.}}"
    );
  }

  #[test]
  fn names_and_tallies() {
    clear_state();
    assert_eq!(
      interpret(r#"ChemicalData["Caffeine", "Name"]"#).unwrap(),
      "caffeine"
    );
    assert_eq!(
      interpret(r#"ChemicalData["Caffeine", "ElementTally"]"#).unwrap(),
      "{{C, 8}, {H, 10}, {N, 4}, {O, 2}}"
    );
    assert_eq!(
      interpret(r#"ChemicalData[Entity["Chemical", "Butane"], "SMILES"]"#)
        .unwrap(),
      "CCCC"
    );
    assert_eq!(
      interpret(
        r#"ChemicalData["Butane", "CompoundFormulaDisplay"] ===
           Style[Row[{Subscript["C", 4], Subscript["H", 10]}],
             ScriptBaselineShifts -> {0.5, 0.75}]"#
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(r#"Head[ChemicalData["Butane", "MolecularMass"]]"#).unwrap(),
      "Quantity"
    );
  }

  #[test]
  fn drawings_are_symbolic_graphics() {
    clear_state();
    assert_eq!(
      interpret(
        r#"Head /@ {ChemicalData["Water", "MoleculePlot"],
           ChemicalData["Water", "SpaceFillingMoleculePlot"],
           ChemicalData["Water", "StructureDiagram"], ChemicalData["Water"]}"#
      )
      .unwrap(),
      "{Graphics3D, Graphics3D, Graphics, Graphics}"
    );
    // One sphere per atom in the ball-and-stick plot.
    assert_eq!(
      interpret(
        r#"Length[Cases[ChemicalData["Water", "MoleculePlot"], _Sphere,
           Infinity]]"#
      )
      .unwrap(),
      "3"
    );
  }

  // Amino acids such as phenylalanine are part of the bundled table.
  #[test]
  fn phenylalanine_is_known() {
    clear_state();
    assert_eq!(
      interpret(
        r#"{ChemicalData["Phenylalanine", "Name"],
           ChemicalData["Phenylalanine", "ElementTally"],
           Head /@ {ChemicalData["Phenylalanine", "StructureDiagram"],
             ChemicalData["Phenylalanine", "MoleculePlot"]}}"#
      )
      .unwrap(),
      "{phenylalanine, {{C, 9}, {H, 11}, {N, 1}, {O, 2}}, {Graphics, Graphics3D}}"
    );
  }

  // Simple amino acids and polyols that Demonstrations compare side by side.
  // Compounds with stereocenters or stereo double bonds are the natural
  // stereoisomers (as in Wolfram's ChemicalData), which have a 3-D
  // conformer, so their molecule plots are drawn instead of being Missing.
  #[test]
  fn stereoisomers_have_molecule_plots() {
    clear_state();
    assert_eq!(
      interpret(
        r#"Head[ChemicalData[#, "MoleculePlot"]] & /@
           {"Amygdalin", "Beta-Carotene", "Cholesterol", "Norethindrone",
            "Strychnine", "Testosterone"}"#
      )
      .unwrap(),
      "{Graphics3D, Graphics3D, Graphics3D, Graphics3D, Graphics3D, Graphics3D}"
    );
    assert_eq!(
      interpret(
        r#"Length /@ {ChemicalData["Cholesterol", "AtomPositions"],
           ChemicalData["Cholesterol", "VertexTypes"]}"#
      )
      .unwrap(),
      "{74, 74}"
    );
    assert_eq!(
      interpret(r#"ChemicalData["Cholesterol", "ElementTally"]"#).unwrap(),
      "{{C, 27}, {H, 46}, {O, 1}}"
    );
  }

  #[test]
  fn glycine_and_glycerol_are_known() {
    clear_state();
    assert_eq!(
      interpret(r#"ChemicalData["Glycine", "VertexTypes"]"#).unwrap(),
      "{O, O, N, C, C, H, H, H, H, H}"
    );
    assert_eq!(
      interpret(r#"ChemicalData["Glycine", "Name"]"#).unwrap(),
      "glycine"
    );
    assert_eq!(
      interpret(r#"ChemicalData["Glycerol", "VertexTypes"]"#).unwrap(),
      "{O, O, O, C, C, C, H, H, H, H, H, H, H, H}"
    );
    assert_eq!(
      interpret(r#"ChemicalData["Glycerol", "ElementTally"]"#).unwrap(),
      "{{C, 3}, {H, 8}, {O, 3}}"
    );
    assert_eq!(
      interpret(
        r#"Head /@ {ChemicalData["Glycine", "MoleculePlot"],
           ChemicalData["Glycerol", "MoleculePlot"]}"#
      )
      .unwrap(),
      "{Graphics3D, Graphics3D}"
    );
  }

  #[test]
  fn unknown_compound_stays_unevaluated() {
    clear_state();
    assert_eq!(
      interpret(r#"ChemicalData["NoSuchCompound", "Name"]"#).unwrap(),
      "ChemicalData[NoSuchCompound, Name]"
    );
  }

  #[test]
  fn unknown_property_stays_unevaluated() {
    clear_state();
    assert_eq!(
      interpret(r#"ChemicalData["Water", "NoSuchProperty"]"#).unwrap(),
      "ChemicalData[Water, NoSuchProperty]"
    );
  }
}
