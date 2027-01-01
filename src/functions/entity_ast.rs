//! AST-native entity store functions.
//!
//! Implements EntityStore, EntityRegister, EntityUnregister, EntityValue,
//! EntityList, EntityProperties, EntityStores, EntityClassList, CanonicalName, and Entity
//! property access.

use super::*;

/// Registered entity stores: each store maps type_name -> EntityTypeData
#[derive(Clone, Debug)]
pub struct EntityTypeData {
  /// entity_name -> { property_name -> value }
  pub entities: Vec<(String, Vec<(String, Expr)>)>,
  /// property_name -> property metadata (currently just marker)
  pub properties: Vec<String>,
  /// entity_class_name -> list of entity names
  pub entity_classes: Vec<(String, Vec<String>)>,
  /// property_name -> DefaultFunction (an Expr, typically a Function/anonymous fn)
  pub computed_properties: Vec<(String, Expr)>,
}

thread_local! {
    /// Stack of registered entity stores.
    /// Each store is a Vec of (type_name, EntityTypeData).
    pub static ENTITY_STORES: crate::epoch::EpochCell<Vec<Vec<(String, EntityTypeData)>>> = const { crate::epoch::EpochCell::new(Vec::new()) };
}

/// Display labels of entities, as `(type, name) -> (label, type description)`.
///
/// A notebook stores an entity as the FrontEnd's icon
/// `TemplateBox[{"\"Mars\"", RowBox[…], "\"Entity[…]\"", "\"planet\""},
/// "Entity"]`, which carries the name the entity is displayed under. That
/// name is kept here so the entity is still typeset by it once the cell's
/// source has been reduced to the plain `Entity[…]` expression — including
/// for an entity type Woxi has no data for.
///
/// The labels are display metadata read while a notebook is parsed, which
/// may happen on another thread than the evaluation that typesets them, so
/// the table is shared by the whole process.
static ENTITY_LABELS: std::sync::LazyLock<
  std::sync::Mutex<
    std::collections::HashMap<(String, String), (String, String)>,
  >,
> = std::sync::LazyLock::new(Default::default);

/// Remember the `label` (and the `description` of its type) that
/// `Entity[type_name, entity_name]` is displayed under.
pub fn register_entity_label(
  type_name: &str,
  entity_name: &str,
  label: &str,
  description: &str,
) {
  if let Ok(mut labels) = ENTITY_LABELS.lock() {
    labels.insert(
      (type_name.to_string(), entity_name.to_string()),
      (label.to_string(), description.to_string()),
    );
  }
}

/// The key an entity's canonical name is stored under in `ENTITY_LABELS`: a
/// string name as itself, any other name (e.g. the `{city, region, country}`
/// list of a city) as its `InputForm`, marked so it can't collide with a
/// string that spells the same text.
fn entity_name_key(entity_name: &Expr) -> String {
  match entity_name {
    Expr::String(s) => s.clone(),
    other => format!("\u{0}{}", crate::syntax::expr_to_string(other)),
  }
}

/// [`register_entity_label`] for an entity whose canonical name is any
/// expression, such as `Entity["City", {"Paris", "IleDeFrance", "France"}]`.
pub fn register_entity_expr_label(
  type_name: &str,
  entity_name: &Expr,
  label: &str,
  description: &str,
) {
  register_entity_label(
    type_name,
    &entity_name_key(entity_name),
    label,
    description,
  );
}

/// The `(label, type description)` a notebook displayed `entity` under, if
/// it is an `Entity["type", name]` some parsed notebook showed as an icon;
/// otherwise, for a country of the bundled knowledge base, its common name.
pub fn entity_label(entity: &Expr) -> Option<(String, String)> {
  let Expr::FunctionCall { name, args } = entity else {
    return None;
  };
  if name != "Entity" || args.len() != 2 {
    return None;
  }
  let Expr::String(type_name) = &args[0] else {
    return None;
  };
  let registered = ENTITY_LABELS
    .lock()
    .ok()?
    .get(&(type_name.clone(), entity_name_key(&args[1])))
    .cloned();
  registered.or_else(|| builtin_entity_label(type_name, &args[1]))
}

/// The label of an entity of a type Woxi has built-in data for: a country
/// (`Entity["Country", "UnitedStates"]`) is displayed under its common name
/// ("United States"), as the FrontEnd does.
fn builtin_entity_label(
  type_name: &str,
  name: &Expr,
) -> Option<(String, String)> {
  let Expr::String(name) = name else {
    return None;
  };
  match type_name {
    "Country" => crate::functions::country_data::record_display_name(name)
      .map(|label| (label.to_string(), "country".to_string())),
    _ => None,
  }
}

/// Parse an EntityStore expression and return the internal representation.
/// Valid forms:
///   EntityStore[{type1 -> <|...|>, type2 -> <|...|>, ...}]
///   EntityStore["type" -> <|...|>]  (single type shorthand)
/// Returns the normalized EntityStore expression.
pub fn entity_store_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("EntityStore", args));
  }

  // Parse the list of type -> data rules
  // Accept either a List of rules or a single Rule
  let type_rules: Vec<&Expr> = match &args[0] {
    Expr::List(items) => items.iter().collect(),
    // Single rule: "Type" -> <|...|>
    Expr::Rule { .. } | Expr::RuleDelayed { .. } => vec![&args[0]],
    Expr::FunctionCall { name, args: fargs }
      if (name == "Rule" || name == "RuleDelayed") && fargs.len() == 2 =>
    {
      vec![&args[0]]
    }
    _ => {
      return Ok(unevaluated("EntityStore", args));
    }
  };

  let mut types_assoc: Vec<(Expr, Expr)> = Vec::new();

  for rule in &type_rules {
    let Some((type_name, type_data)) = extract_rule(rule) else {
      return Ok(unevaluated("EntityStore", args));
    };

    let type_name_str = match &type_name {
      Expr::String(s) => s.clone(),
      _ => expr_to_string(&type_name),
    };

    // type_data should be an Association with "Entities" and "Properties" keys
    match &type_data {
      Expr::Association(_) => {}
      _ => {
        return Ok(unevaluated("EntityStore", args));
      }
    }

    types_assoc.push((Expr::String(type_name_str), type_data));
  }

  // Build the normalized form: EntityStore[<|Types -> <|...|>|>]
  let types_inner = Expr::Association(types_assoc);
  let outer = Expr::Association(vec![(str_expr("Types"), types_inner)]);

  Ok(call1("EntityStore", outer))
}

/// Parse entity type data from an association.
/// Expected keys: "Entities" -> <|name -> <|prop -> val, ...|>, ...|>,
///                "Properties" -> <|propName -> <|"DefaultFunction" -> fn|>, ...|>
///                "EntityClasses" -> <|className -> <|"Entities" -> {name1, name2}|>, ...|>
fn parse_entity_type_data(data: &Expr) -> Option<EntityTypeData> {
  let Expr::Association(pairs) = data else {
    return None;
  };

  let mut entities: Vec<(String, Vec<(String, Expr)>)> = Vec::new();
  let mut properties: Vec<String> = Vec::new();
  let mut entity_classes: Vec<(String, Vec<String>)> = Vec::new();
  let mut computed_properties: Vec<(String, Expr)> = Vec::new();

  for (key, value) in pairs {
    let key_str = match key {
      Expr::String(s) => s.clone(),
      _ => expr_to_string(key),
    };

    match key_str.as_str() {
      "Entities" => {
        if let Expr::Association(entity_pairs) = value {
          for (ename, edata) in entity_pairs {
            let entity_name = match ename {
              Expr::String(s) => s.clone(),
              _ => expr_to_string(ename),
            };
            let mut props = Vec::new();
            if let Expr::Association(prop_pairs) = edata {
              for (pname, pval) in prop_pairs {
                let prop_name = match pname {
                  Expr::String(s) => s.clone(),
                  _ => expr_to_string(pname),
                };
                props.push((prop_name, pval.clone()));
              }
            }
            entities.push((entity_name, props));
          }
        }
      }
      "Properties" => {
        if let Expr::Association(prop_pairs) = value {
          for (pname, pval) in prop_pairs {
            let prop_name = match pname {
              Expr::String(s) => s.clone(),
              _ => expr_to_string(pname),
            };
            properties.push(prop_name.clone());
            // Check for DefaultFunction in the property metadata
            if let Expr::Association(meta_pairs) = pval {
              for (mk, mv) in meta_pairs {
                let mk_str = match mk {
                  Expr::String(s) => s.clone(),
                  _ => expr_to_string(mk),
                };
                if mk_str == "DefaultFunction" {
                  computed_properties.push((prop_name.clone(), mv.clone()));
                }
              }
            }
          }
        }
      }
      "EntityClasses" => {
        if let Expr::Association(class_pairs) = value {
          for (cname, cdata) in class_pairs {
            let class_name = match cname {
              Expr::String(s) => s.clone(),
              _ => expr_to_string(cname),
            };
            let mut members = Vec::new();
            // cdata should be <|"Entities" -> {"name1", "name2"}|>
            if let Expr::Association(class_meta) = cdata {
              for (cmk, cmv) in class_meta {
                let cmk_str = match cmk {
                  Expr::String(s) => s.clone(),
                  _ => expr_to_string(cmk),
                };
                if cmk_str == "Entities"
                  && let Expr::List(items) = cmv
                {
                  for item in items {
                    let name = match item {
                      Expr::String(s) => s.clone(),
                      _ => expr_to_string(item),
                    };
                    members.push(name);
                  }
                }
              }
            }
            entity_classes.push((class_name, members));
          }
        }
      }
      _ => {
        // Ignore other keys for now (Label, LabelPlural, etc.)
      }
    }
  }

  Some(EntityTypeData {
    entities,
    properties,
    entity_classes,
    computed_properties,
  })
}

/// EntityRegister[store] — register an entity store.
/// Returns a list of type names that were registered.
/// `EntityRegister::invstore`, leaving the call unevaluated.
fn invalid_store(args: &[Expr]) -> Expr {
  crate::emit_message(&crate::syntax::format_message_with_expr(
    "EntityRegister::invstore: ",
    &args[0],
    " is not a valid entity store.",
  ));
  unevaluated("EntityRegister", args)
}

pub fn entity_register_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("EntityRegister", args));
  }

  let store = &args[0];

  // Must be EntityStore[<|Types -> <|...|>|>]
  let types_data = match store {
    Expr::FunctionCall { name, args }
      if name == "EntityStore" && args.len() == 1 =>
    {
      match &args[0] {
        Expr::Association(outer_pairs) => {
          // Find the "Types" key
          let mut types_assoc = None;
          for (k, v) in outer_pairs {
            let key_str = match k {
              Expr::String(s) => s.clone(),
              _ => expr_to_string(k),
            };
            if key_str == "Types" {
              types_assoc = Some(v);
              break;
            }
          }
          match types_assoc {
            Some(Expr::Association(type_pairs)) => type_pairs.clone(),
            _ => {
              return Ok(invalid_store(args));
            }
          }
        }
        _ => {
          return Ok(invalid_store(args));
        }
      }
    }
    _ => {
      return Ok(invalid_store(args));
    }
  };

  let mut store_types: Vec<(String, EntityTypeData)> = Vec::new();
  let mut type_names: Vec<Expr> = Vec::new();

  for (type_key, type_val) in &types_data {
    let type_name = match type_key {
      Expr::String(s) => s.clone(),
      _ => expr_to_string(type_key),
    };

    if let Some(data) = parse_entity_type_data(type_val) {
      type_names.push(Expr::String(type_name.clone()));
      store_types.push((type_name, data));
    }
  }

  ENTITY_STORES.with(|stores| {
    stores.borrow_mut().push(store_types);
  });

  type_names.sort_by(|a, b| {
    let a_str = match a {
      Expr::String(s) => s.as_str(),
      _ => "",
    };
    let b_str = match b {
      Expr::String(s) => s.as_str(),
      _ => "",
    };
    a_str.cmp(b_str)
  });

  Ok(Expr::List(type_names.into()))
}

/// EntityUnregister["type"] — unregister the first store containing that type.
pub fn entity_unregister_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("EntityUnregister", args));
  }

  match &args[0] {
    Expr::String(type_name) => {
      ENTITY_STORES.with(|stores| {
        let mut stores = stores.borrow_mut();
        // Find the first store that contains this type and remove it
        if let Some(idx) = stores
          .iter()
          .position(|store| store.iter().any(|(name, _)| name == type_name))
        {
          stores.remove(idx);
        }
      });
      Ok(null_expr())
    }
    // Anything else names no store: there is nothing to remove.
    _ => Ok(null_expr()),
  }
}

/// EntityStores[] — return a list of all registered entity stores.
pub fn entity_stores_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if !args.is_empty() {
    return Ok(unevaluated("EntityStores", args));
  }

  let stores = ENTITY_STORES.with(|stores| {
    let stores = stores.borrow();
    stores
      .iter()
      .map(|store| {
        // Reconstruct EntityStore[<|Types -> <|...|>|>]
        let type_pairs: Vec<(Expr, Expr)> = store
          .iter()
          .map(|(type_name, data)| {
            let entities_assoc = Expr::Association(
              data
                .entities
                .iter()
                .map(|(ename, props)| {
                  let prop_assoc = Expr::Association(
                    props
                      .iter()
                      .map(|(pname, pval)| {
                        (Expr::String(pname.clone()), pval.clone())
                      })
                      .collect(),
                  );
                  (Expr::String(ename.clone()), prop_assoc)
                })
                .collect(),
            );
            let properties_assoc = Expr::Association(
              data
                .properties
                .iter()
                .map(|pname| {
                  (Expr::String(pname.clone()), Expr::Association(vec![]))
                })
                .collect(),
            );
            let type_data = Expr::Association(vec![
              (str_expr("Entities"), entities_assoc),
              (str_expr("Properties"), properties_assoc),
            ]);
            (Expr::String(type_name.clone()), type_data)
          })
          .collect();
        let types_inner = Expr::Association(type_pairs);
        let outer = Expr::Association(vec![(str_expr("Types"), types_inner)]);
        call1("EntityStore", outer)
      })
      .collect::<Vec<_>>()
  });

  Ok(Expr::List(stores.into()))
}

/// Look up an entity's property value from registered stores.
fn lookup_entity_property(
  type_name: &str,
  entity_name: &str,
  property: &str,
) -> Option<Expr> {
  ENTITY_STORES.with(|stores| {
    let stores = stores.borrow();
    for store in stores.iter() {
      for (tname, data) in store {
        if tname == type_name {
          for (ename, props) in &data.entities {
            if ename == entity_name {
              // First check explicit properties
              for (pname, pval) in props {
                if pname == property {
                  return Some(pval.clone());
                }
              }
              // Then check computed properties (DefaultFunction)
              for (cpname, func) in &data.computed_properties {
                if cpname == property {
                  // Build an association of entity properties for the function argument
                  let entity_assoc = Expr::Association(
                    props
                      .iter()
                      .map(|(k, v)| (Expr::String(k.clone()), v.clone()))
                      .collect(),
                  );
                  // Apply the function: func[entity_assoc]
                  // We return a marker so the caller can evaluate it
                  return Some(call(
                    "__entity_computed__",
                    vec![func.clone(), entity_assoc],
                  ));
                }
              }
              // Entity found but property missing
              return Some(call1("Missing", str_expr("NotAvailable")));
            }
          }
        }
      }
    }
    None
  })
}

/// Check if a type is registered
fn is_type_registered(type_name: &str) -> bool {
  ENTITY_STORES.with(|stores| {
    let stores = stores.borrow();
    stores
      .iter()
      .any(|store| store.iter().any(|(name, _)| name == type_name))
  })
}

/// The `(type, name)` an `Entity["type", name]` refers to. An
/// `EntityInstance[entity, amount]` refers to the same entity, so it
/// resolves through it.
fn entity_type_and_name(entity: &Expr) -> Option<(String, String)> {
  let Expr::FunctionCall { name, args } = entity else {
    return None;
  };
  match name.as_str() {
    "Entity" if args.len() == 2 => {
      let part = |e: &Expr| match e {
        Expr::String(s) => s.clone(),
        _ => expr_to_string(e),
      };
      Some((part(&args[0]), part(&args[1])))
    }
    "EntityInstance" if !args.is_empty() => entity_type_and_name(&args[0]),
    _ => None,
  }
}

/// The name of a property given as `"name"` or `EntityProperty[type, "name"]`.
fn entity_property_name(property: &Expr) -> Option<String> {
  match property {
    Expr::String(s) => Some(s.clone()),
    Expr::FunctionCall { name, args }
      if name == "EntityProperty" && args.len() >= 2 =>
    {
      Some(match &args[1] {
        Expr::String(s) => s.clone(),
        _ => expr_to_string(&args[1]),
      })
    }
    _ => None,
  }
}

/// The qualifiers of an `EntityProperty[type, name, qualifiers]`, a rule or a
/// list of rules (`{"Date" -> date}`), as `(name, value)` pairs.
fn entity_property_qualifiers(property: &Expr) -> Option<Vec<(String, Expr)>> {
  let Expr::FunctionCall { name, args } = property else {
    return Some(Vec::new());
  };
  if name != "EntityProperty" {
    return Some(Vec::new());
  }
  let rules: Vec<&Expr> = args[2..]
    .iter()
    .flat_map(|a| match a {
      Expr::List(items) => items.iter().collect::<Vec<_>>(),
      other => vec![other],
    })
    .collect();
  rules
    .into_iter()
    .map(|rule| {
      let (name, value) = match rule {
        Expr::Rule {
          pattern,
          replacement,
        } => (pattern.as_ref(), replacement.as_ref()),
        Expr::FunctionCall { name, args }
          if name == "Rule" && args.len() == 2 =>
        {
          (&args[0], &args[1])
        }
        _ => return None,
      };
      let Expr::String(name) = name else {
        return None;
      };
      Some((name.clone(), value.clone()))
    })
    .collect()
}

/// The value of a property of a built-in entity under `qualifiers`: a
/// qualifier must never be dropped, as the value without it answers another
/// question. `None` for a qualifier value that cannot be read.
fn qualified_property_value(
  type_name: &str,
  entity_name: &str,
  property: &str,
  qualifiers: &[(String, Expr)],
) -> Result<Option<Expr>, InterpreterError> {
  let dated = matches!(qualifiers, [(name, _)] if name == "Date");
  if dated && type_name == "Planet" && property == "HelioCoordinates" {
    return Ok(
      crate::functions::astronomy_ast::planet_helio_coordinates_at(
        entity_name,
        &qualifiers[0].1,
      ),
    );
  }
  let value = resolve_entity_lookup(type_name, entity_name, property)?;
  if matches!(&value, Expr::FunctionCall { name, args }
    if name == "Missing"
      && matches!(args.first(), Some(Expr::String(s)) if s == "UnknownType"))
  {
    return Ok(Some(value));
  }
  // The local country data are the current figures only.
  if dated
    && type_name == "Country"
    && (crate::functions::math_ast::try_eval_to_f64(&value).is_some()
      || matches!(&value, Expr::FunctionCall { name, .. } if name == "Quantity"))
  {
    return Ok(Some(call("Missing", vec![str_expr("NotAvailable")])));
  }
  let rules: Vec<Expr> = qualifiers
    .iter()
    .map(|(name, value)| Expr::Rule {
      pattern: Box::new(Expr::String(name.clone())),
      replacement: Box::new(value.clone()),
    })
    .collect();
  Ok(Some(call(
    "Missing",
    vec![
      str_expr("UnknownProperty"),
      Expr::List(
        vec![
          str_expr(type_name),
          str_expr(property),
          Expr::List(rules.into()),
        ]
        .into(),
      ),
    ],
  )))
}

/// The value of one property of one entity, or `None` when either is not
/// in a form EntityValue reads.
fn entity_property_value(
  entity: &Expr,
  property: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let Some((type_name, entity_name)) = entity_type_and_name(entity) else {
    return Ok(None);
  };
  let Some(prop_name) = entity_property_name(property) else {
    return Ok(None);
  };
  let Some(qualifiers) = entity_property_qualifiers(property) else {
    return Ok(None);
  };
  let is_instance = matches!(entity, Expr::FunctionCall { name, .. } if name == "EntityInstance");
  let value = if qualifiers.is_empty() || is_type_registered(&type_name) {
    resolve_entity_lookup(&type_name, &entity_name, &prop_name)?
  } else {
    match qualified_property_value(
      &type_name,
      &entity_name,
      &prop_name,
      &qualifiers,
    )? {
      Some(value) => value,
      None => return Ok(None),
    }
  };
  // Only a missing type answers the same for an instance (an amount of the
  // entity) as for the entity itself; a known value would have to be
  // scaled to the amount, which the local data cannot do.
  if is_instance
    && !matches!(&value, Expr::FunctionCall { name, args }
      if name == "Missing"
        && matches!(args.first(), Some(Expr::String(s)) if s == "UnknownType"))
  {
    return Ok(None);
  }
  Ok(Some(value))
}

/// EntityValue[entity, property] and related forms.
pub fn entity_value_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  match args.len() {
    2 => {
      let entity = &args[0];
      let property = &args[1];

      // EntityValue["type", "Properties"] — list properties for a type
      if let Expr::String(type_name) = entity
        && let Expr::String(prop_query) = property
      {
        if prop_query == "Properties" {
          return Ok(entity_properties_for_type(type_name));
        }
        if prop_query == "Entities" {
          return Ok(entity_list_for_type(type_name));
        }
        if prop_query == "EntityCount" {
          return Ok(entity_count_for_type(type_name));
        }
      }

      let entities: Vec<&Expr> = match entity {
        Expr::List(items) => items.iter().collect(),
        _ => vec![entity],
      };
      let properties: Vec<&Expr> = match property {
        Expr::List(items) => items.iter().collect(),
        _ => vec![property],
      };
      // Every entity × property pair must be readable, or the call stays
      // as written.
      let mut rows = Vec::with_capacity(entities.len());
      for e in &entities {
        let mut row = Vec::with_capacity(properties.len());
        for p in &properties {
          match entity_property_value(e, p)? {
            Some(v) => row.push(v),
            None => return Ok(unevaluated("EntityValue", args)),
          }
        }
        rows.push(row);
      }
      let row_expr = |row: Vec<Expr>| {
        if matches!(property, Expr::List(_)) {
          Expr::List(row.into())
        } else {
          row.into_iter().next().unwrap()
        }
      };
      if matches!(entity, Expr::List(_)) {
        Ok(Expr::List(
          rows.into_iter().map(row_expr).collect::<Vec<_>>().into(),
        ))
      } else {
        Ok(row_expr(rows.into_iter().next().unwrap()))
      }
    }
    // EntityValue[entities, properties, "PropertyAssociation" |
    // "EntityAssociation" | "EntityPropertyAssociation" |
    // "PropertyEntityAssociation"]
    3 => {
      let Expr::String(form) = &args[2] else {
        return Ok(unevaluated("EntityValue", args));
      };
      let entities: Vec<Expr> = match &args[0] {
        Expr::List(items) => items.to_vec(),
        e => vec![e.clone()],
      };
      let properties: Vec<Expr> = match &args[1] {
        Expr::List(items) => items.to_vec(),
        p => vec![p.clone()],
      };
      let mut values = Vec::with_capacity(entities.len());
      for e in &entities {
        let mut row = Vec::with_capacity(properties.len());
        for p in &properties {
          match entity_property_value(e, p)? {
            Some(v) => row.push(v),
            None => return Ok(unevaluated("EntityValue", args)),
          }
        }
        values.push(row);
      }
      let by_property = |row: &[Expr]| {
        Expr::Association(
          properties
            .iter()
            .cloned()
            .zip(row.iter().cloned())
            .collect(),
        )
      };
      let by_entity = |j: usize| {
        Expr::Association(
          entities
            .iter()
            .cloned()
            .zip(values.iter().map(|row| row[j].clone()))
            .collect(),
        )
      };
      let entity_list = matches!(&args[0], Expr::List(_));
      let property_list = matches!(&args[1], Expr::List(_));
      let result = match form.as_str() {
        "PropertyAssociation" => {
          if entity_list {
            Expr::List(
              values
                .iter()
                .map(|row| by_property(row))
                .collect::<Vec<_>>()
                .into(),
            )
          } else {
            by_property(&values[0])
          }
        }
        "EntityAssociation" => {
          if property_list {
            Expr::Association(
              entities
                .iter()
                .cloned()
                .zip(values.iter().map(|row| Expr::List(row.clone().into())))
                .collect(),
            )
          } else {
            by_entity(0)
          }
        }
        "EntityPropertyAssociation" => Expr::Association(
          entities
            .iter()
            .cloned()
            .zip(values.iter().map(|row| by_property(row)))
            .collect(),
        ),
        "PropertyEntityAssociation" => Expr::Association(
          properties
            .iter()
            .cloned()
            .enumerate()
            .map(|(j, p)| (p, by_entity(j)))
            .collect(),
        ),
        _ => return Ok(unevaluated("EntityValue", args)),
      };
      Ok(result)
    }
    _ => Ok(unevaluated("EntityValue", args)),
  }
}

/// Resolve an entity property lookup, evaluating computed properties if needed.
fn resolve_entity_lookup(
  type_name: &str,
  entity_name: &str,
  property: &str,
) -> Result<Expr, InterpreterError> {
  // Built-in Country/Element knowledge bases, used unless the user has
  // registered a custom EntityStore for that type (which then takes
  // precedence).
  if type_name == "Country"
    && !is_type_registered("Country")
    && let Some(val) =
      crate::functions::country_data::country_property(entity_name, property)
  {
    return Ok(val);
  }
  if matches!(type_name, "Planet" | "MinorPlanet")
    && !is_type_registered(type_name)
    && let Some(val) =
      crate::functions::astronomy_ast::solar_system_body_property(
        type_name,
        entity_name,
        property,
      )
  {
    return Ok(val);
  }
  if type_name == "Element"
    && !is_type_registered("Element")
    && let Some(val) =
      crate::functions::element_data::element_property(entity_name, property)
  {
    return Ok(val);
  }
  match lookup_entity_property(type_name, entity_name, property) {
    Some(
      ref val @ Expr::FunctionCall {
        ref name,
        args: ref comp_args,
      },
    ) if name == "__entity_computed__" && comp_args.len() == 2 => {
      let _ = val;
      // Evaluate the computed property: apply func to entity association
      let func_expr = Expr::CurriedCall {
        func: Box::new(comp_args[0].clone()),
        args: vec![comp_args[1].clone()],
      };
      crate::evaluator::evaluate_expr_to_expr(&func_expr)
    }
    Some(val) => Ok(val),
    None => Ok(call(
      "Missing",
      vec![str_expr("UnknownType"), str_expr(type_name)],
    )),
  }
}

/// EntityList["type"] — list all entities of a given type.
/// EntityList[Entity["type"]] — same.
/// EntityList[EntityClass["type", "class"]] — list entities in a class.
pub fn entity_list_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("EntityList", args));
  }

  match &args[0] {
    Expr::String(type_name) => Ok(entity_list_for_type(type_name)),
    Expr::FunctionCall { name, args: fargs }
      if name == "Entity" && fargs.len() == 1 =>
    {
      // EntityList[Entity["type"]] form
      let type_name = match &fargs[0] {
        Expr::String(s) => s.clone(),
        _ => expr_to_string(&fargs[0]),
      };
      Ok(entity_list_for_type(&type_name))
    }
    Expr::FunctionCall { name, args: fargs }
      if name == "EntityClass" && fargs.len() == 2 =>
    {
      // EntityList[EntityClass["type", "class"]] form
      let type_name = match &fargs[0] {
        Expr::String(s) => s.clone(),
        _ => expr_to_string(&fargs[0]),
      };
      let class_name = match &fargs[1] {
        Expr::String(s) => s.clone(),
        _ => expr_to_string(&fargs[1]),
      };
      Ok(entity_list_for_class(&type_name, &class_name))
    }
    _ => Ok(unevaluated("EntityList", args)),
  }
}

fn entity_list_for_type(type_name: &str) -> Expr {
  if !is_type_registered(type_name) {
    if type_name == "Country" {
      return Expr::List(
        crate::functions::country_data::country_entities().into(),
      );
    }
    if type_name == "Element" {
      return Expr::List(
        crate::functions::element_data::element_entities().into(),
      );
    }
    return call(
      "Missing",
      vec![str_expr("UnknownType"), str_expr(type_name)],
    );
  }

  let entities = ENTITY_STORES.with(|stores| {
    let stores = stores.borrow();
    let mut result = Vec::new();
    for store in stores.iter() {
      for (tname, data) in store {
        if tname == type_name {
          for (ename, _) in &data.entities {
            result.push(call(
              "Entity",
              vec![str_expr(type_name), Expr::String(ename.clone())],
            ));
          }
        }
      }
    }
    result
  });

  Expr::List(entities.into())
}

fn entity_list_for_class(type_name: &str, class_name: &str) -> Expr {
  if !is_type_registered(type_name) {
    return call(
      "Missing",
      vec![str_expr("UnknownType"), str_expr(type_name)],
    );
  }

  let entities = ENTITY_STORES.with(|stores| {
    let stores = stores.borrow();
    let mut result = Vec::new();
    for store in stores.iter() {
      for (tname, data) in store {
        if tname == type_name {
          for (cname, members) in &data.entity_classes {
            if cname == class_name {
              for member in members {
                result.push(call(
                  "Entity",
                  vec![str_expr(type_name), Expr::String(member.clone())],
                ));
              }
            }
          }
        }
      }
    }
    result
  });

  Expr::List(entities.into())
}

fn entity_count_for_type(type_name: &str) -> Expr {
  if !is_type_registered(type_name) {
    if type_name == "Country" {
      return Expr::Integer(
        crate::functions::country_data::country_entities().len() as i128,
      );
    }
    if type_name == "Element" {
      return Expr::Integer(
        crate::functions::element_data::element_entities().len() as i128,
      );
    }
    return call(
      "Missing",
      vec![str_expr("UnknownType"), str_expr(type_name)],
    );
  }

  let count = ENTITY_STORES.with(|stores| {
    let stores = stores.borrow();
    let mut count = 0i128;
    for store in stores.iter() {
      for (tname, data) in store {
        if tname == type_name {
          count += data.entities.len() as i128;
        }
      }
    }
    count
  });

  Expr::Integer(count)
}

/// EntityClassList["type"] — list all entity classes for a given type.
pub fn entity_class_list_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("EntityClassList", args));
  }

  let type_name = match &args[0] {
    Expr::String(s) => s.clone(),
    _ => {
      return Ok(unevaluated("EntityClassList", args));
    }
  };

  if !is_type_registered(&type_name) {
    return Ok(call(
      "Missing",
      vec![str_expr("UnknownType"), Expr::String(type_name)],
    ));
  }

  let classes = ENTITY_STORES.with(|stores| {
    let stores = stores.borrow();
    let mut class_names = Vec::new();
    for store in stores.iter() {
      for (tname, data) in store {
        if tname == &type_name {
          for (cname, _) in &data.entity_classes {
            class_names.push(cname.clone());
          }
        }
      }
    }
    class_names.sort();
    class_names
      .into_iter()
      .map(|cname| {
        call(
          "EntityClass",
          vec![Expr::String(type_name.clone()), Expr::String(cname)],
        )
      })
      .collect::<Vec<_>>()
  });

  Ok(Expr::List(classes.into()))
}

/// CanonicalName[entity] — the standard name of an `Entity`, `EntityClass`,
/// `EntityProperty` or `EntityPropertyClass`: its second argument, as is
/// (a string, or the list of strings a qualified name like
/// `Entity["City", {"Champaign", "Illinois", "UnitedStates"}]` uses).
/// Lists of such objects are mapped over, at any depth; anything else
/// stays unevaluated.
pub fn canonical_name_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  fn name_of(expr: &Expr) -> Option<Expr> {
    match expr {
      Expr::FunctionCall { name, args }
        if args.len() >= 2
          && matches!(
            name.as_str(),
            "Entity" | "EntityClass" | "EntityProperty" | "EntityPropertyClass"
          ) =>
      {
        Some(args[1].clone())
      }
      Expr::List(items) => items
        .iter()
        .map(name_of)
        .collect::<Option<Vec<_>>>()
        .map(|names| Expr::List(names.into())),
      _ => None,
    }
  }
  match args {
    // A list holding anything but entities is mapped over.
    [Expr::List(items)] if name_of(&args[0]).is_none() => Ok(Expr::List(
      items
        .iter()
        .map(|item| canonical_name_ast(std::slice::from_ref(item)))
        .collect::<Result<_, _>>()?,
    )),
    [arg] => Ok(name_of(arg).unwrap_or_else(|| {
      // Something that is no entity at all: `::noent`.
      let entity_like = matches!(arg, Expr::FunctionCall { name, .. }
        if name.starts_with("Entity"));
      if !entity_like {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "CanonicalName::noent: ",
          arg,
          " is not an entity.",
        ));
      }
      unevaluated("CanonicalName", args)
    })),
    _ => Ok(unevaluated("CanonicalName", args)),
  }
}

/// EntityProperties["type"] — list all properties for a given type.
pub fn entity_properties_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("EntityProperties", args));
  }

  match &args[0] {
    Expr::String(type_name) => Ok(entity_properties_for_type(type_name)),
    _ => Ok(unevaluated("EntityProperties", args)),
  }
}

fn entity_properties_for_type(type_name: &str) -> Expr {
  if !is_type_registered(type_name) {
    return call(
      "Missing",
      vec![str_expr("UnknownType"), str_expr(type_name)],
    );
  }

  let properties = ENTITY_STORES.with(|stores| {
    let stores = stores.borrow();
    let mut seen = std::collections::BTreeSet::new();
    for store in stores.iter() {
      for (tname, data) in store {
        if tname == type_name {
          for prop_name in &data.properties {
            seen.insert(prop_name.clone());
          }
        }
      }
    }
    seen
      .into_iter()
      .map(|prop_name| {
        call(
          "EntityProperty",
          vec![str_expr(type_name), Expr::String(prop_name)],
        )
      })
      .collect::<Vec<_>>()
  });

  Expr::List(properties.into())
}

/// Handle Entity["type", "name"]["property"] — property access via curried call.
pub fn entity_property_access(
  entity_args: &[Expr],
  access_args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if entity_args.len() != 2 || access_args.len() != 1 {
    return Ok(Expr::CurriedCall {
      func: Box::new(unevaluated("Entity", entity_args)),
      args: access_args.to_vec(),
    });
  }

  let entity = unevaluated("Entity", entity_args);
  Ok(match entity_property_value(&entity, &access_args[0])? {
    Some(value) => value,
    None => Expr::CurriedCall {
      func: Box::new(entity),
      args: access_args.to_vec(),
    },
  })
}

/// Handle EntityStore[...][Entity["type", "name"], "property"] — callable store form.
pub fn entity_store_property_access(
  store_args: &[Expr],
  call_args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if call_args.len() != 2 {
    return Ok(Expr::CurriedCall {
      func: Box::new(unevaluated("EntityStore", store_args)),
      args: call_args.to_vec(),
    });
  }

  // Extract Entity["type", "name"] from first arg
  let (type_name, entity_name) = match &call_args[0] {
    Expr::FunctionCall {
      name,
      args: entity_args,
    } if name == "Entity" && entity_args.len() == 2 => {
      let tn = match &entity_args[0] {
        Expr::String(s) => s.clone(),
        _ => expr_to_string(&entity_args[0]),
      };
      let en = match &entity_args[1] {
        Expr::String(s) => s.clone(),
        _ => expr_to_string(&entity_args[1]),
      };
      (tn, en)
    }
    _ => {
      return Ok(Expr::CurriedCall {
        func: Box::new(unevaluated("EntityStore", store_args)),
        args: call_args.to_vec(),
      });
    }
  };

  let property = match &call_args[1] {
    Expr::String(s) => s.clone(),
    _ => {
      return Ok(Expr::CurriedCall {
        func: Box::new(unevaluated("EntityStore", store_args)),
        args: call_args.to_vec(),
      });
    }
  };

  // Look up the property directly from the store's normalized form
  // The store is EntityStore[<|Types -> <|type -> <|Entities -> ...|>|>|>]
  if store_args.len() == 1
    && let Expr::Association(outer) = &store_args[0]
  {
    for (k, v) in outer {
      let ks = match k {
        Expr::String(s) => s.clone(),
        _ => expr_to_string(k),
      };
      if ks == "Types"
        && let Expr::Association(types) = v
      {
        for (tk, tv) in types {
          let tks = match tk {
            Expr::String(s) => s.clone(),
            _ => expr_to_string(tk),
          };
          if tks == type_name
            && let Some(data) = parse_entity_type_data(tv)
          {
            for (ename, props) in &data.entities {
              if ename == &entity_name {
                for (pname, pval) in props {
                  if pname == &property {
                    return Ok(pval.clone());
                  }
                }
                return Ok(call1("Missing", str_expr("NotAvailable")));
              }
            }
          }
        }
      }
    }
  }

  Ok(call(
    "Missing",
    vec![str_expr("UnknownType"), Expr::String(type_name)],
  ))
}

/// Handle Entity["type", "name"]["property"] = value — entity property mutation.
/// Sets/updates the property in the registered store.
pub fn entity_property_set(
  entity_args: &[Expr],
  access_args: &[Expr],
  value: &Expr,
) -> Result<Expr, InterpreterError> {
  if entity_args.len() != 2 || access_args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Entity property assignment requires Entity[type, name][property] = value"
        .to_string(),
    ));
  }

  let type_name = match &entity_args[0] {
    Expr::String(s) => s.clone(),
    _ => expr_to_string(&entity_args[0]),
  };
  let entity_name = match &entity_args[1] {
    Expr::String(s) => s.clone(),
    _ => expr_to_string(&entity_args[1]),
  };
  let property = match &access_args[0] {
    Expr::String(s) => s.clone(),
    _ => {
      return Err(InterpreterError::EvaluationError(
        "Entity property name must be a string".to_string(),
      ));
    }
  };

  let rhs_value = crate::evaluator::evaluate_expr_to_expr(value)?;

  ENTITY_STORES.with(|stores| {
    let mut stores = stores.borrow_mut();
    for store in stores.iter_mut() {
      for (tname, data) in store.iter_mut() {
        if tname == &type_name {
          // Try to find the entity
          for (ename, props) in &mut data.entities {
            if ename == &entity_name {
              // Update or add the property
              if let Some(pair) =
                props.iter_mut().find(|(pn, _)| pn == &property)
              {
                pair.1 = rhs_value.clone();
              } else {
                props.push((property.clone(), rhs_value.clone()));
              }
              return;
            }
          }
          // Entity not found in this type — add it
          data.entities.push((
            entity_name.clone(),
            vec![(property.clone(), rhs_value.clone())],
          ));
          return;
        }
      }
    }
  });

  Ok(rhs_value)
}

/// Extract key-value from a Rule expression
fn extract_rule(expr: &Expr) -> Option<(Expr, Expr)> {
  match expr {
    Expr::Rule {
      pattern,
      replacement,
    } => Some((*pattern.clone(), *replacement.clone())),
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => Some((*pattern.clone(), *replacement.clone())),
    Expr::FunctionCall { name, args }
      if (name == "Rule" || name == "RuleDelayed") && args.len() == 2 =>
    {
      Some((args[0].clone(), args[1].clone()))
    }
    _ => None,
  }
}

/// Clear all registered entity stores (used in test cleanup).
pub fn clear_entity_stores() {
  ENTITY_STORES.with(|stores| {
    stores.borrow_mut().clear();
  });
}
