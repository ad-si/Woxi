//! Contexts: symbols are resolved when they are read, so a package's private
//! helpers stay private and its exported names become visible.
//!
//! Every expectation here was verified against wolframscript.

use super::*;

/// A package declaring `pub` and hiding `priv`, the standard idiom.
const PACKAGE: &str = "BeginPackage[\"P`\"]\n\
   ctxPub::usage = \"u\";\n\
   Begin[\"`Private`\"]\n\
   ctxPriv[] := 11\n\
   ctxPub[] := ctxPriv[] + 1\n\
   End[]\n\
   EndPackage[]\n";

mod package_idiom {
  use super::*;

  // The whole point: a symbol defined inside `Begin["`Private`"]` belongs to
  // the private context, so the name means nothing outside the package,
  // while one declared before it is exported.
  #[test]
  fn private_symbols_stay_private_and_public_ones_do_not() {
    clear_state();
    assert_eq!(interpret(&format!("{PACKAGE}ctxPub[]")).unwrap(), "12");
    // `ctxPriv` outside the package is a fresh Global` symbol with no value.
    assert_eq!(interpret("ctxPriv").unwrap(), "ctxPriv");
    assert_eq!(interpret("Context[ctxPriv]").unwrap(), "Global`");
    assert_eq!(interpret("Context[ctxPub]").unwrap(), "P`");
    // It is still reachable under its full name.
    assert_eq!(interpret("P`Private`ctxPriv[]").unwrap(), "11");
  }

  // Two packages that both define a helper called `helper` get one each.
  // With a flat namespace the second would silently overwrite the first.
  #[test]
  fn two_packages_do_not_share_a_private_helper() {
    clear_state();
    interpret(
      "BeginPackage[\"A1`\"]\na1f::usage = \"u\";\nBegin[\"`Private`\"]\n\
       helper[x_] := x + 1\na1f[x_] := helper[x]\nEnd[]\nEndPackage[]\n",
    )
    .unwrap();
    interpret(
      "BeginPackage[\"B1`\"]\nb1f::usage = \"u\";\nBegin[\"`Private`\"]\n\
       helper[x_] := x * 100\nb1f[x_] := helper[x]\nEnd[]\nEndPackage[]\n",
    )
    .unwrap();
    assert_eq!(interpret("a1f[1]").unwrap(), "2");
    assert_eq!(interpret("b1f[1]").unwrap(), "100");
    assert_eq!(
      interpret("ToString[Names[\"*`helper\"], InputForm]").unwrap(),
      r#"{"A1`Private`helper", "B1`Private`helper"}"#
    );
  }

  // A name already visible on `$ContextPath` is *not* re-created in the
  // current context — which is what makes the `f::usage` export idiom work:
  // the definition inside `Private` attaches to the public symbol.
  #[test]
  fn a_definition_attaches_to_the_declared_public_symbol() {
    clear_state();
    interpret(PACKAGE).unwrap();
    assert_eq!(
      interpret("ToString[Names[\"P`*\"], InputForm]").unwrap(),
      r#"{"ctxPub"}"#
    );
    assert_eq!(
      interpret("ToString[Names[\"P`Private`*\"], InputForm]").unwrap(),
      r#"{"P`Private`ctxPriv"}"#
    );
  }

  // `BeginPackage["P`", {"Q`"}]` needs `Q`` while reading, and both contexts
  // are on `$ContextPath` afterwards.
  #[test]
  fn end_package_puts_the_package_on_the_context_path() {
    clear_state();
    interpret(
      "BeginPackage[\"MyPackage`\", {\"VectorAnalysis`\"}]\n\
       Begin[\"`Private`\"]\nEnd[]\nEndPackage[]\n",
    )
    .unwrap();
    assert_eq!(
      interpret("ToString[$ContextPath, InputForm]").unwrap(),
      r#"{"MyPackage`", "VectorAnalysis`", "System`", "Global`"}"#
    );
  }
}

mod symbol_creation {
  use super::*;

  // `Begin` moves `$Context` without touching `$ContextPath`, so new names
  // land in the new context while everything visible stays visible.
  #[test]
  fn begin_creates_symbols_in_the_new_context() {
    clear_state();
    assert_eq!(
      interpret("Begin[\"A`\"]\nctxX = 5\nContext[ctxX]").unwrap(),
      "A`"
    );
    assert_eq!(interpret("End[]\nContext[ctxX]").unwrap(), "Global`");
    assert_eq!(interpret("A`ctxX").unwrap(), "5");
    // The name outside is a different symbol, with no value.
    assert_eq!(interpret("ctxX").unwrap(), "ctxX");
  }

  // Merely mentioning a name creates the symbol — that is how a package can
  // declare an export without giving it a value.
  #[test]
  fn mentioning_a_name_creates_it_in_the_current_context() {
    clear_state();
    interpret("Begin[\"A`\"]\nctxY\nEnd[]\n").unwrap();
    assert_eq!(
      interpret("ToString[Names[\"A`*\"], InputForm]").unwrap(),
      r#"{"A`ctxY"}"#
    );
  }

  #[test]
  fn begin_blocks_nest() {
    clear_state();
    interpret("Begin[\"N1`\"]\nctxN1 = 1\nBegin[\"N2`\"]\nctxN2 = 2\n")
      .unwrap();
    assert_eq!(interpret("Context[ctxN1]").unwrap(), "N2`");
    assert_eq!(interpret("Context[ctxN2]").unwrap(), "N2`");
    interpret("End[];").unwrap();
    assert_eq!(interpret("Context[ctxN2]").unwrap(), "N1`");
    interpret("End[];").unwrap();
  }

  // Pattern variables and scoping-construct locals are symbols of the
  // context they are read in, and `Names` reports them.
  #[test]
  fn pattern_variables_and_locals_belong_to_the_context() {
    clear_state();
    interpret(
      "BeginPackage[\"R`\"]\nrpub::usage = \"u\";\nBegin[\"`Private`\"]\n\
       rpub[n_] := Module[{loc = n}, Block[{bv = 1}, With[{wv = 2}, \
       loc + bv + wv]]]\nEnd[]\nEndPackage[]\n",
    )
    .unwrap();
    assert_eq!(interpret("rpub[3]").unwrap(), "6");
    // The `$`-suffixed names a scoping construct mints while it runs are
    // filtered out: Woxi numbers them (`loc$1`) where wolframscript does not
    // (`loc$`), an artifact of how each renames locals.
    assert_eq!(
      interpret(
        "ToString[Select[Names[\"R`Private`*\"],          !StringContainsQ[#, \"$\"] &], InputForm]"
      )
      .unwrap(),
      r#"{"R`Private`bv", "R`Private`loc", "R`Private`n", "R`Private`wv"}"#
    );
  }

  // A name given at runtime resolves against the contexts open at that
  // moment, exactly as one read from source does.
  #[test]
  fn symbol_and_to_expression_resolve_at_runtime() {
    clear_state();
    interpret(
      "BeginPackage[\"G1`\"]\ng1f::usage = \"u\";\nBegin[\"`Private`\"]\n\
       Symbol[\"dyn\"]\nToExpression[\"dynb\"]\nEnd[]\nEndPackage[]\n",
    )
    .unwrap();
    assert_eq!(
      interpret("ToString[Names[\"G1`Private`*\"], InputForm]").unwrap(),
      r#"{"G1`Private`dyn", "G1`Private`dynb"}"#
    );
  }

  // `Remove` makes a symbol stop existing, so its context no longer has it.
  #[test]
  fn remove_drops_the_symbol_from_its_context() {
    clear_state();
    interpret(PACKAGE).unwrap();
    interpret("Remove[ctxPub]").unwrap();
    assert_eq!(
      interpret("ToString[Names[\"P`*\"], InputForm]").unwrap(),
      "{}"
    );
  }
}

mod shadowing {
  use super::*;

  // Creating a symbol whose short name already lives in another visible
  // context reports `::shdw`, as wolframscript does.
  #[test]
  fn a_clashing_name_in_a_visible_context_is_reported() {
    clear_state();
    let result = interpret_with_stdout(
      "ctxShad = 1\nBeginPackage[\"Q`\"]\nctxShad::usage = \"u\";\n\
       Begin[\"`Private`\"]\nEnd[]\nEndPackage[]\n",
    )
    .unwrap();
    assert_eq!(
      result.stdout,
      "\nctxShad::shdw: Symbol ctxShad appears in multiple contexts \
       {Q`, Global`}; definitions in context Q` may shadow or be shadowed \
       by other definitions.\n"
    );
    // The package's symbol wins: it comes first on `$ContextPath`.
    assert_eq!(interpret("Context[ctxShad]").unwrap(), "Q`");
  }

  // The other way round as well: a symbol created in the private context
  // while it is current — a package reading a `Global`` flag into its own
  // `$flag` — is not reported either, since the private context never
  // reaches `$ContextPath`. wolframscript is silent here too.
  #[test]
  fn a_private_symbol_next_to_a_global_one_is_not_reported() {
    clear_state();
    let result = interpret_with_stdout(
      "ctxFlag = 2\nBeginPackage[\"R`\"]\nBegin[\"`Private`\"]\n\
       ctxFlag = 10\nEnd[]\nEndPackage[]\nR`Private`ctxFlag",
    )
    .unwrap();
    assert_eq!(result.stdout, "");
    assert_eq!(result.result, "10");
    assert_eq!(interpret("ctxFlag").unwrap(), "2");
  }

  // A message names its symbol the way the symbol is written at that
  // point: the package's `pf` is `pf::bad`, not `P`pf::bad`, while `P``
  // is on `$ContextPath`.
  #[test]
  fn a_message_tag_uses_the_symbols_display_name() {
    clear_state();
    let result = interpret_with_stdout(
      "BeginPackage[\"P`\"]\npf::usage = \"pf\"\npf::bad = \"Bad `1`.\"\n\
       Begin[\"`Private`\"]\npf[x_] := (Message[pf::bad, x]; $Failed)\nEnd[]\n\
       EndPackage[]\npf[1]",
    )
    .unwrap();
    assert_eq!(result.warnings, vec!["pf::bad: Bad 1.".to_string()]);
    assert_eq!(result.result, "$Failed");
  }

  // A private context is on nobody's `$ContextPath`, so a `Global`` symbol
  // of the same name is not a clash and nothing is reported.
  #[test]
  fn a_private_name_does_not_clash() {
    clear_state();
    let result = interpret_with_stdout(&format!("{PACKAGE}ctxPriv")).unwrap();
    assert_eq!(result.stdout, "");
  }
}

mod display {
  use super::*;

  // A symbol prints under its short name wherever that reads back as the
  // same symbol, and under its full name otherwise.
  #[test]
  fn symbols_print_under_their_visible_name() {
    clear_state();
    interpret(PACKAGE).unwrap();
    assert_eq!(interpret("ctxPub").unwrap(), "ctxPub");
    assert_eq!(interpret("ToString[ctxPub, InputForm]").unwrap(), "ctxPub");
    assert_eq!(
      interpret("ToString[Hold[ctxPub[1]], InputForm]").unwrap(),
      "Hold[ctxPub[1]]"
    );
    // The private one is not visible here, so it prints in full.
    assert_eq!(
      interpret("ToString[Hold[P`Private`ctxPriv], InputForm]").unwrap(),
      "Hold[P`Private`ctxPriv]"
    );
  }

  #[test]
  fn definitions_show_visible_and_full_names() {
    clear_state();
    interpret(
      "BeginPackage[\"I1`\"]\ni1f::usage = \"d\";\nBegin[\"`Private`\"]\n\
       i1f[x_] := x\nEnd[]\nEndPackage[]\n",
    )
    .unwrap();
    assert_eq!(
      interpret("ToString[Definition[i1f], InputForm]").unwrap(),
      "i1f[I1`Private`x_] := I1`Private`x"
    );
    assert_eq!(
      interpret("ToString[DownValues[i1f], InputForm]").unwrap(),
      "{HoldPattern[i1f[I1`Private`x_]] :> I1`Private`x}"
    );
  }
}

mod names_and_contexts {
  use super::*;

  // A string parsed into a held expression is read like any other input:
  // its symbols resolve against the contexts open at the time, so a package
  // symbol on `$ContextPath` is found rather than a fresh `Global\`` one
  // being created (wolframscript-verified; Rubi's step display depends on
  // it, re-activating `Defer[Int]` by matching the symbol `Int` it parsed).
  #[test]
  fn held_string_parses_resolve_package_symbols() {
    assert_eq!(
      interpret(
        "BeginPackage[\"Foo`\"]; Int::usage = \"x\"; EndPackage[]; \
         ReleaseHold[MakeExpression[\"Int\"]] === Foo`Int"
      )
      .unwrap(),
      "True"
    );
    assert_eq!(
      interpret(
        "BeginPackage[\"Bar`\"]; Int::usage = \"x\"; EndPackage[]; \
         ToExpression[\"Int[u]\", InputForm, Hold] === Hold[Bar`Int[u]]"
      )
      .unwrap(),
      "True"
    );
  }

  // A pattern's context part selects the context and its name part the
  // symbol, so `S`*` does not reach into `S`Private``.
  #[test]
  fn name_patterns_match_context_and_name_separately() {
    clear_state();
    interpret(
      "BeginPackage[\"S`\"]\nspub::usage = \"u\";\nBegin[\"`Private`\"]\n\
       sfun[a_] := a + 1\nEnd[]\nEndPackage[]\ngv = 3\n",
    )
    .unwrap();
    let names = |pattern: &str| {
      interpret(&format!("ToString[Names[\"{pattern}\"], InputForm]")).unwrap()
    };
    assert_eq!(names("S`*"), r#"{"spub"}"#);
    assert_eq!(names("S`Private`*"), r#"{"S`Private`a", "S`Private`sfun"}"#);
    assert_eq!(names("spub"), r#"{"spub"}"#);
    assert_eq!(names("Global`*"), r#"{"gv"}"#);
    assert_eq!(names("*`sfun"), r#"{"S`Private`sfun"}"#);
  }

  // Built-ins are `System`` symbols, which is why a pattern without a
  // context still finds them.
  #[test]
  fn builtins_are_system_symbols() {
    clear_state();
    assert_eq!(interpret("Names[\"List\"]").unwrap(), "{List}");
    assert_eq!(interpret("Context[Sin]").unwrap(), "System`");
    assert_eq!(
      interpret("ToString[Names[\"System`Sin\"], InputForm]").unwrap(),
      r#"{"Sin"}"#
    );
  }

  // wolframscript lists names case-insensitively with `$` after the letters.
  #[test]
  fn names_are_ordered_like_wolframscript() {
    clear_state();
    interpret(
      "zz$a::usage = \"u\"; zzb::usage = \"u\"; zz1::usage = \"u\"; \
       zzA::usage = \"u\"; zz$::usage = \"u\";",
    )
    .unwrap();
    assert_eq!(
      interpret("ToString[Names[\"zz*\"], InputForm]").unwrap(),
      r#"{"zz1", "zzA", "zzb", "zz$", "zz$a"}"#
    );
  }

  // `Context` reports the context of the *symbol*, not of its value.
  #[test]
  fn context_holds_its_argument() {
    clear_state();
    assert_eq!(
      interpret("Attributes[Context]").unwrap(),
      "{HoldFirst, Protected}"
    );
    assert_eq!(interpret("ctxV = 1; Context[ctxV]").unwrap(), "Global`");
    let result = interpret_with_stdout("Context[Symbol[\"dyn\"]]").unwrap();
    assert_eq!(result.result, "Context[Symbol[dyn]]");
    assert_eq!(
      result.stdout,
      "\nContext::ssle: Symbol or string expected at position 1 in \
       Context[Symbol[dyn]].\n"
    );
  }

  // A name given as a string resolves the way a read one would.
  #[test]
  fn context_of_a_string_resolves_it() {
    clear_state();
    interpret(PACKAGE).unwrap();
    assert_eq!(interpret("Context[\"ctxPub\"]").unwrap(), "P`");
  }

  #[test]
  fn information_reports_the_symbols_own_context() {
    clear_state();
    interpret(
      "BeginPackage[\"M1`\"]\nm1f::usage = \"m1f[x] does something\";\n\
       Begin[\"`Private`\"]\nm1f[x_] := x^2\nEnd[]\nEndPackage[]\n",
    )
    .unwrap();
    assert_eq!(
      interpret("Information[m1f, \"FullName\"]").unwrap(),
      "M1`m1f"
    );
    assert_eq!(
      interpret("Information[m1f, \"Usage\"]").unwrap(),
      "m1f[x] does something"
    );
    assert_eq!(interpret("Information[m1f, \"Attributes\"]").unwrap(), "{}");
    assert_eq!(
      interpret("ToString[Information[m1f, \"Bogus\"], InputForm]").unwrap(),
      r#"Missing["UnknownProperty", "Bogus"]"#
    );
  }
}

/// A `$`-prefixed name is a symbol like any other: written inside a package
/// it belongs to that package's context, not to `Global``. Only the system
/// variables the language ships keep their one global identity. Issue #603.
mod dollar_prefixed_symbols {
  use super::*;

  #[test]
  fn a_dollar_name_in_a_package_stays_in_its_context() {
    clear_state();
    interpret(
      "BeginPackage[\"DollarP`\"]\n\
       dollarRead\n\
       Begin[\"`Private`\"]\n\
       $dollarState = 5\n\
       dollarRead[] := $dollarState\n\
       End[]\n\
       EndPackage[]\n",
    )
    .unwrap();
    assert_eq!(interpret("DollarP`dollarRead[]").unwrap(), "5");
    assert_eq!(interpret("DollarP`Private`$dollarState").unwrap(), "5");
    // The name outside the package is a different symbol, with no value.
    assert_eq!(interpret("$dollarState").unwrap(), "$dollarState");
  }

  #[test]
  fn two_packages_keep_their_own_dollar_state() {
    clear_state();
    for (context, value) in [("DollarA`", "1"), ("DollarB`", "2")] {
      interpret(&format!(
        "BeginPackage[\"{context}\"]\n\
         Begin[\"`Private`\"]\n\
         $shared = {value}\n\
         End[]\n\
         EndPackage[]\n"
      ))
      .unwrap();
    }
    assert_eq!(interpret("DollarA`Private`$shared").unwrap(), "1");
    assert_eq!(interpret("DollarB`Private`$shared").unwrap(), "2");
  }

  // A package reads a flag the script set before loading it by naming its
  // context: `$LoadShowSteps = False` outside, `Global`$LoadShowSteps` inside.
  #[test]
  fn a_package_reads_a_global_flag_by_its_full_name() {
    clear_state();
    interpret("$dollarFlag = False\n").unwrap();
    interpret(
      "BeginPackage[\"DollarG`\"]\n\
       dollarFlagSeen\n\
       Begin[\"`Private`\"]\n\
       $seen = If[Not[ValueQ[Global`$dollarFlag]], True, TrueQ[Global`$dollarFlag]]\n\
       dollarFlagSeen[] := $seen\n\
       End[]\n\
       EndPackage[]\n",
    )
    .unwrap();
    assert_eq!(interpret("DollarG`dollarFlagSeen[]").unwrap(), "False");
  }

  #[test]
  fn system_variables_keep_their_one_identity() {
    clear_state();
    interpret(
      "BeginPackage[\"DollarSys`\"]\n\
       dollarCtx\n\
       Begin[\"`Private`\"]\n\
       dollarCtx[] := $Context\n\
       End[]\n\
       EndPackage[]\n",
    )
    .unwrap();
    assert_eq!(interpret("DollarSys`dollarCtx[]").unwrap(), "Global`");
    assert_eq!(interpret("Head[$Version]").unwrap(), "String");
  }
}

/// An upvalue is attached to the symbol its tag names, whatever the context
/// path looks like when it is used later. Issue #603.
mod upvalues_in_a_package {
  use super::*;

  #[test]
  fn an_upvalue_defined_in_a_package_fires_by_full_name() {
    clear_state();
    interpret(
      "BeginPackage[\"UpPkg`\"]\n\
       upTag\n\
       Begin[\"`Private`\"]\n\
       upTag /: Keys[upTag] := {1, 2}\n\
       End[]\n\
       EndPackage[]\n",
    )
    .unwrap();
    assert_eq!(interpret("Keys[UpPkg`upTag]").unwrap(), "{1, 2}");
    assert_eq!(
      interpret("ToString[UpValues[UpPkg`upTag], InputForm]").unwrap(),
      "{HoldPattern[Keys[upTag]] :> {1, 2}}"
    );
    // Still found once the package is off `$ContextPath` — the rule is
    // attached to the symbol, not to the name it currently reads as.
    interpret("$ContextPath = {\"System`\", \"Global`\"}").unwrap();
    assert_eq!(interpret("Keys[UpPkg`upTag]").unwrap(), "{1, 2}");
  }
}

/// `BeginPackage["A`", {"B`"}]` reads `B`` before `A``'s own definitions,
/// the way wolframscript's `BeginPackage` calls `Needs` on each context it
/// is given. Issue #603.
mod begin_package_needs_its_extras {
  use super::*;

  /// Write a one-file paclet providing `context`, and return its directory.
  fn write_paclet(name: &str, context: &str, body: &str) -> String {
    let base = std::env::temp_dir().join(format!("woxi_ctx_{name}"));
    std::fs::remove_dir_all(&base).ok();
    std::fs::create_dir_all(base.join("Kernel")).unwrap();
    std::fs::write(
      base.join("PacletInfo.wl"),
      format!(
        "PacletObject[<|\"Name\" -> \"{name}\", \"Version\" -> \"1.0.0\", \
         \"Extensions\" -> {{{{\"Kernel\", \"Root\" -> \"Kernel\", \
         \"Context\" -> {{\"{context}\"}}}}}}|>]\n"
      ),
    )
    .unwrap();
    std::fs::write(
      base.join("Kernel").join(format!("{name}.wl")),
      format!(
        "BeginPackage[\"{context}\"]\n{}\nBegin[\"`Private`\"]\n{body}\n\
         End[]\nEndPackage[]\n",
        body.split('[').next().unwrap_or("")
      ),
    )
    .unwrap();
    base.display().to_string().replace('\\', "/")
  }

  #[test]
  fn a_named_context_is_loaded_not_merely_listed() {
    clear_state();
    let dir = write_paclet("BpDep", "BpDep`", "bpDepValue[] := 41");
    assert_eq!(
      interpret(&format!(
        "PacletDirectoryLoad[\"{dir}\"]\n\
         BeginPackage[\"BpUser`\", {{\"BpDep`\"}}]\n\
         bpUse[] := bpDepValue[] + 1\n\
         EndPackage[]\n\
         BpUser`bpUse[]"
      ))
      .unwrap(),
      "42"
    );
  }
}

/// A pattern that matches on a head — `F_[u_, test_]` — keeps its head, blank
/// and all, inside the call's name, so the symbol in it needs resolving by
/// hand. Rubi's rule rewriters are written this way throughout.
mod head_patterns_in_a_package {
  use super::*;

  #[test]
  fn a_head_pattern_binds_inside_a_private_context() {
    clear_state();
    interpret(
      "BeginPackage[\"HeadPat`\"]\n\
       headPatSeen\n\
       Begin[\"`Private`\"]\n\
       headPatSeen[RuleDelayed[lhs_, F_[u_, test_]]] := {F, u, test}\n\
       End[]\n\
       EndPackage[]\n",
    )
    .unwrap();
    assert_eq!(
      interpret("HeadPat`headPatSeen[HoldPattern[q[a_]] :> (2 /; a > 0)]")
        .unwrap(),
      "{Condition, 2, a > 0}"
    );
  }

  #[test]
  fn a_head_pattern_guard_still_selects_the_right_rule() {
    clear_state();
    interpret(
      "BeginPackage[\"HeadPat2`\"]\n\
       headPatPick\n\
       Begin[\"`Private`\"]\n\
       headPatPick[RuleDelayed[lhs_, F_[u_, test_]]] := \"cond\" /; F === Condition\n\
       headPatPick[RuleDelayed[lhs_, u_]] := \"plain\"\n\
       End[]\n\
       EndPackage[]\n",
    )
    .unwrap();
    assert_eq!(
      interpret("HeadPat2`headPatPick[HoldPattern[q[a_]] :> (2 /; a > 0)]")
        .unwrap(),
      "cond"
    );
    assert_eq!(
      interpret("HeadPat2`headPatPick[HoldPattern[q[a_]] :> 2]").unwrap(),
      "plain"
    );
  }
}

mod relative_sub_contexts {
  use super::*;

  // `` `Info`$Version `` inside a package names a symbol in a sub-context
  // of the package (MaTeX declares its version this way); a short name
  // that is a system variable does not make it the system variable.
  #[test]
  fn relative_name_with_sub_context_resolves_under_the_package() {
    clear_state();
    interpret(
      "BeginPackage[\"RelCtx`\"]\n`Info`$Version = \"1.0\"\n`Info`build = 7\nEndPackage[]\n",
    )
    .unwrap();
    assert_eq!(interpret("RelCtx`Info`$Version").unwrap(), "1.0");
    assert_eq!(interpret("RelCtx`Info`build").unwrap(), "7");
    assert_eq!(interpret("Names[\"RelCtx`*\"]").unwrap(), "{}");
    assert_eq!(
      interpret("MemberQ[Names[\"RelCtx`Info`*\"], \"RelCtx`Info`$Version\"]")
        .unwrap(),
      "True"
    );
    assert_eq!(interpret("Length[Names[\"RelCtx`Info`*\"]]").unwrap(), "2");
  }

  #[test]
  fn relative_name_outside_a_package_lives_under_global() {
    clear_state();
    assert_eq!(interpret("Context[`relA`relB]").unwrap(), "Global`relA`");
    assert_eq!(
      interpret("`relA`relB === Global`relA`relB").unwrap(),
      "True"
    );
  }
}

/// `cache = wcache` inside a package makes `cache[…]` a call of `wcache`.
/// The value has to keep its context: the text `wcache` alone names a
/// different, undefined symbol once the package's private context is gone.
/// WLJS's WLX importer switches its memoizer on exactly this way.
mod a_symbol_stored_in_a_variable_keeps_its_context {
  use super::*;

  const ALIASING_PACKAGE: &str = "BeginPackage[\"A`\"]\n\
     aliasPub;\n\
     Begin[\"`Private`\"]\n\
     aliasWorker[e_, i_String] := {\"worker\", e, i}\n\
     aliasVia = aliasWorker\n\
     aliasPub[] := aliasVia[4, \"H\"]\n\
     End[]\n\
     EndPackage[]\n";

  #[test]
  fn the_alias_dispatches_to_the_private_worker() {
    clear_state();
    assert_eq!(
      interpret(&format!("{ALIASING_PACKAGE}aliasPub[]")).unwrap(),
      "{worker, 4, H}"
    );
    // And from outside the package, through the same alias.
    assert_eq!(
      interpret("A`Private`aliasVia[3, \"H\"]").unwrap(),
      "{worker, 3, H}"
    );
  }

  #[test]
  fn an_alias_handed_out_of_the_package_still_works() {
    clear_state();
    interpret(&format!(
      "{ALIASING_PACKAGE}Global`aliasOut = A`Private`aliasWorker;"
    ))
    .unwrap();
    assert_eq!(
      interpret("Global`aliasOut[5, \"H\"]").unwrap(),
      "{worker, 5, H}"
    );
  }
}

mod system_context_heads {
  use super::*;

  /// Regression: a call whose head spells out the System context stayed
  /// unevaluated (`System`Plus[1, 2]`), so e.g. a `System`Foo` symbol bound
  /// from a package-guarded `If` could not be applied.
  #[test]
  fn qualified_builtin_head_evaluates() {
    assert_eq!(interpret("System`Plus[1, 2]").unwrap(), "3");
    assert_eq!(interpret("System`Map[f, {1, 2}]").unwrap(), "{f[1], f[2]}");
    assert_eq!(
      interpret("Dimensions[RandomVariate[System`MultinormalDistribution[{0, 0}, {{1, 0.6}, {0.6, 1}}], 5]]")
        .unwrap(),
      "{5, 2}"
    );
    assert_eq!(
      interpret("System`NotABuiltin[1]").unwrap(),
      "NotABuiltin[1]"
    );
    assert_eq!(interpret("Context[System`NotABuiltin]").unwrap(), "System`");
  }
}

/// A notebook stores `\[HappySmiley]`, `\[ClubSuit]` and friends as the bare
/// glyph; they name symbols like any letter, so such source must parse.
mod bare_glyph_symbols {
  use super::*;

  #[test]
  fn smiley_and_suit_glyphs_are_symbols() {
    for glyph in [
      '\u{2639}', '\u{263A}', '\u{2660}', '\u{2661}', '\u{2662}', '\u{2663}',
      '\u{F721}', '\u{F722}',
    ] {
      assert_eq!(interpret(&format!("Head[{glyph}]")).unwrap(), "Symbol");
      assert_eq!(
        interpret(&format!("Length[{{Style[{glyph}, 24], 1}}]")).unwrap(),
        "2"
      );
    }
  }
}

/// A symbol of a context ahead of `System`` on `$ContextPath` shadows the
/// built-in of the same name: the bare name read afterwards is the package's,
/// so code printed with the short name and read back keeps naming it.
mod package_symbols_shadow_builtins {
  use super::*;

  #[test]
  fn bare_name_reads_as_the_existing_package_symbol() {
    clear_state();
    assert_eq!(
      interpret(
        "BeginPackage[\"Shd`\"]; EndPackage[]; \
         {ToExpression[\"Context[Sin]\"], ToExpression[\"Sin[0]\"]}"
      )
      .unwrap(),
      "{System`, 0}"
    );
    clear_state();
    assert_eq!(
      interpret(
        "BeginPackage[\"Shd`\"]; EndPackage[]; Shd`Sin; \
         {ToExpression[\"Context[Sin]\"], ToExpression[\"Sin[0]\"]}"
      )
      .unwrap(),
      "{Shd`, Sin[0]}"
    );
  }
}
