//! End-to-end request handling of the language server.

use serde_json::{Value, json};
use woxi::lsp::Server;

/// A server that has completed the `initialize` handshake.
fn initialized_server() -> Server {
  let mut server = Server::new();
  let responses = server.handle_message(&json!({
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
      "capabilities": {
        "textDocument": {
          "documentSymbol": { "hierarchicalDocumentSymbolSupport": true }
        }
      }
    },
  }));
  assert_eq!(responses.len(), 1);
  assert!(responses[0].get("result").is_some());
  server
}

/// Open `source` as `file:///test.wls` and return the notifications.
fn open(server: &mut Server, source: &str) -> Vec<Value> {
  server.handle_message(&json!({
    "jsonrpc": "2.0",
    "method": "textDocument/didOpen",
    "params": {
      "textDocument": {
        "uri": "file:///test.wls",
        "languageId": "wolfram",
        "version": 1,
        "text": source,
      }
    },
  }))
}

/// Send a request and return its `result`, failing on an error response.
fn request(server: &mut Server, method: &str, params: &Value) -> Value {
  let responses = server.handle_message(&json!({
    "jsonrpc": "2.0", "id": 42, "method": method, "params": params.clone(),
  }));
  assert_eq!(responses.len(), 1, "expected exactly one response");
  assert_eq!(responses[0]["id"], json!(42));
  assert!(
    responses[0].get("error").is_none(),
    "unexpected error: {}",
    responses[0]
  );
  responses[0]["result"].clone()
}

fn position_params(line: u64, character: u64) -> Value {
  json!({
    "textDocument": { "uri": "file:///test.wls" },
    "position": { "line": line, "character": character },
  })
}

/// The diagnostics of the single `publishDiagnostics` notification.
fn diagnostics_of(notifications: &[Value]) -> &Vec<Value> {
  assert_eq!(notifications.len(), 1);
  assert_eq!(
    notifications[0]["method"],
    json!("textDocument/publishDiagnostics")
  );
  notifications[0]["params"]["diagnostics"]
    .as_array()
    .unwrap()
}

/// Decode a `semanticTokens` response into `(line, character, length,
/// type, modifiers)` tuples, resolving the indices through the legend the
/// server advertised.
fn decoded_semantic_tokens(
  legend: &Value,
  result: &Value,
) -> Vec<(u64, u64, u64, String, Vec<String>)> {
  let types = legend["tokenTypes"].as_array().unwrap();
  let modifier_names = legend["tokenModifiers"].as_array().unwrap();
  let data: Vec<u64> = result["data"]
    .as_array()
    .unwrap()
    .iter()
    .map(|value| value.as_u64().unwrap())
    .collect();
  let mut decoded = Vec::new();
  let (mut line, mut character) = (0, 0);
  for token in data.chunks(5) {
    line += token[0];
    character = if token[0] == 0 {
      character + token[1]
    } else {
      token[1]
    };
    let modifiers = modifier_names
      .iter()
      .enumerate()
      .filter(|(i, _)| token[4] & (1 << i) != 0)
      .map(|(_, name)| name.as_str().unwrap().to_string())
      .collect();
    decoded.push((
      line,
      character,
      token[2],
      types[token[3] as usize].as_str().unwrap().to_string(),
      modifiers,
    ));
  }
  decoded
}

#[test]
fn initialize_advertises_the_supported_features() {
  let mut server = Server::new();
  let responses = server.handle_message(&json!({
    "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {},
  }));
  let capabilities = &responses[0]["result"]["capabilities"];
  assert_eq!(capabilities["textDocumentSync"]["change"], json!(1));
  assert_eq!(capabilities["hoverProvider"], json!(true));
  assert_eq!(capabilities["definitionProvider"], json!(true));
  assert_eq!(capabilities["referencesProvider"], json!(true));
  assert_eq!(capabilities["documentSymbolProvider"], json!(true));
  assert_eq!(capabilities["documentHighlightProvider"], json!(true));
  assert!(capabilities["completionProvider"].is_object());
  assert_eq!(
    capabilities["signatureHelpProvider"]["triggerCharacters"],
    json!(["[", ","])
  );
  assert_eq!(capabilities["documentFormattingProvider"], json!(true));
  assert_eq!(capabilities["documentRangeFormattingProvider"], json!(true));
  assert_eq!(capabilities["semanticTokensProvider"]["full"], json!(true));
  assert_eq!(capabilities["semanticTokensProvider"]["range"], json!(true));
  assert!(
    capabilities["semanticTokensProvider"]["legend"]["tokenTypes"]
      .as_array()
      .is_some_and(|types| types.contains(&json!("function")))
  );
  assert_eq!(
    capabilities["codeActionProvider"]["codeActionKinds"],
    json!(["quickfix", "source.fixAll"])
  );
  assert_eq!(responses[0]["result"]["serverInfo"]["name"], json!("woxi"));
}

#[test]
fn requests_before_initialize_are_rejected() {
  let mut server = Server::new();
  let responses = server.handle_message(&json!({
    "jsonrpc": "2.0", "id": 1, "method": "textDocument/hover", "params": {},
  }));
  assert_eq!(responses[0]["error"]["code"], json!(-32002));
}

#[test]
fn an_unknown_request_reports_method_not_found() {
  let mut server = initialized_server();
  let responses = server.handle_message(&json!({
    "jsonrpc": "2.0", "id": 2, "method": "textDocument/rename", "params": {},
  }));
  assert_eq!(responses[0]["error"]["code"], json!(-32601));
}

#[test]
fn an_unknown_notification_is_ignored() {
  let mut server = initialized_server();
  let responses = server.handle_message(&json!({
    "jsonrpc": "2.0", "method": "$/setTrace", "params": { "value": "off" },
  }));
  assert_eq!(responses, [] as [serde_json::Value; 0]);
}

#[test]
fn a_response_from_the_client_is_ignored() {
  let mut server = initialized_server();
  assert_eq!(
    server
      .handle_message(&json!({ "jsonrpc": "2.0", "id": 1, "result": null })),
    [] as [serde_json::Value; 0]
  );
}

#[test]
fn shutdown_and_exit_end_the_session() {
  let mut server = initialized_server();
  assert!(!server.shutdown_requested());
  let responses = server.handle_message(&json!({
    "jsonrpc": "2.0", "id": 9, "method": "shutdown",
  }));
  assert_eq!(responses[0]["result"], json!(null));
  assert!(server.shutdown_requested());
  // Requests after shutdown are invalid.
  let responses = server.handle_message(&json!({
    "jsonrpc": "2.0", "id": 10, "method": "textDocument/hover", "params": {},
  }));
  assert_eq!(responses[0]["error"]["code"], json!(-32600));
  assert!(!server.exit_requested());
  server.handle_message(&json!({ "jsonrpc": "2.0", "method": "exit" }));
  assert!(server.exit_requested());
}

#[test]
fn opening_a_document_publishes_diagnostics() {
  let mut server = initialized_server();
  let notifications = open(&mut server, "f[1, 2");
  let diagnostics = diagnostics_of(&notifications);
  assert_eq!(diagnostics.len(), 1);
  assert_eq!(diagnostics[0]["severity"], json!(1));
  assert_eq!(diagnostics[0]["source"], json!("woxi"));
  assert_eq!(diagnostics[0]["range"]["start"]["line"], json!(0));
}

#[test]
fn changing_a_document_republishes_diagnostics() {
  let mut server = initialized_server();
  assert_eq!(diagnostics_of(&open(&mut server, "f[1, 2")).len(), 1);
  let notifications = server.handle_message(&json!({
    "jsonrpc": "2.0",
    "method": "textDocument/didChange",
    "params": {
      "textDocument": { "uri": "file:///test.wls", "version": 2 },
      "contentChanges": [{ "text": "f[1, 2]" }],
    },
  }));
  let diagnostics = diagnostics_of(&notifications);
  assert_eq!(diagnostics.as_slice(), [] as [serde_json::Value; 0]);
  assert_eq!(notifications[0]["params"]["version"], json!(2));
}

#[test]
fn closing_a_document_clears_its_diagnostics() {
  let mut server = initialized_server();
  open(&mut server, "f[1, 2");
  let notifications = server.handle_message(&json!({
    "jsonrpc": "2.0",
    "method": "textDocument/didClose",
    "params": { "textDocument": { "uri": "file:///test.wls" } },
  }));
  let diagnostics = diagnostics_of(&notifications);
  assert_eq!(diagnostics.as_slice(), [] as [serde_json::Value; 0]);
  // The document is gone, so requests about it fail with invalid params.
  let responses = server.handle_message(&json!({
    "jsonrpc": "2.0",
    "id": 3,
    "method": "textDocument/hover",
    "params": position_params(0, 0),
  }));
  assert_eq!(responses[0]["error"]["code"], json!(-32602));
}

#[test]
fn diagnostics_report_unsupported_builtins_with_a_range() {
  let mut server = initialized_server();
  let notifications = open(&mut server, "x = 1;\nWordData[\"hello\"]\n");
  let diagnostics = diagnostics_of(&notifications);
  assert_eq!(diagnostics.len(), 1);
  assert_eq!(diagnostics[0]["severity"], json!(2));
  assert_eq!(diagnostics[0]["code"], json!("unsupported"));
  assert_eq!(
    diagnostics[0]["range"],
    json!({
      "start": { "line": 1, "character": 0 },
      "end": { "line": 1, "character": 8 },
    })
  );
}

#[test]
fn hover_documents_a_builtin() {
  let mut server = initialized_server();
  open(&mut server, "Sin[x]");
  let result =
    request(&mut server, "textDocument/hover", &position_params(0, 1));
  let value = result["contents"]["value"].as_str().unwrap();
  assert_eq!(result["contents"]["kind"], json!("markdown"));
  assert!(value.contains("### Sin"), "unexpected hover: {value}");
  assert!(
    value.contains("Implemented in Woxi"),
    "unexpected hover: {value}"
  );
  assert_eq!(
    result["range"],
    json!({
      "start": { "line": 0, "character": 0 },
      "end": { "line": 0, "character": 3 },
    })
  );
}

#[test]
fn hover_says_when_a_builtin_is_unsupported() {
  let mut server = initialized_server();
  open(&mut server, "WordData[\"a\"]");
  let result =
    request(&mut server, "textDocument/hover", &position_params(0, 2));
  let value = result["contents"]["value"].as_str().unwrap();
  assert!(
    value.contains("Not supported by Woxi"),
    "unexpected hover: {value}"
  );
}

#[test]
fn hover_shows_a_definition_from_the_file() {
  let mut server = initialized_server();
  open(&mut server, "square[x_] := x^2\nsquare[4]\n");
  let result =
    request(&mut server, "textDocument/hover", &position_params(1, 2));
  let value = result["contents"]["value"].as_str().unwrap();
  assert!(
    value.contains("square[x_] := x^2"),
    "unexpected hover: {value}"
  );
}

#[test]
fn hover_on_an_unknown_symbol_is_null() {
  let mut server = initialized_server();
  open(&mut server, "someUnknownName");
  let result =
    request(&mut server, "textDocument/hover", &position_params(0, 3));
  assert_eq!(result, json!(null));
  // So is hover on whitespace.
  open(&mut server, "  ");
  let result =
    request(&mut server, "textDocument/hover", &position_params(0, 1));
  assert_eq!(result, json!(null));
}

#[test]
fn completion_suggests_builtins_for_a_prefix() {
  let mut server = initialized_server();
  open(&mut server, "StringJo");
  let result = request(
    &mut server,
    "textDocument/completion",
    &position_params(0, 8),
  );
  let labels: Vec<&str> = result["items"]
    .as_array()
    .unwrap()
    .iter()
    .map(|item| item["label"].as_str().unwrap())
    .collect();
  assert!(labels.contains(&"StringJoin"), "got: {labels:?}");
  assert!(
    !labels.contains(&"Sin"),
    "prefix was not applied: {labels:?}"
  );
}

#[test]
fn completion_is_case_insensitive_and_lists_the_file_own_symbols_first() {
  let mut server = initialized_server();
  open(&mut server, "myHelper[x_] := x\nmyh");
  let result = request(
    &mut server,
    "textDocument/completion",
    &position_params(1, 3),
  );
  let items = result["items"].as_array().unwrap();
  assert_eq!(items[0]["label"], json!("myHelper"));
  assert_eq!(items[0]["detail"], json!("defined in this file"));
  assert!(
    items[0]["documentation"]["value"]
      .as_str()
      .unwrap()
      .contains("myHelper[x_] := x")
  );
}

#[test]
fn completion_marks_unsupported_builtins() {
  let mut server = initialized_server();
  open(&mut server, "WordDat");
  let result = request(
    &mut server,
    "textDocument/completion",
    &position_params(0, 7),
  );
  let item = result["items"]
    .as_array()
    .unwrap()
    .iter()
    .find(|item| item["label"] == json!("WordData"))
    .expect("WordData should be suggested");
  assert!(
    item["detail"]
      .as_str()
      .unwrap()
      .starts_with("not supported"),
    "unexpected detail: {}",
    item["detail"]
  );
}

#[test]
fn completion_without_a_prefix_offers_a_truncated_list() {
  let mut server = initialized_server();
  open(&mut server, "");
  let result = request(
    &mut server,
    "textDocument/completion",
    &position_params(0, 0),
  );
  assert_eq!(result["isIncomplete"], json!(true));
  let items = result["items"].as_array().unwrap();
  assert_eq!(items.len(), 1000);
  // The truncated list keeps the symbols Woxi can actually evaluate.
  assert!(
    items
      .iter()
      .all(|item| item["detail"].as_str().unwrap_or_default()
        != "not implemented — ")
  );
}

#[test]
fn go_to_definition_finds_every_clause() {
  let mut server = initialized_server();
  open(&mut server, "fib[0] = 0;\nfib[1] = 1;\nfib[3]\n");
  let result = request(
    &mut server,
    "textDocument/definition",
    &position_params(2, 1),
  );
  let locations = result.as_array().unwrap();
  assert_eq!(locations.len(), 2);
  assert_eq!(locations[0]["uri"], json!("file:///test.wls"));
  assert_eq!(locations[0]["range"]["start"]["line"], json!(0));
  assert_eq!(locations[1]["range"]["start"]["line"], json!(1));
}

#[test]
fn go_to_definition_of_an_undefined_symbol_is_null() {
  let mut server = initialized_server();
  open(&mut server, "Sin[x]");
  let result = request(
    &mut server,
    "textDocument/definition",
    &position_params(0, 1),
  );
  assert_eq!(result, json!(null));
}

#[test]
fn references_find_every_occurrence() {
  let mut server = initialized_server();
  open(&mut server, "x = 1;\ny = x + x;\n");
  let mut params = position_params(1, 4);
  params["context"] = json!({ "includeDeclaration": true });
  let result = request(&mut server, "textDocument/references", &params);
  assert_eq!(result.as_array().unwrap().len(), 3);

  let mut params = position_params(1, 4);
  params["context"] = json!({ "includeDeclaration": false });
  let result = request(&mut server, "textDocument/references", &params);
  let locations = result.as_array().unwrap();
  assert_eq!(locations.len(), 2);
  assert!(
    locations
      .iter()
      .all(|location| location["range"]["start"]["line"] == json!(1))
  );
}

#[test]
fn document_highlight_marks_the_definition_as_a_write() {
  let mut server = initialized_server();
  open(&mut server, "x = 1;\ny = x;\n");
  let result = request(
    &mut server,
    "textDocument/documentHighlight",
    &position_params(0, 0),
  );
  let highlights = result.as_array().unwrap();
  assert_eq!(highlights.len(), 2);
  assert_eq!(highlights[0]["kind"], json!(3));
  assert_eq!(highlights[1]["kind"], json!(1));
}

#[test]
fn the_outline_lists_top_level_definitions_only() {
  let mut server = initialized_server();
  open(
    &mut server,
    "value = 42;\nf[x_] := Module[{local = 1}, local + x];\n",
  );
  let result = request(
    &mut server,
    "textDocument/documentSymbol",
    &json!({ "textDocument": { "uri": "file:///test.wls" } }),
  );
  let symbols = result.as_array().unwrap();
  assert_eq!(symbols.len(), 2);
  assert_eq!(symbols[0]["name"], json!("value"));
  assert_eq!(symbols[0]["kind"], json!(13));
  assert_eq!(symbols[1]["name"], json!("f"));
  assert_eq!(symbols[1]["kind"], json!(12));
  // A hierarchy-capable client gets the nested shape.
  assert!(symbols[0]["selectionRange"].is_object());
  assert_eq!(symbols[1]["range"]["end"]["line"], json!(1));
}

#[test]
fn a_client_without_hierarchy_support_gets_symbol_information() {
  let mut server = Server::new();
  server.handle_message(&json!({
    "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {},
  }));
  open(&mut server, "value = 42;\n");
  let result = request(
    &mut server,
    "textDocument/documentSymbol",
    &json!({ "textDocument": { "uri": "file:///test.wls" } }),
  );
  let symbols = result.as_array().unwrap();
  assert_eq!(symbols[0]["location"]["uri"], json!("file:///test.wls"));
  assert!(symbols[0].get("selectionRange").is_none());
}

#[test]
fn positions_in_lines_with_wide_characters_resolve_correctly() {
  let mut server = initialized_server();
  // "√" occupies one UTF-16 code unit, so `Sin` starts at character 12.
  open(&mut server, "x = \"√√√\"; Sin[1]\n");
  let result =
    request(&mut server, "textDocument/hover", &position_params(0, 12));
  let value = result["contents"]["value"].as_str().unwrap();
  assert!(value.contains("### Sin"), "unexpected hover: {value}");
}

#[test]
fn semantic_tokens_classify_the_whole_file() {
  let mut server = Server::new();
  let legend = server.handle_message(&json!({
    "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {},
  }))[0]["result"]["capabilities"]["semanticTokensProvider"]["legend"]
    .clone();
  open(&mut server, "square[x_] := x^2\nPrint[square[3]]");
  let result = request(
    &mut server,
    "textDocument/semanticTokens/full",
    &json!({ "textDocument": { "uri": "file:///test.wls" } }),
  );
  let tokens = decoded_semantic_tokens(&legend, &result);
  assert_eq!(
    tokens[0],
    (
      0,
      0,
      6,
      "function".to_string(),
      vec!["declaration".to_string()]
    )
  );
  assert_eq!(
    tokens[2],
    (
      0,
      7,
      1,
      "parameter".to_string(),
      vec!["declaration".to_string()]
    )
  );
  // `Print` on the second line is a built-in, and the deltas restart the
  // character count at the beginning of that line.
  let print = tokens.iter().find(|token| token.0 == 1).unwrap();
  assert_eq!(
    *print,
    (
      1,
      0,
      5,
      "function".to_string(),
      vec!["defaultLibrary".to_string()]
    )
  );
}

#[test]
fn semantic_tokens_of_a_range_cover_only_that_range() {
  let mut server = Server::new();
  let legend = server.handle_message(&json!({
    "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {},
  }))[0]["result"]["capabilities"]["semanticTokensProvider"]["legend"]
    .clone();
  open(&mut server, "x = 1\ny = 2\nz = 3");
  let result = request(
    &mut server,
    "textDocument/semanticTokens/range",
    &json!({
      "textDocument": { "uri": "file:///test.wls" },
      "range": {
        "start": { "line": 1, "character": 0 },
        "end": { "line": 1, "character": 5 },
      },
    }),
  );
  let tokens = decoded_semantic_tokens(&legend, &result);
  assert!(tokens.iter().all(|token| token.0 == 1));
  assert_eq!(tokens[0].3, "variable");
}

#[test]
fn formatting_reports_an_edit_per_changed_line() {
  let mut server = initialized_server();
  open(&mut server, "f[x_]:=x^2\n{1,  2}\ny = 3\n");
  let edits = request(
    &mut server,
    "textDocument/formatting",
    &json!({
      "textDocument": { "uri": "file:///test.wls" },
      "options": { "tabSize": 2, "insertSpaces": true },
    }),
  );
  assert_eq!(
    edits,
    json!([
      {
        "range": {
          "start": { "line": 0, "character": 0 },
          "end": { "line": 0, "character": 10 },
        },
        "newText": "f[x_] := x^2",
      },
      {
        "range": {
          "start": { "line": 1, "character": 0 },
          "end": { "line": 1, "character": 7 },
        },
        "newText": "{1, 2}",
      },
    ])
  );
}

#[test]
fn formatting_an_already_formatted_document_changes_nothing() {
  let mut server = initialized_server();
  open(&mut server, "x = 1;\ny = 2;\n");
  let edits = request(
    &mut server,
    "textDocument/formatting",
    &json!({ "textDocument": { "uri": "file:///test.wls" }, "options": {} }),
  );
  assert_eq!(edits, json!([]));
}

#[test]
fn range_formatting_leaves_the_lines_outside_the_range_alone() {
  let mut server = initialized_server();
  open(&mut server, "f[x_]:=x^2\n{1,  2}\n");
  let edits = request(
    &mut server,
    "textDocument/rangeFormatting",
    &json!({
      "textDocument": { "uri": "file:///test.wls" },
      "range": {
        "start": { "line": 1, "character": 0 },
        "end": { "line": 1, "character": 7 },
      },
      "options": { "tabSize": 2, "insertSpaces": true },
    }),
  );
  assert_eq!(edits.as_array().unwrap().len(), 1);
  assert_eq!(edits[0]["range"]["start"]["line"], json!(1));
  assert_eq!(edits[0]["newText"], json!("{1, 2}"));
}

#[test]
fn formatting_uses_the_editor_s_indentation_settings() {
  let mut server = initialized_server();
  open(&mut server, "f[\n1\n]");
  let edits = request(
    &mut server,
    "textDocument/formatting",
    &json!({
      "textDocument": { "uri": "file:///test.wls" },
      "options": { "tabSize": 4, "insertSpaces": true },
    }),
  );
  assert_eq!(edits[0]["newText"], json!("    1"));
}

#[test]
fn a_code_action_corrects_a_misspelled_built_in() {
  let mut server = initialized_server();
  open(&mut server, "Lenght[{1, 2}]");
  let actions = request(
    &mut server,
    "textDocument/codeAction",
    &json!({
      "textDocument": { "uri": "file:///test.wls" },
      "range": {
        "start": { "line": 0, "character": 0 },
        "end": { "line": 0, "character": 6 },
      },
      "context": { "diagnostics": [] },
    }),
  );
  assert_eq!(actions.as_array().unwrap().len(), 1);
  assert_eq!(actions[0]["title"], json!("Change `Lenght` to `Length`"));
  assert_eq!(actions[0]["kind"], json!("quickfix"));
  assert_eq!(actions[0]["diagnostics"][0]["code"], json!("spelling"));
  let edits = &actions[0]["edit"]["changes"]["file:///test.wls"];
  assert_eq!(edits[0]["newText"], json!("Length"));
  assert_eq!(
    edits[0]["range"],
    json!({
      "start": { "line": 0, "character": 0 },
      "end": { "line": 0, "character": 6 },
    })
  );
}

#[test]
fn a_code_action_is_only_offered_for_what_the_request_covers() {
  let mut server = initialized_server();
  open(&mut server, "Lenght[{1, 2}]\nRevrese[{1, 2}]");
  let on_the_second_line = request(
    &mut server,
    "textDocument/codeAction",
    &json!({
      "textDocument": { "uri": "file:///test.wls" },
      "range": {
        "start": { "line": 1, "character": 2 },
        "end": { "line": 1, "character": 2 },
      },
      "context": { "diagnostics": [], "only": ["quickfix"] },
    }),
  );
  assert_eq!(on_the_second_line.as_array().unwrap().len(), 1);
  assert_eq!(
    on_the_second_line[0]["title"],
    json!("Change `Revrese` to `Reverse`")
  );
}

#[test]
fn one_code_action_fixes_every_misspelling_in_the_file() {
  let mut server = initialized_server();
  open(&mut server, "Lenght[{1, 2}]\nRevrese[{1, 2}]");
  let actions = request(
    &mut server,
    "textDocument/codeAction",
    &json!({
      "textDocument": { "uri": "file:///test.wls" },
      "range": {
        "start": { "line": 0, "character": 0 },
        "end": { "line": 1, "character": 15 },
      },
      "context": { "diagnostics": [] },
    }),
  );
  let fix_all = actions
    .as_array()
    .unwrap()
    .iter()
    .find(|action| action["kind"] == json!("source.fixAll"))
    .expect("a fix-all action");
  assert_eq!(fix_all["title"], json!("Fix all 2 spelling suggestions"));
  assert_eq!(
    fix_all["edit"]["changes"]["file:///test.wls"]
      .as_array()
      .unwrap()
      .len(),
    2
  );
  // A client that asked only for quick fixes does not get it.
  let quick_fixes_only = request(
    &mut server,
    "textDocument/codeAction",
    &json!({
      "textDocument": { "uri": "file:///test.wls" },
      "range": {
        "start": { "line": 0, "character": 0 },
        "end": { "line": 1, "character": 15 },
      },
      "context": { "diagnostics": [], "only": ["quickfix"] },
    }),
  );
  assert!(
    quick_fixes_only
      .as_array()
      .unwrap()
      .iter()
      .all(|action| action["kind"] == json!("quickfix"))
  );
}

#[test]
fn a_misspelling_is_published_as_a_hint_alongside_the_other_diagnostics() {
  let mut server = initialized_server();
  let notifications = open(&mut server, "Lenght[{1, 2}]");
  let diagnostics = diagnostics_of(&notifications);
  assert_eq!(diagnostics.len(), 1);
  assert_eq!(diagnostics[0]["severity"], json!(3));
  assert_eq!(diagnostics[0]["code"], json!("spelling"));
  assert_eq!(diagnostics[0]["source"], json!("woxi"));
}

#[test]
fn the_new_requests_need_an_open_document() {
  let mut server = initialized_server();
  for method in [
    "textDocument/semanticTokens/full",
    "textDocument/formatting",
    "textDocument/codeAction",
  ] {
    let responses = server.handle_message(&json!({
      "jsonrpc": "2.0",
      "id": 7,
      "method": method,
      "params": { "textDocument": { "uri": "file:///missing.wls" } },
    }));
    assert_eq!(responses[0]["error"]["code"], json!(-32602), "{method}");
  }
}

/// The signature help at `character` of the first line of `source`.
fn signature_help(source: &str, character: u64) -> Value {
  let mut server = initialized_server();
  open(&mut server, source);
  request(
    &mut server,
    "textDocument/signatureHelp",
    &position_params(0, character),
  )
}

/// The text of each parameter of a `SignatureInformation`.
fn parameter_texts(signature: &Value) -> Vec<String> {
  let label: Vec<u16> = signature["label"]
    .as_str()
    .unwrap()
    .encode_utf16()
    .collect();
  signature["parameters"]
    .as_array()
    .unwrap()
    .iter()
    .map(|parameter| {
      let start = parameter["label"][0].as_u64().unwrap() as usize;
      let end = parameter["label"][1].as_u64().unwrap() as usize;
      String::from_utf16(&label[start..end]).unwrap()
    })
    .collect()
}

#[test]
fn signature_help_shows_a_user_defined_function() {
  let source = "f[x_, y_Integer] := x + y; f[1, ";
  let result = signature_help(source, source.len() as u64);
  let signature = &result["signatures"][0];
  assert_eq!(signature["label"], json!("f[x_, y_Integer]"));
  assert_eq!(parameter_texts(signature), vec!["x_", "y_Integer"]);
  assert_eq!(result["activeParameter"], json!(1));
  assert_eq!(signature["activeParameter"], json!(1));
  assert!(
    signature["documentation"]["value"]
      .as_str()
      .unwrap()
      .contains("f[x_, y_Integer] := x + y")
  );
}

#[test]
fn signature_help_picks_the_overload_taking_the_argument() {
  let source = "g[x_] := x\ng[x_, y_] := x y\n";
  let mut server = initialized_server();
  open(&mut server, &format!("{source}g[a, b"));
  let result = request(
    &mut server,
    "textDocument/signatureHelp",
    &position_params(2, 4),
  );
  assert_eq!(result["signatures"].as_array().unwrap().len(), 2);
  assert_eq!(result["activeSignature"], json!(1));
  assert_eq!(result["activeParameter"], json!(1));
  // The one-argument form takes no second argument.
  assert_eq!(result["signatures"][0]["activeParameter"], json!(1));
  assert_eq!(
    result["signatures"][0]["parameters"]
      .as_array()
      .unwrap()
      .len(),
    1
  );
}

#[test]
fn signature_help_repeats_a_sequence_pattern() {
  let source = "h[x_, rest__] := {x, rest}; h[1, 2, 3, ";
  let result = signature_help(source, source.len() as u64);
  assert_eq!(result["activeParameter"], json!(1));
}

#[test]
fn signature_help_shows_the_forms_of_a_builtin() {
  let result = signature_help("FactorInteger[12, ", 18);
  let labels: Vec<&str> = result["signatures"]
    .as_array()
    .unwrap()
    .iter()
    .map(|signature| signature["label"].as_str().unwrap())
    .collect();
  assert_eq!(labels, vec!["FactorInteger[n]", "FactorInteger[n, k]"]);
  assert_eq!(result["activeSignature"], json!(1));
  assert_eq!(result["activeParameter"], json!(1));
  assert!(
    result["signatures"][0]["documentation"]["value"]
      .as_str()
      .unwrap()
      .contains("### FactorInteger")
  );
}

#[test]
fn signature_help_lists_the_options_of_a_builtin() {
  let source = "Plot[Sin[x], {x, 0, 1}, ";
  let result = signature_help(source, source.len() as u64);
  let signature = &result["signatures"][0];
  assert_eq!(
    signature["label"],
    json!("Plot[f, {x, xmin, xmax}, options…]")
  );
  assert_eq!(
    parameter_texts(signature),
    vec!["f", "{x, xmin, xmax}", "options…"]
  );
  assert_eq!(result["activeParameter"], json!(2));
  assert!(
    signature["documentation"]["value"]
      .as_str()
      .unwrap()
      .contains("\nAspectRatio -> ")
  );
}

#[test]
fn signature_help_looks_through_lists_and_inner_calls() {
  // Inside `Sin[` the inner call is the one shown …
  let result = signature_help("Plot[{Sin[x", 11);
  assert_eq!(result["signatures"][0]["label"], json!("Sin[z]"));
  // … and once it is closed, the list's comma does not count for `Plot`.
  let result = signature_help("Plot[{Sin[x], Cos[x]}", 21);
  assert_eq!(
    result["signatures"][0]["label"],
    json!("Plot[f, {x, xmin, xmax}, options…]")
  );
  assert_eq!(result["activeParameter"], json!(0));
}

#[test]
fn signature_help_skips_part() {
  let result = signature_help("Take[v[[1, ", 11);
  assert_eq!(
    result["signatures"][0]["label"]
      .as_str()
      .unwrap()
      .split('[')
      .next(),
    Some("Take")
  );
  assert_eq!(result["activeParameter"], json!(0));
}

/// The labels of all the signatures shown inside `head[`.
fn signature_labels(head: &str) -> Vec<String> {
  let source = format!("{head}[");
  signature_help(&source, source.len() as u64)["signatures"]
    .as_array()
    .unwrap()
    .iter()
    .map(|signature| signature["label"].as_str().unwrap().to_string())
    .collect()
}

#[test]
fn signature_help_names_the_arguments_of_a_builtin() {
  assert_eq!(signature_labels("Nest"), vec!["Nest[f, expr, n]"]);
  assert_eq!(signature_labels("DSolve")[0], "DSolve[eqn, u, x, options…]");
  // The operator form takes no options.
  let map = signature_labels("Map");
  assert!(map[0].starts_with("Map[f, expr"));
  assert!(map.contains(&"Map[f][expr]".to_string()));
  // A repeated argument stays the active one.
  let result = signature_help("Plus[1, 2, 3, 4, ", 17);
  assert_eq!(result["activeParameter"], json!(2));
}

#[test]
fn signature_help_falls_back_to_the_number_of_arguments() {
  assert_eq!(signature_labels("AiryAi"), vec!["AiryAi[arg1]"]);
}

/// Every form of the table must be a call Woxi knows: an implemented
/// built-in, valid syntax, and a number of arguments it accepts.
#[test]
fn call_forms_agree_with_the_builtins() {
  use woxi::evaluator::dispatch::arg_count::get_arg_count_range;
  let mut seen = std::collections::HashSet::new();
  let mut wrong = Vec::new();
  for (form, description) in woxi::lsp::all_call_forms() {
    if !seen.insert(form) || description.trim().is_empty() {
      wrong.push(format!("{form}: repeated or not described"));
    }
    let head = form.split('[').next().unwrap();
    let signatures = signature_help(&format!("{head}["), head.len() as u64 + 1);
    let Some(signature) = signatures["signatures"].as_array().and_then(|all| {
      all.iter().find(|signature| {
        let label = signature["label"].as_str().unwrap();
        label.replace(", options…", "") == form
      })
    }) else {
      wrong.push(format!("{form}: no such signature"));
      continue;
    };
    if woxi::syntax::string_to_expr(&form.replace('…', "etc")).is_err() {
      wrong.push(format!("{form}: does not parse"));
    }
    let parameters = parameter_texts(signature);
    let repeats = parameters.iter().any(|p| p == "…");
    let count = parameters
      .iter()
      .filter(|p| *p != "…" && *p != "options…")
      .count();
    if let Some((min, max)) = get_arg_count_range(head)
      && (count > max || count < min && !repeats)
      && !form.contains("][")
    {
      wrong.push(format!("{form}: takes {min} to {max} arguments"));
    }
  }
  assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn hover_shows_the_call_forms_of_a_builtin() {
  let mut server = initialized_server();
  open(&mut server, "Nest[f, x, 3]");
  let result =
    request(&mut server, "textDocument/hover", &position_params(0, 1));
  let text = result["contents"]["value"].as_str().unwrap();
  assert!(text.contains("`Nest[f, expr, n]`"), "{text}");
}

#[test]
fn hover_shows_the_usage_message_of_the_file() {
  let mut server = initialized_server();
  let usage = "f::usage = \"f[x] is \\\"twice\\\" x.\"; f[x_] := 2 x; f[3]";
  open(&mut server, usage);
  let at = usage.len() as u64 - 4;
  let result =
    request(&mut server, "textDocument/hover", &position_params(0, at));
  let text = result["contents"]["value"].as_str().unwrap();
  assert!(text.contains("f[x] is \"twice\" x."), "{text}");
  assert!(text.contains("f[x_] := 2 x"), "{text}");
}

#[test]
fn signature_help_is_null_outside_a_call() {
  assert_eq!(signature_help("x + y", 3), Value::Null);
  assert_eq!(signature_help("Sin[x]", 6), Value::Null);
  // Inside a string argument nothing is offered.
  assert_eq!(signature_help("StringLength[\"a, b", 16), Value::Null);
  // An unknown head has nothing to show.
  assert_eq!(signature_help("unknownThing[1, ", 16), Value::Null);
}
