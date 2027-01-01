//! Run every Input cell of a notebook through the exact pipeline Woxi
//! Studio uses for interactive cells (evaluate, detect a Manipulate,
//! build the widget state, re-evaluate the body once) and dump the
//! resulting widget structure. This makes "does this notebook's
//! Manipulate work in the Studio?" checkable without launching the GUI.
//!
//! Usage: cargo run --example dump_manipulate -- path/to/notebook.nb [svg-out-dir]
//!
//! When `svg-out-dir` is given, each widget's rendered SVG is written to
//! `<svg-out-dir>/widget-<n>.svg` so the visual output can be inspected.
//! Set `OVERRIDE="x=0.5,y=1"` to render the SVG with those control values
//! in place of the initial ones (e.g. to compare against a stored snapshot).
//! Set `MOVE="x=0.5,y=1"` to move the controls themselves to those values
//! and re-evaluate, so the side displays are dumped at them as well.
//! Set `TICK_DELAY_MS=n` to wait that many milliseconds before each of the
//! `REFRESH_TICKS`, so a body refreshing on a real clock advances.
//! Set `CLICKS="1.5,2.5;9.5,2.5"` to click the picture's `ClickPane` at
//! those pane coordinates in turn; the variables (and, with `svg-out-dir`,
//! the picture as `widget-<n>-click-<k>.svg`) are dumped after each click.
//! Set `HOVER=1` to rest the pointer on each `Mouseover` region of the
//! picture in turn; with `svg-out-dir`, each hovered picture is written as
//! `widget-<n>-hover-<k>.svg`.
//! Set `MOUSE="1.5,2.5;9.5,2.5"` to press and release the pointer over the
//! picture's mouse `EventHandler` at those graphics coordinates in turn, or
//! `MOUSE="1.5,2.5>9.5,2.5"` to drag it from the first point to the second; the
//! variables (and, with `svg-out-dir`, the picture as
//! `widget-<n>-mouse-<k>.svg`) are dumped after each press.
//! Set `DRAG="p=1.5,2.5;q=9.5,2.5"` to drag the 2D control (e.g. a
//! promoted `Locator`) bound to `p` to that point and release it, then `q`;
//! the variables (and, with `svg-out-dir`, the picture as
//! `widget-<n>-drag-<k>.svg`) are dumped after each release.
//! Set `HANDLE="3=1.5,2.5;0=9.5,2.5"` to press the k-th marker of a
//! `Locator[Dynamic[pos, setter]]` drawn in the picture, drag it to that
//! graphics point and release it, in turn; the variables (and, with
//! `svg-out-dir`, the picture as `widget-<n>-handle-<k>.svg`) are dumped
//! after each release.
//! Set `TICKS=40` to press play and advance the animation that many ticks;
//! the control values (and, with `svg-out-dir`, the picture as
//! `widget-<n>-ticks.svg`) are dumped afterwards.
//! Set `PRESS_PICTURE=k` to press the k-th `Button` drawn inside the
//! picture, or `PRESS_PICTURE="3,0,7"` to press several in turn (each index
//! counts the buttons as they are drawn after the previous press); the
//! variables (and, with `svg-out-dir`, the picture as
//! `widget-<n>-press.svg`) are dumped after each press.
//! Set `TOGGLE_OPENERS=1` to click every `OpenerView` section heading of
//! the control panel once (opening the closed sections) before dumping.
//! Set `PRESS_BUTTONS=1` to press every control-panel button in turn, or
//! `PRESS_BUTTONS="Solve,Reset"` to press only the buttons with those labels;
//! the variables are dumped after each press.
//! Set `REFRESH_TICKS=40` alongside `PRESS_BUTTONS` to then fire the app's
//! timer that many times, re-running a body that keeps itself going; the
//! variables (and, with `svg-out-dir`, the picture as
//! `widget-<n>-refresh.svg`) are dumped afterwards. Without `PRESS_BUTTONS`
//! the timer drives the widget as it stands (e.g. after a `MOVE`).

use std::path::PathBuf;

// The full ControlState API is only partially exercised here; the unused
// remainder is fine for a diagnostic example.
#[allow(dead_code)]
#[path = "../src/manipulate.rs"]
mod manipulate;

use woxi::notebook::{CellEntry, CellStyle, parse_notebook};

/// Mirror the Studio: names the dump kept in the private `$CellContext``
/// may shadow built-ins, so unprotect them before running the saved
/// `Initialization`.
fn unprotect_context_symbols(box_dump: &str) {
  let names = woxi::notebook::saved_initialization_context_symbols(box_dump);
  if !names.is_empty() {
    let _ = woxi::interpret(&format!("Unprotect[{}]", names.join(", ")));
  }
}

fn main() {
  let path: PathBuf = std::env::args()
    .nth(1)
    .expect("notebook path required")
    .into();
  let svg_out_dir: Option<PathBuf> = std::env::args().nth(2).map(Into::into);
  let src = std::fs::read_to_string(&path).expect("read file");
  let nb = parse_notebook(&src).expect("parse notebook");

  let mut all_cells = Vec::new();
  for entry in &nb.cells {
    match entry {
      CellEntry::Single(c) => all_cells.push(c.clone()),
      CellEntry::Group(g) => {
        for c in &g.cells {
          all_cells.push(c.clone());
        }
      }
    }
  }

  // A notebook downloaded straight from the Demonstrations Project holds
  // only the compiled widget dump in an Output cell. The Studio rebuilds a
  // `Manipulate[…]` source from it (see
  // `instantiate_manipulate_from_box_dump`); mirror that by inserting the
  // reconstructed source as a synthetic Input cell ahead of such a dump.
  let mut with_sources = Vec::new();
  for (idx, cell) in all_cells.iter().enumerate() {
    let follows_source = idx > 0
      && matches!(all_cells[idx - 1].style, CellStyle::Input | CellStyle::Code);
    if cell.style == CellStyle::Output
      && !follows_source
      && let Some(code) =
        woxi::notebook::reconstruct_manipulate_from_box_dump(&cell.content)
    {
      let mut synthetic = cell.clone();
      synthetic.style = CellStyle::Input;
      synthetic.content = code;
      with_sources.push(synthetic);
    }
    with_sources.push(cell.clone());
  }
  let all_cells = with_sources;

  let mut widget_count = 0;
  let mut recomputed: Vec<String> = Vec::new();
  for (idx, cell) in all_cells.iter().enumerate() {
    // A standalone stored widget dump (no Input cell, e.g. a notebook
    // downloaded from the Demonstrations Project) is rebuilt into a plain
    // `Manipulate[…]` source first, as the Studio does when opening it.
    let follows_source = idx > 0
      && matches!(all_cells[idx - 1].style, CellStyle::Input | CellStyle::Code);
    let reconstructed = if cell.style == CellStyle::Output && !follows_source {
      woxi::notebook::reconstruct_manipulate_from_box_dump(&cell.content)
    } else {
      None
    };
    if reconstructed.is_none()
      && !matches!(cell.style, CellStyle::Input | CellStyle::Code)
    {
      continue;
    }
    // Definitions saved in the dump's own Initialization run first.
    if reconstructed.is_some()
      && let Some(init) =
        woxi::notebook::extract_saved_initialization(&cell.content)
    {
      unprotect_context_symbols(&cell.content);
      let _ = woxi::interpret(&init);
    }
    let code = woxi::notebook::strip_cell_context_prefix(
      reconstructed.as_deref().unwrap_or(cell.content.trim()),
    );
    // Like the Studio, unprotect the following dump's `$CellContext``
    // names before the source runs, even when the source's own
    // `Initialization` is what defines them.
    if let Some(next) = all_cells.get(idx + 1)
      && next.style == CellStyle::Output
    {
      unprotect_context_symbols(&next.content);
    }
    for stmt in woxi::split_into_statements(&code) {
      // Like the Studio, a computed own value the cells made gives way to
      // the saved one of a later widget.
      for sym in woxi::functions::graphics::computed_own_value_symbols(&stmt) {
        if !recomputed.contains(&sym) {
          recomputed.push(sym);
        }
      }
      // Evaluate once, exactly like the studio, and inspect the returned
      // expression (evaluating again would repeat the side effects).
      let eval = woxi::interpret_with_stdout(&stmt);
      let Some(expr) = eval.as_ref().ok().and_then(|r| r.expr.clone()) else {
        continue;
      };
      // `Manipulate[…, SaveDefinitions -> True]` stores the definitions its
      // body depends on in the following Output cell's widget dump, because
      // the Manipulate's own `Initialization` option is absent. The Studio
      // runs the recovered copy before instantiating, or a Demonstration's
      // helper functions look undefined — but only when the live source
      // truly has no `Initialization` of its own: Wolfram embeds this same
      // box-dump shape for an ordinary `Initialization :> …` Manipulate too,
      // and running that FullForm copy a second time (ahead of the live one
      // `ManipulateState::from_expr` runs) can leave a helper function bound
      // to a broken duplicate rule.
      let has_own_initialization =
        woxi::functions::graphics::manipulate_has_own_initialization(&expr);
      if !has_own_initialization
        && let Some(next) = all_cells.get(idx + 1)
        && next.style == CellStyle::Output
        && let Some(init) =
          woxi::notebook::extract_saved_initialization(&next.content)
      {
        woxi::functions::graphics::run_saved_initialization_keeping_session_definitions(
          &init, &recomputed,
        );
      }
      let Some(state) = manipulate::ManipulateState::from_expr(&expr) else {
        if let Ok(res) = &eval
          && res.result.starts_with("Manipulate[")
        {
          println!("!! Manipulate did NOT build a widget:");
          let snippet: String = stmt.chars().take(160).collect();
          println!("   {snippet}");
        }
        continue;
      };
      let mut state = state;
      if let Some(next) = all_cells.get(idx + 1)
        && next.style == CellStyle::Output
      {
        state.apply_saved_variables(
          &woxi::notebook::extract_saved_manipulate_variables(&next.content),
        );
      }
      // `MOVE="x=0.5,y=1"` moves the controls themselves and re-evaluates,
      // so the side displays (not just the picture) show those values.
      if let Ok(mv) = std::env::var("MOVE") {
        let saved: Vec<(String, String)> = split_top_level_commas(&mv)
          .iter()
          .filter_map(|kv| kv.split_once('='))
          .map(|(k, v)| (k.to_string(), v.to_string()))
          .collect();
        state.apply_saved_variables(&saved);
      }
      // `TOGGLE_OPENERS=1`: click every `OpenerView` section heading of the
      // control panel once (opening the closed sections) before dumping.
      if std::env::var("TOGGLE_OPENERS").is_ok() {
        for i in 0..state.controls.len() {
          if matches!(
            &state.controls[i],
            manipulate::ControlState::Heading {
              opener: Some(_),
              ..
            }
          ) {
            state.toggle_opener(i);
          }
        }
      }
      widget_count += 1;
      println!("=== Interactive widget #{widget_count} ===");
      println!("animated: {}", state.animated);
      println!("controls:");
      for (i, c) in state.controls.iter().enumerate() {
        // A control belonging to a `PaneSelector` pane the selector is not
        // currently showing is built but left off the panel.
        let hidden = !state.control_is_visible.get(i).copied().unwrap_or(true);
        let mark = if hidden { " [hidden]" } else { "" };
        let off = !state.control_is_enabled.get(i).copied().unwrap_or(true);
        let mark = if off {
          format!("{mark} [disabled]")
        } else {
          mark.to_string()
        };
        // Where the control sits relative to the one before it: on the
        // same panel line, or stacked below it within one item of a line.
        let mark = if state.stacks_under_previous_control(i) {
          format!("{mark} [stacks under previous]")
        } else if state.joins_previous_control(i) {
          format!("{mark} [joins previous line]")
        } else {
          mark
        };
        println!("  {c:?}{mark}");
        if state.joins_previous_control(i) {
          println!("    joins the previous control's line");
        }
        let offset = state.grid_column_offset(i);
        if offset > 0 {
          println!("    in grid column {} of its line", offset + 1);
        }
        // Only a control placed apart from the rest of the panel says so.
        let side = state.placement_of(i);
        if side != state.control_placement {
          println!("    placement: {side:?}");
        }
        if let Some(icon) = state.label_svg(c.name()) {
          println!("    label icon: {}x{}", icon.width, icon.height);
          // The typeset label itself, so its rendering can be inspected.
          if let Some(dir) = &svg_out_dir
            && let iced::advanced::svg::Data::Bytes(bytes) = icon.handle.data()
          {
            std::fs::create_dir_all(dir).expect("create svg out dir");
            let out = dir.join(format!(
              "widget-{widget_count}-control-{}-label.svg",
              i + 1
            ));
            std::fs::write(&out, bytes).expect("write svg");
            println!("    wrote {}", out.display());
          }
        }
        if let Some(Some((r, g, b))) = state.control_face.get(i) {
          println!("    face: rgb({r:.3}, {g:.3}, {b:.3})");
        }
      }
      if !state.state.is_empty() {
        println!("state vars:");
        for (n, v) in &state.state {
          let snippet: String = v.chars().take(100).collect();
          println!("  {n} = {snippet}");
        }
      }
      if !state.displays.is_empty() {
        println!("displays:");
        for d in &state.displays {
          let snippet: String = d.chars().take(120).collect();
          println!("  {snippet}");
        }
        println!("display trees:");
        for t in &state.display_trees {
          let dbg = format!("{t:?}");
          let snippet: String = dbg
            .chars()
            .take(
              std::env::var("DUMP_TREE_CHARS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(300),
            )
            .collect();
          println!("  {snippet}");
        }
      }
      println!("body:");
      for line in state.body.lines() {
        println!("  {line}");
      }
      println!(
        "render: graphics={} sound={} typeset={} text={:?} error={:?}",
        state.graphics_handle.is_some(),
        state.body_sound.is_some(),
        state.typeset_output.is_some(),
        state.text_output,
        state.error
      );
      // The typeset choice labels (popup/setter icons) of each discrete
      // control, so their rendering can be inspected too.
      if let Some(dir) = &svg_out_dir {
        for (ci, control) in state.controls.iter().enumerate() {
          let manipulate::ControlState::Discrete {
            value_label_svgs, ..
          } = control
          else {
            continue;
          };
          for (vi, handle) in value_label_svgs.iter().enumerate() {
            if let Some(handle) = handle
              && let iced::advanced::svg::Data::Bytes(bytes) = handle.data()
            {
              std::fs::create_dir_all(dir).expect("create svg out dir");
              let out = dir.join(format!(
                "widget-{widget_count}-control-{}-choice-{}.svg",
                ci + 1,
                vi + 1
              ));
              std::fs::write(&out, bytes).expect("write svg");
              println!("wrote {}", out.display());
            }
          }
        }
      }
      // A typeset textual result is drawn as its own SVG.
      if let Some(dir) = &svg_out_dir
        && let Some(svg) = &state.typeset_output
      {
        std::fs::create_dir_all(dir).expect("create svg out dir");
        let out = dir.join(format!("widget-{widget_count}-typeset.svg"));
        std::fs::write(&out, svg).expect("write typeset SVG");
        println!("wrote {}", out.display());
      }
      if let Some(dir) = &svg_out_dir
        && state.graphics_handle.is_some()
      {
        // Re-render through the same bindings the widget uses so the SVG
        // bytes can be captured (the iced handle doesn't expose them).
        let mut bindings = state.bindings();
        if let Ok(ov) = std::env::var("OVERRIDE") {
          for kv in split_top_level_commas(&ov) {
            if let Some((k, v)) = kv.split_once('=') {
              bindings.retain(|(n, _)| n != k);
              bindings.push((k.to_string(), v.to_string()));
            }
          }
        }
        // Like the widget's own re-evaluation, the Initialization is not
        // run again: it already ran once (with the control names it uses as
        // pattern variables left unbound) when the state was built.
        // Laid out in the `ContentSize` area (or at the width of the text
        // pane it is) with the bindings still in place, as the Studio does:
        // re-flowing re-evaluates the output, whose `Dynamic[…]`s read them.
        let render = woxi::with_scoped_globals(&bindings, || {
          woxi::interpret_with_stdout(&state.display_code(&state.body)).map(
            |res| {
              let res = manipulate::text_pane_width(&res)
                .or(state.content_width)
                .and_then(|w| manipulate::flow_to_content_width(&res, w))
                .unwrap_or(res);
              state
                .content_height
                .and_then(|h| manipulate::fit_to_content_height(&res, h))
                .unwrap_or(res)
            },
          )
        });
        if let Ok(res) = render
          && let Some(svg) = res.graphics
        {
          std::fs::create_dir_all(dir).expect("create svg out dir");
          let out = dir.join(format!("widget-{widget_count}.svg"));
          std::fs::write(&out, svg).expect("write svg");
          println!("wrote {}", out.display());
        }
      }
      if let Ok(clicks) = std::env::var("CLICKS") {
        click_pane(&mut state, &clicks, widget_count, svg_out_dir.as_deref());
      }
      if std::env::var("HOVER").is_ok() {
        hover_mouseovers(&mut state, widget_count, svg_out_dir.as_deref());
      }
      if let Ok(presses) = std::env::var("MOUSE") {
        press_mouse(&mut state, &presses, widget_count, svg_out_dir.as_deref());
      }
      if let Ok(drags) = std::env::var("HANDLE") {
        drag_handles(&mut state, &drags, widget_count, svg_out_dir.as_deref());
      }
      if let Ok(drags) = std::env::var("DRAG") {
        drag_locators(&mut state, &drags, widget_count, svg_out_dir.as_deref());
      }
      if let Some(ticks) = std::env::var("TICKS")
        .ok()
        .and_then(|t| t.parse::<usize>().ok())
      {
        if !state.playing {
          state.toggle_play();
        }
        let started = std::time::Instant::now();
        for _ in 0..ticks {
          state.advance_animation();
        }
        println!(
          "after {ticks} ticks ({:.2?}): graphics={} text={:?} error={:?}",
          started.elapsed(),
          state.graphics_handle.is_some(),
          state.text_output,
          state.error
        );
        for c in state.controls.iter().filter(|c| c.binds_variable()) {
          println!("  {} = {}", c.name(), c.current_code());
        }
        if let Some(dir) = &svg_out_dir
          && let Some(handle) = &state.graphics_handle
          && let iced::advanced::svg::Data::Bytes(bytes) = handle.data()
        {
          std::fs::create_dir_all(dir).expect("create svg out dir");
          let out = dir.join(format!("widget-{widget_count}-ticks.svg"));
          std::fs::write(&out, bytes).expect("write svg");
          println!("wrote {}", out.display());
        }
      }
      for k in std::env::var("PRESS_PICTURE")
        .unwrap_or_default()
        .split(',')
        .filter_map(|k| k.trim().parse::<usize>().ok())
      {
        let Some(region) = state.button_regions.get(k) else {
          println!("picture button {k}: no such button");
          continue;
        };
        let action = region.action.clone();
        println!("picture button {k}: {action}");
        state.apply_button_action(&action);
        println!("error={:?}", state.error);
        for (n, v) in &state.state {
          println!("  {n} = {v}");
        }
        if let Some(dir) = &svg_out_dir
          && let Some(handle) = &state.graphics_handle
          && let iced::advanced::svg::Data::Bytes(bytes) = handle.data()
        {
          std::fs::create_dir_all(dir).expect("create svg out dir");
          let out = dir.join(format!("widget-{widget_count}-press.svg"));
          std::fs::write(&out, bytes).expect("write svg");
          println!("wrote {}", out.display());
        }
      }
      // `REFRESH_TICKS` without `PRESS_BUTTONS`: the widget as it stands
      // (e.g. after a `MOVE` that starts a simulation) is driven by the
      // timer alone.
      if std::env::var("PRESS_BUTTONS").is_err()
        && let Some(k) = std::env::var("REFRESH_TICKS")
          .ok()
          .and_then(|t| t.parse::<usize>().ok())
      {
        let mut st = state.clone();
        println!("wants_tick={}", st.wants_tick());
        let started = std::time::Instant::now();
        for _ in 0..k {
          tick_delay();
          if st.wants_tick() {
            st.tick();
          }
        }
        println!(
          "after {k} refresh ticks ({:.2?}): wants_tick={} error={:?}",
          started.elapsed(),
          st.wants_tick(),
          st.error
        );
        for (n, v) in &st.state {
          println!("  {n} = {v}");
        }
        if let Some(dir) = &svg_out_dir
          && let Some(handle) = &st.graphics_handle
          && let iced::advanced::svg::Data::Bytes(bytes) = handle.data()
        {
          let out = dir.join(format!("widget-{widget_count}-refresh.svg"));
          std::fs::write(&out, bytes).expect("write svg");
          println!("wrote {}", out.display());
        }
      }
      if std::env::var("PRESS_BUTTONS").is_ok() {
        let mut st = state;
        // Control-bar buttons and the buttons laid out in the body's
        // display trees (`Column[{…, Row[{Button[…], …}]}]`), by label.
        let mut buttons: Vec<(String, String)> = st
          .controls
          .iter()
          .filter_map(|c| match c {
            manipulate::ControlState::Button { action, label, .. } => {
              Some((label.clone(), action.clone()))
            }
            _ => None,
          })
          .collect();
        collect_display_buttons(&st.display_trees, &mut buttons);
        let want = std::env::var("PRESS_BUTTONS").unwrap_or_default();
        // An explicit comma-separated list presses those buttons in the
        // order given (a label may repeat); empty or `1` presses them all.
        let actions: Vec<String> = if want.is_empty() || want == "1" {
          buttons.iter().map(|(_, a)| a.clone()).collect()
        } else {
          want
            .split(',')
            .filter_map(|w| {
              let hit = buttons.iter().find(|(l, _)| l == w);
              if hit.is_none() {
                println!("no button labeled {w:?}");
              }
              hit.map(|(_, a)| a.clone())
            })
            .collect()
        };
        for a in actions {
          st.apply_button_action(&a);
          println!(
            "after `{a}`: graphics={} text={:?} error={:?}",
            st.graphics_handle.is_some(),
            st.text_output,
            st.error
          );
          for (n, v) in &st.state {
            println!("  {n} = {v}");
          }
          // An action that paused shows its remaining steps on the timer;
          // fast-forward through them, dumping the variables of each.
          let mut step = 0;
          while st.pause_deadline.is_some() {
            step += 1;
            st.pause_deadline = Some(std::time::Instant::now());
            st.tick();
            println!(
              "  -- pause step {step} (sound={}):",
              st.emitted_sound.take().is_some()
            );
            for (n, v) in &st.state {
              println!("    {n} = {v}");
            }
          }
          if let Some(k) = std::env::var("REFRESH_TICKS")
            .ok()
            .and_then(|t| t.parse::<usize>().ok())
          {
            println!("wants_tick={}", st.wants_tick());
            let started = std::time::Instant::now();
            for _ in 0..k {
              tick_delay();
              if st.wants_tick() {
                st.tick();
              }
            }
            println!(
              "after {k} refresh ticks ({:.2?}): wants_tick={} error={:?}",
              started.elapsed(),
              st.wants_tick(),
              st.error
            );
            for (n, v) in &st.state {
              println!("  {n} = {v}");
            }
            if let Some(dir) = &svg_out_dir
              && let Some(handle) = &st.graphics_handle
              && let iced::advanced::svg::Data::Bytes(bytes) = handle.data()
            {
              let out = dir.join(format!("widget-{widget_count}-refresh.svg"));
              std::fs::write(&out, bytes).expect("write svg");
              println!("wrote {}", out.display());
            }
          }
        }
      }
      println!();
    }
  }
  println!("Interactive widgets built: {widget_count}");
}

/// Click the widget's first `ClickPane` at each `;`-separated `x,y` pane
/// coordinate of `clicks`, dumping the variables after every click.
fn click_pane(
  state: &mut manipulate::ManipulateState,
  clicks: &str,
  widget: usize,
  svg_out_dir: Option<&std::path::Path>,
) {
  for (k, click) in clicks.split(';').enumerate() {
    let Some(region) = state.click_regions.first().cloned() else {
      println!("!! no ClickPane to click");
      return;
    };
    let Some((gx, gy)) = click.split_once(',').and_then(|(x, y)| {
      Some((x.trim().parse::<f64>().ok()?, y.trim().parse::<f64>().ok()?))
    }) else {
      continue;
    };
    let h = &region.hit;
    let fx = ((gx - h.x_min) / (h.x_max - h.x_min)) as f32;
    let fy = ((h.y_max - gy) / (h.y_max - h.y_min)) as f32;
    state.pointer =
      (region.x + fx * region.width, region.y + fy * region.height);
    state.apply_pane_click();
    println!(
      "after click {} at {{{gx}, {gy}}}: error={:?}",
      k + 1,
      state.error
    );
    for (n, v) in &state.state {
      let snippet: String = v.chars().take(200).collect();
      println!("  {n} = {snippet}");
    }
    if let (Some(dir), Some(svg)) = (svg_out_dir, state.current_svg()) {
      let out = dir.join(format!("widget-{widget}-click-{}.svg", k + 1));
      std::fs::write(&out, svg).expect("write svg");
      println!("wrote {}", out.display());
    }
  }
}

/// Press and release the pointer over the picture's mouse `EventHandler` at
/// each `;`-separated `x,y` graphics coordinate of `presses`, dumping the
/// variables after every press.
/// Drag each `k=x,y` locator handle of the picture to that graphics point
/// and release it.
fn drag_handles(
  state: &mut manipulate::ManipulateState,
  drags: &str,
  widget: usize,
  svg_out_dir: Option<&std::path::Path>,
) {
  for (n, drag) in drags.split(';').enumerate() {
    let Some((k, point)) = drag.split_once('=') else {
      continue;
    };
    let Some(region) = k
      .trim()
      .parse::<usize>()
      .ok()
      .and_then(|k| state.handle_regions.get(k).cloned())
    else {
      println!("handle {k}: no such locator handle");
      continue;
    };
    let Some((gx, gy)) = point.split_once(',').and_then(|(x, y)| {
      Some((x.trim().parse::<f64>().ok()?, y.trim().parse::<f64>().ok()?))
    }) else {
      continue;
    };
    state.mouse_moved(
      region.x + region.width / 2.0,
      region.y + region.height / 2.0,
    );
    if !state.handle_press() {
      println!("handle {k}: the press missed it");
      continue;
    }
    if let Some((px, py)) = region.pixel_at(gx, gy) {
      state.mouse_moved(px, py);
    }
    state.mouse_up();
    println!("after dragging handle {drag}: error={:?}", state.error);
    for (name, v) in &state.state {
      let snippet: String = v.chars().take(200).collect();
      println!("  {name} = {snippet}");
    }
    if let (Some(dir), Some(svg)) = (svg_out_dir, state.current_svg()) {
      let out = dir.join(format!("widget-{widget}-handle-{}.svg", n + 1));
      std::fs::write(&out, svg).expect("write svg");
      println!("wrote {}", out.display());
    }
  }
}

/// Drag each `name=x,y` 2D control to its point and release it.
fn drag_locators(
  state: &mut manipulate::ManipulateState,
  drags: &str,
  widget: usize,
  svg_out_dir: Option<&std::path::Path>,
) {
  for (k, drag) in drags.split(';').enumerate() {
    let Some((name, point)) = drag.split_once('=') else {
      continue;
    };
    let coords: Vec<f64> = point
      .split(',')
      .filter_map(|c| c.trim().parse::<f64>().ok())
      .collect();
    let Some(idx) = state.controls.iter().position(|c| {
      c.name() == name.trim()
        && matches!(c, manipulate::ControlState::Slider2D { .. })
    }) else {
      println!("drag {name}: no such 2D control");
      continue;
    };
    if let [x, y] = coords[..] {
      state.slider2d_change(idx, 0, x);
      state.slider2d_change(idx, 1, y);
    }
    let ended = state.slider2d_release();
    state.reevaluate();
    println!("after drag {drag} (end function ran: {ended}):");
    for (n, v) in &state.state {
      println!("  {n} = {v}");
    }
    for c in &state.controls {
      if c.name() == name.trim() {
        println!("  {} = {}", c.name(), c.current_code());
      }
    }
    if let (Some(dir), Some(svg)) = (svg_out_dir, state.current_svg()) {
      std::fs::create_dir_all(dir).expect("create svg out dir");
      let out = dir.join(format!("widget-{widget}-drag-{}.svg", k + 1));
      std::fs::write(&out, svg).expect("write svg");
      println!("wrote {}", out.display());
    }
  }
}

fn press_mouse(
  state: &mut manipulate::ManipulateState,
  presses: &str,
  widget: usize,
  svg_out_dir: Option<&std::path::Path>,
) {
  for (k, press) in presses.split(';').enumerate() {
    let Some(frame) = state
      .mouse_region
      .as_ref()
      .and_then(|r| r.frames.first().cloned())
    else {
      println!("!! no mouse EventHandler with a graphic to press");
      return;
    };
    let to_pixel = |point: &str| {
      let (x, y) = point.split_once(',')?;
      let gx = x.trim().parse::<f64>().ok()?;
      let gy = y.trim().parse::<f64>().ok()?;
      let fx = ((gx - frame.x_min) / (frame.x_max - frame.x_min)) as f32;
      let fy = ((frame.y_max - gy) / (frame.y_max - frame.y_min)) as f32;
      Some((frame.x + fx * frame.width, frame.y + fy * frame.height))
    };
    let Some(path) = press
      .split('>')
      .map(to_pixel)
      .collect::<Option<Vec<(f32, f32)>>>()
    else {
      continue;
    };
    state.mouse_moved(path[0].0, path[0].1);
    state.mouse_down();
    for (px, py) in &path[1..] {
      state.mouse_moved(*px, *py);
    }
    state.mouse_up();
    println!("after press {} at {press}: error={:?}", k + 1, state.error);
    for (n, v) in &state.state {
      let snippet: String = v.chars().take(200).collect();
      println!("  {n} = {snippet}");
    }
    if let (Some(dir), Some(svg)) = (svg_out_dir, state.current_svg()) {
      let out = dir.join(format!("widget-{widget}-mouse-{}.svg", k + 1));
      std::fs::write(&out, svg).expect("write svg");
      println!("wrote {}", out.display());
    }
  }
}

/// Split an `OVERRIDE` list on the commas that are not nested inside
/// brackets, so list values such as `step={1,2,3}` stay whole.
fn split_top_level_commas(s: &str) -> Vec<&str> {
  let mut parts = Vec::new();
  let mut depth = 0i32;
  let mut start = 0;
  for (i, ch) in s.char_indices() {
    match ch {
      '{' | '[' | '(' => depth += 1,
      '}' | ']' | ')' => depth -= 1,
      ',' if depth == 0 => {
        parts.push(&s[start..i]);
        start = i + 1;
      }
      _ => {}
    }
  }
  parts.push(&s[start..]);
  parts
}

/// The `(label, action)` of every button in the display trees, in reading
/// order.
fn collect_display_buttons(
  trees: &[woxi::functions::graphics::DisplayNode],
  out: &mut Vec<(String, String)>,
) {
  use woxi::functions::graphics::DisplayNode;
  fn label_of(node: &DisplayNode) -> String {
    match node {
      DisplayNode::Text { runs } => {
        runs.iter().map(|r| r.text.as_str()).collect()
      }
      DisplayNode::Static { text, .. } => text.clone(),
      _ => String::new(),
    }
  }
  fn walk(node: &DisplayNode, out: &mut Vec<(String, String)>) {
    match node {
      DisplayNode::Button { label, action, .. } => {
        out.push((label_of(label), action.clone()))
      }
      DisplayNode::Panel(child) | DisplayNode::Toggler { label: child, .. } => {
        walk(child, out)
      }
      DisplayNode::Grid(rows, ..) => {
        for cell in rows.iter().flatten() {
          walk(cell, out);
        }
      }
      DisplayNode::Column(children) | DisplayNode::Row(children) => {
        for c in children {
          walk(c, out);
        }
      }
      _ => {}
    }
  }
  for t in trees {
    walk(t, out);
  }
}

/// Wait `TICK_DELAY_MS` milliseconds (none when unset).
fn tick_delay() {
  if let Some(ms) = std::env::var("TICK_DELAY_MS")
    .ok()
    .and_then(|t| t.parse::<u64>().ok())
  {
    std::thread::sleep(std::time::Duration::from_millis(ms));
  }
}

/// Rest the pointer on the middle of each `Mouseover` region in turn and
/// report (and, with `svg_out_dir`, write) the hovered picture.
fn hover_mouseovers(
  state: &mut manipulate::ManipulateState,
  widget_count: usize,
  svg_out_dir: Option<&std::path::Path>,
) {
  let regions = state.mouseover_regions.clone();
  println!("mouseover regions: {}", regions.len());
  for (k, r) in regions.iter().enumerate() {
    state.mouse_moved(r.x + r.width / 2.0, r.y + r.height / 2.0);
    println!(
      "  hover {k} at ({:.0}, {:.0}) {:.0}x{:.0}: shown={}",
      r.x,
      r.y,
      r.width,
      r.height,
      state.hover_svg.is_some()
    );
    if let (Some(dir), Some(svg)) = (svg_out_dir, &state.hover_svg) {
      std::fs::create_dir_all(dir).expect("create svg out dir");
      let out = dir.join(format!("widget-{widget_count}-hover-{k}.svg"));
      std::fs::write(&out, svg).expect("write svg");
      println!("wrote {}", out.display());
    }
  }
  state.mouse_left();
}
