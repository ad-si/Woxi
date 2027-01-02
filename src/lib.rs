use pest::iterators::Pair;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use thiserror::Error;

pub mod epoch;
pub mod evaluator;
pub mod expr_list;
pub mod functions;
pub mod helpers;
pub mod lsp;
pub mod named_characters;
pub mod notebook;
pub mod syntax;
pub mod utils;
pub mod vfs;
#[cfg(target_arch = "wasm32")]
pub mod wasm;

/// Give every `<text>` of an SVG without a font family the sans-serif face
/// Wolfram sets graphics text in, so a renderer's own default (often a serif
/// face) never shows through.
pub use evaluator::dispatch::io_functions::with_default_text_family;
pub use expr_list::ExprList;
pub use functions::graphics::{ScrollPane, scroll_pane_parts};

pub use woxi_parser::{Rule, WolframParser};

#[derive(Clone)]
enum StoredValue {
  // Keys keep their input-form string (used for lookup comparisons); values
  // stay structured ASTs so large associations never round-trip through the
  // parser on access.
  Association(Vec<(String, syntax::Expr)>),
  Raw(String),           // keep evaluated textual value
  ExprVal(syntax::Expr), // keep as structured AST for fast Part access
}
thread_local! {
    static ENV: crate::epoch::EpochCell<HashMap<String, StoredValue>> = crate::epoch::EpochCell::new(HashMap::new());
    // The DownValues of each symbol, in the order they are tried.
    static FUNC_DEFS: crate::epoch::EpochCell<HashMap<String, Vec<evaluator::stored_rule::StoredRule>>> = crate::epoch::EpochCell::new(HashMap::new());
    // Memoized literal-argument definitions (the `f[x_] := f[x] = …` idiom):
    // function name -> (joined argument key -> (arg Exprs, stored value)).
    // Kept separate from FUNC_DEFS so dispatch is O(1) per memoized value
    // instead of linearly scanning thousands of accumulated literal DownValues
    // (which made memoization O(n²)). The arg Exprs are retained so the
    // entries can be reconstructed as rules for DownValues introspection.
    pub static MEMO_VALUES: crate::epoch::EpochCell<HashMap<String, HashMap<String, (Vec<syntax::Expr>, syntax::Expr)>>> = crate::epoch::EpochCell::new(HashMap::new());
    // Function attributes (e.g., Listable, Flat, etc.)
    static FUNC_ATTRS: crate::epoch::EpochCell<HashMap<String, evaluator::Attributes>> = crate::epoch::EpochCell::new(HashMap::new());
    // Builtin attributes that have been explicitly removed (via Unprotect,
    // ClearAttributes, or ClearAll). Subtracted from `Attributes[sym]` so
    // that e.g. `Unprotect[Pi]; Attributes[Pi]` no longer contains
    // `Protected`. Re-adding via SetAttributes/Protect prunes the entry.
    pub static FUNC_ATTRS_REMOVED: crate::epoch::EpochCell<HashMap<String, evaluator::Attributes>> = crate::epoch::EpochCell::new(HashMap::new());
    // Function options (e.g., Options[f] = {a -> 1})
    pub static FUNC_OPTIONS: crate::epoch::EpochCell<HashMap<String, Vec<syntax::Expr>>> = crate::epoch::EpochCell::new(HashMap::new());
    // Track whether Options[f] was set with `:=` (SetDelayed) so Definition can
    // re-emit the matching operator. Symbols set with plain `=` are absent.
    pub static FUNC_OPTIONS_DELAYED: crate::epoch::EpochCell<std::collections::HashSet<String>> = crate::epoch::EpochCell::new(std::collections::HashSet::new());
    // Obsolete package functions that already issued their one-per-session
    // `General::obsfun` warning.
    pub static OBSOLETE_WARNED: crate::epoch::EpochCell<std::collections::HashSet<String>> = crate::epoch::EpochCell::new(std::collections::HashSet::new());
    // UpValues: tag symbol -> its rules
    // Stored by tag symbol; checked during evaluation when a function's arguments contain the tag as head
    pub(crate) static UPVALUES: crate::epoch::EpochCell<HashMap<String, Vec<evaluator::symbol_values::UpValue>>> = crate::epoch::EpochCell::new(HashMap::new());
    // Track Part evaluation nesting depth for Part::partd warnings
    static PART_DEPTH: RefCell<usize> = const { RefCell::new(0) };
    // Track evaluation recursion depth for $RecursionLimit enforcement
    pub static RECURSION_DEPTH: Cell<usize> = const { Cell::new(0) };
    // Set to the `TerminatedEvaluation` tag while a resource-limit overrun
    // unwinds. See `recursion_limit_exceeded`.
    static TERMINATION_IN_FLIGHT: Cell<Option<&'static str>> = const { Cell::new(None) };
    // Reap/Sow stack: each Reap call pushes a Vec to collect (value, tag) pairs
    pub static SOW_STACK: RefCell<Vec<Vec<(syntax::Expr, syntax::Expr)>>> = const { RefCell::new(Vec::new()) };
    // Context stack for Begin/End: stores the context strings pushed by Begin[]
    static CONTEXT_STACK: crate::epoch::EpochCell<Vec<String>> = const { crate::epoch::EpochCell::new(Vec::new()) };
    // Stack of saved $ContextPath values, pushed by BeginPackage[] and
    // popped by EndPackage[]. The top entry (when present) is the
    // currently-active path; an empty stack falls back to the System`/Global`
    // default.
    static CONTEXT_PATH_STACK: crate::epoch::EpochCell<Vec<Vec<String>>> = const { crate::epoch::EpochCell::new(Vec::new()) };
    // `$ContextPath` while no `BeginPackage[]` is open. The stack is empty
    // then, so an assignment made at top level needs somewhere of its own to
    // live; `EndPackage[]` falls back to it once the stack drains.
    static CONTEXT_PATH_BASE: crate::epoch::EpochCell<Option<Vec<String>>> = const { crate::epoch::EpochCell::new(None) };
    // Extra packages registered by `BeginPackage[]` (and the explicit second
    // argument). `$Packages` returns these prepended to the canonical
    // `{"System`", "Global`"}` baseline.
    pub static PACKAGES_EXTRA: crate::epoch::EpochCell<Vec<String>> = const { crate::epoch::EpochCell::new(Vec::new()) };
    // Current option bindings for OptionValue during function evaluation
    // Stack of (function_name, Vec<(option_name, option_value)>)
    pub static OPTION_VALUE_CONTEXT: crate::epoch::EpochCell<Vec<(String, Vec<(String, syntax::Expr)>)>> = const { crate::epoch::EpochCell::new(Vec::new()) };
    // Inline OptionsPattern defaults: func_name -> Vec of Option<Vec<Expr>> per overload
    // When OptionsPattern[{a -> a0, ...}] is used, stores the inline defaults for that overload
    pub static FUNC_OPTS_INLINE: crate::epoch::EpochCell<HashMap<String, Vec<Option<Vec<syntax::Expr>>>>> = crate::epoch::EpochCell::new(HashMap::new());
    // Evaluation stack: tracks the chain of function calls currently being evaluated.
    // Used to produce stack traces when evaluation errors/messages occur.
    pub static EVAL_STACK: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    // Last captured stack trace: set when an EvaluationError propagates through
    // the function call evaluation, so the top-level handler can print it.
    pub static LAST_ERROR_TRACE: RefCell<Option<String>> = const { RefCell::new(None) };
}

#[derive(Error, Debug)]
pub enum InterpreterError {
  #[error("Parse error: {0}")]
  ParseError(#[from] Box<pest::error::Error<Rule>>),
  #[error("Empty input")]
  EmptyInput,
  #[error("Evaluation error: {0}")]
  EvaluationError(String),
  /// `Return[value, head]`, on its way out to the nearest enclosing `head`.
  /// (`Return[value]` is no signal: see `evaluator::take_return`.)
  #[error("Return")]
  ReturnFrom(Box<syntax::Expr>, String),
  #[error("Break")]
  BreakSignal,
  #[error("Continue")]
  ContinueSignal,
  #[error("Throw")]
  ThrowValue(Box<syntax::Expr>, Option<Box<syntax::Expr>>),
  #[error("$Aborted")]
  Abort,
  /// A resource limit — so far only `$RecursionLimit` — was exceeded. Like
  /// `Abort`, this unwinds the whole evaluation; the top level reports it
  /// as `TerminatedEvaluation[<tag>]`.
  #[error("TerminatedEvaluation")]
  Terminated(&'static str),
  /// Internal signal for tail-call optimization (never user-visible)
  #[error("TailCall")]
  TailCall(Box<syntax::Expr>),
  /// Internal signal for Goto[tag] — caught by CompoundExpression
  #[error("Goto")]
  GotoSignal(Box<syntax::Expr>),
}

/// A playable audio output captured during evaluation. Visual hosts (the
/// Woxi Playground and Woxi Studio) render it as a graphical audio player.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioOutput {
  /// Base64-encoded audio data. Empty when the data is unavailable (e.g. a
  /// file-backed `Audio` whose file cannot be read, as in the browser
  /// playground) — hosts still render the player chrome, it just cannot play.
  pub base64: String,
  /// MIME type of the encoded data (e.g. "audio/wav", "audio/flac").
  pub mime: String,
  /// Display label — the file name for file-backed `Audio` objects.
  pub label: Option<String>,
  /// Whether the audio is played through controls drawn in the captured
  /// graphics (the play/stop buttons in front of a displayed `MusicScore`)
  /// rather than a separate player.
  pub embedded: bool,
}

/// Extended result type that includes both stdout and the result
#[derive(Debug, Clone)]
pub struct InterpretResult {
  pub stdout: String,
  pub result: String,
  /// The final value as an expression tree, for hosts that want structure
  /// rather than the formatted `result` text. `None` when the evaluation
  /// produced no top-level value.
  pub expr: Option<syntax::Expr>,
  pub graphics: Option<String>,
  pub output_svg: Option<String>,
  /// Playable audio (synthesized from Play/Sound, or an Audio object), if any.
  pub sound: Option<AudioOutput>,
  pub warnings: Vec<String>,
}

pub fn parse(
  input: &str,
) -> Result<pest::iterators::Pairs<'_, Rule>, Box<pest::error::Error<Rule>>> {
  WolframParser::parse_wolfram(input)
}

/// The generator behind a seeded random stream: the pseudo-random ChaCha8
/// generator `SeedRandom[n]` selects, or a quasi-random (low-discrepancy)
/// sequence picked with `SeedRandom[n, Method -> {"MKL", Method -> …}]`.
#[derive(Clone, Debug)]
pub enum SeededRng {
  Pseudo(Box<ChaCha8Rng>),
  Quasi(crate::functions::math_ast::QuasiRng),
}

impl rand::TryRng for SeededRng {
  type Error = std::convert::Infallible;

  fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
    match self {
      SeededRng::Pseudo(r) => r.try_next_u32(),
      SeededRng::Quasi(r) => r.try_next_u32(),
    }
  }

  fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
    match self {
      SeededRng::Pseudo(r) => r.try_next_u64(),
      SeededRng::Quasi(r) => r.try_next_u64(),
    }
  }

  fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Self::Error> {
    match self {
      SeededRng::Pseudo(r) => r.try_fill_bytes(dst),
      SeededRng::Quasi(r) => r.try_fill_bytes(dst),
    }
  }
}

// Global RNG state: None = use the thread-local rand::rng(), Some = use the
// seeded generator.
thread_local! {
    static SEEDED_RNG: crate::epoch::EpochCell<Option<SeededRng>> = const { crate::epoch::EpochCell::new(None) };
}

/// Seed the global RNG with a specific seed value (SeedRandom[n]).
pub fn seed_rng(seed: u64) {
  SEEDED_RNG.with(|rng| {
    *rng.borrow_mut() =
      Some(SeededRng::Pseudo(Box::new(ChaCha8Rng::seed_from_u64(seed))));
  });
}

/// Make a quasi-random sequence the global generator, restarting it.
pub fn set_quasi_rng(generator: crate::functions::math_ast::QuasiRng) {
  SEEDED_RNG.with(|rng| {
    *rng.borrow_mut() = Some(SeededRng::Quasi(generator));
  });
}

/// Reset the global RNG to non-deterministic mode (SeedRandom[]).
pub fn unseed_rng() {
  SEEDED_RNG.with(|rng| {
    *rng.borrow_mut() = None;
  });
}

/// Snapshot the current RNG state (used by `BlockRandom` to localize any
/// `SeedRandom` calls made inside its body).
pub fn snapshot_rng_state() -> Option<SeededRng> {
  SEEDED_RNG.with(|rng| rng.borrow().clone())
}

/// Restore a previously snapshotted RNG state (see [`snapshot_rng_state`]).
pub fn restore_rng_state(state: Option<SeededRng>) {
  SEEDED_RNG.with(|rng| {
    *rng.borrow_mut() = state;
  });
}

/// Execute a closure with a mutable reference to the current RNG.
/// Uses the seeded RNG if set, otherwise falls back to rand::rng().
pub fn with_rng<F, R>(f: F) -> R
where
  F: FnOnce(&mut dyn rand::Rng) -> R,
{
  SEEDED_RNG.with(|cell| {
    let mut borrow = cell.borrow_mut();
    if let Some(ref mut seeded) = *borrow {
      f(seeded)
    } else {
      f(&mut rand::rng())
    }
  })
}

// Captured output from Print statements
thread_local! {
    static CAPTURED_STDOUT: RefCell<String> = const { RefCell::new(String::new()) };
}

// Quiet print mode — suppresses Print's stdout output while still
// capturing to the internal buffer. Used by conformance tests to
// separate Print side-effects from expression results.
thread_local! {
    static QUIET_PRINT: RefCell<bool> = const { RefCell::new(false) };
}

/// Enable/disable quiet print mode (suppresses Print's stdout output).
pub fn set_quiet_print(enabled: bool) {
  QUIET_PRINT.with(|q| *q.borrow_mut() = enabled);
}

/// Check if quiet print mode is enabled.
pub fn is_quiet_print() -> bool {
  QUIET_PRINT.with(|q| *q.borrow())
}

// Interactive-stdin mode — lets `Input[]` / `InputString[]` consume the
// process's standard input, the way `wolframscript -file` does. Off by
// default so embedders that don't own stdin (the wasm playground, the
// Jupyter kernel, the Python bindings, unit tests) keep the
// non-interactive `EndOfFile` behavior instead of blocking on a stream
// that will never deliver a line.
thread_local! {
    static STDIN_INPUT: RefCell<bool> = const { RefCell::new(false) };
}

/// Enable/disable reading `Input[]` / `InputString[]` from standard input.
pub fn set_stdin_input(enabled: bool) {
  STDIN_INPUT.with(|s| *s.borrow_mut() = enabled);
}

/// Check whether `Input[]` / `InputString[]` may read from standard input.
pub fn is_stdin_input() -> bool {
  STDIN_INPUT.with(|s| *s.borrow())
}

/// Read one line from standard input for `Input[]` / `InputString[]`,
/// with the trailing newline stripped. Returns `None` at end of input, or
/// when interactive stdin is disabled — both of which the callers turn
/// into `EndOfFile`.
pub fn read_stdin_line() -> Option<String> {
  if !is_stdin_input() {
    return None;
  }
  use std::io::BufRead as _;
  let mut line = String::new();
  match std::io::stdin().lock().read_line(&mut line) {
    Ok(0) | Err(_) => None,
    Ok(_) => {
      if line.ends_with('\n') {
        line.pop();
        if line.ends_with('\r') {
          line.pop();
        }
      }
      Some(line)
    }
  }
}

// Visual display mode flag — set by interpret_with_stdout to enable
// rendering of display wrappers like TableForm as SVG grids
thread_local! {
    static VISUAL_MODE: RefCell<bool> = const { RefCell::new(false) };
}

thread_local! {
    static MOUSE_POSITION: std::cell::Cell<Option<(f64, f64)>> =
      const { std::cell::Cell::new(None) };
}

/// Set (or clear) the pointer position, in graphics coordinates, that
/// `MousePosition["Graphics"]` reports in visual mode. A live widget sets
/// it while running the action of a mouse event over a graphic.
pub fn set_mouse_position(pos: Option<(f64, f64)>) {
  MOUSE_POSITION.with(|m| m.set(pos));
}

/// The pointer position set by [`set_mouse_position`].
pub fn mouse_position() -> Option<(f64, f64)> {
  MOUSE_POSITION.with(std::cell::Cell::get)
}

thread_local! {
    static CLOCK_TIME: std::cell::Cell<Option<f64>> =
      const { std::cell::Cell::new(None) };
}

/// Set (or clear) how many seconds the `Clock[…]`s of a live widget have been
/// running. A widget sets it while evaluating its body; without it a clock
/// stands at its starting value.
pub fn set_clock_time(seconds: Option<f64>) {
  CLOCK_TIME.with(|c| c.set(seconds));
}

/// The running time set by [`set_clock_time`].
pub fn clock_time() -> Option<f64> {
  CLOCK_TIME.with(std::cell::Cell::get)
}

thread_local! {
    static TIMED_REFRESH: std::cell::Cell<Option<f64>> =
      const { std::cell::Cell::new(None) };
}

/// Note that an evaluation ran `Refresh[expr, UpdateInterval -> t]` with a
/// finite `t`: a front end re-evaluates the enclosing `Dynamic` every `t`
/// seconds, even when none of its tracked symbols changed. When several
/// timed `Refresh`es ran, the shortest interval wins.
pub fn request_timed_refresh(seconds: f64) {
  TIMED_REFRESH.with(|r| {
    let shortest = r.get().map_or(seconds, |s| s.min(seconds));
    r.set(Some(shortest));
  });
}

/// The shortest `UpdateInterval` (in seconds) of the timed refreshes
/// requested since the last call (see [`request_timed_refresh`]), or `None`
/// when none ran; clears the request.
pub fn take_timed_refresh() -> Option<f64> {
  TIMED_REFRESH.with(|r| r.replace(None))
}

/// Whether the interpreter is in visual (notebook-like) display mode, where
/// front-end-only behaviors apply (e.g. `Defer[expr]` shows `expr` without
/// its wrapper). False in plain CLI/script mode, which matches wolframscript.
pub fn is_visual_mode() -> bool {
  VISUAL_MODE.with(|v| *v.borrow())
}

// REPL session flag — set by the `woxi repl` command. It enables persistent
// `%` / `Out[]` history caching across evaluations in the same process and
// switches the printed result to the OutputForm digits wolframscript's
// terminal REPL shows (see `to_display_precision`). It does not turn on the
// SVG/notebook rendering that VISUAL_MODE controls.
thread_local! {
    static REPL_MODE: RefCell<bool> = const { RefCell::new(false) };
}

/// Enable or disable REPL session mode (persistent `%` / `Out[]` history plus
/// OutputForm number display).
pub fn set_repl_mode(enabled: bool) {
  REPL_MODE.with(|v| *v.borrow_mut() = enabled);
}

/// Whether the terminal REPL (`woxi repl`) is driving evaluation.
pub fn is_repl_mode() -> bool {
  REPL_MODE.with(|v| *v.borrow())
}

/// Whether output history (`%` / `Out[]`) should persist across evaluations.
/// True in both visual (notebook) mode and terminal REPL mode. Plain
/// `interpret` — the `woxi eval` / script path, one fresh process per
/// program — neither records nor consults history, so `%` collapses to
/// `Out[0]` exactly as it does in wolframscript's script mode.
pub fn output_history_enabled() -> bool {
  VISUAL_MODE.with(|v| *v.borrow()) || REPL_MODE.with(|v| *v.borrow())
}

// Dark mode flag — when true, SVG output uses a dark color palette
thread_local! {
    static DARK_MODE: RefCell<bool> = const { RefCell::new(false) };
}

pub fn is_dark_mode() -> bool {
  DARK_MODE.with(|d| *d.borrow())
}

pub fn set_dark_mode(enabled: bool) {
  DARK_MODE.with(|d| *d.borrow_mut() = enabled);
}

/// Run `f` in light mode, whatever the current theme. Bitmaps are painted on
/// white paper, so what goes on them must not take a dark page's colors.
pub(crate) fn with_light_mode<T>(f: impl FnOnce() -> T) -> T {
  struct Restore(bool);
  impl Drop for Restore {
    fn drop(&mut self) {
      set_dark_mode(self.0);
    }
  }
  let _restore = Restore(is_dark_mode());
  set_dark_mode(false);
  f()
}

// Captured graphical output (SVG) from Plot and related functions
thread_local! {
    static CAPTURED_GRAPHICS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

// Captured GraphicsBox expression (Mathematica .nb format) from Graphics/Plot
thread_local! {
    static CAPTURED_GRAPHICSBOX: RefCell<Option<String>> = const { RefCell::new(None) };
}

// Captured SVG rendering of the text output (always generated, with superscripts etc.)
thread_local! {
    static CAPTURED_OUTPUT_SVG: RefCell<Option<String>> = const { RefCell::new(None) };
}

// Captured playable audio (from Play/Sound synthesis or an Audio object).
// The visual hosts turn this into a graphical audio player.
thread_local! {
    static CAPTURED_SOUND: RefCell<Option<AudioOutput>> = const { RefCell::new(None) };
}

// Samples (with their rate) of every `EmitSound` since the capture buffer was
// last cleared. Successive `EmitSound` calls queue up one after another, so a
// button that emits several sounds (e.g. the notes of a scale) plays them all
// in order instead of only the last.
thread_local! {
    static EMITTED_SAMPLES: RefCell<Option<(functions::sound::Channels, u32)>> = const { RefCell::new(None) };
}

// Most-recent evaluated expression for `%` / `Out[]` shortcuts. Set by
// `interpret_with_stdout` after each successful evaluation and consulted by
// the `Out[]` dispatch path. Kept alongside the numbered history below
// because hosts that don't maintain `$Line` (woxi-studio, the playground)
// still need `%` to reach the previous cell's result.
thread_local! {
    static LAST_OUTPUT_EXPR: RefCell<Option<syntax::Expr>> = const { RefCell::new(None) };
}

// Numbered output history: `$Line` at the time of evaluation → the value
// that line produced. This is what makes `Out[9]` / `%9` — and the
// relative `%%…` forms, which resolve to `Out[$Line - k]` — return real
// values in a session that numbers its input lines (the terminal REPL and
// the Jupyter kernel).
thread_local! {
    static OUTPUT_HISTORY: crate::epoch::EpochCell<std::collections::HashMap<i128, syntax::Expr>> =
      crate::epoch::EpochCell::new(std::collections::HashMap::new());
}

/// Stash an evaluated expression so subsequent `%` / `Out[]` references
/// can resolve to it. Called from `interpret_with_stdout` after success.
fn set_last_output(expr: syntax::Expr) {
  let line = current_line();
  if line_numbering_enabled() && line > 0 {
    OUTPUT_HISTORY.with(|c| c.borrow_mut().insert(line, expr.clone()));
  }
  LAST_OUTPUT_EXPR.with(|c| *c.borrow_mut() = Some(expr));
}

/// Retrieve the most recent stashed expression, if any.
pub fn get_last_output() -> Option<syntax::Expr> {
  LAST_OUTPUT_EXPR.with(|c| c.borrow().clone())
}

/// The value produced on input line `line`, if that line has been
/// evaluated in this session. Backs `Out[k]`.
pub fn get_output_at_line(line: i128) -> Option<syntax::Expr> {
  OUTPUT_HISTORY.with(|c| c.borrow().get(&line).cloned())
}

/// Whether the host numbers its input lines, i.e. assigns `$Line` before
/// each evaluation. Only then does a numbered history mean anything:
/// woxi-studio, the playground and the JupyterLite kernel evaluate cell
/// after cell without ever advancing `$Line`, so every value would land in
/// — and be read back out of — the same slot, making `Out[1]` answer with
/// whatever ran most recently. Those hosts keep only the single previous
/// value that backs `%`.
fn line_numbering_enabled() -> bool {
  ENV.with(|e| e.borrow().contains_key("$Line"))
}

/// The current input-line number (`$Line`). Defaults to 1 — the value
/// wolframscript reports in a fresh script-mode session — when no host has
/// advanced it.
pub fn current_line() -> i128 {
  let stored = ENV.with(|e| e.borrow().get("$Line").cloned());
  let text = match stored {
    Some(StoredValue::Raw(s)) => s,
    Some(StoredValue::ExprVal(syntax::Expr::Integer(n))) => return n,
    _ => return 1,
  };
  text.trim().parse::<i128>().unwrap_or(1)
}

/// Drop the cached previous output — used when the studio resets state
/// before re-evaluating the whole notebook.
pub fn clear_last_output() {
  LAST_OUTPUT_EXPR.with(|c| *c.borrow_mut() = None);
  OUTPUT_HISTORY.with(|c| c.borrow_mut().clear());
  INPUT_HISTORY.with(|c| c.borrow_mut().clear());
}

// Numbered input history: `$Line` → the source text entered on that line.
// `In[k]` re-evaluates it, the way a Wolfram session does. Only hosts that
// hand us their input line by line (the terminal REPL, the Jupyter kernel)
// record here; script mode keeps no input history at all.
thread_local! {
    static INPUT_HISTORY: crate::epoch::EpochCell<std::collections::HashMap<i128, String>> =
      crate::epoch::EpochCell::new(std::collections::HashMap::new());
    // Lines whose input is currently being re-evaluated, so a self-
    // referential `In[k]` cannot recurse forever.
    static INPUT_EXPANDING: RefCell<std::collections::HashSet<i128>> =
      RefCell::new(std::collections::HashSet::new());
}

/// Record the source text evaluated on input line `line`, so a later
/// `In[line]` can re-run it.
pub fn record_input_line(line: i128, text: &str) {
  if line > 0 {
    INPUT_HISTORY
      .with(|c| c.borrow_mut().insert(line, text.trim().to_string()));
  }
}

/// Marks a line as being re-evaluated; clears the mark when dropped.
pub struct InputExpansion(i128);

impl Drop for InputExpansion {
  fn drop(&mut self) {
    INPUT_EXPANDING.with(|c| {
      c.borrow_mut().remove(&self.0);
    });
  }
}

/// Claim line `line`'s recorded input for re-evaluation, returning its
/// source text along with a guard that releases the claim. Returns `None`
/// when the line has no recorded input or is already being expanded
/// (`In[1]` on line 1, say), which keeps `In[k]` symbolic instead of
/// recursing.
pub fn begin_input_expansion(line: i128) -> Option<(String, InputExpansion)> {
  let text = INPUT_HISTORY.with(|c| c.borrow().get(&line).cloned())?;
  let fresh = INPUT_EXPANDING.with(|c| c.borrow_mut().insert(line));
  fresh.then(|| (text, InputExpansion(line)))
}

// Structured result of the most recent top-level evaluation. Unlike
// `LAST_OUTPUT_EXPR` — which backs `%` / `Out[]` and is therefore only
// filled when output history is enabled — this is set on every top-level
// result, so `interpret_with_stdout` can hand callers the expression tree
// alongside the formatted string.
thread_local! {
    static LAST_RESULT_EXPR: RefCell<Option<syntax::Expr>> = const { RefCell::new(None) };
}

/// Record the structured value of a top-level result. Called from
/// `format_top_level_result` for the outermost evaluation only.
fn set_last_result_expr(expr: syntax::Expr) {
  LAST_RESULT_EXPR.with(|c| *c.borrow_mut() = Some(expr));
}

/// Record the value of a result that `interpret` returned through one of
/// its literal fast paths, which produce formatted text without ever
/// reaching `format_top_level_result`.
///
/// Those paths return before the depth guard runs, so the nesting level is
/// read here rather than passed in: only an outermost evaluation may
/// record, or an inner `ToExpression["3"]` would leave its `3` behind as
/// the reported result of the whole program.
fn set_fast_path_result_expr(expr: syntax::Expr) {
  record_value_expr(&expr);
  if INTERPRET_DEPTH.with(|d| *d.borrow()) == 0 {
    // A line that is nothing but a literal (`11`) is still a line with a
    // value, so it has to enter `%` / `Out[]` history like any other.
    if output_history_enabled() {
      set_last_output(expr.clone());
    }
    set_last_result_expr(expr);
  }
}

/// Take the structured result of the most recent top-level evaluation,
/// clearing it so a later evaluation cannot pick up a stale value.
fn take_last_result_expr() -> Option<syntax::Expr> {
  LAST_RESULT_EXPR.with(|c| c.borrow_mut().take())
}

thread_local! {
    /// The value of the statement `interpret` is evaluating right now, at
    /// whatever nesting level. Unlike `LAST_RESULT_EXPR` — which reports the
    /// outermost result to a host — this exists so a nested `interpret`
    /// (what `Get` runs) can hand its caller the value itself instead of the
    /// text it displays as. Round-tripping a 29,000-line table of
    /// associations through its OutputForm both loses the quoting and takes
    /// far longer than reading the file did.
    static CURRENT_VALUE_EXPR: RefCell<Option<syntax::Expr>> =
        const { RefCell::new(None) };
}

/// Record the value of the statement being evaluated, at any nesting level.
fn record_value_expr(expr: &syntax::Expr) {
  CURRENT_VALUE_EXPR.with(|c| *c.borrow_mut() = Some(expr.clone()));
}

/// Forget the recorded value — called before each top-level statement, so
/// only the statement whose value the program returns leaves one behind.
fn clear_value_expr() {
  CURRENT_VALUE_EXPR.with(|c| *c.borrow_mut() = None);
}

/// Take the value the most recent statement recorded.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn take_value_expr() -> Option<syntax::Expr> {
  CURRENT_VALUE_EXPR.with(|c| c.borrow_mut().take())
}

// Session start time for SessionTime[]
static SESSION_START: std::sync::LazyLock<web_time::Instant> =
  std::sync::LazyLock::new(web_time::Instant::now);

/// Returns the elapsed time in seconds since the session started.
pub fn session_time() -> f64 {
  SESSION_START.elapsed().as_secs_f64()
}

/// Look up the value stored in ENV for a name and return it as an Expr.
/// Used by introspection functions like OwnValues. Returns None if the name
/// has no stored value.
pub fn lookup_env_as_expr(name: &str) -> Option<syntax::Expr> {
  ENV.with(|e| {
    e.borrow().get(name).map(|v| match v {
      StoredValue::ExprVal(expr) => expr.clone(),
      StoredValue::Raw(s) => match interpret_to_expr(s) {
        Ok(expr) => expr,
        Err(_) => syntax::Expr::String(s.clone()),
      },
      StoredValue::Association(_) => syntax::Expr::Identifier(name.to_string()),
    })
  })
}

// Captured unimplemented function calls (e.g. "Quantity[13.77, \"BillionYears\"]")
thread_local! {
    static UNIMPLEMENTED_CALLS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

// Captured Wolfram-style messages (printed inline, tracked for Check/Quiet interaction)
thread_local! {
    static CAPTURED_MESSAGES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    /// Per-calculation display counts by message name (Symbol::tag), for
    /// wolframscript's General::stop suppression of repeated messages.
    static MESSAGE_STOP_COUNTS: RefCell<std::collections::HashMap<String, usize>> =
      RefCell::new(std::collections::HashMap::new());
    /// `Symbol::tag` names of the messages generated during the current
    /// calculation, in order — the content of `$MessageList`.
    static MESSAGE_LIST: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    /// How many messages have been generated, by `Quiet` nesting depth and
    /// by name.
    ///
    /// `Check` reacts to a message being *generated*, not to its being
    /// printed, so a message `General::stop` withheld still triggers it —
    /// `Do[Check[1/0, "F"], {6}]` is `"F"` six times in wolframscript, not
    /// three. `CAPTURED_MESSAGES`, `MESSAGE_LIST` and the printed output all
    /// stop at three, which is why `Check` cannot be read off them.
    ///
    /// The depth is recorded because only a `Quiet` *inside* the `Check`
    /// stops it: `Check[Quiet[1/0], "F"]` is `ComplexInfinity` but
    /// `Quiet[Check[1/0, "F"]]` is `"F"`. A `Check` counts the messages
    /// generated at its own depth or above it, never the deeper ones.
    ///
    /// Unlike the other three this is never reset: only differences across a
    /// `Check` are ever read, and a reset in between would make one negative.
    /// It holds counts rather than a list of names so that a loop generating
    /// millions of messages does not grow it.
    static GENERATED_MESSAGES: RefCell<GeneratedMessages> =
      RefCell::new(GeneratedMessages::default());
}

/// Counts of generated messages, indexed by `Quiet` nesting depth.
/// See [`GENERATED_MESSAGES`].
#[derive(Default)]
struct GeneratedMessages {
  by_depth: Vec<usize>,
  by_name: std::collections::HashMap<String, Vec<usize>>,
}

impl GeneratedMessages {
  fn record(&mut self, name: Option<String>, depth: usize) {
    fn bump(counts: &mut Vec<usize>, depth: usize) {
      if counts.len() <= depth {
        counts.resize(depth + 1, 0);
      }
      counts[depth] += 1;
    }
    bump(&mut self.by_depth, depth);
    if let Some(name) = name {
      bump(self.by_name.entry(name).or_default(), depth);
    }
  }

  fn upto(counts: &[usize], depth: usize) -> usize {
    counts.iter().take(depth + 1).sum()
  }
}

/// The `Symbol::tag` names behind `$MessageList`, oldest first. An entry
/// assigned to `$MessageList` that is no held message name is kept as its
/// InputForm behind [`MESSAGE_LIST_RAW_ENTRY`].
pub fn message_list_names() -> Vec<String> {
  MESSAGE_LIST.with(|m| m.borrow().clone())
}

/// Marks a `$MessageList` entry that is an arbitrary expression rather
/// than a `Symbol::tag` name.
pub const MESSAGE_LIST_RAW_ENTRY: char = '\u{1}';

/// Replace the contents of `$MessageList`, as `$MessageList = {…}` does:
/// `HoldForm[s::t]` entries become message names, anything else is kept as
/// it is.
pub fn set_message_list_entries(items: &[syntax::Expr]) {
  use syntax::Expr;
  let entries = items
    .iter()
    .map(|item| match item {
      Expr::FunctionCall { name, args }
        if name == "HoldForm"
          && args.len() == 1
          && let Expr::FunctionCall { name: mn, args: ma } = &args[0]
          && mn == "MessageName"
          && ma.len() == 2
          && let (Expr::Identifier(s), Expr::String(t)) = (&ma[0], &ma[1]) =>
      {
        format!("{s}::{t}")
      }
      other => format!(
        "{MESSAGE_LIST_RAW_ENTRY}{}",
        syntax::expr_to_input_form(other)
      ),
    })
    .collect::<Vec<String>>();
  // `General::stop` counts the repetitions the list holds, so the new
  // contents set the counters too.
  MESSAGE_STOP_COUNTS.with(|counts| {
    let mut counts = counts.borrow_mut();
    counts.clear();
    for name in &entries {
      if !name.starts_with(MESSAGE_LIST_RAW_ENTRY) {
        *counts.entry(name.clone()).or_insert(0) += 1;
      }
    }
  });
  MESSAGE_LIST.with(|m| *m.borrow_mut() = entries);
}

/// The current `Quiet` nesting depth, which `Check` snapshots on entry.
pub fn quiet_depth() -> usize {
  QUIET_LEVEL.with(|level| *level.borrow())
}

/// How many messages have been generated so far at `Quiet` depth `depth` or
/// above it, including the ones `General::stop` kept from printing.
/// See [`GENERATED_MESSAGES`].
pub fn generated_message_count(depth: usize) -> usize {
  GENERATED_MESSAGES
    .with(|m| GeneratedMessages::upto(&m.borrow().by_depth, depth))
}

/// How many times `name` (a `Symbol::tag`) has been generated so far at
/// `Quiet` depth `depth` or above it.
pub fn generated_message_count_of(name: &str, depth: usize) -> usize {
  GENERATED_MESSAGES.with(|m| {
    m.borrow()
      .by_name
      .get(name)
      .map_or(0, |counts| GeneratedMessages::upto(counts, depth))
  })
}

/// How many unimplemented built-in calls have been recorded so far. Woxi
/// reports one as a warning, and `Check` treats it as it does a message.
pub fn unimplemented_call_count() -> usize {
  UNIMPLEMENTED_CALLS.with(|buffer| buffer.borrow().len())
}

/// Record a generated message for `Check`, whatever becomes of its display.
fn note_generated_message(msg: &str) {
  let name = message_name(msg);
  let depth = quiet_depth();
  GENERATED_MESSAGES.with(|m| m.borrow_mut().record(name, depth));
}

// Set of message tags suppressed via `Off[head::tag]`. Keys are formatted as
// "Head::tag" (e.g. "Power::indet"). When a message about to be emitted starts
// with one of these tags, it is silently dropped instead of being printed.
thread_local! {
    static OFF_MESSAGES: crate::epoch::EpochCell<std::collections::HashSet<String>> =
        crate::epoch::EpochCell::new(std::collections::HashSet::new());
}

/// Mark a message tag as off, so future `emit_message` calls whose text starts
/// with `"<tag>: "` are dropped. Used to implement `Off[Head::tag]`.
pub fn off_message(tag: &str) {
  OFF_MESSAGES.with(|s| {
    s.borrow_mut().insert(tag.to_string());
  });
}

/// Re-enable a previously suppressed message tag (mirror of `off_message`).
pub fn on_message(tag: &str) {
  OFF_MESSAGES.with(|s| {
    s.borrow_mut().remove(tag);
  });
}

fn message_is_off(msg: &str) -> bool {
  // Scan each line for a `Head::tag: ` prefix and check whether any matches
  // a suppressed tag. We can't just take msg[..find(": ")] because some
  // messages prepend a right-aligned context line (e.g. the exponent above
  // the base in Power::indet) before the tag line.
  OFF_MESSAGES.with(|set| {
    let set = set.borrow();
    if set.is_empty() {
      return false;
    }
    for line in msg.lines() {
      if let Some(colon_space) = line.find(": ")
        && let Some(double_colon) = line[..colon_space].find("::")
      {
        let tag = &line[..colon_space];
        // Validate `tag` looks like Head::tag (no spaces).
        if tag.contains(' ') || double_colon == 0 {
          continue;
        }
        // `Off[General::tag]` switches the message off for every symbol —
        // `General` is where a symbol without its own text for the tag
        // reads it from, so `Off[General::shdw]` silences `foo::shdw` too.
        let general = format!("General::{}", &tag[double_colon + 2..]);
        if set.contains(tag) || set.contains(&general) {
          return true;
        }
      }
    }
    false
  })
}

// Directory of the notebook the current evaluation is running in. Front-ends
// (e.g. woxi-studio) set this to the parent directory of the loaded `.nb`
// file so `NotebookDirectory[]` returns a real path; when unset, the function
// stays unevaluated to match wolframscript's behavior in non-FrontEnd mode.
thread_local! {
    static NOTEBOOK_DIRECTORY: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Set the directory returned by `NotebookDirectory[]` for the current
/// thread. Pass `None` to clear it.
pub fn set_notebook_directory(dir: Option<String>) {
  NOTEBOOK_DIRECTORY.with(|d| *d.borrow_mut() = dir);
}

/// Get the directory configured via `set_notebook_directory`, if any.
pub fn get_notebook_directory() -> Option<String> {
  NOTEBOOK_DIRECTORY.with(|d| d.borrow().clone())
}

// When true, emit_message prints to stdout instead of stderr (matching wolframscript behavior)
thread_local! {
    static MESSAGES_TO_STDOUT: RefCell<bool> = const { RefCell::new(false) };
}

/// Enable/disable routing messages to stdout (for eval mode, matching wolframscript).
pub fn set_messages_to_stdout(enabled: bool) {
  MESSAGES_TO_STDOUT.with(|f| *f.borrow_mut() = enabled);
}

// Quiet level: when > 0, message printing is suppressed
thread_local! {
    static QUIET_LEVEL: RefCell<usize> = const { RefCell::new(0) };
    // The message buffers' lengths at each `push_quiet`, which the matching
    // `pop_quiet` cuts them back to.
    static QUIET_MARKS: RefCell<Vec<(usize, usize, usize)>> = const { RefCell::new(Vec::new()) };
    // The `General::stop` counters at each `push_quiet`. wolframscript
    // counts repetitions inside `Quiet` but restores the counters when the
    // block ends, so quieted messages do not use up the three that print
    // afterwards.
    static QUIET_STOP_COUNTS: RefCell<Vec<std::collections::HashMap<String, usize>>> =
      const { RefCell::new(Vec::new()) };
}

/// Clears the captured stdout buffer
fn clear_captured_stdout() {
  CAPTURED_STDOUT.with(|buffer| {
    buffer.borrow_mut().clear();
  });
}

/// Appends to the captured stdout buffer
fn capture_stdout(text: &str) {
  epoch::note_side_effect();
  CAPTURED_STDOUT.with(|buffer| {
    buffer.borrow_mut().push_str(text);
    buffer.borrow_mut().push('\n');
  });
}

/// Appends to the captured stdout buffer without a trailing newline.
pub fn capture_stdout_raw(text: &str) {
  epoch::note_side_effect();
  CAPTURED_STDOUT.with(|buffer| {
    buffer.borrow_mut().push_str(text);
  });
}

/// Gets the captured stdout content
fn get_captured_stdout() -> String {
  CAPTURED_STDOUT.with(|buffer| buffer.borrow().clone())
}

/// Clears the captured messages and unimplemented calls buffers
fn clear_captured_warnings() {
  UNIMPLEMENTED_CALLS.with(|buffer| {
    buffer.borrow_mut().clear();
  });
  CAPTURED_MESSAGES.with(|buffer| {
    buffer.borrow_mut().clear();
  });
}

/// Records a call to an unimplemented built-in function (e.g. "Quantity[13.77, \"BillionYears\"]")
pub fn capture_unimplemented_call(call_str: &str) {
  UNIMPLEMENTED_CALLS.with(|buffer| {
    buffer.borrow_mut().push(call_str.to_string());
  });
}

/// Gets the captured warnings, consolidating unimplemented function calls into a single message.
/// Includes both general warnings and Wolfram-style messages.
pub fn get_captured_warnings() -> Vec<String> {
  let mut warnings = Vec::new();

  let calls = UNIMPLEMENTED_CALLS.with(|buffer| buffer.borrow().clone());
  if !calls.is_empty() {
    let joined = calls.join(", ");
    let verb = if calls.len() == 1 {
      "is a built-in Wolfram Language function"
    } else {
      "are built-in Wolfram Language functions"
    };
    warnings.push(format!("{joined} {verb} not yet implemented in Woxi."));
  }

  // Include messages (used by Check[] to detect message generation)
  CAPTURED_MESSAGES.with(|buffer| {
    warnings.extend(buffer.borrow().clone());
  });

  warnings
}

/// Gets warnings suitable for end-of-interpretation display.
/// Excludes CAPTURED_MESSAGES since those are already printed inline by emit_message.
fn get_warnings_for_display() -> Vec<String> {
  let mut warnings = Vec::new();

  let calls = UNIMPLEMENTED_CALLS.with(|buffer| buffer.borrow().clone());
  if !calls.is_empty() {
    let joined = calls.join(", ");
    let verb = if calls.len() == 1 {
      "is a built-in Wolfram Language function"
    } else {
      "are built-in Wolfram Language functions"
    };
    warnings.push(format!("{joined} {verb} not yet implemented in Woxi."));
  }

  warnings
}

/// Gets the raw CAPTURED_MESSAGES buffer
pub fn get_captured_messages_raw() -> Vec<String> {
  CAPTURED_MESSAGES.with(|buffer| buffer.borrow().clone())
}

/// Returns true if currently inside a Quiet[] evaluation
fn is_quiet() -> bool {
  QUIET_LEVEL.with(|level| *level.borrow() > 0)
}

/// One `Quiet[expr, moff, mon]` block that names messages: the
/// `Symbol::tag` names it silences (`None` for all of them) and the ones it
/// lets through again.
struct QuietFilter {
  off: Option<Vec<String>>,
  on: Vec<String>,
}

thread_local! {
    static QUIET_FILTERS: RefCell<Vec<QuietFilter>> = const { RefCell::new(Vec::new()) };
}

/// Enter a `Quiet` block that silences the messages named in `off` (all of
/// them for `None`) except those in `on`; names are `Symbol::tag`.
pub fn push_quiet_filter(off: Option<Vec<String>>, on: Vec<String>) {
  QUIET_FILTERS.with(|f| f.borrow_mut().push(QuietFilter { off, on }));
}

/// Leave the innermost `push_quiet_filter` block.
pub fn pop_quiet_filter() {
  QUIET_FILTERS.with(|f| {
    f.borrow_mut().pop();
  });
}

thread_local! {
    /// `Symbol::tag` names an internal computation discards outright (see
    /// [`with_messages_dropped`]), innermost block last.
    static DROPPED_MESSAGES: RefCell<Vec<Vec<String>>> = const { RefCell::new(Vec::new()) };
}

/// Run `f` with the messages named in `names` (`Symbol::tag`) discarded as
/// if they were never generated: not printed, not captured for a front end,
/// not in `$MessageList`, not seen by `Check`, not counted toward
/// `General::stop`.
///
/// For a computation's own bookkeeping — an elimination trying the branch
/// where a denominator vanishes meets `1/0` there, which only rules the
/// branch out. A `Quiet[expr, {…}]`-style filter is not enough for that: a
/// quieted message is still generated, so `Check` fires and the editor and
/// playground (which show captured messages) report it.
pub fn with_messages_dropped<T>(names: &[&str], f: impl FnOnce() -> T) -> T {
  DROPPED_MESSAGES.with(|d| {
    d.borrow_mut()
      .push(names.iter().map(std::string::ToString::to_string).collect());
  });
  // Pop on unwind too, so a panic caught further up cannot leave the
  // messages dropped for the rest of the session.
  struct Pop;
  impl Drop for Pop {
    fn drop(&mut self) {
      DROPPED_MESSAGES.with(|d| {
        d.borrow_mut().pop();
      });
    }
  }
  let _pop = Pop;
  f()
}

/// Whether an enclosing [`with_messages_dropped`] discards `name`.
fn message_name_is_dropped(name: &str) -> bool {
  DROPPED_MESSAGES.with(|d| {
    d.borrow()
      .iter()
      .any(|names| names.iter().any(|n| n == name))
  })
}

/// Whether an enclosing `Quiet[expr, {…}]` silences the message `name`.
fn quiet_filters_silence(name: &str) -> bool {
  QUIET_FILTERS.with(|f| {
    f.borrow().iter().any(|q| {
      let off = q
        .off
        .as_ref()
        .is_none_or(|off| off.iter().any(|n| n == name));
      off && !q.on.iter().any(|n| n == name)
    })
  })
}

/// Increment the quiet level (enter a Quiet[] block). Messages raised
/// until the matching [`pop_quiet`] are visible inside the block (to
/// `$MessageList`, say) and gone after it: an internal quiet evaluation —
/// a solver probing a candidate — leaves no trace in `$MessageList` or in
/// the captured messages a front end shows.
pub fn push_quiet() {
  QUIET_LEVEL.with(|level| *level.borrow_mut() += 1);
  let mark = (
    UNIMPLEMENTED_CALLS.with(|b| b.borrow().len()),
    CAPTURED_MESSAGES.with(|b| b.borrow().len()),
    MESSAGE_LIST.with(|b| b.borrow().len()),
  );
  QUIET_MARKS.with(|m| m.borrow_mut().push(mark));
  let counts = MESSAGE_STOP_COUNTS.with(|c| c.borrow().clone());
  QUIET_STOP_COUNTS.with(|s| s.borrow_mut().push(counts));
}

/// Decrement the quiet level (leave a Quiet[] block), dropping the
/// messages raised inside it.
pub fn pop_quiet() {
  QUIET_LEVEL.with(|level| {
    let mut l = level.borrow_mut();
    if *l > 0 {
      *l -= 1;
    }
  });
  if let Some((unimplemented, messages, list)) =
    QUIET_MARKS.with(|m| m.borrow_mut().pop())
  {
    UNIMPLEMENTED_CALLS.with(|b| b.borrow_mut().truncate(unimplemented));
    CAPTURED_MESSAGES.with(|b| b.borrow_mut().truncate(messages));
    MESSAGE_LIST.with(|b| b.borrow_mut().truncate(list));
  }
  if let Some(counts) = QUIET_STOP_COUNTS.with(|s| s.borrow_mut().pop()) {
    MESSAGE_STOP_COUNTS.with(|c| *c.borrow_mut() = counts);
  }
}

thread_local! {
  static SILENT_MACHINE_UNDERFLOW: std::cell::Cell<u32> =
    const { std::cell::Cell::new(0) };
}

/// While alive, a machine result below `$MinMachineNumber` does not report
/// `General::munfl`. wolframscript's numerical routines (`FindRoot`,
/// `NIntegrate`, `NDSolve`, …) evaluate their functions with machine
/// arithmetic that underflows silently, while the same arithmetic at the
/// top level reports it.
pub(crate) struct SilentMachineUnderflow;

impl SilentMachineUnderflow {
  pub(crate) fn new() -> Self {
    SILENT_MACHINE_UNDERFLOW.with(|c| c.set(c.get() + 1));
    SilentMachineUnderflow
  }
}

impl Drop for SilentMachineUnderflow {
  fn drop(&mut self) {
    SILENT_MACHINE_UNDERFLOW.with(|c| c.set(c.get().saturating_sub(1)));
  }
}

/// Is a [`SilentMachineUnderflow`] guard alive?
pub(crate) fn machine_underflow_is_silent() -> bool {
  SILENT_MACHINE_UNDERFLOW.with(|c| c.get() > 0)
}

/// Run `probe` with every message it emits discarded, as if wrapped in
/// `Quiet[…]`. For internal, speculative evaluations whose complaints are
/// bookkeeping no front end should show (a solver probing a candidate, a
/// held graphic drawn as an inline preview).
///
/// `push_quiet` marks the message buffers and `pop_quiet` truncates them back
/// to that mark: a copy of the buffers saved and restored around the probe
/// would make every probe cost as much as all the messages raised so far,
/// which turns a probe per element of a large array quadratic.
pub(crate) fn quietly<T>(probe: impl FnOnce() -> T) -> T {
  push_quiet();
  let result = probe();
  pop_quiet();
  result
}

/// A saved copy of every message buffer, taken before a speculative or quieted
/// evaluation so it can be rolled back afterwards.
#[derive(Clone, Default)]
pub struct WarningSnapshot {
  unimplemented: Vec<String>,
  messages: Vec<String>,
  message_list: Vec<String>,
}

impl WarningSnapshot {
  /// The `UNIMPLEMENTED_CALLS` entries present when the snapshot was taken.
  pub fn unimplemented(&self) -> &[String] {
    &self.unimplemented
  }

  /// The `CAPTURED_MESSAGES` entries present when the snapshot was taken.
  pub fn messages(&self) -> &[String] {
    &self.messages
  }

  /// The `$MessageList` entries present when the snapshot was taken.
  pub fn message_list(&self) -> &[String] {
    &self.message_list
  }
}

/// Snapshot the current state of all warning/message buffers (for Quiet save/restore)
pub fn snapshot_warnings() -> WarningSnapshot {
  WarningSnapshot {
    unimplemented: UNIMPLEMENTED_CALLS.with(|b| b.borrow().clone()),
    messages: CAPTURED_MESSAGES.with(|b| b.borrow().clone()),
    message_list: MESSAGE_LIST.with(|b| b.borrow().clone()),
  }
}

/// Restore all warning/message buffers to a previous snapshot
pub fn restore_warnings(snapshot: WarningSnapshot) {
  UNIMPLEMENTED_CALLS.with(|b| *b.borrow_mut() = snapshot.unimplemented);
  CAPTURED_MESSAGES.with(|b| *b.borrow_mut() = snapshot.messages);
  MESSAGE_LIST.with(|b| *b.borrow_mut() = snapshot.message_list);
}

/// Replace the message buffers with explicit contents (used by `Quiet` when
/// only some of the messages raised inside the block are rolled back).
pub fn restore_warnings_filtered(
  unimplemented: Vec<String>,
  messages: Vec<String>,
  message_list: Vec<String>,
) {
  restore_warnings(WarningSnapshot {
    unimplemented,
    messages,
    message_list,
  });
}

/// Capture the current evaluation stack trace for the most recent error.
/// Called when an error propagates through function call evaluation.
/// Only captures if no trace has been captured yet (preserves the deepest trace).
pub fn capture_error_trace() {
  LAST_ERROR_TRACE.with(|t| {
    if t.borrow().is_none()
      && let Some(trace) = format_stack_trace()
    {
      *t.borrow_mut() = Some(trace);
    }
  });
}

/// Take the last captured error stack trace (clears it).
pub fn take_error_trace() -> Option<String> {
  LAST_ERROR_TRACE.with(|t| t.borrow_mut().take())
}

/// Push a function name onto the evaluation stack.
pub fn push_eval_stack(name: &str) {
  EVAL_STACK.with(|s| s.borrow_mut().push(name.to_string()));
}

/// Pop the top entry from the evaluation stack.
pub fn pop_eval_stack() {
  EVAL_STACK.with(|s| {
    s.borrow_mut().pop();
  });
}

/// Get a snapshot of the current evaluation stack (bottom to top).
pub fn get_eval_stack() -> Vec<String> {
  EVAL_STACK.with(|s| s.borrow().clone())
}

/// Format the evaluation stack as a human-readable stack trace string.
/// Always returns None now — the trace was Woxi-specific debug info that
/// diverged from wolframscript's output. Keeping the helper so callers
/// don't need to change.
fn format_stack_trace() -> Option<String> {
  None
}

/// Emit a Wolfram-style message (e.g. "Power::infy: Infinite expression 1/0 encountered.").
/// Suppressed when inside Quiet[]. Tracked in CAPTURED_MESSAGES for Check[] interaction.
/// When messages_to_stdout is enabled, prints to stdout (matching wolframscript).
/// Includes a stack trace showing the chain of function calls.
///
/// This writes to the process stream only (stdout when `messages_to_stdout`
/// is enabled — the CLI `eval`/`run`/REPL paths — stderr otherwise). It does
/// NOT touch the `CAPTURED_STDOUT` buffer that `interpret_with_stdout`
/// returns: most messages are diagnostics, and Woxi still emits some that
/// wolframscript does not, so mirroring them all into captured stdout would
/// pollute snapshots with Woxi-only output. Use [`emit_message_to_stdout`]
/// only at the specific sites whose message provably matches wolframscript's
/// stdout (e.g. Import/MedianFilter argument errors).
pub fn emit_message(msg: &str) {
  let _ = emit_message_core(msg);
}

/// Like [`emit_message`], for a message that `General::stop` does not count.
pub(crate) fn emit_uncounted_message(msg: &str) {
  let Some(name) = message_name(msg) else {
    return emit_message(msg);
  };
  let counted = MESSAGE_STOP_COUNTS
    .with(|m| m.borrow_mut().remove(&name))
    .unwrap_or(0);
  emit_message(msg);
  MESSAGE_STOP_COUNTS.with(|m| m.borrow_mut().insert(name, counted));
}

/// Like [`emit_message`], but renders the text only when the message still
/// has somewhere to go.
///
/// Some messages quote the whole expression they are about — a failing
/// `Part` names the object it indexed — so building one costs as much as
/// printing that object. A loop that trips the same message on a large list
/// pays it every iteration even though wolframscript stops after three:
/// `per = Permutations[Range[6], {6}]; Do[per[[1,1,1]], {t, 1, 4320}]` spent
/// four seconds formatting 14 kB of permutations 4320 times over, enough for
/// the nightly fuzzer to report it as a hang. Checking the `General::stop`
/// counter first makes the run flat.
///
/// `name` is the `Head::tag` the built message will carry; `build` must
/// produce a message that starts with it.
pub fn emit_message_with(name: &str, build: impl FnOnce() -> String) {
  epoch::note_side_effect();
  if message_name_is_off(name)
    || message_name_is_dropped(name)
    || message_stop_count(name) >= 3
  {
    return;
  }
  emit_message(&build());
}

/// Whether a message `Head::tag` would go nowhere if emitted now: it is
/// `Off`, dropped, or past its three `General::stop` repetitions. Its text
/// then need not be laid out (see [`crate::syntax::format_message_pieces`]).
pub(crate) fn message_name_is_suppressed(name: &str) -> bool {
  message_name_is_off(name)
    || message_name_is_dropped(name)
    || (message_stop_count(name) >= 3 && !message_is_off("General::stop: "))
}

/// Whether `Off` covers a `Head::tag`, without a message to scan. Mirrors
/// the tag matching in [`message_is_off`], including `Off[General::tag]`
/// standing in for every symbol's `tag`.
fn message_name_is_off(name: &str) -> bool {
  OFF_MESSAGES.with(|set| {
    let set = set.borrow();
    if set.is_empty() {
      return false;
    }
    if set.contains(name) {
      return true;
    }
    match name.find("::") {
      Some(dc) => set.contains(&format!("General::{}", &name[dc + 2..])),
      None => false,
    }
  })
}

/// How many times a `Head::tag` has already been emitted in this
/// calculation. At three the next one is suppressed (see
/// [`emit_message_core`]).
fn message_stop_count(name: &str) -> usize {
  MESSAGE_STOP_COUNTS.with(|m| m.borrow().get(name).copied().unwrap_or(0))
}

/// Public wrapper for [`message_name`], used by Check's tag filtering.
pub fn message_name_of(msg: &str) -> Option<String> {
  message_name(msg)
}

/// Extract the `Symbol::tag` message name from a message string. Some
/// messages start with right-aligned context lines (e.g. Power::indet
/// prints the exponent above the base), so scan every line for the tag.
fn message_name(msg: &str) -> Option<String> {
  for line in msg.lines() {
    if let Some(dc) = line.find("::")
      && let Some(rest) = line[dc + 2..].find(':')
    {
      let name = &line[..dc + 2 + rest];
      if !name.contains(' ') {
        return Some(name.to_string());
      }
    }
  }
  None
}

/// Shared emission path: captures the message, applies wolframscript's
/// General::stop suppression (the same Symbol::tag prints at most three
/// times per calculation; the third is followed by a General::stop notice
/// and later ones are silent), and prints to the configured stream.
/// Returns whether the message was displayed and the General::stop line
/// when one was announced, so `emit_message_to_stdout` can mirror both.
fn emit_message_core(msg: &str) -> (bool, Option<String>) {
  let as_written = message_of_operator_form(msg);
  let msg = match &as_written {
    Some(None) => return (false, None),
    Some(Some(text)) => text,
    None => msg,
  };
  if message_is_settled(msg) {
    return (false, None);
  }
  // Counted even when the message goes nowhere (`Off`, `Quiet`, past
  // `General::stop`): it is generated each time the expression is evaluated.
  epoch::note_side_effect();
  if message_is_off(msg)
    || message_name(msg).is_some_and(|n| message_name_is_dropped(&n))
  {
    return (false, None);
  }
  // Count before recording. Past the limit a message is not merely
  // undisplayed, it is gone: wolframscript's `$MessageList` holds the three
  // that printed plus the `General::stop` notice, however many more the
  // calculation went on to generate. The counter runs inside `Quiet` just as
  // it does outside — `Quiet[Do[{{1,2},{3,4}}[[1,1,1]], {10}]; $MessageList]`
  // is the same four entries — so this precedes the `is_quiet` check too.
  // (`pop_quiet` restores the counters when the block ends.)
  let mut stop_line: Option<String> = None;
  let mut past_the_limit = false;
  // `Off[General::stop]` switches the suppression off along with its
  // notice: every repetition prints and joins `$MessageList`
  // (wolframscript-verified).
  let suppression_off = message_is_off("General::stop: ");
  // (Neither do the messages of reading the input count, however many.)
  if let Some(name) = message_name(msg)
    && name != "General::stop"
    && !name.starts_with("Syntax::")
    && !suppression_off
  {
    let count = MESSAGE_STOP_COUNTS.with(|m| {
      let mut m = m.borrow_mut();
      let c = m.entry(name.clone()).or_insert(0);
      *c += 1;
      *c
    });
    if count > 3 {
      past_the_limit = true;
    }
    if count == 3 {
      let stop = format!(
        "General::stop: Further output of {name} will be suppressed during this calculation."
      );
      stop_line = Some(stop);
    }
  }
  // `Check` watches generation, so it is told before the limit is applied.
  note_generated_message(msg);
  if past_the_limit {
    return (false, None);
  }
  // A message an enclosing filter silences is not shown, so it is not
  // captured for display either (internal solver probes push filters
  // without a `Quiet` to clean up after them).
  let filtered = message_name(msg).is_some_and(|n| quiet_filters_silence(&n));
  if !filtered {
    CAPTURED_MESSAGES.with(|buffer| {
      buffer.borrow_mut().push(msg.to_string());
    });
  }
  // A quieted message still joins `$MessageList` — wolframscript's `Quiet`
  // saves and restores the list around the block, so the entry is visible to
  // code *inside* the block and gone once it returns (see `quiet_ast`).
  if let Some(name) = message_name(msg) {
    MESSAGE_LIST.with(|m| m.borrow_mut().push(name));
  }
  if let Some(stop) = &stop_line {
    if !filtered {
      CAPTURED_MESSAGES.with(|buffer| {
        buffer.borrow_mut().push(stop.clone());
      });
    }
    MESSAGE_LIST.with(|m| m.borrow_mut().push("General::stop".to_string()));
  }
  if is_quiet() || filtered {
    return (false, None);
  }
  SHOWN_MESSAGES.with(|log| log.borrow_mut().push(msg.to_string()));
  let to_stdout = MESSAGES_TO_STDOUT.with(|f| *f.borrow());
  let trace = format_stack_trace();
  if to_stdout {
    println!();
    println!("{msg}");
    if let Some(trace) = trace {
      println!("{trace}");
    }
    if let Some(stop) = &stop_line {
      println!();
      println!("{stop}");
    }
  } else {
    eprintln!();
    eprintln!("{msg}");
    if let Some(trace) = trace {
      eprintln!("{trace}");
    }
    if let Some(stop) = &stop_line {
      eprintln!();
      eprintln!("{stop}");
    }
  }
  (true, stop_line)
}

thread_local! {
  /// The messages shown during the current calculation, in order.
  static SHOWN_MESSAGES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
  /// The messages that belong to expressions which are already evaluated
  /// (see [`SettledMessages`]), with the text of these expressions.
  static SETTLED_MESSAGES: RefCell<Vec<(String, std::rc::Rc<str>)>> =
    const { RefCell::new(Vec::new()) };
  /// Is the call being applied not part of such an expression, but one that
  /// was made since?
  static CALL_IS_NEW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

thread_local! {
  /// The operator forms being applied, innermost last: the call each one
  /// stands for (`Select[3, f]`) and the form as written (`Select[f][3]`).
  static OPERATOR_FORMS: RefCell<Vec<(syntax::Expr, syntax::Expr)>> =
    const { RefCell::new(Vec::new()) };
}

/// While this lives, messages show an operator form as it was written
/// rather than the call that it stands for.
pub(crate) struct OperatorFormMessages;

impl OperatorFormMessages {
  pub(crate) fn new(call: syntax::Expr, written: syntax::Expr) -> Self {
    OPERATOR_FORMS.with(|f| f.borrow_mut().push((call, written)));
    Self
  }
}

impl Drop for OperatorFormMessages {
  fn drop(&mut self) {
    OPERATOR_FORMS.with(|f| f.borrow_mut().pop());
  }
}

/// The text of a message about the operator form being applied. `None`
/// outside of one, `Some(None)` for a message that only the direct call has.
fn message_of_operator_form(msg: &str) -> Option<Option<String>> {
  let (call, written) = OPERATOR_FORMS.with(|f| f.borrow().last().cloned())?;
  let syntax::Expr::FunctionCall { name, .. } = &call else {
    return None;
  };
  let tag = message_name(msg)?;
  // `ContainsAll[{1}][3]` stays without a message.
  if name.starts_with("Contains") && tag == format!("{name}::lsa") {
    return Some(None);
  }
  // These name the call itself (wolframscript-verified).
  if matches!(name.as_str(), "DeleteDuplicatesBy" | "FoldList" | "Fold") {
    return None;
  }
  let mut text = msg.replace(
    &syntax::format_message_with_expr("", &call, ""),
    &syntax::format_message_with_expr("", &written, ""),
  );
  if let syntax::Expr::CurriedCall { func, .. } = &written
    && let syntax::Expr::FunctionCall { name: head, .. } = func.as_ref()
    && head != name
  {
    // (A wider tag shifts the lines above and below a fraction.)
    let (old, new) = (format!("{name}::"), format!("{head}::"));
    let shift = new.len().saturating_sub(old.len());
    text = text
      .lines()
      .map(|line| match line.strip_prefix(&old) {
        Some(rest) => format!("{new}{rest}"),
        None if line.starts_with(' ') => {
          format!("{}{line}", " ".repeat(shift))
        }
        None => line.to_string(),
      })
      .collect::<Vec<_>>()
      .join("\n");
  }
  (text != msg).then_some(Some(text))
}

/// How many messages this calculation has shown so far.
pub(crate) fn shown_message_count() -> usize {
  SHOWN_MESSAGES.with(|log| log.borrow().len())
}

/// The messages shown since [`shown_message_count`] was `start`.
pub(crate) fn messages_shown_since(start: usize) -> Vec<String> {
  SHOWN_MESSAGES
    .with(|log| log.borrow().get(start..).unwrap_or_default().to_vec())
}

/// While this lives, the given messages are not issued again.
///
/// An expression that evaluated to itself is not evaluated again in the
/// Wolfram Language, so what it had to report is reported once. Woxi does
/// evaluate the arguments of a call again inside of it (and the value of a
/// symbol when it is read), which must not repeat their messages.
pub(crate) struct SettledMessages(usize);

impl SettledMessages {
  pub(crate) fn new(
    messages: Vec<String>,
    evaluated: impl FnOnce() -> String,
  ) -> Self {
    let count = messages.len();
    if count > 0 {
      let text: std::rc::Rc<str> = evaluated().into();
      SETTLED_MESSAGES.with(|s| {
        s.borrow_mut()
          .extend(messages.into_iter().map(|m| (m, text.clone())));
      });
      CALL_IS_NEW.with(|c| c.set(false));
    }
    Self(count)
  }

  /// Settles the messages shown since the count was `start`, which belong to
  /// the arguments `evaluated`.
  pub(crate) fn since(start: usize, evaluated: &[syntax::Expr]) -> Self {
    if shown_message_count() <= start {
      return Self(0);
    }
    Self::new(messages_shown_since(start), || {
      let texts: Vec<String> =
        evaluated.iter().map(syntax::expr_to_string).collect();
      texts.join(", ")
    })
  }
}

impl Drop for SettledMessages {
  fn drop(&mut self) {
    if self.0 > 0 {
      SETTLED_MESSAGES.with(|s| {
        let mut s = s.borrow_mut();
        let keep = s.len().saturating_sub(self.0);
        s.truncate(keep);
      });
    }
  }
}

/// While this lives, no message counts as settled.
pub(crate) struct UnsettledMessages(Vec<(String, std::rc::Rc<str>)>);

impl UnsettledMessages {
  pub(crate) fn new() -> Self {
    Self(SETTLED_MESSAGES.with(RefCell::take))
  }
}

impl Drop for UnsettledMessages {
  fn drop(&mut self) {
    SETTLED_MESSAGES.with(|s| *s.borrow_mut() = std::mem::take(&mut self.0));
  }
}

fn message_is_settled(msg: &str) -> bool {
  !CALL_IS_NEW.with(std::cell::Cell::get)
    && SETTLED_MESSAGES.with(|s| s.borrow().iter().any(|(m, _)| m == msg))
}

/// While this lives, the given call is applied to its arguments: unless it is
/// part of an expression with settled messages, it reports its own.
pub(crate) struct DispatchedCall(bool);

impl DispatchedCall {
  pub(crate) fn new(name: &str, args: &[syntax::Expr]) -> Self {
    let is_new = SETTLED_MESSAGES.with(|s| {
      let settled = s.borrow();
      if settled.is_empty() {
        return false;
      }
      let call = syntax::expr_to_string(&helpers::unevaluated(name, args));
      !settled.iter().any(|(_, text)| text.contains(&call))
    });
    Self(CALL_IS_NEW.with(|c| c.replace(is_new)))
  }
}

impl Drop for DispatchedCall {
  fn drop(&mut self) {
    CALL_IS_NEW.with(|c| c.set(self.0));
  }
}

/// Reset the per-calculation General::stop counters (a new top-level
/// evaluation is a new "calculation").
fn reset_message_stop_counts() {
  MESSAGE_STOP_COUNTS.with(|m| m.borrow_mut().clear());
  MESSAGE_LIST.with(|m| m.borrow_mut().clear());
  SHOWN_MESSAGES.with(|m| m.borrow_mut().clear());
}

/// Like [`emit_message`], but also mirrors the message — with wolframscript's
/// leading-blank-line format — into `CAPTURED_STDOUT`, the buffer that
/// `interpret_with_stdout` returns to the snapshot tests, playground, and
/// Jupyter kernel. wolframscript writes messages to stdout, so this keeps
/// those library consumers byte-for-byte consistent with it.
///
/// Use this ONLY where Woxi's message provably matches wolframscript's
/// stdout for the same input; for the general diagnostic case use
/// [`emit_message`] (see its note). Respects `Quiet[]`/`Off[]`.
pub fn emit_message_to_stdout(msg: &str) {
  let (shown, stop_line) = emit_message_core(msg);
  if !shown {
    return;
  }
  capture_stdout_raw("\n");
  capture_stdout_raw(msg);
  capture_stdout_raw("\n");
  if let Some(stop) = stop_line {
    capture_stdout_raw("\n");
    capture_stdout_raw(&stop);
    capture_stdout_raw("\n");
  }
}

/// Clears the captured graphics buffer
pub fn clear_captured_graphics() {
  CAPTURED_GRAPHICS.with(|buffer| {
    buffer.borrow_mut().clear();
  });
}

/// Stores SVG graphics for capture by the Jupyter kernel
pub fn capture_graphics(svg: &str) {
  CAPTURED_GRAPHICS.with(|buffer| {
    buffer
      .borrow_mut()
      .push(functions::graphics::pin_outlined_letter_colors(svg).into_owned());
  });
}

/// `svg` with its outlined letters in the color of their text (see
/// `graphics::pin_outlined_letter_colors`).
fn letters_in_text_color(svg: String) -> String {
  match functions::graphics::pin_outlined_letter_colors(&svg) {
    std::borrow::Cow::Borrowed(_) => svg,
    std::borrow::Cow::Owned(s) => s,
  }
}

/// A 2D graphic's SVG with every label that would run off the canvas in
/// the exported face pulled back inside (see
/// `plot_padding::keep_text_in_view`).
fn text_in_view(svg: String) -> String {
  let svg = letters_in_text_color(svg);
  match functions::plot_padding::keep_text_in_view(&svg) {
    std::borrow::Cow::Borrowed(_) => svg,
    std::borrow::Cow::Owned(s) => s,
  }
}

/// Capture SVG and return an Expr::Graphics carrying the SVG data.
pub fn graphics_result(svg: String) -> syntax::Expr {
  let svg = text_in_view(svg);
  capture_graphics(&svg);
  syntax::Expr::Graphics {
    svg,
    is_3d: false,
    source: None,
    head: None,
    structure: None,
  }
}

/// Like `graphics_result` but reports `head` (e.g. `GeoGraphics`) from `Head`
/// instead of the default `Graphics`. The SVG renders identically.
fn graphics_result_with_head(svg: String, head: &str) -> syntax::Expr {
  let svg = text_in_view(svg);
  capture_graphics(&svg);
  syntax::Expr::Graphics {
    svg,
    is_3d: false,
    source: None,
    head: Some(head.to_string()),
    structure: None,
  }
}

/// Like `graphics_result` but also stores the source plot data
/// so that `Show` can later merge pre-rendered plots by re-rendering
/// via plotters.
pub fn graphics_result_with_source(
  svg: String,
  source: syntax::PlotSource,
) -> syntax::Expr {
  let svg = text_in_view(svg);
  capture_graphics(&svg);
  syntax::Expr::Graphics {
    svg,
    is_3d: false,
    source: Some(Box::new(source)),
    head: None,
    structure: None,
  }
}

/// Capture SVG and return an Expr::Graphics for 3D graphics.
pub fn graphics3d_result(svg: String) -> syntax::Expr {
  let svg = letters_in_text_color(svg);
  capture_graphics(&svg);
  syntax::Expr::Graphics {
    svg,
    is_3d: true,
    source: None,
    head: None,
    structure: None,
  }
}

/// Like `graphics3d_result` but remembers the symbolic expression the
/// rendering came from, so `Part` can index into it (Wolfram's
/// Like `graphics_result` but also remembers the symbolic expression the
/// rendering came from, so structural operations can look inside it (Wolfram's
/// `ContourPlot[…][[1]]` returns the graphic's content).
pub fn graphics_result_with_structure(
  svg: String,
  structure: syntax::Expr,
) -> syntax::Expr {
  let svg = text_in_view(svg);
  capture_graphics(&svg);
  syntax::Expr::Graphics {
    svg,
    is_3d: false,
    source: None,
    head: None,
    structure: Some(Box::new(structure)),
  }
}

/// `Graphics3D[…][[1]]` returns the graphic's content).
pub fn graphics3d_result_with_structure(
  svg: String,
  structure: syntax::Expr,
) -> syntax::Expr {
  let svg = letters_in_text_color(svg);
  capture_graphics(&svg);
  syntax::Expr::Graphics {
    svg,
    is_3d: true,
    source: None,
    head: None,
    structure: Some(Box::new(structure)),
  }
}

/// A plot's rendering with its symbolic form `Graphics[prims, {opts}]`:
/// the options a plot builder splices in (`Graphics[prims, o₁, o₂, …]`)
/// form one list, as in Wolfram's plots, whose part 2 is that list.
pub fn plot_result_with_structure(
  svg: String,
  structure: syntax::Expr,
) -> syntax::Expr {
  graphics_result_with_structure(svg, plot_option_list(structure))
}

/// `plot_result_with_structure` for a 3D plot.
pub fn plot3d_result_with_structure(
  svg: String,
  structure: syntax::Expr,
) -> syntax::Expr {
  graphics3d_result_with_structure(svg, plot_option_list(structure))
}

pub(crate) fn plot_option_list(structure: syntax::Expr) -> syntax::Expr {
  use syntax::Expr;
  match structure {
    Expr::FunctionCall { ref name, ref args }
      if (name == "Graphics" || name == "Graphics3D")
        && !args.is_empty()
        && args[1..].iter().all(|a| {
          matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. })
        }) =>
    {
      Expr::FunctionCall {
        name: name.clone(),
        args: vec![args[0].clone(), Expr::List(args[1..].to_vec().into())]
          .into(),
      }
    }
    other => other,
  }
}

/// Gets the last captured graphics content (backward compatible)
pub fn get_captured_graphics() -> Option<String> {
  CAPTURED_GRAPHICS.with(|buffer| buffer.borrow().last().cloned())
}

/// Make `expr`'s own picture the one visual hosts read back, when the value
/// a cell displays is a graphic.
///
/// Hosts (playground, woxi-studio, the Jupyter kernel) take the *last*
/// entry of the capture buffer, which is the last picture drawn while
/// evaluating — not necessarily the one the cell evaluates to. A body that
/// builds several plots and then picks one,
/// `p1 = Plot[…]; p2 = ContourPlot[…]; Switch[which, 1, p1, 2, p2]`, drew
/// `p2` last, so the chosen `p1` was displayed as `p2`. Re-capturing the
/// result's SVG puts the picked picture back at the end of the buffer.
///
/// `TabView[{label1 -> pane1, label2 -> pane2, …}, sel]` is the same problem
/// in a different shape: unlike `Switch`, it has no "the value is exactly
/// this one branch" reduction — every pane's content is still evaluated
/// eagerly here, so a pane with a picture still calls `capture_graphics` as
/// a side effect, and the last pane in the list wins the buffer, not the
/// tab a live front end is actually showing. `sel` (usually a bare variable
/// or a `Dynamic[var]` written by the FrontEnd, e.g. a hidden
/// `ControlType -> None` tab-index control) names which pane that is:
/// evaluated against whatever the Manipulate body already assigned that
/// variable to, matched against each pane's explicit key — given either as
/// the 3-argument `key -> label -> content` form or as the front end's own
/// `{key, label -> content}` "Tabs" layout-tool form — or, for the plain
/// `label -> content` form Demonstrations normally write by hand, the
/// pane's 1-based position (see `functions::graphics::tabview_pane_parts`
/// for all three shapes). Recurse into the selected pane's content (or the
/// first one, absent a usable `sel` or a match) and promote its picture the
/// same way.
/// A `BarLegend[…]`, possibly `Placed[…]` (a plot's `PlotLegends` color bar).
fn is_bar_legend(legend: &syntax::Expr) -> bool {
  match legend {
    syntax::Expr::FunctionCall { name, args }
      if name == "Placed" && !args.is_empty() =>
    {
      is_bar_legend(&args[0])
    }
    syntax::Expr::FunctionCall { name, .. } => name == "BarLegend",
    _ => false,
  }
}

fn promote_result_graphics(expr: &syntax::Expr) {
  if let syntax::Expr::Graphics { svg, .. } = expr {
    if get_captured_graphics().as_deref() != Some(svg.as_str()) {
      capture_graphics(svg);
    }
    return;
  }
  // `Legended[g, None]` has no legend to draw and shows `g` alone, which
  // Demonstrations use to toggle a legend on and off.
  if let syntax::Expr::FunctionCall { name, args } = expr
    && name == "Legended"
    && args.len() == 2
    && matches!(&args[1], syntax::Expr::Identifier(n) if n == "None")
  {
    promote_result_graphics(&args[0]);
    return;
  }
  // `Legended[g, BarLegend[…]]` (what `PlotLegends` gives a plot) shows the
  // color bar beside `g`; the picture captured while `g` was drawn lacks
  // it, so capture the composed one.
  if let syntax::Expr::FunctionCall { name, args } = expr
    && name == "Legended"
    && args.len() == 2
    && matches!(&args[0], syntax::Expr::Graphics { .. })
    && is_bar_legend(&args[1])
  {
    let svg = evaluator::expr_to_svg(expr);
    if svg.starts_with("<svg") {
      capture_graphics(&svg);
      return;
    }
    promote_result_graphics(&args[0]);
    return;
  }
  // A cell whose value is an `Animate[…]` (typically built by a helper
  // function a Demonstration defines in its Initialization) shows the
  // animation's first frame. Script mode keeps the symbolic form.
  if VISUAL_MODE.with(|v| *v.borrow())
    && let syntax::Expr::FunctionCall { name, args } = expr
    && functions::graphics::is_animate_call(name, args)
    && let Some(svg) = functions::graphics::animate_snapshot_svg(args)
  {
    capture_graphics(&svg);
    return;
  }
  // A cell whose value is a `ListAnimate[{f1, f2, …}, …]` (a helper
  // returning precomputed frames) starts on its first frame, like the front
  // end's frame slider does.
  if VISUAL_MODE.with(|v| *v.borrow())
    && let syntax::Expr::FunctionCall { name, args } = expr
    && name == "ListAnimate"
    && let Some(syntax::Expr::List(frames)) = args.first()
    && let Some(first) = frames.first()
  {
    if matches!(first, syntax::Expr::Graphics { .. }) {
      promote_result_graphics(first);
    } else {
      let svg = evaluator::expr_to_svg(first);
      if svg.starts_with("<svg") {
        capture_graphics(&svg);
      }
    }
    return;
  }
  if let syntax::Expr::FunctionCall { name, args } = expr
    && name == "TabView"
    && let Some(items) =
      args.first().and_then(functions::graphics::tabview_panes)
    && !items.is_empty()
  {
    let selected = args
      .get(1)
      .and_then(|sel| selected_tabview_pane(&items, sel))
      .unwrap_or(&items[0]);
    let (_, _, content) = functions::graphics::tabview_pane_parts(selected);
    // A pane laid out as a table/column/row (`Text@Grid[…]`, the common
    // way a Demonstration fills a tab with prose, notes and controls) is
    // drawn as one picture — the tab's visible content — rather than left
    // as the symbolic `TabView[…]` source text.
    let mut layout = content;
    while let syntax::Expr::FunctionCall { name, args } = layout
      && matches!(name.as_str(), "Text" | "Pane" | "Panel")
      && !args.is_empty()
    {
      layout = &args[0];
    }
    if let syntax::Expr::FunctionCall { name, args } = layout
      && matches!(
        name.as_str(),
        "Grid" | "Column" | "Row" | "Graphics" | "Graphics3D"
      )
      && !args.is_empty()
    {
      let svg = evaluator::expr_to_svg(layout);
      if !svg.is_empty() {
        capture_graphics(&svg);
        return;
      }
    }
    // A pane that is a `LocatorPane`/`ClickPane` shows the picture it wraps.
    let pane = render_interactive_pane_if_needed(content.clone());
    if let syntax::Expr::Graphics { svg, .. } = &pane {
      capture_graphics(svg);
      return;
    }
    // A `Dynamic[…]` pane shows what its (held) body evaluates to, e.g. a
    // `Dynamic[Module[…, ListLinePlot[…]]]` speed plot beside a drawing tab.
    if let syntax::Expr::FunctionCall { name, args } = content
      && name == "Dynamic"
      && let Some(held) = args.first()
      && let Ok(value) = evaluator::evaluate_expr_to_expr(held)
    {
      promote_result_graphics(&value);
      return;
    }
    promote_result_graphics(content);
  }
}

/// The content of the pane a `TabView[{…}, sel]` call currently shows: the
/// one its selector names, or the first pane absent a usable selector.
pub(crate) fn tabview_selected_content(
  args: &[syntax::Expr],
) -> Option<syntax::Expr> {
  let items = args.first().and_then(functions::graphics::tabview_panes)?;
  let index = tabview_selected_index(&items, args.get(1))?;
  let (_, _, content) = functions::graphics::tabview_pane_parts(&items[index]);
  Some(content.clone())
}

/// The position of the pane a `TabView` shows: the one its selector names,
/// or the first pane absent a usable selector. `None` for no panes.
fn tabview_selected_index(
  items: &[syntax::Expr],
  sel: Option<&syntax::Expr>,
) -> Option<usize> {
  if items.is_empty() {
    return None;
  }
  let selected = sel.and_then(|sel| selected_tabview_pane(items, sel));
  Some(selected.map_or(0, |pane| {
    items
      .iter()
      .position(|item| std::ptr::eq(item, pane))
      .unwrap_or(0)
  }))
}

/// A `TabView[{…}, sel]` nested in a layout, as the layout the front end
/// draws for it: the row of tab labels (each in a rounded box, the selected
/// one on white, the others on gray) centered above the selected pane,
/// which sits in a light gray rounded panel.
pub(crate) fn tabview_drawn_layout(
  args: &[syntax::Expr],
) -> Option<syntax::Expr> {
  use syntax::Expr;
  let items = args.first().and_then(functions::graphics::tabview_panes)?;
  let index = tabview_selected_index(&items, args.get(1))?;
  let call = |name: &str, args: Vec<Expr>| Expr::FunctionCall {
    name: name.to_string(),
    args: args.into(),
  };
  let rule = |key: &str, value: Expr| Expr::Rule {
    pattern: Box::new(Expr::Identifier(key.to_string())),
    replacement: Box::new(value),
  };
  let gray = |level: f64| call("GrayLevel", vec![Expr::Real(level)]);
  let pair = |a: i128, b: i128| {
    Expr::List(vec![Expr::Integer(a), Expr::Integer(b)].into())
  };
  let tabs: Vec<Expr> = items
    .iter()
    .enumerate()
    .map(|(i, pane)| {
      let label = functions::graphics::tabview_pane_label(pane, i);
      let selected = i == index;
      call(
        "Framed",
        vec![
          label,
          rule("RoundingRadius", Expr::Integer(4)),
          rule("FrameStyle", gray(if selected { 0.7 } else { 0.8 })),
          rule(
            "Background",
            if selected {
              Expr::Identifier("White".to_string())
            } else {
              gray(0.93)
            },
          ),
          rule(
            "FrameMargins",
            Expr::List(vec![pair(5, 5), pair(1, 1)].into()),
          ),
        ],
      )
    })
    .collect();
  let (_, _, content) = functions::graphics::tabview_pane_parts(&items[index]);
  let content = tabview_full_size_pane(content);
  let tab_row = call(
    "Text",
    vec![call(
      "Row",
      vec![Expr::List(tabs.into()), Expr::String(" ".to_string())],
    )],
  );
  let panel = call(
    "Framed",
    vec![
      content.clone(),
      rule("Background", gray(0.96)),
      rule("FrameStyle", gray(0.85)),
      rule("RoundingRadius", Expr::Integer(5)),
      rule("FrameMargins", Expr::Integer(8)),
    ],
  );
  Some(call(
    "Column",
    vec![
      Expr::List(vec![tab_row, panel].into()),
      Expr::Identifier("Center".to_string()),
      Expr::Integer(0),
    ],
  ))
}

/// The content of a `TabView` pane as the pane shows it. A `TabView`
/// sizes its panes itself, like a fixed-size `Pane`, so an automatically
/// sized picture in one is drawn at its own size rather than at the
/// reduced size of the layout (`Grid`, `Column`, …) the `TabView` sits in:
/// the picture is set in a `Pane` of its full size.
pub(crate) fn tabview_full_size_pane(content: &syntax::Expr) -> syntax::Expr {
  if !evaluator::lays_out_a_graphic(content) {
    return content.clone();
  }
  let svg =
    functions::container_layout::with_image_size_multiplier(1.0, || {
      evaluator::expr_to_svg(content)
    });
  match functions::graphics::svg_natural_size(&svg) {
    Some((w, h)) if w > 0.0 && h > 0.0 => syntax::Expr::FunctionCall {
      name: "Pane".to_string(),
      args: vec![
        content.clone(),
        syntax::Expr::List(
          vec![syntax::Expr::Real(w.ceil()), syntax::Expr::Real(h.ceil())]
            .into(),
        ),
      ]
      .into(),
    },
    _ => content.clone(),
  }
}

/// Find the pane `TabView[{…}, sel]`'s selector currently names: `sel`
/// (stripped of any `Dynamic[…]` wrapper) is evaluated against the live
/// global state and compared, by `InputForm` text, against each pane's
/// explicit key (see `functions::graphics::tabview_pane_parts` for the
/// three shapes a pane's key can take); a pane with no explicit key is
/// matched against its 1-based list position instead — the same shorthand
/// the Wolfram front end applies. `None` when `sel` fails to evaluate or no
/// pane matches.
fn selected_tabview_pane<'a>(
  items: &'a [syntax::Expr],
  sel: &syntax::Expr,
) -> Option<&'a syntax::Expr> {
  let sel = functions::graphics::unwrap_pane_selector(sel);
  let selector = interpret_to_expr(&syntax::expr_to_input_form(sel)).ok()?;
  let selector = syntax::expr_to_input_form(&selector);
  items
    .iter()
    .enumerate()
    .find(|(idx, pane)| {
      let (key, ..) = functions::graphics::tabview_pane_parts(pane);
      let key = key.map_or_else(
        || (idx + 1).to_string(),
        |k| syntax::expr_to_input_form(&k),
      );
      key == selector
    })
    .map(|(_, pane)| pane)
}

/// Number of entries currently in the captured-graphics buffer. Paired with
/// `truncate_captured_graphics` so a renderer that evaluates sub-expressions
/// (e.g. the content of a `Dynamic[…]` inside `Graphics[…]`) can drop any
/// graphics those evaluations captured — they are embedded in the outer
/// rendering, not standalone outputs.
pub fn captured_graphics_count() -> usize {
  CAPTURED_GRAPHICS.with(|buffer| buffer.borrow().len())
}

/// Truncates the captured-graphics buffer back to `len` entries.
pub fn truncate_captured_graphics(len: usize) {
  CAPTURED_GRAPHICS.with(|buffer| {
    let mut buf = buffer.borrow_mut();
    if buf.len() > len {
      buf.truncate(len);
    }
  });
}

/// Removes the most recent captured-graphics entry equal to `svg`.
///
/// `Export` uses this so that writing a graphic to a file does not also
/// surface that graphic as inline output in visual frontends (playground,
/// woxi-studio). Evaluating the exported value (e.g. `BarChart[...]`) pushes
/// its SVG into the capture buffer before `Export` runs; this drops exactly
/// that entry while leaving any unrelated captured graphics untouched.
pub fn remove_captured_graphics(svg: &str) {
  CAPTURED_GRAPHICS.with(|buffer| {
    let mut buf = buffer.borrow_mut();
    if let Some(pos) = buf.iter().rposition(|s| s == svg) {
      buf.remove(pos);
    }
  });
}

/// Gets all captured graphics SVGs
fn get_all_captured_graphics() -> Vec<String> {
  CAPTURED_GRAPHICS.with(|buffer| buffer.borrow().clone())
}

/// Clears the captured GraphicsBox buffer
fn clear_captured_graphicsbox() {
  CAPTURED_GRAPHICSBOX.with(|buffer| {
    *buffer.borrow_mut() = None;
  });
}

/// Stores a GraphicsBox expression string for .nb export
pub fn capture_graphicsbox(expr: &str) {
  CAPTURED_GRAPHICSBOX.with(|buffer| {
    *buffer.borrow_mut() = Some(expr.to_string());
  });
}

/// Gets the captured GraphicsBox expression
pub fn get_captured_graphicsbox() -> Option<String> {
  CAPTURED_GRAPHICSBOX.with(|buffer| buffer.borrow().clone())
}

/// Clears the captured output SVG buffer
fn clear_captured_output_svg() {
  CAPTURED_OUTPUT_SVG.with(|buffer| {
    *buffer.borrow_mut() = None;
  });
}

/// Stores an SVG rendering of the text output
fn capture_output_svg(svg: &str) {
  CAPTURED_OUTPUT_SVG.with(|buffer| {
    *buffer.borrow_mut() =
      Some(functions::graphics::pin_outlined_letter_colors(svg).into_owned());
  });
}

/// Gets the captured output SVG
pub fn get_captured_output_svg() -> Option<String> {
  CAPTURED_OUTPUT_SVG.with(|buffer| buffer.borrow().clone())
}

/// Clears the captured audio buffer
pub fn clear_captured_sound() {
  CAPTURED_SOUND.with(|buffer| {
    *buffer.borrow_mut() = None;
  });
  EMITTED_SAMPLES.with(|buffer| {
    *buffer.borrow_mut() = None;
  });
}

/// Queue the samples of an `EmitSound` after the ones emitted earlier in the
/// same evaluation and capture the combined audio.
pub(crate) fn capture_emitted_sound(
  channels: functions::sound::Channels,
  rate: u32,
) {
  use base64::Engine;
  let wav = EMITTED_SAMPLES.with(|buffer| {
    let mut buffer = buffer.borrow_mut();
    if let Some((queued, queued_rate)) = buffer.as_mut() {
      let resampled: functions::sound::Channels = channels
        .iter()
        .map(|c| functions::sound::resample_linear(c, rate, *queued_rate))
        .collect();
      functions::sound::append_channels(queued, &resampled);
      functions::sound::channels_to_wav(queued, *queued_rate)
    } else {
      let wav = functions::sound::channels_to_wav(&channels, rate);
      *buffer = Some((channels, rate));
      wav
    }
  });
  capture_sound(&base64::engine::general_purpose::STANDARD.encode(&wav));
}

/// Stores synthesized audio as a base64-encoded WAV (from Play/Sound).
pub(crate) fn capture_sound(wav_base64: &str) {
  capture_audio(AudioOutput {
    base64: wav_base64.to_string(),
    mime: "audio/wav".to_string(),
    label: None,
    embedded: false,
  });
}

/// Stores playable audio (e.g. from a file-backed Audio object).
fn capture_audio(audio: AudioOutput) {
  CAPTURED_SOUND.with(|buffer| {
    *buffer.borrow_mut() = Some(audio);
  });
}

/// Gets the captured playable audio, if any.
pub fn get_captured_sound() -> Option<AudioOutput> {
  CAPTURED_SOUND.with(|buffer| buffer.borrow().clone())
}

/// One timed step of an evaluation whose `Pause`s are recorded rather than
/// slept (see `with_pause_recording`): what the watched variables held when
/// the `Pause` was reached, the sound emitted since the previous step, and
/// how long the `Pause` waits before the evaluation goes on.
#[derive(Debug, Clone, PartialEq)]
pub struct PauseFrame {
  /// `(name, InputForm source)` of each watched variable that has a value.
  pub state: Vec<(String, String)>,
  /// Audio `EmitSound` produced since the previous step.
  pub sound: Option<AudioOutput>,
  /// The length of the `Pause`, in seconds.
  pub duration: f64,
}

/// At most this many `Pause`s of one recorded evaluation are kept; the
/// evaluation is aborted at the next one. A front end has to stop a loop
/// such as `While[play, …; Pause[1]]` somewhere, as it cannot be interrupted
/// while it is being recorded.
pub const MAX_RECORDED_PAUSES: usize = 256;

/// Recorded `Pause`s of one evaluation may wait this many seconds in total
/// before the evaluation is aborted (see `MAX_RECORDED_PAUSES`).
pub const MAX_RECORDED_PAUSE_SECONDS: f64 = 600.0;

struct PauseRecorder {
  names: Vec<String>,
  frames: Vec<PauseFrame>,
  elapsed: f64,
  truncated: bool,
}

thread_local! {
  static PAUSE_RECORDER: RefCell<Option<PauseRecorder>> =
    const { RefCell::new(None) };
}

/// Run `f` with every positive `Pause` recorded as a `PauseFrame` instead of
/// sleeping, watching the variables `names`. Returns `f`'s result, the
/// frames in order, and whether the evaluation ran past the recording budget
/// (`MAX_RECORDED_PAUSES`, `MAX_RECORDED_PAUSE_SECONDS`) and was aborted.
pub fn with_pause_recording<T>(
  names: &[String],
  f: impl FnOnce() -> T,
) -> (T, Vec<PauseFrame>, bool) {
  let outer = PAUSE_RECORDER.with(|r| {
    r.borrow_mut().replace(PauseRecorder {
      names: names.to_vec(),
      frames: Vec::new(),
      elapsed: 0.0,
      truncated: false,
    })
  });
  let result = f();
  let recorder =
    PAUSE_RECORDER.with(|r| std::mem::replace(&mut *r.borrow_mut(), outer));
  let recorder = recorder.expect("pause recorder installed above");
  (result, recorder.frames, recorder.truncated)
}

/// Record a `Pause[secs]` when an evaluation is being recorded. `None` when
/// nothing is recording (the caller sleeps as usual), `Some(true)` once the
/// step is recorded, and `Some(false)` when the recording budget is spent
/// and the evaluation must be aborted.
pub(crate) fn record_pause(secs: f64) -> Option<bool> {
  let names = PAUSE_RECORDER
    .with(|r| r.borrow().as_ref().map(|r| (r.names.clone(), r.truncated)));
  let (names, truncated) = names?;
  if truncated {
    return Some(false);
  }
  let state = functions::graphics::read_manipulate_state(&names);
  let sound = get_captured_sound();
  clear_captured_sound();
  PAUSE_RECORDER.with(|r| {
    let mut r = r.borrow_mut();
    let r = r.as_mut()?;
    r.frames.push(PauseFrame {
      state,
      sound,
      duration: secs,
    });
    r.elapsed += secs;
    if r.frames.len() >= MAX_RECORDED_PAUSES
      || r.elapsed >= MAX_RECORDED_PAUSE_SECONDS
    {
      r.truncated = true;
    }
    Some(true)
  })
}

/// Set a system variable (like $ScriptCommandLine) in the environment
/// The active `$RecursionLimit` as a depth: the user-assigned value when one
/// is in scope (`Infinity` — or any value too large for `usize` — meaning
/// unlimited), otherwise Wolfram's default of 1024.
///
/// `Block[{$RecursionLimit = Infinity}, …]` writes and restores the variable
/// through the ordinary environment, so this reads it live rather than caching
/// it; the evaluator only calls it once a recursion is already deep.
pub(crate) fn recursion_limit() -> usize {
  const DEFAULT_RECURSION_LIMIT: usize = 1024;
  let stored = ENV.with(|e| e.borrow().get("$RecursionLimit").cloned());
  let text = match stored {
    Some(StoredValue::Raw(s)) => s,
    Some(StoredValue::ExprVal(expr)) => {
      syntax::format_expr(&expr, syntax::ExprForm::Input)
    }
    _ => return DEFAULT_RECURSION_LIMIT,
  };
  let text = text.trim();
  if text == "Infinity" {
    return usize::MAX;
  }
  text.parse::<usize>().unwrap_or(DEFAULT_RECURSION_LIMIT)
}

/// The active `{$MinPrecision, $MaxPrecision}` bounds on the precision of
/// arbitrary-precision numbers produced by arithmetic. Defaults to
/// `{0, Infinity}`, i.e. no clamping. Read live from the environment, so
/// `Block[{$MinPrecision = p, $MaxPrecision = p}, …]` fixes the working
/// precision of every arbitrary-precision operation inside the block.
pub(crate) fn precision_bounds() -> (f64, f64) {
  fn read(name: &str, default: f64) -> f64 {
    let stored = ENV.with(|e| e.borrow().get(name).cloned());
    let text = match stored {
      Some(StoredValue::Raw(s)) => s,
      Some(StoredValue::ExprVal(expr)) => match &expr {
        syntax::Expr::Integer(n) => return *n as f64,
        syntax::Expr::Real(f) => return *f,
        syntax::Expr::BigFloat(d, _) => d.clone(),
        other => syntax::format_expr(other, syntax::ExprForm::Input),
      },
      _ => return default,
    };
    let text = text.trim();
    if text == "Infinity" {
      return f64::INFINITY;
    }
    text
      .split('`')
      .next()
      .and_then(|t| t.parse::<f64>().ok())
      .unwrap_or(default)
  }
  (
    read("$MinPrecision", 0.0),
    read("$MaxPrecision", f64::INFINITY),
  )
}

/// Clamp the precision of an arbitrary-precision arithmetic result to the
/// active `$MinPrecision`/`$MaxPrecision` bounds.
pub(crate) fn clamp_to_precision_bounds(prec: f64) -> f64 {
  let (lo, hi) = precision_bounds();
  if prec < lo {
    lo
  } else if prec > hi {
    hi
  } else {
    prec
  }
}

/// `-log10(Σ 10^-dᵢ)`: the digits left when errors of 10^-dᵢ add up, for
/// any magnitude of the dᵢ (10^-d underflows past 308 digits, and a sum of
/// zeros read as infinite precision). Infinite dᵢ contribute nothing;
/// `None` when every one is infinite or there are none.
pub(crate) fn combined_error_digits(
  digits: impl IntoIterator<Item = f64>,
) -> Option<f64> {
  let digits: Vec<f64> = digits.into_iter().filter(|d| d.is_finite()).collect();
  let least = digits.iter().copied().fold(f64::INFINITY, f64::min);
  if !least.is_finite() {
    return None;
  }
  let scaled: f64 = digits.iter().map(|d| 10f64.powf(least - d)).sum();
  Some(least - scaled.log10())
}

/// Report a `$RecursionLimit` overrun the way wolframscript does and raise
/// the signal that unwinds the evaluation.
///
/// Returning the over-deep call *unevaluated* instead — what Woxi used to do
/// — is not a cheaper approximation but a hang: a recursion that branches
/// keeps exploring its siblings once the deep one is capped, so a bounded
/// depth still costs an unbounded number of evaluations. The nightly fuzzer
/// timed out on exactly that (a `MergeSort` whose `Partition` never
/// evaluated, so `Map` recursed over its arguments), where wolframscript
/// terminates in seconds.
pub(crate) fn recursion_limit_exceeded(limit: usize) -> InterpreterError {
  emit_message(&format!(
    "$RecursionLimit::reclim: Recursion depth of {limit} exceeded."
  ));
  start_termination("RecursionLimit")
}

thread_local! {
  static NO_RESULT: Cell<bool> = const { Cell::new(false) };
}

/// Whether the last top-level evaluation ended without any result, not
/// even `Null` — an uncaught `SystemException` (out of memory), after which
/// wolframscript prints nothing. Reading it clears it.
pub fn take_no_result() -> bool {
  NO_RESULT.with(Cell::take)
}

/// Begin unwinding the current evaluation with a `TerminatedEvaluation[tag]`.
///
/// The signal is latched rather than merely returned: plenty of evaluation
/// sites read a sub-evaluation's `Err` as "this did not work out" and go on
/// to try something else — a `/;` condition that fails to produce `True` is
/// simply not met, for one — which would restart the very recursion that hit
/// the limit and report the overrun again. While the latch is set, every
/// evaluation refuses to start, so the unwind reaches the top level whatever
/// it passes through. [`take_termination`] clears it there.
pub(crate) fn start_termination(tag: &'static str) -> InterpreterError {
  TERMINATION_IN_FLIGHT.with(|t| t.set(Some(tag)));
  InterpreterError::Terminated(tag)
}

/// The tag of the termination currently unwinding, if any.
pub(crate) fn termination_in_flight() -> Option<&'static str> {
  TERMINATION_IN_FLIGHT.with(Cell::get)
}

/// Clear the latch and report which termination, if any, was in flight.
pub(crate) fn take_termination() -> Option<&'static str> {
  TERMINATION_IN_FLIGHT.with(std::cell::Cell::take)
}

/// The value a terminated evaluation reports.
fn terminated_evaluation_expr(tag: &'static str) -> syntax::Expr {
  helpers::call1(
    "TerminatedEvaluation",
    syntax::Expr::String(tag.to_string()),
  )
}

/// Resolve an evaluation's outcome against a pending termination, clearing
/// the latch. A termination outranks both the `Err` it raised and whatever
/// value a call site that swallowed that `Err` came back with.
fn settle_termination(
  result: Result<syntax::Expr, InterpreterError>,
) -> Result<syntax::Expr, InterpreterError> {
  match take_termination() {
    Some(tag) => Ok(terminated_evaluation_expr(tag)),
    None => result,
  }
}

pub fn set_system_variable(name: &str, value: &str) {
  ENV.with(|e| {
    e.borrow_mut()
      .insert(name.to_string(), StoredValue::Raw(value.to_string()));
  });
}

/// Remove a first line that starts with "#!" (shebang);
/// returns the remainder as a new `String`.
pub fn without_shebang(src: &str) -> String {
  if src.starts_with("#!") {
    src.lines().skip(1).collect::<Vec<_>>().join("\n")
  } else {
    src.to_owned()
  }
}

/// Get all defined symbol names (variables and user functions).
/// Used by the Names[] function.
pub fn get_defined_names() -> Vec<String> {
  let mut names = Vec::new();
  ENV.with(|e| {
    for key in e.borrow().keys() {
      names.push(key.clone());
    }
  });
  FUNC_DEFS.with(|m| {
    names.extend(m.borrow().keys().cloned());
  });
  names.sort();
  names.dedup();
  names
}

/// Push a context onto the Begin/End context stack.
pub fn push_context(ctx: String) {
  CONTEXT_STACK.with(|s| s.borrow_mut().push(ctx));
}

/// Pop a context from the Begin/End context stack.
/// Returns the popped context, or None if the stack is empty.
pub fn pop_context() -> Option<String> {
  CONTEXT_STACK.with(|s| s.borrow_mut().pop())
}

/// The currently active context — the top of the Begin/BeginPackage
/// stack, or `"Global`"` when nothing has been pushed.
/// Whether `$Context`, `$ContextPath` and `$ContextAliases` are all at their
/// defaults (`Global``, `{System`, Global`}`, none), checked without
/// allocating: symbol resolution asks this for nearly every symbol it
/// touches.
pub fn contexts_are_default() -> bool {
  let context_default =
    CONTEXT_STACK.with(|s| s.borrow().last().is_none_or(|c| c == "Global`"));
  if !context_default {
    return false;
  }
  // An assigned `$ContextPath` still has to be folded in; let the general
  // path handle it.
  let path_assigned = ENV.with(|e| {
    e.try_borrow()
      .map_or(true, |env| env.contains_key("$ContextPath"))
  });
  if path_assigned {
    return false;
  }
  let is_default_path =
    |p: &[String]| p.len() == 2 && p[0] == "System`" && p[1] == "Global`";
  let path_default = CONTEXT_PATH_STACK.with(|s| match s.borrow().last() {
    Some(top) => is_default_path(top),
    None => CONTEXT_PATH_BASE
      .with(|b| b.borrow().as_deref().is_none_or(is_default_path)),
  });
  path_default && !has_context_aliases()
}

pub fn current_context() -> String {
  CONTEXT_STACK.with(|s| {
    s.borrow()
      .last()
      .cloned()
      .unwrap_or_else(|| "Global`".to_string())
  })
}

/// Fold a `$ContextPath` that was assigned to the variable into the path
/// Woxi resolves symbols against.
///
/// `$ContextPath` is an ordinary variable in the Wolfram Language, and
/// `AppendTo[$ContextPath, "C`"]` is a normal way to make a context's symbols
/// reachable. Woxi keeps the path on a stack that `BeginPackage[]` and
/// `EndPackage[]` maintain, so an assignment has to be moved onto whichever
/// entry is current when it happens — otherwise the two disagree, and which
/// one answers depends on who is asking.
fn absorb_assigned_context_path() {
  let assigned = match &variable_value("$ContextPath") {
    Some(syntax::Expr::List(entries)) => entries
      .iter()
      .map(|entry| match entry {
        syntax::Expr::String(context) => Some(context.clone()),
        _ => None,
      })
      .collect::<Option<Vec<String>>>(),
    _ => None,
  };
  // A value that is not a list of contexts is left where it is: it is not a
  // path, and dropping it would lose whatever the user stored.
  let Some(path) = assigned else {
    return;
  };
  ENV.with(|e| e.borrow_mut().remove("$ContextPath"));
  CONTEXT_PATH_STACK.with(|s| {
    let mut stack = s.borrow_mut();
    match stack.last_mut() {
      Some(top) => *top = path,
      None => CONTEXT_PATH_BASE.with(|b| *b.borrow_mut() = Some(path)),
    }
  });
}

/// The currently active `$ContextPath` — the top of the
/// `CONTEXT_PATH_STACK`, or the `["System`", "Global`"]` default
/// when nothing has been pushed by `BeginPackage[]`.
pub fn current_context_path() -> Vec<String> {
  absorb_assigned_context_path();
  CONTEXT_PATH_STACK
    .with(|s| s.borrow().last().cloned())
    .or_else(|| CONTEXT_PATH_BASE.with(|b| b.borrow().clone()))
    .unwrap_or_else(|| vec!["System`".to_string(), "Global`".to_string()])
}

/// Whether `context` is on the current `$ContextPath`, without copying it.
pub fn context_path_contains(context: &str) -> bool {
  absorb_assigned_context_path();
  let on = |path: &[String]| path.iter().any(|c| c == context);
  CONTEXT_PATH_STACK
    .with(|s| s.borrow().last().map(|p| on(p)))
    .or_else(|| CONTEXT_PATH_BASE.with(|b| b.borrow().as_deref().map(on)))
    .unwrap_or(matches!(context, "System`" | "Global`"))
}

/// Put `context` at the front of `$ContextPath`, as loading a package that
/// provides it does. A context already on the path stays where it is.
pub fn prepend_to_context_path(context: &str) {
  let mut path = current_context_path();
  if path.iter().any(|entry| entry == context) {
    return;
  }
  path.insert(0, context.to_string());
  CONTEXT_PATH_STACK.with(|s| {
    let mut stack = s.borrow_mut();
    match stack.last_mut() {
      Some(top) => *top = path,
      None => CONTEXT_PATH_BASE.with(|b| *b.borrow_mut() = Some(path)),
    }
  });
}

/// Push a new `$ContextPath` value (used by `BeginPackage[]`).
pub fn push_context_path(path: Vec<String>) {
  absorb_assigned_context_path();
  CONTEXT_PATH_STACK.with(|s| s.borrow_mut().push(path));
}

/// Pop the topmost `$ContextPath` value (used by `EndPackage[]`).
pub fn pop_context_path() -> Option<Vec<String>> {
  absorb_assigned_context_path();
  CONTEXT_PATH_STACK.with(|s| s.borrow_mut().pop())
}

/// Whether any `BeginPackage[]` is currently active (i.e. the
/// `$ContextPath` stack is non-empty). Used by `EndPackage[]` to decide
/// between popping and emitting `EndPackage::noctx`.
pub fn has_package_context() -> bool {
  CONTEXT_PATH_STACK.with(|s| !s.borrow().is_empty())
}

/// Everything that decides what `$ContextPath` is right now. Paired with
/// [`restore_context_path`] to undo whatever a file did to the path while it
/// was being read — `Needs["ctx`" -> alias]` leaves `$ContextPath` exactly as
/// it found it.
pub type ContextPathState = (Vec<Vec<String>>, Option<Vec<String>>);

/// Snapshot the `$ContextPath` state.
pub fn save_context_path() -> ContextPathState {
  absorb_assigned_context_path();
  (
    CONTEXT_PATH_STACK.with(|s| s.borrow().clone()),
    CONTEXT_PATH_BASE.with(|b| b.borrow().clone()),
  )
}

/// Put the `$ContextPath` state back the way [`save_context_path`] found it.
pub fn restore_context_path(saved: ContextPathState) {
  let (stack, base) = saved;
  ENV.with(|e| e.borrow_mut().remove("$ContextPath"));
  CONTEXT_PATH_STACK.with(|s| *s.borrow_mut() = stack);
  CONTEXT_PATH_BASE.with(|b| *b.borrow_mut() = base);
}

/// The value a variable is bound to in the store, as an expression. `None`
/// when nothing has been assigned to it — a system variable then still has
/// its built-in default, which `get_system_variable` supplies.
pub fn variable_value(name: &str) -> Option<syntax::Expr> {
  // A store that is mid-update is borrowed mutably by the evaluator; a lookup
  // that lands there (resolving a context alias while a value is being
  // assigned, say) reads it as "unbound" rather than panicking.
  let stored =
    ENV.with(|e| e.try_borrow().ok().and_then(|env| env.get(name).cloned()))?;
  match stored {
    StoredValue::ExprVal(expr) => Some(expr),
    StoredValue::Raw(raw) => syntax::string_to_expr(&raw).ok(),
    StoredValue::Association(items) => Some(syntax::Expr::Association(
      items
        .into_iter()
        .map(|(k, v)| {
          let key = syntax::string_to_expr(&k)
            .unwrap_or_else(|_| syntax::Expr::String(k.clone()));
          (key, v)
        })
        .collect(),
    )),
  }
}

/// Is the symbol `name` bound to an Association?
///
/// One reaches `ENV` in either of two shapes: the key-string
/// [`StoredValue::Association`] a top-level `a = <||>` builds, or a plain
/// `Expr::Association` inside [`StoredValue::ExprVal`] — which is what
/// `Module[{a = <||>}, …]` leaves, since localization stores the evaluated
/// initial value as an expression. Both must count, or `a[key] = value`
/// installs a DownValue on the local instead of adding a key.
pub fn symbol_holds_association(name: &str) -> bool {
  ENV.with(|e| {
    e.try_borrow().is_ok_and(|env| {
      matches!(
        env.get(name),
        Some(
          StoredValue::Association(_)
            | StoredValue::ExprVal(syntax::Expr::Association(_))
        )
      )
    })
  })
}

/// What became of an entry to set under a path of keys.
pub enum KeyPath {
  Set,
  /// The key that has no value on the way.
  Missing(syntax::Expr),
  /// The symbol, or a value on the way, is no association.
  NoAssociation,
}

/// Set the entry of the association `name` holds that `keys` lead to through
/// the associations inside it. Only the last key may be a new one.
pub fn set_association_path(
  name: &str,
  keys: &[syntax::Expr],
  value: syntax::Expr,
) -> KeyPath {
  let Some((first, rest)) = keys.split_first() else {
    return KeyPath::NoAssociation;
  };
  if rest.is_empty() {
    return if set_association_entry(name, first, value) {
      KeyPath::Set
    } else {
      KeyPath::NoAssociation
    };
  }
  fn set_below(
    at: &mut syntax::Expr,
    keys: &[syntax::Expr],
    value: syntax::Expr,
  ) -> KeyPath {
    let syntax::Expr::Association(pairs) = at else {
      return KeyPath::NoAssociation;
    };
    let Some((key, rest)) = keys.split_first() else {
      return KeyPath::NoAssociation;
    };
    let shown = syntax::expr_to_string(key);
    let entry = pairs
      .iter_mut()
      .find(|(k, _)| syntax::expr_to_string(k) == shown);
    match entry {
      Some((_, old)) if rest.is_empty() => *old = value,
      Some((_, inner)) => return set_below(inner, rest, value),
      None if rest.is_empty() => pairs.push((key.clone(), value)),
      None => return KeyPath::Missing(key.clone()),
    }
    KeyPath::Set
  }
  let key_string = syntax::expr_to_string(first);
  ENV.with(|e| {
    let mut env = e.borrow_mut();
    let inner = match env.get_mut(name) {
      Some(StoredValue::Association(pairs)) => pairs
        .iter_mut()
        .find(|(k, _)| *k == key_string)
        .map(|(_, v)| v),
      Some(StoredValue::ExprVal(syntax::Expr::Association(pairs))) => pairs
        .iter_mut()
        .find(|(k, _)| syntax::expr_to_string(k) == key_string)
        .map(|(_, v)| v),
      _ => return KeyPath::NoAssociation,
    };
    match inner {
      Some(inner) => set_below(inner, rest, value),
      None => KeyPath::Missing(first.clone()),
    }
  })
}

/// Set one entry of the Association bound to `name`, appending it when the
/// key is new. Returns false when `name` holds no Association.
pub fn set_association_entry(
  name: &str,
  key: &syntax::Expr,
  value: syntax::Expr,
) -> bool {
  let key_string = syntax::expr_to_string(key);
  ENV.with(|e| {
    let mut env = e.borrow_mut();
    match env.get_mut(name) {
      Some(StoredValue::Association(pairs)) => {
        match pairs.iter_mut().find(|(k, _)| *k == key_string) {
          Some(pair) => pair.1 = value,
          None => pairs.push((key_string, value)),
        }
        true
      }
      Some(StoredValue::ExprVal(syntax::Expr::Association(pairs))) => {
        match pairs
          .iter_mut()
          .find(|(k, _)| syntax::expr_to_string(k) == key_string)
        {
          Some(pair) => pair.1 = value,
          None => pairs.push((key.clone(), value)),
        }
        true
      }
      _ => false,
    }
  })
}

/// Whether any context alias is in force. Kept to a single lookup: this sits
/// on the path every symbol resolution takes, while [`context_aliases`] has
/// to decode the association.
pub fn has_context_aliases() -> bool {
  ENV.with(|e| {
    e.try_borrow()
      .is_ok_and(|env| match env.get("$ContextAliases") {
        Some(StoredValue::Association(items)) => !items.is_empty(),
        Some(StoredValue::ExprVal(syntax::Expr::Association(items))) => {
          !items.is_empty()
        }
        Some(_) => true,
        None => false,
      })
  })
}

/// The `$ContextAliases` mapping as `(alias, target)` pairs, in the order the
/// association holds them. Aliases live in the ordinary variable store, so a
/// plain `$ContextAliases["c`"] = "LongContext`"` sets one just as
/// `Needs["LongContext`" -> "c`"]` does.
pub fn context_aliases() -> Vec<(String, String)> {
  let Some(value) = variable_value("$ContextAliases") else {
    return Vec::new();
  };
  let syntax::Expr::Association(pairs) = &value else {
    return Vec::new();
  };
  pairs
    .iter()
    .filter_map(|(k, v)| match (k, v) {
      (syntax::Expr::String(alias), syntax::Expr::String(target)) => {
        Some((alias.clone(), target.clone()))
      }
      _ => None,
    })
    .collect()
}

/// The context `alias` currently stands for, if any.
pub fn context_alias_target(alias: &str) -> Option<String> {
  context_aliases()
    .into_iter()
    .find(|(name, _)| name == alias)
    .map(|(_, target)| target)
}

/// Record `alias` as standing for `target` in `$ContextAliases`, replacing an
/// entry that already maps that alias. `None` drops the entry instead.
pub fn set_context_alias(alias: &str, target: Option<&str>) {
  let mut aliases = context_aliases();
  match (target, aliases.iter_mut().find(|(name, _)| name == alias)) {
    (Some(target), Some(entry)) => entry.1 = target.to_string(),
    (Some(target), None) => {
      aliases.push((alias.to_string(), target.to_string()));
    }
    (None, _) => aliases.retain(|(name, _)| name != alias),
  }
  let items = aliases
    .into_iter()
    .map(|(name, target)| {
      (
        syntax::expr_to_string(&syntax::Expr::String(name)),
        syntax::Expr::String(target),
      )
    })
    .collect();
  ENV.with(|e| {
    e.borrow_mut().insert(
      "$ContextAliases".to_string(),
      StoredValue::Association(items),
    )
  });
}

/// Register an additional package context to be reported by `$Packages`.
/// Pushed by `BeginPackage[]` (the first argument and any extras in the
/// second argument). Duplicate entries are ignored.
pub fn register_package(name: String) {
  PACKAGES_EXTRA.with(|s| {
    let mut v = s.borrow_mut();
    if !v.contains(&name) {
      v.push(name);
    }
  });
}

/// Return the dynamic `$Packages` list — extras pushed by `BeginPackage[]`
/// followed by the canonical `{"System`", "Global`"}` baseline.
pub fn packages_list() -> Vec<String> {
  let mut out = PACKAGES_EXTRA.with(|s| s.borrow().clone());
  out.push("System`".to_string());
  out.push("Global`".to_string());
  out
}

/// The `MEMO_VALUES` key of a definition for `args`: their joined spelling,
/// with every machine real rounded to an even last bit. wolframscript tells
/// the reals of definitions apart only up to that bit, so `f[0.3]` and
/// `f[0.30000000000000004]` are one definition, `f[1.]` and
/// `f[1.0000000000000002]` are two.
pub fn definition_memo_key(args: &[syntax::Expr]) -> String {
  let spelling = |arg: &syntax::Expr| {
    if !syntax::contains_inexact(arg) {
      return syntax::expr_to_string(arg);
    }
    syntax::expr_to_string(&functions::string_ast::map_expr_tree(
      arg,
      &|e: &syntax::Expr| match e {
        syntax::Expr::Real(x) if x.is_finite() && x.to_bits() & 1 == 1 => {
          Some(syntax::Expr::Real(f64::from_bits(x.to_bits() + 1)))
        }
        _ => None,
      },
    ))
  };
  args.iter().map(spelling).collect::<Vec<_>>().join("\u{1}")
}

/// The `MEMO_VALUES` key whose value a call with `args` reads from `cache`:
/// the key of a definition for them, or — for arguments holding
/// arbitrary-precision numbers — the key of an entry whose arguments are
/// `SameQ` to them.
pub fn memo_key<S: std::hash::BuildHasher>(
  cache: &HashMap<String, (Vec<syntax::Expr>, syntax::Expr), S>,
  args: &[syntax::Expr],
) -> String {
  let key = definition_memo_key(args);
  // Any argument without such a number is SameQ exactly when its spelling is
  // the same. So only entries spelled alike in the other positions are
  // candidates, and their spellings are compared, not the whole stored
  // arguments.
  let big_at: Vec<bool> = args.iter().map(holds_big_float).collect();
  if cache.contains_key(&key) || !big_at.contains(&true) {
    return key;
  }
  let parts: Vec<&str> = key.split('\u{1}').collect();
  // Check the positions holding such numbers first, shortest spelling first,
  // on the stored expressions themselves: most entries differ there, and
  // rejecting them that way touches a few numbers instead of splitting and
  // comparing every stored key (thousands of saved memoized values made each
  // new definition quadratic). The other positions are compared by spelling
  // only for the entries that survive.
  let mut big_positions: Vec<usize> =
    (0..args.len()).filter(|&i| big_at[i]).collect();
  big_positions.sort_by_key(|&i| parts.get(i).map_or(0, |p| p.len()));
  cache
    .iter()
    .filter(|(k, (stored, _))| {
      stored.len() == args.len()
        && big_positions.iter().all(|&i| {
          functions::boolean_ast::same_with_tolerant_reals(&stored[i], &args[i])
        })
        && k.split('\u{1}').count() == parts.len()
        && k
          .split('\u{1}')
          .zip(&parts)
          .zip(&big_at)
          .all(|((kp, p), &big)| big || kp == *p)
    })
    .map(|(k, _)| k)
    .min()
    .cloned()
    .unwrap_or_else(|| key.clone())
}

fn holds_big_float(e: &syntax::Expr) -> bool {
  matches!(e, syntax::Expr::BigFloat(..))
    || syntax::expr_children(e).into_iter().any(holds_big_float)
}

/// DownValues for `sym` as stored 6-tuples, merging the literal-argument
/// memoizations (kept in MEMO_VALUES, not FUNC_DEFS) back in as if they were
/// ordinary literal DownValues — synthesizing the same shape `set_ast` would
/// have produced. Memoized entries come first (literal definitions precede
/// pattern ones, matching specificity ordering) and are sorted by key for a
/// deterministic order. Returns None only when the symbol has neither.
/// Used by Definition / Information so they still report `f[0] = 42`-style
/// literal definitions after the memoization fast-path routed them aside.
pub(crate) fn down_values_with_memo(
  sym: &str,
) -> Option<Vec<evaluator::stored_rule::StoredRule>> {
  let memo_entries = MEMO_VALUES.with(|m| {
    m.borrow().get(sym).map(|cache| {
      let mut entries: Vec<_> = cache.iter().collect();
      entries.sort_by(|a, b| a.0.cmp(b.0));
      entries
        .into_iter()
        .map(|(_key, (arg_exprs, value))| {
          let n = arg_exprs.len();
          let params: Vec<String> = (0..n).map(|i| format!("_dv{i}")).collect();
          let conditions: Vec<Option<syntax::Expr>> = arg_exprs
            .iter()
            .enumerate()
            .map(|(i, a)| {
              Some(syntax::Expr::Comparison {
                operands: vec![
                  syntax::Expr::Identifier(format!("_dv{i}")),
                  a.clone(),
                ],
                operators: vec![syntax::ComparisonOp::SameQ],
              })
            })
            .collect();
          evaluator::stored_rule::StoredRule::new((
            params,
            conditions,
            vec![None; n],
            vec![None; n],
            vec![1u8; n],
            value.clone(),
          ))
        })
        .collect::<Vec<_>>()
    })
  });
  let func_defs = FUNC_DEFS.with(|m| m.borrow().get(sym).cloned());
  match (memo_entries, func_defs) {
    (None, None) => None,
    (Some(m), None) => Some(m),
    (None, Some(f)) => Some(f),
    (Some(mut m), Some(f)) => {
      m.extend(f);
      Some(m)
    }
  }
}

/// Restores previously-saved global bindings when dropped, so `f` in
/// [`with_scoped_globals`] cannot leak or lose bindings even on early return.
struct ScopedGlobals {
  saved: Vec<evaluator::symbol_values::SymbolValues>,
}

impl Drop for ScopedGlobals {
  fn drop(&mut self) {
    // Restore in reverse installation order.
    for prev in self.saved.drain(..).rev() {
      evaluator::symbol_values::restore_symbol_values(prev);
    }
  }
}

/// Run `f` with `(name, value)` bindings installed as global symbol values,
/// restoring the previous globals afterward.
///
/// Each `value` string is parsed and evaluated *once* here and stored
/// structurally (`ExprVal`), so a large literal (e.g. a Manipulate `data`
/// matrix) is parsed a single time rather than re-embedded and re-parsed on
/// every body/display/probe evaluation inside `f`. Parsing large list
/// literals dominates the cost of an interactive re-render, so this is the
/// difference between a snappy and a sluggish Manipulate widget.
pub fn with_scoped_globals<R>(
  bindings: &[(String, String)],
  f: impl FnOnce() -> R,
) -> R {
  // Each name is localized as `Block` localizes it — its attributes too,
  // so a control variable named like a protected built-in (`Tree`) can be
  // assigned by the code that runs with it bound.
  let mut saved: Vec<evaluator::symbol_values::SymbolValues> =
    Vec::with_capacity(bindings.len());
  for (name, value) in bindings {
    let evaluated = thaw_graphic(name, value)
      .or_else(|| scoped_binding_value(value))
      .unwrap_or_else(|| syntax::Expr::Identifier(name.clone()));
    saved.push(evaluator::symbol_values::take_symbol_values(name));
    ENV.with(|e| {
      e.borrow_mut()
        .insert(name.clone(), StoredValue::ExprVal(evaluated))
    });
  }
  let _guard = ScopedGlobals { saved };
  with_manipulate_frame(f)
}

thread_local! {
  /// How many [`with_manipulate_frame`] scopes are active on this thread.
  static MANIPULATE_FRAME_DEPTH: std::cell::Cell<usize> =
    const { std::cell::Cell::new(0) };
}

/// Decrements [`MANIPULATE_FRAME_DEPTH`] when dropped, so an early return
/// or a panic inside `f` cannot leave the frame marked as active.
struct ManipulateFrameGuard;

impl Drop for ManipulateFrameGuard {
  fn drop(&mut self) {
    MANIPULATE_FRAME_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
  }
}

/// Run `f` as the rendering of one `Manipulate` frame.
///
/// The Wolfram FrontEnd frames the 3D graphics a `Manipulate` displays by
/// the sphere around their box (as if `SphericalRegion -> True` were
/// given), so the picture keeps its scale while controls change the view
/// point or the contents. [`with_scoped_globals`], which installs the
/// control values for a frame, runs its closure through this.
pub fn with_manipulate_frame<R>(f: impl FnOnce() -> R) -> R {
  MANIPULATE_FRAME_DEPTH.with(|d| d.set(d.get() + 1));
  let _guard = ManipulateFrameGuard;
  f()
}

/// Whether the current evaluation renders a `Manipulate` frame (see
/// [`with_manipulate_frame`]).
pub fn in_manipulate_frame() -> bool {
  MANIPULATE_FRAME_DEPTH.with(|d| d.get() > 0)
}

/// Parsed statements of binding sources, keyed by the source text.
///
/// A Manipulate installs all of its bindings for every frame and for every
/// control it inspects, so the same sources are read over and over: a
/// 200 KB image literal cost seconds per frame, and a Demonstration with
/// some eighty small state variables (tables of a few dozen numbers each)
/// re-parsed thousands of them before its first frame was drawn. Only the
/// parse is cached; the statements are still evaluated on every install.
#[derive(Default)]
struct BindingParseCache {
  entries:
    std::collections::HashMap<String, std::rc::Rc<Vec<(usize, syntax::Expr)>>>,
  /// Total length of the cached source texts.
  source_bytes: usize,
}

impl BindingParseCache {
  /// Most sources kept at once.
  const MAX_ENTRIES: usize = 4096;
  /// Most source text kept at once, so a few huge literals cannot pin
  /// unbounded memory.
  const MAX_SOURCE_BYTES: usize = 16 * 1024 * 1024;

  fn insert(
    &mut self,
    source: &str,
    statements: std::rc::Rc<Vec<(usize, syntax::Expr)>>,
  ) {
    if self.entries.len() >= Self::MAX_ENTRIES
      || self.source_bytes + source.len() > Self::MAX_SOURCE_BYTES
    {
      self.entries.clear();
      self.source_bytes = 0;
    }
    if self
      .entries
      .insert(source.to_string(), statements)
      .is_none()
    {
      self.source_bytes += source.len();
    }
  }
}

thread_local! {
  static BINDING_PARSE_CACHE: std::cell::RefCell<BindingParseCache> =
    std::cell::RefCell::new(BindingParseCache::default());
}

/// How many binding sources [`scoped_binding_value`] has parsed (rather
/// than found in its cache) on this thread.
#[doc(hidden)]
pub fn binding_source_parse_count() -> usize {
  BINDING_SOURCE_PARSES.with(std::cell::Cell::get)
}

thread_local! {
  static BINDING_SOURCE_PARSES: std::cell::Cell<usize> =
    const { std::cell::Cell::new(0) };
}

/// Record `value` as the parse of `source`, the text it was just written as.
///
/// The state a Manipulate body leaves behind is written to a source string
/// and installed again for the next frame. A simulation changes it on every
/// frame, so without this each frame parsed a text it had only just printed
/// (all particles, and the picture drawn from them), which took longer than
/// computing the frame. Only values whose text reads back as the same
/// expression are recorded; anything else is still parsed from its source.
pub(crate) fn remember_binding_value(source: &str, value: &syntax::Expr) {
  fn reads_back(e: &syntax::Expr) -> bool {
    use syntax::Expr;
    match e {
      Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::String(_)
      | Expr::Identifier(_)
      | Expr::Constant(_) => true,
      Expr::Real(x) => x.is_finite(),
      Expr::List(items) => items.iter().all(reads_back),
      Expr::FunctionCall { args, .. } => args.iter().all(reads_back),
      Expr::Rule {
        pattern,
        replacement,
      } => reads_back(pattern) && reads_back(replacement),
      Expr::BinaryOp { left, right, .. } => {
        reads_back(left) && reads_back(right)
      }
      Expr::UnaryOp { operand, .. } => reads_back(operand),
      _ => false,
    }
  }
  if !reads_back(value) {
    return;
  }
  BINDING_PARSE_CACHE.with(|c| {
    let mut cache = c.borrow_mut();
    if !cache.entries.contains_key(source) {
      cache.insert(source, std::rc::Rc::new(vec![(1, value.clone())]));
    }
  });
}

/// The value a binding's source text evaluates to, reusing an earlier parse
/// of the same source.
fn scoped_binding_value(source: &str) -> Option<syntax::Expr> {
  let cached =
    BINDING_PARSE_CACHE.with(|c| c.borrow().entries.get(source).cloned());
  let statements = if let Some(statements) = cached {
    statements
  } else {
    BINDING_SOURCE_PARSES.with(|n| n.set(n.get() + 1));
    let statements =
      std::rc::Rc::new(parse_statements_with_lines(source).ok()?);
    BINDING_PARSE_CACHE
      .with(|c| c.borrow_mut().insert(source, statements.clone()));
    statements
  };
  evaluate_statements(&statements).ok()
}

thread_local! {
  /// Rendered graphics held by Manipulate state variables, keyed by variable
  /// name. A picture has no re-parseable source (it prints as `-Graphics-`),
  /// so it is kept here between frames instead of in the binding string.
  static FROZEN_GRAPHICS: std::cell::RefCell<
    std::collections::HashMap<String, syntax::Expr>,
  > = std::cell::RefCell::new(std::collections::HashMap::new());
}

const FROZEN_GRAPHIC_PREFIX: &str = "\u{0}frozen-graphic:";

/// Binding value for a state variable that holds a rendered graphic: a marker
/// [`with_scoped_globals`] resolves back to the graphic itself. `None` when
/// `value` is not a graphic or a (nested) list holding one — e.g. the
/// `{problem, solution}` pair of pictures a button action stores.
pub fn freeze_graphic(name: &str, value: &syntax::Expr) -> Option<String> {
  fn holds_graphic(e: &syntax::Expr) -> bool {
    match e {
      syntax::Expr::Graphics { .. } => true,
      syntax::Expr::List(items) => items.iter().any(holds_graphic),
      _ => false,
    }
  }
  if !holds_graphic(value) {
    return None;
  }
  FROZEN_GRAPHICS
    .with(|m| m.borrow_mut().insert(name.to_string(), value.clone()));
  Some(format!("{FROZEN_GRAPHIC_PREFIX}{name}"))
}

/// Whether a binding value is a marker produced by [`freeze_graphic`].
pub fn is_frozen_graphic(value: &str) -> bool {
  value.starts_with(FROZEN_GRAPHIC_PREFIX)
}

fn thaw_graphic(name: &str, value: &str) -> Option<syntax::Expr> {
  if !is_frozen_graphic(value) {
    return None;
  }
  FROZEN_GRAPHICS.with(|m| m.borrow().get(name).cloned())
}

/// Clear all thread-local interpreter state (environment variables
/// and user-defined functions).  Useful for isolating test runs.
pub fn clear_state() {
  ENV.with(|e| e.borrow_mut().clear());
  FROZEN_GRAPHICS.with(|m| m.borrow_mut().clear());
  functions::graphics::clear_display_pictures();
  FUNC_DEFS.with(|m| m.borrow_mut().clear());
  MEMO_VALUES.with(|m| m.borrow_mut().clear());
  FUNC_ATTRS.with(|m| m.borrow_mut().clear());
  FUNC_OPTIONS.with(|m| m.borrow_mut().clear());
  FUNC_OPTIONS_DELAYED.with(|m| m.borrow_mut().clear());
  OBSOLETE_WARNED.with(|m| m.borrow_mut().clear());
  FUNC_OPTS_INLINE.with(|m| m.borrow_mut().clear());
  UPVALUES.with(|m| m.borrow_mut().clear());
  SOW_STACK.with(|s| s.borrow_mut().clear());
  CONTEXT_STACK.with(|s| s.borrow_mut().clear());
  CONTEXT_PATH_STACK.with(|s| s.borrow_mut().clear());
  CONTEXT_PATH_BASE.with(|b| *b.borrow_mut() = None);
  evaluator::contexts::clear_symbol_table();
  PACKAGES_EXTRA.with(|s| s.borrow_mut().clear());
  RECURSION_DEPTH.with(|d| d.set(0));
  EVAL_STACK.with(|s| s.borrow_mut().clear());
  LAST_ERROR_TRACE.with(|t| *t.borrow_mut() = None);
  evaluator::assignment::USER_PRINT_FORMS.with(|v| v.borrow_mut().clear());
  evaluator::assignment::FORMAT_VALUES.with(|m| m.borrow_mut().clear());
  evaluator::assignment::SUB_VALUES.with(|m| m.borrow_mut().clear());
  evaluator::assignment::DELAYED_OWN_VALUES.with(|m| m.borrow_mut().clear());
  evaluator::assignment::N_VALUES.with(|m| m.borrow_mut().clear());
  functions::entity_ast::clear_entity_stores();
  // Closes this thread's sockets and stops the threads behind them, so a
  // cleared session cannot inherit a server bound by an earlier one.
  functions::socket_ast::clear_sockets();
  #[cfg(not(target_arch = "wasm32"))]
  functions::paclet::clear_loaded_directories();
  unseed_rng();
  clear_captured_stdout();
  reset_message_stop_counts();
  // Which messages are switched off is session state like any other, so a
  // cleared session starts with every message on again. (Not part of
  // `reset_message_stop_counts`, which runs at the start of every top-level
  // evaluation — an `Off` holds for the rest of the session.)
  OFF_MESSAGES.with(|s| s.borrow_mut().clear());
  clear_captured_graphics();
  clear_captured_graphicsbox();
}

/// Whether a script runs, that is, whether `$ScriptCommandLine` was set.
pub(crate) fn is_script() -> bool {
  ENV.with(|e| e.borrow().contains_key("$ScriptCommandLine"))
}

/// Set the $ScriptCommandLine variable from command-line arguments
pub fn set_script_command_line(args: &[String]) {
  // Format as a Wolfram list: {"script.wls", "arg1", "arg2", ...}
  let list_str = format!(
    "{{{}}}",
    args
      .iter()
      .map(|s| format!("\"{s}\""))
      .collect::<Vec<_>>()
      .join(", ")
  );
  set_system_variable("$ScriptCommandLine", &list_str);
}

// Track recursion depth to avoid clearing stdout in nested calls
thread_local! {
    static INTERPRET_DEPTH: std::cell::RefCell<usize> = const { std::cell::RefCell::new(0) };
}

/// Whether `s` is one balanced `{…}` group rather than several in a row.
///
/// Starting with `{` and ending with `}` is not enough: `{1, 2} {3, 4}` also
/// does, and it is an implicit multiplication (`{3, 8}`), not a list literal.
/// Callers use this to keep the list fast path from echoing such input back.
/// Whether `s` is a list literal in the exact form it prints in: braces,
/// `, ` separators and atoms that evaluate to themselves (canonical
/// integers and symbols without a value). See the list fast path in
/// `interpret`.
fn is_canonical_list_literal(s: &str) -> bool {
  let self_evaluating_symbol = |name: &str| {
    let mut chars = name.chars();
    chars.next().is_some_and(|c| c.is_ascii_alphabetic())
      && chars.all(|c| c.is_ascii_alphanumeric())
      && evaluator::named_color_expr(name).is_none()
      && !ENV.with(|e| e.borrow().contains_key(name))
      && !matches!(
        name,
        "Now"
          | "Today"
          | "Tomorrow"
          | "Yesterday"
          | "Thick"
          | "Thin"
          | "Dashed"
          | "Dotted"
          | "DotDashed"
          | "Nothing"
      )
  };
  let canonical_integer = |digits: &str| {
    !digits.is_empty()
      && digits.bytes().all(|b| b.is_ascii_digit())
      && (digits == "0" || !digits.starts_with('0'))
  };
  let bytes = s.as_bytes();
  let mut depth = 0usize;
  let mut i = 0;
  // After `{` an element or `}` may follow; after an element `, ` or `}`.
  let mut expect_element = true;
  while i < bytes.len() {
    match bytes[i] {
      b'{' if expect_element => {
        depth += 1;
        i += 1;
      }
      b'}' if depth > 0 && (!expect_element || bytes[i - 1] == b'{') => {
        depth -= 1;
        expect_element = false;
        i += 1;
        if depth == 0 {
          return i == bytes.len();
        }
      }
      b',' if !expect_element && bytes.get(i + 1) == Some(&b' ') => {
        expect_element = true;
        i += 2;
      }
      _ if expect_element && depth > 0 => {
        let len = bytes[i..]
          .iter()
          .take_while(|b| b.is_ascii_alphanumeric())
          .count();
        let atom = &s[i..i + len];
        if !(canonical_integer(atom) || self_evaluating_symbol(atom)) {
          return false;
        }
        expect_element = false;
        i += len;
      }
      _ => return false,
    }
  }
  false
}

/// Render a bare machine-real literal for the `interpret` fast path, applying
/// the REPL's OutputForm rounding (see [`to_display_precision`]) so a typed-in
/// `492.44000000000005` echoes as `492.44` there but stays exact in `eval`.
fn real_literal_output(n: f64) -> String {
  let shown = if is_repl_mode() {
    round_machine_real_display(n)
  } else {
    n
  };
  syntax::format_real(shown)
}

/// Stack headroom below which a public entry point first moves evaluation
/// onto a freshly allocated stack segment. It must exceed the 2 MB red zone of
/// the evaluator's own `stacker::maybe_grow` calls by a wide margin: when the
/// caller's thread is small (a test thread, a host's worker thread — anything
/// but the CLI's 512 MB worker), every recursive evaluation step would
/// otherwise find less than the red zone left and mmap/munmap a new 4 MB
/// segment on each call, slowing evaluation down by an order of magnitude.
const ENTRY_STACK_RED_ZONE: usize = 32 * 1024 * 1024;
/// Size of the segment an entry point grows onto. Virtual memory, paged in
/// lazily, so reserving generously costs nothing until deep recursion uses it.
const ENTRY_STACK_SIZE: usize = 256 * 1024 * 1024;

/// Run `f` with at least [`ENTRY_STACK_RED_ZONE`] of stack left, growing onto
/// a new [`ENTRY_STACK_SIZE`] segment once if the current thread has less.
fn with_entry_stack<R>(f: impl FnOnce() -> R) -> R {
  stacker::maybe_grow(ENTRY_STACK_RED_ZONE, ENTRY_STACK_SIZE, f)
}

pub fn interpret(input: &str) -> Result<String, InterpreterError> {
  with_entry_stack(|| interpret_on_stack(input))
}

thread_local! {
  /// Set while a script runs whose final value is discarded: that value is
  /// then not formatted either, so formatting-time messages
  /// (`StringForm::sfr`) are not emitted for it, as with `wolframscript -file`.
  static DISCARD_FINAL_VALUE: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
}

/// [`interpret`] for a script whose final value is not shown.
pub fn interpret_discarding_result(
  input: &str,
) -> Result<(), InterpreterError> {
  struct Reset(bool);
  impl Drop for Reset {
    fn drop(&mut self) {
      DISCARD_FINAL_VALUE.set(self.0);
    }
  }
  let _reset = Reset(DISCARD_FINAL_VALUE.replace(true));
  interpret(input).map(|_| ())
}

/// Line numbers of ascending positions in a source text. Each is counted on
/// from the one before; pest's `line_col` starts over at the beginning of the
/// text, which adds up over the statements of a long file.
struct LineCounter<'a> {
  source: &'a str,
  counted_to: usize,
  line: usize,
}

impl<'a> LineCounter<'a> {
  fn new(source: &'a str) -> Self {
    Self {
      source,
      counted_to: 0,
      line: 1,
    }
  }

  /// The line, from 1, of a position not before the previous one.
  fn line_at(&mut self, position: usize) -> usize {
    self.line += self.source[self.counted_to..position].matches('\n').count();
    self.counted_to = position;
    self.line
  }
}

fn interpret_on_stack(input: &str) -> Result<String, InterpreterError> {
  // A fresh input starts from a clean slate: a termination latch that some
  // display-time evaluation left behind would otherwise refuse every later
  // evaluation on this thread. Only at the outermost call — `interpret` is
  // re-entrant, and a nested one must let the unwind through.
  if RECURSION_DEPTH.get() == 0 {
    take_termination();
  }
  // Normalize CRLF to LF so line continuation and newline handling work
  // consistently regardless of line ending style.
  let input = if input.contains('\r') {
    std::borrow::Cow::Owned(input.replace("\r\n", "\n").replace('\r', "\n"))
  } else {
    std::borrow::Cow::Borrowed(input)
  };
  // Expand Wolfram character escapes (\.HH, \:HHHH, \OOO) to their UTF-8
  // characters BEFORE any fast paths so quoted-string and other shortcuts
  // see the post-expansion form (matching wolframscript).
  let input = if input.contains('\\') {
    std::borrow::Cow::Owned(expand_char_escapes(&input))
  } else {
    input
  };
  // Treat the modifier-letter circumflex `ˆ` (U+02C6) as the Power operator.
  let input = if input.contains('\u{02C6}') {
    std::borrow::Cow::Owned(normalize_circumflex_operator(&input))
  } else {
    input
  };
  let trimmed = input.trim();

  // Fast path for simple literals that don't need parsing
  // Check for integer
  if let Ok(n) = trimmed.parse::<i64>() {
    // Visual hosts (Playground/Studio) still want the typeset SVG so a bare
    // literal gets the same digit grouping as a computed result
    // (`10000` → `10 000`). The CLI skips this (not visual mode).
    if is_visual_mode() {
      generate_output_svg(&syntax::Expr::Integer(n.into()));
    }
    set_fast_path_result_expr(syntax::Expr::Integer(n.into()));
    return Ok(n.to_string());
  }
  // Check for float (must contain '.' to distinguish from integer)
  if trimmed.contains('.')
    && let Ok(n) = trimmed.parse::<f64>()
  {
    // Skip the fast path when the literal would be parsed as an
    // accuracy/precision-tagged BigFloat by Wolfram:
    // - `0.000…0` with 18+ trailing zeros → accuracy form `0``N.`
    // - non-zero literal with 18+ total digits → precision form
    if let Some(dot) = trimmed.find('.') {
      let int_part = &trimmed[..dot];
      let frac_part = &trimmed[dot + 1..];
      let int_signless = int_part.trim_start_matches(['+', '-']);
      let int_zero =
        int_signless.is_empty() || int_signless.chars().all(|c| c == '0');
      let total_digits = int_signless.len() + frac_part.len();
      let zero_accuracy = n == 0.0
        && int_zero
        && frac_part.len() >= 18
        && frac_part.chars().all(|c| c == '0');
      // Use significant-digit count: leading zeros in 0.xxx don't count.
      let significant_digits = if int_zero {
        let leading_zeros = frac_part.chars().take_while(|c| *c == '0').count();
        frac_part.len().saturating_sub(leading_zeros)
      } else {
        total_digits
      };
      let nonzero_precision = n != 0.0 && significant_digits >= 18;
      if zero_accuracy || nonzero_precision {
        // Fall through to the full parser.
      } else {
        if is_visual_mode() {
          generate_output_svg(&syntax::Expr::Real(n));
        }
        set_fast_path_result_expr(syntax::Expr::Real(n));
        return Ok(real_literal_output(n));
      }
    } else {
      if is_visual_mode() {
        generate_output_svg(&syntax::Expr::Real(n));
      }
      set_fast_path_result_expr(syntax::Expr::Real(n));
      return Ok(real_literal_output(n));
    }
  }
  // Check for quoted string - return content without quotes (like wolframscript)
  if trimmed.starts_with('"') && trimmed.ends_with('"') && trimmed.len() >= 2 {
    // Make sure there are no unescaped quotes inside
    let inner = &trimmed[1..trimmed.len() - 1];
    // Skip fast path if string contains escape sequences that the parser
    // would expand (named characters, box-syntax markers, backtick escapes,
    // a linear-syntax literal space).
    if !inner.contains('"')
      && !inner.contains("\\[")
      && !inner.contains("\\(")
      && !inner.contains("\\)")
      && !inner.contains("\\!")
      && !inner.contains("\\*")
      && !inner.contains("\\`")
      && !inner.contains("\\ ")
    {
      set_fast_path_result_expr(helpers::str_expr(inner));
      return Ok(inner.to_string());
    }
  }

  // Fast path for list literals already written the way they print:
  // `{a, b, {1, 2}}`, nothing but canonical integers and plain symbols
  // that stand for themselves, separated by `, `. Anything else (other
  // spacing, implicit products, leading zeros, a symbol with a value) goes
  // through the parser.
  // In visual mode fall through to the full parser so a list of literals
  // gets a typeset SVG with digit-grouped numbers (`{10000}` → `{10 000}`);
  // the CLI keeps the fast return. Falling through is also what lets
  // `interpret_with_stdout` report a structured result here — it always
  // runs in visual mode, so this early return never fires for it and
  // needs no `set_fast_path_result_expr`.
  if trimmed.starts_with('{')
    && !is_visual_mode()
    && is_canonical_list_literal(trimmed)
  {
    return Ok(trimmed.to_string());
  }

  // Fast path for simple identifiers (variable lookup)
  if trimmed
    .chars()
    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
    && !trimmed.is_empty()
    && trimmed.chars().next().unwrap().is_ascii_alphabetic()
  {
    // This is a simple identifier
    if let Some(stored) = ENV.with(|e| e.borrow().get(trimmed).cloned()) {
      // A bare variable echo goes through the same OutputForm rounding as a
      // computed result, so `x = 3203.60 - 2711.16; x` shows `492.44` in the
      // REPL (see `to_display_precision`).
      let shown = |e: &syntax::Expr| {
        if is_repl_mode() {
          to_display_precision(e)
        } else {
          e.clone()
        }
      };
      // Each arm reports the value it echoed, so a host asking for the
      // structured result gets the variable's value rather than nothing.
      let (expr, text) = match stored {
        StoredValue::ExprVal(e) => {
          let e = shown(&e);
          (Some(e.clone()), syntax::top_level_output(&e))
        }
        // A `Raw` binding holds the value's InputForm text; the REPL has to
        // re-read it to round the numbers it contains (a string value keeps
        // its quotes there, so its digits stay untouched).
        StoredValue::Raw(val) => match syntax::string_to_expr(&val) {
          Ok(e) if is_repl_mode() => {
            let e = shown(&e);
            (Some(e.clone()), syntax::top_level_output(&e))
          }
          Ok(e) => (Some(e), val),
          Err(_) => (None, val),
        },
        StoredValue::Association(items) => {
          let items_expr: Vec<(syntax::Expr, syntax::Expr)> = items
            .iter()
            .map(|(k, v)| {
              let key_expr = syntax::string_to_expr(k)
                .unwrap_or(syntax::Expr::Identifier(k.clone()));
              (key_expr, v.clone())
            })
            .collect();
          let e = shown(&syntax::Expr::Association(items_expr));
          (Some(e.clone()), syntax::expr_to_output(&e))
        }
      };
      if let Some(e) = expr {
        set_fast_path_result_expr(e);
      }
      return Ok(text);
    }
    // Handle built-in symbols that evaluate to values
    #[cfg(not(target_arch = "wasm32"))]
    if trimmed == "Now" {
      use chrono::Local;
      let now = Local::now();
      let seconds = now
        .format("%S%.f")
        .to_string()
        .parse::<f64>()
        .unwrap_or(0.0);
      let tz_offset_hours = now.offset().local_minus_utc() as f64 / 3600.0;
      let now_part = |fmt: &str| {
        syntax::Expr::Integer(
          now.format(fmt).to_string().parse::<i128>().unwrap(),
        )
      };
      let expr = helpers::call(
        "DateObject",
        vec![
          syntax::Expr::List(
            vec![
              now_part("%Y"),
              now_part("%m"),
              now_part("%d"),
              now_part("%H"),
              now_part("%M"),
              syntax::Expr::Real(seconds),
            ]
            .into(),
          ),
          helpers::str_expr("Instant"),
          helpers::str_expr("Gregorian"),
          syntax::Expr::Real(tz_offset_hours),
        ],
      );
      set_fast_path_result_expr(expr.clone());
      return Ok(syntax::expr_to_output(&expr));
    }
    #[cfg(target_arch = "wasm32")]
    if trimmed == "Now" {
      let now = js_sys::Date::new_0();
      let seconds =
        now.get_seconds() as f64 + now.get_milliseconds() as f64 / 1000.0;
      let tz_offset_hours = -(now.get_timezone_offset() / 60.0);
      let expr = syntax::Expr::FunctionCall {
        name: "DateObject".to_string(),
        args: vec![
          syntax::Expr::List(
            vec![
              syntax::Expr::Integer(now.get_full_year() as i128),
              syntax::Expr::Integer((now.get_month() + 1) as i128),
              syntax::Expr::Integer(now.get_date() as i128),
              syntax::Expr::Integer(now.get_hours() as i128),
              syntax::Expr::Integer(now.get_minutes() as i128),
              syntax::Expr::Real(seconds),
            ]
            .into(),
          ),
          helpers::str_expr("Instant"),
          helpers::str_expr("Gregorian"),
          syntax::Expr::Real(tz_offset_hours),
        ]
        .into(),
      };
      set_fast_path_result_expr(expr.clone());
      return Ok(syntax::expr_to_output(&expr));
    }
    // Handle Today/Tomorrow/Yesterday → DateObject[{y, m, d}, Day]
    #[cfg(not(target_arch = "wasm32"))]
    if trimmed == "Today" || trimmed == "Tomorrow" || trimmed == "Yesterday" {
      use chrono::{Duration, Local};
      let now = Local::now();
      let date = match trimmed {
        "Tomorrow" => now + Duration::days(1),
        "Yesterday" => now - Duration::days(1),
        _ => now,
      };
      let expr = syntax::Expr::FunctionCall {
        name: "DateObject".to_string(),
        args: vec![
          syntax::Expr::List(
            vec![
              syntax::Expr::Integer(
                date.format("%Y").to_string().parse::<i128>().unwrap(),
              ),
              syntax::Expr::Integer(
                date.format("%m").to_string().parse::<i128>().unwrap(),
              ),
              syntax::Expr::Integer(
                date.format("%d").to_string().parse::<i128>().unwrap(),
              ),
            ]
            .into(),
          ),
          helpers::str_expr("Day"),
        ]
        .into(),
      };
      set_fast_path_result_expr(expr.clone());
      return Ok(syntax::expr_to_output(&expr));
    }
    #[cfg(target_arch = "wasm32")]
    if trimmed == "Today" || trimmed == "Tomorrow" || trimmed == "Yesterday" {
      let now = js_sys::Date::new_0();
      let offset_days: i32 = match trimmed {
        "Tomorrow" => 1,
        "Yesterday" => -1,
        _ => 0,
      };
      let ms = now.get_time() + (offset_days as f64) * 86_400_000.0;
      let d = js_sys::Date::new(&wasm_bindgen::JsValue::from_f64(ms));
      let expr = syntax::Expr::FunctionCall {
        name: "DateObject".to_string(),
        args: vec![
          syntax::Expr::List(
            vec![
              syntax::Expr::Integer(d.get_full_year() as i128),
              syntax::Expr::Integer((d.get_month() + 1) as i128),
              syntax::Expr::Integer(d.get_date() as i128),
            ]
            .into(),
          ),
          helpers::str_expr("Day"),
        ]
        .into(),
      };
      set_fast_path_result_expr(expr.clone());
      return Ok(syntax::expr_to_output(&expr));
    }
    // Handle named colors (Red → RGBColor[1, 0, 0], etc.)
    if let Some(color_expr) = evaluator::named_color_expr(trimmed) {
      set_fast_path_result_expr(color_expr.clone());
      return Ok(syntax::expr_to_output(&color_expr));
    }
    // Thick → Thickness[Large], Dashed → Dashing[{Small, Small}], …
    if let Some(style_expr) = evaluator::style_directive_expr(trimmed) {
      let text = syntax::expr_to_output(&style_expr);
      set_fast_path_result_expr(style_expr);
      return Ok(text);
    }
    // Return identifier as-is if not found
    set_fast_path_result_expr(syntax::Expr::Identifier(trimmed.to_string()));
    return Ok(trimmed.to_string());
  }

  // Fast path for simple function calls like MemberQ[{a, b}, x]
  // This handles the common case in Select predicates
  if let Some(result) = try_fast_function_call(trimmed) {
    return result;
  }

  let depth = INTERPRET_DEPTH.with(|d| {
    let mut depth = d.borrow_mut();
    let current = *depth;
    *depth += 1;
    current
  });

  // Only clear buffers at top level; a top-level interpret call is one
  // "calculation" for General::stop message suppression.
  if depth == 0 {
    clear_captured_stdout();
    clear_captured_warnings();
    reset_message_stop_counts();
  }

  // Decrement depth on scope exit
  struct DepthGuard;
  impl Drop for DepthGuard {
    fn drop(&mut self) {
      INTERPRET_DEPTH.with(|d| *d.borrow_mut() -= 1);
    }
  }
  let _guard = DepthGuard;

  // Insert semicolons at top-level newline boundaries so the PEG grammar
  // correctly separates statements like "fib[0] = 0\nfib[1] = 1" instead
  // of treating them as implicit multiplication.
  let preprocessed = insert_statement_separators(trimmed);
  // Large numeric literals skip the grammar (see `hoist_large_literals`);
  // their placeholders are resolved as the statements are converted, so
  // they are released only when this input is done.
  let hoisted = syntax::hoist_large_literals(&preprocessed);
  struct HoistGuard(Vec<String>);
  impl Drop for HoistGuard {
    fn drop(&mut self) {
      syntax::release_hoisted_literals(&self.0);
    }
  }
  let (preprocessed, _hoist_guard) = match hoisted {
    Some((src, keys)) => (src, HoistGuard(keys)),
    None => (preprocessed, HoistGuard(Vec::new())),
  };

  // Regular interpretation - use AST-based evaluation
  let pairs = parse(&preprocessed)?;
  let mut pairs = pairs.into_iter();
  let program = pairs.next().ok_or(InterpreterError::EmptyInput)?;

  if program.as_rule() != Rule::Program {
    return Err(InterpreterError::EvaluationError(format!(
      "Expected Program, got {:?}",
      program.as_rule()
    )));
  }

  // Collect all program statements upfront so we can support Goto/Label
  // across top-level semicolon-separated expressions.
  enum ProgramStmt<'a> {
    Expr(syntax::Expr),
    FunctionDefinition(Pair<'a, Rule>),
    TagSetDelayed(Pair<'a, Rule>),
    TagSet(Pair<'a, Rule>),
    TagUnset(Pair<'a, Rule>),
    TrailingSemicolon,
  }
  let mut stmts: Vec<ProgramStmt> = Vec::new();
  // Also collect the Expr ASTs separately (with indices) for Label lookup
  let mut expr_asts: Vec<syntax::Expr> = Vec::new();
  // The source line each statement was read from. The Wolfram Language
  // resolves symbol names per *input unit* — a line here — so everything on
  // one line is resolved together, before any of it evaluates. See
  // `evaluator::contexts`.
  let mut stmt_lines: Vec<usize> = Vec::new();
  // Keep in step with `is_statement_rule`; this arm needs the pest pair
  // rather than an `Expr`, so it cannot use the predicate directly.
  let mut lines = LineCounter::new(&preprocessed);
  for node in program.into_inner() {
    let line = lines.line_at(node.as_span().start());
    match node.as_rule() {
      Rule::Expression => {
        let expr = syntax::read_expr(node);
        expr_asts.push(expr.clone());
        stmts.push(ProgramStmt::Expr(expr));
      }
      Rule::FunctionDefinition => {
        stmts.push(ProgramStmt::FunctionDefinition(node));
      }
      Rule::TagSetDelayed => stmts.push(ProgramStmt::TagSetDelayed(node)),
      Rule::TagSet => stmts.push(ProgramStmt::TagSet(node)),
      Rule::TagUnset => stmts.push(ProgramStmt::TagUnset(node)),
      Rule::TrailingSemicolon => stmts.push(ProgramStmt::TrailingSemicolon),
      _ => continue, // ignore EOI, etc.
    }
    stmt_lines.push(line);
  }
  // Statements already resolved (see the per-line pass in the loop below).
  let mut resolved: Vec<bool> = vec![false; stmts.len()];
  // The contexts open when the current line started being read, which is
  // what the definitions on it resolve against.
  let mut line_read_context = evaluator::contexts::read_context();

  // The outcome of the most recently executed statement. Expression results
  // are kept as bare `Expr`s during the loop; the display pipeline (render
  // passes, SVG typesetting, text formatting) runs once after the loop on
  // whichever value actually becomes the program's output. Running it per
  // statement typeset multi-million-cell intermediates just to throw the
  // text away — `data = Import["big.csv"]; Length[data]` spent nearly all
  // of its time formatting the discarded list.
  enum StmtOutcome {
    Display(syntax::Expr),
    Text(String),
  }
  let mut last_result: Option<StmtOutcome> = None;
  let mut any_nonempty = false;
  let mut trailing_semicolon = false;
  let mut stmt_idx = 0;
  'goto_loop: loop {
    if stmt_idx >= stmts.len() {
      break;
    }
    // Only the statement whose value the program returns should leave a
    // recorded value behind (see `CURRENT_VALUE_EXPR`).
    clear_value_expr();
    // Read the whole line before evaluating any of it: the Wolfram Language
    // resolves every name in an input unit up front, so
    // `BeginPackage["P`"]; f[] := 1` written on one line files `f` in the
    // context that was open *before* the line, while the same two lines
    // written separately file it in `P``. Outside packages this is a no-op.
    if !resolved[stmt_idx] {
      line_read_context = evaluator::contexts::read_context();
      let line = stmt_lines[stmt_idx];
      for i in stmt_idx..stmts.len() {
        if stmt_lines[i] != line {
          break;
        }
        if let ProgramStmt::Expr(expr) = &stmts[i] {
          stmts[i] = ProgramStmt::Expr(evaluator::contexts::rewrite(expr));
        }
        resolved[i] = true;
      }
    }
    match &stmts[stmt_idx] {
      ProgramStmt::Expr(expr) => {
        // Evaluate using AST-based evaluation
        // At top level, uncaught Return[] just yields its argument value
        // (matching wolframscript: `Return[5]` outputs `5`, not `Return[5]`).
        // (A list of graphics is drawn at its cells' size when it is
        // displayed — see `container_layout`.)
        let expr_to_eval: &syntax::Expr = expr;
        // Track Return propagation so multi-statement programs short-
        // circuit at the first Return — wolframscript treats top-level
        // `;`-separated statements as a CompoundExpression, where Return
        // bubbles past the remaining steps.
        let mut return_short_circuit = false;
        let mut result_expr = match evaluator::evaluate_expr_to_expr(
          expr_to_eval,
        ) {
          Err(InterpreterError::ReturnFrom(val, _)) => {
            return_short_circuit = true;
            *val
          }
          Ok(ref returned) if evaluator::is_literal_return(returned) => {
            return_short_circuit = true;
            evaluator::take_return(returned.clone())
          }
          Err(InterpreterError::Abort) => {
            return Ok("$Aborted".to_string());
          }
          // A failed memory reservation already printed `nomem`; its
          // uncaught SystemException leaves no result, as wolframscript
          // does.
          Err(InterpreterError::Terminated(
            evaluator::resource_limits::OUT_OF_MEMORY,
          )) => {
            take_termination();
            evaluator::resource_limits::report_uncaught_system_exception();
            NO_RESULT.with(|n| n.set(true));
            return Ok("\0".to_string());
          }
          Err(InterpreterError::Terminated(tag)) => {
            take_termination();
            return Ok(format!("TerminatedEvaluation[{tag}]"));
          }
          Err(InterpreterError::GotoSignal(tag)) => {
            // Search for matching Label in the top-level expression list
            if let Some(label_idx) =
              evaluator::find_label_index(&expr_asts, &tag)
            {
              // Find the stmt index corresponding to this expr_ast index
              let mut expr_count = 0;
              for (si, s) in stmts.iter().enumerate() {
                if matches!(s, ProgramStmt::Expr(_)) {
                  if expr_count == label_idx {
                    stmt_idx = si + 1; // resume after the Label
                    continue 'goto_loop;
                  }
                  expr_count += 1;
                }
              }
            }
            // Like an uncaught Throw, a Goto without its Label ends the
            // whole evaluation with no result (wolframscript-verified).
            emit_message(&syntax::format_message_with_expr(
              "Goto::nolabel: Label ",
              &tag,
              " not found.",
            ));
            return Ok(String::new());
          }
          Err(InterpreterError::ThrowValue(val, tag)) => {
            // An uncaught Throw aborts evaluation at top level.
            // wolframscript emits Throw::nocatch and produces no result;
            // surface the same message instead of leaking the internal
            // error. The throw form shows its value (and tag, if any).
            let throw_args = match tag {
              Some(t) => vec![*val, *t],
              None => vec![*val],
            };
            let throw_expr = helpers::call("Throw", throw_args);
            emit_message(&format!(
              "Throw::nocatch: Uncaught {} returned to top level.",
              syntax::format_expr(&throw_expr, syntax::ExprForm::Output)
            ));
            // wolframscript produces no result (the message is the only
            // output), so return an empty string rather than a value.
            return Ok(String::new());
          }
          // A Break[] or Continue[] outside any loop abandons the
          // statement with `nofwd`, again leaving no result.
          Err(
            signal @ (InterpreterError::BreakSignal
            | InterpreterError::ContinueSignal),
          ) => {
            let head = if matches!(signal, InterpreterError::BreakSignal) {
              "Break"
            } else {
              "Continue"
            };
            let shown = crate::evaluator::core_eval::loop_signal_call()
              .map_or_else(
                || format!("{head}[]"),
                |c| crate::syntax::expr_to_string(&c),
              );
            emit_message(&format!(
              "{head}::nofwd: No enclosing For, While, Until or Do found for {shown}."
            ));
            return Ok(String::new());
          }
          other => other?,
        };
        // A termination whose `Err` was swallowed on the way up still
        // terminates the statement: the latch outlives the signal, so the
        // value that came back instead is not one wolframscript would give.
        if let Some(tag) = take_termination() {
          if tag == evaluator::resource_limits::OUT_OF_MEMORY {
            evaluator::resource_limits::report_uncaught_system_exception();
            NO_RESULT.with(|n| n.set(true));
            return Ok("\0".to_string());
          }
          return Ok(format!("TerminatedEvaluation[{tag}]"));
        }
        // Multi-statement input behaves like CompoundExpression: a
        // trailing `Sequence[…]` splices, so we keep just its last
        // element. A lone `Sequence[1, 2]` (single-statement program)
        // still prints as `12`.
        let multi_statement = stmts
          .iter()
          .filter(|s| matches!(s, ProgramStmt::Expr(_)))
          .count()
          > 1;
        if multi_statement
          && let syntax::Expr::FunctionCall {
            name: n,
            args: seq_args,
          } = &result_expr
          && n == "Sequence"
        {
          result_expr =
            seq_args.last().cloned().unwrap_or_else(helpers::null_expr);
        }
        // Keep `%` / `Out[]` history per statement (notebook semantics:
        // `2+2` then `% + 1` within one cell sees the intermediate 4). The
        // final statement's entry is overwritten with the post-render value
        // by the deferred display pipeline below.
        if output_history_enabled() {
          set_last_output(result_expr.clone());
        }
        last_result = Some(StmtOutcome::Display(result_expr));
        any_nonempty = true;
        // A Return inside a multi-statement program propagates past any
        // remaining statements — drop them and emit the Return value.
        if return_short_circuit {
          break;
        }
      }
      ProgramStmt::FunctionDefinition(node) => {
        let _read =
          evaluator::contexts::ReadContext::install(&line_read_context);
        match store_function_definition(node.clone())? {
          Some(s) => last_result = Some(StmtOutcome::Text(s)),
          None => last_result = Some(StmtOutcome::Text("\0".to_string())),
        }
        any_nonempty = true;
      }
      ProgramStmt::TagSetDelayed(node) => {
        let _read =
          evaluator::contexts::ReadContext::install(&line_read_context);
        match store_tag_set_delayed(node.clone(), false)? {
          Some(s) => last_result = Some(StmtOutcome::Text(s)),
          None => last_result = Some(StmtOutcome::Text("\0".to_string())),
        }
        any_nonempty = true;
      }
      ProgramStmt::TagSet(node) => {
        let _read =
          evaluator::contexts::ReadContext::install(&line_read_context);
        if let Some(rhs_str) = store_tag_set_delayed(node.clone(), true)? {
          last_result = Some(StmtOutcome::Text(rhs_str));
        } else {
          last_result = Some(StmtOutcome::Text("\0".to_string()));
        }
        any_nonempty = true;
      }
      ProgramStmt::TagUnset(node) => {
        let _read =
          evaluator::contexts::ReadContext::install(&line_read_context);
        last_result = Some(StmtOutcome::Text(
          execute_tag_unset(node.clone())?.unwrap_or_else(|| "\0".to_string()),
        ));
        any_nonempty = true;
      }
      ProgramStmt::TrailingSemicolon => {
        trailing_semicolon = true;
      }
    }
    stmt_idx += 1;
  }

  // Deferred display pipeline: render/format only the value that becomes
  // the program's output (see the StmtOutcome comment above). A trailing
  // semicolon suppresses display entirely, so `Import["big.csv"];` never
  // pays for formatting the discarded table.
  let last_result: Option<String> = match last_result {
    None => None,
    Some(StmtOutcome::Text(s)) => Some(s),
    Some(StmtOutcome::Display(_))
      if trailing_semicolon || (depth == 0 && DISCARD_FINAL_VALUE.get()) =>
    {
      Some("\0".to_string())
    }
    Some(StmtOutcome::Display(result_expr)) => {
      Some(format_top_level_result(result_expr, depth))
    }
  };

  // Print consolidated unimplemented-function warning to stderr (top-level only)
  // Uses get_warnings_for_display() to avoid re-printing messages already shown by emit_message.
  if depth == 0 {
    for w in get_warnings_for_display() {
      eprintln!("{w}");
    }
  }

  if any_nonempty {
    if trailing_semicolon {
      Ok("\0".to_string())
    } else {
      last_result.ok_or(InterpreterError::EmptyInput)
    }
  } else {
    Err(InterpreterError::EmptyInput)
  }
}

/// Strip a top-level `Return[val]` wrapper (left by a Block/Module/While/For
/// that caught an internal Return) down to the bare `val`, matching
/// wolframscript's REPL. The symbolic form is preserved when the Return
/// wrapper is held (e.g. inside `ToString[…, InputForm]`), which is why this
/// only applies to a top-level result.
fn unwrap_top_level_return(expr: &syntax::Expr) -> &syntax::Expr {
  match expr {
    syntax::Expr::FunctionCall { name, args }
      if name == "Return" && args.len() == 1 =>
    {
      &args[0]
    }
    other => other,
  }
}

/// Run the display pipeline on a top-level statement's evaluated value:
/// render passes (Image/Graphics/Dataset/... wrappers), SVG typesetting for
/// visual hosts, `%` history, and the final text formatting. Returns the
/// output string ("\0" for Null, i.e. suppressed display).
///
/// `depth` is the `interpret` nesting level; only the outermost call decides
/// which picture the cell shows (see `promote_result_graphics`).
fn format_top_level_result(result_expr: syntax::Expr, depth: usize) -> String {
  // Report the evaluated value as the structured result *before* the
  // display pipeline below rewrites it into rendered forms — an Image into
  // an `<img>` tag, a Grid into an SVG. A host asking for the structure
  // wants `Image[…]`, not its rendering.
  record_value_expr(unwrap_top_level_return(&result_expr));
  if depth == 0 {
    set_last_result_expr(unwrap_top_level_return(&result_expr).clone());
  }
  // A `Dynamic` under a form wrapper shows its current value in that form
  // (visual hosts only — the CLI keeps the symbolic echo).
  let result_expr = if is_visual_mode() {
    release_form_dynamics_in_layout(&result_expr)
  } else {
    result_expr
  };
  // If the result is an Image, render it as a PNG <img> tag
  let result_expr = render_image_if_needed(result_expr);
  // Render unevaluated Graphics[{...}] FunctionCalls to SVG (e.g.
  // from VoronoiMesh, or Graphics that stayed symbolic for Show merging).
  // Must run before other render passes that expect Expr::Graphics.
  let result_expr = render_graphics_fc_if_needed(result_expr);
  // Curve objects (PolarCurve, FilledPolarCurve) display as rendered
  // graphics in visual hosts (playground, studio), like in Wolfram
  // notebooks. The CLI keeps the symbolic echo to match wolframscript.
  let result_expr = if VISUAL_MODE.with(|v| *v.borrow()) {
    render_polar_curve_if_needed(result_expr)
  } else {
    result_expr
  };
  // If the result is a Sound built from Play[...] segments, synthesize a
  // playable WAV and embed it as an <audio> element (visual hosts only —
  // CLI mode keeps the Sound[...] expression, which renders as -Sound-).
  let result_expr = if VISUAL_MODE.with(|v| *v.borrow()) {
    render_sound_if_needed(result_expr)
  } else {
    result_expr
  };
  // A `Sound` nested in a layout (`Column[{…, Play[…]}]`, a `Panel`, a list,
  // …) is drawn as its sound box inside the picture; capture its audio too so
  // the visual hosts can play it, as the notebook's sound box does.
  if VISUAL_MODE.with(|v| *v.borrow()) && get_captured_sound().is_none() {
    capture_nested_sound(&result_expr);
  }
  // If the result is an Audio object (file-backed or from sample data),
  // capture it as playable audio so the visual hosts render a graphical
  // audio player (CLI mode keeps the symbolic Audio[...] expression).
  let result_expr = if VISUAL_MODE.with(|v| *v.borrow()) {
    render_audio_if_needed(result_expr)
  } else {
    result_expr
  };
  // Render ComputationalMusic objects (MusicNote, MusicChord, …) as
  // musical-staff SVGs (visual mode only — CLI keeps them symbolic).
  let result_expr = if VISUAL_MODE.with(|v| *v.borrow()) {
    render_music_if_needed(result_expr)
  } else {
    result_expr
  };
  // Render Molecule results as a 2-D structure diagram (visual mode
  // only — the CLI keeps the symbolic Molecule[…] echo to match
  // wolframscript).
  let result_expr = if VISUAL_MODE.with(|v| *v.borrow()) {
    render_molecule_if_needed(result_expr)
  } else {
    result_expr
  };
  // Render DateObject results (e.g. from RandomDate, Now) as the
  // framed date panel Wolfram notebooks show (visual mode only —
  // CLI keeps the symbolic form to match wolframscript).
  let result_expr = if VISUAL_MODE.with(|v| *v.borrow()) {
    render_date_object_if_needed(result_expr)
  } else {
    result_expr
  };
  // `Style[…, DefaultOptions -> {Graphics -> …}]` hands its defaults to the
  // graphics it wraps before the layout passes below draw them.
  let result_expr = if VISUAL_MODE.with(|v| *v.borrow()) {
    functions::graphics::resolve_style_default_graphics_options(&result_expr)
  } else {
    result_expr
  };
  // If the result is a Grid expression, render it as SVG (visual mode
  // only — CLI mode keeps Grid[...] symbolic to match wolframscript).
  let result_expr = if VISUAL_MODE.with(|v| *v.borrow()) {
    // `StyleForm` is displayed exactly as `Style`. A result that is not
    // drawn keeps its own spelling, since it is then printed as text.
    match functions::graphics::style_forms_as_style(&result_expr) {
      Some(styled) => {
        let rendered = render_grid_if_needed(styled);
        if contains_graphics_placeholder(&rendered) {
          rendered
        } else {
          result_expr
        }
      }
      None => render_grid_if_needed(result_expr),
    }
  } else {
    result_expr
  };
  // If the result is a Dataset expression, render it as an SVG table
  let result_expr = render_dataset_if_needed(result_expr);
  // If the result is a Tabular expression, render it as an SVG table
  let result_expr = render_tabular_if_needed(result_expr);
  // In visual mode, render TableForm[list], MatrixForm[list], and Column[list] as SVGs
  let result_expr = if VISUAL_MODE.with(|v| *v.borrow()) {
    render_visual_display_pipeline(&result_expr)
  } else {
    result_expr
  };
  // If the result is a list of Graphics objects, combine their SVGs
  // (visual contexts only — plain `interpret` keeps the list shape so
  // tests like Length[Table[Graphics[...], ...]] stay accurate).
  let result_expr = if VISUAL_MODE.with(|v| *v.borrow()) {
    render_graphics_list_if_needed(result_expr)
  } else {
    result_expr
  };
  let result_expr = unwrap_top_level_return(&result_expr).clone();
  // The picture a cell shows is the one its value *is*, not the last one
  // drawn on the way there.
  if depth == 0 {
    promote_result_graphics(&result_expr);
  }
  // Generate SVG rendering of the result for playground display
  generate_output_svg(&result_expr);
  // Stash the top-level Expr so `%` / `Out[]` in a subsequent
  // evaluation resolves to this cell's result. We only do this when
  // output history is enabled — visual mode (e.g. woxi-studio) or the
  // terminal REPL (`woxi repl`). Plain command-line semantics (a fresh
  // process per evaluation, where `%` collapses to `Out[0]`) are
  // preserved — matching wolframscript.
  if output_history_enabled() {
    set_last_output(result_expr.clone());
  }
  // The terminal REPL prints OutputForm digits (a machine real at 6
  // significant figures, an arbitrary-precision real without its backtick
  // marker), matching wolframscript's REPL. `%` / `Out[]` were stashed above
  // from the unrounded expression, so only the printed text changes.
  let shown_expr = if is_repl_mode() {
    std::borrow::Cow::Owned(to_display_precision(&result_expr))
  } else {
    std::borrow::Cow::Borrowed(&result_expr)
  };
  // In visual mode (playground), unwrap StandardForm/InputForm wrappers
  // so they display like in a Wolfram notebook.
  // CLI mode preserves wrappers to match wolframscript behavior.
  let is_visual = VISUAL_MODE.with(|v| *v.borrow());
  // A notebook shows a number format as its formatted digits, also when it
  // sits inside a list or a `Text`/`Pane`.
  let shown_expr = if is_visual {
    std::borrow::Cow::Owned(resolve_number_forms(shown_expr.as_ref()))
  } else {
    shown_expr
  };
  let output_text = if is_visual {
    match shown_expr.as_ref() {
      syntax::Expr::FunctionCall { name, args }
        if name == "StandardForm" && args.len() == 1 =>
      {
        syntax::expr_to_output(&args[0])
      }
      syntax::Expr::FunctionCall { name, args }
        if name == "InputForm" && args.len() == 1 =>
      {
        syntax::expr_to_input_form(&args[0])
      }
      syntax::Expr::FunctionCall { name, args }
        if name == "Quantity" && args.len() == 2 =>
      {
        syntax::quantity_to_visual_string(&args[0], &args[1])
      }
      _ => syntax::top_level_output(&shown_expr),
    }
  } else {
    syntax::top_level_output(&shown_expr)
  };
  // Convert to output string (strips quotes from strings for display).
  // Use "\0" sentinel for the Null symbol so consumers can suppress it
  // without confusing it with the string "Null".
  if matches!(&result_expr, syntax::Expr::Identifier(s) if s == "Null") {
    "\0".to_string()
  } else {
    output_text
  }
}

/// Replace every `NumberForm`/`PaddedForm`/`AccountingForm` nested in `expr`
/// by its formatted number, leaving whatever cannot be formatted untouched.
fn resolve_number_forms(expr: &syntax::Expr) -> syntax::Expr {
  match expr {
    syntax::Expr::FunctionCall { name, args } => {
      if matches!(
        name.as_str(),
        "NumberForm" | "PaddedForm" | "AccountingForm"
      ) && !args.is_empty()
        && let Some(text) =
          functions::string_ast::number_form_family_to_string(name, args)
        && !text.contains('\n')
      {
        return syntax::Expr::Identifier(text);
      }
      syntax::Expr::FunctionCall {
        name: name.clone(),
        args: args.iter().map(resolve_number_forms).collect(),
      }
    }
    syntax::Expr::List(items) => {
      syntax::Expr::List(items.iter().map(resolve_number_forms).collect())
    }
    _ => expr.clone(),
  }
}

/// Whether `expr` is a `Pane`/`Framed`/`Text` display wrapper (optionally
/// under `Style`) — content the SVG exporter typesets on its own, so a
/// `Labeled` around it can be composed as a picture like one around a table.
fn is_display_wrapper(expr: &syntax::Expr) -> bool {
  match expr {
    syntax::Expr::FunctionCall { name, args } => match name.as_str() {
      "Pane" | "Panel" | "Framed" | "Text" => !args.is_empty(),
      "Style" => args.first().is_some_and(is_display_wrapper),
      _ => false,
    },
    _ => false,
  }
}

/// `Style[Labeled[…], dirs…]`, `TraditionalForm[Labeled[…]]` and
/// `Text[Labeled[…]]` (in any nesting) style the whole captioned picture:
/// the directives, the form and the text face reach the text inside the
/// content and every label. Rewrites such a
/// wrapper into the `Labeled` with the wrapper moved onto that text, which
/// the `Labeled` composition can draw; `None` for anything else.
fn distribute_wrapper_into_labeled(
  expr: &syntax::Expr,
) -> Option<syntax::Expr> {
  let syntax::Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  let inner = args.first()?;
  let labeled = match inner {
    syntax::Expr::FunctionCall { name: n, args: a }
      if n == "Labeled" && a.len() >= 2 =>
    {
      inner.clone()
    }
    _ => distribute_wrapper_into_labeled(inner)?,
  };
  let syntax::Expr::FunctionCall {
    args: labeled_args, ..
  } = &labeled
  else {
    return None;
  };
  let wrap: Box<dyn Fn(&syntax::Expr) -> syntax::Expr> = match name.as_str() {
    // `Text[Labeled[…]]` sets the content and every caption in the text
    // face.
    "Text" if args.len() == 1 => Box::new(|e: &syntax::Expr| match e {
      syntax::Expr::FunctionCall { name, args }
        if name == "Text" && args.len() == 1 =>
      {
        e.clone()
      }
      _ => helpers::call1("Text", e.clone()),
    }),
    "TraditionalForm" if args.len() == 1 => {
      Box::new(|e: &syntax::Expr| push_form_to_text(e, "TraditionalForm"))
    }
    "Style" if args.len() >= 2 => {
      let directives = args[1..].to_vec();
      Box::new(move |e: &syntax::Expr| push_style_to_text(e, &directives))
    }
    _ => return None,
  };
  let mut new_args = labeled_args.to_vec();
  new_args[0] = wrap(&labeled_args[0]);
  new_args[1] = match &labeled_args[1] {
    syntax::Expr::List(labels) => {
      syntax::Expr::List(labels.iter().map(&wrap).collect())
    }
    label => wrap(label),
  };
  Some(syntax::Expr::FunctionCall {
    name: "Labeled".to_string(),
    args: new_args.into(),
  })
}

/// `expr` with `Style[…, directives…]` moved inside the `Pane`, `Framed`,
/// `Panel`, `Text` and `Item` boxes around its text, so the boxes keep
/// their own size and frame while the text takes the style.
fn push_style_to_text(
  expr: &syntax::Expr,
  directives: &[syntax::Expr],
) -> syntax::Expr {
  match expr {
    syntax::Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "Pane" | "Framed" | "Panel" | "Text" | "Item"
      ) && !args.is_empty() =>
    {
      let mut new_args = args.to_vec();
      new_args[0] = push_style_to_text(&args[0], directives);
      syntax::Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      }
    }
    _ => {
      let mut style_args = vec![expr.clone()];
      style_args.extend(directives.iter().cloned());
      syntax::Expr::FunctionCall {
        name: "Style".to_string(),
        args: style_args.into(),
      }
    }
  }
}

/// `expr` with the display form `form` (`TraditionalForm`) applied to each
/// piece of math inside its layout boxes (`Pane`, `Framed`, `Text`, `Row`,
/// `Column`, `Style`, …). Strings show the same in every form and pieces
/// already in a form keep it.
fn push_form_to_text(expr: &syntax::Expr, form: &str) -> syntax::Expr {
  match expr {
    syntax::Expr::String(_) => expr.clone(),
    syntax::Expr::FunctionCall { name, .. }
      if matches!(
        name.as_str(),
        "TraditionalForm" | "StandardForm" | "InputForm" | "OutputForm"
      ) =>
    {
      expr.clone()
    }
    syntax::Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "Pane" | "Framed" | "Panel" | "Text" | "Item" | "Style" | "Labeled"
      ) && !args.is_empty() =>
    {
      let mut new_args = args.to_vec();
      new_args[0] = push_form_to_text(&args[0], form);
      if name == "Labeled" && new_args.len() >= 2 {
        new_args[1] = push_form_to_text(&args[1], form);
      }
      syntax::Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      }
    }
    syntax::Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Row" | "Column")
        && matches!(args.first(), Some(syntax::Expr::List(_))) =>
    {
      let mut new_args = args.to_vec();
      if let syntax::Expr::List(items) = &args[0] {
        new_args[0] = syntax::Expr::List(
          items.iter().map(|i| push_form_to_text(i, form)).collect(),
        );
      }
      syntax::Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      }
    }
    _ => syntax::Expr::FunctionCall {
      name: form.to_string(),
      args: vec![expr.clone()].into(),
    },
  }
}

/// Whether `expr` is an image, possibly under `Pane`/`Panel` wrappers.
fn wraps_a_raster_image(expr: &syntax::Expr) -> bool {
  match expr {
    syntax::Expr::Image { .. } => true,
    syntax::Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Pane" | "Panel") =>
    {
      args.first().is_some_and(wraps_a_raster_image)
    }
    _ => false,
  }
}

/// If `expr` is a Grid[…] or TextGrid[…] call (possibly nested in a list),
/// render it as SVG and return `-Graphics-`. Grid/TextGrid stay symbolic
/// during evaluation so that part-assignment works; rendering only happens
/// at the output stage.  Also unwraps TraditionalForm[Grid[…]] wrappers.
/// Whether `expr` is `TraditionalForm[formula]`, possibly inside `Style`
/// wrappers (`Style[TraditionalForm[a == b], 16, Bold]`).
fn styled_traditional_form(expr: &syntax::Expr) -> bool {
  let mut current = expr;
  while let syntax::Expr::FunctionCall { name, args } = current
    && name == "Style"
    && let Some(first) = args.first()
  {
    current = first;
  }
  matches!(
    current,
    syntax::Expr::FunctionCall { name, args }
      if name == "TraditionalForm" && args.len() == 1
  )
}

/// `Pane[content, opts…, BaseStyle -> directives]` (also under `Text`)
/// rewritten as `Pane[Style[content, directives…], opts…]`, along with the
/// directives: what the pane shows is set in its base style. The style goes
/// inside a `Text` around the content (`Pane[Text[Style[…]], …]`), so the
/// text face it asks for still marks the content. `None` for anything else.
fn pane_base_style_pushed(
  expr: &syntax::Expr,
) -> Option<(syntax::Expr, Vec<syntax::Expr>)> {
  let (pane, in_text) = match expr {
    syntax::Expr::FunctionCall { name, args }
      if name == "Text" && args.len() == 1 =>
    {
      (&args[0], true)
    }
    pane => (pane, false),
  };
  let syntax::Expr::FunctionCall { name, args } = pane else {
    return None;
  };
  if name != "Pane" || args.is_empty() {
    return None;
  }
  let (directives, rest) = functions::graphics::split_base_style(&args[1..])?;
  let (content, text_inside) = match &args[0] {
    syntax::Expr::FunctionCall { name, args: inner }
      if name == "Text" && inner.len() == 1 =>
    {
      (&inner[0], true)
    }
    content => (content, false),
  };
  let call = |name: &str, args: Vec<syntax::Expr>| syntax::Expr::FunctionCall {
    name: name.to_string(),
    args: args.into(),
  };
  let mut shown = if directives.is_empty() {
    content.clone()
  } else {
    let mut styled = vec![content.clone()];
    styled.extend(directives.iter().cloned());
    call("Style", styled)
  };
  if in_text || text_inside {
    shown = call("Text", vec![shown]);
  }
  let mut pane_args = vec![shown];
  pane_args.extend(rest);
  Some((call("Pane", pane_args), directives))
}

/// A table drawn out of a `Pane[content, {w, h}]` (also under `Text`)
/// still takes up the pane's whole `w`×`h` box, placed in it by the pane's
/// `Alignment`, as in a notebook: the table alone would shrink the area a
/// Manipulate reserved for it and drop the centering. Anything else is
/// returned as drawn.
fn keep_fixed_pane_box(
  source: &syntax::Expr,
  rendered: syntax::Expr,
) -> syntax::Expr {
  let Some((w, h, align, shrink)) = pane_fixed_size(source) else {
    // `Pane[table, w]`: a width alone also wraps the text of the widest
    // column of a table wider than the pane.
    if let Some(w) = pane_width_alone(source)
      && let syntax::Expr::Graphics { svg, .. } = &rendered
      && let overflow = functions::graphics::parse_svg_wh(svg).0 - w
      && overflow > 0.5
      && let Some(narrower) =
        functions::graphics::grid_wrapped_to_pane_width(source, w, overflow)
    {
      remove_captured_graphics(svg);
      return render_grid_if_needed(narrower);
    }
    return rendered;
  };
  let auto_sized = functions::graphics::pane_picture_is_auto_sized(&rendered);
  let syntax::Expr::Graphics { svg, .. } = &rendered else {
    return rendered;
  };
  // A table wider than its pane wraps the text of its widest column, as
  // far as that text gives way, rather than being cut off at the right.
  let overflow = functions::graphics::parse_svg_wh(svg).0 - w;
  if overflow > 0.5
    && shrink == functions::graphics::PaneOverflow::Clip
    && let Some(narrower) =
      functions::graphics::grid_wrapped_to_pane_width(source, w, overflow)
  {
    remove_captured_graphics(svg);
    return render_grid_if_needed(narrower);
  }
  // The boxed picture replaces the bare table the cell would show.
  remove_captured_graphics(svg);
  graphics_result(functions::graphics::clip_svg_to_pane_box(
    svg, w, h, align, auto_sized, shrink,
  ))
}

/// `rendered` with the frames of the `Framed[content, options…]` boxes
/// around it drawn again, innermost first (`frames` lists their options
/// from the outside in). The passes that look through `Pane`/`Panel`/
/// `Framed` wrappers to the table or captioned picture inside draw that
/// content alone; a `Framed` among the wrappers still shows its border in a
/// notebook.
fn keep_frame_boxes(
  frames: &[Vec<syntax::Expr>],
  rendered: syntax::Expr,
) -> syntax::Expr {
  let mut result = rendered;
  for options in frames.iter().rev() {
    let syntax::Expr::Graphics { svg, .. } = &result else {
      return result;
    };
    let mut framed_args = vec![result.clone()];
    framed_args.extend(options.iter().cloned());
    let Some(framed) = functions::graphics::framed_to_svg(&framed_args) else {
      return result;
    };
    // The framed picture replaces the bare one the cell would show.
    remove_captured_graphics(svg);
    result = graphics_result(framed);
  }
  result
}

/// `rendered` inside the gray box of the `Panel[content, rest…]` around it
/// (`rest` holds the panel's labels and options). The pass that looks
/// through a `Panel` to the `Text` table inside draws the table alone; in a
/// notebook the panel still shows its box.
fn keep_panel_box(
  rest: &[syntax::Expr],
  rendered: syntax::Expr,
) -> syntax::Expr {
  let syntax::Expr::Graphics { svg, .. } = &rendered else {
    return rendered;
  };
  let mut panel_args = vec![rendered.clone()];
  panel_args.extend(rest.iter().cloned());
  let Some(panel) = functions::graphics::panel_to_svg(&panel_args) else {
    return rendered;
  };
  // The boxed picture replaces the bare one the cell would show.
  remove_captured_graphics(svg);
  graphics_result(panel)
}

/// Whether `expr` is a `Column[…]` or a `Grid[…]`, or a `Row[…]` that sets
/// such layouts or pictures side by side (`Row[{Grid[…], Graphics[…]}]`),
/// possibly under `Style[…, directives]` wrappers. A `Row` of plain text
/// is no layout: it stays the line of text it is.
fn is_text_layout(expr: &syntax::Expr) -> bool {
  let mut current = expr;
  // A `Pane` only sizes the layout it holds (`Text@Pane[Style[Column[…],
  // 16], ImageSize -> …]`), so it is looked through like a `Style`.
  while let syntax::Expr::FunctionCall { name, args } = current
    && ((name == "Style" && args.len() >= 2)
      || (name == "Pane" && !args.is_empty()))
  {
    current = &args[0];
  }
  match current {
    syntax::Expr::FunctionCall { name, .. }
      if name == "Column" || name == "Grid" =>
    {
      true
    }
    syntax::Expr::FunctionCall { name, args } if name == "Row" => {
      holds_layout_graphic(current)
        || matches!(args.first(), Some(syntax::Expr::List(items))
          if items.iter().any(is_text_layout))
    }
    _ => false,
  }
}

fn render_grid_if_needed(expr: syntax::Expr) -> syntax::Expr {
  // A `Pane` with a `BaseStyle` around text (`Pane[Text[table], …]`, or
  // `Text[Pane[table, …]]`) sets that text in the style's directives, as
  // `render_visual_display_pipeline` does for a pane of any content.
  if let Some((restyled, directives)) = pane_base_style_pushed(&expr)
    && is_shown_as_text(&restyled)
    && let syntax::Expr::Graphics { svg, .. } = &render_grid_if_needed(restyled)
  {
    remove_captured_graphics(svg);
    return graphics_result(functions::graphics::with_grid_background(
      svg.clone(),
      &directives,
    ));
  }
  match &expr {
    // `Text[Grid[…]]`/`Text[TextGrid[…]]` — the Demonstrations idiom for a
    // Manipulate body that should render as a plain (non-`Graphics`-framed)
    // table, e.g. `Manipulate[Text@Grid[{…}], …]`. `Text[…]` otherwise
    // passes through unrendered (a bare `Text["…"]` outside `Graphics[…]`
    // has no picture to draw), so only replace it when the wrapped content
    // actually resolves to one.
    syntax::Expr::FunctionCall { name, args }
      if name == "Text" && args.len() == 1 =>
    {
      // `Text[Labeled[table, caption]]`: the caption is text too, so it is
      // set in the text face along with the table it labels rather than in
      // the monospace face of a bare layout.
      if let Some(labeled) = distribute_wrapper_into_labeled(&expr)
        && let graphics @ syntax::Expr::Graphics { .. } =
          render_grid_if_needed(labeled)
      {
        return graphics;
      }
      // `Text[Pane[Grid[…], size]]`: the pane only sizes the table, so it
      // is drawn as the table it wraps.
      let mut content = args[0].clone();
      // The options of each `Framed` looked through, from the outside in:
      // its border is drawn around the table again below.
      let mut frames: Vec<Vec<syntax::Expr>> = Vec::new();
      while let syntax::Expr::FunctionCall {
        name: wrapper,
        args: wrapped,
      } = &content
        && matches!(wrapper.as_str(), "Pane" | "Panel" | "Framed")
        && let Some(inner) = wrapped.first()
        && matches!(
          inner,
          syntax::Expr::FunctionCall { name: n, .. }
            if matches!(n.as_str(), "Grid" | "TextGrid" | "Pane" | "Panel" | "Framed")
        )
      {
        if wrapper == "Framed" {
          frames.push(wrapped[1..].to_vec());
        }
        content = inner.clone();
      }
      // A paragraph of words joined from styled boxes (`Style[word, color,
      // size]` through `ToString[…, StandardForm]`) is drawn with each word
      // at its own size and color.
      let mut text = &content;
      while let syntax::Expr::FunctionCall { name: n, args: a } = text
        && n == "Style"
        && let Some(first) = a.first()
      {
        text = first;
      }
      if let syntax::Expr::String(s) = text
        && let Some(svg) = functions::graphics::styled_inline_text_svg(s, 600.0)
      {
        return graphics_result(svg);
      }
      // `Text[Style[TraditionalForm[formula], size, weight]]`: a typeset
      // formula shown as display text (a Manipulate body that states an
      // identity) is drawn as the formula, in the style's font.
      if styled_traditional_form(&content) {
        return graphics_result(
          evaluator::dispatch::io_functions::expr_to_svg(&expr),
        );
      }
      // Math inside text is set one script level down, so its fractions
      // are drawn at the reduced size of a nested one.
      match functions::graphics::with_inline_text_math(|| {
        functions::graphics::with_text_display_grids(|| {
          // A `Column` or `Grid` layout, styled or not
          // (`Text@Style[Column[{Grid[…], Row[{…}]}], 17]`,
          // `Text[Column[{Grid[…], Grid[…]}]]`,
          // `Text[Grid[{{Column[{label, picture}], …}}]]`) is drawn in the
          // proportional text face, so the text of its items (numbers and
          // subscripted symbols included, and the labels of the layouts in
          // its cells) is not left in the monospace face of a bare
          // `Column`'s `Row`s and grid cells.
          if is_text_layout(&content) {
            let in_face = render_visual_display_pipeline(
              &functions::graphics::in_text_face(&content),
            );
            if matches!(in_face, syntax::Expr::Graphics { .. }) {
              return in_face;
            }
          }
          render_grid_if_needed(content)
        })
      }) {
        graphics @ syntax::Expr::Graphics { .. } => {
          let framed = keep_frame_boxes(&frames, graphics);
          keep_fixed_pane_box(&expr, framed)
        }
        _ => expr,
      }
    }
    // `Deploy[Grid[…]]` — `Deploy` only freezes the interface, so the table
    // inside is drawn as if it stood alone.
    syntax::Expr::FunctionCall { name, args }
      if name == "Deploy" && args.len() == 1 =>
    {
      match render_grid_if_needed(args[0].clone()) {
        graphics @ syntax::Expr::Graphics { .. } => graphics,
        _ => expr,
      }
    }
    // `Panel[Pane[image]]` — the Demonstrations idiom for showing a
    // computed raster. The panel only frames the picture it wraps, so it is
    // drawn as that picture (a pane around an image already is).
    syntax::Expr::FunctionCall { name, args }
      if name == "Panel"
        && args.len() == 1
        && wraps_a_raster_image(&args[0]) =>
    {
      let mut content = &args[0];
      while let syntax::Expr::FunctionCall { name, args } = content
        && matches!(name.as_str(), "Pane" | "Panel")
        && let Some(inner) = args.first()
      {
        content = inner;
      }
      content.clone()
    } // `Pane[Text[Grid[…]], size]` (also `Panel`/`Framed`): the pane
    // sizes the table `Text` marks for drawing. A pane around a bare
    // `Grid` of plain text stays textual, so only look through to `Text`.
    syntax::Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Pane" | "Panel" | "Framed")
        && matches!(
          args.first(),
          Some(syntax::Expr::FunctionCall { name: inner, .. }) if inner == "Text"
        ) =>
    {
      // A pane around a typeset formula keeps its size and alignment: the
      // formula sits where the pane places it in the box it declares.
      if let syntax::Expr::FunctionCall {
        args: text_args, ..
      } = &args[0]
        && text_args.len() == 1
        && styled_traditional_form(&text_args[0])
      {
        return graphics_result(
          evaluator::dispatch::io_functions::expr_to_svg(&expr),
        );
      }
      // A plot in the text layout sized `ImageSize -> Scaled[s]` takes
      // that fraction of the pane's box.
      let content = pane_fixed_size(&expr)
        .and_then(|(w, h, _, _)| {
          functions::graphics::size_nested_scaled_plots(&args[0], w, h)
        })
        .unwrap_or_else(|| args[0].clone());
      match render_grid_if_needed(content) {
        // The table is drawn inside the frame or the gray box around it.
        graphics @ syntax::Expr::Graphics { .. } if name == "Framed" => {
          keep_frame_boxes(&[args[1..].to_vec()], graphics)
        }
        graphics @ syntax::Expr::Graphics { .. } if name == "Panel" => {
          keep_panel_box(&args[1..], graphics)
        }
        graphics @ syntax::Expr::Graphics { .. } => {
          keep_fixed_pane_box(&expr, graphics)
        }
        _ => expr,
      }
    }
    // `TextGrid[…]` is effectively `Text[Grid[…]]`.
    syntax::Expr::FunctionCall { name, args }
      if name == "TextGrid" && !args.is_empty() =>
    {
      match render_grid_if_needed(syntax::Expr::FunctionCall {
        name: "Text".to_string(),
        args: vec![syntax::Expr::FunctionCall {
          name: "Grid".to_string(),
          args: args.clone(),
        }]
        .into(),
      }) {
        graphics @ syntax::Expr::Graphics { .. } => graphics,
        _ => expr,
      }
    }
    syntax::Expr::FunctionCall { name, args }
      if name == "Grid" && !args.is_empty() =>
    {
      match functions::graphics::grid_ast(args) {
        Ok(result) => result,
        Err(_) => expr,
      }
    }
    // TraditionalForm[Grid[...]] or TraditionalForm[TextGrid[...]] — render
    // the grid with each of its cells typeset in TraditionalForm (`f(x)`,
    // `f′(x)`), as the front end shows it.
    syntax::Expr::FunctionCall { name, args }
      if name == "TraditionalForm"
        && args.len() == 1
        && matches!(
          &args[0],
          syntax::Expr::FunctionCall { name: inner, args: inner_args }
          if (inner == "Grid" || inner == "TextGrid") && !inner_args.is_empty()
        ) =>
    {
      match functions::graphics::traditional_form_grid_ast(&args[0]) {
        Ok(result) => result,
        Err(_) => expr,
      }
    }
    // Style[Grid[...], directives...] — propagate style into grid
    syntax::Expr::FunctionCall { name, args }
      if name == "Style"
        && args.len() >= 2
        && matches!(
          &args[0],
          syntax::Expr::FunctionCall { name: inner, args: inner_args }
          if (inner == "Grid" || inner == "TextGrid") && !inner_args.is_empty()
        ) =>
    {
      if let syntax::Expr::FunctionCall {
        args: grid_args, ..
      } = &args[0]
      {
        let style = functions::graphics::parse_grid_style(&args[1..]);
        match functions::graphics::grid_ast_styled(grid_args, &style) {
          Ok(result) => result,
          Err(_) => expr,
        }
      } else {
        expr
      }
    }
    // `Labeled[content, label, position?, opts?]` — and its multi-caption
    // form `Labeled[content, {label…}, {position…}, opts?]`, which places
    // one caption per side of the content — where `content` renders as a
    // table through this same function (a plain `Grid`, or another
    // wrapper handled below). This is the shape a Demonstration uses to
    // caption a data table rather than a `Graphics` picture (which the
    // separate `Labeled`-composition pipeline in `expr_to_svg` already
    // handles for an actual graphic). Each label is itself rendered
    // through the one-cell `Grid` pipeline so its font matches the table
    // it labels; `RotateLabel -> True` turns a `Left`/`Right` caption.
    // `Style[TraditionalForm[Labeled[…]], 20]`: the style and the form
    // apply to the text of the captioned picture.
    syntax::Expr::FunctionCall { name, .. }
      if matches!(name.as_str(), "Style" | "TraditionalForm")
        && let Some(labeled) = distribute_wrapper_into_labeled(&expr) =>
    {
      match render_grid_if_needed(labeled) {
        graphics @ syntax::Expr::Graphics { .. } => graphics,
        _ => expr,
      }
    }
    // `TraditionalForm[Pane[Text[Style[formula, 18]], size]]` (any
    // `Pane`/`Panel`/`Framed`/`Text` layout): the form reaches the formula
    // inside the boxes, which then keep their own size and alignment just as
    // when the form is written around the formula itself.
    syntax::Expr::FunctionCall { name, args }
      if name == "TraditionalForm"
        && args.len() == 1
        && is_display_wrapper(&args[0]) =>
    {
      match render_grid_if_needed(push_form_to_text(
        &args[0],
        "TraditionalForm",
      )) {
        graphics @ syntax::Expr::Graphics { .. } => graphics,
        _ => expr,
      }
    }
    // `LabelStyle -> spec` styles the labels: push it onto each one.
    syntax::Expr::FunctionCall { name, args }
      if name == "Labeled"
        && let Some(styled) =
          functions::graphics::labeled_label_style_pushed(args) =>
    {
      match render_grid_if_needed(styled) {
        graphics @ syntax::Expr::Graphics { .. } => graphics,
        _ => expr,
      }
    }
    syntax::Expr::FunctionCall { name, args }
      if name == "Labeled" && args.len() >= 2 =>
    {
      let rendered_content = render_grid_if_needed(args[0].clone());
      let content_svg = match &rendered_content {
        syntax::Expr::Graphics { svg, .. } => svg.clone(),
        // A control Woxi Studio lifted into its panel leaves an empty
        // string behind; its caption still labels the (blank) spot.
        syntax::Expr::String(s) if s.is_empty() => String::new(),
        other if is_display_wrapper(other) => {
          evaluator::dispatch::io_functions::expr_to_svg(other)
        }
        _ => return expr,
      };
      let bottom_position = syntax::Expr::Identifier("Bottom".to_string());
      let placements: Vec<(syntax::Expr, &syntax::Expr)> =
        match (&args[1], args.get(2)) {
          (syntax::Expr::List(labels), Some(syntax::Expr::List(positions)))
            if labels.len() == positions.len() =>
          {
            labels.iter().cloned().zip(positions.iter()).collect()
          }
          _ => {
            vec![(args[1].clone(), args.get(2).unwrap_or(&bottom_position))]
          }
        };
      let mut sides: [Vec<(String, f64)>; 4] = Default::default();
      for (label, position) in &placements {
        let label_grid = syntax::Expr::FunctionCall {
          name: "Grid".to_string(),
          args: vec![syntax::Expr::List(
            vec![syntax::Expr::List(vec![label.clone()].into())].into(),
          )]
          .into(),
        };
        let rendered_label = render_grid_if_needed(label_grid);
        let label_svg = match &rendered_label {
          syntax::Expr::Graphics { svg, .. } => svg,
          _ if is_display_wrapper(label) => {
            &evaluator::dispatch::io_functions::expr_to_svg(label)
          }
          _ => return expr,
        };
        let (side, align) = functions::graphics::labeled_position(position);
        sides[side].push((label_svg.clone(), align));
      }
      // `RotateLabel -> True` turns the left and right captions.
      let rotate = args[2..].iter().any(|opt| {
        matches!(opt, syntax::Expr::Rule { pattern, replacement }
          if matches!(pattern.as_ref(), syntax::Expr::Identifier(n) if n == "RotateLabel")
            && matches!(replacement.as_ref(), syntax::Expr::Identifier(v) if v == "True"))
      });
      match functions::graphics::labeled_sides_svg(&content_svg, &sides, rotate)
      {
        Some(svg) => graphics_result(svg),
        None => expr,
      }
    }
    // `Panel[content, Text[label]]` — the Demonstrations idiom for a
    // captioned result block (a `Grid` of readouts or a `GraphicsGrid` of
    // pictures under a heading). Shown as the content in the panel's gray
    // box with its label above it. The `Text` label is what marks the panel
    // as a picture; a bare string label leaves a plain table as selectable
    // text.
    syntax::Expr::FunctionCall { name, args }
      if name == "Panel"
        && args.len() == 2
        && matches!(
          &args[1],
          syntax::Expr::FunctionCall { name: label, .. } if label == "Text"
        ) =>
    {
      let content = match &args[0] {
        graphics @ syntax::Expr::Graphics { .. } => graphics.clone(),
        other => render_grid_if_needed(other.clone()),
      };
      if matches!(content, syntax::Expr::Graphics { .. }) {
        return keep_panel_box(&args[1..], content);
      }
      // Content only the `Labeled` composition draws is shown with its
      // label above it.
      let labeled = syntax::Expr::FunctionCall {
        name: "Labeled".to_string(),
        args: vec![
          args[0].clone(),
          args[1].clone(),
          syntax::Expr::Identifier("Top".to_string()),
        ]
        .into(),
      };
      match render_grid_if_needed(labeled) {
        graphics @ syntax::Expr::Graphics { .. } => graphics,
        _ => expr,
      }
    }
    // `Pane`/`Panel`/`Framed` wrapping the multi-table compositions this
    // function builds above (`Labeled`, or the `Times`-as-`Row` idiom
    // below) — pass through to what they wrap, the way a notebook shows
    // it. Deliberately narrower than "any content this function can
    // render": a `Pane`/`Panel`/`Framed` directly around a *plain* table
    // (`Pane[Grid[{{1, 2}, {3, 4}}]]`, no `Labeled`/`Times` in between) is
    // left to the text renderer — composing it as a picture would be a
    // regression (`a_pane_without_pictures_is_not_composed` in
    // svg_rendering.rs), since a plain data table is more useful as
    // selectable text than as a picture.
    syntax::Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Pane" | "Panel" | "Framed")
        && !args.is_empty()
        && matches!(
          &args[0],
          syntax::Expr::FunctionCall { name: inner, .. }
          if inner == "Labeled" || inner == "Times"
        ) =>
    {
      // A `Pane[…, {w, h}]` of fixed size still reserves its whole box,
      // with the composition placed in it by the pane's `Alignment`.
      match render_grid_if_needed(args[0].clone()) {
        graphics @ syntax::Expr::Graphics { .. } if name == "Framed" => {
          keep_frame_boxes(&[args[1..].to_vec()], graphics)
        }
        graphics @ syntax::Expr::Graphics { .. } => {
          keep_fixed_pane_box(&expr, graphics)
        }
        _ => expr,
      }
    }
    // `Times[a, b, …]` — Wolfram's box form for a `Times` of non-numeric
    // factors lays them out side by side with an invisible multiplication
    // glyph between them, visually identical to `Row[{a, b, …}]`. A
    // Demonstration exploits this (two labeled tables written one after
    // another with no comma, inside a `Pane`) to lay them out side by
    // side without an explicit `Row`. Only taken when every factor
    // renders as a table on its own — a genuine numeric product was
    // already reduced by the evaluator before this pass ever runs, so
    // reaching here unevaluated means the factors could not combine.
    syntax::Expr::FunctionCall { name, args }
      if name == "Times" && args.len() >= 2 =>
    {
      let rendered: Vec<syntax::Expr> =
        args.iter().cloned().map(render_grid_if_needed).collect();
      if rendered
        .iter()
        .all(|e| matches!(e, syntax::Expr::Graphics { .. }))
      {
        let cells: Vec<String> = rendered
          .iter()
          .map(|e| match e {
            syntax::Expr::Graphics { svg, .. } => svg.clone(),
            _ => unreachable!(),
          })
          .collect();
        match functions::graphics::combine_graphics_svgs(&[cells]) {
          Some(svg) => graphics_result(svg),
          None => expr,
        }
      } else if let Some(flow) =
        evaluator::dispatch::io_functions::display_box_product_flow(&expr)
      {
        // Factors that are not all tables: the product is typeset as the
        // factors side by side, wrapping at the page width.
        graphics_result(evaluator::dispatch::io_functions::expr_to_svg(&flow))
      } else {
        expr
      }
    }
    syntax::Expr::List(items) => {
      let new_items: Vec<syntax::Expr> =
        items.iter().cloned().map(render_grid_if_needed).collect();
      syntax::Expr::List(new_items.into())
    }
    _ => expr,
  }
}

/// If `expr` is a Dataset[data, …] call, render it as an SVG table
/// and return `-Graphics-`.
fn render_dataset_if_needed(expr: syntax::Expr) -> syntax::Expr {
  match &expr {
    syntax::Expr::FunctionCall { name, args }
      if name == "Dataset" && !args.is_empty() =>
    {
      let data = &args[0];
      if let Some(svg) = functions::graphics::dataset_to_svg(data) {
        graphics_result(svg)
      } else {
        expr
      }
    }
    _ => expr,
  }
}

/// If `expr` is a Tabular[data, schema] call, render it as an SVG table
/// and return `-Graphics-`.
fn render_tabular_if_needed(expr: syntax::Expr) -> syntax::Expr {
  match &expr {
    syntax::Expr::FunctionCall { name, args }
      if name == "Tabular" && args.len() >= 2 =>
    {
      let data = &args[0];
      let schema = &args[1];
      if let Some(svg) = functions::graphics::tabular_to_svg(data, schema) {
        graphics_result(svg)
      } else {
        expr
      }
    }
    _ => expr,
  }
}

/// Check if an expression is an explicit color function call (not a named color
/// identifier like `Red`). Returns `true` for `RGBColor[…]`, `Hue[…]`,
/// `GrayLevel[…]`, `Darker[…]`, `Lighter[…]`, and theme-resolved colors
/// (`LightDarkSwitched[…]`, `ThemeColor[…]`, `SystemColor[…]`).
pub(crate) fn is_color_function_call(expr: &syntax::Expr) -> bool {
  matches!(
    expr,
    syntax::Expr::FunctionCall { name, .. }
      if matches!(
        name.as_str(),
        "RGBColor" | "Hue" | "GrayLevel" | "Darker" | "Lighter"
          | "LightDarkSwitched" | "ThemeColor" | "SystemColor"
      )
  )
}

/// If `expr` is an explicit color specification (RGBColor, Hue, GrayLevel,
/// Darker, Lighter), render it as a 16×16 colored-square SVG swatch.
/// If it's a list, recursively convert color elements so they become
/// individual swatch graphics (the list itself is left intact for
/// `render_graphics_list_if_needed` to wrap with `{…, …}`).
/// Bare named colors (e.g. `Red`) are left as text.
fn render_color_if_needed(mut expr: syntax::Expr) -> syntax::Expr {
  if is_color_function_call(&expr)
    && let Some(color) = functions::graphics::parse_color(&expr)
  {
    let svg = functions::graphics::color_swatch_svg(&color);
    return graphics_result(svg);
  }
  if let syntax::Expr::List(ref mut items) = expr {
    let new_items: Vec<syntax::Expr> = std::mem::take(items)
      .into_iter()
      .map(render_color_if_needed)
      .collect();
    return syntax::Expr::List(new_items.into());
  }
  expr
}

/// If `expr` is an `Audio[…]` object — file-backed (`Audio[File["path"]]` /
/// `Audio["path.flac"]`) or built from raw sample data — capture it as
/// playable audio so visual hosts (the Woxi Playground and Woxi Studio)
/// render a graphical audio player, and return the `-Audio-` placeholder.
/// Audio objects that cannot be turned into a player (e.g. symbolic data)
/// are left unchanged. Visual hosts only — the CLI keeps the symbolic form.
fn render_audio_if_needed(expr: syntax::Expr) -> syntax::Expr {
  if let syntax::Expr::FunctionCall { ref name, .. } = expr
    && name == "Audio"
    && let Some(audio) = functions::sound::audio_to_output(&expr)
  {
    capture_audio(audio);
    return helpers::id_expr("-Audio-");
  }
  expr
}

/// If `expr` is a `Sound` containing one or more `Play[f, {t, …}]` segments,
/// synthesize a WAV, capture it as an `<audio>` element, and return the
/// `-Sound-` identifier. Sounds with no samplable `Play` segment are left
/// unchanged (they still render textually as `-Sound-`).
fn render_sound_if_needed(expr: syntax::Expr) -> syntax::Expr {
  // `Magnify[sound, s]` only scales how the player is drawn, and
  // `Text[sound]`/`Style[sound, …]` only set its face, so each plays like
  // the sound it wraps.
  if let syntax::Expr::FunctionCall { ref name, ref args } = expr
    && ((name == "Magnify" && (args.len() == 1 || args.len() == 2))
      || (name == "Text" && args.len() == 1)
      || (name == "Style" && !args.is_empty()))
    && matches!(&args[0], syntax::Expr::FunctionCall { name, .. } if name == "Sound")
  {
    let inner = render_sound_if_needed(args[0].clone());
    return if matches!(&inner, syntax::Expr::FunctionCall { .. }) {
      expr
    } else {
      inner
    };
  }
  if let syntax::Expr::FunctionCall { ref name, .. } = expr
    && name == "Sound"
    && let Some(wav_base64) = functions::sound::sound_to_wav_base64(&expr)
  {
    capture_sound(&wav_base64);
    return helpers::id_expr("-Sound-");
  }
  expr
}

/// Capture the audio of the first playable `Sound` found inside `expr` (in
/// depth-first order), so a sound drawn as an item of a layout can be played.
/// Returns whether one was captured.
fn capture_nested_sound(expr: &syntax::Expr) -> bool {
  use syntax::Expr;
  match expr {
    Expr::FunctionCall { name, .. } if name == "Sound" => {
      match functions::sound::sound_to_wav_base64(expr) {
        Some(wav_base64) => {
          capture_sound(&wav_base64);
          true
        }
        None => false,
      }
    }
    Expr::FunctionCall { args, .. } => args.iter().any(capture_nested_sound),
    Expr::List(items) => items.iter().any(capture_nested_sound),
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => capture_nested_sound(pattern) || capture_nested_sound(replacement),
    _ => false,
  }
}

/// If `expr` is a ComputationalMusic object (MusicNote, MusicChord,
/// MusicScale, MusicScore, …), render it as a musical-staff SVG the way
/// Mathematica displays it, capture it as graphics, and return `-Graphics-`.
/// Music objects that carry no notation (a bare `MusicDuration`, `MusicTempo`,
/// …) are left symbolic. Visual hosts only — the CLI keeps the symbolic form.
fn render_music_if_needed(expr: syntax::Expr) -> syntax::Expr {
  // A single music object draws one staff.
  if let syntax::Expr::FunctionCall { ref name, .. } = expr
    && functions::music_ast::MUSIC_OBJECT_HEADS.contains(&name.as_str())
    && let Some(svg) = functions::music_render::music_to_svg(&expr)
  {
    // A displayed score plays its synthesized audio through the play/stop
    // buttons in front of it.
    if let Some(wav_base64) = functions::music_plot::score_audio(&expr) {
      capture_audio(AudioOutput {
        base64: wav_base64,
        mime: "audio/wav".to_string(),
        label: None,
        embedded: true,
      });
    }
    return graphics_result(svg);
  }
  // A plain list of music events (e.g. {MusicNote[…], MusicNote[…]}) keeps its
  // list structure: `{ <staff>, <staff>, … }`, one staff per element.
  if functions::music_ast::is_music_object_list(&expr)
    && let Some(svg) = functions::music_render::music_list_to_svg(&expr)
  {
    return graphics_result(svg);
  }
  expr
}

/// If `expr` is a `Molecule[…]`, render its 2-D structure diagram and capture
/// it as graphics, the way Wolfram notebooks display a molecule. Visual hosts
/// only — the CLI keeps the symbolic `Molecule[…]` echo to match wolframscript.
fn render_molecule_if_needed(expr: syntax::Expr) -> syntax::Expr {
  if let syntax::Expr::FunctionCall { ref name, .. } = expr
    && name == "Molecule"
    && let Some(svg) = functions::molecule_render::molecule_to_svg(&expr)
  {
    return graphics_result_with_head(svg, "Molecule");
  }
  expr
}

/// If `expr` is a `DateObject[…]` (e.g. from RandomDate or Now), render it
/// as the framed date panel Wolfram notebooks show. Visual hosts only —
/// the CLI keeps the symbolic form. Dates with symbolic components stay
/// symbolic.
fn render_date_object_if_needed(expr: syntax::Expr) -> syntax::Expr {
  if let syntax::Expr::FunctionCall { ref name, .. } = expr
    && name == "DateObject"
    && let Some(svg) = functions::datetime_ast::date_object_panel_svg(&expr)
  {
    return graphics_result_with_head(svg, "DateObject");
  }
  expr
}

/// The picture a notebook shows for an `Image` (or, in visual mode, the
/// volume rendering of an `Image3D`): a base64 PNG wrapped in an SVG.
/// `None` for anything else.
fn image_display_svg(expr: &syntax::Expr) -> Option<String> {
  if let syntax::Expr::Image {
    width,
    height,
    channels,
    data,
    display_size,
    color_space,
    ..
  } = expr
  {
    let (channels, data) =
      functions::image_ast::rgb_pixels(*color_space, *channels, data);
    Some(functions::image_ast::image_to_html_img(
      *width,
      *height,
      channels,
      &data,
      *display_size,
    ))
  } else if VISUAL_MODE.with(|v| *v.borrow())
    && let Some(image) = functions::image_ast::magnified_image(expr)
  {
    // A notebook shows `Magnify[image, s]` as the picture at `s` times its
    // size (the CLI keeps the symbolic `Magnify[-Image-, s]` echo).
    image_display_svg(&image)
  } else if VISUAL_MODE.with(|v| *v.borrow())
    && let Some(svg) = functions::image_ast::image3d_display_svg(expr)
  {
    // Visual hosts draw a volume as a perspective view of its (clipped)
    // voxels, with its axes, instead of the bare expression.
    Some(svg)
  } else {
    None
  }
}

/// If `expr` is an Image, encode it as a base64 PNG `<img>` tag,
/// capture it as graphics, and return `-Image-` identifier.
fn render_image_if_needed(expr: syntax::Expr) -> syntax::Expr {
  match image_display_svg(&expr) {
    Some(html) => {
      capture_graphics(&html);
      helpers::id_expr("-Image-")
    }
    None => expr,
  }
}

/// Check if an expression represents a Graphics placeholder
/// (either `-Graphics-` directly or `Style[-Graphics-, ...]`)
fn is_graphics_placeholder(expr: &syntax::Expr) -> bool {
  match expr {
    syntax::Expr::Identifier(s) if s == "-Graphics-" || s == "-Image-" => true,
    syntax::Expr::Graphics { .. } => true,
    syntax::Expr::FunctionCall { name, args }
      if name == "Style" && !args.is_empty() =>
    {
      is_graphics_placeholder(&args[0])
    }
    _ => false,
  }
}

/// Check if an expression tree contains any Graphics placeholder
pub(crate) fn contains_graphics_placeholder(expr: &syntax::Expr) -> bool {
  if is_graphics_placeholder(expr) {
    return true;
  }
  match expr {
    syntax::Expr::List(items) => {
      items.iter().any(contains_graphics_placeholder)
    }
    syntax::Expr::FunctionCall { args, .. } => {
      args.iter().any(contains_graphics_placeholder)
    }
    _ => false,
  }
}

/// Check if a list's items form a 3D structure (list of lists of lists)
pub(crate) fn is_3d_list(items: &[syntax::Expr]) -> bool {
  !items.is_empty()
    && items.iter().all(|item| {
      if let syntax::Expr::List(sub) = item {
        !sub.is_empty()
          && sub.iter().all(|s| matches!(s, syntax::Expr::List(_)))
      } else {
        false
      }
    })
}

/// Whether `TableForm` lays out a third level of `items`: every row is a
/// non-empty list and at least one cell is itself a list. Those list cells
/// run down the page as columns of their own (so a one-element `{x}` shows
/// as a plain `x`), matching Wolfram's nested table layout.
fn tableform_has_third_level(items: &[syntax::Expr]) -> bool {
  let rows_are_lists = !items.is_empty()
    && items
      .iter()
      .all(|item| matches!(item, syntax::Expr::List(sub) if !sub.is_empty()));
  rows_are_lists
    && items.iter().any(|item| {
      matches!(item, syntax::Expr::List(sub)
        if sub.iter().any(|s| matches!(s, syntax::Expr::List(_))))
    })
}

/// Compute the `Grid` arguments (data reshaped into rows + forwarded options
/// like `TableHeadings`) and the group-gap row indices for a
/// `TableForm[data, opts…]` call's argument list.
///
/// Returns `None` when the data isn't a renderable list, or when it contains
/// Graphics placeholders (those are combined by the graphics-grid path
/// instead). Shared by the plain and `Style`-wrapped rendering paths.
pub(crate) fn tableform_grid_args(
  args: &[syntax::Expr],
) -> Option<(Vec<syntax::Expr>, Vec<usize>)> {
  // Skip if content contains Graphics placeholders (handled by
  // render_graphics_list_if_needed / the graphics-grid combine path).
  if contains_graphics_placeholder(args.first()?) {
    return None;
  }
  tableform_layout_args(args)
}

/// The `Grid` arguments that lay out `TableForm[args…]`, whatever its cells
/// hold (see `tableform_grid_args`), with the group gaps of a 3-D table.
pub(crate) fn tableform_layout_args(
  args: &[syntax::Expr],
) -> Option<(Vec<syntax::Expr>, Vec<usize>)> {
  let data = args.first()?;
  // TableDepth -> d caps how far TableForm descends into nested lists; deeper
  // lists are shown inline as literal expressions. The default (unset) lets it
  // descend as far as the structure allows (the 3D-expansion path below).
  let table_depth: Option<i64> = args[1..].iter().find_map(|a| match a {
    syntax::Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(),
      syntax::Expr::Identifier(n) if n == "TableDepth") =>
    {
      match replacement.as_ref() {
        syntax::Expr::Integer(d) => Some(*d as i64),
        _ => None,
      }
    }
    _ => None,
  });
  // Build grid data and optional group gap indices
  let (grid_data, group_gaps) = match data {
    // TableDepth -> 1: each top-level element is one row in a single column,
    // rendered inline (even if it is itself a list).
    syntax::Expr::List(items) if table_depth == Some(1) => (
      syntax::Expr::List(
        items
          .iter()
          .map(|e| syntax::Expr::List(vec![e.clone()].into()))
          .collect(),
      ),
      vec![],
    ),
    // TableDepth -> 2: treat the data as a flat 2-D grid — cells that are
    // themselves lists stay inline rather than expanding into a third axis.
    syntax::Expr::List(items)
      if table_depth == Some(2)
        && items
          .iter()
          .all(|item| matches!(item, syntax::Expr::List(_))) =>
    {
      (data.clone(), vec![])
    }
    syntax::Expr::List(items) if tableform_has_third_level(items) => {
      // 3D list M[dim1][dim2][dim3]:
      // Each block M[i] is transposed (sub-lists become columns),
      // then blocks are stacked vertically. A row may mix plain cells with
      // list cells (`{t, {value}, …}`): only the list cells run down the
      // block's sub-rows, the plain cells sit on its first sub-row.
      let mut rows: Vec<syntax::Expr> = Vec::new();
      let mut gaps: Vec<usize> = Vec::new();
      for (bi, block) in items.iter().enumerate() {
        if let syntax::Expr::List(sub_lists) = block {
          if bi > 0 {
            gaps.push(rows.len());
          }
          let dim3 = sub_lists
            .iter()
            .map(|sl| {
              if let syntax::Expr::List(v) = sl {
                v.len()
              } else {
                0
              }
            })
            .max()
            .unwrap_or(0)
            .max(1);
          for k in 0..dim3 {
            let row: Vec<syntax::Expr> = sub_lists
              .iter()
              .map(|sl| {
                if let syntax::Expr::List(v) = sl {
                  v.get(k)
                    .cloned()
                    .unwrap_or(syntax::Expr::Identifier(String::new()))
                } else if k == 0 {
                  sl.clone()
                } else {
                  syntax::Expr::Identifier(String::new())
                }
              })
              .collect();
            rows.push(syntax::Expr::List(row.into()));
          }
        }
      }
      // When no block runs over more than one sub-row (every list cell holds
      // a single element) the table is laid out as a plain 2-D one, without
      // the extra spacing that separates multi-row blocks.
      if rows.len() == items.len() {
        gaps.clear();
      }
      (syntax::Expr::List(rows.into()), gaps)
    }
    syntax::Expr::List(items)
      if items
        .iter()
        .all(|item| matches!(item, syntax::Expr::List(_))) =>
    {
      (data.clone(), vec![])
    }
    syntax::Expr::List(items) if !items.is_empty() => {
      // 1D list — wrap each element in a single-element list (column)
      (
        syntax::Expr::List(
          items
            .iter()
            .map(|e| syntax::Expr::List(vec![e.clone()].into()))
            .collect(),
        ),
        vec![],
      )
    }
    _ => return None,
  };
  // TableDirections -> Row transposes the table (the outer list runs across
  // columns instead of down rows). The default (Column) leaves it as built.
  let transpose_rows = args[1..].iter().any(|a| {
    matches!(a, syntax::Expr::Rule { pattern, replacement }
      if matches!(pattern.as_ref(), syntax::Expr::Identifier(n) if n == "TableDirections")
        && match replacement.as_ref() {
          syntax::Expr::Identifier(v) => v == "Row",
          syntax::Expr::List(items) => matches!(items.first(),
            Some(syntax::Expr::Identifier(v)) if v == "Row"),
          _ => false,
        })
  });
  let grid_data = if transpose_rows {
    transpose_grid_list(&grid_data)
  } else {
    grid_data
  };
  // Forward extra args (options like TableHeadings) to grid rendering.
  // TableForm defaults to left alignment (unlike Grid which centers).
  let mut grid_args = vec![grid_data];
  let has_alignment = args[1..].iter().any(|a| {
    matches!(a, syntax::Expr::Rule { pattern, .. }
      if matches!(pattern.as_ref(), syntax::Expr::Identifier(n) if n == "Alignment"))
  });
  // TableAlignments -> Center|Left|Right (or {horizontal, vertical}) maps to
  // the grid's Alignment option. The "." decimal-point form maps to the
  // grid's decimal alignment (numbers line up on their decimal point).
  let table_alignment: Option<syntax::Expr> =
    args[1..].iter().find_map(|a| match a {
      syntax::Expr::Rule {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(),
        syntax::Expr::Identifier(n) if n == "TableAlignments") =>
      {
        let horiz = match replacement.as_ref() {
          syntax::Expr::List(items) => items.first(),
          other => Some(other),
        };
        match horiz {
          Some(syntax::Expr::Identifier(v))
            if v == "Center" || v == "Left" || v == "Right" =>
          {
            Some(syntax::Expr::Identifier(v.clone()))
          }
          Some(syntax::Expr::String(s)) if s == "." => {
            Some(helpers::str_expr("."))
          }
          _ => None,
        }
      }
      _ => None,
    });
  if !has_alignment {
    let align = table_alignment.unwrap_or_else(|| helpers::id_expr("Left"));
    grid_args.push(helpers::rule_expr(helpers::id_expr("Alignment"), align));
  }
  // `TableSpacing -> {s1, s2}` spaces the first and second level of the
  // table; `Automatic` (the default) is {1, 3}. The grid takes it as
  // {row gap, column gap}, so it is swapped when TableDirections -> Row lays
  // the first level out across the columns.
  let is_spacing_rule = |a: &syntax::Expr| {
    matches!(a, syntax::Expr::Rule { pattern, .. }
      if matches!(pattern.as_ref(), syntax::Expr::Identifier(n) if n == "TableSpacing"))
  };
  let mut spacing = [syntax::Expr::Integer(1), syntax::Expr::Integer(3)];
  if let Some(syntax::Expr::Rule { replacement, .. }) =
    args[1..].iter().find(|a| is_spacing_rule(a))
  {
    match replacement.as_ref() {
      syntax::Expr::List(items) => {
        for (slot, item) in spacing.iter_mut().zip(items.iter()) {
          if matches!(item, syntax::Expr::Integer(_) | syntax::Expr::Real(_)) {
            *slot = item.clone();
          }
        }
      }
      n @ (syntax::Expr::Integer(_) | syntax::Expr::Real(_)) => {
        spacing = [n.clone(), n.clone()];
      }
      _ => {}
    }
  }
  if transpose_rows {
    spacing.swap(0, 1);
  }
  grid_args.extend(args[1..].iter().filter(|a| !is_spacing_rule(a)).cloned());
  grid_args.push(helpers::rule_expr(
    helpers::id_expr("TableSpacing"),
    syntax::Expr::List(spacing.to_vec().into()),
  ));
  Some((grid_args, group_gaps))
}

/// Transpose a rectangular list-of-rows `{{a,b},{c,d},{e,f}}` into
/// `{{a,c,e},{b,d,f}}`. Ragged rows are padded with empty cells. A non-list
/// or empty input is returned unchanged.
fn transpose_grid_list(data: &syntax::Expr) -> syntax::Expr {
  let syntax::Expr::List(rows) = data else {
    return data.clone();
  };
  let cols = rows
    .iter()
    .map(|r| match r {
      syntax::Expr::List(c) => c.len(),
      _ => 1,
    })
    .max()
    .unwrap_or(0);
  if cols == 0 {
    return data.clone();
  }
  let mut out: Vec<syntax::Expr> = Vec::with_capacity(cols);
  for j in 0..cols {
    let new_row: Vec<syntax::Expr> = rows
      .iter()
      .map(|r| match r {
        syntax::Expr::List(c) => c
          .get(j)
          .cloned()
          .unwrap_or_else(|| syntax::Expr::Identifier(String::new())),
        other if j == 0 => other.clone(),
        _ => syntax::Expr::Identifier(String::new()),
      })
      .collect();
    out.push(syntax::Expr::List(new_row.into()));
  }
  syntax::Expr::List(out.into())
}

/// If `expr` is a TableForm[list] with non-graphics data, render as a Grid SVG.
/// This is only called from `interpret_with_stdout` (visual contexts),
/// not from plain `interpret` (where TableForm stays symbolic).
pub(crate) fn render_tableform_if_needed(expr: syntax::Expr) -> syntax::Expr {
  match &expr {
    syntax::Expr::FunctionCall { name, args }
      if name == "TableForm" && !args.is_empty() =>
    {
      let Some((grid_args, group_gaps)) = tableform_grid_args(args) else {
        // `TableForm[expr]` for a non-list `expr` is a pass-through in
        // Wolfram: expr displays exactly as it would on its own, with
        // TableForm contributing nothing (`tableform_grid_args` only
        // builds grid data for list-shaped input, so it returns `None`
        // here). A Demonstration's Manipulate commonly keeps whichever
        // "screen" is on display in one variable and always wraps it
        // `TableForm[display, …]` for the one screen where `display`
        // really is tabular data — every other screen (a title card, a
        // caption panel, …) is some other layout construct
        // (`Framed[Pane[Text[…]]]`, a `Column` that has its own nested
        // `TableForm`, …) that should just render untouched. Render it
        // through the same wrapper pipeline instead of falling through to
        // the raw, unevaluated `TableForm[…]` source text below.
        return if matches!(&args[0], syntax::Expr::List(_)) {
          expr
        } else {
          render_inline_display_wrapper(&args[0])
        };
      };
      let result = functions::graphics::with_loud_grid_cells(|| {
        if group_gaps.is_empty() {
          functions::graphics::grid_ast(&grid_args)
        } else {
          functions::graphics::grid_ast_with_gaps(&grid_args, &group_gaps)
        }
      });
      match result {
        Ok(result) => result,
        Err(_) => expr,
      }
    }
    _ => expr,
  }
}

/// If `expr` is a MatrixForm[list] with non-graphics data, render as a Grid SVG.
/// For 2D lists, render as a parenthesized matrix.
/// For 3D lists, render each sub-matrix as a parenthesized matrix, stacked vertically.
/// For 1D lists, render as a column vector with parentheses.
/// The `Grid` arguments a 2D `MatrixForm` matrix (or a 1D list, shown as a
/// column vector) is laid out with: centered cells, the options forwarded.
/// `None` for data that isn't a non-empty 1D or 2D list.
pub(crate) fn matrixform_grid_args(
  data: &syntax::Expr,
  opts: &[syntax::Expr],
) -> Option<Vec<syntax::Expr>> {
  let syntax::Expr::List(items) = data else {
    return None;
  };
  if items.is_empty() {
    return None;
  }
  let grid_data = if items
    .iter()
    .all(|item| matches!(item, syntax::Expr::List(_)))
  {
    data.clone()
  } else {
    syntax::Expr::List(
      items
        .iter()
        .map(|e| syntax::Expr::List(vec![e.clone()].into()))
        .collect(),
    )
  };
  let mut grid_args = vec![grid_data];
  grid_args.extend(opts.iter().cloned());
  Some(grid_args)
}

pub(crate) fn render_matrixform_if_needed(expr: syntax::Expr) -> syntax::Expr {
  match &expr {
    syntax::Expr::FunctionCall { name, args }
      if name == "MatrixForm"
        && !args.is_empty()
        && args[1..].iter().all(syntax::is_rule_expr) =>
    {
      // Options such as `TableHeadings` go to the grid the matrix is laid
      // out as.
      let opts = &args[1..];
      // A SparseArray is drawn as the dense matrix it stands for.
      let dense = functions::list_helpers_ast::densify_sparse_array(&args[0]);
      let data = dense.as_ref().unwrap_or(&args[0]);
      if contains_graphics_placeholder(data) {
        return expr;
      }
      match data {
        // 3D list: 2D grid of column vectors, each parenthesized, with outer parens
        syntax::Expr::List(items) if is_3d_list(items) => {
          // Build outer_rows: Vec<Vec<Expr>> where each inner Expr is a sub-list
          let outer_rows: Vec<Vec<syntax::Expr>> = items
            .iter()
            .map(|row| {
              if let syntax::Expr::List(cells) = row {
                cells.to_vec()
              } else {
                vec![row.clone()]
              }
            })
            .collect();
          match functions::graphics::matrixform_3d_ast(&outer_rows) {
            Ok(result) => result,
            Err(_) => expr,
          }
        }
        // 2D list (a single matrix) or 1D list (a column vector)
        syntax::Expr::List(items)
          if !items.is_empty()
            && let Some(grid_args) = matrixform_grid_args(data, opts) =>
        {
          match functions::graphics::grid_ast_with_parens(&grid_args) {
            Ok(result) => result,
            Err(_) => expr,
          }
        }
        // Anything else (a scalar, a string, a `StringForm[…]` formula, …)
        // has nothing to lay out as a matrix: Wolfram just displays `data`
        // plainly, with no `MatrixForm[…]` wrapper — a Demonstration's
        // `MatrixForm[StringForm["(``×``)-(``×``)", …]]` idiom (labeling a
        // determinant formula, not an actual matrix) depends on this.
        _ => {
          let svg = evaluator::expr_to_svg(data);
          if svg.starts_with("<svg") {
            syntax::Expr::Graphics {
              svg,
              is_3d: false,
              source: None,
              head: None,
              structure: None,
            }
          } else {
            expr
          }
        }
      }
    }
    _ => expr,
  }
}

/// If `expr` is `TraditionalForm[{{…}, …}]` (a list of lists), render it as
/// a parenthesized matrix (same visual treatment as MatrixForm). A flat list
/// stays a braced list.
pub(crate) fn render_traditionalform_list_if_needed(
  expr: syntax::Expr,
) -> syntax::Expr {
  match &expr {
    syntax::Expr::FunctionCall { name, args }
      if name == "TraditionalForm"
        && args.len() == 1
        && matches!(&args[0], syntax::Expr::List(_)) =>
    {
      let data = &args[0];
      if contains_graphics_placeholder(data) {
        return expr;
      }
      match data {
        // 2D list: matrix with parentheses
        syntax::Expr::List(items)
          if items
            .iter()
            .all(|item| matches!(item, syntax::Expr::List(_))) =>
        {
          match functions::graphics::grid_ast_with_parens(std::slice::from_ref(
            data,
          )) {
            Ok(result) => result,
            Err(_) => expr,
          }
        }
        // A flat list is not a matrix: the front end writes it on one
        // line between braces (`{x₁ = 1, x₂ = 0}`), typeset like any other
        // expression, so it is left to the box layout.
        _ => expr,
      }
    }
    _ => expr,
  }
}

/// Wrappers that say how to *set* what they hold rather than what to show:
/// `Pane[expr, opts…]`, `Text[expr]`, `Item[expr, opts…]` and the form
/// wrappers. A display pass has to see through them to reach the thing that
/// actually draws — a `Framed[…]` inside a `Text@TraditionalForm@…` is
/// still a framed box, and `Pane[Column[{…, Graphics[…]}]]` (the shape of
/// many Manipulate bodies) is still the column underneath.
fn unwrap_display_pass_through(expr: &syntax::Expr) -> syntax::Expr {
  functions::graphics::unwrap_display_wrappers_with(expr, false)
}

/// In visual (notebook) display mode, `ClickPane[expr, …]` and
/// `LocatorPane[locators, body, …]` display the picture they wrap —
/// clicking or dragging one is a front-end affordance that the picture
/// itself does not carry. Without this a Manipulate body that *is* one of
/// these panes showed only the textual echo of the call.
fn render_interactive_pane_if_needed(expr: syntax::Expr) -> syntax::Expr {
  let is_pane = matches!(&expr, syntax::Expr::FunctionCall { name, args }
    if (name == "ClickPane" || name == "LocatorPane") && args.len() >= 2);
  if !is_pane {
    return expr;
  }
  // Plot-frame markers let a pane whose content names no `PlotRange`
  // (`ClickPane[Dynamic[board], …]`) still map clicks to coordinates.
  let svg = functions::graphics::with_plot_frame_markers(|| {
    evaluator::dispatch::io_functions::expr_to_svg(&expr)
  });
  if svg.starts_with("<svg") {
    graphics_result(functions::graphics::with_click_pane_marker(svg, &expr))
  } else {
    expr
  }
}

/// In visual (notebook) display mode, a static `PopupMenu[value, items, …]`
/// (its value given outright, not as `Dynamic[var]`, which the notebook
/// front end makes live) displays as its menu plate showing the chosen item
/// — blank while `value` is none of the items — rather than as the textual
/// echo of the call.
fn render_static_popup_menu_if_needed(expr: syntax::Expr) -> syntax::Expr {
  let is_static_menu = matches!(&expr, syntax::Expr::FunctionCall { name, args }
    if name == "PopupMenu"
      && args.len() >= 2
      && matches!(&args[1], syntax::Expr::List(_))
      && !matches!(&args[0], syntax::Expr::FunctionCall { name: d, .. }
        if d == "Dynamic"));
  if !is_static_menu {
    return expr;
  }
  let svg = evaluator::dispatch::io_functions::expr_to_svg(&expr);
  if svg.starts_with("<svg") {
    graphics_result(svg)
  } else {
    expr
  }
}

/// In visual (notebook) display mode, `Labeled[graphic, caption, pos]`
/// displays as the two set beside each other. Without this a Manipulate
/// body that captions its graphic would show only the textual echo of the
/// call. (Grid, Column and Row have passes of their own, below.)
fn render_labeled_if_needed(expr: syntax::Expr) -> syntax::Expr {
  match evaluator::dispatch::io_functions::labeled_display_svg(&expr) {
    Some(svg) => graphics_result(svg),
    None => expr,
  }
}

/// Whether `expr` or any part of it is drawn as a picture.
fn holds_layout_graphic(expr: &syntax::Expr) -> bool {
  evaluator::lays_out_a_graphic(expr)
    || syntax::expr_children(expr)
      .into_iter()
      .any(holds_layout_graphic)
}

/// Pre-render display wrappers (TableForm, MatrixForm, Grid, Framed, Row,
/// nested Column, Dataset, …) inside an arbitrary expression so they appear
/// as real `Expr::Graphics` sub-SVGs when embedded into a parent layout
/// (e.g. items of a `Column[…]`). Plain text / numeric items are returned
/// unchanged.
/// Whether `expr` is a `Pane[…, {w, h}]` of fixed size, possibly inside
/// `Text[…]` and `Style[…, directives]` wrappers.
fn is_fixed_size_pane_through_text_style(expr: &syntax::Expr) -> bool {
  match expr {
    syntax::Expr::FunctionCall { name, args }
      if (name == "Text" && args.len() == 1)
        || (name == "Style" && args.len() >= 2) =>
    {
      is_fixed_size_pane_through_text_style(&args[0])
    }
    syntax::Expr::FunctionCall { name, .. } if name == "Pane" => {
      pane_fixed_size(expr).is_some()
    }
    _ => false,
  }
}

/// Whether `expr` is a `Dynamic[…]`, possibly inside `Text[…]` and form
/// (`TraditionalForm`, `StandardForm`) wrappers.
fn is_dynamic_under_text(expr: &syntax::Expr) -> bool {
  match expr {
    syntax::Expr::FunctionCall { name, args }
      if name == "Text" && args.len() == 1 =>
    {
      is_dynamic_under_text(&args[0])
    }
    // A form wrapper only says how the value is typeset.
    syntax::Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "TraditionalForm" | "StandardForm")
        && args.len() == 1 =>
    {
      is_dynamic_under_text(&args[0])
    }
    syntax::Expr::FunctionCall { name, args } => {
      name == "Dynamic" && !args.is_empty()
    }
    _ => false,
  }
}

/// `expr` with the `Dynamic[…]` under its form wrappers
/// (`TraditionalForm[Dynamic[x]]`, `Text[TraditionalForm[Dynamic[x]]]`,
/// `Style[TraditionalForm[Dynamic[x]], 16]`) replaced by its current value, so the value is typeset in that form
/// rather than the `Dynamic[…]` source. `None` unless a `TraditionalForm`
/// or `StandardForm` wraps the `Dynamic`: a bare or `Text`-wrapped one is
/// released by the passes that draw it.
fn release_dynamic_under_form(expr: &syntax::Expr) -> Option<syntax::Expr> {
  fn release(expr: &syntax::Expr, in_form: bool) -> Option<syntax::Expr> {
    let syntax::Expr::FunctionCall { name, args } = expr else {
      return None;
    };
    let is_form = matches!(name.as_str(), "TraditionalForm" | "StandardForm")
      && args.len() == 1;
    // A `Style` keeps its directives around the released value.
    if is_form
      || (name == "Text" && args.len() == 1)
      || (name == "Style" && !args.is_empty())
    {
      let mut new_args = args.to_vec();
      new_args[0] = release(&args[0], in_form || is_form)?;
      return Some(syntax::Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      });
    }
    (in_form && name == "Dynamic" && !args.is_empty())
      .then(|| functions::graphics::dynamic_current_value(expr))
  }
  if !is_visual_mode() {
    return None;
  }
  release(expr, false)
}

/// `expr` with every form-wrapped `Dynamic` among the items of its layout
/// released (see `release_dynamic_under_form`), so whichever pass draws
/// the layout typesets the values. Only display layouts are entered: the
/// held body of a `Manipulate` or a `Button`'s action is left as written.
fn release_form_dynamics_in_layout(expr: &syntax::Expr) -> syntax::Expr {
  if let Some(released) = release_dynamic_under_form(expr) {
    return released;
  }
  match expr {
    // `Text[Row[{label, Dynamic[Column[…]]}]]` sets the column the
    // `Dynamic` shows in the text face too: the layout it holds is put in
    // its place, so the face reaches it.
    syntax::Expr::FunctionCall { name, args }
      if name == "Text" && args.len() == 1 =>
    {
      syntax::Expr::FunctionCall {
        name: name.clone(),
        args: vec![release_layout_dynamics_in_text(
          &release_form_dynamics_in_layout(&args[0]),
        )]
        .into(),
      }
    }
    syntax::Expr::List(items) => syntax::Expr::List(
      items
        .iter()
        .map(release_form_dynamics_in_layout)
        .collect::<Vec<_>>()
        .into(),
    ),
    syntax::Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "Panel"
          | "Framed"
          | "Column"
          | "Row"
          | "Grid"
          | "Pane"
          | "Item"
          | "Style"
          | "Text"
          | "Labeled"
          | "Deploy"
      ) =>
    {
      syntax::Expr::FunctionCall {
        name: name.clone(),
        args: args
          .iter()
          .map(release_form_dynamics_in_layout)
          .collect::<Vec<_>>()
          .into(),
      }
    }
    other => other.clone(),
  }
}

/// `expr`, the content of a `Text[…]`, with each `Dynamic` that holds a
/// layout (`Dynamic[Column[{…}]]`, among the items of the text's `Row`,
/// `Column`, `Grid`, `Pane` or `Style`) replaced by the layout's current
/// value, so the text face covers it as it covers a layout written in
/// place. Only a `Dynamic` whose held content is itself a layout is
/// released here, judged by its unevaluated head, so no other `Dynamic` is
/// evaluated twice.
fn release_layout_dynamics_in_text(expr: &syntax::Expr) -> syntax::Expr {
  let is_layout = |e: &syntax::Expr| {
    matches!(e, syntax::Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Row" | "Column" | "Grid")
        && matches!(args.first(), Some(syntax::Expr::List(_))))
  };
  match expr {
    syntax::Expr::FunctionCall { name, args }
      if name == "Dynamic" && args.len() == 1 && is_layout(&args[0]) =>
    {
      let value = functions::graphics::dynamic_current_value(expr);
      if is_layout(&value) {
        release_layout_dynamics_in_text(&value)
      } else {
        value
      }
    }
    syntax::Expr::List(items) => syntax::Expr::List(
      items
        .iter()
        .map(release_layout_dynamics_in_text)
        .collect::<Vec<_>>()
        .into(),
    ),
    syntax::Expr::FunctionCall { name, args }
      if !args.is_empty()
        && matches!(
          name.as_str(),
          "Row" | "Column" | "Grid" | "Pane" | "Item" | "Style"
        ) =>
    {
      let mut new_args = args.to_vec();
      new_args[0] = release_layout_dynamics_in_text(&args[0]);
      syntax::Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      }
    }
    other => other.clone(),
  }
}

fn render_inline_display_wrapper(expr: &syntax::Expr) -> syntax::Expr {
  if let Some(released) = release_dynamic_under_form(expr) {
    return render_inline_display_wrapper(&released);
  }
  // A `Text[…]` item of a layout sets its math one script level down, as
  // the same `Text` does on its own (see `render_visual_display_pipeline`).
  if matches!(expr, syntax::Expr::FunctionCall { name, args }
    if name == "Text" && args.len() == 1)
  {
    functions::graphics::with_inline_text_math(|| {
      render_inline_display_wrapper_impl(expr)
    })
  } else {
    render_inline_display_wrapper_impl(expr)
  }
}

fn render_inline_display_wrapper_impl(expr: &syntax::Expr) -> syntax::Expr {
  // An `Invisible[content]` item whose content is drawn as a picture (a
  // hidden `Grid`, `Column`, graphic, …) keeps the footprint that picture
  // takes but paints nothing, rather than being measured as the content's
  // source text. Other content is laid out blank by the layout itself.
  if let Some(content) = functions::graphics::invisible_content(expr)
    && let syntax::Expr::Graphics { svg, .. } =
      &render_inline_display_wrapper(&content)
    && let Some(hidden) = functions::graphics::hide_svg_content(svg)
  {
    return graphics_result(hidden);
  }
  // An `Item[content, opts]` only sizes and places its cell (the layout
  // reads its options from the item it was given), so it draws as its
  // content does: `Item[Text[…], Alignment -> …]` keeps the text face of
  // the `Text` inside rather than being peeled down to bare monospace text.
  if let syntax::Expr::FunctionCall { name, args } = expr
    && name == "Item"
    && !args.is_empty()
  {
    return render_inline_display_wrapper(&args[0]);
  }
  // `Style[TraditionalForm[Text[…]], 16]` is a text display like a bare
  // `Text[…]`: the text face covers the styled content.
  if let Some(hoisted) = functions::graphics::hoist_text_display(expr) {
    return render_inline_display_wrapper(&hoisted);
  }
  // `Text[content]` displays `content` in plain text format: a picture
  // inside is still drawn, but text keeps the wrapper so the layout sets it
  // in the proportional text face rather than its monospace default.
  if let syntax::Expr::FunctionCall { name, args } = expr
    && name == "Text"
    && args.len() == 1
  {
    // `Text[TraditionalForm[Column[…]]]` (what a form wrapper around a
    // `Text` layout hoists to) typesets the layout's items one by one, as
    // the same layout does on its own, so they stay inside the `Text` and
    // are set in its face rather than as one monospace picture.
    // A `StandardForm` around a layout typesets its items as they are.
    let content = match &args[0] {
      syntax::Expr::FunctionCall {
        name: form,
        args: fargs,
      } if form == "StandardForm"
        && fargs.len() == 1
        && functions::graphics::is_traditional_layout(&fargs[0]) =>
      {
        Some(fargs[0].clone())
      }
      other if holds_traditional_layout(other) => {
        Some(push_traditional_form_into_layout(other.clone()))
      }
      _ => None,
    };
    if let Some(content) = content {
      return render_inline_display_wrapper(&syntax::Expr::FunctionCall {
        name: name.clone(),
        args: vec![content].into(),
      });
    }
    // A picture is drawn from the content set in the text face, so the
    // text of a layout inside (`Text[Row[{"Depth = ", x, " m"}]]`) is
    // proportional too.
    let in_face = functions::graphics::with_text_display_grids(|| {
      render_inline_display_wrapper(&functions::graphics::text_display_face(
        &args[0],
      ))
    });
    if matches!(in_face, syntax::Expr::Graphics { .. }) {
      return in_face;
    }
    let inner = functions::graphics::with_text_display_grids(|| {
      render_inline_display_wrapper(&args[0])
    });
    return match inner {
      // A text row (`Text[Style[Row[…], 14]]`) that the inner pass drew as
      // a picture is drawn again with `Text` on each item, so its text is
      // set in the text face rather than the bare row's monospace face.
      syntax::Expr::Graphics { .. } if !holds_layout_graphic(&args[0]) => {
        match functions::graphics::text_pushed_into_row(&args[0]) {
          Some(pushed) => render_inline_display_wrapper(&pushed),
          None => inner,
        }
      }
      syntax::Expr::Graphics { .. } => inner,
      other => syntax::Expr::FunctionCall {
        name: name.clone(),
        args: vec![other].into(),
      },
    };
  }
  // The top-level pipeline transformations don't recurse into nested
  // wrapper arguments, so we apply the relevant ones here for a single
  // sub-expression.
  //
  // A directive-free `Style[content]` draws exactly as `content` does, so a
  // layout item such as `Style[Text@Grid[…]]` is rendered from what it
  // wraps. (Without this it stayed a bare call and the column printed the
  // table's source text.) With directives, the styled-layout pass applies
  // them to the `Column`/`Row`/`Grid` underneath.
  //
  // `Style[Text[Pane[…, {w, h}]], Bold]` dresses the content of a
  // fixed-size pane: the pane keeps its box (see below), so it is drawn
  // whole rather than peeled down to the styled content.
  if let syntax::Expr::FunctionCall { name, args } = expr
    && functions::graphics::is_style_wrapper(name)
    && args.len() >= 2
    && is_fixed_size_pane_through_text_style(&args[0])
  {
    let svg = evaluator::expr_to_svg(expr);
    if svg.starts_with("<svg") {
      return graphics_result(svg);
    }
  }
  if let syntax::Expr::FunctionCall { name, args } = expr
    && functions::graphics::is_style_wrapper(name)
  {
    if args.len() == 1 {
      return render_inline_display_wrapper(&args[0]);
    }
    let styled = render_styled_layout_if_needed(expr.clone());
    if matches!(styled, syntax::Expr::Graphics { .. }) {
      return styled;
    }
  }
  // A frame around a `Dynamic` shows the dynamic's current value, which the
  // front end computes when the frame is drawn — in document order, so a
  // later `Dynamic` may read what this one sets.
  // A `Text` in between (`Panel[Text[Dynamic[Grid[…]]]]`) only sets the
  // value in the text face. Outside visual mode a `Dynamic` stays as it is
  // written, so there is nothing to release.
  if is_visual_mode()
    && let syntax::Expr::FunctionCall { name, args } = expr
    && matches!(name.as_str(), "Panel" | "Framed")
    && args.first().is_some_and(is_dynamic_under_text)
  {
    // The box's `BaseStyle` sets the value as it is drawn.
    let mut new_args = functions::graphics::frame_base_styled_args(args)
      .unwrap_or_else(|| args.to_vec());
    new_args[0] = render_inline_display_wrapper(&new_args[0]);
    // A value that is itself a `Dynamic` is drawn as it stands rather
    // than released over and over.
    if !is_dynamic_under_text(&new_args[0]) {
      return render_inline_display_wrapper(&syntax::Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      });
    }
  }
  // A `Pane[picture, {width, height}]` item reserves its whole box in the
  // layout, the picture placed in it by the Pane's `Alignment` — peeling
  // the Pane off would set the bare picture at its own size instead.
  // The Pane sizes its content itself, so a picture in it is not reduced
  // by the layout the Pane sits in.
  if pane_fixed_size(expr).is_some() && evaluator::lays_out_a_graphic(expr) {
    let rendered =
      functions::container_layout::with_image_size_multiplier(1.0, || {
        render_visual_display_pipeline(expr)
      });
    if matches!(rendered, syntax::Expr::Graphics { .. }) {
      return rendered;
    }
  }
  // A fixed-size `Pane` of text keeps its box as well: the text is set in
  // it by the Pane's `Alignment`, and the box is as tall as the Pane says,
  // not as tall as the text. A `Pane[text, w]` that sets a width alone is
  // `w` wide, its text broken into lines there.
  if let syntax::Expr::FunctionCall { name, args } = expr
    && name == "Pane"
    && (pane_fixed_size(expr).is_some()
      || (evaluator::dispatch::io_functions::pane_width_only(args).is_some()
        && !evaluator::lays_out_a_graphic(&args[0])))
  {
    let svg = evaluator::expr_to_svg(expr);
    if svg.starts_with("<svg") {
      return graphics_result(svg);
    }
  }
  // A `Dynamic` item shows its current value. A `Text[…]` value
  // (`Dynamic[If[ok, Text[a], Text[b]]]`) is pre-rendered like a `Text`
  // item, keeping its wrapper so the layout sets it in the proportional
  // text face; the display pipeline would peel it to bare monospace text.
  // A fixed-size `Pane` value (`Dynamic[Pane[Text[Grid[…]], {w, h}]]`) is
  // laid out like a `Pane` item too: it keeps its box, and the `Text` in it
  // keeps the text face its grid cells are measured in.
  let released = match expr {
    syntax::Expr::FunctionCall { name, args }
      if is_visual_mode() && name == "Dynamic" && !args.is_empty() =>
    {
      let value = functions::graphics::dynamic_current_value(expr);
      if functions::graphics::is_text_display_item(&value)
        || is_fixed_size_pane_through_text_style(&value)
      {
        return render_inline_display_wrapper(&value);
      }
      Some(value)
    }
    _ => None,
  };
  // Any other value is displayed as `render_dynamic_if_needed` would.
  let expr = if let Some(value) = released {
    render_visual_display_pipeline(&value)
  } else {
    let expr = unwrap_display_pass_through(expr);
    let expr = render_interactive_pane_if_needed(expr);
    render_dynamic_if_needed(expr)
  };
  let expr = render_event_handler_if_needed(expr);
  let expr = render_flip_view_if_needed(expr);
  let expr = render_grid_if_needed(expr);
  let expr = render_dataset_if_needed(expr);
  let expr = render_tabular_if_needed(expr);
  let expr = render_tableform_if_needed(expr);
  let expr = render_matrixform_if_needed(expr);
  let expr = render_traditionalform_list_if_needed(expr);
  let expr = render_overlay_if_needed(expr);
  let expr = render_column_if_needed(expr);
  let expr = render_row_if_needed(expr);
  let expr = render_treeform_if_needed(expr);
  let expr = render_framed_if_needed(expr);
  let expr = render_rotate_if_needed(expr);
  let expr = render_highlighted_if_needed(expr);
  // Raw `Graphics[…]` / `Graphics3D[…]` items (e.g. from Plot or
  // PolyhedronData) are rendered to embedded SVG so a `Column[{plot, …}]`
  // shows the actual graphic instead of a `-Graphics-` text placeholder.
  // A `Graph[…]` item is a picture inside a layout too. At top level it
  // stays a `Graph[<n>, <m>]` call so the textual echo matches
  // wolframscript, but a layout can only embed the drawn graphic.
  if let syntax::Expr::FunctionCall { name, args } = &expr
    && name == "Graph"
    && args.len() >= 2
    && let Ok(rendered @ syntax::Expr::Graphics { .. }) =
      functions::graph::graph_ast(args)
  {
    return rendered;
  }
  // So is a `Graph3D[…]`, drawn in space.
  if matches!(&expr, syntax::Expr::FunctionCall { name, .. } if name == "Graph3D")
    && let Some(rendered) = functions::graph::graph3d_render(&expr)
  {
    return rendered;
  }
  render_graphics_fc_if_needed(expr)
}

/// In visual (notebook) display mode, `Dynamic[expr, …]` displays the
/// current value of `expr` — the front end re-evaluates it as its
/// dependencies change, and Woxi's visual hosts (Playground, Studio)
/// re-evaluate the whole cell on any control change, so the current value
/// is the correct rendering. Script/CLI mode keeps the symbolic
/// `Dynamic[…]` echo to match wolframscript.
fn render_dynamic_if_needed(expr: syntax::Expr) -> syntax::Expr {
  if !is_visual_mode() {
    return expr;
  }
  match &expr {
    syntax::Expr::FunctionCall { name, args }
      if name == "Dynamic" && !args.is_empty() =>
    {
      // Dynamic is HoldFirst: its content arrives unevaluated. Release
      // the hold (after its `Initialization`); the released content is
      // displayed like any other result, so a
      // `Dynamic[Tooltip[Graphics[…], tip]]` shows its picture.
      let _ = args;
      render_visual_display_pipeline(
        &functions::graphics::dynamic_current_value(&expr),
      )
    }
    _ => expr,
  }
}

/// In visual (notebook) display mode, `EventHandler[content, event-rules…]`
/// displays `content` — the front end wires the event rules to live mouse
/// input, which Woxi's visual hosts don't wire through, but the wrapped
/// content still renders exactly as it would on its own (a Demonstrations
/// idiom wraps the whole `Dynamic[Show[…]]` display of a Manipulate in an
/// `EventHandler` to make it click-to-toggle). Script/CLI mode keeps the
/// symbolic `EventHandler[…]` echo to match wolframscript.
pub(crate) fn render_event_handler_if_needed(
  expr: syntax::Expr,
) -> syntax::Expr {
  if !is_visual_mode() {
    return expr;
  }
  match &expr {
    syntax::Expr::FunctionCall { name, args }
      if name == "EventHandler" && !args.is_empty() =>
    {
      // Mouse events a live widget (Woxi Studio) can deliver are recorded
      // on the rendered picture, together with the drawing area of each
      // graphic in it, so a press or drag there runs the matching action
      // with `MousePosition["Graphics"]` at the pointer.
      let events = functions::graphics::live_mouse_events(&args[1..]);
      if events.is_empty() {
        return render_visual_display_pipeline(&args[0]);
      }
      let rendered = functions::graphics::with_plot_frame_markers(|| {
        let shown = render_visual_display_pipeline(&args[0]);
        // Releasing a `Dynamic` content runs the passes on what it held,
        // but a layout it holds (`Dynamic[Grid[{{graphic}}]]`) is only
        // composed by the passes after this one — compose it here, while
        // its graphics record their drawing areas.
        if matches!(shown, syntax::Expr::Graphics { .. }) {
          shown
        } else {
          render_visual_display_pipeline(&render_grid_if_needed(shown))
        }
      });
      match &rendered {
        syntax::Expr::Graphics { svg, .. } => graphics_result(
          functions::graphics::with_mouse_events_marker(svg.clone(), &events),
        ),
        _ => rendered,
      }
    }
    _ => expr,
  }
}

/// In visual (notebook) display mode, `FlipView[{e1, e2, …}, i]` displays
/// the element it is flipped to, drawn like any other result. A view whose
/// index is a `Dynamic[i]` carries the click region that flips it on (see
/// `functions::graphics::flip_view_shown`). Script/CLI mode keeps the
/// symbolic `FlipView[…]` echo to match wolframscript.
fn render_flip_view_if_needed(expr: syntax::Expr) -> syntax::Expr {
  if !is_visual_mode() {
    return expr;
  }
  match &expr {
    syntax::Expr::FunctionCall { name, args } if name == "FlipView" => {
      match functions::graphics::flip_view_shown(args) {
        Some(shown) => render_visual_display_pipeline(&shown),
        None => expr,
      }
    }
    _ => expr,
  }
}

/// The full visual-mode display-rendering pipeline: release `Dynamic[…]`
/// holds, drop `EventHandler[…]` event rules, and render `TableForm`,
/// `MatrixForm`, `Column`, `Row`, `Grid`, … wrappers into embedded SVGs.
/// Used for a cell's top-level result and, recursively, for the content an
/// `EventHandler[…]` wraps once its event rules have been dropped.
///
/// Content shown as `Text` (also under the `Pane`, `Style`, … wrappers
/// the passes below peel off) sets its math one script level down, so a
/// fraction in it is drawn at the reduced size of a nested one — the
/// `Text` itself is gone by the time the layout renderers see the content.
fn render_visual_display_pipeline(expr: &syntax::Expr) -> syntax::Expr {
  // `TraditionalForm[Text[…]]` sets its content as upright text; spell it
  // the way the passes below draw that (see the function).
  if let Some(upright) =
    functions::graphics::text_in_traditional_form_upright(expr)
  {
    return render_visual_display_pipeline(&upright);
  }
  // A `Pane` with a `BaseStyle` sets what it shows in the style's
  // directives, and a `Background` among them fills the whole pane box.
  // The passes below peel the pane off, so the style is put on its
  // content first.
  // Content that is not drawn as a picture is left to the passes below.
  if let Some((restyled, directives)) = pane_base_style_pushed(expr)
    && let syntax::Expr::Graphics { svg, .. } =
      &render_visual_display_pipeline(&restyled)
  {
    remove_captured_graphics(svg);
    return graphics_result(functions::graphics::with_grid_background(
      svg.clone(),
      &directives,
    ));
  }
  // `Magnify[layout, s]` shows the drawn layout (a `Grid`, `Column`, …)
  // `s` times its size. Pictures, images and sounds have passes of their
  // own; a content that no pass draws keeps the `Magnify` text echo.
  if let Some(magnified) = render_magnified_layout(expr) {
    return magnified;
  }
  // `StyleForm` is displayed exactly as `Style`. A result that no pass
  // draws keeps its own spelling, since it is then printed as text.
  if let Some(styled) = functions::graphics::style_forms_as_style(expr) {
    let rendered = render_visual_display_pipeline(&styled);
    return if contains_graphics_placeholder(&rendered) {
      rendered
    } else {
      expr.clone()
    };
  }
  // The passes below see the content with its `Text` wrapper stripped,
  // so the text face it asks for is set around them: a table it holds
  // (`Pane[Text[TableForm[…]], size]`) measures its cells in that face.
  if is_shown_as_text(expr) {
    functions::graphics::with_inline_text_math(|| {
      functions::graphics::with_text_display_grids(|| {
        render_visual_display_pipeline_impl(expr)
      })
    })
  } else {
    render_visual_display_pipeline_impl(expr)
  }
}

/// Draw `Magnify[content]` / `Magnify[content, s]` whose `content` is a
/// layout the display pipeline draws as a picture, scaled by `s` (1 when
/// omitted). `None` for anything else — a magnified graphic, image or
/// sound is drawn by its own pass, and content that does not draw as a
/// picture is left for the text echo.
fn render_magnified_layout(expr: &syntax::Expr) -> Option<syntax::Expr> {
  let syntax::Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "Magnify" || args.is_empty() || args.len() > 2 {
    return None;
  }
  if matches!(
    &args[0],
    syntax::Expr::Graphics { .. } | syntax::Expr::Image { .. }
  ) || matches!(&args[0], syntax::Expr::FunctionCall { name, .. }
      if matches!(name.as_str(), "Graphics" | "Graphics3D" | "Sound" | "Audio"))
  {
    return None;
  }
  let factor = match args.get(1) {
    Some(s) => functions::math_ast::try_eval_to_f64(s)
      .filter(|f| f.is_finite() && *f > 0.0)?,
    None => 1.0,
  };
  // Whatever the content's passes capture is replaced by the scaled
  // picture (or, when it does not draw, by the outer passes' own result).
  let captured = captured_graphics_count();
  let rendered = render_visual_display_pipeline(&args[0]);
  truncate_captured_graphics(captured);
  let syntax::Expr::Graphics { svg, .. } = &rendered else {
    return None;
  };
  let (w, h) = functions::graphics::parse_svg_wh(svg);
  if w <= 0.0 || h <= 0.0 {
    return Some(graphics_result(svg.clone()));
  }
  Some(graphics_result(functions::graphics::resize_svg_root(
    svg,
    w * factor,
    h * factor,
  )))
}

/// Whether `expr` is `Text[content]`, possibly inside display wrappers
/// that only box or style what they hold (`Pane[Text[…], size]`,
/// `Style[Text[…], 16]`).
fn is_shown_as_text(expr: &syntax::Expr) -> bool {
  let mut current = expr;
  while let syntax::Expr::FunctionCall { name, args } = current
    && let Some(first) = args.first()
  {
    match name.as_str() {
      "Text" => return args.len() == 1,
      "Pane" | "Item" | "Deploy" | "Style" | "TraditionalForm"
      | "StandardForm" | "ExpressionCell" => current = first,
      _ => return false,
    }
  }
  false
}

fn render_visual_display_pipeline_impl(expr: &syntax::Expr) -> syntax::Expr {
  // A `Pane[content, {width, height}]` reserves a fixed box in the
  // FrontEnd; capture that now, before `unwrap_display_pass_through`
  // discards the wrapper below, so the composed picture can be clipped to
  // it once the passes below have built it. There is no scrollbar in a
  // static rendering — content taller or wider than the box is silently
  // cut off there, not drawn past it into a stray sliver of raw markup
  // underneath (a Demonstration's fixed-size Pane rendered in Woxi
  // Studio).
  let original = expr;
  let pane_box = pane_fixed_size(expr);
  // Drawing a magnified picture leaves only its finished drawing, so note
  // now whether its size was automatic.
  let auto_sized = pane_box.is_some()
    && functions::graphics::pane_picture_is_auto_sized(pane_content(expr));
  // A `Pane[content, w]` that sets a width alone wraps its text at `w`
  // (its height follows the lines the text takes).
  let pane_width = pane_box.map(|(w, ..)| w).or_else(|| match expr {
    syntax::Expr::FunctionCall { name, args } if name == "Pane" => {
      evaluator::dispatch::io_functions::pane_width_only(args)
    }
    _ => None,
  });

  // A table of pictures in a fixed-size pane (`Pane[Grid[{{graphic, …}}],
  // {w, h}]`) is drawn the way the pane lays it out — fitted to and placed
  // in the pane's whole box — rather than stripped to the bare table and
  // drawn at its own size. A pane around a plain data table is drawn by
  // the table pass further down, once the pane is peeled off.
  if pane_box.is_some()
    && let syntax::Expr::FunctionCall { name, args } = expr
    && name == "Pane"
    && let Some(syntax::Expr::FunctionCall { name: inner, .. }) = args.first()
    && matches!(inner.as_str(), "Grid" | "TextGrid")
    && holds_layout_graphic(&args[0])
  {
    let svg = evaluator::expr_to_svg(expr);
    if svg.starts_with("<svg") {
      clear_captured_graphics();
      return graphics_result(svg);
    }
  }
  // Strip the wrappers that only say how to set what they hold, so the
  // passes below see the wrapped content (e.g. Pane[Column[{…,
  // Graphics[…]}]] renders the column with its embedded graphic). CLI
  // mode keeps the symbolic Pane[…] echo to match wolframscript.
  let expr = unwrap_display_pass_through(expr);
  // A plot with `ImageSize -> Full | Scaled[s]` sizes itself from the box.
  let expr = pane_box
    .and_then(|(w, h, _, _)| {
      functions::graphics::size_plot_to_pane(&expr, w, h)
    })
    .unwrap_or(expr);
  // `TraditionalForm[Column[…]]` is a layout whose items are each typeset
  // in traditional notation, not one expression to print.
  let expr = push_traditional_form_into_layout(expr);
  // `Tooltip[expr, tip]` only adds a hover label; the notebook shows `expr`.
  let expr = unwrap_tooltips(expr);
  // A list of typeset matrices (`{MatrixForm[a], MatrixForm[b]}`) sets
  // each matrix in two dimensions between the braces, as a row the box
  // can break into lines.
  let expr = functions::graphics::list_with_grids_as_row(&expr).unwrap_or(expr);
  // Prose built from a `Row` of strings re-flows to the box width rather
  // than running off its right edge. A string the peeled wrappers showed
  // as `Text` re-flows under that `Text`, so its lines are measured and set
  // in the proportional text face rather than the monospace face of a
  // bare string.
  let shown_as_text = is_shown_as_text(original)
    && match &expr {
      syntax::Expr::String(_) => true,
      syntax::Expr::FunctionCall { name, args } => {
        name == "Style" && matches!(args.first(), Some(syntax::Expr::String(_)))
      }
      _ => false,
    };
  let flowed_lines = pane_width.and_then(|w| {
    let flowed = if shown_as_text {
      helpers::call1("Text", expr.clone())
    } else {
      expr.clone()
    };
    let lines =
      evaluator::dispatch::io_functions::wrap_pane_text(&flowed, w, 14.0)?;
    Some(match pane_box {
      Some((_, _, align, _)) => {
        evaluator::dispatch::io_functions::align_pane_lines(&expr, lines, align)
      }
      None => lines,
    })
  });
  // The lines start at the pane's very edge, as text on one line does.
  let flush_lines = flowed_lines.as_ref().is_some_and(|lines| {
    evaluator::dispatch::io_functions::pane_lines_are_inset(&expr, lines)
  });
  let expr = flowed_lines.unwrap_or(expr);
  // A table wider than a width-only pane wraps the text of its widest
  // column to fit (a fixed `{w, h}` box does so in `keep_fixed_pane_box`).
  let expr = pane_width
    .filter(|_| pane_box.is_none())
    .and_then(|w| {
      let overflow = measured_width(&expr) - w;
      (overflow > 0.5)
        .then(|| {
          functions::graphics::grid_wrapped_to_pane_width(&expr, w, overflow)
        })
        .flatten()
    })
    .unwrap_or(expr);
  // A list in a grid or column wider than the box breaks into lines that
  // fit it.
  let expr = pane_box
    .and_then(|(w, _, _, _)| {
      functions::graphics::wrap_wide_grid_text(&expr, w, &measured_width)
    })
    .unwrap_or(expr);
  // A grid wider than that box squeezes its automatically sized pictures
  // (a plot's legend) to fit, instead of pushing the other columns out.
  // Behind scrollbars the content keeps its own size instead, and under
  // `ImageSizeAction -> "ResizeToFit"` the whole grid is scaled as one.
  let squeeze_box = pane_box.filter(|(_, _, _, overflow)| {
    !matches!(
      overflow,
      functions::graphics::PaneOverflow::Scroll { .. }
        | functions::graphics::PaneOverflow::ResizeToFit
    )
  });
  let expr = squeeze_box
    .and_then(|(w, _, _, _)| {
      functions::graphics::fit_grid_to_pane_width(&expr, w, &measured_width)
    })
    .unwrap_or(expr);
  // An automatically sized tree wider than the box is squeezed to its width
  // rather than clipped.
  let expr = squeeze_box
    .and_then(|(w, _, _, _)| {
      functions::graphics::fit_tree_to_pane_width(&expr, w, &measured_width)
    })
    .unwrap_or(expr);
  // A picture the wrapper held (`Pane[Image[…], {w, h}]`) only becomes the
  // top-level Image now that the wrapper is gone, after the top-level
  // image pass has already run. It still takes up the pane's whole box,
  // placed by the pane's `Alignment`, like any other picture in a pane.
  if let Some((w, h, align, shrink)) = pane_box
    && let Some(html) = image_display_svg(&expr)
  {
    capture_graphics(&functions::graphics::clip_svg_to_pane_box(
      &html,
      w,
      h,
      align,
      auto_sized || functions::graphics::pane_picture_is_auto_sized(&expr),
      shrink,
    ));
    return helpers::id_expr("-Image-");
  }
  // A list of pictures in the pane breaks into lines at the pane's width,
  // not the page's, and then fills the pane's box like any other picture.
  if let Some((w, h, align, shrink)) = pane_box
    && let Some(svg) =
      functions::container_layout::with_line_width_limit(w, || {
        evaluator::graphics_list_layout_svg(&expr)
      })
  {
    clear_captured_graphics();
    return graphics_result(functions::graphics::clip_svg_to_pane_box(
      &svg, w, h, align, false, shrink,
    ));
  }
  let expr = render_image_if_needed(expr);
  // A table the wrapper held (`Pane[Grid[…], {w, h}]`) only becomes the
  // top-level `Grid` now that the wrapper is gone, after the top-level
  // table pass has already run: it is drawn like a bare `Grid`, and then
  // takes up the pane's box like any other picture.
  let expr = match &expr {
    syntax::Expr::FunctionCall { name, .. }
      if matches!(name.as_str(), "Grid" | "TextGrid") =>
    {
      render_grid_if_needed(expr)
    }
    _ => expr,
  };
  let expr = render_interactive_pane_if_needed(expr);
  let expr = render_static_popup_menu_if_needed(expr);
  let expr = render_labeled_if_needed(expr);
  let expr = render_dynamic_if_needed(expr);
  let expr = render_event_handler_if_needed(expr);
  let expr = render_flip_view_if_needed(expr);
  let expr = render_graphics_fc_if_needed(expr);
  let expr = render_color_if_needed(expr);
  let expr = render_tableform_if_needed(expr);
  let expr = render_matrixform_if_needed(expr);
  let expr = render_traditionalform_list_if_needed(expr);
  let expr = render_styled_layout_if_needed(expr);
  let expr = render_overlay_if_needed(expr);
  let expr = render_column_if_needed(expr);
  let expr = render_row_if_needed(expr);
  let expr = render_treeform_if_needed(expr);
  let expr = render_captioned_panel_if_needed(expr);
  let expr = render_framed_if_needed(expr);
  let expr = render_rotate_if_needed(expr);
  let mut result = render_highlighted_if_needed(expr);
  if flush_lines && let syntax::Expr::Graphics { svg, .. } = &mut result {
    *svg = functions::graphics::without_text_column_inset(svg);
  }
  match (pane_box, &result) {
    (Some((w, h, align, shrink)), syntax::Expr::Graphics { svg, .. }) => {
      let clipped = functions::graphics::clip_svg_to_pane_box(
        svg,
        w,
        h,
        align,
        auto_sized || functions::graphics::pane_picture_is_auto_sized(&result),
        shrink,
      );
      let mut clipped_result = result.clone();
      if let syntax::Expr::Graphics { svg, .. } = &mut clipped_result {
        *svg = clipped;
      }
      clipped_result
    }
    _ => result,
  }
}

/// The width `content` takes up when drawn on its own. Only a measurement:
/// whatever picture drawing it captured is dropped again, so a cell sized
/// while fitting a layout into its `Pane` never stands in for the cell's
/// output (a `Pane[Grid[{…, {Pane[Grid[…, Frame -> All]]}, …}], size]`
/// otherwise showed just the nested framed table).
fn measured_width(content: &syntax::Expr) -> f64 {
  let captured = captured_graphics_count();
  let width =
    functions::graphics::parse_svg_wh(&evaluator::expr_to_svg(content)).0;
  truncate_captured_graphics(captured);
  width
}

/// Whether `push_traditional_form_into_layout` rewrites `expr`: a
/// `TraditionalForm` around a layout it typesets item by item, possibly
/// under `Style`/`Text` wrappers.
fn holds_traditional_layout(expr: &syntax::Expr) -> bool {
  match expr {
    syntax::Expr::FunctionCall { name, args }
      if name == "TraditionalForm" && args.len() == 1 =>
    {
      functions::graphics::is_traditional_layout(&args[0])
    }
    syntax::Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Style" | "Text") && !args.is_empty() =>
    {
      holds_traditional_layout(&args[0])
    }
    _ => false,
  }
}

/// Rewrite `TraditionalForm[Row[…]]` / `TraditionalForm[Column[…]]` (looking
/// through `Style`/`Text`) as the layout of `TraditionalForm`-wrapped items,
/// which the layout renderers below draw item by item.
fn push_traditional_form_into_layout(expr: syntax::Expr) -> syntax::Expr {
  match &expr {
    syntax::Expr::FunctionCall { name, args }
      if name == "TraditionalForm"
        && args.len() == 1
        && functions::graphics::is_traditional_layout(&args[0]) =>
    {
      functions::graphics::traditionalize_layout_items(&args[0])
    }
    syntax::Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Style" | "Text") && !args.is_empty() =>
    {
      let mut new_args = args.to_vec();
      new_args[0] = push_traditional_form_into_layout(args[0].clone());
      syntax::Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      }
    }
    _ => expr,
  }
}

/// Peel `Tooltip[picture, tip]` down to the picture (visual mode only): a
/// notebook shows the drawing, the tip is just a hover label. Tooltips
/// around ordinary expressions stay symbolic.
fn unwrap_tooltips(mut expr: syntax::Expr) -> syntax::Expr {
  while let syntax::Expr::FunctionCall { name, args } = &expr
    && name == "Tooltip"
    && !args.is_empty()
  {
    let inner = unwrap_display_pass_through(&args[0]);
    let is_picture = match &inner {
      syntax::Expr::Graphics { .. } => true,
      syntax::Expr::FunctionCall { name, .. } => {
        matches!(name.as_str(), "Graphics" | "Graphics3D" | "Tooltip")
      }
      _ => false,
    } || evaluator::lays_out_a_graphic(&inner);
    if !is_picture {
      break;
    }
    expr = inner;
  }
  expr
}

/// The width a top-level `Pane[content, w]` sets alone (no height), looking
/// through the same pass-through wrappers as [`pane_fixed_size`].
fn pane_width_alone(expr: &syntax::Expr) -> Option<f64> {
  let mut current = expr;
  loop {
    let syntax::Expr::FunctionCall { name, args } = current else {
      return None;
    };
    match name.as_str() {
      "Text" | "TraditionalForm" | "StandardForm" | "DisplayForm"
      | "Deploy" | "Item"
        if !args.is_empty() =>
      {
        current = &args[0];
      }
      "Pane" => {
        return evaluator::dispatch::io_functions::pane_width_only(args);
      }
      _ => return None,
    }
  }
}

/// The `{width, height}` a top-level `Pane[content, {width, height}]`
/// declares — looking through the same pass-through wrappers
/// `unwrap_display_wrappers` peels (`Text`, `TraditionalForm`,
/// `StandardForm`, `DisplayForm`, `Deploy`, `Item`) so a caption'd or
/// wrapped fixed-size Pane is still found. `None` when the expression
/// isn't such a Pane, or its size isn't two plain numbers — a single
/// width, `Automatic`, or `Full` leave the box unconstrained here, the
/// same as `unwrap_display_wrappers`' unconditional peel handles every
/// other Pane shape.
fn pane_fixed_size(
  expr: &syntax::Expr,
) -> Option<(
  f64,
  f64,
  Option<(f64, f64)>,
  functions::graphics::PaneOverflow,
)> {
  let mut current = expr;
  loop {
    let syntax::Expr::FunctionCall { name, args } = current else {
      return None;
    };
    match name.as_str() {
      "Text" | "TraditionalForm" | "StandardForm" | "DisplayForm"
      | "Deploy" | "Item"
        if !args.is_empty() =>
      {
        current = &args[0];
      }
      "Pane" if args.len() >= 2 => {
        let size = evaluator::dispatch::io_functions::pane_fixed_size(args)?;
        let w =
          evaluator::dispatch::io_functions::pane_size_component(&size[0])?;
        let h =
          evaluator::dispatch::io_functions::pane_size_component(&size[1])?;
        return Some((
          w,
          h,
          evaluator::dispatch::io_functions::pane_alignment(&args[1..]),
          evaluator::dispatch::io_functions::pane_overflow(&args[1..]),
        ));
      }
      _ => return None,
    }
  }
}

/// What the `Pane` found by [`pane_fixed_size`] holds: `expr` without that
/// `Pane` and the pass-through wrappers around it.
fn pane_content(expr: &syntax::Expr) -> &syntax::Expr {
  let mut current = expr;
  while let syntax::Expr::FunctionCall { name, args } = current
    && let Some(first) = args.first()
  {
    match name.as_str() {
      "Text" | "TraditionalForm" | "StandardForm" | "DisplayForm"
      | "Deploy" | "Item" => current = first,
      "Pane" => return first,
      _ => break,
    }
  }
  current
}

/// If `expr` is `Overlay[{…}]`, composite its items into the one stacked
/// picture a notebook shows and return `-Graphics-`.
///
/// Like `Grid`/`Column`/`Row`, `Overlay` stays symbolic through evaluation —
/// `Head[Overlay[…]]` is `Overlay`, and CLI mode keeps the
/// `Overlay[{-Graphics-, …}]` echo wolframscript prints. Only the visual
/// (notebook) display is the composed picture.
fn render_overlay_if_needed(expr: syntax::Expr) -> syntax::Expr {
  match &expr {
    syntax::Expr::FunctionCall { name, args }
      if name == "Overlay" && !args.is_empty() =>
    {
      // Pre-render display wrappers inside the items, so an item that is
      // itself a layout (a `Grid` of plots, say) is drawn rather than
      // written out as source.
      let mut new_args: Vec<syntax::Expr> = args.to_vec();
      if let syntax::Expr::List(items) = &args[0] {
        new_args[0] = syntax::Expr::List(
          items.iter().map(render_inline_display_wrapper).collect(),
        );
      }
      match functions::graphics::overlay_svg(&new_args) {
        Some(svg) => graphics_result(svg),
        None => expr,
      }
    }
    _ => expr,
  }
}

/// If `expr` is `Column[{…}]`, render it as an SVG column and return `-Graphics-`.
fn render_column_if_needed(expr: syntax::Expr) -> syntax::Expr {
  match &expr {
    syntax::Expr::FunctionCall { name, args }
      if name == "Column" && !args.is_empty() =>
    {
      if let Some(svg) = column_svg_with_rendered_items(args) {
        graphics_result(svg)
      } else {
        expr
      }
    }
    _ => expr,
  }
}

/// Pre-render display wrappers inside a `Column[…]`'s items (so e.g.
/// `Column[{"hi", TableForm[{{1,2},{3,4}}]}]` embeds actual graphics rather
/// than their textual echoes) and render the whole column as a vertical
/// SVG. `None` when the arguments don't form a renderable column.
/// The content a `Style[…]`/`Text[…]` wrapper shows (`expr` itself when it
/// is neither): a styled sized pane is still a sized pane.
fn styled_content(expr: &syntax::Expr) -> &syntax::Expr {
  match expr {
    syntax::Expr::FunctionCall { name, args }
      if (name == "Style" && !args.is_empty())
        || (name == "Text" && args.len() == 1) =>
    {
      styled_content(&args[0])
    }
    _ => expr,
  }
}

pub(crate) fn column_svg_with_rendered_items(
  args: &[syntax::Expr],
) -> Option<String> {
  // The column's alignment aligns the text of the items it pre-renders.
  functions::graphics::with_column_text_alignment(args, || {
    column_svg_with_aligned_items(args)
  })
}

fn column_svg_with_aligned_items(args: &[syntax::Expr]) -> Option<String> {
  // A `BaseStyle` reaches every item, nested layouts too, so it is pushed
  // onto the items before they are pre-rendered.
  if let Some(styled) =
    functions::graphics::base_style_pushed_args("Column", args)
  {
    return column_svg_with_rendered_items(&styled);
  }
  if let Some(shown) = functions::graphics::pane_selector_items_args(args) {
    return column_svg_with_rendered_items(&shown);
  }
  // A `Column` that is laid out as a one-column `Grid` (dividers, row
  // backgrounds, lines aligned on a character) leaves its items to the grid
  // renderer, which draws them itself and can still see what they show.
  if let Some(grid_args) = functions::graphics::column_as_grid_args(args) {
    return functions::graphics::grid_svg_with_gaps(&grid_args, &[]).ok();
  }
  // A `Column` is a container of its own: its automatically sized
  // pictures are drawn at the reduced size of a list, also when the
  // column is the whole displayed result (a notebook output or a
  // `Manipulate` pane) rather than nested in another layout.
  let multiplier = functions::container_layout::nested_image_size_multiplier(
    functions::container_layout::LIST_MULTIPLIER,
  );
  if functions::container_layout::image_size_multiplier() != multiplier {
    return functions::container_layout::with_image_size_multiplier(
      multiplier,
      || column_svg_with_rendered_items(args),
    );
  }
  // Text too wide for a fixed-width column is broken into lines before
  // the items are pre-rendered (which would freeze it as one long line).
  let mut new_args: Vec<syntax::Expr> =
    functions::graphics::wrap_fixed_width_column_text(args)
      .unwrap_or_else(|| args.to_vec());
  // Which items are text rather than pictures, told before drawing them
  // turns every one into a picture.
  let mut text_items: Option<Vec<functions::graphics::ColumnItemKind>> = None;
  if let syntax::Expr::List(items) = &new_args[0] {
    text_items = Some(
      items
        .iter()
        .map(|item| functions::graphics::ColumnItemKind {
          text: !matches!(
            item,
            syntax::Expr::Graphics { .. } | syntax::Expr::Image { .. }
          ) && !evaluator::lays_out_a_graphic(item)
            && pane_fixed_size(styled_content(item)).is_none()
            // A `Framed` box is drawn edge to edge — its frame is its
            // outline, with no blank line margin around it to take out
            // of an explicit spacing.
            && !functions::graphics::is_framed_box(item),
          text_line: functions::graphics::one_line_text_row(item),
          inset_column: functions::graphics::is_inset_text_column(item),
          plateless_button: functions::graphics::is_plateless_text_button(item),
        })
        .collect(),
    );
    // A picture the pass leaves as it was is drawn at the reduced size of
    // the container the column sits in (as the column's own layout does
    // for items it draws itself): the column treats pre-drawn items as
    // already sized.
    let new_items: Vec<syntax::Expr> = items
      .iter()
      .map(|item| {
        let rendered = render_inline_display_wrapper(item);
        // The column still places an `Item[…, opts]` by its own
        // `Alignment`, so the options stay on the drawn item.
        let rendered = match item {
          syntax::Expr::FunctionCall { name, args }
            if name == "Item"
              && args.len() > 1
              && !matches!(
                &rendered,
                syntax::Expr::FunctionCall { name, .. } if name == "Item"
              ) =>
          {
            let mut kept = vec![rendered];
            kept.extend(args[1..].iter().cloned());
            syntax::Expr::FunctionCall {
              name: "Item".to_string(),
              args: kept.into(),
            }
          }
          _ => rendered,
        };
        match (item, &rendered) {
          (
            syntax::Expr::Graphics { svg: before, .. },
            syntax::Expr::Graphics { svg: after, .. },
          ) if before == after => {
            match functions::container_layout::resized_graphic_svg(item) {
              Some(svg) => graphics_result(svg),
              None => rendered,
            }
          }
          _ => rendered,
        }
      })
      .collect();
    new_args[0] = syntax::Expr::List(new_items.into());
  }
  functions::graphics::column_to_svg_with_text_items(
    &new_args,
    text_items.as_deref(),
  )
}

/// `Style[Column[{…}], directives…]` / `Style[Row[{…}], …]` displays the
/// layout it wraps with the directives in force — a `Style` is inherited by
/// everything inside it, so `Style[Column[{…}], 65, Hue[c]]` is a large
/// colored column, not a column at the default size. Distributing the
/// directives over the items is what lets the layout renderers, which read
/// each item's own `Style`, apply them. (`Grid`/`TextGrid` take a different
/// route below: they have their own styled path in `render_grid_if_needed`,
/// which colors frames and dividers too, not only cells — distributing
/// directives over the cells first would hide that, and would wrap span
/// placeholders like `SpanFromLeft` in a `Style` they aren't recognized
/// through.)
fn render_styled_layout_if_needed(expr: syntax::Expr) -> syntax::Expr {
  let syntax::Expr::FunctionCall { name, args } = &expr else {
    return expr;
  };
  if !functions::graphics::is_style_wrapper(name) || args.len() < 2 {
    return expr;
  }
  // `Style[Text[Row[…]], 16]`: the `Text` adds the proportional text face
  // to the directives, nearest the layout.
  if let Some((layout, directives)) =
    functions::graphics::text_layout_face(&args[0])
    && !matches!(layout, syntax::Expr::String(_))
  {
    let mut styled = vec![layout.clone()];
    styled.extend(args[1..].iter().cloned());
    styled.extend(directives);
    return render_styled_layout_if_needed(syntax::Expr::FunctionCall {
      name: name.clone(),
      args: styled.into(),
    });
  }
  // Look through pass-through display wrappers (`Text[…]`, `Pane[…]`, …) to
  // find the Column/Row/Grid underneath — a Demonstration's Manipulate body
  // commonly styles the whole display as `Style[Text[Column[{…}]], size]`,
  // not a bare `Style[Column[{…}], size]`. Without this the Style wrapper
  // never matched, so neither this pass nor the plain Column/Row/Grid passes
  // below recognized the expression, and the entire body fell back to its
  // unevaluated text echo instead of rendering at all.
  let inner = unwrap_display_pass_through(&args[0]);
  let inner_name = match &inner {
    syntax::Expr::FunctionCall {
      name: inner_name, ..
    } => inner_name.as_str(),
    _ => return expr,
  };
  if !matches!(
    inner_name,
    "Column" | "Row" | "Grid" | "TextGrid" | "Dynamic" | "Labeled" | "Framed"
  ) {
    return expr;
  }
  let rendered = match inner_name {
    // `Style[Framed[…], directives…]` draws the frame around the styled
    // content.
    "Framed" => {
      let Some(styled) =
        functions::graphics::style_pushed_into_layout(&inner, &args[1..])
      else {
        return expr;
      };
      render_framed_if_needed(styled)
    }
    // `Style[Labeled[content, caption, pos…], directives…]` — the directives
    // set the font of the content and of its caption alike.
    "Labeled" => {
      let syntax::Expr::FunctionCall {
        args: labeled_args, ..
      } = &inner
      else {
        return expr;
      };
      if labeled_args.len() < 2 {
        return expr;
      }
      let style_of = |e: &syntax::Expr| syntax::Expr::FunctionCall {
        name: "Style".to_string(),
        args: std::iter::once(e.clone())
          .chain(args[1..].iter().cloned())
          .collect::<Vec<_>>()
          .into(),
      };
      let mut new_args = labeled_args.to_vec();
      new_args[0] = style_of(&labeled_args[0]);
      new_args[1] = style_of(&labeled_args[1]);
      render_labeled_if_needed(syntax::Expr::FunctionCall {
        name: "Labeled".to_string(),
        args: new_args.into(),
      })
    }
    "Column" | "Row" => {
      let Some(styled) =
        functions::graphics::style_pushed_into_layout(&inner, &args[1..])
      else {
        return expr;
      };
      // A `Column` laid out as a one-column `Grid` (row backgrounds,
      // dividers) comes back as that `Grid`, styled through its
      // `BaseStyle`, so it is drawn by the grid renderer.
      match &styled {
        syntax::Expr::FunctionCall { name, .. } if name == "Grid" => {
          render_grid_if_needed(styled)
        }
        _ if inner_name == "Column" => render_column_if_needed(styled),
        _ => render_row_if_needed(styled),
      }
    }
    // `Style[Dynamic[…], directives…]` — a Demonstration idiom that styles
    // (or, as with `DynamicEvaluationTimeout`, merely annotates) a live
    // display rather than a static layout. The directives carry no visual
    // meaning for an already-rendered graphic, so releasing the `Dynamic`
    // hold and dropping them is the same trade `render_event_handler_if_needed`
    // makes for the event rules it wraps.
    // Releasing the `Dynamic` hold only gets as far as a symbolic
    // `Graphics[…]`/`Image[…]` call — same as the top-level pipeline, it
    // still needs a render pass to turn that into the drawn picture.
    "Dynamic" => render_graphics_fc_if_needed(render_dynamic_if_needed(inner)),
    // Rebuild `Style[inner, directives…]` (with the outer wrappers now
    // stripped) rather than pushing the directives into each cell, so this
    // hits the same `Style[Grid[…], …]` arm of `render_grid_if_needed` a
    // bare (unwrapped) styled Grid already takes.
    _ => {
      let restyled = syntax::Expr::FunctionCall {
        name: "Style".to_string(),
        args: std::iter::once(inner)
          .chain(args[1..].iter().cloned())
          .collect::<Vec<_>>()
          .into(),
      };
      render_grid_if_needed(restyled)
    }
  };
  if matches!(
    rendered,
    syntax::Expr::Graphics { .. } | syntax::Expr::Image { .. }
  ) {
    rendered
  } else {
    expr
  }
}

/// If `expr` is `Row[{…}]` or `Row[{…}, sep]`, render as a horizontal SVG row.
fn render_row_if_needed(expr: syntax::Expr) -> syntax::Expr {
  match &expr {
    syntax::Expr::FunctionCall { name, args }
      if name == "Row" && !args.is_empty() =>
    {
      if let Some(svg) = row_svg_with_rendered_items(args) {
        graphics_result(svg)
      } else {
        expr
      }
    }
    _ => expr,
  }
}

/// Pre-render display wrappers inside a `Row[…]`'s items (so e.g.
/// `Row[{Graphics[…], Framed[x]}]` embeds actual graphics rather than
/// their textual echoes) and render the whole row as a horizontal SVG.
/// `None` when the arguments don't form a renderable row.
pub(crate) fn row_svg_with_rendered_items(
  args: &[syntax::Expr],
) -> Option<String> {
  if let Some(styled) = functions::graphics::base_style_pushed_args("Row", args)
  {
    return row_svg_with_rendered_items(&styled);
  }
  if let Some(shown) = functions::graphics::pane_selector_items_args(args) {
    return row_svg_with_rendered_items(&shown);
  }
  // A `Row` is a container of its own: its automatically sized pictures
  // are drawn at the reduced size it gives them, also when it is an item
  // of another layout whose items are drawn beforehand (a `Column` with
  // options), as the export path does.
  // A row given an `ImageSize` fits its pictures into that box instead,
  // from the size they have on their own.
  let boxed = args[1..].iter().any(|a| {
    matches!(a, syntax::Expr::Rule { pattern, .. }
      if matches!(pattern.as_ref(), syntax::Expr::Identifier(n) if n == "ImageSize"))
  });
  let multiplier = if boxed {
    Some(1.0)
  } else {
    evaluator::layout_image_size_multiplier("Row", args)
      .map(functions::container_layout::nested_image_size_multiplier)
  };
  if let Some(m) = multiplier
    && m != functions::container_layout::image_size_multiplier()
  {
    return functions::container_layout::with_image_size_multiplier(m, || {
      row_svg_with_rendered_items(args)
    });
  }
  let mut new_args: Vec<syntax::Expr> = args.to_vec();
  if let syntax::Expr::List(items) = &args[0] {
    // A product with a line-breaking string factor flows into the row
    // factor by factor, so expand it before its factors are pre-rendered.
    let new_items: Vec<syntax::Expr> = items
      .iter()
      .flat_map(|i| {
        functions::graphics::times_flow_factors(i)
          .unwrap_or_else(|| vec![i.clone()])
      })
      .map(|i| {
        let rendered = render_inline_display_wrapper(&i);
        // A picture the pass leaves as it was is drawn at the reduced
        // size of the row: the row layout takes its pictures as sized.
        match (&i, &rendered) {
          (
            syntax::Expr::Graphics { svg: before, .. },
            syntax::Expr::Graphics { svg: after, .. },
          ) if before == after => {
            functions::container_layout::resized_graphic_svg(&i)
              .map_or(rendered, graphics_result)
          }
          _ => rendered,
        }
      })
      .collect();
    new_args[0] = syntax::Expr::List(new_items.into());
  }
  functions::graphics::row_to_svg(&new_args)
}

/// If `expr` is a `Framed[expr]` call, render it as an SVG box with a border
/// and return `-Graphics-`. If the expression is a list containing any
/// `Framed` elements, render the whole list as a Row-like Grid so all
/// elements appear together in a single graphical output.
/// Whether a top-level `Panel[Text[…], opts…]` is drawn as a box. A panel of
/// plain content (a table, a picture) or one with a caption is left to the
/// other renderers, which compose those.
fn panel_of_text_is_box(args: &[syntax::Expr]) -> bool {
  matches!(
    args.first(),
    Some(syntax::Expr::FunctionCall { name, .. }) if name == "Text"
  ) && args[1..].iter().all(|a| {
    matches!(
      a,
      syntax::Expr::Rule { .. } | syntax::Expr::RuleDelayed { .. }
    )
  })
}

/// Whether a `Panel`'s content draws a picture somewhere inside it — a
/// graphic, a plot or a drawn control (`Panel[Column[{text, Grid[{{
/// EventHandler[Dynamic@Show[…], …], …}}]}]]`, the shape of a
/// Demonstration's whole Manipulate body). The panel is then drawn as its
/// gray box around that content; a panel of plain text or a plain table
/// stays selectable text.
fn panel_holds_picture(args: &[syntax::Expr]) -> bool {
  args.first().is_some_and(holds_layout_graphic)
}

/// In visual (notebook) display mode, `Panel[content, Style[caption, …],
/// opts…]` displays as a gray box holding the styled caption above the
/// content — the shape of a Demonstration's `Manipulate` body that lists
/// computed values under a heading. The styled caption is what marks the
/// panel as a picture, as a `Text` caption does; a bare string caption
/// leaves a plain list or table as selectable text.
fn render_captioned_panel_if_needed(expr: syntax::Expr) -> syntax::Expr {
  let syntax::Expr::FunctionCall { name, args } = &expr else {
    return expr;
  };
  if name != "Panel" || args.len() < 2 {
    return expr;
  }
  let styled_caption = matches!(
    &args[1],
    syntax::Expr::FunctionCall { name, .. }
      if functions::graphics::is_style_wrapper(name)
  );
  let is_option = |a: &syntax::Expr| {
    matches!(
      a,
      syntax::Expr::Rule { .. } | syntax::Expr::RuleDelayed { .. }
    )
  };
  // An explicit position (`Panel[content, label, Bottom]`, or a list of
  // labels with a list of positions) places each label above or below the
  // content; any other side is left to the plain panel.
  let position_spec = args.get(2).filter(|a| !is_option(a));
  let side_of = |pos: &syntax::Expr| match pos {
    syntax::Expr::Identifier(n) if n == "Top" || n == "Bottom" => {
      Some(n == "Top")
    }
    _ => None,
  };
  let mut labels: Vec<(bool, syntax::Expr)> = Vec::new();
  match (&args[1], position_spec) {
    (syntax::Expr::List(ls), Some(syntax::Expr::List(ps)))
      if ls.len() == ps.len() =>
    {
      for (l, p) in ls.iter().zip(ps.iter()) {
        let Some(top) = side_of(p) else {
          return expr.clone();
        };
        labels.push((top, l.clone()));
      }
    }
    (label, Some(pos)) => {
      let Some(top) = side_of(pos) else {
        return expr.clone();
      };
      labels.push((top, label.clone()));
    }
    (label, None) => labels.push((true, label.clone())),
  }
  let options_from = if position_spec.is_some() { 3 } else { 2 };
  let only_options = args[options_from..].iter().all(is_option);
  if (!styled_caption && position_spec.is_none()) || !only_options {
    return expr.clone();
  }
  // A sized `Pane` around a plain list re-flows the list's text to the
  // pane width; the pipeline clips what a fixed-size pane cannot show.
  let mut held = args[0].clone();
  if let syntax::Expr::FunctionCall {
    name: pane,
    args: pane_args,
  } = &held
    && pane == "Pane"
    && pane_args.len() >= 2
    && let syntax::Expr::List(_) = &pane_args[0]
  {
    let mut flowed = pane_args.to_vec();
    let mut pieces = Vec::new();
    list_flow_pieces(&pane_args[0], &mut pieces);
    flowed[0] = syntax::Expr::FunctionCall {
      name: "Row".to_string(),
      args: vec![syntax::Expr::List(pieces.into())].into(),
    };
    held = syntax::Expr::FunctionCall {
      name: "Pane".to_string(),
      args: flowed.into(),
    };
  }
  let content = match render_visual_display_pipeline(&held) {
    drawn @ syntax::Expr::Graphics { .. } => drawn,
    _ => functions::graphics::unwrap_display_wrappers(&args[0]),
  };
  let mut rows: Vec<syntax::Expr> = Vec::new();
  rows.extend(
    labels
      .iter()
      .filter(|(top, _)| *top)
      .map(|(_, l)| l.clone()),
  );
  rows.push(content);
  rows.extend(
    labels
      .iter()
      .filter(|(top, _)| !*top)
      .map(|(_, l)| l.clone()),
  );
  let stacked = syntax::Expr::FunctionCall {
    name: "Column".to_string(),
    args: vec![syntax::Expr::List(rows.into())].into(),
  };
  let mut panel_args = vec![stacked];
  panel_args.extend(args[options_from..].iter().cloned());
  match functions::graphics::panel_to_svg(&panel_args) {
    Some(svg) => graphics_result(svg),
    None => expr,
  }
}

/// The pieces of `Row` text that a list re-flowed to a pane's width is laid
/// out as: the list's InputForm text, except that each `Style[item, dirs…]`
/// element keeps its directives around its own text, so a styled element
/// (`Style[{3, 4, 5}, Gray, Underlined]`) shows its text in that style rather
/// than as the literal `Style[…]` call. Adjacent plain text is merged.
fn list_flow_pieces(expr: &syntax::Expr, out: &mut Vec<syntax::Expr>) {
  fn push_text(out: &mut Vec<syntax::Expr>, text: &str) {
    if let Some(syntax::Expr::String(last)) = out.last_mut() {
      last.push_str(text);
    } else {
      out.push(syntax::Expr::String(text.to_string()));
    }
  }
  match expr {
    syntax::Expr::List(items) => {
      push_text(out, "{");
      for (i, item) in items.iter().enumerate() {
        if i > 0 {
          push_text(out, ", ");
        }
        list_flow_pieces(item, out);
      }
      push_text(out, "}");
    }
    syntax::Expr::FunctionCall { name, args }
      if name == "Style" && args.len() >= 2 =>
    {
      let mut inner = Vec::new();
      list_flow_pieces(&args[0], &mut inner);
      let body = match <[syntax::Expr; 1]>::try_from(inner) {
        Ok([single @ syntax::Expr::String(_)]) => single,
        Ok([single]) => syntax::Expr::FunctionCall {
          name: "Row".to_string(),
          args: vec![syntax::Expr::List(vec![single].into())].into(),
        },
        Err(pieces) => syntax::Expr::FunctionCall {
          name: "Row".to_string(),
          args: vec![syntax::Expr::List(pieces.into())].into(),
        },
      };
      let mut styled = vec![body];
      styled.extend(args[1..].iter().cloned());
      out.push(syntax::Expr::FunctionCall {
        name: "Style".to_string(),
        args: styled.into(),
      });
    }
    other => push_text(out, &syntax::expr_to_string(other)),
  }
}

fn render_framed_if_needed(expr: syntax::Expr) -> syntax::Expr {
  match &expr {
    syntax::Expr::FunctionCall { name, args }
      if (name == "Framed" && !args.is_empty())
        || (name == "Panel"
          && (panel_of_text_is_box(args) || panel_holds_picture(args))) =>
    {
      let svg = if name == "Panel" {
        functions::graphics::panel_to_svg(args)
      } else {
        functions::graphics::framed_to_svg(args)
      };
      if let Some(svg) = svg {
        graphics_result(svg)
      } else {
        expr
      }
    }
    syntax::Expr::List(items) if items.iter().any(contains_framed) => {
      // Render the whole list as a Row-style SVG so all items
      // (text and Framed) appear together in one graphic.
      if let Some(svg) = functions::graphics::row_with_framed_to_svg(items) {
        graphics_result(svg)
      } else {
        expr
      }
    }
    _ => expr,
  }
}

/// In visual (notebook) display mode, `Rotate[g, θ]` / `Rotate[g, θ, {x,
/// y}]` displays as the whole picture `g` rotated by `θ` radians (and
/// `Rotate[text, θ]` as the typeset text, turned) — the
/// shape an animated Demonstration's `Manipulate` body evaluates to for a
/// spinning picture, e.g. `Rotate[Graphics[…], 2 Pi t]`. Without this a
/// Manipulate body that rotates its whole picture showed only the
/// textual echo of the call, with the picture itself blanked out.
fn render_rotate_if_needed(expr: syntax::Expr) -> syntax::Expr {
  match &expr {
    syntax::Expr::FunctionCall { name, args }
      if evaluator::dispatch::io_functions::is_display_rotate(name, args) =>
    {
      let svg = evaluator::dispatch::io_functions::rotate_graphic_svg(
        &args[0],
        &args[1..],
      );
      if svg.starts_with("<svg") {
        graphics_result(svg)
      } else {
        expr
      }
    }
    _ => expr,
  }
}

/// Check if an expression is or contains a Framed call.
fn contains_framed(expr: &syntax::Expr) -> bool {
  match expr {
    syntax::Expr::FunctionCall { name, .. }
      if matches!(name.as_str(), "Framed" | "Panel") =>
    {
      true
    }
    syntax::Expr::List(items) => items.iter().any(contains_framed),
    _ => false,
  }
}

/// If `expr` is a `Highlighted[expr]` (or `Highlighted[expr, color]`) call,
/// render it as an SVG box with a colored background and return `-Graphics-`.
/// If the expression is a list containing any `Highlighted` elements, render
/// the whole list as a Row-like layout so all elements appear together.
fn render_highlighted_if_needed(expr: syntax::Expr) -> syntax::Expr {
  match &expr {
    syntax::Expr::FunctionCall { name, args }
      if name == "Highlighted" && !args.is_empty() =>
    {
      if let Some(svg) = functions::graphics::highlighted_to_svg(args) {
        graphics_result(svg)
      } else {
        expr
      }
    }
    syntax::Expr::List(items) if items.iter().any(contains_highlighted) => {
      if let Some(svg) = functions::graphics::row_with_framed_to_svg(items) {
        graphics_result(svg)
      } else {
        expr
      }
    }
    _ => expr,
  }
}

/// Check if an expression is or contains a Highlighted call.
fn contains_highlighted(expr: &syntax::Expr) -> bool {
  match expr {
    syntax::Expr::FunctionCall { name, .. } if name == "Highlighted" => true,
    syntax::Expr::List(items) => items.iter().any(contains_highlighted),
    _ => false,
  }
}

/// If `expr` is `TreeForm[...]`, render it as a tree diagram graphic.
fn render_treeform_if_needed(expr: syntax::Expr) -> syntax::Expr {
  match &expr {
    syntax::Expr::FunctionCall { name, args }
      if name == "TreeForm" && !args.is_empty() =>
    {
      match functions::tree_form::tree_form_ast(args) {
        Ok(result) => result,
        Err(_) => expr,
      }
    }
    syntax::Expr::FunctionCall { name, args }
      if name == "Tree" && args.len() >= 2 =>
    {
      functions::tree_form::tree_object_ast(args).unwrap_or(expr)
    }
    _ => expr,
  }
}

/// If `expr` is a top-level `PolarCurve[…]` or `FilledPolarCurve[…]` call,
/// render it as a Graphics SVG (visual mode only — the CLI keeps the
/// symbolic form to match wolframscript). Invalid curve arguments stay
/// symbolic.
fn render_polar_curve_if_needed(expr: syntax::Expr) -> syntax::Expr {
  match &expr {
    syntax::Expr::FunctionCall { name, args }
      if (name == "PolarCurve" || name == "FilledPolarCurve")
        && !args.is_empty() =>
    {
      functions::graphics::polar_curve_to_graphics(name, args).unwrap_or(expr)
    }
    _ => expr,
  }
}

/// If `expr` is an unevaluated `Graphics[{...}]` or `Graphics3D[{...}]`
/// FunctionCall (e.g. returned by VoronoiMesh), render it to SVG.
/// Also recurses into lists and wrapper forms so that e.g. `{Graphics[...], Graphics[...]}`
/// and `TableForm[{Graphics[...], ...}]` are rendered correctly.
fn render_graphics_fc_if_needed(expr: syntax::Expr) -> syntax::Expr {
  match &expr {
    syntax::Expr::FunctionCall { name, args }
      if name == "Graphics" && !args.is_empty() =>
    {
      // Inside a layout an automatically sized picture takes the layout's
      // reduced `ImageSize`; what it holds is drawn at its own size.
      let sized = functions::container_layout::symbolic_graphics_args(args);
      // (Evaluated already: its messages are not repeated.)
      if let Ok(rendered) =
        functions::container_layout::with_image_size_multiplier(1.0, || {
          quietly(|| {
            functions::graphics::graphics_ast(sized.as_deref().unwrap_or(args))
          })
        })
      {
        rendered
      } else {
        expr
      }
    }
    syntax::Expr::FunctionCall { name, args }
      if name == "Graphics3D" && !args.is_empty() =>
    {
      let sized = functions::container_layout::symbolic_graphics_args(args);
      if let Ok(rendered) =
        functions::container_layout::with_image_size_multiplier(1.0, || {
          quietly(|| {
            functions::plot3d::graphics3d_ast(sized.as_deref().unwrap_or(args))
          })
        })
      {
        rendered
      } else {
        expr
      }
    }
    syntax::Expr::FunctionCall { name, args }
      if name == "Graph" && args.len() >= 2 =>
    {
      // wolframscript summarizes Graph as `Graph[<n>, <m>]` instead of
      // the `-Graphics-` placeholder. Render the SVG (so jupyter/HTML
      // surfaces still get it via capture_graphics) but keep the Expr
      // as the original FunctionCall so expr_to_string can print the
      // summary. ExportString[Graph[…], "SVG"] re-invokes graph_ast
      // directly, so it does not depend on this auto-render step.
      if let Ok(rendered) = functions::graph::graph_ast(args)
        && let syntax::Expr::Graphics { ref svg, .. } = rendered
      {
        capture_graphics(svg);
      }
      expr
    }
    syntax::Expr::FunctionCall { name, .. } if name == "Graph3D" => {
      // Like `Graph`: the picture is captured for the graphical surfaces
      // and the expression keeps its textual echo.
      if let Some(syntax::Expr::Graphics { ref svg, .. }) =
        functions::graph::graph3d_render(&expr)
      {
        capture_graphics(svg);
      }
      expr
    }
    syntax::Expr::FunctionCall { name, args }
      if name == "Region" && !args.is_empty() =>
    {
      // Region[reg, opts…] displays as a plot of the region (embedding
      // dimension 2 or 3), like in Wolfram notebooks. Unsupported or
      // symbolic regions keep the textual Region[…] echo.
      if let Some(rendered) = functions::region::region_to_graphics(args) {
        rendered
      } else {
        expr
      }
    }
    syntax::Expr::FunctionCall { name, args }
      if (name == "MeshRegion" || name == "BoundaryMeshRegion")
        && args.len() >= 2 =>
    {
      // Render the mesh as a picture (e.g. from VoronoiMesh, or a
      // ConvexHullMesh's BoundaryMeshRegion, which also carries a Method
      // option and so has more than 2 args). A 3D mesh goes through the
      // ordinary Graphics3D pipeline for its lighting and Show/Part support;
      // a 2D one uses the flat mesh renderer.
      let is_3d_mesh = matches!(&args[0], syntax::Expr::List(items)
        if items.first().is_some_and(|v| matches!(v, syntax::Expr::List(c) if c.len() == 3)));
      if is_3d_mesh {
        functions::graphics::mesh_region_to_graphics3d(
          &args[0],
          &args[1],
          &args[2..],
        )
        .unwrap_or(expr)
      } else if let Some(svg) = functions::graphics::mesh_region_2d_svg(&expr) {
        capture_graphics(&svg);
        // Adding pictures for boundary and triangular meshes must preserve
        // their exact constructor text in the terminal. Polygon meshes
        // retain their established Graphics display representation.
        let polygon_cells = match &args[1] {
          syntax::Expr::FunctionCall { name, .. } => name == "Polygon",
          syntax::Expr::List(cells) => cells.iter().any(|c| {
            matches!(c,
            syntax::Expr::FunctionCall { name, .. } if name == "Polygon")
          }),
          _ => false,
        };
        if !polygon_cells {
          return expr;
        }

        syntax::Expr::Graphics {
          svg,
          is_3d: false,
          source: None,
          head: None,
          structure: None,
        }
      } else {
        expr
      }
    }
    syntax::Expr::List(items) => {
      let new_items: Vec<syntax::Expr> = items
        .iter()
        .cloned()
        .map(render_graphics_fc_if_needed)
        .collect();
      syntax::Expr::List(new_items.into())
    }
    syntax::Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "TableForm"
          | "MatrixForm"
          | "Column"
          | "Row"
          | "Style"
          | "MathMLForm"
          | "StandardForm"
          | "InputForm"
          | "OutputForm"
          | "Plus"
          | "Times"
          | "Power"
      ) =>
    {
      let new_args: Vec<syntax::Expr> = args
        .iter()
        .cloned()
        .map(render_graphics_fc_if_needed)
        .collect();
      syntax::Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      }
    }
    // Arithmetic BinaryOps (Plus, Times, Power, etc.) can carry a
    // Graphics[...] FunctionCall as a child — wolframscript still
    // summarizes that inner graphic as `-Graphics-`, so recurse.
    syntax::Expr::BinaryOp { op, left, right } => helpers::binop(
      *op,
      render_graphics_fc_if_needed(*left.clone()),
      render_graphics_fc_if_needed(*right.clone()),
    ),
    syntax::Expr::UnaryOp { op, operand } => syntax::Expr::UnaryOp {
      op: *op,
      operand: Box::new(render_graphics_fc_if_needed(*operand.clone())),
    },
    _ => expr,
  }
}

/// Render a layout wrapper that has a picture inside it — `Grid`, `Column`,
/// `Row`, `Labeled`, `Pane` and the panes built on them — as the single
/// composed picture a notebook shows, rather than leaving the caller to
/// pick one of the captured sub-pictures.
///
/// `None` for anything that is not such a layout, for a layout with no
/// picture in it (a `Grid` of strings already lays out correctly as
/// typeset text), and for a picture that is *already* one graphic —
/// re-rendering that would only round-trip what was captured.
fn composed_layout_svg(expr: &syntax::Expr) -> Option<String> {
  let syntax::Expr::FunctionCall { name, .. } = expr else {
    return None;
  };
  if !matches!(
    name.as_str(),
    "Grid"
      | "Column"
      | "Row"
      | "Labeled"
      | "Legended"
      | "Overlay"
      | "Pane"
      | "Item"
      | "ClickPane"
  ) {
    return None;
  }
  if !evaluator::lays_out_a_graphic(expr) {
    return None;
  }
  // A legend around a single picture is already one graphic: it keeps its
  // own display (and its symbolic echo), only a legend around a *layout*
  // of pictures needs composing.
  if let syntax::Expr::FunctionCall { name, args } = expr
    && name == "Legended"
    && args.first().is_none_or(|g| {
      matches!(
        g,
        syntax::Expr::Graphics { .. } | syntax::Expr::Image { .. }
      )
    })
  {
    return None;
  }
  let svg = evaluator::expr_to_svg(expr);
  svg.starts_with("<svg").then_some(svg)
}

/// The picture of a `Legended[graphic, legend]` around a single graphic
/// whose legend can be drawn: the graphic with the legend set beside it.
/// `None` when there is no such legend to add.
fn legended_picture_svg(expr: &syntax::Expr) -> Option<String> {
  let syntax::Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "Legended" || args.len() != 2 {
    return None;
  }
  let syntax::Expr::Graphics { svg: plot, .. } = &args[0] else {
    return None;
  };
  let svg = evaluator::expr_to_svg(expr);
  (svg.starts_with("<svg") && svg != *plot).then_some(svg)
}

/// The typeset formula of arithmetic that has a picture among its operands
/// (`g^2`, `2 g`, `1 + g`, `x g^2`): the picture drawn inline with the
/// operators, coefficients and exponents around it. `None` for anything
/// else, and when the picture has no boxes to be typeset from.
fn picture_formula_svg(expr: &syntax::Expr) -> Option<String> {
  fn is_picture(expr: &syntax::Expr) -> bool {
    match expr {
      syntax::Expr::Graphics { .. } => true,
      syntax::Expr::FunctionCall { name, args } => {
        (name == "Graphics" || name == "Graphics3D") && !args.is_empty()
      }
      _ => false,
    }
  }
  fn holds_picture(expr: &syntax::Expr) -> bool {
    let operand = |a: &syntax::Expr| is_picture(a) || holds_picture(a);
    match expr {
      syntax::Expr::FunctionCall { name, args } => {
        matches!(name.as_str(), "Plus" | "Times" | "Power")
          && args.len() >= 2
          && args.iter().any(operand)
      }
      syntax::Expr::BinaryOp { op, left, right } => {
        matches!(
          op,
          syntax::BinaryOperator::Plus
            | syntax::BinaryOperator::Minus
            | syntax::BinaryOperator::Times
            | syntax::BinaryOperator::Divide
            | syntax::BinaryOperator::Power
        ) && (operand(left) || operand(right))
      }
      _ => false,
    }
  }
  if !holds_picture(expr) {
    return None;
  }
  let svg = evaluator::expr_to_svg(expr);
  // A picture set among the boxes is nested in the formula's own SVG; one
  // that could not be typeset leaves only its `-Graphics-` text.
  (svg.starts_with("<svg") && svg.matches("<svg").count() >= 2).then_some(svg)
}

/// The SVG an already-evaluated graphics item carries on itself — from
/// `Expr::Graphics { svg, .. }`, peeling a `Style[…]` wrapper first. `None`
/// for the bare `-Graphics-`/`-Image-` text placeholder, which carries no
/// data of its own.
fn item_embedded_svg(expr: &syntax::Expr) -> Option<String> {
  match expr {
    syntax::Expr::Graphics { svg, .. } => Some(svg.clone()),
    syntax::Expr::FunctionCall { name, args }
      if name == "Style" && !args.is_empty() =>
    {
      item_embedded_svg(&args[0])
    }
    _ => None,
  }
}

/// If the result is a list (1D, 2D, or 3D) of `-Graphics-` items,
/// or a `TableForm` wrapping such a list, combine captured SVGs into a grid.
fn render_graphics_list_if_needed(expr: syntax::Expr) -> syntax::Expr {
  // Unwrap TableForm[list] or MathMLForm[TableForm[list]] etc.
  let has_tableform = has_form_wrapper(&expr, "TableForm");
  let inner = unwrap_form_wrappers(&expr);

  // NB: an empty buffer does *not* mean there's nothing to combine — a
  // Woxi Studio Manipulate runs its `Initialization` and body as separate
  // `interpret_with_stdout` calls (each starting with a fresh, empty
  // buffer), so a body that merely returns an already-built value (e.g.
  // `pickShow[choice]` handing back a `TableForm[{panelA, panelB}, …]`
  // assembled during Initialization) triggers no new graphics-producing
  // calls at all — the items below carry their own embedded SVGs instead
  // (see `item_embedded_svg`) and don't need the buffer. Only the
  // positional-slice fallbacks further down actually require it, and they
  // already guard their own use of `all_svgs`.
  let all_svgs = get_all_captured_graphics();

  // A layout that holds pictures — `Grid[{{plot1, plot2}, …}]`, a `Column`
  // of them, a `Pane` around either — is one picture in a notebook, laid
  // out cell by cell. Without this the captured-graphics buffer only ever
  // reports its *last* entry, so a Manipulate body that arranges several
  // plots in a grid (the standard Demonstrations panel) showed a single
  // one of them and dropped the rest.
  if let Some(composed) = composed_layout_svg(inner) {
    clear_captured_graphics();
    return graphics_result(composed);
  }
  // A legend around a single picture keeps its symbolic echo
  // (`Legended[-Graphics-, …]`), but the picture a notebook shows is the
  // plot with its legend set beside or below it.
  if let Some(svg) = legended_picture_svg(inner) {
    clear_captured_graphics();
    capture_graphics(&text_in_view(svg));
    return expr;
  }

  // Arithmetic on a picture — `g^2`, `2 g`, `1 + g` — is a formula with the
  // picture as an operand; the picture alone would drop the rest of it.
  if let Some(svg) = picture_formula_svg(inner) {
    clear_captured_graphics();
    capture_graphics(&svg);
    return expr;
  }

  // A list (or nested lists) of pictures that carry their own renderings is
  // set as a notebook shows it: `{g1, g2, …}` with each picture drawn at
  // the reduced size a list gives it.
  if !has_tableform
    && let Some(svg) = crate::evaluator::graphics_list_layout_svg(inner)
  {
    clear_captured_graphics();
    return graphics_result(svg);
  }

  // 1D list of Graphics
  if let syntax::Expr::List(items) = inner {
    if items.iter().all(is_graphics_placeholder) && items.len() > 1 {
      // Each item's own embedded SVG is authoritative when present. The
      // shared capture buffer accumulates every graphic created during the
      // whole statement sequence (e.g. every intermediate assignment in an
      // Initialization block), and an earlier statement that itself
      // combined-and-cleared a graphics list (a nested TableForm assigned
      // to its own variable, say) leaves the buffer's tail no longer
      // aligned with these items — so a positional "last N" slice of it
      // can silently pick up stale entries. Only fall back to that
      // heuristic when an item is a bare `-Graphics-`/`-Image-`
      // placeholder with no SVG of its own.
      let row = items
        .iter()
        .map(item_embedded_svg)
        .collect::<Option<Vec<String>>>()
        .or_else(|| {
          (items.len() <= all_svgs.len()).then(|| {
            // Take the last N SVGs (they correspond to the list items)
            let start = all_svgs.len() - items.len();
            all_svgs[start..].to_vec()
          })
        });
      if let Some(row) = row
        && let Some(combined) = functions::container_layout::list_layout_svg(
          row
            .into_iter()
            .map(functions::container_layout::ListCell::Picture)
            .collect(),
        )
      {
        // Clear and re-capture with the combined SVG
        clear_captured_graphics();
        return graphics_result(combined);
      }
    }

    // 2D list: list of lists of Graphics
    if items.iter().all(|e| {
      if let syntax::Expr::List(inner) = e {
        inner.iter().all(is_graphics_placeholder) && !inner.is_empty()
      } else {
        false
      }
    }) && !items.is_empty()
    {
      let total_cells: usize = items
        .iter()
        .map(|e| {
          if let syntax::Expr::List(inner) = e {
            inner.len()
          } else {
            0
          }
        })
        .sum();
      // Prefer each item's own embedded SVG (see the 1D case above for why
      // the shared capture buffer's positional tail can be stale); fall
      // back to the buffer heuristic only when some item has no SVG of its
      // own.
      let rows = items
        .iter()
        .map(|item| match item {
          syntax::Expr::List(inner) => inner
            .iter()
            .map(item_embedded_svg)
            .collect::<Option<Vec<_>>>(),
          _ => None,
        })
        .collect::<Option<Vec<Vec<String>>>>()
        .or_else(|| {
          (total_cells <= all_svgs.len()).then(|| {
            let start = all_svgs.len() - total_cells;
            let mut offset = start;
            let mut rows: Vec<Vec<String>> = Vec::new();
            for item in items {
              if let syntax::Expr::List(inner) = item {
                let row: Vec<String> =
                  all_svgs[offset..offset + inner.len()].to_vec();
                offset += inner.len();
                rows.push(row);
              }
            }
            rows
          })
        });
      if let Some(rows) = rows
        && let Some(combined) =
          functions::graphics::combine_graphics_svgs(&rows)
      {
        clear_captured_graphics();
        return graphics_result(combined);
      }
    }

    // 3D list: list of lists of lists of Graphics
    // Structure: items[dim1][dim2][dim3]
    if items.iter().all(|e| {
      if let syntax::Expr::List(rows) = e {
        rows.iter().all(|r| {
          if let syntax::Expr::List(cols) = r {
            cols.iter().all(is_graphics_placeholder) && !cols.is_empty()
          } else {
            false
          }
        }) && !rows.is_empty()
      } else {
        false
      }
    }) && !items.is_empty()
    {
      let total_cells: usize = items
        .iter()
        .map(|e| {
          if let syntax::Expr::List(rows) = e {
            rows
              .iter()
              .map(|r| {
                if let syntax::Expr::List(cols) = r {
                  cols.len()
                } else {
                  0
                }
              })
              .sum()
          } else {
            0
          }
        })
        .sum();
      if total_cells <= all_svgs.len() {
        let start = all_svgs.len() - total_cells;

        // Collect SVGs into 3D structure [dim1][dim2][dim3]
        let mut offset = start;
        let mut svg_3d: Vec<Vec<Vec<String>>> = Vec::new();
        for item in items {
          if let syntax::Expr::List(inner_rows) = item {
            let mut block: Vec<Vec<String>> = Vec::new();
            for r in inner_rows {
              if let syntax::Expr::List(cols) = r {
                let mut row_svgs: Vec<String> = Vec::new();
                for _ in cols {
                  if offset < all_svgs.len() {
                    row_svgs.push(all_svgs[offset].clone());
                    offset += 1;
                  }
                }
                block.push(row_svgs);
              }
            }
            svg_3d.push(block);
          }
        }

        let rows: Vec<Vec<String>> = if has_tableform {
          // TableForm: transpose each block (dim3→rows, dim2→cols),
          // stack blocks vertically
          let mut rows = Vec::new();
          for block in &svg_3d {
            let dim3 = block.iter().map(std::vec::Vec::len).max().unwrap_or(0);
            for k in 0..dim3 {
              let row: Vec<String> = block
                .iter()
                .map(|sub| sub.get(k).cloned().unwrap_or_default())
                .collect();
              rows.push(row);
            }
          }
          rows
        } else {
          // No TableForm: one row per dim1, flatten dim2×dim3 as columns
          svg_3d
            .into_iter()
            .map(|block| block.into_iter().flatten().collect())
            .collect()
        };

        if let Some(combined) =
          functions::graphics::combine_graphics_svgs(&rows)
        {
          clear_captured_graphics();
          return graphics_result(combined);
        }
      }
    }
  }

  expr
}

/// Check if an expression has a specific form wrapper (e.g. "TableForm")
///
/// `TableForm` carries its data as the first argument with any options
/// (`TableDirections -> Row`, `TableSpacing -> {0}`, …) trailing it, so this
/// looks at `args[0]` rather than requiring exactly one argument — a
/// `TableForm[data, opts…]` wrapping graphics is the shape every
/// Demonstrations-style "assemble the panel, TableDirections -> Row" idiom
/// actually uses. `Style[…]` is peeled through the same way (its directives
/// carry no meaning for the already-rendered picture this unwrap feeds into,
/// same trade `is_graphics_placeholder` already makes for individual items)
/// so a body like `Style[dispatcher[choice], Background -> …]` that resolves
/// to a `TableForm` of graphics is still recognized.
fn has_form_wrapper(expr: &syntax::Expr, target: &str) -> bool {
  match expr {
    syntax::Expr::FunctionCall { name, args }
      if !args.is_empty()
        && matches!(
          name.as_str(),
          "TableForm"
            | "MathMLForm"
            | "StandardForm"
            | "InputForm"
            | "OutputForm"
            | "TraditionalForm"
            | "Style"
        ) =>
    {
      name == target || has_form_wrapper(&args[0], target)
    }
    _ => false,
  }
}

/// Unwrap form wrappers like TableForm, MathMLForm, StandardForm, etc.
/// See `has_form_wrapper` for why this looks at `args[0]` rather than
/// requiring exactly one argument.
fn unwrap_form_wrappers(expr: &syntax::Expr) -> &syntax::Expr {
  match expr {
    syntax::Expr::FunctionCall { name, args }
      if !args.is_empty()
        && matches!(
          name.as_str(),
          "TableForm"
            | "MathMLForm"
            | "StandardForm"
            | "InputForm"
            | "OutputForm"
            | "TraditionalForm"
            | "Style"
        ) =>
    {
      unwrap_form_wrappers(&args[0])
    }
    _ => expr,
  }
}

/// Generate an SVG rendering of the result expression and capture it.
/// This is used by the playground to display all results with proper formatting.
/// Upper bound on the number of atomic tokens the output-SVG typesetter
/// will process. A larger result (e.g. a full `Import` of a big CSV) would
/// produce a multi-hundred-MB SVG that no host can usefully display; the
/// visual hosts fall back to the plain-text rendering when no output SVG is
/// captured.
const OUTPUT_SVG_MAX_TOKENS: usize = 20_000;

/// Count atomic tokens in `expr`, stopping early once `budget` is
/// exhausted. Returns true when the expression is larger than the budget.
fn expr_exceeds_token_budget(expr: &syntax::Expr, budget: &mut usize) -> bool {
  expr_exceeds_token_budget_depth(expr, budget, 0)
}

/// Deeply-nested results (e.g. `Nest[f, x, 500]`) are treated as exceeding the
/// budget once they pass `MAX_SVG_DEPTH`. This both bounds this counter's own
/// recursion and makes `generate_output_svg` skip typesetting expressions too
/// deep for the (unbounded-recursion) box renderer — which would otherwise
/// overflow the stack.
fn expr_exceeds_token_budget_depth(
  expr: &syntax::Expr,
  budget: &mut usize,
  depth: usize,
) -> bool {
  use syntax::Expr;
  const MAX_SVG_DEPTH: usize = 256;
  if *budget == 0 || depth > MAX_SVG_DEPTH {
    return true;
  }
  let d = depth + 1;
  match expr {
    Expr::List(items) => items
      .iter()
      .any(|e| expr_exceeds_token_budget_depth(e, budget, d)),
    Expr::FunctionCall { args, .. } => {
      *budget = budget.saturating_sub(1);
      args
        .iter()
        .any(|e| expr_exceeds_token_budget_depth(e, budget, d))
    }
    Expr::Association(pairs) => pairs.iter().any(|(k, v)| {
      expr_exceeds_token_budget_depth(k, budget, d)
        || expr_exceeds_token_budget_depth(v, budget, d)
    }),
    Expr::BinaryOp { left, right, .. } => {
      *budget = budget.saturating_sub(1);
      expr_exceeds_token_budget_depth(left, budget, d)
        || expr_exceeds_token_budget_depth(right, budget, d)
    }
    Expr::UnaryOp { operand, .. } => {
      *budget = budget.saturating_sub(1);
      expr_exceeds_token_budget_depth(operand, budget, d)
    }
    // Every other compound form counts its children too: a `v[[perm]]` or a
    // rule holding a 3600-element list is as large as the list itself.
    Expr::Comparison { operands, .. } | Expr::CompoundExpr(operands) => {
      *budget = budget.saturating_sub(1);
      operands
        .iter()
        .any(|e| expr_exceeds_token_budget_depth(e, budget, d))
    }
    Expr::Rule {
      pattern: a,
      replacement: b,
    }
    | Expr::RuleDelayed {
      pattern: a,
      replacement: b,
    }
    | Expr::ReplaceAll { expr: a, rules: b }
    | Expr::ReplaceRepeated { expr: a, rules: b }
    | Expr::Map { func: a, list: b }
    | Expr::Apply { func: a, list: b }
    | Expr::MapApply { func: a, list: b }
    | Expr::PrefixApply { func: a, arg: b }
    | Expr::Postfix { expr: a, func: b }
    | Expr::Part { expr: a, index: b } => {
      *budget = budget.saturating_sub(1);
      expr_exceeds_token_budget_depth(a, budget, d)
        || expr_exceeds_token_budget_depth(b, budget, d)
    }
    Expr::CurriedCall { func, args } => {
      *budget = budget.saturating_sub(1);
      expr_exceeds_token_budget_depth(func, budget, d)
        || args
          .iter()
          .any(|e| expr_exceeds_token_budget_depth(e, budget, d))
    }
    Expr::Function { body } | Expr::NamedFunction { body, .. } => {
      *budget = budget.saturating_sub(1);
      expr_exceeds_token_budget_depth(body, budget, d)
    }
    _ => {
      *budget = budget.saturating_sub(1);
      false
    }
  }
}

fn generate_output_svg(expr: &syntax::Expr) {
  // `StyleForm` is displayed exactly as `Style`.
  let respelled = functions::graphics::style_forms_as_style(expr);
  let expr = respelled.as_ref().unwrap_or(expr);
  // Very large results are not typeset: the box conversion + glyph layout +
  // SVG string would each be orders of magnitude bigger than the data
  // itself (this made large CSV `Import`s appear to hang in the browser).
  let mut budget = OUTPUT_SVG_MAX_TOKENS;
  if expr_exceeds_token_budget(expr, &mut budget) {
    return;
  }
  // Skip for Graphics/Image results (they already have captured SVG/HTML)
  if matches!(expr, syntax::Expr::Identifier(s) if s == "-Graphics-" || s == "-Graphics3D-" || s == "-Image-")
    || matches!(expr, syntax::Expr::Graphics { .. })
    || matches!(expr, syntax::Expr::Image { .. })
  {
    return;
  }
  // Skip for FullForm results — display as plain text in the playground
  if matches!(expr, syntax::Expr::FunctionCall { name, args } if name == "FullForm" && args.len() == 1)
  {
    return;
  }
  // QuestionObject renders as a question panel (prompt, answer choices,
  // Submit button) rather than as typeset expression text.
  if let Some(svg) = functions::assessment_render::question_object_to_svg(expr)
  {
    capture_output_svg(&svg);
    return;
  }
  // Skip SVG for InputForm results — display as plain text
  if matches!(expr, syntax::Expr::FunctionCall { name, args } if name == "InputForm" && args.len() == 1)
  {
    return;
  }
  // Skip SVG for CForm/TeXForm/FortranForm — display converted text as plain text
  if matches!(expr, syntax::Expr::FunctionCall { name, args }
    if (name == "CForm" || name == "TeXForm" || name == "FortranForm") && args.len() == 1)
  {
    return;
  }
  // Unwrap StandardForm/TraditionalForm — render SVG for the inner expression.
  // TraditionalForm routes through the dedicated traditional typesetter so
  // math renders in conventional notation (∑/∫ operators, invisible HoldForm,
  // π/∞ glyphs, `sin(x)` instead of `Sin[x]`, …) rather than the literal
  // StandardForm box tree.
  let mut traditional = false;
  let expr = if let syntax::Expr::FunctionCall { name, args } = expr {
    if (name == "StandardForm" || name == "TraditionalForm") && args.len() == 1
    {
      traditional = name == "TraditionalForm";
      &args[0]
    } else {
      expr
    }
  } else {
    expr
  };
  // Convert expression to box form, then render boxes to SVG.
  // RawBoxes[...] and DisplayForm[...] pass their contents directly as boxes.
  let boxes = if let syntax::Expr::FunctionCall { name, args } = expr {
    if (name == "RawBoxes" || name == "DisplayForm") && args.len() == 1 {
      functions::graphics::box_display_content(name, args)
    } else if traditional {
      evaluator::dispatch::complex_and_special::expr_to_box_form_traditional(
        expr,
      )
    } else {
      evaluator::dispatch::complex_and_special::expr_to_box_form(expr)
    }
  } else if traditional {
    evaluator::dispatch::complex_and_special::expr_to_box_form_traditional(expr)
  } else {
    evaluator::dispatch::complex_and_special::expr_to_box_form(expr)
  };
  // The box form of a machine/arbitrary-precision Real carries a trailing
  // backtick precision marker (e.g. `2.``), matching wolframscript's textual
  // `MakeBoxes` output. In a typeset display — which the Playground/Studio
  // SVG emulates — that marker is suppressed, so strip it before layout.
  let boxes = strip_number_precision_markers(&boxes);
  let layout = functions::graphics::layout_box(&boxes, 14.0);
  let text_fill = functions::graphics::theme().text_primary;
  let svg = functions::graphics::layout_to_svg(&layout, text_fill);
  capture_output_svg(&svg);
}

/// Rewrite numeric box-String leaves to their typeset notebook form: the
/// trailing precision marker is dropped (so a machine real shows `2.` instead
/// of `` 2.` ``) and an arbitrary-precision real is truncated to its precision
/// in significant digits (so `` N[Pi, 3] `` shows `3.14`, not all 20 digits).
/// Recurses through the box tree (RowBox/SuperscriptBox/… → List args).
pub(crate) fn strip_number_precision_markers(
  expr: &syntax::Expr,
) -> syntax::Expr {
  use syntax::Expr;
  match expr {
    Expr::String(s) => {
      let display = precision_number_display(s).unwrap_or_else(|| s.clone());
      // A machine/real Real in `mantissa*^exp` scientific notation is stored as
      // a literal InputForm string (`1.*^10`). Typeset it as `1. × 10^exp` so
      // the Playground/Studio SVG shows a superscript exponent instead of the
      // raw `*^`, matching the notebook front-end.
      match scientific_string_to_box(&display) {
        Some(boxed) => boxed,
        // A plain (non-scientific) number gets thin-space digit grouping for
        // the notebook-style display (`10000000000` → `10 000 000 000`). The
        // scientific mantissa above is intentionally left ungrouped, matching
        // the Wolfram notebook.
        None => Expr::String(functions::graphics::group_digits_str(&display)),
      }
    }
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(strip_number_precision_markers)
        .collect::<Vec<_>>()
        .into(),
    ),
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .map(strip_number_precision_markers)
        .collect::<Vec<_>>()
        .into(),
    },
    other => other.clone(),
  }
}

/// If `s` is a real number in `mantissa*^exp` scientific notation, build the
/// typeset box `RowBox[{mantissa, " × ", SuperscriptBox["10", exp]}]` so the
/// Playground/Studio SVG renders `1. × 10^10` (with a superscript exponent)
/// instead of the literal InputForm `1.*^10`. The exponent is an optionally
/// signed integer; anything else (or no `*^` factor) returns `None`.
fn scientific_string_to_box(s: &str) -> Option<syntax::Expr> {
  use syntax::Expr;
  let idx = s.find("*^")?;
  let mantissa = &s[..idx];
  let exp = &s[idx + 2..];
  if mantissa.is_empty() || exp.is_empty() {
    return None;
  }
  let exp_digits = exp.strip_prefix('-').unwrap_or(exp);
  if exp_digits.is_empty() || !exp_digits.bytes().all(|b| b.is_ascii_digit()) {
    return None;
  }
  Some(Expr::FunctionCall {
    name: "RowBox".to_string(),
    args: vec![Expr::List(
      vec![
        helpers::str_expr(mantissa),
        helpers::str_expr(" \u{00d7} "),
        helpers::call(
          "SuperscriptBox",
          vec![helpers::str_expr("10"), helpers::str_expr(exp)],
        ),
      ]
      .into(),
    )]
    .into(),
  })
}

/// How many significant digits Wolfram shows of an arbitrary-precision
/// number with these decimal `digits` (unsigned, plain or compact
/// `d.ddde<k>`) and precision `prec`: `Ceiling[prec - Log10[m]]` for the
/// mantissa `1 <= m < 10`. That is `prec` for an integer precision, but
/// `9.8696…` at precision `19.699` shows 19 digits and `1.1…` at `19.4`
/// shows 20.
pub(crate) fn bigfloat_shown_digits(digits: &str, prec: f64) -> usize {
  let body = digits.split('e').next().unwrap_or(digits);
  let significant: String = body
    .chars()
    .filter(char::is_ascii_digit)
    .skip_while(|c| *c == '0')
    .take(17)
    .collect();
  let mantissa = match significant.split_at_checked(1) {
    Some((first, rest)) if !first.is_empty() => {
      format!("{first}.{rest}").parse::<f64>().unwrap_or(1.0)
    }
    _ => 1.0,
  };
  // Capped: a held literal such as `1.5`10^21` claims more figures than
  // any display could pad to (the allocation would abort the process).
  ((prec - mantissa.log10() - 1e-9).ceil() as i64).clamp(1, MAX_SHOWN_DIGITS)
    as usize
}

/// The most figures a typeset arbitrary-precision number is padded to.
const MAX_SHOWN_DIGITS: i64 = 1 << 20;

/// Convert a single numeric token in Wolfram backtick notation to its typeset
/// notebook display form. Returns `None` when `token` is not a number with a
/// precision marker, so symbol context names like `` Global` `` (which start
/// with a letter) are left untouched.
///
/// - A machine real (bare backtick, `` 2.` ``) just loses the marker → `2.`.
/// - An arbitrary-precision real (`` 3.1415…`3. ``) is truncated to its
///   precision in significant figures → `3.14`.
/// - A `*^exp` scientific suffix is preserved (`` 1.23`5.*^6 `` → `1.23*^6`).
pub(crate) fn precision_number_display(token: &str) -> Option<String> {
  // Numeric leaves start with a digit (negatives are wrapped in a RowBox
  // with a separate "-" token, so the magnitude leaf is unsigned).
  if !token.as_bytes().first().is_some_and(u8::is_ascii_digit) {
    return None;
  }
  let tick = token.find('`')?;
  // The backtick must immediately follow a digit or decimal point.
  let prev = token[..tick].chars().next_back()?;
  if !(prev.is_ascii_digit() || prev == '.') {
    return None;
  }
  let mantissa = &token[..tick];
  // Skip the second backtick of an accuracy form (`` 0``5. ``).
  let after = &token[tick + 1..];
  let after = after.strip_prefix('`').unwrap_or(after);
  // The precision spec is the run of digits/dots after the backtick(s);
  // anything else (e.g. a `*^exp` scientific suffix) is preserved.
  let spec_end = after
    .find(|c: char| !(c.is_ascii_digit() || c == '.'))
    .unwrap_or(after.len());
  let prec_spec = &after[..spec_end];
  let suffix = &after[spec_end..];
  // A parseable precision → round to that many significant digits, keeping
  // trailing zeros (an arbitrary-precision real shows every requested figure).
  // A bare backtick marks a machine-precision real: the notebook front end
  // shows those at 6 significant figures with trailing zeros dropped
  // (`N[Pi]` → `3.14159`, `0.1 + 0.2` → `0.3`), so round to 6 and trim.
  let body = match prec_spec.parse::<f64>() {
    Ok(prec) => {
      round_significant(mantissa, bigfloat_shown_digits(mantissa, prec))
    }
    Err(_) => drop_trailing_frac_zeros(&round_significant(mantissa, 6)),
  };
  Some(format!("{body}{suffix}"))
}

/// Round the unsigned decimal `mantissa` (e.g. `"3.1415926"`, `"0.00123"`, no
/// sign or precision marker) to `prec` significant figures for notebook
/// display, matching Wolfram's `N[Pi, 4]` → `3.142`. Magnitude is preserved
/// with placeholder zeros in the integer part (`314.159` → 2 sig figs →
/// `310.`), rounding carries propagate (`9.99` → 2 sig figs → `10.`), and a
/// trailing decimal point is always kept so an approximate real still reads as
/// `3.` rather than `3`. When `prec` exceeds the digits available the result is
/// padded with trailing zeros, because an arbitrary-precision real shows every
/// figure its precision claims (`N[28, 6]` → `28.0000`, `3.14`5` → `3.1400`).
pub(crate) fn round_significant(mantissa: &str, prec: usize) -> String {
  let prec = prec.max(1);
  // A compactly stored number is laid out digit by digit like any other.
  let mantissa =
    &*functions::math_ast::numerical::plain_bigfloat_digits(mantissa);
  let (int_s, frac_s) = match mantissa.find('.') {
    Some(i) => (&mantissa[..i], &mantissa[i + 1..]),
    None => (mantissa, ""),
  };
  // Flatten to a digit stream and record the decimal point position (the
  // number of integer digits), so each digit's place value is known.
  let digits: Vec<u8> = int_s
    .chars()
    .chain(frac_s.chars())
    .filter_map(|c| c.to_digit(10).map(|d| d as u8))
    .collect();
  let point_pos = int_s.chars().filter(char::is_ascii_digit).count() as isize;

  // Index of the first significant (non-zero) digit; a zero value shows "0.".
  let Some(fs) = digits.iter().position(|&d| d != 0) else {
    return "0.".to_string();
  };

  let avail = digits.len() - fs;
  let keep = prec.min(avail);
  let mut kept = digits[fs..fs + keep].to_vec();
  // Place-value exponent of the first kept digit (10^lead_exp).
  let mut lead_exp = point_pos - 1 - fs as isize;

  // Round half-up using the first dropped digit, propagating any carry. A
  // carry out of the front (all nines) grows the magnitude by one place.
  if keep < avail && digits[fs + keep] >= 5 {
    let mut i = kept.len();
    loop {
      if i == 0 {
        kept.insert(0, 1);
        kept.truncate(prec); // drop the now-redundant trailing zero
        lead_exp += 1;
        break;
      }
      i -= 1;
      if kept[i] == 9 {
        kept[i] = 0;
      } else {
        kept[i] += 1;
        break;
      }
    }
  }

  // Show every figure the precision claims, padding when the stored digits
  // run out (`28.` at 6 significant figures displays as `28.0000`).
  kept.resize(prec, 0);

  let m = kept.len() as isize;
  let tail_exp = lead_exp - (m - 1);
  // Digit at a given place-value exponent (kept digits, else placeholder 0).
  let digit_at = |exp: isize| -> char {
    if (tail_exp..=lead_exp).contains(&exp) {
      (b'0' + kept[(lead_exp - exp) as usize]) as char
    } else {
      '0'
    }
  };

  let mut int_str = String::new();
  for exp in (0..=lead_exp.max(0)).rev() {
    int_str.push(digit_at(exp));
  }
  let mut frac_str = String::new();
  if tail_exp < 0 {
    for exp in (tail_exp..=-1).rev() {
      frac_str.push(digit_at(exp));
    }
  }
  format!("{int_str}.{frac_str}")
}

/// Drop trailing zeros from the fractional part of an `int.frac` decimal string
/// while always keeping the decimal point (`0.300000` → `0.3`, `2.` → `2.`,
/// `100.` → `100.`). Only fractional zeros are trimmed; integer-part zeros carry
/// magnitude and stay. Used for machine-precision real display, which shows no
/// trailing zeros (unlike a fixed arbitrary-precision real).
fn drop_trailing_frac_zeros(s: &str) -> String {
  match s.split_once('.') {
    Some((int_s, frac_s)) => {
      format!("{}.{}", int_s, frac_s.trim_end_matches('0'))
    }
    None => s.to_string(),
  }
}

/// Number of significant figures a Wolfram front end shows for a
/// machine-precision real (`MachinePrecision` values print as `0.333333`,
/// `492.44`, `1.23457*^10`), independent of the ~17 digits the `double`
/// actually round-trips through.
const MACHINE_REAL_DISPLAY_DIGITS: usize = 6;

/// Round `f` to the [`MACHINE_REAL_DISPLAY_DIGITS`] significant figures a
/// front end displays, so the existing [`syntax::format_real`] then renders the
/// notebook form (`492.44000000000005` → `492.44`, `999999.6` → `1.*^6`, the
/// `1e-5`/`1e6` scientific thresholds still applied to the *rounded* value).
/// Zero and non-finite values are returned unchanged.
fn round_machine_real_display(f: f64) -> f64 {
  if !f.is_finite() || f == 0.0 {
    return f;
  }
  format!("{:.prec$e}", f, prec = MACHINE_REAL_DISPLAY_DIGITS - 1)
    .parse()
    .unwrap_or(f)
}

/// Display form of an arbitrary-precision real: the InputForm rendering with
/// the backtick precision marker dropped and the mantissa rounded to that
/// precision (`` 3.14159265358979323846…`20. `` → `3.1415926535897932385`).
/// Any `*^exp` scientific suffix is preserved.
pub(crate) fn bigfloat_display(digits: &str, prec: f64) -> String {
  let full = syntax::format_bigfloat(digits, prec);
  let (sign, body) = match full.strip_prefix('-') {
    Some(rest) => ("-", rest),
    None => ("", full.as_str()),
  };
  match precision_number_display(body) {
    Some(shown) => format!("{sign}{shown}"),
    None => full,
  }
}

/// Rewrite every inexact number in `expr` to the digits a front end actually
/// prints: a machine real to 6 significant figures and an arbitrary-precision
/// real to its stored precision without the backtick marker.
///
/// `wolframscript`'s terminal REPL prints results in OutputForm, which shows
/// only those digits, while `wolframscript -code` prints the full round-trip
/// InputForm — `3203.60 - 2711.16` is `492.44` in the REPL and
/// `492.44000000000005` from `-code`. Woxi mirrors that split: `woxi repl`
/// applies this transform to the *printed* expression only, so `%` / `Out[]`
/// still resolve to the unrounded value, and `woxi eval` does not apply it
/// at all.
pub(crate) fn to_display_precision(expr: &syntax::Expr) -> syntax::Expr {
  use syntax::Expr;
  functions::string_ast::map_expr_tree(expr, &|e| match e {
    Expr::Real(f) => Some(Expr::Real(round_machine_real_display(*f))),
    // Rendered eagerly: no Expr variant can hold a marker-free
    // arbitrary-precision decimal, and `Raw` prints verbatim.
    Expr::BigFloat(digits, prec) => {
      Some(Expr::Raw(bigfloat_display(digits, *prec)))
    }
    // `map_expr_tree` stops at function bodies on purpose (slot scoping);
    // display rounding has no scope, so recurse into them here.
    Expr::Function { body } => Some(Expr::Function {
      body: Box::new(to_display_precision(body)),
    }),
    Expr::NamedFunction {
      params,
      body,
      bracketed,
    } => Some(Expr::NamedFunction {
      params: params.clone(),
      body: Box::new(to_display_precision(body)),
      bracketed: *bracketed,
    }),
    _ => None,
  })
}

/// Rewrite every arbitrary-precision real in a flat output string to its
/// notebook display form: the backtick precision marker is removed and the
/// mantissa truncated to its precision in significant figures
/// (`` {3.1415…`1., 3.1415…`3.} `` → `{3., 3.14}`). Machine-real text carries
/// no marker, so it passes through unchanged.
///
/// The CLI / `eval` result string keeps the backtick InputForm (it must match
/// `wolframscript -code`), so notebook front-ends (Woxi Studio) apply this at
/// the display layer only.
pub fn truncate_precision_reals(text: &str) -> String {
  let bytes = text.as_bytes();
  let n = bytes.len();
  let mut out = String::with_capacity(n);
  let mut i = 0;
  // Whether the previous char continues an identifier/number, so a digit that
  // follows it starts no fresh number token (e.g. the `2` in the symbol `x2`).
  let mut in_word = false;
  while i < n {
    let c = bytes[i];
    if c.is_ascii_digit() && !in_word {
      let start = i;
      let mut j = i;
      while j < n && (bytes[j].is_ascii_digit() || bytes[j] == b'.') {
        j += 1;
      }
      if j < n && bytes[j] == b'`' {
        // Consume the marker: an optional second backtick, the precision
        // digits/dots, then an optional `*^exp` scientific suffix.
        let mut k = j + 1;
        if k < n && bytes[k] == b'`' {
          k += 1;
        }
        while k < n && (bytes[k].is_ascii_digit() || bytes[k] == b'.') {
          k += 1;
        }
        if k + 1 < n && bytes[k] == b'*' && bytes[k + 1] == b'^' {
          k += 2;
          if k < n && bytes[k] == b'-' {
            k += 1;
          }
          while k < n && bytes[k].is_ascii_digit() {
            k += 1;
          }
        }
        if let Some(display) = precision_number_display(&text[start..k]) {
          out.push_str(&display);
          i = k;
          in_word = true;
          continue;
        }
      }
      // Not a precision token — copy the scanned digits verbatim.
      out.push_str(&text[start..j]);
      i = j;
      in_word = true;
      continue;
    }
    let ch = text[i..].chars().next().unwrap();
    let len = ch.len_utf8();
    out.push_str(&text[i..i + len]);
    // A following digit continues a symbol iff this char is alphanumeric, an
    // underscore, or a context backtick.
    in_word = ch.is_ascii_alphanumeric() || ch == '_' || ch == '`';
    i += len;
  }
  scientific_to_caret(&out)
}

/// Rewrite the InputForm scientific-notation operator `*^` (as in `1.5*^-8`) to
/// the readable `×10^` form for plain-text notebook display (Woxi Studio):
/// `1.*^10` → `1.×10^10`, `1.5*^-8` → `1.5×10^-8`. `*^` only ever occurs as a
/// real literal's exponent marker, always immediately after a digit or `.`, so
/// the guard on the preceding character leaves any other `*` / `^` untouched.
/// The Playground/Studio SVG path renders the exponent as a true superscript
/// via [`scientific_string_to_box`]; the plain-text widget cannot, so the base
/// stays inline with a caret.
fn scientific_to_caret(text: &str) -> String {
  let mut out = String::with_capacity(text.len() + 8);
  let mut prev: Option<char> = None;
  let mut chars = text.chars().peekable();
  while let Some(c) = chars.next() {
    if c == '*'
      && chars.peek() == Some(&'^')
      && prev.is_some_and(|p| p.is_ascii_digit() || p == '.')
    {
      chars.next(); // consume the '^'
      out.push_str("\u{00d7}10^");
      prev = Some('^');
    } else {
      out.push(c);
      prev = Some(c);
    }
  }
  out
}

/// Expand Wolfram character escape sequences to UTF-8 characters:
///   `\.HH`     → 2-digit hex code point (ASCII range)
///   `\:HHHH`   → 4-digit hex code point (BMP)
///   `\OOO`     → 3-digit octal code point
/// Inside string literals (`"..."`), the leading `\\` (literal backslash) is
/// preserved unchanged so the string parser still sees its own escapes.
/// Outside strings, escapes are expanded directly. Other escape sequences
/// like `\n`, `\[Name]`, `\"` are left untouched for the string parser /
/// named-character handler to deal with.
/// Normalize the modifier-letter circumflex `ˆ` (U+02C6) to the ASCII caret
/// `^` so it acts as the Power operator. Some keyboards (notably macOS, where
/// the `^` dead key emits a lone modifier circumflex) produce U+02C6 instead of
/// U+005E. Because U+02C6 is a Unicode letter (category Lm), the grammar would
/// otherwise swallow it into an identifier (e.g. `xˆ2` → symbol `xˆ`), so we
/// fix it at the source. Characters inside string literals are left untouched.
fn normalize_circumflex_operator(input: &str) -> String {
  if !input.contains('\u{02C6}') {
    return input.to_string();
  }
  let mut result = String::with_capacity(input.len());
  let mut in_string = false;
  let mut chars = input.chars().peekable();
  while let Some(ch) = chars.next() {
    if ch == '"' {
      in_string = !in_string;
      result.push(ch);
      continue;
    }
    if in_string {
      result.push(ch);
      // Preserve escapes (e.g. `\"`) verbatim so a quote inside the escape
      // doesn't flip the string state.
      if ch == '\\'
        && let Some(next) = chars.next()
      {
        result.push(next);
      }
      continue;
    }
    result.push(if ch == '\u{02C6}' { '^' } else { ch });
  }
  result
}

pub(crate) fn expand_char_escapes(input: &str) -> String {
  // Fast path: no backslash means nothing to do.
  if !input.contains('\\') {
    return input.to_string();
  }
  let chars: Vec<char> = input.chars().collect();
  let len = chars.len();
  let mut result = String::with_capacity(input.len());
  let mut i = 0;
  let mut in_string = false;
  while i < len {
    let ch = chars[i];
    if ch == '"' {
      in_string = !in_string;
      result.push(ch);
      i += 1;
      continue;
    }
    if ch != '\\' {
      result.push(ch);
      i += 1;
      continue;
    }
    // `ch == '\\'` here. Decide what kind of escape follows.
    let next = chars.get(i + 1).copied();
    // Inside strings, `\\` is a literal-backslash escape — preserve it so the
    // string parser still produces a single backslash.
    // Likewise `\"` is an escaped quote: it neither ends the string nor
    // starts a new one, so it must not toggle the string state.
    if in_string && let Some(escaped @ ('\\' | '"')) = next {
      result.push('\\');
      result.push(escaped);
      i += 2;
      continue;
    }
    match next {
      Some('.')
        // `\.HH` — 2 hex digits
        if i + 3 < len
          && chars[i + 2].is_ascii_hexdigit()
          && chars[i + 3].is_ascii_hexdigit()
        => {
          let hex: String = [chars[i + 2], chars[i + 3]].iter().collect();
          if let Ok(code) = u32::from_str_radix(&hex, 16)
            && let Some(c) = char::from_u32(code)
          {
            result.push(c);
            i += 4;
            continue;
          }
        }
      Some(':')
        // `\:HHHH` — 4 hex digits
        if i + 5 < len
          && chars[i + 2].is_ascii_hexdigit()
          && chars[i + 3].is_ascii_hexdigit()
          && chars[i + 4].is_ascii_hexdigit()
          && chars[i + 5].is_ascii_hexdigit()
        => {
          let hex: String =
            [chars[i + 2], chars[i + 3], chars[i + 4], chars[i + 5]]
              .iter()
              .collect();
          if let Ok(code) = u32::from_str_radix(&hex, 16)
            && let Some(c) = char::from_u32(code)
          {
            result.push(c);
            i += 6;
            continue;
          }
        }
      Some('|')
        // `\|HHHHHH` — 6 hex digits, Wolfram's escape for a codepoint
        // outside the Basic Multilingual Plane (e.g. an Egyptian hieroglyph
        // in Unicode's Plane 1). `char::from_u32` on the resulting code
        // point maps straight to Rust's own `char`, since both use the same
        // Unicode scalar values above 0xFFFF.
        if i + 7 < len
          && chars[i + 2].is_ascii_hexdigit()
          && chars[i + 3].is_ascii_hexdigit()
          && chars[i + 4].is_ascii_hexdigit()
          && chars[i + 5].is_ascii_hexdigit()
          && chars[i + 6].is_ascii_hexdigit()
          && chars[i + 7].is_ascii_hexdigit()
        => {
          let hex: String = chars[i + 2..=i + 7].iter().collect();
          if let Ok(code) = u32::from_str_radix(&hex, 16)
            && let Some(c) = char::from_u32(code)
          {
            result.push(c);
            i += 8;
            continue;
          }
        }
      Some(d) if ('0'..='7').contains(&d)
        // `\OOO` — 3 octal digits (must all be 0-7).
        && i + 3 < len
          && ('0'..='7').contains(&chars[i + 2])
          && ('0'..='7').contains(&chars[i + 3])
        => {
          let oct: String =
            [chars[i + 1], chars[i + 2], chars[i + 3]].iter().collect();
          if let Ok(code) = u32::from_str_radix(&oct, 8)
            && let Some(c) = char::from_u32(code)
          {
            result.push(c);
            i += 4;
            continue;
          }
        }
      _ => {}
    }
    // Not a recognized escape — emit the backslash and continue.
    result.push(ch);
    i += 1;
  }
  result
}

/// Does the code on this line end in a `;;` (a complete `Span`) rather than
/// in a statement separator? Both are spelled with `;`, so the trailing run
/// decides: an even run is `;;` (or `;;;;`) and the line still needs a
/// separator after it, an odd one ends in a `;` that already separates.
fn ends_with_span_separator(code_tail: &str) -> bool {
  let semicolons = code_tail
    .trim_end()
    .chars()
    .rev()
    .take_while(|c| *c == ';')
    .count();
  semicolons > 0 && semicolons % 2 == 0
}

/// Append a code character to a line's rolling tail, keeping the tail bounded.
/// Whitespace is skipped, so `f[x] \[Star]` ends in `\[Star]` either way.
///
/// Whitespace after a `;` is kept as a single space, so `a; ;` (a statement
/// and an empty one) is not mistaken for the `a;;` `Span` once the next
/// character shows the semicolons were not adjacent.
fn push_code_tail(tail: &mut String, ch: char) {
  if ch.is_whitespace() {
    if tail.ends_with(';') {
      tail.push(' ');
    }
    return;
  }
  if tail.ends_with(' ') {
    tail.pop();
    // Only a following `;` keeps the gap; anything else ends the run.
    if ch == ';' {
      tail.push(' ');
    }
  }
  tail.push(ch);
  // 32 bytes comfortably covers the longest named operator.
  if tail.len() > 64 {
    let cut = (tail.len() - 32..tail.len())
      .find(|i| tail.is_char_boundary(*i))
      .unwrap_or(0);
    tail.drain(..cut);
  }
}

/// Does a top-level line leave its expression open, so the next line
/// continues it instead of starting a new statement? `last` and `prev` are
/// the line's last two code characters and `code_tail` its
/// whitespace-squeezed tail. Shared by `insert_statement_separators` and
/// `split_into_statements` so both agree on every continuation.
fn line_continues_expression(
  last: Option<char>,
  prev: Option<char>,
  code_tail: &str,
) -> bool {
  // `:=` (SetDelayed), `/:` (TagSet) and `/;` (Condition).
  let ends_with_set_delayed = last == Some('=') && prev == Some(':');
  let ends_with_tag_set = last == Some(':') && prev == Some('/');
  let ends_with_condition = last == Some(';') && prev == Some('/');
  // A trailing binary operator. `>` alone is Greater; `<>`, `->`, `:>`,
  // `>>` and `>>>` all end in `>` too, so any trailing `>` continues,
  // except the `|>` that closes an association.
  let ends_with_operator = matches!(
    last,
    Some('+' | '-' | '*' | '/' | '^' | '@' | '~' | ',' | '=' | '<' | '|')
  ) || (last == Some('>') && prev != Some('|'))
    || (last == Some('&') && prev == Some('&')) // &&
    || (last == Some('.') && prev == Some('/')); // /. or //.
  // `!` at end of line is ambiguous: postfix Factorial (`5!`) or prefix
  // Not (`:= ! palindromeQ@...`). Treat it as a continuation when the
  // preceding code char is one that can't be a value (operators or
  // openers), since only then is the `!` necessarily prefix Not.
  let ends_with_prefix_not = last == Some('!')
    && matches!(
      prev,
      Some(
        '='
          | '&'
          | '|'
          | ','
          | ';'
          | '{'
          | '('
          | '['
          | '+'
          | '-'
          | '*'
          | '/'
          | '^'
          | '@'
          | '~'
          | '<'
          | '>'
      )
    );
  ends_with_set_delayed
    || ends_with_tag_set
    || ends_with_condition
    || ends_with_operator
    || ends_with_prefix_not
    || syntax::ends_with_continuing_named_operator(code_tail.trim_end())
}

/// Insert semicolons at top-level newline boundaries so the parser treats
/// each logical line as a separate statement.  Newlines inside brackets,
/// parentheses or braces are left alone (they're part of a multiline expression).
/// Lines that already end with `;` or `:=` are also left alone.
pub fn insert_statement_separators(input: &str) -> String {
  // Fast path: no newlines means nothing to do
  if !input.contains('\n') {
    return input.to_string();
  }

  let mut result = String::with_capacity(input.len() + 32);
  let mut depth: i32 = 0; // nesting depth of [], (), {}
  let mut in_string = false;
  let mut comment_depth: i32 = 0;
  let mut line_has_code = false; // whether the current line has non-whitespace, non-comment content
  let mut last_code_char: Option<char> = None; // last meaningful (non-comment) character
  let mut prev_code_char: Option<char> = None; // second-to-last meaningful character
  // Tail of the current line's code with whitespace squeezed out, so a
  // trailing multi-character operator (`\[Star]`) can be recognized — a
  // single `last_code_char` of `]` cannot tell it from a closing bracket.
  let mut code_tail = String::new();
  // Deferred semicolon: instead of inserting `;` immediately at a newline,
  // we record the position where it should go. We only actually insert it
  // when we later encounter actual code on a subsequent line. This avoids
  // adding a spurious trailing `;` when only comments/whitespace follow.
  let mut pending_semi_pos: Option<usize> = None;
  let chars: Vec<char> = input.chars().collect();
  let len = chars.len();
  let mut i = 0;

  while i < len {
    let ch = chars[i];

    // Track comment state: (* ... *) with nesting support
    if !in_string && i + 1 < len && ch == '(' && chars[i + 1] == '*' {
      comment_depth += 1;
      result.push(ch);
      i += 1;
      continue;
    }
    if comment_depth > 0 && i + 1 < len && ch == '*' && chars[i + 1] == ')' {
      comment_depth -= 1;
      result.push(ch);
      result.push(chars[i + 1]);
      // A comment separates tokens like whitespace: `a;(* c *);` is two
      // statement separators, not the `;;` of a Span.
      if comment_depth == 0 {
        push_code_tail(&mut code_tail, ' ');
      }
      i += 2;
      continue;
    }
    if comment_depth > 0 {
      result.push(ch);
      i += 1;
      continue;
    }

    // A backslash inside a string escapes the character after it, so `\"`
    // does not close the string and `\\` before a quote does not stop that
    // quote from closing it. Without this, a regular expression written as a
    // string literal flips the in-string state and every statement boundary
    // after it is misjudged.
    if in_string && ch == '\\' && i + 1 < len {
      result.push(ch);
      result.push(chars[i + 1]);
      prev_code_char = Some(ch);
      last_code_char = Some(chars[i + 1]);
      push_code_tail(&mut code_tail, ch);
      push_code_tail(&mut code_tail, chars[i + 1]);
      i += 2;
      continue;
    }

    // Track string state
    if ch == '"' {
      in_string = !in_string;
      // A string is actual code — flush any pending semicolon
      if let Some(pos) = pending_semi_pos.take() {
        result.insert(pos, ';');
      }
      result.push(ch);
      line_has_code = true;
      prev_code_char = last_code_char;
      last_code_char = Some(ch);
      push_code_tail(&mut code_tail, ch);
      i += 1;
      continue;
    }
    if in_string {
      result.push(ch);
      prev_code_char = last_code_char;
      last_code_char = Some(ch);
      push_code_tail(&mut code_tail, ch);
      i += 1;
      continue;
    }

    // Handle line continuation: backslash followed by newline
    if ch == '\\' && i + 1 < len && chars[i + 1] == '\n' {
      // Skip both the backslash and the newline — the next line continues this one
      i += 2;
      continue;
    }

    // Track nesting depth (including <| |> for associations)
    if ch == '<' && i + 1 < len && chars[i + 1] == '|' {
      depth += 1;
      // Push both characters and advance past them
      if let Some(pos) = pending_semi_pos.take() {
        result.insert(pos, ';');
      }
      line_has_code = true;
      prev_code_char = Some('<');
      last_code_char = Some('|');
      push_code_tail(&mut code_tail, '<');
      push_code_tail(&mut code_tail, '|');
      result.push('<');
      result.push('|');
      i += 2;
      continue;
    } else if ch == '|' && i + 1 < len && chars[i + 1] == '>' {
      depth -= 1;
      if let Some(pos) = pending_semi_pos.take() {
        result.insert(pos, ';');
      }
      line_has_code = true;
      prev_code_char = Some('|');
      last_code_char = Some('>');
      push_code_tail(&mut code_tail, '|');
      push_code_tail(&mut code_tail, '>');
      result.push('|');
      result.push('>');
      i += 2;
      continue;
    }
    match ch {
      '[' | '(' | '{' => depth += 1,
      ']' | ')' | '}' => depth -= 1,
      _ => {}
    }

    if ch == '\n' && depth == 0 {
      // Only add `;` if the current line had actual code (not just
      // comments/whitespace), doesn't already end with `;` and doesn't leave
      // its expression open for the next line.
      let needs_semi = line_has_code
        && (last_code_char != Some(';')
          || ends_with_span_separator(&code_tail))
        && !line_continues_expression(
          last_code_char,
          prev_code_char,
          &code_tail,
        );

      if needs_semi {
        // Defer the semicolon — record position before the newline
        pending_semi_pos = Some(result.len());
      }
      result.push('\n');

      // Reset line tracking
      line_has_code = false;
      last_code_char = None;
      prev_code_char = None;
      code_tail.clear();
    } else if ch == '\n' {
      // Newline inside nesting — just pass through
      result.push(ch);
    } else {
      if ch.is_whitespace() {
        push_code_tail(&mut code_tail, ch);
      } else {
        // Actual code encountered — flush any pending semicolon
        if let Some(pos) = pending_semi_pos.take() {
          result.insert(pos, ';');
        }
        line_has_code = true;
        prev_code_char = last_code_char;
        last_code_char = Some(ch);
        push_code_tail(&mut code_tail, ch);
      }
      result.push(ch);
    }

    i += 1;
  }

  result
}

/// Split input into top-level statements at newline boundaries.
/// Respects bracket nesting (newlines inside `[]`, `()`, `{}` are kept),
/// strings, comments, and `:=` continuations.
pub fn split_into_statements(input: &str) -> Vec<String> {
  // Normalize CRLF to LF so line continuation and newline handling work
  // consistently regardless of line ending style.
  let input = if input.contains('\r') {
    std::borrow::Cow::Owned(input.replace("\r\n", "\n").replace('\r', "\n"))
  } else {
    std::borrow::Cow::Borrowed(input)
  };
  let trimmed = input.trim();
  if trimmed.is_empty() {
    return vec![String::new()];
  }
  if !trimmed.contains('\n') {
    return vec![trimmed.to_string()];
  }

  let mut statements = Vec::new();
  let mut current = String::with_capacity(trimmed.len());
  let mut depth: i32 = 0;
  let mut in_string = false;
  let mut comment_depth: i32 = 0;
  let mut line_has_code = false;
  let mut current_has_code = false; // tracks whether the current buffer has actual code (not just comments/whitespace)
  let mut last_code_char: Option<char> = None;
  let mut prev_code_char: Option<char> = None;
  // See `insert_statement_separators`: a trailing `\[Star]` is only visible in
  // the whitespace-squeezed tail, not in `last_code_char`.
  let mut code_tail = String::new();
  let chars: Vec<char> = trimmed.chars().collect();
  let len = chars.len();
  let mut i = 0;

  while i < len {
    let ch = chars[i];

    // Handle line continuation: backslash followed by newline
    if !in_string
      && comment_depth == 0
      && ch == '\\'
      && i + 1 < len
      && chars[i + 1] == '\n'
    {
      // Skip both the backslash and the newline — the next line continues this one
      i += 2;
      continue;
    }

    // Track comment state: (* ... *) with nesting support
    if !in_string && i + 1 < len && ch == '(' && chars[i + 1] == '*' {
      comment_depth += 1;
      current.push(ch);
      i += 1;
      continue;
    }
    if comment_depth > 0 && i + 1 < len && ch == '*' && chars[i + 1] == ')' {
      comment_depth -= 1;
      current.push(ch);
      current.push(chars[i + 1]);
      i += 2;
      continue;
    }
    if comment_depth > 0 {
      current.push(ch);
      i += 1;
      continue;
    }

    // A backslash inside a string escapes the character after it, so `\"`
    // does not close the string and `\\` before a quote does not stop that
    // quote from closing it. Without this, a regular expression written as a
    // string literal flips the in-string state and every statement boundary
    // after it is misjudged.
    if in_string && ch == '\\' && i + 1 < len {
      current.push(ch);
      current.push(chars[i + 1]);
      prev_code_char = Some(ch);
      last_code_char = Some(chars[i + 1]);
      push_code_tail(&mut code_tail, ch);
      push_code_tail(&mut code_tail, chars[i + 1]);
      i += 2;
      continue;
    }

    // Track string state
    if ch == '"' {
      in_string = !in_string;
      current.push(ch);
      line_has_code = true;
      prev_code_char = last_code_char;
      last_code_char = Some(ch);
      push_code_tail(&mut code_tail, ch);
      i += 1;
      continue;
    }
    if in_string {
      current.push(ch);
      prev_code_char = last_code_char;
      last_code_char = Some(ch);
      push_code_tail(&mut code_tail, ch);
      i += 1;
      continue;
    }

    // Track nesting depth (including <| |> for associations)
    if ch == '<' && i + 1 < len && chars[i + 1] == '|' {
      depth += 1;
      line_has_code = true;
      current_has_code = true;
      prev_code_char = Some('<');
      last_code_char = Some('|');
      push_code_tail(&mut code_tail, '<');
      push_code_tail(&mut code_tail, '|');
      current.push('<');
      current.push('|');
      i += 2;
      continue;
    } else if ch == '|' && i + 1 < len && chars[i + 1] == '>' {
      depth -= 1;
      line_has_code = true;
      current_has_code = true;
      prev_code_char = Some('|');
      last_code_char = Some('>');
      push_code_tail(&mut code_tail, '|');
      push_code_tail(&mut code_tail, '>');
      current.push('|');
      current.push('>');
      i += 2;
      continue;
    }
    match ch {
      '[' | '(' | '{' => depth += 1,
      ']' | ')' | '}' => depth -= 1,
      _ => {}
    }

    if ch == '\n' && depth == 0 {
      let should_split = line_has_code
        && !line_continues_expression(
          last_code_char,
          prev_code_char,
          &code_tail,
        );

      if should_split {
        let stmt = current.trim().to_string();
        if !stmt.is_empty() {
          statements.push(stmt);
        }
        current.clear();
        current_has_code = false;
      } else {
        current.push(ch);
      }

      line_has_code = false;
      last_code_char = None;
      prev_code_char = None;
      code_tail.clear();
    } else if ch == '\n' {
      // Newline inside nesting — just pass through
      current.push(ch);
    } else {
      if ch.is_whitespace() {
        push_code_tail(&mut code_tail, ch);
      } else {
        line_has_code = true;
        current_has_code = true;
        prev_code_char = last_code_char;
        last_code_char = Some(ch);
        push_code_tail(&mut code_tail, ch);
      }
      current.push(ch);
    }

    i += 1;
  }

  let stmt = current.trim().to_string();
  if !stmt.is_empty() && current_has_code {
    statements.push(stmt);
  }

  if statements.is_empty() {
    statements.push(String::new());
  }

  statements
}

/// Try to evaluate a simple function call without full parsing.
/// Returns Some(result) if successfully handled, None if needs full parsing.
/// Report a boolean fast-path result both as text and as an expression.
/// Recorded after the argument scan, so an element this path evaluated on
/// the way (`MemberQ[{f[1], 2}, 2]`) cannot be left behind as the result.
fn bool_fast_path_result(value: bool) -> String {
  let text = if value { "True" } else { "False" };
  set_fast_path_result_expr(syntax::Expr::Identifier(text.to_string()));
  text.to_string()
}

fn try_fast_function_call(
  input: &str,
) -> Option<Result<String, InterpreterError>> {
  // Pattern: FunctionName[arg1, arg2, ...]
  // Must start with a letter and have exactly one balanced [...] pair at the end

  let open_bracket = input.find('[')?;
  if !input.ends_with(']') {
    return None;
  }

  let func_name = &input[..open_bracket];
  // Validate function name is a simple identifier
  if func_name.is_empty()
    || !func_name
      .chars()
      .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
    || !func_name.chars().next().unwrap().is_ascii_alphabetic()
  {
    return None;
  }

  let args_str = &input[open_bracket + 1..input.len() - 1];

  // Check for nested brackets (indicates complex expression)
  let mut depth = 0;
  for c in args_str.chars() {
    match c {
      '[' => depth += 1,
      ']' => depth -= 1,
      _ => {}
    }
    if depth < 0 {
      return None; // Unbalanced
    }
  }
  // After processing, we should be at depth 0 for well-formed args

  // Split arguments by comma (respecting nested structures)
  let args = split_args(args_str);

  // Handle specific functions that are commonly called
  match func_name {
    "MemberQ" => {
      if args.len() != 2 {
        return None;
      }
      let elem_expr = args[1].trim();

      // If the second argument looks like a pattern, skip the fast path
      // and let the full evaluator handle it with proper pattern matching
      if elem_expr.contains('_')
        || elem_expr.starts_with("Repeated")
        || elem_expr.starts_with("Alternatives")
        || elem_expr.contains("Pattern[")
        || elem_expr.contains("Blank[")
      {
        return None;
      }

      // First arg should be a list, second is the element to find
      let list_str = args[0].trim();

      // Evaluate the element expression
      let Ok(target) = interpret(elem_expr) else {
        return None;
      };
      // A pattern needs real matching, not the literal comparison below.
      // The textual check above misses the heads that constrain a match
      // without spelling a blank (`Except[2]`, `Except[0]?NumericQ`), so
      // ask the canonical predicate once the element has been parsed.
      if syntax::string_to_expr(&target)
        .is_ok_and(|e| evaluator::pattern_matching::contains_pattern(&e))
      {
        return None;
      }

      // Parse the list
      if !list_str.starts_with('{') || !list_str.ends_with('}') {
        return None; // Not a literal list, need full parsing
      }

      let inner = &list_str[1..list_str.len() - 1];
      let list_elems = split_args(inner);

      // Check if target is in the list
      for elem in list_elems {
        let elem = elem.trim();
        // Evaluate the list element so it is compared in the same form the
        // target is: `interpret` renders a string literal without its
        // quotes, so comparing the raw source text made
        // `MemberQ[{"x"}, "x"]` False.
        let elem_val = match interpret(elem) {
          Ok(v) => v,
          Err(_) => elem.to_string(),
        };
        if elem_val == target {
          return Some(Ok(bool_fast_path_result(true)));
        }
      }
      Some(Ok(bool_fast_path_result(false)))
    }
    // First/Rest intentionally have no fast path: the AST
    // implementations carry the conformant ::nofirst/::norest/::normal
    // message behavior.
    _ => None,
  }
}

/// Split a comma-separated argument list, respecting nested structures
fn split_args(s: &str) -> Vec<String> {
  let mut args = Vec::new();
  let mut current = String::new();
  let mut depth = 0;

  for c in s.chars() {
    match c {
      '{' | '[' | '(' => {
        depth += 1;
        current.push(c);
      }
      '}' | ']' | ')' => {
        depth -= 1;
        current.push(c);
      }
      ',' if depth == 0 => {
        args.push(current.trim().to_string());
        current.clear();
      }
      _ => {
        current.push(c);
      }
    }
  }
  if !current.is_empty() {
    args.push(current.trim().to_string());
  }
  args
}

/// Parse and evaluate a single expression, returning the raw `Expr` so
/// callers can inspect the evaluated AST (e.g. to detect a held
/// `Manipulate[…]` call). Only the first top-level expression in
/// `input` is evaluated.
///
/// Unlike `interpret` this does not format the result as a string, so
/// held function calls like `Manipulate[…]` are preserved as
/// `Expr::FunctionCall` values.
/// The grammar's `Statement` rule alternatives, as they appear among a
/// `Program`'s children.
///
/// Every place that walks a parsed program has to agree on this set. Two bugs
/// came from copies of it drifting apart: a definition whose left side carries
/// a pattern parses as `FunctionDefinition`, and loops that only looked for
/// `Expression` silently threw it away. `interpret`'s own classifier (which
/// needs the pest pair, not an `Expr`) matches these same rules explicitly.
pub(crate) fn is_statement_rule(rule: Rule) -> bool {
  matches!(
    rule,
    Rule::Expression
      | Rule::FunctionDefinition
      | Rule::TagSetDelayed
      | Rule::TagSet
      | Rule::TagUnset
  )
}

/// Bring source text into the shape the grammar expects, exactly as
/// `interpret` does before parsing: LF line endings, expanded Wolfram
/// character escapes (`\.HH`, `\:HHHH`, `\OOO`), the modifier-letter
/// circumflex read as `^`, and a statement break at every top-level
/// newline.
///
/// Notebook cells store non-ASCII characters in escaped form, so without
/// the expansion a held expression — the `Manipulate` a Studio cell builds
/// its controls from — keeps the literal escape text where the evaluated
/// string has the character. And without the statement breaks, a cell
/// reading `f[x_] := x + 1⏎g[y_] := f[y]` parses as one statement with an
/// implicit multiplication across the line break, leaving only the first
/// symbol defined.
pub(crate) fn normalize_source(input: &str) -> String {
  let normalized = if input.contains('\r') {
    input.replace("\r\n", "\n").replace('\r', "\n")
  } else {
    input.to_string()
  };
  let normalized = if normalized.contains('\\') {
    expand_char_escapes(&normalized)
  } else {
    normalized
  };
  let normalized = normalize_circumflex_operator(&normalized);
  insert_statement_separators(normalized.trim())
}

/// Parse the program in `input` into its statements, without evaluating.
fn parse_statements(
  input: &str,
) -> Result<Vec<syntax::Expr>, InterpreterError> {
  Ok(
    parse_statements_with_lines(input)?
      .into_iter()
      .map(|(_, expr)| expr)
      .collect(),
  )
}

/// Parse source text into its statements, each with the source line it
/// starts on (the input unit its names are resolved in, see
/// [`evaluate_statements`]).
fn parse_statements_with_lines(
  input: &str,
) -> Result<Vec<(usize, syntax::Expr)>, InterpreterError> {
  let normalized = normalize_source(input);
  // A large literal — the data matrix a Manipulate control holds, or a
  // table a notebook defines — parses directly; pest's per-character rule
  // calls make it seconds per megabyte.
  if normalized.len() > 512
    && let Some(expr) = syntax::parse_literal_data(&normalized)
  {
    return Ok(vec![(1, expr)]);
  }
  let (normalized, hoisted_keys) =
    match syntax::hoist_large_literals(&normalized) {
      Some((src, keys)) => (src, keys),
      None => (normalized, Vec::new()),
    };
  let converted = (|| {
    let mut pairs = parse(&normalized).map_err(|e| {
      InterpreterError::EvaluationError(format!("Parse error: {e}"))
    })?;
    let program = pairs.next().ok_or(InterpreterError::EmptyInput)?;
    if program.as_rule() != Rule::Program {
      return Err(InterpreterError::EvaluationError(format!(
        "Expected Program, got {:?}",
        program.as_rule()
      )));
    }
    let mut lines = LineCounter::new(&normalized);
    Ok(
      program
        .into_inner()
        .filter(|node| is_statement_rule(node.as_rule()))
        .map(|node| {
          (
            lines.line_at(node.as_span().start()),
            syntax::read_expr(node),
          )
        })
        .collect(),
    )
  })();
  syntax::release_hoisted_literals(&hoisted_keys);
  converted
}

/// Parse source text into a single expression *without* evaluating it, so
/// held and unevaluated forms stay intact. Several statements come back as
/// one `CompoundExpression`, the way `a; b` reads.
pub fn parse_to_expr(input: &str) -> Result<syntax::Expr, InterpreterError> {
  let mut statements = parse_statements(input)?;
  match statements.len() {
    0 => Err(InterpreterError::EmptyInput),
    1 => Ok(statements.remove(0)),
    _ => Ok(syntax::Expr::CompoundExpr(statements)),
  }
}

pub fn interpret_to_expr(
  input: &str,
) -> Result<syntax::Expr, InterpreterError> {
  // Evaluate every statement and return the last value, as `interpret` does.
  // Returning at the first `Expression` made `"a = 1; {a}"` come back as `1`,
  // and skipping the other `Statement` alternatives dropped a definition
  // whose left side carries a pattern (`f[x_] := …`) on the floor.
  evaluate_statements(&parse_statements_with_lines(input)?)
}

/// Evaluate parsed statements in order and return the last value.
///
/// Names are resolved as `interpret` resolves them: a whole source line at
/// once, against the contexts open when that line starts. So a symbol a
/// package loaded on an earlier line exports (`ConvexHull` after
/// `Needs["ComputationalGeometry`"]`) is that package's symbol, not a fresh
/// `Global`` one.
fn evaluate_statements(
  statements: &[(usize, syntax::Expr)],
) -> Result<syntax::Expr, InterpreterError> {
  with_entry_stack(|| {
    let mut last: Option<syntax::Expr> = None;
    let mut resolved: Vec<syntax::Expr> = Vec::new();
    let mut idx = 0;
    while idx < statements.len() {
      let line = statements[idx].0;
      let line_end = statements[idx..]
        .iter()
        .position(|(l, _)| *l != line)
        .map_or(statements.len(), |n| idx + n);
      resolved.clear();
      resolved.extend(
        statements[idx..line_end]
          .iter()
          .map(|(_, expr)| evaluator::contexts::rewrite(expr)),
      );
      for expr in &resolved {
        last =
          Some(settle_termination(evaluator::evaluate_expr_to_expr(expr))?);
      }
      idx = line_end;
    }
    last.ok_or(InterpreterError::EmptyInput)
  })
}

/// Run `evaluate` with the output capture buffers and visual mode that a
/// notebook-style host expects, and collect everything it produced into an
/// [`InterpretResult`]. Shared by the text and expression entry points so
/// the two cannot drift apart.
fn with_capture<F>(evaluate: F) -> Result<InterpretResult, InterpreterError>
where
  F: FnOnce() -> Result<String, InterpreterError>,
{
  // Clear the capture buffers
  clear_captured_stdout();
  clear_captured_graphics();
  clear_captured_graphicsbox();
  clear_captured_warnings();
  clear_captured_output_svg();
  clear_captured_sound();
  // Drop any structured result left over from a previous evaluation, so a
  // failed or value-less one cannot report the older tree.
  take_last_result_expr();

  // Enable visual mode for display wrapper rendering (e.g. TableForm → Grid SVG)
  VISUAL_MODE.with(|v| *v.borrow_mut() = true);

  // Capture the top-level Expr so `%` resolves to this cell's result in
  // subsequent evaluations. The cache is set at the moment evaluation
  // completes (inside the dispatch loop) via `set_last_output`, so we
  // do nothing here besides keep the value put there.
  let result = evaluate();

  // Reset visual mode
  VISUAL_MODE.with(|v| *v.borrow_mut() = false);

  let result = result?;
  let expr = take_last_result_expr();

  // Get the captured output
  let stdout = get_captured_stdout();
  let graphics = get_captured_graphics();
  let output_svg = get_captured_output_svg();
  let sound = get_captured_sound();
  let warnings = get_captured_warnings();

  // When `Information[…]` (or the `?sym` / `?Plot*` shortcuts) captured a
  // styled SVG card, suppress the textual `InformationData[…]` echo so the
  // visual host (playground, woxi-studio) shows only the graphical card.
  // The CLI path is unaffected because it calls `interpret()` directly.
  let result = if graphics.is_some()
    && (result.starts_with("InformationData[")
      || result.starts_with("InformationDataGrid["))
    && (result.ends_with("|>]")
      || result.ends_with("False]")
      || result.ends_with("True]"))
  {
    String::new()
  } else {
    result
  };

  // Return stdout, result, and any graphical output
  Ok(InterpretResult {
    stdout,
    result,
    expr,
    graphics,
    output_svg,
    sound,
    warnings,
  })
}

/// New interpret function that returns both stdout and the result
pub fn interpret_with_stdout(
  input: &str,
) -> Result<InterpretResult, InterpreterError> {
  with_capture(|| interpret(input))
}

/// Evaluate an already-built expression tree, capturing stdout, graphics and
/// warnings the way [`interpret_with_stdout`] does for source text. Lets a
/// host submit an expression it constructed itself — the Python bindings'
/// `evaluate_expr` — without going through a string round-trip.
pub fn interpret_expr_with_stdout(
  expr: &syntax::Expr,
) -> Result<InterpretResult, InterpreterError> {
  with_capture(|| {
    with_entry_stack(|| {
      let evaluated =
        settle_termination(evaluator::evaluate_expr_to_expr(expr))?;
      Ok(format_top_level_result(evaluated, 0))
    })
  })
}

pub fn func_attrs_contains(func_name: &str, attr: u32) -> bool {
  FUNC_ATTRS.with(|m| {
    m.borrow()
      .get(func_name)
      .is_some_and(|attrs| attrs.contains(attr))
  })
}

pub fn func_attrs_removed_contains(func_name: &str, attr: u32) -> bool {
  FUNC_ATTRS_REMOVED.with(|m| {
    m.borrow()
      .get(func_name)
      .is_some_and(|attrs| attrs.contains(attr))
  })
}

fn store_function_definition(
  pair: Pair<Rule>,
) -> Result<Option<String>, InterpreterError> {
  use evaluator::Attributes as A;
  // FunctionDefinition  :=  Identifier "[" (Pattern ("," Pattern)*)? "]" ":=" Expression
  // pest pairs are not Clone, so capture the source slices around ":=".
  let (raw_lhs, raw_rhs) = {
    let span = pair.as_span().as_str();
    span.split_once(":=").map_or_else(
      || (span.trim().to_string(), String::new()),
      |(l, r)| (l.trim().to_string(), r.trim().to_string()),
    )
  };
  let mut inner = pair.into_inner();
  let func_name = syntax::resolve_head_name(&inner.next().unwrap()); // Identifier

  // A symbol holding an association gains a key rather than a DownValue:
  // `s = <|"a" -> 1|>; s[n_Integer] := n + 100` writes the entry
  // `n_Integer :> n + 100`, which no lookup ever matches. `set_delayed_ast`
  // knows that rule, so hand the definition to it rather than storing one.
  let holds_association = ENV.with(|e| {
    matches!(
      e.borrow().get(&func_name),
      Some(StoredValue::Association(_))
    )
  });
  // Likewise a head bound to another symbol or call: with `g = f`,
  // `g[x_] := …` defines `f[x_]`, which `set_delayed_ast` works out.
  if (holds_association
    || evaluator::assignment::lhs_head_is_rebound(&func_name)
    || evaluator::assignment::protected_value(&func_name).is_some())
    && let Ok(lhs_expr) = syntax::string_to_expr(&raw_lhs)
    && let Ok(rhs_expr) = syntax::string_to_expr(&raw_rhs)
  {
    let result = evaluator::assignment::set_delayed_ast(&lhs_expr, &rhs_expr)?;
    return Ok(match &result {
      syntax::Expr::Identifier(s) if s == "$Failed" => Some(s.clone()),
      _ => None,
    });
  }

  // Reject assignments to built-in Protected heads (e.g. `Sin`,
  // `Plus`, …). wolframscript emits `SetDelayed::write: Tag <h>
  // in <lhs> is Protected.` and returns `$Failed`. Special case:
  // `N[sym, …] := body` is stored as an NValue on `sym` instead
  // of as a DownValue on `N`, so wolframscript allows it even
  // though `N` is Protected. Treat that pattern as not-rejected.
  // Heads where wolframscript allows DownValue-shaped assignment
  // (the rule is redirected to a per-symbol mechanism — NValues
  // for `N`, Messages for `MessageName`, Format/Default/Options
  // for the formatting heads, etc.).
  let allows_redirected_rule = matches!(
    func_name.as_str(),
    "N" | "MessageName" | "Format" | "Default" | "Options"
  );
  let is_n_value_assignment = allows_redirected_rule;
  let was_unprotected = func_attrs_removed_contains(&func_name, A::Protected);
  let is_builtin_protected = !is_n_value_assignment
    && !was_unprotected
    && evaluator::get_builtin_attributes(&func_name).contains(A::Protected);
  let is_user_protected = func_attrs_contains(&func_name, A::Protected);
  if is_builtin_protected || is_user_protected {
    let (tag, ret) = if is_builtin_protected && !is_user_protected {
      ("SetDelayed::write", Some("$Failed".to_string()))
    } else {
      ("SetDelayed::wrsym", None)
    };
    emit_message(&match syntax::string_to_expr(&raw_lhs) {
      Ok(lhs) => syntax::format_message_with_expr(
        &format!("{tag}: Tag {func_name} in "),
        &lhs,
        " is Protected.",
      ),
      Err(_) => format!("{tag}: Tag {func_name} in {raw_lhs} is Protected."),
    });
    return Ok(ret);
  }

  // Collect all pattern parameters with their optional conditions, defaults, and head constraints
  let mut params = Vec::new();
  let mut conditions: Vec<Option<syntax::Expr>> = Vec::new();
  let mut defaults: Vec<Option<syntax::Expr>> = Vec::new();
  let mut heads: Vec<Option<String>> = Vec::new();
  let mut blank_types: Vec<u8> = Vec::new();
  let mut body_pair = None;

  // The dispatch condition for a `?test` slot. A plain Blank (`bt == 1`)
  // binds `param` to a single expression, so `test[param]` checks it
  // directly. A BlankSequence/BlankNullSequence (`bt >= 2`) binds `param`
  // to a `Sequence[...]` of zero or more matched arguments instead —
  // applying `test` to that directly would splice it into `test`'s own
  // argument list at evaluation time (`test[Sequence[a, b]]` becomes the
  // two-argument call `test[a, b]`, and `test[Sequence[]]` becomes
  // `test[]`), rather than testing each element the way `x___?test`
  // matches in real Wolfram (vacuously true when the sequence is empty).
  // A `__StructuralPattern__` marker routes such a slot through
  // `structural_slot_match` in `evaluate_functions.rs`, which checks the
  // test against each element individually.
  fn pattern_test_condition(
    param_name: &str,
    head: Option<String>,
    bt: u8,
    test_expr: syntax::Expr,
  ) -> syntax::Expr {
    if bt >= 2 {
      syntax::Expr::FunctionCall {
        name: "__StructuralPattern__".to_string(),
        args: vec![
          syntax::Expr::Identifier(param_name.to_string()),
          syntax::Expr::PatternTest {
            name: param_name.to_string(),
            head,
            blank_type: bt,
            test: Box::new(test_expr),
          },
        ]
        .into(),
      }
    } else {
      syntax::Expr::FunctionCall {
        name: syntax::expr_to_string(&test_expr),
        args: vec![syntax::Expr::Identifier(param_name.to_string())].into(),
      }
    }
  }

  // The arguments as they were written.
  let mut written_args: Vec<syntax::Expr> = Vec::new();

  for item in inner {
    match item.as_rule() {
      Rule::Expression
      | Rule::ExpressionNoImplicit
      | Rule::CompoundExpression => {}
      // Its expression is kept as text.
      Rule::PatternCondition => {
        let mut parts = item.clone().into_inner();
        let name = parts.next().unwrap().as_str().to_owned();
        let test = syntax::pair_to_expr(parts.next().unwrap());
        let pattern = syntax::Expr::Pattern {
          name,
          head: None,
          blank_type: 1,
        };
        written_args.push(helpers::call("Condition", vec![pattern, test]));
      }
      _ => written_args.push(syntax::pair_to_expr(item.clone())),
    }
    match item.as_rule() {
      Rule::PatternCondition => {
        // PatternCondition = { PatternName ~ "_" ~ "/;" ~ ConditionExpr }
        let mut pat_inner = item.into_inner();
        let param_name = pat_inner.next().unwrap().as_str().to_owned();
        // The second child is the ConditionExpr
        let cond_pair = pat_inner.next().unwrap();
        let cond_expr = syntax::pair_to_expr(cond_pair);
        params.push(param_name);
        conditions.push(Some(cond_expr));
        defaults.push(None);
        heads.push(None);
        blank_types.push(1);
      }
      Rule::PatternOptionalSimple => {
        // PatternOptionalSimple = { PatternName ~ "_" ~ ":" ~ Term }
        let mut pat_inner = item.into_inner();
        let param_name = pat_inner.next().unwrap().as_str().to_owned();
        let default_pair = pat_inner.next().unwrap();
        let default_expr = syntax::pair_to_expr(default_pair);
        params.push(param_name);
        conditions.push(None);
        defaults.push(Some(default_expr));
        heads.push(None);
        blank_types.push(1);
      }
      Rule::PatternOptionalWithHead => {
        // PatternOptionalWithHead = { PatternName ~ "_" ~ Identifier ~ ":" ~ Term }
        let mut pat_inner = item.into_inner();
        let param_name = pat_inner.next().unwrap().as_str().to_owned();
        let head_name = pat_inner.next().unwrap().as_str().to_owned();
        let default_pair = pat_inner.next().unwrap();
        let default_expr = syntax::pair_to_expr(default_pair);
        params.push(param_name);
        conditions.push(None);
        defaults.push(Some(default_expr));
        heads.push(Some(head_name));
        blank_types.push(1);
      }
      Rule::PatternOptionalDefaultSimple => {
        // PatternOptionalDefaultSimple = { PatternName? ~ "_" ~ "." }
        let mut pat_inner = item.into_inner();
        let param_name =
          pat_inner.next().map_or_default(|p| p.as_str().to_owned());
        let position = params.len() + 1;
        params.push(param_name);
        conditions.push(None);
        // `x_.` resolves its default from `Default[func, position]` at
        // dispatch time. Store that as the placeholder so the runtime
        // lookup chain (which falls through to `Default[func]`) supplies
        // the user-set value (matching Wolfram's `f[x_.] := ...` +
        // `Default[f] = c` semantics).
        defaults.push(Some(helpers::call(
          "Default",
          vec![
            syntax::Expr::Identifier(func_name.clone()),
            syntax::Expr::Integer(position as i128),
          ],
        )));
        heads.push(None);
        blank_types.push(1);
      }
      Rule::PatternWithHead => {
        // Extract parameter name and head (e.g., "x_List" -> name="x", head="List")
        // The name is optional (`PatternName? ~ PatternBlanks ~ Identifier`),
        // so an anonymous `_String` yields the head as the only child.
        let full = item.as_str();
        let children: Vec<_> = item.into_inner().collect();
        let (param_name, head_name) = match children.as_slice() {
          [name, head, ..] => {
            (name.as_str().to_owned(), head.as_str().to_owned())
          }
          [head] => (String::new(), head.as_str().to_owned()),
          [] => (String::new(), String::new()),
        };
        let blank_count = full[param_name.len()..]
          .trim_start()
          .chars()
          .take_while(|&c| c == '_')
          .count();
        params.push(param_name);
        conditions.push(None);
        defaults.push(None);
        heads.push(Some(head_name));
        blank_types.push(blank_count.min(3) as u8);
      }
      Rule::PatternTest => {
        // PatternTest: x_?test or _?test or x_Head?test or _Head?test etc.
        let full_str = item.as_str();
        let mut pat_inner = item.into_inner();
        let first = pat_inner.next().unwrap();
        // `(x_)?test` — the brackets only group, so read the pattern they
        // hold and treat it as if it had been written without them.
        if first.as_rule() == Rule::PatternTestLhsParen {
          let inner = first.into_inner().next().map_or(
            syntax::Expr::Identifier(String::new()),
            syntax::pair_to_expr,
          );
          let test_expr = syntax::pair_to_expr(pat_inner.next().unwrap());
          let (param_name, head, bt) = match &inner {
            syntax::Expr::Pattern {
              name,
              head,
              blank_type,
            } => (name.clone(), head.clone(), *blank_type),
            _ => (format!("__pt{}", params.len()), None, 1u8),
          };
          let param_name = if param_name.is_empty() {
            format!("__pt{}", params.len())
          } else {
            param_name
          };
          conditions.push(Some(pattern_test_condition(
            &param_name,
            head.clone(),
            bt,
            test_expr,
          )));
          params.push(param_name);
          defaults.push(None);
          heads.push(head);
          blank_types.push(bt);
          continue;
        }
        let (param_name, remaining) = if first.as_rule() == Rule::PatternName {
          (first.as_str().to_owned(), pat_inner.next().unwrap())
        } else {
          // Anonymous blank _?test — generate a placeholder param name
          (format!("__pt{}", params.len()), first)
        };
        // Check for optional head (PatternTestHead)
        let (head, test_pair) = if remaining.as_rule() == Rule::PatternTestHead
        {
          (
            Some(remaining.as_str().to_owned()),
            pat_inner.next().unwrap(),
          )
        } else {
          (None, remaining)
        };
        // Extract blank_type from underscores between name and ?
        // Skip auto-generated names when computing offset
        let name_offset = if param_name.starts_with("__pt") {
          0
        } else {
          param_name.len()
        };
        let bt = full_str[name_offset..]
          .chars()
          .take_while(|&c| c == '_')
          .count()
          .min(3) as u8;
        let test_expr = syntax::pair_to_expr(test_pair);
        // Build condition: testFunc[paramName] for a plain Blank, or a
        // per-element structural check for a BlankSequence/BlankNullSequence
        // (see `pattern_test_condition`).
        let cond_expr =
          pattern_test_condition(&param_name, head.clone(), bt, test_expr);
        params.push(param_name);
        conditions.push(Some(cond_expr));
        defaults.push(None);
        heads.push(head);
        blank_types.push(bt);
      }
      Rule::PatternSimple => {
        // Extract parameter name and blank type from pattern
        // "x_" -> (name="x", blank_type=1), "u__" -> (name="u", blank_type=2), "v___" -> (name="v", blank_type=3)
        // The rule's span can carry trailing whitespace — pest skips it
        // inside the rule, before the closing lookahead — so `f[x_ ] := x`
        // would otherwise store the parameter as `"x_ "` with no blank,
        // leaving `x` unbound in the body.
        let s = item.as_str().trim();
        let blank_count = s.chars().rev().take_while(|&c| c == '_').count();
        let name = s[..s.len() - blank_count].trim_end();
        params.push(name.to_owned());
        conditions.push(None);
        defaults.push(None);
        heads.push(None);
        blank_types.push(blank_count.min(3) as u8);
      }
      Rule::Expression
      | Rule::ExpressionNoImplicit
      | Rule::CompoundExpression => {
        body_pair = Some(item);
      }
      _ => {}
    }
  }

  // Convert body to AST instead of storing as string
  let raw_body_expr = syntax::read_expr(body_pair.ok_or_else(|| {
    InterpreterError::EvaluationError("Missing function body".into())
  })?);

  // `f[x_] := Evaluate[body]` evaluates `body` once, when the definition is
  // made, and stores the result.
  let raw_body_expr =
    evaluator::assignment::evaluate_forced_body(raw_body_expr)?;

  // f[x_] := body /; test parses as `body = Condition[actual_body, test]`.
  // Keep the Condition wrapper on the stored body so DownValues can show
  // the original `body /; test` form. Dispatch treats `Condition[expr,
  // False]` as "skip this rule", which preserves the runtime guard
  // behavior even though we no longer mirror the test in the parameter
  // condition slots.
  let body_expr = if let syntax::Expr::FunctionCall { ref name, args: _ } =
    raw_body_expr
    && name == "Condition"
  {
    raw_body_expr
  } else {
    raw_body_expr
  };

  for (position, name) in params.iter_mut().enumerate() {
    *name = evaluator::assignment::slot_name(name, position);
  }

  // The test of an argument (`f[x_, y_ /; y > x]`) sees the variables of
  // that argument alone. One naming a variable of another argument is
  // matched on its own, as is one on a repeated variable.
  if written_args.len() == params.len() {
    let names: Vec<Vec<String>> = written_args
      .iter()
      .map(evaluator::scoping::pattern_variable_names)
      .collect();
    for (i, written) in written_args.iter().enumerate() {
      let syntax::Expr::FunctionCall { name, args } = written else {
        continue;
      };
      let foreign = name == "Condition"
        && args.len() == 2
        && names.iter().enumerate().any(|(j, others)| {
          j != i
            && others
              .iter()
              .any(|v| functions::polynomial_ast::contains_var(&args[1], v))
        });
      if foreign {
        params[i] = format!("__sp{i}");
        conditions[i] = Some(helpers::call(
          "__StructuralPattern__",
          vec![syntax::Expr::Identifier(params[i].clone()), written.clone()],
        ));
      }
    }
  }

  // A pattern variable repeated across the argument list (`f[i_, i_] := …`)
  // constrains the arguments to be identical; lower it before the definition
  // is filed so dispatch enforces it.
  evaluator::assignment::constrain_repeated_params(
    &mut params,
    &mut conditions,
    &heads,
    &blank_types,
  );

  // Resolve the definition's symbols against the contexts open while the
  // line is read: the head, the pattern variables (symbols of their own in
  // the Wolfram Language), the head constraints and everything in the body.
  // Outside a package every one of these resolves to itself.
  let (func_name, params, conditions, defaults, heads, body_expr, written) = {
    use evaluator::contexts::{resolve, rewrite};
    let rewrite_opt = |e: &Option<syntax::Expr>| e.as_ref().map(rewrite);
    (
      resolve(&func_name),
      params.iter().map(|p| resolve(p)).collect::<Vec<_>>(),
      conditions.iter().map(rewrite_opt).collect::<Vec<_>>(),
      defaults.iter().map(rewrite_opt).collect::<Vec<_>>(),
      heads
        .iter()
        .map(|h| h.as_ref().map(|h| resolve(h)))
        .collect::<Vec<_>>(),
      rewrite(&body_expr),
      evaluator::definitions::WrittenRule {
        lhs: rewrite(&helpers::call(&func_name, written_args)),
        rhs: rewrite(&body_expr),
        delayed: true,
      },
    )
  };

  evaluator::stored_rule::insert_down_value(
    &func_name,
    evaluator::stored_rule::StoredRule::new((
      params,
      conditions,
      defaults,
      heads,
      blank_types,
      body_expr,
    ))
    .written_as(written),
    false,
  );
  Ok(None)
}

/// Handle TagSetDelayed: tag /: f[args...] := body  (evaluate_rhs=false)
/// Handle TagSet:        tag /: f[args...] = body   (evaluate_rhs=true)
/// Stores an upvalue definition for `tag` that fires when `f` is called
/// with arguments containing `tag` as a head.
///
/// The pest node's names are read against the contexts open right now —
/// `Pk /: Keys[Pk] := …` inside a package tags `P`Pk`, not a `Global`` one —
/// and the definition itself is left to `tag_set_delayed_ast`, the same
/// code path a `TagSetDelayed[…]` reached through evaluation takes.
fn store_tag_set_delayed(
  pair: Pair<Rule>,
  evaluate_rhs: bool,
) -> Result<Option<String>, InterpreterError> {
  let mut inner = pair.into_inner();
  // First child: tag identifier (e.g. `g` in `g /: f[g[x_]] := …`), then the
  // LHS function call, then the body.
  let tag = syntax::Expr::Identifier(inner.next().unwrap().as_str().to_owned());
  let lhs = syntax::pair_to_expr(inner.next().unwrap());
  let body = syntax::read_expr(inner.next().unwrap());
  let rewrite = evaluator::contexts::rewrite;
  let result = evaluator::assignment::tag_set_delayed_ast(
    &rewrite(&tag),
    &rewrite(&lhs),
    &rewrite(&body),
    evaluate_rhs,
  )?;
  if evaluate_rhs {
    Ok(Some(syntax::expr_to_string(&result)))
  } else if matches!(&result, syntax::Expr::Identifier(s) if s == "$Failed") {
    // A definition that could not be stored — a tag too deep to be found
    // again — answers `$Failed`, and that answer is shown. A stored one
    // answers `Null`, which is not.
    Ok(Some(syntax::expr_to_string(&result)))
  } else {
    Ok(None)
  }
}

/// Handle TagUnset: tag /: f[args...] =.  (removes an upvalue)
fn execute_tag_unset(
  pair: Pair<Rule>,
) -> Result<Option<String>, InterpreterError> {
  let mut inner = pair.into_inner();
  let tag = syntax::Expr::Identifier(inner.next().unwrap().as_str().to_owned());
  let lhs = syntax::pair_to_expr(inner.next().unwrap());
  let rewrite = evaluator::contexts::rewrite;
  let result =
    evaluator::assignment::tag_unset_ast(&rewrite(&tag), &rewrite(&lhs))?;
  Ok(
    (!matches!(&result, syntax::Expr::Identifier(s) if s == "Null"))
      .then(|| syntax::expr_to_string(&result)),
  )
}
