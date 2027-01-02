use super::*;
use std::cell::RefCell;
use std::collections::HashMap;

// Stream registry for open streams (InputStream/OutputStream)
#[derive(Clone, Debug)]
enum StreamKind {
  Text(String), // content of the string
  // Only the native build opens files: `OpenRead`/`OpenWrite`/`OpenAppend`
  // are compiled out on wasm, where there is no local filesystem.
  #[cfg(not(target_arch = "wasm32"))]
  File(String), // file path
  // A file specification starting with `!` names an external command
  // instead of a file; the command runs through the shell and its
  // standard output is what the stream reads.
  #[cfg(not(target_arch = "wasm32"))]
  Command(std::rc::Rc<RefCell<CommandStreamState>>),
  // The write end of the same convention: `OpenWrite["!command"]` feeds
  // what is written to it into the command's standard input.
  #[cfg(not(target_arch = "wasm32"))]
  CommandSink(std::rc::Rc<RefCell<CommandSinkState>>),
  // The output stream wolframscript opens on a socket the first time
  // something is written to it, named `"out-<uuid>"`. Writing to it writes
  // to the socket.
  #[cfg(not(target_arch = "wasm32"))]
  Socket(String),
}

/// State of a `"!command"` stream: the running child process plus the part
/// of its standard output consumed so far. Output already handed out has to
/// stay addressable because streams are position-indexed, so it is kept in
/// `buffer` rather than discarded.
///
/// The buffer holds raw bytes so `BinaryRead` sees the command's output
/// unaltered; text reads decode it lossily, which leaves byte offsets and
/// string offsets in step for the valid UTF-8 that text reads assume.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
struct CommandStreamState {
  child: Option<std::process::Child>,
  reader: Option<std::io::BufReader<std::process::ChildStdout>>,
  buffer: Vec<u8>,
  eof: bool,
}

/// State of a `"!command"` output stream: the running child process and the
/// handle on its standard input. Closing the stream drops the handle, which
/// is the command's end-of-input, and then waits for it to finish.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
struct CommandSinkState {
  child: Option<std::process::Child>,
  stdin: Option<std::process::ChildStdin>,
}

/// Build the shell invocation that runs `command`.
#[cfg(not(target_arch = "wasm32"))]
fn shell_command(command: &str) -> std::process::Command {
  let mut cmd = if cfg!(target_os = "windows") {
    std::process::Command::new("cmd")
  } else {
    std::process::Command::new("sh")
  };
  cmd.arg(if cfg!(target_os = "windows") {
    "/C"
  } else {
    "-c"
  });
  cmd.arg(command);
  cmd
}

/// Start `command` through the shell, with its standard output piped back
/// to us. Standard input and standard error are inherited so that filters
/// like `"!cat"` or `"!grep foo"` read the script's own input and report
/// their errors on the terminal, as they do in wolframscript.
#[cfg(not(target_arch = "wasm32"))]
fn spawn_command_stream(command: &str) -> std::io::Result<CommandStreamState> {
  use std::process::Stdio;
  let mut child = shell_command(command)
    .stdin(Stdio::inherit())
    .stdout(Stdio::piped())
    .stderr(Stdio::inherit())
    .spawn()?;
  let reader = child.stdout.take().map(std::io::BufReader::new);
  Ok(CommandStreamState {
    child: Some(child),
    reader,
    buffer: Vec::new(),
    eof: false,
  })
}

/// Start `command` through the shell with its standard input piped from us.
/// Its output streams straight to the terminal, as it does in wolframscript.
#[cfg(not(target_arch = "wasm32"))]
fn spawn_command_sink(command: &str) -> std::io::Result<CommandSinkState> {
  use std::process::Stdio;
  let mut child = shell_command(command)
    .stdin(Stdio::piped())
    .stdout(Stdio::inherit())
    .stderr(Stdio::inherit())
    .spawn()?;
  let stdin = child.stdin.take();
  Ok(CommandSinkState {
    child: Some(child),
    stdin,
  })
}

/// Feed `bytes` to an open command sink. `false` if the command is gone —
/// it exited early, or the stream has already been closed.
#[cfg(not(target_arch = "wasm32"))]
fn command_sink_write(state: &RefCell<CommandSinkState>, bytes: &[u8]) -> bool {
  use std::io::Write;
  let mut state = state.borrow_mut();
  let Some(stdin) = state.stdin.as_mut() else {
    return false;
  };
  stdin.write_all(bytes).is_ok() && stdin.flush().is_ok()
}

/// Close a command sink: drop the pipe so the command sees end-of-input,
/// then wait for it to finish so its output lands before evaluation goes on.
#[cfg(not(target_arch = "wasm32"))]
fn command_sink_close(state: &RefCell<CommandSinkState>) {
  let mut state = state.borrow_mut();
  drop(state.stdin.take());
  if let Some(mut child) = state.child.take() {
    let _ = child.wait();
  }
}

/// Run `command` through the shell, feed it `input`, and wait for it.
/// `false` if the shell could not be started at all.
#[cfg(not(target_arch = "wasm32"))]
fn run_command_with_input(command: &str, input: &[u8]) -> bool {
  let Ok(state) = spawn_command_sink(command) else {
    return false;
  };
  let state = RefCell::new(state);
  command_sink_write(&state, input);
  command_sink_close(&state);
  true
}

/// Release the pipe and reap the child once its output is exhausted.
#[cfg(not(target_arch = "wasm32"))]
fn command_stream_finish(state: &mut CommandStreamState) {
  state.eof = true;
  state.reader = None;
  if let Some(mut child) = state.child.take() {
    let _ = child.wait();
  }
}

/// Pull one more line of the child's output into the buffer.
/// Returns `false` once the command's output is exhausted.
#[cfg(not(target_arch = "wasm32"))]
fn command_stream_read_line(state: &mut CommandStreamState) -> bool {
  use std::io::BufRead;
  if state.eof {
    return false;
  }
  let Some(reader) = state.reader.as_mut() else {
    command_stream_finish(state);
    return false;
  };
  let mut chunk: Vec<u8> = Vec::new();
  match reader.read_until(b'\n', &mut chunk) {
    Ok(0) | Err(_) => {
      command_stream_finish(state);
      false
    }
    Ok(_) => {
      state.buffer.extend_from_slice(&chunk);
      true
    }
  }
}

/// Pull the rest of the child's output into the buffer.
#[cfg(not(target_arch = "wasm32"))]
fn command_stream_read_all(state: &mut CommandStreamState) {
  while command_stream_read_line(state) {}
}

/// Stop a command stream that is closed before its output ran out, so a
/// still-running command (`"!yes"`, an interactive filter) does not keep
/// the interpreter waiting.
#[cfg(not(target_arch = "wasm32"))]
fn command_stream_close(state: &RefCell<CommandStreamState>) {
  let mut state = state.borrow_mut();
  state.reader = None;
  if let Some(mut child) = state.child.take() {
    let _ = child.kill();
    let _ = child.wait();
  }
  state.eof = true;
}

/// Run `command` through the shell and return the bytes it writes to
/// standard output. `None` if the shell could not be started at all.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn run_command_capture_bytes(command: &str) -> Option<Vec<u8>> {
  let mut state = spawn_command_stream(command).ok()?;
  command_stream_read_all(&mut state);
  Some(state.buffer)
}

/// Run `command` through the shell and return everything it writes to
/// standard output as text. `None` if the shell could not be started at all.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn run_command_capture(command: &str) -> Option<String> {
  run_command_capture_bytes(command)
    .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
}

/// `RunProcess[cmd, (prop, (input,)) opts…]` — see the dispatch arm.
#[cfg(not(target_arch = "wasm32"))]
fn run_process_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  use std::io::{Read, Write};
  use std::process::{Command, Stdio};

  let is_option =
    |e: &Expr| matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. });
  let positional: Vec<&Expr> =
    args.iter().take_while(|a| !is_option(a)).collect();
  let options: Vec<&Expr> = args.iter().skip(positional.len()).collect();
  if positional.is_empty()
    || positional.len() > 3
    || !options.iter().all(|o| is_option(o))
  {
    return Ok(unevaluated("RunProcess", args));
  }

  // The program and its arguments: a string is a program name, a list is
  // the program followed by its arguments. Neither goes through a shell.
  let words: Vec<String> = match positional[0] {
    Expr::String(s) => vec![s.clone()],
    Expr::List(items) => {
      let mut words = Vec::with_capacity(items.len());
      for item in items {
        match item {
          Expr::String(s) => words.push(s.clone()),
          other => words.push(crate::syntax::expr_to_string(other)),
        }
      }
      words
    }
    _ => return Ok(unevaluated("RunProcess", args)),
  };
  let Some((program, program_args)) = words.split_first() else {
    return Ok(unevaluated("RunProcess", args));
  };

  // Which of the results to return.
  let property = match positional.get(1) {
    None => None,
    Some(Expr::Identifier(a)) if a == "All" => None,
    Some(Expr::String(p))
      if matches!(
        p.as_str(),
        "ExitCode" | "StandardOutput" | "StandardError"
      ) =>
    {
      Some(p.clone())
    }
    Some(other) => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "RunProcess::pbad: ",
        other,
        " is not a valid RunProcess property.",
      ));
      return Ok(fail_expr());
    }
  };
  let input: Option<String> = match positional.get(2) {
    None => None,
    Some(Expr::String(s)) => Some(s.clone()),
    Some(other) => Some(crate::syntax::expr_to_string(other)),
  };

  let mut directory: Option<std::path::PathBuf> = None;
  // `Inherited` (the default) keeps the interpreter's environment; anything
  // else replaces it outright.
  let mut environment: Option<Vec<(String, String)>> = None;
  for option in options {
    let (Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    }) = option
    else {
      continue;
    };
    let Expr::Identifier(name) = pattern.as_ref() else {
      continue;
    };
    let value = crate::evaluator::evaluate_expr_to_expr(replacement)?;
    match name.as_str() {
      "ProcessDirectory" => {
        if let Expr::String(dir) = &value {
          directory = Some(crate::vfs::resolve(dir));
        }
      }
      "ProcessEnvironment" => {
        let pairs: Vec<(Expr, Expr)> = match &value {
          Expr::Association(pairs) => pairs.clone(),
          Expr::List(rules) => rules
            .iter()
            .filter_map(|r| match r {
              Expr::Rule {
                pattern,
                replacement,
              }
              | Expr::RuleDelayed {
                pattern,
                replacement,
              } => Some(((**pattern).clone(), (**replacement).clone())),
              _ => None,
            })
            .collect(),
          _ => continue,
        };
        let text = |e: &Expr| match e {
          Expr::String(s) => s.clone(),
          other => crate::syntax::expr_to_string(other),
        };
        environment = Some(
          pairs
            .iter()
            .map(|(key, val)| (text(key), text(val)))
            .collect(),
        );
      }
      _ => {}
    }
  }

  let not_found = || {
    crate::emit_message(&format!(
      "RunProcess::pnfd: Program {program} not found. Check Environment[\"PATH\"]."
    ));
    Ok(fail_expr())
  };
  // A replaced environment also replaces the search path: the program name
  // is looked up in *its* `PATH`, not the interpreter's, which is the only
  // one `Command` would consult. So an environment that carries no `PATH`
  // finds nothing but an absolute or explicitly relative name. Windows reads
  // either slash, so a name carrying either one is already a path there.
  let names_a_path =
    program.contains(path_separators(std::path::MAIN_SEPARATOR));
  let resolved: std::path::PathBuf = match &environment {
    Some(env) if !names_a_path => {
      let path = env
        .iter()
        .find(|(key, _)| key == "PATH")
        .map_or_default(|(_, value)| value.as_str());
      let Some(found) = std::env::split_paths(path)
        .map(|dir| dir.join(program))
        .find(|candidate| candidate.is_file())
      else {
        return not_found();
      };
      found
    }
    _ => program.into(),
  };

  let mut command = Command::new(resolved);
  command.args(program_args);
  if let Some(directory) = directory {
    command.current_dir(directory);
  }
  if let Some(environment) = environment {
    command.env_clear();
    for (key, value) in environment {
      command.env(key, value);
    }
  }
  command
    .stdin(if input.is_some() {
      Stdio::piped()
    } else {
      Stdio::null()
    })
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

  let Ok(mut child) = command.spawn() else {
    return not_found();
  };
  // Feed the input on its own thread: a program that writes a lot before
  // reading would otherwise deadlock against our reads below.
  let feeder = input.and_then(|text| {
    child.stdin.take().map(|mut stdin| {
      std::thread::spawn(move || {
        let _ = stdin.write_all(text.as_bytes());
      })
    })
  });
  let stderr_reader = child.stderr.take().map(|mut stderr| {
    std::thread::spawn(move || {
      let mut buf = Vec::new();
      let _ = stderr.read_to_end(&mut buf);
      buf
    })
  });
  let mut stdout_bytes = Vec::new();
  if let Some(mut stdout) = child.stdout.take() {
    let _ = stdout.read_to_end(&mut stdout_bytes);
  }
  let stderr_bytes = stderr_reader
    .and_then(|t| t.join().ok())
    .unwrap_or_default();
  if let Some(t) = feeder {
    let _ = t.join();
  }
  let status = child.wait();

  // A process that was killed by a signal has no exit code.
  let exit_code = match status {
    Ok(s) => s
      .code()
      .map_or_else(|| id_expr("None"), |c| Expr::Integer(i128::from(c))),
    Err(_) => id_expr("None"),
  };
  let stdout =
    Expr::String(String::from_utf8_lossy(&stdout_bytes).into_owned());
  let stderr =
    Expr::String(String::from_utf8_lossy(&stderr_bytes).into_owned());

  Ok(match property.as_deref() {
    Some("ExitCode") => exit_code,
    Some("StandardOutput") => stdout,
    Some("StandardError") => stderr,
    _ => Expr::Association(vec![
      (str_expr("ExitCode"), exit_code),
      (str_expr("StandardOutput"), stdout),
      (str_expr("StandardError"), stderr),
    ]),
  })
}

/// Split a Wolfram file specification into the external command it names.
/// `"!sort -u"` runs `sort -u`; anything without the leading `!` is a
/// plain file path.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn command_file_spec(spec: &str) -> Option<&str> {
  spec.strip_prefix('!')
}

/// The two standard output streams, as `(name, id)`. Both are open for the
/// whole session and keep these fixed ids, which is why `register_stream`
/// hands out ids starting after them.
pub(crate) const STANDARD_STREAMS: [(&str, i128); 2] =
  [("stdout", 1), ("stderr", 2)];

/// The `OutputStream[name, id]` expression for a standard stream:
/// `OutputStream["stdout", 1]` for stdout, `OutputStream["stderr", 2]` for
/// stderr. This is what `$StandardOutputStream`, `$StandardErrorStream` and
/// `Streams[]` all hand out.
pub(crate) fn standard_stream_expr(is_stdout: bool) -> Expr {
  let (name, id) = STANDARD_STREAMS[usize::from(!is_stdout)];
  call("OutputStream", vec![str_expr(name), Expr::Integer(id)])
}

/// Recognize a channel that names one of the process's standard streams:
/// `Some(true)` for stdout, `Some(false)` for stderr. Covers the stream
/// names, the `$Output`/`$Messages` symbols and the `OutputStream[…]`
/// expressions `$StandardOutputStream` / `Streams[]` return.
///
/// Only the write functions ask, and those are native-only — the browser
/// has no process streams to write to.
#[cfg(not(target_arch = "wasm32"))]
fn standard_stream_channel(expr: &Expr) -> Option<bool> {
  let is_stdout = |name: &str| match name {
    "stdout" | "$Output" => Some(true),
    "stderr" | "$Messages" => Some(false),
    _ => None,
  };
  match expr {
    Expr::String(name) => is_stdout(name),
    Expr::Identifier(name) => is_stdout(name),
    // Only the standard streams' own ids count: a file stream that
    // happens to be named "stdout" is still a file.
    Expr::FunctionCall { name, args }
      if name == "OutputStream" && args.len() == 2 =>
    {
      let (Expr::String(stream_name), Expr::Integer(id)) = (&args[0], &args[1])
      else {
        return None;
      };
      STANDARD_STREAMS
        .iter()
        .any(|(n, i)| n == stream_name && i == id)
        .then(|| is_stdout(stream_name))
        .flatten()
    }
    _ => None,
  }
}

/// The registry id of an `InputStream[name, id]` / `OutputStream[name, id]`.
#[cfg(not(target_arch = "wasm32"))]
fn io_stream_id(expr: &Expr) -> Option<usize> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if (name != "InputStream" && name != "OutputStream") || args.len() != 2 {
    return None;
  }
  match &args[1] {
    Expr::Integer(id) => Some(*id as usize),
    _ => None,
  }
}

/// The path an open file stream keeps: the name resolved against the
/// working directory in force when the stream was opened, so reads and
/// writes stay pointed at the same file no matter where `SetDirectory`
/// moves afterwards. The stream's *name* keeps the spelling the caller
/// used.
#[cfg(not(target_arch = "wasm32"))]
fn stream_file_path(filename: &str) -> String {
  crate::vfs::resolve(filename).to_string_lossy().into_owned()
}

/// The components of a path, the way `FileNameSplit` reports them: split on
/// the separator, then drop *exactly one* trailing empty piece. `"/a/b/"` is
/// `{"", "a", "b"}` — the leading empty piece is what marks the path absolute
/// — while `"/a/b//"` keeps one empty piece at the end, just as an interior
/// `"a//b"` keeps its own. `FileNameDepth` is the length of this list, and
/// `FileNameTake`/`FileNameDrop` take and drop from it.
pub(crate) fn file_name_pieces(path: &str, sep: char) -> Vec<&str> {
  if path.is_empty() {
    return Vec::new();
  }
  let mut pieces: Vec<&str> = path.split(path_separators(sep)).collect();
  if pieces.last().is_some_and(|piece| piece.is_empty()) {
    pieces.pop();
  }
  pieces
}

/// The separators a path written for `sep`'s operating system may use.
/// Windows reads either slash, so both split a path there; on Unix a
/// backslash is an ordinary character in a file name and only `/` divides.
pub(crate) fn path_separators(sep: char) -> &'static [char] {
  if sep == '\\' { &['\\', '/'] } else { &['/'] }
}

/// The separator the `FileName*` functions work in: the one named by an
/// `OperatingSystem -> "Windows" | "Unix" | "MacOSX"` option among `args`,
/// or the host's own when none is given.
pub(crate) fn file_name_separator(args: &[Expr]) -> char {
  for arg in args {
    if let Expr::Rule {
      pattern,
      replacement,
    } = arg
      && matches!(pattern.as_ref(),
        Expr::Identifier(n) | Expr::Constant(n) if n == "OperatingSystem")
      && let Expr::String(os) = replacement.as_ref()
    {
      return if os == "Windows" { '\\' } else { '/' };
    }
  }
  std::path::MAIN_SEPARATOR
}

/// `DirectoryName[path]`, `DirectoryName[path, n]`, each optionally with
/// `OperatingSystem -> os` (or a list of such rules). `path` is a string or
/// `File[string]`. Every step trims trailing separators and cuts after the
/// last remaining one, so the result keeps the path's own spelling — on
/// Windows both `\` and `/` separate (see `path_separators`), which is what
/// lets `DirectoryName[$InputFileName]` find a package's own directory there.
fn directory_name(args: &[Expr]) -> Expr {
  let call = || unevaluated("DirectoryName", args);
  let call_expr = call();

  let split = args
    .iter()
    .position(|arg| {
      matches!(arg, Expr::Rule { .. } | Expr::RuleDelayed { .. })
        || matches!(arg, Expr::List(items) if items.iter().all(|item|
          matches!(item, Expr::Rule { .. } | Expr::RuleDelayed { .. })))
    })
    .unwrap_or(args.len());
  let (positional, options) = args.split_at(split);

  let mut sep = std::path::MAIN_SEPARATOR;
  for option in options.iter().flat_map(|opt| match opt {
    Expr::List(items) => items.as_slice(),
    single => std::slice::from_ref(single),
  }) {
    let (Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    }) = option
    else {
      return call();
    };
    match pattern.as_ref() {
      Expr::Identifier(n) | Expr::Constant(n) if n == "OperatingSystem" => {
        match replacement.as_ref() {
          Expr::String(os) if os == "Windows" => sep = '\\',
          Expr::String(os) if os == "MacOSX" || os == "Unix" => sep = '/',
          // An unknown system is reported and the host's separator kept.
          _ => crate::emit_message(&crate::syntax::format_message_pieces(&[
            crate::syntax::MessagePiece::Text(
              "DirectoryName::ostype: The value of the option ".to_string(),
            ),
            crate::syntax::MessagePiece::Expr(option),
            crate::syntax::MessagePiece::Text(
              " must be one of \"MacOSX\", \"Windows\" or \"Unix\"."
                .to_string(),
            ),
          ])),
        }
      }
      other => {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(
            "DirectoryName::optx: Unknown option ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(other),
          crate::syntax::MessagePiece::Text(" in ".to_string()),
          crate::syntax::MessagePiece::Expr(&call_expr),
          crate::syntax::MessagePiece::Text(".".to_string()),
        ]));
        return call();
      }
    }
  }

  let path = match positional.first() {
    Some(Expr::String(s)) => s.as_str(),
    Some(Expr::FunctionCall { name, args: fa })
      if name == "File" && matches!(fa.as_slice(), [Expr::String(_)]) =>
    {
      let [Expr::String(s)] = fa.as_slice() else {
        return call();
      };
      s.as_str()
    }
    _ => {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "DirectoryName::string: String expected at position 1 in "
            .to_string(),
        ),
        crate::syntax::MessagePiece::Expr(&call_expr),
        crate::syntax::MessagePiece::Text(".".to_string()),
      ]));
      return call();
    }
  };
  let levels = match positional.get(1) {
    None => 1,
    Some(Expr::Integer(n)) if *n >= 1 && *n <= i64::MAX as i128 => *n as usize,
    Some(_) => {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("DirectoryName::intpm: Positive machine-sized integer expected at position 2 in ".to_string()),
crate::syntax::MessagePiece::Expr(&call_expr),
crate::syntax::MessagePiece::Text(".".to_string()),
]));
      return call();
    }
  };

  Expr::String(directory_name_of(path, levels, sep))
}

/// The directory `levels` steps above `path`, spelled with `sep`, as
/// wolframscript computes it (decoded from its results, quirks included):
///
/// 1. One trailing separator is dropped.
/// 2. Each step cuts after the last separator that is not the final
///    character, so `"x//"` has no directory while `"x///"` is `"x/"`.
/// 3. A result made only of separators (after a Windows drive such as
///    `C:`) keeps at most two of them — `"///a"` is `"//"` — and any other
///    result has each run of separators collapsed to a single `sep`.
///
/// On Windows a UNC prefix `\\server\share` is a root of its own: it is
/// kept verbatim and never removed, so `\\server\share\a` is
/// `\\server\share\` and `\\server\share` itself has no directory.
pub(crate) fn directory_name_of(
  path: &str,
  levels: usize,
  sep: char,
) -> String {
  let separators = path_separators(sep);
  let windows = sep == '\\';
  if windows && let Some(root_len) = unc_root_len(path) {
    let below = directory_name_of(&path[root_len..], levels, sep);
    return if below.is_empty() {
      below
    } else {
      format!("{}{below}", &path[..root_len])
    };
  }

  let mut dir = path.strip_suffix(separators).unwrap_or(path);
  for _ in 0..levels {
    let Some((last, _)) = dir.char_indices().next_back() else {
      break;
    };
    // Separators are ASCII, so the byte after `pos` starts a char.
    dir = match dir[..last].rfind(separators) {
      Some(pos) => &dir[..=pos],
      None => "",
    };
  }
  if dir.is_empty() {
    return String::new();
  }

  let drive_len = if windows
    && dir.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
    && dir.as_bytes().get(1) == Some(&b':')
  {
    2
  } else {
    0
  };
  let (drive, rest) = dir.split_at(drive_len);
  let mut out = drive.to_string();
  if rest.chars().all(|c| separators.contains(&c)) {
    out.extend(std::iter::repeat_n(sep, rest.len().min(2)));
    return out;
  }
  let mut in_run = false;
  for c in rest.chars() {
    if separators.contains(&c) {
      if !in_run {
        out.push(sep);
      }
      in_run = true;
    } else {
      out.push(c);
      in_run = false;
    }
  }
  out
}

/// The length of a Windows UNC root `\\server\share` at the start of
/// `path`: exactly two backslashes, a server name, one backslash and a
/// share name (forward slashes do not make a UNC root).
fn unc_root_len(path: &str) -> Option<usize> {
  let is_sep = |c: char| c == '\\' || c == '/';
  let rest = path.strip_prefix("\\\\")?;
  let server_len = rest.find(is_sep)?;
  if server_len == 0 || !rest[server_len..].starts_with('\\') {
    return None;
  }
  let share = &rest[server_len + 1..];
  let share_len = share.find(is_sep).unwrap_or(share.len());
  (share_len > 0).then_some(2 + server_len + 1 + share_len)
}

/// The positional arguments of a call — everything that is not an option
/// rule. Used by the `FileName*` family and by `ReadString`.
pub(crate) fn positional_args(args: &[Expr]) -> Vec<&Expr> {
  args
    .iter()
    .filter(|arg| !matches!(arg, Expr::Rule { .. }))
    .collect()
}

/// Join path components the way `FileNameJoin` does: empty components are
/// dropped, except that a leading empty one marks the result absolute. So
/// `{"a", "", "b"}` is `"a/b"`, `{"", "a"}` is `"/a"` and `{""}` is `"/"`.
pub(crate) fn file_name_join<'a>(
  pieces: impl IntoIterator<Item = &'a str>,
  sep: char,
) -> String {
  let pieces: Vec<&str> = pieces.into_iter().collect();
  let absolute = pieces.first().is_some_and(|piece| piece.is_empty());
  let body = pieces
    .iter()
    .filter(|piece| !piece.is_empty())
    .copied()
    .collect::<Vec<_>>()
    .join(&sep.to_string());
  if absolute {
    format!("{sep}{body}")
  } else {
    body
  }
}

/// Bytes for a binary read. An open stream is served from the registry, so
/// a `"!command"` pipe reads the command's output; `path` (the stream's
/// name) is the fallback for a stream that is no longer open.
#[cfg(not(target_arch = "wasm32"))]
fn io_binary_bytes(expr: &Expr, path: &str) -> std::io::Result<Vec<u8>> {
  if let Some(id) = io_stream_id(expr)
    && let Some(bytes) = get_stream_bytes(id)
  {
    return Ok(bytes);
  }
  match command_file_spec(path) {
    Some(command) => run_command_capture_bytes(command)
      .ok_or_else(|| std::io::Error::other("cannot start the shell")),
    None => std::fs::read(crate::vfs::resolve(path)),
  }
}

/// Where a write function sends its bytes.
#[cfg(not(target_arch = "wasm32"))]
enum WriteTarget {
  /// One of the process's standard streams: `true` for stdout, `false`
  /// for stderr.
  Standard(bool),
  /// Append to a file.
  File(String),
  /// The standard input of an open `OpenWrite["!command"]` stream.
  Sink(std::rc::Rc<RefCell<CommandSinkState>>),
  /// A `"!command"` named directly instead of through an open stream: the
  /// command runs for this one write and is fed exactly its bytes.
  Command(String),
  /// An open `SocketObject`, named by its UUID.
  Socket(String),
}

/// Resolve the first argument of `Write`/`WriteString`/`BinaryWrite` to the
/// thing that receives the bytes. `None` for anything unwritable, which
/// leaves the call unevaluated.
#[cfg(not(target_arch = "wasm32"))]
fn io_write_target(expr: &Expr) -> Option<WriteTarget> {
  // `"stdout"`, `$Output`, `OutputStream["stdout", 1]` and their stderr
  // counterparts name the process's own streams, never a file of that name.
  if let Some(is_stdout) = standard_stream_channel(expr) {
    return Some(WriteTarget::Standard(is_stdout));
  }
  // A socket is written to as directly as a stream is, and is the one
  // write target that is neither a name nor a stream object.
  if let Some(uuid) = crate::functions::socket_ast::socket_object_uuid(expr) {
    return Some(WriteTarget::Socket(uuid));
  }
  match expr {
    Expr::String(spec) => Some(match command_file_spec(spec) {
      Some(command) => WriteTarget::Command(command.to_string()),
      None => WriteTarget::File(spec.clone()),
    }),
    Expr::FunctionCall { name, args }
      if (name == "OutputStream" || name == "InputStream")
        && args.len() == 2 =>
    {
      let Expr::Integer(id) = &args[1] else {
        return None;
      };
      match get_stream_kind(*id as usize)?.0 {
        StreamKind::File(path) => Some(WriteTarget::File(path)),
        StreamKind::CommandSink(state) => Some(WriteTarget::Sink(state)),
        StreamKind::Socket(uuid) => Some(WriteTarget::Socket(uuid)),
        // Neither a string stream nor the read end of a pipe is writable.
        StreamKind::Text(_) | StreamKind::Command(_) => None,
      }
    }
    _ => None,
  }
}

/// The targets a channel argument names. A list of channels — what
/// `Streams["stderr"]` and `$Output` style variables hand over — writes to
/// every one of them, as in wolframscript. `None` if any element is not
/// writable, which leaves the whole call unevaluated.
#[cfg(not(target_arch = "wasm32"))]
fn io_write_targets(expr: &Expr) -> Option<Vec<WriteTarget>> {
  match expr {
    Expr::List(items) => items.iter().map(io_write_target).collect(),
    _ => io_write_target(expr).map(|target| vec![target]),
  }
}

/// The failure a ZeroMQ socket among the targets gives for `caller` —
/// writing to a SUB or PULL socket, say — before anything is written.
#[cfg(not(target_arch = "wasm32"))]
fn socket_write_refusal(targets: &[WriteTarget], caller: &str) -> Option<Expr> {
  targets.iter().find_map(|target| match target {
    WriteTarget::Socket(uuid) => {
      crate::functions::socket_ast::socket_function_unsupported(uuid, caller)
    }
    _ => None,
  })
}

/// Send what one write produced, in the pieces it produced it: a body and
/// a terminator for `Write` and `WriteLine`. Every target but a socket gets
/// the pieces back to back; a ZeroMQ socket sends each as its own message.
#[cfg(not(target_arch = "wasm32"))]
fn write_targets_parts(
  targets: &[WriteTarget],
  parts: &[&[u8]],
  caller: &str,
) -> Result<(), InterpreterError> {
  for target in targets {
    match target {
      WriteTarget::Socket(uuid) => {
        crate::functions::socket_ast::socket_write_parts(uuid, parts);
      }
      other => write_target_bytes(other, &parts.concat(), caller)?,
    }
  }
  Ok(())
}

/// Send `bytes` to every target of a channel, in order.
#[cfg(not(target_arch = "wasm32"))]
fn write_targets_bytes(
  targets: &[WriteTarget],
  bytes: &[u8],
  caller: &str,
) -> Result<(), InterpreterError> {
  for target in targets {
    write_target_bytes(target, bytes, caller)?;
  }
  Ok(())
}

/// Shared body of `WriteString` and `WriteLine`. `args[0]` is the channel and
/// `args[1..]` the things to write; they are concatenated, `terminator` is
/// appended, and the result goes out in a single write. `WriteLine` is just
/// `WriteString` with a newline terminator, so both come through here.
#[cfg(not(target_arch = "wasm32"))]
fn write_string_to_channel(
  args: &[Expr],
  terminator: &str,
  caller: &str,
) -> Result<Expr, InterpreterError> {
  // A `"!command"` named directly runs once per call, so the whole
  // argument list has to reach it in a single write.
  let mut text = String::new();
  for arg in &args[1..] {
    match arg {
      Expr::String(s) => text.push_str(s),
      other => text.push_str(&expr_to_string(other)),
    }
  }

  let Some(targets) = io_write_targets(&args[0]) else {
    return Ok(unevaluated(caller, args));
  };
  if let Some(failure) = socket_write_refusal(&targets, caller) {
    return Ok(failure);
  }
  write_targets_parts(
    &targets,
    &[text.as_bytes(), terminator.as_bytes()],
    caller,
  )?;
  Ok(null_expr())
}

/// Send `bytes` to a write target, appending for files. `caller` only names
/// the function in the error message.
#[cfg(not(target_arch = "wasm32"))]
fn write_target_bytes(
  target: &WriteTarget,
  bytes: &[u8],
  caller: &str,
) -> Result<(), InterpreterError> {
  match target {
    // Stdout writes also go through the captured buffer (like Print) so
    // they appear in `interpret_with_stdout`.
    WriteTarget::Standard(is_stdout) => {
      use std::io::Write;
      // The bytes go out unaltered — `BinaryWrite` may hand over data that
      // is not valid UTF-8 — while the capture buffer, being text, gets a
      // lossy decoding of the same bytes.
      if *is_stdout {
        if !crate::is_quiet_print() {
          let mut stdout = std::io::stdout();
          let _ = stdout.write_all(bytes);
          let _ = stdout.flush();
        }
        crate::capture_stdout_raw(&String::from_utf8_lossy(bytes));
      } else {
        let mut stderr = std::io::stderr();
        let _ = stderr.write_all(bytes);
        let _ = stderr.flush();
      }
      Ok(())
    }
    WriteTarget::File(path) => {
      use std::io::Write;
      let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(crate::vfs::resolve(path))
        .map_err(|e| {
          InterpreterError::EvaluationError(format!(
            "{caller}: cannot open {path}: {e}"
          ))
        })?;
      file.write_all(bytes).map_err(|e| {
        InterpreterError::EvaluationError(format!("{caller}: write error: {e}"))
      })
    }
    WriteTarget::Sink(state) => {
      command_sink_write(state, bytes);
      Ok(())
    }
    // A socket that is gone has already said so in wolframscript's words,
    // so the write is simply dropped rather than raised as an error.
    WriteTarget::Socket(uuid) => {
      crate::functions::socket_ast::socket_write_bytes(uuid, bytes);
      Ok(())
    }
    WriteTarget::Command(command) => {
      if run_command_with_input(command, bytes) {
        Ok(())
      } else {
        Err(InterpreterError::EvaluationError(format!(
          "{caller}: cannot open !{command}."
        )))
      }
    }
  }
}

#[derive(Clone, Debug)]
#[allow(unused)] // id is unused
struct OpenStream {
  pub name: String,
  pub kind: StreamKind,
  pub id: usize,
  pub position: usize,
}

thread_local! {
    static STREAM_REGISTRY: RefCell<HashMap<usize, OpenStream>> = RefCell::new(HashMap::new());
    // The standard streams already occupy ids 1 and 2, so — as in
    // wolframscript — the first stream a script opens gets id 3.
    static STREAM_COUNTER: RefCell<usize> =
      const { RefCell::new(STANDARD_STREAMS.len() + 1) };
}

/// Register a new open stream and return its ID
fn register_stream(name: String, kind: StreamKind) -> usize {
  let id = STREAM_COUNTER.with(|c| {
    let mut counter = c.borrow_mut();
    let id = *counter;
    *counter += 1;
    id
  });
  let stream = OpenStream {
    name,
    kind,
    id,
    position: 0,
  };
  STREAM_REGISTRY.with(|reg| {
    reg.borrow_mut().insert(id, stream);
  });
  id
}

/// The output stream of a socket, opened on first use: what `BinaryWrite`
/// on a socket hands back, as `OutputStream["out-<uuid>", n]`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn socket_output_stream(uuid: &str) -> Expr {
  let name = format!("out-{uuid}");
  let existing = STREAM_REGISTRY.with(|reg| {
    reg.borrow().values().find_map(|s| match &s.kind {
      StreamKind::Socket(u) if u == uuid => Some(s.id),
      _ => None,
    })
  });
  let id = existing.unwrap_or_else(|| {
    register_stream(name.clone(), StreamKind::Socket(uuid.to_string()))
  });
  Expr::FunctionCall {
    name: "OutputStream".to_string(),
    args: vec![Expr::String(name), Expr::Integer(id as i128)].into(),
  }
}

/// Close the streams of a socket that is being closed.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn close_socket_streams(uuid: &str) {
  STREAM_REGISTRY.with(|reg| {
    reg
      .borrow_mut()
      .retain(|_, s| !matches!(&s.kind, StreamKind::Socket(u) if u == uuid));
  });
}

/// Open `filename` for reading as a new registered input stream and return
/// its id; `None` when it cannot be opened. A `"!command"` name opens a pipe
/// from an external command instead of a file: the command runs through the
/// shell and the stream reads its standard output.
#[cfg(not(target_arch = "wasm32"))]
fn open_read_stream(filename: &str) -> Option<usize> {
  let kind = if let Some(command) = command_file_spec(filename) {
    let state = spawn_command_stream(command).ok()?;
    StreamKind::Command(std::rc::Rc::new(RefCell::new(state)))
  } else {
    if !crate::vfs::exists(filename) {
      return None;
    }
    // The stream is bound to the file the name resolves to now, so a later
    // `SetDirectory` cannot redirect reads from it.
    StreamKind::File(stream_file_path(filename))
  };
  Some(register_stream(filename.to_string(), kind))
}

/// The open input stream a function reading from a file *name* uses, as
/// wolframscript's `Read["file"]` does: the one already open on that name,
/// or a new one, which stays open so the next read continues after this one.
#[cfg(not(target_arch = "wasm32"))]
fn implicit_input_stream(filename: &str) -> Option<usize> {
  let open = STREAM_REGISTRY.with(|reg| {
    reg
      .borrow()
      .values()
      .filter(|s| {
        s.name == filename
          && matches!(s.kind, StreamKind::File(_) | StreamKind::Command(_))
      })
      .map(|s| s.id)
      .min()
  });
  open.or_else(|| open_read_stream(filename))
}

/// The id of the open stream named `name`, for `Close["name"]`.
fn open_stream_named(name: &str) -> Option<usize> {
  STREAM_REGISTRY.with(|reg| {
    reg
      .borrow()
      .values()
      .filter(|s| s.name == name)
      .map(|s| s.id)
      .min()
  })
}

/// Close a stream by ID, returning the stream name and kind if it was open
fn close_stream(id: usize) -> Option<(String, StreamKind)> {
  STREAM_REGISTRY
    .with(|reg| reg.borrow_mut().remove(&id).map(|s| (s.name, s.kind)))
}

/// Check if a stream is open
fn is_stream_open(id: usize) -> bool {
  STREAM_REGISTRY.with(|reg| reg.borrow().contains_key(&id))
}

/// Look up a stream's kind and current read position.
/// The kind is cloned so the registry is not kept borrowed across a read,
/// which for a command stream can block on the child process.
fn get_stream_kind(id: usize) -> Option<(StreamKind, usize)> {
  STREAM_REGISTRY
    .with(|reg| reg.borrow().get(&id).map(|s| (s.kind.clone(), s.position)))
}

/// Get the remaining content of a stream (for reading)
fn get_stream_content(id: usize) -> Option<(String, usize)> {
  let (kind, position) = get_stream_kind(id)?;
  let content = match &kind {
    StreamKind::Text(text) => text.clone(),
    #[cfg(not(target_arch = "wasm32"))]
    StreamKind::File(path) => {
      std::fs::read_to_string(crate::vfs::resolve(path)).unwrap_or_default()
    }
    // Whole-stream reads have to wait for the command to finish.
    #[cfg(not(target_arch = "wasm32"))]
    StreamKind::Command(state) => {
      let mut state = state.borrow_mut();
      command_stream_read_all(&mut state);
      String::from_utf8_lossy(&state.buffer).into_owned()
    }
    // Nothing was ever read into a command sink.
    #[cfg(not(target_arch = "wasm32"))]
    StreamKind::CommandSink(_) => String::new(),
    // A socket's output stream is write-only.
    #[cfg(not(target_arch = "wasm32"))]
    StreamKind::Socket(_) => String::new(),
  };
  Some((content, position))
}

/// The raw bytes behind a stream, for `BinaryRead`. Command streams are
/// drained to the end, like any other whole-stream read.
#[cfg(not(target_arch = "wasm32"))]
fn get_stream_bytes(id: usize) -> Option<Vec<u8>> {
  match get_stream_kind(id)?.0 {
    StreamKind::Text(text) => Some(text.into_bytes()),
    StreamKind::File(path) => std::fs::read(crate::vfs::resolve(path)).ok(),
    StreamKind::Command(state) => {
      let mut state = state.borrow_mut();
      command_stream_read_all(&mut state);
      Some(state.buffer.clone())
    }
    StreamKind::CommandSink(_) | StreamKind::Socket(_) => Some(Vec::new()),
  }
}

/// Content for a line-oriented read. A command stream only pulls as much of
/// its child's output as the next line needs, so `ReadLine` keeps working
/// line by line on a live pipe instead of blocking until the command exits.
#[cfg(not(target_arch = "wasm32"))]
fn get_stream_line_content(id: usize) -> Option<(String, usize)> {
  if let Some((StreamKind::Command(state), position)) = get_stream_kind(id) {
    let mut state = state.borrow_mut();
    // Wait for a whole line past the separators a previous ReadLine left
    // unread.
    let has_line = |buffer: &[u8]| {
      let rest = &buffer[position.min(buffer.len())..];
      let start = rest
        .iter()
        .position(|b| !matches!(b, b'\n' | b'\r'))
        .unwrap_or(rest.len());
      rest[start..].contains(&b'\n')
    };
    while !state.eof && !has_line(&state.buffer) {
      command_stream_read_line(&mut state);
    }
    return Some((
      String::from_utf8_lossy(&state.buffer).into_owned(),
      position,
    ));
  }
  get_stream_content(id)
}

/// Get the current read position of a stream
fn get_stream_position(id: usize) -> Option<usize> {
  STREAM_REGISTRY.with(|reg| reg.borrow().get(&id).map(|s| s.position))
}

/// Set the read position of a stream to an absolute position
fn set_stream_position(id: usize, new_position: usize) {
  STREAM_REGISTRY.with(|reg| {
    let mut registry = reg.borrow_mut();
    if let Some(stream) = registry.get_mut(&id) {
      stream.position = new_position;
    }
  });
}

/// Advance the read position of a stream
fn advance_stream_position(id: usize, new_position: usize) {
  STREAM_REGISTRY.with(|reg| {
    let mut registry = reg.borrow_mut();
    if let Some(stream) = registry.get_mut(&id) {
      stream.position = new_position;
    }
  });
}

/// The file a `Get` / `Needs` argument names.
///
/// A context name — `"MyPaclet`"` — is looked up in the loaded paclet
/// directories and then along `$Path`; anything else is a file name, resolved
/// against the virtual working directory so a preceding `SetDirectory` is
/// honored the way it is in wolframscript. `None` when no such file exists.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn resolve_get_target(name: &str) -> Option<std::path::PathBuf> {
  resolve_get_target_in(name, &[])
}

/// The file `Get[name]` reads, searching `extra_path` — the directories a
/// `Path -> {…}` option names — and then `$Path` when the name does not
/// resolve against the working directory on its own. That is how a package
/// laid out in one of several module directories is found by its relative
/// name alone.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn resolve_get_target_in(
  name: &str,
  extra_path: &[String],
) -> Option<std::path::PathBuf> {
  if name.ends_with('`') {
    return crate::functions::paclet::resolve_context(name);
  }
  let resolved = crate::vfs::resolve(name);
  if resolved.is_file() {
    return Some(resolved);
  }
  if std::path::Path::new(name).is_absolute() {
    return None;
  }
  extra_path
    .iter()
    .cloned()
    .chain(crate::utils::search_path())
    .map(|dir| crate::vfs::resolve(std::path::Path::new(&dir).join(name)))
    .find(|candidate| candidate.is_file())
}

/// The directories a `Path -> "dir"` / `Path -> {"dir", …}` option names.
/// Any other option is accepted and ignored, as one Woxi does not act on.
#[cfg(not(target_arch = "wasm32"))]
fn get_path_option(opts: &[Expr]) -> Vec<String> {
  let mut dirs = Vec::new();
  for opt in opts {
    let (Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    }) = opt
    else {
      continue;
    };
    if !matches!(&**pattern, Expr::Identifier(name) if name == "Path") {
      continue;
    }
    match &**replacement {
      Expr::String(dir) => dirs.push(dir.clone()),
      Expr::List(items) => {
        dirs.extend(items.iter().filter_map(|item| match item {
          Expr::String(dir) => Some(dir.clone()),
          _ => None,
        }));
      }
      _ => {}
    }
  }
  dirs
}

/// Read and evaluate the file at `path`, returning its last result.
/// `None` when the file cannot be read.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn evaluate_file(
  path: &std::path::Path,
) -> Option<Result<Expr, InterpreterError>> {
  let bytes = std::fs::read(path).ok()?;
  if crate::evaluator::saved_state::is_state_file(&bytes) {
    return Some(Ok(load_state_file(&bytes, path)));
  }
  let content = String::from_utf8(bytes).ok()?;
  // The read file is the input file for the duration of the read, so
  // `$InputFileName` must point at it and not at the enclosing script.
  let _input_file_name = InputFileNameGuard::install(path);
  Some(match evaluate_source(&content) {
    // A file that cannot be read through is reported and gives `$Failed`;
    // it does not take the program that read it down with it. That is what
    // wolframscript does — a `Get` that hits bad syntax or an error deep in
    // a package leaves the rest of the script running — and it matters most
    // for a large project, where one unreadable file would otherwise hide
    // everything after it.
    Err(
      error @ (InterpreterError::ParseError(_)
      | InterpreterError::EvaluationError(_)),
    ) => {
      crate::emit_message(&format!(
        "Get: {} while reading {}.",
        error,
        path.display()
      ));
      Ok(fail_expr())
    }
    other => other,
  })
}

/// Load the definitions `DumpSave` wrote to the file at `path`.
#[cfg(not(target_arch = "wasm32"))]
fn load_state_file(bytes: &[u8], path: &std::path::Path) -> Expr {
  use crate::evaluator::saved_state::{Unreadable, load_state};
  match load_state(bytes) {
    Ok(()) => {}
    Err(Unreadable::OtherVersion) => crate::emit_message(&format!(
      "DumpGet::bgver: File {} has been written by another version of \
       DumpSave and cannot be loaded.",
      path.display()
    )),
    Err(Unreadable::Corrupted) => crate::emit_message(&format!(
      "DumpGet::bgcor: Binary file {} is corrupted.",
      path.display()
    )),
  }
  // Like Wolfram, whose `Get` does not give `$Failed` here.
  null_expr()
}

/// `DumpSave[file, spec]`: write what `spec` names — symbols, their names,
/// contexts or a list of these, every symbol of the session without it — to
/// a file that `Get` loads quickly.
#[cfg(not(target_arch = "wasm32"))]
fn dump_save(args: &[Expr]) -> Result<Expr, InterpreterError> {
  use crate::evaluator::{contexts, definitions, saved_state};
  let unchanged = || Ok(unevaluated("DumpSave", args));
  let Expr::String(filename) = &args[0] else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "DumpSave::string: String expected at position 1 in ",
      &unevaluated("DumpSave", args),
      ".",
    ));
    return unchanged();
  };
  let items: &[Expr] = match args.get(1) {
    None => &[],
    Some(Expr::List(items)) => &items.to_vec(),
    Some(item) => std::slice::from_ref(item),
  };
  let mut symbols = Vec::new();
  let mut saved_contexts = Vec::new();
  for item in items {
    match item {
      Expr::String(name) if name.ends_with('`') => {
        saved_contexts.push(contexts::expand_alias(name));
      }
      Expr::String(name) if name.contains(['*', '@']) => {
        crate::emit_message(&format!(
          "List::cxt: Invalid context specified at position 1 in {{{name}}}. \
           A context must consist of valid symbol names separated by and \
           ending with `."
        ));
        return unchanged();
      }
      Expr::String(_) | Expr::Identifier(_) | Expr::Constant(_) => {}
      other => {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "DumpSave::bsnosym: ",
          other,
          " is not defined as a symbol or a context.",
        ));
        return unchanged();
      }
    }
    // Every accepted item names something.
    let _ = definitions::named_symbols(item, &mut symbols);
  }
  if args.len() == 1 {
    symbols = contexts::known_symbols()
      .into_iter()
      .filter(|(context, _)| context != "System`")
      .map(|(context, name)| contexts::full_name(&context, &name))
      .collect();
    saved_contexts = crate::current_context_path();
    saved_contexts.retain(|c| c != "System`" && c != "Global`");
  }
  let state = saved_state::write_state(&symbols, &saved_contexts);
  if std::fs::write(crate::vfs::resolve(filename), state).is_err() {
    crate::emit_message(&format!("DumpSave::noopen: Cannot open {filename}."));
    return unchanged();
  }
  if args.len() == 1 {
    return Ok(bool_expr(true));
  }
  let saved = crate::evaluator::evaluate_expr_to_expr(&Expr::List(
    items.to_vec().into(),
  ))?;
  match args.get(2) {
    Some(wrapper)
      if !matches!(
        wrapper,
        Expr::Rule { .. } | Expr::RuleDelayed { .. } | Expr::List(_)
      ) =>
    {
      crate::evaluator::evaluate_expr_to_expr(&Expr::CurriedCall {
        func: Box::new(wrapper.clone()),
        args: vec![saved],
      })
    }
    _ => Ok(saved),
  }
}

#[cfg(not(target_arch = "wasm32"))]
fn save_definitions(args: &[Expr]) -> Result<Expr, InterpreterError> {
  use crate::evaluator::definitions::{full_definition_text, named_symbols};
  let is_stream = matches!(&args[0], Expr::FunctionCall { name, .. }
    if name == "OutputStream" || name == "InputStream");
  if !is_stream && !matches!(&args[0], Expr::String(_)) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Save::stream: ",
      &args[0],
      " is not a string, SocketObject, InputStream[ ] or OutputStream[ ].",
    ));
    return Ok(unevaluated("Save", args));
  }
  let mut symbols = Vec::new();
  if let Err(wrong) = named_symbols(&args[1], &mut symbols) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Save::sym: Argument ",
      &wrong,
      " at position 2 is expected to be a symbol.",
    ));
    return Ok(unevaluated("Save", args));
  }
  // The file holds InputForm, which spells messages `f::tag`, in ASCII.
  let definitions =
    crate::syntax::rendering_for_to_string(|| full_definition_text(&symbols));
  let content =
    format!("{}\n", crate::syntax::ascii_character_escapes(&definitions));
  let Expr::String(filename) = &args[0] else {
    return write_string_to_channel(
      &[args[0].clone(), Expr::String(content)],
      "",
      "WriteString",
    );
  };
  if filename == "stdout" {
    if !crate::is_quiet_print() {
      print!("{content}");
    }
    crate::capture_stdout(content.trim_end());
    return Ok(null_expr());
  }
  use std::io::Write;
  let written = std::fs::OpenOptions::new()
    .create(true)
    .append(true)
    .open(crate::vfs::resolve(filename))
    .and_then(|mut file| file.write_all(content.as_bytes()));
  if written.is_err() {
    crate::emit_message(&format!("Save::noopen: Cannot open {filename}."));
    return Ok(fail_expr());
  }
  Ok(null_expr())
}

/// Evaluate Wolfram source, returning its last result — what `Get` yields
/// for whatever it read, be that a file or a command's output.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn evaluate_source(content: &str) -> Result<Expr, InterpreterError> {
  // Use interpret to evaluate the content (handles all node types
  // including FunctionDefinition, Expression, etc.)
  let result_str = crate::interpret(content)?;
  // `interpret` reports a `Null` result as the "\0" display-suppression
  // sentinel; as the value of `Get` it is the symbol `Null` again.
  if result_str == "\0" {
    return Ok(null_expr());
  }
  // Take the value itself where the evaluation recorded one: reading its
  // display text back both loses whatever `OutputForm` does not spell out
  // exactly — `{"a b"}` reads back as the product `{a b}`, `"4.17.3.0"` as
  // the real `0.` — and, for a large table, costs more than the whole read.
  if let Some(expr) = crate::take_value_expr() {
    return Ok(expr);
  }
  Ok(
    crate::syntax::string_to_expr(&result_str)
      .unwrap_or(Expr::Identifier(result_str)),
  )
}

/// Scopes `$InputFileName` to the file a `Get` is currently reading.
///
/// While a file is being read it *is* the input file, so `$InputFileName`
/// has to name it rather than the enclosing script. Restoring on drop (rather
/// than after the evaluation) keeps nested and sequential `Get`s correct even
/// when the read file raises an error.
#[cfg(not(target_arch = "wasm32"))]
struct InputFileNameGuard {
  prev: Option<crate::StoredValue>,
}

#[cfg(not(target_arch = "wasm32"))]
impl InputFileNameGuard {
  fn install(path: &std::path::Path) -> Self {
    let value = crate::StoredValue::ExprVal(Expr::String(
      path.to_string_lossy().into_owned(),
    ));
    let prev = crate::ENV
      .with(|e| e.borrow_mut().insert("$InputFileName".to_string(), value));
    Self { prev }
  }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for InputFileNameGuard {
  fn drop(&mut self) {
    crate::ENV.with(|e| {
      let mut env = e.borrow_mut();
      match self.prev.take() {
        Some(v) => {
          env.insert("$InputFileName".to_string(), v);
        }
        None => {
          env.remove("$InputFileName");
        }
      }
    });
  }
}

pub fn dispatch_io_functions(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  match name {
    // Message[sym::tag, args...] — emit a message and return Null. Only matches
    // when the first argument is a MessageName; other shapes fall through to
    // stay unevaluated.
    "Message" if !args.is_empty() => {
      if let Expr::FunctionCall {
        name: mn_name,
        args: mn_args,
      } = &args[0]
        && mn_name == "MessageName"
        && mn_args.len() == 2
      {
        // The tag names the symbol the way it is written where the
        // message appears: `Int::wrngUsage`, not `Rubi`Int::wrngUsage`,
        // while the package's context is on `$ContextPath`.
        let sym_name = match &mn_args[0] {
          Expr::Identifier(s) => crate::evaluator::contexts::display_name(s),
          other => expr_to_string(other),
        };
        let tag = match &mn_args[1] {
          Expr::String(s) => s.clone(),
          Expr::Identifier(s) => s.clone(),
          other => expr_to_string(other),
        };
        // Evaluate MessageName[sym, tag]. If it resolves to a String, use it
        // as the text; otherwise treat the text as unset.
        let resolved = crate::evaluator::evaluate_expr_to_expr(&args[0]);
        let text = if let Ok(Expr::String(s)) = &resolved {
          s.clone()
        } else if let Some(general) =
          super::evaluate_functions::builtin_message_text(
            &id_expr("General"),
            &mn_args[1],
          )
        {
          // (A message of every symbol; the slots of it beyond the arguments
          // are reported.)
          let slots =
            (1..=9).take_while(|i| general.contains(&format!("`{i}`")));
          for i in slots.filter(|i| *i >= args.len()) {
            crate::emit_message(&format!(
              "StringForm::sfr: Item {i} requested in \"{general}\" out of \
               range; {} items available.",
              args.len() - 1
            ));
          }
          general.to_string()
        } else {
          // The arguments are listed after it.
          let slots: Vec<String> =
            (1..args.len()).map(|i| format!(" (`{i}`)")).collect();
          format!("-- Message text not found --{}", slots.concat())
        };
        // Fill the template slots with the extra arguments the way
        // `StringForm` does — `` `` `` takes them in turn and `` `n` `` picks
        // the nth — rendered in output form so strings appear unquoted:
        // `Message[f::mymsg, 42]` shows "Custom 42 here.". A message whose
        // slots outnumber its arguments keeps them literal, and unlike
        // `StringForm` says nothing about it: the message being reported is
        // the news, not the shape of its template.
        let message = crate::functions::string_ast::format_message_template(
          &format!("{sym_name}::{tag}: "),
          &text,
          &args[1..],
        );
        // Route through emit_message so the message is captured (Check
        // reacts to user messages), respects Quiet/Off, participates in
        // General::stop suppression, and reaches the same stream as
        // built-in messages.
        crate::emit_message(&message);
        return Some(Ok(null_expr()));
      }
      // Anything but `symbol::tag` names no message.
      if !matches!(&args[0], Expr::FunctionCall { name, .. }
        if name == "MessageName")
      {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "Message::name: Message name ",
          &args[0],
          " is not of the form symbol::name or symbol::name::language.",
        ));
        return Some(Ok(unevaluated("Message", args)));
      }
    }
    // EmitSound[sound] — play a sound. Woxi has no audio device of its own,
    // so the synthesized WAV is captured for visual hosts (Woxi Studio plays
    // the audio of a pressed `Button[…, EmitSound[…]]`); the call itself
    // returns Null, as in Wolfram. Several `EmitSound`s in one evaluation
    // play one after another.
    "EmitSound" if args.len() == 1 => {
      if let Some((channels, rate)) =
        crate::functions::sound::sound_to_channels(&args[0])
      {
        crate::capture_emitted_sound(channels, rate);
      }
      return Some(Ok(null_expr()));
    }
    // Beep[] — sound the alert tone. Like EmitSound, a short synthesized
    // tone is captured for visual hosts (Woxi Studio plays it when a button
    // or `ClickPane` handler beeps); the call returns Null.
    "Beep" if args.is_empty() => {
      crate::capture_sound(&crate::functions::sound::beep_wav_base64());
      return Some(Ok(null_expr()));
    }
    // Speak[expr] / Speak[expr, opts] — speak a spoken rendering of expr.
    // Woxi has no speech synthesizer, so nothing is heard, but the call
    // returns Null like in Wolfram, so code that speaks while it computes
    // (e.g. inside a `Column` or a button action) keeps working.
    "Speak" if !args.is_empty() => {
      return Some(Ok(null_expr()));
    }
    // HTTPRequest[url] / HTTPRequest[url, assoc] / HTTPRequest[assoc] —
    // symbolic HTTP request object; no network access is performed.
    // The one-argument URL form canonicalizes to HTTPRequest[url, <||>],
    // matching wolframscript; other shapes stay as given.
    "HTTPRequest" if !args.is_empty() => {
      return Some(crate::functions::http_ast::http_request_ast(args));
    }
    // URLRead[req] / URLRead[url] — send the HTTP request through curl and
    // return the HTTPResponse object (or Failure["ConnectionFailure", …]).
    #[cfg(not(target_arch = "wasm32"))]
    "URLRead" if args.len() == 1 => {
      return Some(crate::functions::http_ast::url_read_ast(&args[0]));
    }
    // URLFetch[url] / URLFetch[url, params] — minimal stub.
    // Returns $Failed for URLs that lack a host (e.g. "https://"), matching
    // wolframscript's behavior. Network fetches are out of scope for the
    // CLI/snapshot test loop, so any other URL also returns $Failed.
    "URLFetch" if args.len() == 1 || args.len() == 2 => {
      if let Expr::String(_) = &args[0] {
        return Some(Ok(fail_expr()));
      }
    }
    // Environment["name"] — return the named environment variable value
    "Environment" if args.len() == 1 => {
      if let Expr::String(var_name) = &args[0] {
        return Some(Ok(match std::env::var(var_name) {
          Ok(val) => Expr::String(val),
          Err(_) => fail_expr(),
        }));
      }
      return Some(Ok(unevaluated("Environment", args)));
    }
    // Internal`DynamicLibraryExtension[] — the file extension shared
    // libraries carry on this platform, without the dot ("so", "dylib",
    // "dll"). Packages that ship LibraryLink binaries build their path with
    // it (`"libuv." <> Internal`DynamicLibraryExtension[]`).
    "Internal`DynamicLibraryExtension" if args.is_empty() => {
      let extension = if cfg!(target_os = "macos") {
        "dylib"
      } else if cfg!(target_os = "windows") {
        "dll"
      } else {
        "so"
      };
      return Some(Ok(str_expr(extension)));
    }
    // RunProcess[prog], RunProcess[{prog, arg, …}] — run a program to
    // completion and report its exit code and output streams.
    // RunProcess[cmd, "StandardOutput" | "StandardError" | "ExitCode" | All]
    // picks one of them; a third argument is fed to its standard input.
    // ProcessDirectory -> dir runs it there, ProcessEnvironment -> env
    // (an association or list of rules, or Inherited) sets its variables.
    #[cfg(not(target_arch = "wasm32"))]
    "RunProcess" if !args.is_empty() => {
      return Some(run_process_ast(args));
    }
    // GetEnvironment[] — all environment variables as a List of rules.
    "GetEnvironment" if args.is_empty() => {
      let rules: Vec<Expr> = std::env::vars()
        .map(|(k, v)| rule_expr(Expr::String(k), Expr::String(v)))
        .collect();
      return Some(Ok(Expr::List(rules.into())));
    }
    // GetEnvironment["name"] — return "name" -> "value" rule
    // GetEnvironment[{"n1","n2"}] — list of rules
    "GetEnvironment" if args.len() == 1 => {
      let make_rule = |var: &str| -> Expr {
        rule_expr(
          str_expr(var),
          match std::env::var(var) {
            Ok(val) => Expr::String(val),
            Err(_) => id_expr("None"),
          },
        )
      };
      match &args[0] {
        Expr::String(var) => return Some(Ok(make_rule(var))),
        Expr::List(items) => {
          let rules: Vec<Expr> = items
            .iter()
            .map(|item| match item {
              Expr::String(v) => make_rule(v),
              _ => item.clone(),
            })
            .collect();
          return Some(Ok(Expr::List(rules.into())));
        }
        _ => {}
      }
      return Some(Ok(unevaluated("GetEnvironment", args)));
    }
    // SetEnvironment["name" -> "value"]   — set an environment variable
    // SetEnvironment["name" -> None]      — unset an environment variable
    // SetEnvironment[{rule1, rule2, ...}] — apply multiple rules
    // Returns Null on success, $Failed if any value is not a string or None.
    "SetEnvironment" if args.len() == 1 => {
      fn apply_rule(rule: &Expr) -> Option<bool> {
        let (pat, val) = match rule {
          Expr::Rule {
            pattern,
            replacement,
          }
          | Expr::RuleDelayed {
            pattern,
            replacement,
          } => (pattern.as_ref(), replacement.as_ref()),
          _ => return None,
        };
        let var = match pat {
          Expr::String(s) => s.clone(),
          _ => return Some(false),
        };
        match val {
          Expr::String(v) => {
            // SAFETY: Woxi is single-threaded in the REPL / CLI path.
            unsafe { std::env::set_var(&var, v) };
            Some(true)
          }
          Expr::Identifier(name) if name == "None" => {
            unsafe { std::env::remove_var(&var) };
            Some(true)
          }
          _ => {
            eprintln!(
              "SetEnvironment::setraw: {} must be a string or None.",
              expr_to_string(val)
            );
            Some(false)
          }
        }
      }
      let ok = match &args[0] {
        Expr::List(rules) => {
          let mut all_ok = true;
          for r in rules {
            match apply_rule(r) {
              Some(true) => {}
              _ => all_ok = false,
            }
          }
          all_ok
        }
        other => matches!(apply_rule(other), Some(true)),
      };
      return Some(Ok(if ok { null_expr() } else { fail_expr() }));
    }
    // Streams[] — return list of open streams (stdout and stderr)
    "Streams" if args.is_empty() => {
      return Some(Ok(Expr::List(
        vec![standard_stream_expr(true), standard_stream_expr(false)].into(),
      )));
    }
    // Streams["name"] — filter streams by name
    "Streams" if args.len() == 1 => {
      if let Expr::String(name_filter) = &args[0] {
        let matching: Vec<Expr> = STANDARD_STREAMS
          .iter()
          .filter(|(n, _)| *n == name_filter.as_str())
          .map(|(n, _)| standard_stream_expr(*n == "stdout"))
          .collect();
        return Some(Ok(Expr::List(matching.into())));
      }
      return Some(Ok(Expr::List(vec![].into())));
    }
    // ReadList[source] or ReadList[source, type] or ReadList[source, type, n]
    "ReadList" if !args.is_empty() => {
      return Some(crate::functions::string_ast::read_list_ast(args));
    }
    // ReadString["file"] — read a host-registered virtual file (WASM).
    // The browser has no local filesystem, so the virtual store registered
    // via `set_virtual_file` is the only file source.
    #[cfg(target_arch = "wasm32")]
    "ReadString" if args.len() == 1 => {
      let filename = match &args[0] {
        Expr::String(s) => s.clone(),
        _ => {
          return Some(Ok(unevaluated("ReadString", args)));
        }
      };
      let Some(bytes) = crate::wasm::virtual_file(&filename) else {
        crate::emit_message(&format!(
          "ReadString::noopen: Cannot open {}.",
          filename
        ));
        return Some(Ok(fail_expr()));
      };
      return Some(match String::from_utf8(bytes) {
        Ok(content) => Ok(Expr::String(content)),
        Err(_) => Err(InterpreterError::EvaluationError(format!(
          "ReadString: \"{}\" is not valid UTF-8 text",
          filename
        ))),
      });
    }
    // ReadString[src] — everything left in `src`;
    // ReadString[src, term] — up to the next terminator, which is a literal
    // string or a string pattern; option rules may follow either form.
    // `src` is a file path or an InputStream, which the read consumes.
    #[cfg(not(target_arch = "wasm32"))]
    "ReadString" if !args.is_empty() => {
      let positional = positional_args(args);
      // Options alone name no source.
      if positional.is_empty() {
        return Some(Ok(unevaluated("ReadString", args)));
      }
      if positional.len() > 2 {
        crate::emit_message(&format!(
          "ReadString::argt: ReadString called with {} arguments; \
           1 or 2 arguments are expected.",
          args.len()
        ));
        return Some(Ok(unevaluated("ReadString", args)));
      }
      // Without a file or stream to read, the terminator is not looked at.
      if !matches!(positional[0], Expr::String(_))
        && !matches!(positional[0], Expr::FunctionCall { name: h, .. }
          if h == "InputStream")
      {
        return Some(Ok(unevaluated("ReadString", args)));
      }
      // A terminator is either a literal string — the fast path, which stops
      // at the first occurrence — or a string pattern such as
      // `StartOfLine ~~ "%" ~~ ___ ~~ "%"`, which stops at the first match.
      let mut terminator: Option<String> = None;
      let mut terminator_pattern: Option<&Expr> = None;
      match positional.get(1) {
        None => {}
        Some(Expr::String(t)) if !t.is_empty() => terminator = Some(t.clone()),
        Some(other)
          if crate::functions::string_ast::is_read_terminator(other) =>
        {
          terminator_pattern = Some(other);
        }
        Some(other) => {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "ReadString::iterm: Invalid terminator value ",
            other,
            ".",
          ));
          return Some(Ok(unevaluated("ReadString", args)));
        }
      }

      let (content, position, stream_id) = match positional[0] {
        Expr::String(path) => {
          let content = match command_file_spec(path) {
            Some(command) => run_command_capture(command),
            None => std::fs::read_to_string(crate::vfs::resolve(path)).ok(),
          };
          if let Some(c) = content {
            (c, 0usize, None)
          } else {
            crate::emit_message(&format!(
              "ReadString::noopen: Cannot open {path}."
            ));
            return Some(Ok(fail_expr()));
          }
        }
        Expr::FunctionCall {
          name: stream_head,
          args: stream_args,
        } if stream_head == "InputStream" && stream_args.len() == 2 => {
          let Some(Expr::Integer(id)) = stream_args.get(1) else {
            return Some(Ok(unevaluated("ReadString", args)));
          };
          match get_stream_content(*id as usize) {
            Some((c, pos)) => (c, pos, Some(*id as usize)),
            None => {
              return Some(Ok(id_expr("EndOfFile")));
            }
          }
        }
        _ => return Some(Ok(unevaluated("ReadString", args))),
      };

      let position = position.min(content.len());
      if let Some(pattern) = terminator_pattern {
        if position == content.len() {
          return Some(Ok(id_expr("EndOfFile")));
        }
        // The text before the match; the match itself is consumed. With no
        // match wolframscript reports it and hands back all that is left.
        let (text, end) = if let Some(m) =
          crate::functions::string_ast::first_string_pattern_match(
            &content, position, pattern,
          ) {
          (content[position..m.start].to_string(), m.end)
        } else {
          crate::emit_message(
            "ReadString::notfound: Specified terminator not found.",
          );
          (content[position..].to_string(), content.len())
        };
        if let Some(id) = stream_id {
          set_stream_position(id, end);
        }
        return Some(Ok(Expr::String(text)));
      }
      let rest = &content[position..];
      let Some((text, consumed)) =
        read_string_chunk(rest, terminator.as_deref())
      else {
        return Some(Ok(id_expr("EndOfFile")));
      };
      if let Some(id) = stream_id {
        set_stream_position(id, position + consumed);
      }
      return Some(Ok(Expr::String(text)));
    }
    // FileTemplate[src] / FileTemplate[src, args] — read a template file from
    // disk and produce a TemplateObject (the same object StringTemplate would
    // build from the file's contents). `src` may be a path string or a
    // File["path"] wrapper.
    #[cfg(not(target_arch = "wasm32"))]
    "FileTemplate" if args.len() == 1 || args.len() == 2 => {
      let filename = match &args[0] {
        Expr::String(s) => s.clone(),
        Expr::FunctionCall { name, args: inner }
          if name == "File"
            && inner.len() == 1
            && matches!(&inner[0], Expr::String(_)) =>
        {
          match &inner[0] {
            Expr::String(s) => s.clone(),
            _ => unreachable!(),
          }
        }
        // URL[…] / CloudObject[…] and other specifications are left
        // unevaluated (network access is out of scope).
        _ => {
          return Some(Ok(unevaluated("FileTemplate", args)));
        }
      };
      return Some(Ok(crate::functions::string_ast::file_template(
        "StringTemplate",
        &filename,
        &args[1..],
      )));
    }
    // `PacletManager`Package`loadWolframLanguageCode[paclet, context, root,
    // file, opts…]` is the loader a paclet's `Kernel` file calls to bring in
    // the code that provides `context`. wolframscript sets up autoloading
    // for the declared symbols; Woxi has no lazy-loading machinery, so it
    // reads `root/file` right away — the point either way is that the
    // context exists afterwards.
    #[cfg(not(target_arch = "wasm32"))]
    "PacletManager`Package`loadWolframLanguageCode" if args.len() >= 4 => {
      let [
        Expr::String(_paclet),
        Expr::String(_context),
        Expr::String(root),
        Expr::String(file),
        ..,
      ] = args
      else {
        return Some(Ok(unevaluated(name, args)));
      };
      let path = std::path::Path::new(root).join(file);
      let Some(result) = evaluate_file(&crate::vfs::resolve(&path)) else {
        crate::emit_message_to_stdout(&format!(
          "Get::noopen: Cannot open {}.",
          path.display()
        ));
        return Some(Ok(fail_expr()));
      };
      return Some(result);
    }
    // Get[file] — read and evaluate a file, returning the last result.
    // `Get[file, Path -> {dir, …}]` searches the named directories for a
    // relative file name, as wolframscript does.
    #[cfg(not(target_arch = "wasm32"))]
    "Get"
      if !args.is_empty()
        && args[1..].iter().all(|a| {
          matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. })
        }) =>
    {
      let extra_path = get_path_option(&args[1..]);
      let filename = match &args[0] {
        Expr::String(s) => s.clone(),
        Expr::Identifier(s) => s.clone(),
        _ => {
          return Some(Ok(unevaluated("Get", args)));
        }
      };
      // A shipped package named in another letter case is still found,
      // as on the case-insensitive file systems of macOS and Windows.
      let filename = crate::utils::standard_context_ignoring_case(&filename)
        .unwrap_or(filename);
      // A package that ships with the Wolfram Language loads as a no-op:
      // Woxi keeps every built-in in one namespace, so there is nothing to
      // read. There may be something to put on `$ContextPath` though (see
      // `register_standard_context_symbols`), which is what lets a package
      // like Combinatorica shadow bare names once `Get` has loaded it, the
      // same as `Needs` already does.
      if crate::utils::is_standard_distribution_context(&filename) {
        crate::functions::plot_legends_package::announce_obsolete_package(
          &filename,
        );
        crate::evaluator::dispatch::evaluate_functions::register_standard_context_symbols(
          &filename,
        );
        return Some(Ok(null_expr()));
      }
      // `"!command"` evaluates the code the command writes to its standard
      // output, the read counterpart of `Put["!command"]`.
      if let Some(command) = command_file_spec(&filename) {
        let Some(content) = run_command_capture(command) else {
          crate::emit_message_to_stdout(&format!(
            "Get::noopen: Cannot open {filename}."
          ));
          return Some(Ok(fail_expr()));
        };
        return Some(evaluate_source(&content));
      }
      let resolved = resolve_get_target_in(&filename, &extra_path);
      let loaded = resolved.as_deref().and_then(evaluate_file);
      let Some(result) = loaded else {
        // wolframscript prints this message to stdout (verified with
        // `wolframscript -file`), so mirror it into the captured buffer to
        // keep snapshot/playground/Jupyter output byte-for-byte consistent.
        crate::emit_message_to_stdout(&format!(
          "Get::noopen: Cannot open {filename}."
        ));
        return Some(Ok(fail_expr()));
      };
      return Some(result);
    }
    // PacletDirectoryLoad[] / PacletDirectoryLoad[dir1, dir2, …] /
    // PacletDirectoryLoad[{dir1, dir2, …}] — register directories the
    // paclet manager searches, and return every directory now loaded.
    // `PacletDirectoryUnload` takes the same arguments and unregisters them.
    // Directory names have to be given either all as separate arguments or
    // all in one list; a mixture stays unevaluated, as in wolframscript.
    #[cfg(not(target_arch = "wasm32"))]
    "PacletDirectoryLoad" | "PacletDirectoryUnload" => {
      let string_dir = |e: &Expr| match e {
        Expr::String(dir) => Some(dir.clone()),
        _ => None,
      };
      let requested: Vec<String> = if let [Expr::List(dirs)] = args {
        let Some(dirs) =
          dirs.iter().map(string_dir).collect::<Option<Vec<_>>>()
        else {
          return Some(Ok(unevaluated(name, args)));
        };
        // Unloading a *list* of directories unregisters only its last
        // entry in wolframscript — verified against 14.1; Woxi mirrors
        // that so scripts see identical `PacletDirectoryLoad[]` output.
        if name == "PacletDirectoryUnload" {
          dirs.last().into_iter().cloned().collect()
        } else {
          dirs
        }
      } else {
        let Some(dirs) =
          args.iter().map(string_dir).collect::<Option<Vec<_>>>()
        else {
          return Some(Ok(unevaluated(name, args)));
        };
        dirs
      };
      let loaded = if name == "PacletDirectoryLoad" {
        crate::functions::paclet::load_directories(&requested)
      } else {
        crate::functions::paclet::unload_directories(&requested)
      };
      return Some(Ok(Expr::List(
        loaded.into_iter().map(Expr::String).collect(),
      )));
    }
    // Put[expr1, expr2, ..., "file"] — write expressions to a file
    #[cfg(not(target_arch = "wasm32"))]
    "Put" if !args.is_empty() => {
      let filename = match args.last().unwrap() {
        Expr::String(s) => s.clone(),
        _ => {
          return Some(Ok(unevaluated("Put", args)));
        }
      };
      let exprs = &args[..args.len() - 1];
      let content = exprs
        .iter()
        .map(expr_to_string)
        .collect::<Vec<_>>()
        .join("\n");
      let to_write = if exprs.is_empty() {
        String::new()
      } else {
        format!("{content}\n")
      };
      // `"!command"` feeds the expressions to a command instead of a file.
      if let Some(command) = command_file_spec(&filename) {
        if run_command_with_input(command, to_write.as_bytes()) {
          return Some(Ok(null_expr()));
        }
        crate::emit_message(&format!("Put::noopen: Cannot open {filename}."));
        return Some(Ok(fail_expr()));
      }
      match std::fs::write(crate::vfs::resolve(&filename), to_write) {
        Ok(()) => return Some(Ok(null_expr())),
        Err(_e) => {
          crate::emit_message(&format!("Put::noopen: Cannot open {filename}."));
          return Some(Ok(fail_expr()));
        }
      }
    }
    // PutAppend[expr1, expr2, ..., "file"] — append expressions to a file
    #[cfg(not(target_arch = "wasm32"))]
    "PutAppend" if !args.is_empty() => {
      let filename = match args.last().unwrap() {
        Expr::String(s) => s.clone(),
        _ => {
          return Some(Ok(unevaluated("PutAppend", args)));
        }
      };
      let exprs = &args[..args.len() - 1];
      let content = exprs
        .iter()
        .map(expr_to_string)
        .collect::<Vec<_>>()
        .join("\n");
      if !exprs.is_empty() {
        use std::io::Write;
        let to_write = format!("{content}\n");
        // A pipe has nothing to append to, so `"!command"` just runs.
        if let Some(command) = command_file_spec(&filename) {
          if run_command_with_input(command, to_write.as_bytes()) {
            return Some(Ok(null_expr()));
          }
          crate::emit_message(&format!(
            "PutAppend::noopen: Cannot open {filename}."
          ));
          return Some(Ok(fail_expr()));
        }
        if let Ok(mut file) = std::fs::OpenOptions::new()
          .create(true)
          .append(true)
          .open(crate::vfs::resolve(&filename))
        {
          if file.write_all(to_write.as_bytes()).is_err() {
            crate::emit_message(&format!(
              "PutAppend::noopen: Cannot open {filename}."
            ));
            return Some(Ok(fail_expr()));
          }
        } else {
          crate::emit_message(&format!(
            "PutAppend::noopen: Cannot open {filename}."
          ));
          return Some(Ok(fail_expr()));
        }
      }
      return Some(Ok(null_expr()));
    }
    #[cfg(not(target_arch = "wasm32"))]
    "Export" if args.len() >= 2 => {
      let filename = match &args[0] {
        Expr::String(s) => s.clone(),
        other => {
          return Some(Err(InterpreterError::EvaluationError(format!(
            "Export: first argument must be a filename string, got {}",
            expr_to_string(other)
          ))));
        }
      };
      // Determine the export format from the explicit third argument or,
      // failing that, from the filename extension.
      let explicit_fmt = args.get(2).and_then(|a| {
        if let Expr::String(s) = a {
          Some(s.to_ascii_uppercase())
        } else {
          None
        }
      });
      let ext_fmt = std::path::Path::new(&filename)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_uppercase);
      let fmt = explicit_fmt.or(ext_fmt).unwrap_or_default();

      // Exporting a graphic writes it to the file; it must not also appear as
      // inline output in visual frontends (playground, woxi-studio). Evaluating
      // `args[1]` (e.g. `BarChart[...]`) already pushed its SVG into the capture
      // buffer, so drop that entry. The `-Graphics-` placeholder case is handled
      // in the generic branch below, after its SVG is read from the buffer.
      if let Expr::Graphics { svg, .. } = &args[1] {
        crate::remove_captured_graphics(svg);
      }

      // Handle Image export.  Vector formats (SVG) wrap the raster in a
      // base64-encoded PNG <image> element so the file is a valid SVG;
      // every other format is written as a raster file by the image crate.
      if let Expr::Image {
        width,
        height,
        channels,
        data,
        display_size,
        color_space,
        ..
      } = &args[1]
      {
        let (channels, data) = crate::functions::image_ast::rgb_pixels(
          *color_space,
          *channels,
          data,
        );
        let (channels, data) = (&channels, &*data);
        if fmt == "SVG" {
          let svg = crate::functions::image_ast::image_to_svg_document(
            *width,
            *height,
            *channels,
            data,
            *display_size,
          );
          if let Err(e) = std::fs::write(crate::vfs::resolve(&filename), &svg)
            .map_err(|e| {
              InterpreterError::EvaluationError(format!("Export: {e}"))
            })
          {
            return Some(Err(e));
          }
          return Some(Ok(Expr::String(filename)));
        }
        if let Err(e) = crate::functions::image_ast::export_image(
          &filename, *width, *height, *channels, data,
        ) {
          return Some(Err(e));
        }
        return Some(Ok(Expr::String(filename)));
      }

      if fmt == "XLSX" {
        if let Err(e) =
          crate::functions::xlsx_ast::xlsx_export_file(&filename, &args[1])
        {
          return Some(Err(e));
        }
        return Some(Ok(Expr::String(filename)));
      }

      if fmt == "PDF" {
        let svg = expr_to_svg(&args[1]);
        match svg_to_pdf_bytes(&svg) {
          Ok(pdf_bytes) => {
            if let Err(e) =
              std::fs::write(crate::vfs::resolve(&filename), &pdf_bytes)
                .map_err(|e| {
                  InterpreterError::EvaluationError(format!("Export: {e}"))
                })
            {
              return Some(Err(e));
            }
            return Some(Ok(Expr::String(filename)));
          }
          Err(e) => return Some(Err(e)),
        }
      }

      if fmt == "SVG" {
        let svg = export_svg(&args[1]);
        // expr_to_svg returns an empty string when a graphics head fails to
        // render; fall back to the text rendering so the file stays valid SVG.
        let svg = if svg.is_empty() {
          expr_text_svg(&args[1])
        } else {
          svg
        };
        let svg = embed_used_fonts(&svg);
        if let Err(e) = std::fs::write(crate::vfs::resolve(&filename), &svg)
          .map_err(|e| {
            InterpreterError::EvaluationError(format!("Export: {e}"))
          })
        {
          return Some(Err(e));
        }
        return Some(Ok(Expr::String(filename)));
      }

      // Raster image formats: rasterize the SVG and write via the image crate.
      if matches!(
        fmt.as_str(),
        "PNG" | "JPG" | "JPEG" | "GIF" | "BMP" | "TIF" | "TIFF"
      ) {
        // Parse ImageResolution option. Wolfram Language exports rasters
        // at 144 dpi by default (2 pixels per printer point).
        let mut dpi: f64 = 144.0;
        // Frame delay in hundredths of a second (GIF's native unit).
        // Default 1/8 s = 12 (matches Mathematica's 8 fps default for
        // animated GIF export).
        let mut frame_delay_hundredths: u16 = 12;
        for opt in &args[2..] {
          if let Expr::Rule {
            pattern,
            replacement,
          } = opt
            && let Expr::Identifier(k) = pattern.as_ref()
          {
            match k.as_str() {
              "ImageResolution" => match replacement.as_ref() {
                Expr::Integer(n) => dpi = *n as f64,
                Expr::Real(f) => dpi = *f,
                _ => {
                  return Some(Err(InterpreterError::EvaluationError(
                    "Export: ImageResolution must be a numeric value".into(),
                  )));
                }
              },
              "AnimationRate" | "FrameRate" => {
                // Frames per second → hundredths-of-a-second per frame.
                let fps = match replacement.as_ref() {
                  Expr::Integer(n) => *n as f64,
                  Expr::Real(f) => *f,
                  _ => 30.0,
                };
                if fps > 0.0 {
                  frame_delay_hundredths =
                    (100.0 / fps).round().clamp(1.0, 65535.0) as u16;
                }
              }
              _ => {}
            }
          }
        }

        // Animated GIF path: when exporting a list of graphics to GIF,
        // rasterize each element as a frame.
        if fmt == "GIF"
          && let Expr::List(items) = &args[1]
          && items.len() >= 2
          && items.iter().all(is_rasterizable_frame)
        {
          let mut frames =
            Vec::<crate::functions::image_ast::GifFrame>::with_capacity(
              items.len(),
            );
          for item in items {
            let svg = crate::with_light_mode(|| expr_to_svg(item));
            match crate::functions::image_ast::rasterize_svg(&svg, dpi) {
              Ok(Expr::Image {
                width,
                height,
                channels,
                ref data,
                ..
              }) => {
                let dyn_img =
                  crate::functions::image_ast::expr_to_dynamic_image(
                    width, height, channels, data,
                  );
                frames.push(crate::functions::image_ast::GifFrame {
                  image: dyn_img.to_rgba8(),
                  delay_hundredths: frame_delay_hundredths,
                });
              }
              Ok(_) => unreachable!("rasterize_svg returns Expr::Image"),
              Err(e) => return Some(Err(e)),
            }
          }
          if let Err(e) =
            crate::functions::image_ast::export_animated_gif(&filename, frames)
          {
            return Some(Err(e));
          }
          return Some(Ok(Expr::String(filename)));
        }

        let svg = crate::with_light_mode(|| expr_to_svg(&args[1]));
        match crate::functions::image_ast::rasterize_svg(&svg, dpi) {
          Ok(Expr::Image {
            width,
            height,
            channels,
            ref data,
            ..
          }) => {
            if let Err(e) = crate::functions::image_ast::export_image(
              &filename, width, height, channels, data,
            ) {
              return Some(Err(e));
            }
            return Some(Ok(Expr::String(filename)));
          }
          Ok(_) => unreachable!("rasterize_svg returns Expr::Image"),
          Err(e) => return Some(Err(e)),
        }
      }
      // WAV export of a playable sound (Play[…] / Sound[…] / Audio[…]).
      if matches!(fmt.as_str(), "WAV" | "WAVE")
        && let Some(bytes) =
          crate::functions::sound::expr_to_wav_bytes(&args[1])
      {
        if let Err(e) = std::fs::write(crate::vfs::resolve(&filename), &bytes)
          .map_err(|e| {
            InterpreterError::EvaluationError(format!("Export: {e}"))
          })
        {
          return Some(Err(e));
        }
        return Some(Ok(Expr::String(filename)));
      }

      // MIDI export of a computational-music object (MusicScore / MusicVoice / …).
      if (fmt == "MID" || fmt == "MIDI")
        && let Some(bytes) =
          crate::functions::music_midi::music_to_midi(&args[1])
      {
        if let Err(e) = std::fs::write(crate::vfs::resolve(&filename), &bytes)
          .map_err(|e| {
            InterpreterError::EvaluationError(format!("Export: {e}"))
          })
        {
          return Some(Err(e));
        }
        return Some(Ok(Expr::String(filename)));
      }

      // A text format is written exactly as `ExportString` renders it, so
      // `Export["t.csv", {{1, 2}}]` holds the CSV rows, not the list's text.
      let text_format = match fmt.as_str() {
        "CSV" => Some("CSV"),
        "TSV" | "TAB" => Some("TSV"),
        "JSON" => Some("JSON"),
        "RAWJSON" => Some("RawJSON"),
        "TXT" | "TEXT" => Some("Text"),
        "DAT" | "TABLE" => Some("Table"),
        "M" | "WL" | "PACKAGE" => Some("Package"),
        "LIST" => Some("List"),
        "LINES" => Some("Lines"),
        "STRING" => Some("String"),
        _ => None,
      };
      if let Some(text_format) = text_format
        && !matches!(&args[1], Expr::Graphics { .. })
      {
        let rendered = match crate::evaluator::evaluate_function_call_ast(
          "ExportString",
          &[args[1].clone(), Expr::String(text_format.to_string())],
        ) {
          Ok(r) => r,
          Err(e) => return Some(Err(e)),
        };
        let Expr::String(text) = &rendered else {
          return Some(Ok(fail_expr()));
        };
        // These formats come back from `ExportString` as their UTF-8 bytes,
        // one character per byte; writing that string as UTF-8 again would
        // encode non-ASCII text twice.
        let bytes: Vec<u8> = if matches!(
          text_format,
          "CSV"
            | "TSV"
            | "JSON"
            | "RawJSON"
            | "Text"
            | "Table"
            | "List"
            | "Lines"
        ) && text.chars().all(|c| (c as u32) < 256)
        {
          text.chars().map(|c| c as u8).collect()
        } else {
          text.clone().into_bytes()
        };
        if let Err(e) = std::fs::write(crate::vfs::resolve(&filename), bytes)
          .map_err(|e| {
            InterpreterError::EvaluationError(format!("Export: {e}"))
          })
        {
          return Some(Err(e));
        }
        return Some(Ok(Expr::String(filename)));
      }

      // The second argument has already been evaluated, which triggers
      // capture_graphics() for Plot expressions.  Grab the SVG.
      let content = match &args[1] {
        Expr::Graphics { svg: svg_data, .. } => svg_data.clone(),
        Expr::Identifier(s) if s == "-Graphics-" || s == "-Graphics3D-" => {
          match crate::get_captured_graphics().ok_or_else(|| {
            InterpreterError::EvaluationError(
              "Export: no graphics to export".into(),
            )
          }) {
            Ok(v) => {
              // Written to the file, so don't also render it inline.
              crate::remove_captured_graphics(&v);
              v
            }
            Err(e) => return Some(Err(e)),
          }
        }
        Expr::String(s) => s.clone(),
        other => expr_to_string(other),
      };
      if let Err(e) = std::fs::write(crate::vfs::resolve(&filename), &content)
        .map_err(|e| InterpreterError::EvaluationError(format!("Export: {e}")))
      {
        return Some(Err(e));
      }
      return Some(Ok(Expr::String(filename)));
    }
    // Browser (WASM) `Export`: there is no filesystem, so instead of writing to
    // disk we serialize the value and hand the bytes to the host via
    // `record_exported_file`, which surfaces them as downloads. Only the
    // formats whose encoders compile to `wasm32` are supported; native-only
    // formats (raster images, PDF, XLSX) return a clear error.
    #[cfg(target_arch = "wasm32")]
    "Export" if args.len() >= 2 => {
      let filename = match &args[0] {
        Expr::String(s) => s.clone(),
        other => {
          return Some(Err(InterpreterError::EvaluationError(format!(
            "Export: first argument must be a filename string, got {}",
            expr_to_string(other)
          ))));
        }
      };
      // Format from an explicit third-argument string, else the file extension.
      let explicit_fmt = args.get(2).and_then(|a| {
        if let Expr::String(s) = a {
          Some(s.to_ascii_uppercase())
        } else {
          None
        }
      });
      let ext_fmt = std::path::Path::new(&filename)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_uppercase());
      let fmt = explicit_fmt.or(ext_fmt).unwrap_or_default();
      let data = &args[1];

      // Exporting a graphic writes it to the file; it must not also appear as
      // inline output in the playground. Evaluating `args[1]` already pushed its
      // SVG into the capture buffer, so drop that entry. The `-Graphics-`
      // placeholder case is handled in the generic branch below, after its SVG
      // is read from the buffer.
      if let Expr::Graphics { svg, .. } = data {
        crate::remove_captured_graphics(svg);
      }

      // Set to Some(format) when `bytes` is SVG the host must rasterize in the
      // browser (graphics → PNG/JPEG), rather than ready-to-save file bytes.
      let mut rasterize: Option<String> = None;

      let bytes: Vec<u8> = match fmt.as_str() {
        "CSV" => export_string_csv(data, ',', true, true).into_bytes(),
        // Symbolic XML (an XMLElement or a whole XMLObject document) is
        // written back out as markup.
        "XML" => match crate::functions::xml_ast::xml_to_string(data) {
          Some(text) => text.into_bytes(),
          None => {
            return Some(Err(InterpreterError::EvaluationError(
              "Export: value is not symbolic XML".into(),
            )));
          }
        },
        "TSV" => export_string_csv(data, '\t', true, true).into_bytes(),
        "JSON" | "RAWJSON" => match export_string_json(data, 0, false) {
          Some(mut json) => {
            json.push('\n');
            json.into_bytes()
          }
          None => {
            return Some(Err(InterpreterError::EvaluationError(
              "Export: value cannot be serialized to JSON".into(),
            )));
          }
        },
        "SVG" => {
          let svg = expr_to_svg(data);
          // expr_to_svg is empty when a graphics head fails to render; fall
          // back to the text rendering so the file stays valid SVG.
          let svg = if svg.is_empty() {
            expr_text_svg(data)
          } else {
            svg
          };
          embed_used_fonts(&svg).into_bytes()
        }
        "WAV" | "WAVE" => {
          match crate::functions::sound::expr_to_wav_bytes(data) {
            Some(b) => b,
            None => {
              return Some(Err(InterpreterError::EvaluationError(
                "Export: value is not a playable sound".into(),
              )));
            }
          }
        }
        "MID" | "MIDI" => {
          match crate::functions::music_midi::music_to_midi(data) {
            Some(b) => b,
            None => {
              return Some(Err(InterpreterError::EvaluationError(
                "Export: value is not a music object".into(),
              )));
            }
          }
        }
        // Raster image formats. An existing Image is encoded here directly
        // (the `image` crate compiles to wasm). Graphics/plots can't be
        // rasterized in wasm (the SVG rasterizer, resvg, is native-only), so
        // their SVG is handed to the host to rasterize via a browser canvas —
        // which supports PNG and JPEG only. GIF/BMP/TIFF of a plot is rejected.
        "PNG" | "JPG" | "JPEG" | "GIF" | "BMP" | "TIF" | "TIFF" => match data {
          Expr::Image {
            width,
            height,
            channels,
            data: pixels,
            color_space,
            ..
          } => match {
            let (ch, px) = crate::functions::image_ast::rgb_pixels(
              *color_space,
              *channels,
              pixels,
            );
            crate::functions::image_ast::export_image_bytes(
              &fmt, *width, *height, ch, &px,
            )
          } {
            Ok(b) => b,
            Err(e) => return Some(Err(e)),
          },
          _ if matches!(fmt.as_str(), "PNG" | "JPG" | "JPEG") => {
            let svg = expr_to_svg(data);
            let svg = if svg.is_empty() {
              expr_text_svg(data)
            } else {
              svg
            };
            rasterize = Some(if fmt == "PNG" { "png" } else { "jpg" }.into());
            svg.into_bytes()
          }
          _ => {
            return Some(Err(InterpreterError::EvaluationError(format!(
              "Export: {} export of a non-image expression (e.g. a plot) is \
               not supported in the browser; export as PNG or SVG instead",
              fmt
            ))));
          }
        },
        // Formats whose encoders are native-only in the WASM build.
        "PDF" | "XLSX" => {
          return Some(Err(InterpreterError::EvaluationError(format!(
            "Export: \"{}\" export is not supported in the browser",
            fmt
          ))));
        }
        // Text and unrecognized formats: strings verbatim, a list one element
        // per line, graphics as their SVG, other expressions rendered directly.
        _ => {
          let elem = |e: &Expr| match e {
            Expr::String(s) => s.clone(),
            _ => crate::syntax::format_expr(e, crate::syntax::ExprForm::Output),
          };
          let content = match data {
            Expr::Graphics { svg, .. } => svg.clone(),
            Expr::Identifier(s) if s == "-Graphics-" || s == "-Graphics3D-" => {
              let svg = crate::get_captured_graphics().unwrap_or_default();
              // Written to the file, so don't also render it inline.
              crate::remove_captured_graphics(&svg);
              svg
            }
            Expr::String(s) => s.clone(),
            Expr::List(items) => {
              items.iter().map(elem).collect::<Vec<_>>().join("\n")
            }
            other => elem(other),
          };
          content.into_bytes()
        }
      };

      crate::wasm::record_exported_file(
        &filename,
        &bytes,
        rasterize.as_deref(),
      );
      return Some(Ok(Expr::String(filename)));
    }
    "ExportString" if args.len() == 2 || args.len() == 3 => {
      // ExportString[expr, "format"] - return string representation.
      // An optional third argument carries format options; for JSON the
      // "Compact" -> True option emits the value with no extra whitespace.
      let compact = matches!(args.get(2), Some(Expr::Rule { pattern, replacement })
        if matches!(pattern.as_ref(), Expr::String(s) if s == "Compact")
          && matches!(replacement.as_ref(), Expr::Identifier(v) if v == "True"));
      let format_str = match &args[1] {
        Expr::String(s) => s.clone(),
        _ => {
          // Return unevaluated for non-string format
          return Some(Ok(unevaluated("ExportString", args)));
        }
      };
      if format_str == "SVG" || format_str == "PDF" {
        let svg = if format_str == "SVG" {
          export_svg(&args[0])
        } else {
          expr_to_svg(&args[0])
        };
        if format_str == "PDF" {
          #[cfg(not(target_arch = "wasm32"))]
          {
            match svg_to_pdf_bytes(&svg) {
              Ok(pdf_bytes) => {
                // Return raw PDF bytes as a String (binary content)
                let pdf_str =
                  pdf_bytes.into_iter().map(|b| b as char).collect::<String>();
                return Some(Ok(Expr::String(pdf_str)));
              }
              Err(e) => return Some(Err(e)),
            }
          }
          #[cfg(target_arch = "wasm32")]
          {
            return Some(Ok(unevaluated("ExportString", args)));
          }
        }
        return Some(Ok(Expr::String(embed_used_fonts(&svg))));
      }
      if format_str == "CSV" || format_str == "TSV" {
        let sep = if format_str == "CSV" { ',' } else { '\t' };
        return Some(Ok(byte_string(&export_string_csv(
          &args[0], sep, true, true,
        ))));
      }
      // Symbolic XML is written back out as markup.
      if format_str == "XML" {
        return Some(Ok(
          match crate::functions::xml_ast::xml_to_string(&args[0]) {
            Some(text) => Expr::String(text),
            None => fail_expr(),
          },
        ));
      }
      // "Table" is tab-separated like TSV but leaves strings unquoted and
      // emits no trailing newline.
      if format_str == "Table" {
        return Some(Ok(byte_string(&export_string_csv(
          &args[0], '\t', false, false,
        ))));
      }
      if format_str == "JSON" || format_str == "RawJSON" {
        // A value JSON cannot represent fails the export outright (the
        // offending part has already been reported); the call does not come
        // back unevaluated.
        return Some(Ok(match export_string_json(&args[0], 0, compact) {
          Some(json) => byte_string(&json),
          None => fail_expr(),
        }));
      }
      // "Package" is the expression in InputForm under the kernel's banner.
      if format_str == "Package" {
        return Some(Ok(Expr::String(format!(
          "(* Created with the Wolfram Language : www.wolfram.com *)\n{}\n",
          crate::syntax::format_expr(&args[0], crate::syntax::ExprForm::Input)
        ))));
      }
      // "String" is the expression's own text: ExportString[{{1, 2}}, "String"]
      // is "{{1, 2}}", not the row-per-line layout of "Text".
      if format_str == "String" {
        let text = match &args[0] {
          Expr::String(s) => s.clone(),
          other => {
            crate::syntax::format_expr(other, crate::syntax::ExprForm::Output)
          }
        };
        return Some(Ok(Expr::String(text)));
      }
      // "Text"/"Lines"/"List": a string is emitted verbatim; a list has each
      // element rendered (OutputForm, strings unquoted) on its own line; an
      // atom is rendered directly.
      if format_str == "Text" || format_str == "Lines" || format_str == "List" {
        let elem = |e: &Expr| match e {
          Expr::String(s) => s.clone(),
          _ => crate::syntax::format_expr(e, crate::syntax::ExprForm::Output),
        };
        let s = match &args[0] {
          Expr::String(s) => s.clone(),
          Expr::List(items) => {
            items.iter().map(elem).collect::<Vec<_>>().join("\n")
          }
          other => elem(other),
        };
        return Some(Ok(byte_string(&s)));
      }
      // Return unevaluated for unsupported formats
      return Some(Ok(unevaluated("ExportString", args)));
    }
    #[cfg(not(target_arch = "wasm32"))]
    "Find" if args.len() >= 2 => {
      // Find[stream_or_file, "text" | {"a", "b", …}] - find first line
      // that contains any of the search strings. Accepts file paths,
      // InputStream[…] / OutputStream[…] backed by either a file or a
      // string buffer. Advances the stream's position past the matched
      // line so consecutive Find calls walk forward.
      let all_args = args;
      let (args, opts) = super::split_trailing_options(all_args);
      if args.len() != 2 {
        return Some(Ok(unevaluated("Find", all_args)));
      }
      let Some(search) = RecordSearch::parse(&opts) else {
        return Some(Ok(unevaluated("Find", all_args)));
      };
      let is_stream = |e: &Expr| {
        matches!(e, Expr::FunctionCall { name, args }
          if (name == "InputStream" || name == "OutputStream")
            && args.len() == 2)
      };
      if !matches!(&args[0], Expr::String(_)) && !is_stream(&args[0]) {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "Find::stream: ",
          &args[0],
          " is not a string, SocketObject, InputStream[ ] or OutputStream[ ].",
        ));
        return Some(Ok(fail_expr()));
      }
      let search_terms: Vec<String> = match &args[1] {
        Expr::String(s) => vec![s.clone()],
        Expr::List(items)
          if !items.is_empty()
            && items.iter().all(|it| matches!(it, Expr::String(_))) =>
        {
          items
            .iter()
            .filter_map(|it| match it {
              Expr::String(s) => Some(s.clone()),
              _ => None,
            })
            .collect()
        }
        _ => {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "Find::strs: A string or nonempty list of strings is expected at position 2 in ",
            &unevaluated("Find", all_args),
            ".",
          ));
          return Some(Ok(fail_expr()));
        }
      };

      // (content, start_pos, optional stream id for position advance)
      let (content, start_pos, stream_id) = match &args[0] {
        // A `"!command"` name searches the command's output.
        Expr::String(path) => {
          let body = match command_file_spec(path) {
            Some(command) => run_command_capture(command),
            None => std::fs::read_to_string(crate::vfs::resolve(path)).ok(),
          };
          if let Some(c) = body {
            (c, 0usize, None)
          } else {
            crate::emit_message(&format!("Find::noopen: Cannot open {path}."));
            return Some(Ok(fail_expr()));
          }
        }
        Expr::FunctionCall {
          name: stream_head,
          args: stream_args,
        } if (stream_head == "InputStream"
          || stream_head == "OutputStream")
          && stream_args.len() == 2 =>
        {
          if let Expr::Integer(id) = &stream_args[1] {
            let id_usize = *id as usize;
            match get_stream_content(id_usize) {
              Some((c, p)) => (c, p, Some(id_usize)),
              None => return Some(Ok(fail_expr())),
            }
          } else {
            return Some(Ok(fail_expr()));
          }
        }
        _ => unreachable!("Find's first argument was checked above"),
      };

      for record in search.read.records(&content, start_pos.min(content.len()))
      {
        if search.matches(&record.text, &search_terms) {
          if let Some(id) = stream_id {
            set_stream_position(id, record.end);
          }
          return Some(Ok(str_expr(&record.text)));
        }
      }
      if let Some(id) = stream_id {
        set_stream_position(id, content.len());
      }
      return Some(Ok(id_expr("EndOfFile")));
    }
    #[cfg(not(target_arch = "wasm32"))]
    "FindList" => {
      // FindList[file(s), text(s)[, n]] — all lines containing any of the
      // search strings (literal, case-sensitive substrings). Errors return
      // $Failed with the matching wolframscript message; a failed file in
      // a file LIST contributes a $Failed element instead.
      let failed = || Some(Ok(fail_expr()));
      let call_expr = unevaluated("FindList", args);
      if args.len() < 2 {
        let (tag, noun) = if args.len() == 1 {
          ("argtu", "1 argument")
        } else {
          ("argt", "0 arguments")
        };
        crate::emit_message(&format!(
          "FindList::{tag}: FindList called with {noun}; 2 or 3 arguments are expected."
        ));
        return failed();
      }
      if args.len() > 3 {
        for extra in &args[3..] {
          let is_opt = matches!(
            extra,
            Expr::Rule { .. } | Expr::RuleDelayed { .. } | Expr::List(_)
          );
          if !is_opt {
            crate::emit_message(&crate::syntax::format_message_pieces(&[
              crate::syntax::MessagePiece::Text(
                "FindList::nonopt: Options expected (instead of ".to_string(),
              ),
              crate::syntax::MessagePiece::Expr(extra),
              crate::syntax::MessagePiece::Text(
                ") beyond position 3 in ".to_string(),
              ),
              crate::syntax::MessagePiece::Expr(&call_expr),
              crate::syntax::MessagePiece::Text(
                ". An option must be a rule or a list of rules.".to_string(),
              ),
            ]));
            return failed();
          }
        }
      }
      let options = super::split_trailing_options(&args[2..]).1;
      // An option FindList does not know is an error: FindList::optx and
      // $Failed, as in wolframscript.
      if let Some((unknown, _)) = options.iter().find(|(name, _)| {
        !matches!(
          name.as_str(),
          "AnchoredSearch"
            | "WordSearch"
            | "IgnoreCase"
            | "RecordSeparators"
            | "WordSeparators"
        )
      }) {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(format!(
            "FindList::optx: Unknown option {unknown} in "
          )),
          crate::syntax::MessagePiece::Expr(&call_expr),
          crate::syntax::MessagePiece::Text(".".to_string()),
        ]));
        return failed();
      }
      let Some(search) = RecordSearch::parse(&options) else {
        return Some(Ok(unevaluated("FindList", args)));
      };
      let terms: Vec<String> = match &args[1] {
        Expr::String(s) => vec![s.clone()],
        Expr::List(items)
          if !items.is_empty()
            && items.iter().all(|it| matches!(it, Expr::String(_))) =>
        {
          items
            .iter()
            .map(|it| {
              let Expr::String(s) = it else { unreachable!() };
              s.clone()
            })
            .collect()
        }
        _ => {
          crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("FindList::strs: A string or nonempty list of strings is expected at position 2 in ".to_string()),
crate::syntax::MessagePiece::Expr(&call_expr),
crate::syntax::MessagePiece::Text(".".to_string()),
]));
          return failed();
        }
      };
      let limit: usize = match args.get(2) {
        None => usize::MAX,
        Some(Expr::Rule { .. } | Expr::RuleDelayed { .. }) => usize::MAX,
        Some(Expr::Integer(n)) if *n >= 0 => *n as usize,
        Some(_) => {
          crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("FindList::intnm: Non-negative machine-sized integer expected at position 3 in ".to_string()),
crate::syntax::MessagePiece::Expr(&call_expr),
crate::syntax::MessagePiece::Text(".".to_string()),
]));
          return failed();
        }
      };
      let (files, is_list): (Vec<Expr>, bool) = match &args[0] {
        Expr::String(_) => (vec![args[0].clone()], false),
        // A stream is searched from its current position on.
        Expr::FunctionCall {
          name: stream_head,
          args: stream_args,
        } if (stream_head == "InputStream"
          || stream_head == "OutputStream")
          && stream_args.len() == 2 =>
        {
          let Expr::Integer(id) = &stream_args[1] else {
            return failed();
          };
          let Some((content, position)) = get_stream_content(*id as usize)
          else {
            return failed();
          };
          let out: Vec<Expr> = search
            .read
            .records(&content, position.min(content.len()))
            .into_iter()
            .filter(|r| search.matches(&r.text, &terms))
            .take(limit)
            .map(|r| str_expr(&r.text))
            .collect();
          set_stream_position(*id as usize, content.len());
          return Some(Ok(Expr::List(out.into())));
        }
        Expr::List(items) => (items.iter().cloned().collect(), true),
        other => {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "FindList::stream: ",
            other,
            " is not a string, SocketObject, InputStream[ ] or OutputStream[ ].",
          ));
          return failed();
        }
      };
      let mut out: Vec<Expr> = Vec::new();
      let mut found = 0usize;
      for f in &files {
        if found >= limit {
          break;
        }
        let Expr::String(path) = f else {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "FindList::stream: ",
            f,
            " is not a string, SocketObject, InputStream[ ] or OutputStream[ ].",
          ));
          if !is_list {
            return failed();
          }
          out.push(fail_expr());
          continue;
        };
        // A `"!command"` entry searches that command's output.
        let read = match command_file_spec(path) {
          Some(command) => run_command_capture(command).ok_or(()),
          None => {
            std::fs::read_to_string(crate::vfs::resolve(path)).map_err(|_| ())
          }
        };
        match read {
          Err(()) => {
            crate::emit_message(&format!(
              "FindList::noopen: Cannot open {path}."
            ));
            if !is_list {
              return failed();
            }
            out.push(fail_expr());
          }
          Ok(content) => {
            for record in search.read.records(&content, 0) {
              if found >= limit {
                break;
              }
              if search.matches(&record.text, &terms) {
                out.push(str_expr(&record.text));
                found += 1;
              }
            }
          }
        }
      }
      return Some(Ok(Expr::List(out.into())));
    }
    #[cfg(not(target_arch = "wasm32"))]
    "CreateFile" => {
      let filename_opt = if args.is_empty() {
        None
      } else if let Expr::String(s) = &args[0] {
        Some(s.clone())
      } else {
        let s = expr_to_raw_string(&args[0]);
        Some(s)
      };
      return Some(match crate::utils::create_file(filename_opt) {
        Ok(path) => Ok(Expr::String(path.to_string_lossy().into_owned())),
        Err(err) => Err(InterpreterError::EvaluationError(err.to_string())),
      });
    }
    #[cfg(not(target_arch = "wasm32"))]
    "Directory" if args.is_empty() => {
      return Some(Ok(Expr::String(crate::vfs::current_dir())));
    }
    "NotebookDirectory" if args.is_empty() => {
      return Some(if let Some(dir) = crate::get_notebook_directory() {
        Ok(Expr::String(dir))
      } else {
        crate::emit_message(
          "NotebookDirectory::nosv: The notebook directory is not available outside a notebook front-end.",
        );
        Ok(unevaluated("NotebookDirectory", args))
      });
    }
    #[cfg(not(target_arch = "wasm32"))]
    // ParentDirectory[], ParentDirectory[dir], ParentDirectory[dir, n] (n
    // levels up). The directory (a string or File[…]) must exist, as in WL:
    // anything else is ::dirnex and stays unevaluated. The result is always
    // a string.
    "ParentDirectory" if args.len() <= 2 => {
      let base = match args.first() {
        None => crate::vfs::current_dir(),
        Some(Expr::String(s)) => s.clone(),
        Some(Expr::FunctionCall { name, args: fa })
          if name == "File" && matches!(fa.as_slice(), [Expr::String(_)]) =>
        {
          let Expr::String(s) = &fa[0] else {
            return None;
          };
          s.clone()
        }
        _ => return Some(Ok(unevaluated("ParentDirectory", args))),
      };
      let levels = match args.get(1) {
        None => 1,
        Some(Expr::Integer(n)) if *n >= 1 => *n as usize,
        Some(_) => {
          crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("ParentDirectory::intpm: Positive machine-sized integer expected at position 2 in ".to_string()),
crate::syntax::MessagePiece::Expr(&unevaluated("ParentDirectory", args)),
crate::syntax::MessagePiece::Text(".".to_string()),
]));
          return Some(Ok(unevaluated("ParentDirectory", args)));
        }
      };
      if !crate::vfs::is_dir(&base) {
        crate::emit_message(&format!(
          "ParentDirectory::dirnex: Directory {base} does not exist."
        ));
        return Some(Ok(unevaluated("ParentDirectory", args)));
      }
      let mut parent = base;
      for _ in 0..levels {
        parent = std::path::Path::new(&parent)
          .parent()
          .map_or_else(|| parent.clone(), |p| p.to_string_lossy().into_owned());
      }
      return Some(Ok(Expr::String(parent)));
    }
    "DirectoryName" if !args.is_empty() => {
      return Some(Ok(directory_name(args)));
    }
    "ToFileName" if args.len() == 1 || args.len() == 2 => {
      let sep = std::path::MAIN_SEPARATOR.to_string();
      let collect_dirs = |expr: &Expr| -> Option<Vec<String>> {
        match expr {
          Expr::String(s) => Some(vec![s.clone()]),
          Expr::List(parts) => {
            let mut segments = Vec::with_capacity(parts.len());
            for p in parts {
              if let Expr::String(s) = p {
                segments.push(s.clone());
              } else {
                return None;
              }
            }
            Some(segments)
          }
          _ => None,
        }
      };
      if args.len() == 1 {
        if let Some(dirs) = collect_dirs(&args[0]) {
          let joined = dirs.join(&sep);
          return Some(Ok(Expr::String(format!("{joined}{sep}"))));
        }
      } else if let (Some(dirs), Expr::String(file)) =
        (collect_dirs(&args[0]), &args[1])
      {
        let mut all = dirs;
        all.push(file.clone());
        return Some(Ok(Expr::String(all.join(&sep))));
      }
      return Some(Ok(unevaluated("ToFileName", args)));
    }
    "FileNameJoin" if args.len() == 1 || args.len() == 2 => {
      // Detect OperatingSystem option from second argument (a Rule).
      let sep: char = if args.len() == 2 {
        let mut s = std::path::MAIN_SEPARATOR;
        if let Expr::Rule {
          pattern,
          replacement,
        } = &args[1]
          && matches!(pattern.as_ref(),
            Expr::Identifier(n) if n == "OperatingSystem")
          && let Expr::String(os) = replacement.as_ref()
        {
          s = if os == "Windows" { '\\' } else { '/' };
        }
        s
      } else {
        std::path::MAIN_SEPARATOR
      };
      if let Expr::List(parts) = &args[0] {
        let segments: Vec<&str> = parts
          .iter()
          .filter_map(|e| {
            if let Expr::String(s) = e {
              Some(s.as_str())
            } else {
              None
            }
          })
          .collect();
        if segments.len() == parts.len() {
          // A component may itself carry separators. Splitting them out
          // collapses the runs the join would otherwise leave behind, so
          // `{"/a", "b/", "c.wlx"}` is `"/a/b/c.wlx"`, not `"/a/b//c.wlx"`.
          let pieces: Vec<&str> = segments
            .iter()
            .flat_map(|segment| segment.split(path_separators(sep)))
            .collect();
          return Some(Ok(Expr::String(file_name_join(pieces, sep))));
        }
      }
      // A single string is a path already; joining it normalizes it —
      // `FileNameJoin["a//b/"]` is `"a/b"` — which is how WLX's importer
      // canonicalizes the path it stores in a component. Windows reads
      // either separator, so both split a path there; on Unix a backslash
      // is an ordinary character in a file name.
      if let Expr::String(path) = &args[0] {
        let pieces: Vec<&str> = path.split(path_separators(sep)).collect();
        return Some(Ok(Expr::String(file_name_join(pieces, sep))));
      }
      return Some(Ok(unevaluated("FileNameJoin", args)));
    }
    "FileNameSplit" if !args.is_empty() && args.len() <= 2 => {
      let sep = file_name_separator(args);
      if let [Expr::String(s)] = positional_args(args).as_slice() {
        let parts: Vec<Expr> =
          file_name_pieces(s, sep).into_iter().map(str_expr).collect();
        return Some(Ok(Expr::List(parts.into())));
      }
      return Some(Ok(unevaluated("FileNameSplit", args)));
    }
    "FileNameDepth" if !args.is_empty() && args.len() <= 2 => {
      // The depth is just how many components `FileNameSplit` reports.
      let sep = file_name_separator(args);
      if let [Expr::String(s)] = positional_args(args).as_slice() {
        return Some(Ok(Expr::Integer(file_name_pieces(s, sep).len() as i128)));
      }
      return Some(Ok(unevaluated("FileNameDepth", args)));
    }
    "ExpandFileName" if args.len() == 1 => {
      if let Expr::String(s) = &args[0] {
        // Windows has no HOME; fall back to USERPROFILE the way the rest
        // of the home-directory handling does (SetDirectory[],
        // $HomeDirectory, …).
        let expanded = if let Some(rest) = s.strip_prefix('~') {
          match std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE"))
          {
            Ok(home) => format!("{home}{rest}"),
            Err(_) => s.clone(),
          }
        } else {
          s.clone()
        };
        let path = std::path::PathBuf::from(&expanded);
        let abs = if path.is_relative() {
          if let Ok(cwd) = std::env::current_dir() {
            cwd.join(&path)
          } else {
            path
          }
        } else {
          path
        };
        // Normalize path components (resolve . and ..)
        let mut components = Vec::new();
        for component in abs.components() {
          match component {
            std::path::Component::ParentDir => {
              components.pop();
            }
            std::path::Component::CurDir => {}
            _ => components.push(component),
          }
        }
        let normalized: std::path::PathBuf = components.iter().collect();
        return Some(Ok(Expr::String(
          normalized.to_string_lossy().into_owned(),
        )));
      }
      // File[path] names the file it holds.
      if let Expr::FunctionCall { name, args: fargs } = &args[0]
        && name == "File"
        && fargs.len() == 1
      {
        return Some(crate::evaluator::evaluate_function_call_ast(
          "ExpandFileName",
          &fargs[..],
        ));
      }
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "ExpandFileName::badfile: The specified argument, ",
        &args[0],
        ", should be a valid string or File object.",
      ));
      return Some(Ok(Expr::Identifier("$Failed".to_string())));
    }
    "URLParse" if args.len() == 1 || args.len() == 2 => {
      return Some(crate::functions::http_ast::url_parse_ast(args));
    }
    // URLBuild[<|"Scheme" -> …, "Domain" -> …, "Path" -> …, …|>] assembles the
    // parts of a URL back into one.
    "URLBuild"
      if args.len() == 1 && matches!(&args[0], Expr::Association(_)) =>
    {
      let Expr::Association(entries) = &args[0] else {
        unreachable!();
      };
      return Some(Ok(Expr::String(url_build_from_parts(entries))));
    }
    "URLBuild" if args.len() == 1 || args.len() == 2 || args.len() == 3 => {
      // `CharacterEncoding -> enc` picks the bytes the query is
      // percent-encoded with.
      let all_args = args;
      let (args, mut opts) = super::split_trailing_options(all_args);
      let (sort_queries, remove_empty) =
        crate::functions::string_ast::take_query_options(&mut opts);
      let Ok(charset) =
        crate::functions::string_ast::character_encoding_option(&opts)
      else {
        return Some(Ok(unevaluated("URLBuild", all_args)));
      };
      let charset =
        charset.unwrap_or(crate::functions::string_ast::ByteCharset::Utf8);
      if args.is_empty() || args.len() > 2 {
        return Some(Ok(unevaluated("URLBuild", all_args)));
      }
      // URLBuild["url"] => "url"
      // URLBuild[{"base", "path1", ...}] => "base/path1/..."
      // URLBuild[{"base", ...}, {"key" -> "val", ...}] => "base/...?key=val&..."
      let parts = match &args[0] {
        Expr::String(s) => vec![s.clone()],
        Expr::FunctionCall { name, args: url } if name == "URL" => {
          match url.as_slice() {
            [Expr::String(s)] => vec![s.clone()],
            _ => return Some(Ok(unevaluated("URLBuild", all_args))),
          }
        }
        Expr::List(items) => {
          let mut strs = Vec::new();
          for item in items {
            match item {
              Expr::String(s) => strs.push(s.clone()),
              other => strs.push(expr_to_string(other)),
            }
          }
          strs
        }
        _ => {
          return Some(Ok(unevaluated("URLBuild", all_args)));
        }
      };

      // Build base URL from parts
      let mut url = if parts.is_empty() {
        String::new()
      } else {
        let base = parts[0].trim_end_matches('/').to_string();
        let mut result = base;
        for part in &parts[1..] {
          let segment = part.trim_matches('/');
          if !segment.is_empty() {
            result.push('/');
            result.push_str(segment);
          }
        }
        result
      };

      // Add query parameters
      if args.len() == 2 {
        let Some(new_pairs) =
          crate::functions::string_ast::query_pairs(&args[1])
        else {
          return Some(Ok(unevaluated("URLBuild", all_args)));
        };
        url =
          url_with_query(&url, new_pairs, sort_queries, remove_empty, charset);
      }

      return Some(Ok(Expr::String(url)));
    }
    // OpenRead[file] — open a file for reading, return InputStream[name, id]
    // OpenRead[file, BinaryFormat -> True] — same; binary mode is handled
    // by BinaryRead at read time, so the option is accepted as a pass-through.
    #[cfg(not(target_arch = "wasm32"))]
    "OpenRead" if (1..=2).contains(&args.len()) => {
      let (filename_arg, _opts) = io_split_filename_and_options(args);
      let filename = match filename_arg {
        Some(Expr::String(s)) => s.clone(),
        // Only a string names a file.
        Some(other) => {
          crate::emit_message_to_stdout(
            &crate::syntax::format_message_with_expr(
              "OpenRead::noopen: Cannot open ",
              other,
              ".",
            ),
          );
          return Some(Ok(fail_expr()));
        }
        None => {
          return Some(Ok(unevaluated("OpenRead", args)));
        }
      };
      let Some(id) = open_read_stream(&filename) else {
        crate::emit_message_to_stdout(&format!(
          "OpenRead::noopen: Cannot open {filename}."
        ));
        return Some(Ok(fail_expr()));
      };
      return Some(Ok(call(
        "InputStream",
        vec![Expr::String(filename), Expr::Integer(id as i128)],
      )));
    }
    // OpenWrite[file] — open a file for writing, return OutputStream[name, id]
    // OpenWrite[BinaryFormat -> True] — same, options pass-through.
    #[cfg(not(target_arch = "wasm32"))]
    "OpenWrite" if args.len() <= 2 => {
      let (filename_arg, _opts) = io_split_filename_and_options(args);
      let filename = match filename_arg {
        Some(Expr::String(s)) => s.clone(),
        // Only a string names a file.
        Some(other) => {
          crate::emit_message_to_stdout(
            &crate::syntax::format_message_with_expr(
              "OpenWrite::noopen: Cannot open ",
              other,
              ".",
            ),
          );
          return Some(Ok(fail_expr()));
        }
        None => {
          let path = match crate::utils::create_file(None)
            .map_err(|e| InterpreterError::EvaluationError(e.to_string()))
          {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
          };
          path.to_string_lossy().into_owned()
        }
      };
      // `"!command"` opens a pipe *into* an external command: whatever is
      // written to the stream becomes the command's standard input.
      let kind = if let Some(command) = command_file_spec(&filename) {
        let Ok(state) = spawn_command_sink(command) else {
          crate::emit_message_to_stdout(&format!(
            "OpenWrite::noopen: Cannot open {filename}."
          ));
          return Some(Ok(fail_expr()));
        };
        StreamKind::CommandSink(std::rc::Rc::new(RefCell::new(state)))
      } else {
        // Create or truncate the file
        if std::fs::File::create(crate::vfs::resolve(&filename)).is_err() {
          crate::emit_message_to_stdout(&format!(
            "OpenWrite::noopen: Cannot open {filename}."
          ));
          return Some(Ok(fail_expr()));
        }
        StreamKind::File(stream_file_path(&filename))
      };
      let id = register_stream(filename.clone(), kind);
      return Some(Ok(call(
        "OutputStream",
        vec![Expr::String(filename), Expr::Integer(id as i128)],
      )));
    }
    // BinaryWrite[stream, bytes]              — write bytes (Integers in 0..255)
    // BinaryWrite[stream, bytes, type]        — write with explicit type spec
    // BinaryWrite[stream, bytes, {types…}]    — per-element types
    //
    // Returns the same `stream`. Supported types: "Byte" (Integer → 1 byte),
    // "Character8" (Integer or 1-char String → 1 byte). The 2-arg form
    // infers the type from the value (Integer → Byte, String → Character8).
    #[cfg(not(target_arch = "wasm32"))]
    "BinaryWrite" if args.len() >= 2 => {
      let all_args = args;
      let (args, opts) = super::split_trailing_options(all_args);
      let unevaluated = || unevaluated("BinaryWrite", all_args);
      let Some(big_endian) = byte_ordering_option(&opts) else {
        return Some(Ok(unevaluated()));
      };
      if !(2..=3).contains(&args.len()) {
        return Some(Ok(unevaluated()));
      }
      let Some(targets) = io_write_targets(&args[0]) else {
        return Some(Ok(unevaluated()));
      };
      if let Some(failure) = socket_write_refusal(&targets, "BinaryWrite") {
        return Some(Ok(failure));
      }
      let bytes: Vec<u8> = if args.len() == 3 {
        // Explicit type spec — either a single type string applied to
        // every value or a list of per-element types.
        let mut out: Vec<u8> = Vec::new();
        let values: Vec<&Expr> = match &args[1] {
          Expr::List(items) => items.iter().collect(),
          v => vec![v],
        };
        let mut write =
          |v: &Expr, ty: &str| match encode_binary(v, ty, big_endian) {
            Some(b) => {
              out.extend(b);
              true
            }
            None => false,
          };
        match &args[2] {
          Expr::String(ty) => {
            for v in &values {
              if !write(v, ty) {
                return Some(Ok(unevaluated()));
              }
            }
          }
          Expr::List(types) => {
            if types.len() != values.len() {
              return Some(Ok(unevaluated()));
            }
            for (v, t) in values.iter().zip(types.iter()) {
              let Expr::String(ty) = t else {
                return Some(Ok(unevaluated()));
              };
              if !write(v, ty) {
                return Some(Ok(unevaluated()));
              }
            }
          }
          _ => return Some(Ok(unevaluated())),
        }
        out
      } else {
        // 2-arg form: infer type from the value(s).
        match &args[1] {
          Expr::Integer(n) => vec![(*n & 0xff) as u8],
          Expr::String(s) => s.as_bytes().to_vec(),
          // A ByteArray writes its bytes as they stand — the only way to
          // put binary data on a socket without one Integer per byte.
          Expr::FunctionCall {
            name,
            args: ba_args,
          } if name == "ByteArray" && ba_args.len() == 1 => {
            let Expr::String(b64) = &ba_args[0] else {
              return Some(Ok(unevaluated()));
            };
            use base64::Engine;
            match base64::engine::general_purpose::STANDARD.decode(b64) {
              Ok(bytes) => bytes,
              Err(_) => return Some(Ok(unevaluated())),
            }
          }
          Expr::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for it in items {
              match it {
                Expr::Integer(n) => out.push((*n & 0xff) as u8),
                Expr::String(s) => out.extend_from_slice(s.as_bytes()),
                _ => return Some(Ok(unevaluated())),
              }
            }
            out
          }
          _ => return Some(Ok(unevaluated())),
        }
      };
      if let Err(e) = write_targets_bytes(&targets, &bytes, "BinaryWrite") {
        return Some(Err(e));
      }
      // On a socket, BinaryWrite answers with the socket's output stream,
      // the way wolframscript writes through one.
      if let [WriteTarget::Socket(uuid)] = targets.as_slice() {
        return Some(Ok(socket_output_stream(uuid)));
      }
      return Some(Ok(args[0].clone()));
    }
    // BinaryRead[stream]                — read 1 Byte (Integer 0..255)
    // BinaryRead[stream, "Byte"]        — read 1 Byte
    // BinaryRead[stream, "Character8"]  — read 1 Char (String of length 1)
    // BinaryRead[stream, {forms…}]      — read N items, returning a List
    //
    // Sequential calls advance the stream's read position so a chain like
    //   BinaryRead[s]; BinaryRead[s, {"Character8","Character8"}]
    // returns the next bytes after the first call rather than starting
    // from offset 0 every time.
    #[cfg(not(target_arch = "wasm32"))]
    "BinaryRead" if !args.is_empty() => {
      let all_args = args;
      let (args, opts) = super::split_trailing_options(all_args);
      let Some(big_endian) = byte_ordering_option(&opts) else {
        return Some(Ok(unevaluated("BinaryRead", all_args)));
      };
      if !(1..=2).contains(&args.len()) {
        return Some(Ok(unevaluated("BinaryRead", all_args)));
      }
      if let Some(failure) =
        check_binary_read_args("BinaryRead", &args[0], args.get(1))
      {
        return Some(Ok(
          failure.unwrap_or_else(|| unevaluated("BinaryRead", all_args)),
        ));
      }
      // A file name reads through the stream open on it, opened on first
      // use, so consecutive reads continue where the last one stopped.
      let source = match &args[0] {
        Expr::String(path) => {
          if let Some(id) = implicit_input_stream(path) {
            call(
              "InputStream",
              vec![Expr::String(path.clone()), Expr::Integer(id as i128)],
            )
          } else {
            crate::emit_message(&format!(
              "BinaryRead::noopen: Cannot open {path}."
            ));
            return Some(Ok(fail_expr()));
          }
        }
        other => other.clone(),
      };
      let Some(path) = io_stream_path(&source) else {
        return Some(Ok(unevaluated("BinaryRead", all_args)));
      };
      // The stream id lets consecutive reads advance the position; an
      // id-less stream always reads from offset 0.
      let stream_id = io_stream_id(&source);
      let Ok(bytes) = io_binary_bytes(&source, &path) else {
        crate::emit_message(&format!(
          "BinaryRead::noopen: Cannot open {path}."
        ));
        return Some(Ok(fail_expr()));
      };
      let start_pos = stream_id.and_then(get_stream_position).unwrap_or(0);
      let form = if args.len() == 2 {
        args[1].clone()
      } else {
        str_expr("Byte")
      };
      // One object of the given type at `offset`, with its size, or
      // EndOfFile (size 0) past the end; `None` for an unknown type.
      let read_one = |form: &Expr, offset: usize| -> Option<(Expr, usize)> {
        let Expr::String(ty) = form else { return None };
        let size = binary_type_size(ty)?;
        Some(match bytes.get(offset..offset + size) {
          Some(chunk) => (decode_binary(chunk, ty, big_endian)?, size),
          None => (id_expr("EndOfFile"), 0),
        })
      };
      let items: Vec<&Expr> = match &form {
        Expr::String(_) => vec![&form],
        Expr::List(items) => items.iter().collect(),
        _ => return Some(Ok(unevaluated("BinaryRead", all_args))),
      };
      let mut out = Vec::with_capacity(items.len());
      let mut offset = start_pos;
      for it in items {
        let Some((value, size)) = read_one(it, offset) else {
          return Some(Ok(unevaluated("BinaryRead", all_args)));
        };
        offset += size;
        out.push(value);
      }
      if let Some(id) = stream_id {
        set_stream_position(id, offset);
      }
      return Some(Ok(match form {
        Expr::List(_) => Expr::List(out.into()),
        _ => out.pop().unwrap_or_else(|| id_expr("EndOfFile")),
      }));
    }
    // BinaryReadList[file]            — read all bytes from `file`
    // BinaryReadList[file, "Byte"]    — same
    // BinaryReadList[stream]          — read remaining bytes from stream
    // BinaryReadList[stream, "Byte"]  — same
    //
    // Returns a List of Integers in 0..255. Returns {} on EOF.
    #[cfg(not(target_arch = "wasm32"))]
    "BinaryReadList" if !args.is_empty() => {
      let all_args = args;
      let (args, opts) = super::split_trailing_options(all_args);
      let Some(big_endian) = byte_ordering_option(&opts) else {
        return Some(Ok(unevaluated("BinaryReadList", all_args)));
      };
      if !(1..=3).contains(&args.len()) {
        return Some(Ok(unevaluated("BinaryReadList", all_args)));
      }
      if let Some(failure) =
        check_binary_read_args("BinaryReadList", &args[0], args.get(1))
      {
        return Some(Ok(
          failure.unwrap_or_else(|| unevaluated("BinaryReadList", all_args)),
        ));
      }
      let path = match &args[0] {
        Expr::String(s) => s.clone(),
        _ => match io_stream_path(&args[0]) {
          Some(p) => p,
          None => {
            return Some(Ok(unevaluated("BinaryReadList", all_args)));
          }
        },
      };
      // One record is one object of each type of the format, in turn.
      let types: Vec<String> = match args.get(1) {
        None => vec!["Byte".to_string()],
        Some(Expr::String(s)) => vec![s.clone()],
        Some(Expr::List(items)) => items
          .iter()
          .filter_map(|t| match t {
            Expr::String(s) => Some(s.clone()),
            _ => None,
          })
          .collect(),
        Some(_) => return Some(Ok(unevaluated("BinaryReadList", all_args))),
      };
      let sizes: Vec<usize> =
        types.iter().filter_map(|t| binary_type_size(t)).collect();
      let size: usize = sizes.iter().sum();
      let Ok(bytes) = io_binary_bytes(&args[0], &path) else {
        crate::emit_message(&format!(
          "BinaryReadList::noopen: Cannot open {path}."
        ));
        return Some(Ok(fail_expr()));
      };
      // BinaryReadList[src, type, n] reads at most n objects.
      let limit = match args.get(2) {
        None => usize::MAX,
        Some(Expr::Integer(n)) if *n >= 0 => *n as usize,
        Some(Expr::Identifier(inf)) if inf == "Infinity" => usize::MAX,
        Some(_) => {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "BinaryReadList::innf: Non-negative integer or Infinity expected at position 3 in ",
            &unevaluated("BinaryReadList", all_args),
            ".",
          ));
          return Some(Ok(fail_expr()));
        }
      };
      if size == 0 {
        return Some(Ok(Expr::List(vec![].into())));
      }
      let is_list = matches!(args.get(1), Some(Expr::List(_)));
      let out: Option<Vec<Expr>> = bytes
        .chunks_exact(size)
        .take(limit)
        .map(|chunk| {
          let mut offset = 0;
          let mut values = Vec::with_capacity(types.len());
          for (ty, sz) in types.iter().zip(&sizes) {
            values.push(decode_binary(
              &chunk[offset..offset + sz],
              ty,
              big_endian,
            )?);
            offset += sz;
          }
          Some(if is_list {
            Expr::List(values.into())
          } else {
            values.pop()?
          })
        })
        .collect();
      return Some(Ok(match out {
        Some(out) => Expr::List(out.into()),
        None => unevaluated("BinaryReadList", all_args),
      }));
    }
    // OpenAppend[file] — open a file for appending, return OutputStream[name, id]
    #[cfg(not(target_arch = "wasm32"))]
    "OpenAppend" if args.len() <= 1 => {
      let filename = if args.is_empty() {
        let path = match crate::utils::create_file(None)
          .map_err(|e| InterpreterError::EvaluationError(e.to_string()))
        {
          Ok(v) => v,
          Err(e) => return Some(Err(e)),
        };
        path.to_string_lossy().into_owned()
      } else {
        match &args[0] {
          Expr::String(s) => s.clone(),
          // Only a string names a file.
          other => {
            crate::emit_message_to_stdout(
              &crate::syntax::format_message_with_expr(
                "OpenAppend::noopen: Cannot open ",
                other,
                ".",
              ),
            );
            return Some(Ok(fail_expr()));
          }
        }
      };
      // A pipe has no contents to append to, so `"!command"` opens the same
      // stream `OpenWrite` would.
      let kind = if let Some(command) = command_file_spec(&filename) {
        let Ok(state) = spawn_command_sink(command) else {
          crate::emit_message_to_stdout(&format!(
            "OpenAppend::noopen: Cannot open {filename}."
          ));
          return Some(Ok(fail_expr()));
        };
        StreamKind::CommandSink(std::rc::Rc::new(RefCell::new(state)))
      } else {
        // Open for appending (create if not exists)
        if std::fs::OpenOptions::new()
          .create(true)
          .append(true)
          .open(crate::vfs::resolve(&filename))
          .is_err()
        {
          crate::emit_message_to_stdout(&format!(
            "OpenAppend::noopen: Cannot open {filename}."
          ));
          return Some(Ok(fail_expr()));
        }
        StreamKind::File(stream_file_path(&filename))
      };
      let id = register_stream(filename.clone(), kind);
      return Some(Ok(call(
        "OutputStream",
        vec![Expr::String(filename), Expr::Integer(id as i128)],
      )));
    }
    // StringToStream["text"] — create an input stream from a string
    "StringToStream" if args.len() == 1 => {
      let text = if let Expr::String(s) = &args[0] {
        s.clone()
      } else {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "StringToStream::string: String expected at position 1 in ",
          &unevaluated(name, args),
          ".",
        ));
        return Some(Ok(fail_expr()));
      };
      let id = register_stream("String".to_string(), StreamKind::Text(text));
      // Use Symbol `String` (not the string literal "String") so the
      // formatted form matches wolframscript: `InputStream[String, id]`.
      return Some(Ok(call(
        "InputStream",
        vec![id_expr("String"), Expr::Integer(id as i128)],
      )));
    }
    // Close[stream] — close an open stream
    "Close" if args.len() == 1 => {
      // Extract stream ID from InputStream[name, id] or OutputStream[name, id]
      match &args[0] {
        Expr::FunctionCall {
          name: stream_head,
          args: stream_args,
        } if (stream_head == "InputStream"
          || stream_head == "OutputStream")
          && stream_args.len() == 2 =>
        {
          let id = match &stream_args[1] {
            Expr::Integer(n) => *n as usize,
            _ => {
              return Some(Ok(unevaluated("Close", args)));
            }
          };
          match close_stream(id) {
            // Close[FileStream] returns the file path as a String;
            // Close[StringToStream[…]] returns the symbol `String`.
            Some((_, StreamKind::Text(_))) => {
              return Some(Ok(id_expr("String")));
            }
            #[cfg(not(target_arch = "wasm32"))]
            Some((name, StreamKind::File(_))) => {
              return Some(Ok(Expr::String(name)));
            }
            // Close[OpenRead["!cmd"]] returns the `"!cmd"` spec, and stops
            // the command if it is still producing output.
            #[cfg(not(target_arch = "wasm32"))]
            Some((name, StreamKind::Command(state))) => {
              command_stream_close(&state);
              return Some(Ok(Expr::String(name)));
            }
            // Closing the write end is what tells the command its input has
            // ended, so it runs to completion here.
            #[cfg(not(target_arch = "wasm32"))]
            Some((name, StreamKind::CommandSink(state))) => {
              command_sink_close(&state);
              return Some(Ok(Expr::String(name)));
            }
            // Closing a socket's output stream leaves the socket open.
            #[cfg(not(target_arch = "wasm32"))]
            Some((name, StreamKind::Socket(_))) => {
              return Some(Ok(Expr::String(name)));
            }
            None => {
              let stream_str = expr_to_string(&args[0]);
              crate::emit_message(&format!("{stream_str} is not open."));
              return Some(Ok(unevaluated("Close", args)));
            }
          }
        }
        Expr::String(s) => {
          if let Some(id) = open_stream_named(s) {
            let stream = call(
              "InputStream",
              vec![Expr::String(s.clone()), Expr::Integer(id as i128)],
            );
            return dispatch_io_functions("Close", &[stream]);
          }
          crate::emit_message(&format!("{s} is not open."));
          return Some(Ok(unevaluated("Close", args)));
        }
        _ => {
          // Anything else is a type error — match wolframscript's message.
          let arg_str = expr_to_string(&args[0]);
          crate::emit_message_to_stdout(&format!(
            "Close::stream: {arg_str} is not a string, SocketObject, InputStream[ ] or OutputStream[ ]."
          ));
          return Some(Ok(unevaluated("Close", args)));
        }
      }
    }
    // StreamPosition[stream] — get the current position of a stream
    "StreamPosition" if args.len() == 1 => {
      let stream = &args[0];
      match stream {
        Expr::FunctionCall {
          name: stream_head,
          args: stream_args,
        } if (stream_head == "InputStream"
          || stream_head == "OutputStream")
          && stream_args.len() == 2 =>
        {
          if let Expr::Integer(id) = &stream_args[1] {
            if let Some(pos) = get_stream_position(*id as usize) {
              return Some(Ok(Expr::Integer(pos as i128)));
            }
            let stream_str = expr_to_string(stream);
            crate::emit_message(&format!(
              "StreamPosition::openx: {stream_str} is not open."
            ));
            return Some(Ok(unevaluated("StreamPosition", args)));
          }
          return Some(Ok(unevaluated("StreamPosition", args)));
        }
        Expr::String(s) => {
          crate::emit_message(&format!(
            "StreamPosition::openx: {s} is not open."
          ));
          return Some(Ok(unevaluated("StreamPosition", args)));
        }
        _ => {
          return Some(Ok(unevaluated("StreamPosition", args)));
        }
      }
    }
    // SetStreamPosition[stream, pos] — set the current position of a stream.
    // `pos` is either a non-negative integer (absolute byte offset) or
    // `Infinity` (seek to end of stream). Returns the new position.
    "SetStreamPosition" if args.len() == 2 => {
      let stream = &args[0];
      let is_infinity =
        matches!(&args[1], Expr::Identifier(s) if s == "Infinity");
      let pos_explicit = match &args[1] {
        Expr::Integer(n) => Some(*n as usize),
        _ if is_infinity => None,
        _ => {
          return Some(Ok(unevaluated("SetStreamPosition", args)));
        }
      };
      match stream {
        Expr::FunctionCall {
          name: stream_head,
          args: stream_args,
        } if (stream_head == "InputStream"
          || stream_head == "OutputStream")
          && stream_args.len() == 2 =>
        {
          if let Expr::Integer(id) = &stream_args[1] {
            let id_usize = *id as usize;
            if is_stream_open(id_usize) {
              let stream_len = get_stream_content(id_usize)
                .map_or(0, |(content, _)| content.len());
              let pos = match pos_explicit {
                Some(p) => {
                  if p > stream_len {
                    // wolframscript emits SetStreamPosition::stmrng
                    // and clamps the position to the end of stream.
                    let stream_str = expr_to_string(stream);
                    crate::emit_message(&format!(
                      "SetStreamPosition::stmrng: Cannot set the current point in {stream_str} to position {p}; the requested position exceeds the length of the stream."
                    ));
                    stream_len
                  } else {
                    p
                  }
                }
                None => stream_len, // Infinity → end of stream
              };
              set_stream_position(id_usize, pos);
              return Some(Ok(Expr::Integer(pos as i128)));
            }
            let stream_str = expr_to_string(stream);
            crate::emit_message(&format!(
              "SetStreamPosition::openx: {stream_str} is not open."
            ));
            return Some(Ok(unevaluated("SetStreamPosition", args)));
          }
          return Some(Ok(unevaluated("SetStreamPosition", args)));
        }
        _ => {
          return Some(Ok(unevaluated("SetStreamPosition", args)));
        }
      }
    }
    // ReadLine[stream] — read one line from a stream
    // ReadLine["file"] — read first line from a file
    #[cfg(not(target_arch = "wasm32"))]
    "ReadLine" if args.len() == 1 => {
      let (content, position, stream_id) = match &args[0] {
        // ReadLine["file"] — read the first line from a file directly;
        // ReadLine["!cmd"] — the first line of the command's output.
        Expr::String(path) => {
          let content = match command_file_spec(path) {
            Some(command) => run_command_capture(command),
            None => std::fs::read_to_string(crate::vfs::resolve(path)).ok(),
          };
          if let Some(content) = content {
            (content, 0usize, None)
          } else {
            crate::emit_message(&format!(
              "OpenRead::noopen: Cannot open {path}."
            ));
            return Some(Ok(fail_expr()));
          }
        }
        Expr::FunctionCall {
          name: stream_head,
          args: stream_args,
        } if stream_head == "InputStream" && stream_args.len() == 2 => {
          if let Expr::Integer(id) = &stream_args[1] {
            let id = *id as usize;
            match get_stream_line_content(id) {
              Some((content, pos)) => (content, pos, Some(id)),
              None => {
                return Some(Ok(id_expr("EndOfFile")));
              }
            }
          } else {
            return Some(Ok(unevaluated("ReadLine", args)));
          }
        }
        _ => {
          return Some(Ok(unevaluated("ReadLine", args)));
        }
      };

      let remaining = &content[position.min(content.len())..];
      let Some(record) = line_record(remaining) else {
        if let Some(id) = stream_id {
          advance_stream_position(id, content.len());
        }
        return Some(Ok(id_expr("EndOfFile")));
      };
      // The separator ending the line stays unread, as in wolframscript;
      // the next read skips it along with any blank lines.
      if let Some(id) = stream_id {
        advance_stream_position(id, position + record.end);
      }
      return Some(Ok(str_expr(&remaining[record.start..record.end])));
    }
    // Skip[stream, type] / Skip[stream, type, n] — read and discard `n`
    // (default 1) values of the given type, advancing the stream position.
    // What is no stream is named first.
    "Skip"
      if (1..=3).contains(&args.len())
        && !matches!(&args[0], Expr::String(_))
        && !matches!(&args[0], Expr::FunctionCall { name, args }
          if matches!(name.as_str(), "InputStream" | "OutputStream" | "SocketObject")
            && !args.is_empty()) =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Skip::stream: ",
        &args[0],
        " is not a string, SocketObject, InputStream[ ] or OutputStream[ ].",
      ));
      return Some(Ok(unevaluated("Skip", args)));
    }
    "Skip" if args.len() == 2 || args.len() == 3 => {
      let stream = &args[0];
      let stream_id = match stream {
        Expr::FunctionCall {
          name: stream_head,
          args: stream_args,
        } if (stream_head == "InputStream"
          || stream_head == "OutputStream")
          && stream_args.len() == 2 =>
        {
          if let Expr::Integer(id) = &stream_args[1] {
            Some(*id as usize)
          } else {
            None
          }
        }
        _ => None,
      };

      let count = if args.len() == 3 {
        match &args[2] {
          Expr::Integer(n) if *n >= 0 => *n as usize,
          _ => {
            return Some(Ok(unevaluated("Skip", args)));
          }
        }
      } else {
        1
      };

      if let Some(id) = stream_id
        && let Some((content, mut position)) = get_stream_content(id)
      {
        let mut hit_eof = false;
        for _ in 0..count {
          let remaining = &content[position.min(content.len())..];
          let (val, advance) = read_single_type(remaining, &args[1]);
          if matches!(&val, Expr::Identifier(s) if s == "EndOfFile") {
            hit_eof = true;
            position = content.len();
            break;
          }
          if advance == 0 {
            hit_eof = true;
            break;
          }
          position += advance;
        }
        advance_stream_position(id, position);
        return Some(Ok(Expr::Identifier(
          if hit_eof { "EndOfFile" } else { "Null" }.to_string(),
        )));
      }

      return Some(Ok(unevaluated("Skip", args)));
    }
    // Read[stream] or Read[stream, type] — read from a stream
    "Read" if !args.is_empty() => {
      let all_args = args;
      let (args, opts) = super::split_trailing_options(all_args);
      if args.is_empty() || args.len() > 2 {
        return Some(Ok(unevaluated("Read", all_args)));
      }
      let Some(read_opts) =
        crate::functions::string_ast::TextReadOptions::parse(&opts, false)
      else {
        return Some(Ok(unevaluated("Read", all_args)));
      };
      let stream = &args[0];
      let is_stream = matches!(stream, Expr::FunctionCall { name, args }
        if (name == "InputStream" || name == "OutputStream")
          && args.len() == 2);
      if !is_stream && !matches!(stream, Expr::String(_)) {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "Read::stream: ",
          stream,
          " is not a string, SocketObject, InputStream[ ] or OutputStream[ ].",
        ));
        return Some(Ok(unevaluated("Read", all_args)));
      }
      if let Some(format) = args.get(1)
        && crate::functions::string_ast::report_read_format("Read", format)
      {
        return Some(Ok(unevaluated("Read", all_args)));
      }
      let stream_id = match stream {
        Expr::FunctionCall {
          name: stream_head,
          args: stream_args,
        } if (stream_head == "InputStream"
          || stream_head == "OutputStream")
          && stream_args.len() == 2 =>
        {
          if let Expr::Integer(id) = &stream_args[1] {
            Some(*id as usize)
          } else {
            None
          }
        }
        #[cfg(not(target_arch = "wasm32"))]
        Expr::String(path) => {
          if let Some(id) = implicit_input_stream(path) {
            Some(id)
          } else {
            crate::emit_message(&format!("Read::noopen: Cannot open {path}."));
            return Some(Ok(fail_expr()));
          }
        }
        _ => None,
      };

      if let Some(id) = stream_id
        && let Some((content, position)) = get_stream_content(id)
      {
        let remaining = &content[position.min(content.len())..];

        // Determine the read type
        let read_type = &match args.get(1) {
          Some(format) => {
            crate::functions::string_ast::normalize_read_format(format)
          }
          None => id_expr("Expression"),
        };

        take_read_failure();
        let (result, advance) = read_item(remaining, read_type, &read_opts);
        if let Some(failure) = take_read_failure() {
          emit_read_failure("Read", &failure, &stream_description(id));
        }
        advance_stream_position(id, position + advance);
        return Some(Ok(result));
      }

      return Some(Ok(unevaluated("Read", all_args)));
    }
    // Write[stream, expr1, expr2, ...] — write expressions to a stream in OutputForm
    #[cfg(not(target_arch = "wasm32"))]
    "Write" if args.len() >= 2 => {
      let Some(targets) = io_write_targets(&args[0]) else {
        return Some(Ok(unevaluated("Write", args)));
      };
      if let Some(failure) = socket_write_refusal(&targets, "Write") {
        return Some(Ok(failure));
      }
      let mut content = String::new();
      for arg in &args[1..] {
        content.push_str(&expr_to_string(arg));
      }
      if let Err(e) =
        write_targets_parts(&targets, &[content.as_bytes(), b"\n"], "Write")
      {
        return Some(Err(e));
      }
      return Some(Ok(null_expr()));
    }
    // WriteString[stream, "text1", "text2", ...] — write strings to a stream
    #[cfg(not(target_arch = "wasm32"))]
    "WriteString" if args.len() >= 2 => {
      return Some(write_string_to_channel(args, "", "WriteString"));
    }
    // WriteLine[stream, "text"] — write a string plus a newline to a stream
    #[cfg(not(target_arch = "wasm32"))]
    "WriteLine" if args.len() == 2 => {
      return Some(write_string_to_channel(args, "\n", "WriteLine"));
    }
    // Save["file", symbols] — append the definitions of the symbols, and of
    // what they refer to, to the file.
    #[cfg(not(target_arch = "wasm32"))]
    "Save" if args.len() == 2 => {
      return Some(save_definitions(args));
    }
    #[cfg(not(target_arch = "wasm32"))]
    "DumpSave" if matches!(args.len(), 1..=3) => {
      return Some(dump_save(args));
    }
    // FileNames[] — list all files in current directory
    // FileNames["pattern"] — list files matching pattern
    // FileNames[{p1, p2}] / FileNames[p1 | p2] — any of several patterns
    // FileNames["pattern", "dir"] — list files in dir matching pattern
    // FileNames["pattern", "dir", n] — descend n directory levels
    // FileNames["pattern", "dir", {n}] — only the n-th level
    // FileNames["pattern", "dir", Infinity] — recursive search
    #[cfg(not(target_arch = "wasm32"))]
    "FileNames" if args.len() <= 3 => {
      let patterns = if args.is_empty() {
        vec![str_expr("*")]
      } else {
        let mut collected = Vec::new();
        flatten_file_patterns(&args[0], &mut collected);
        collected
      };

      // Third argument: which directory levels to include. `1` (the
      // default) searches only the given directories, `2` also their
      // immediate subdirectories, and `Infinity` descends without limit.
      // A list restricts the search to a range of levels instead.
      let levels = if args.len() >= 3 {
        match file_names_levels(&args[2]) {
          Some(range) => range,
          None => return Some(Ok(unevaluated("FileNames", args))),
        }
      } else {
        FileNameLevels { min: 1, max: 1 }
      };

      // With no directory named at all the matches are reported by their
      // bare relative names; a directory spelled out — even `"."` — prefixes
      // every match, so `FileNames["*.toml", "."]` is `{"./Cargo.toml"}`
      // where `FileNames["*.toml"]` is `{"Cargo.toml"}`.
      let dir = if args.len() >= 2 {
        match &args[1] {
          Expr::String(s) => s.clone(),
          Expr::List(dirs) => {
            // FileNames["pat", {"dir1", "dir2"}] — search multiple dirs
            let mut all_files = Vec::new();
            for d in dirs {
              if let Expr::String(dir_str) = d {
                let mut files = collect_file_names(&patterns, dir_str, levels);
                all_files.append(&mut files);
              }
            }
            all_files.sort();
            return Some(Ok(Expr::List(
              all_files.into_iter().map(Expr::String).collect(),
            )));
          }
          _ => String::new(),
        }
      } else {
        String::new()
      };

      let mut files = collect_file_names(&patterns, &dir, levels);
      files.sort();
      return Some(Ok(Expr::List(
        files.into_iter().map(Expr::String).collect(),
      )));
    }
    // SetDirectory[] — with no arguments, set to $HomeDirectory.
    #[cfg(not(target_arch = "wasm32"))]
    "SetDirectory" if args.is_empty() => {
      let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_default();
      if home.is_empty() {
        return Some(Err(InterpreterError::EvaluationError(
          "SetDirectory: cannot determine home directory.".into(),
        )));
      }
      match crate::utils::canonicalize(&home) {
        Ok(canonical) if canonical.is_dir() => {
          let new_dir = canonical.to_string_lossy().into_owned();
          crate::vfs::push_dir(new_dir.clone());
          return Some(Ok(Expr::String(new_dir)));
        }
        _ => {
          return Some(Err(InterpreterError::EvaluationError(
            "SetDirectory: home directory does not exist.".into(),
          )));
        }
      }
    }
    // SetDirectory["dir"] — push "dir" onto the virtual directory stack.
    // Does not mutate the process CWD; see the note in `crate::vfs`.
    #[cfg(not(target_arch = "wasm32"))]
    "SetDirectory" if args.len() == 1 => {
      let dir = match &args[0] {
        Expr::String(s) => s.clone(),
        _ => {
          return Some(Ok(unevaluated("SetDirectory", args)));
        }
      };
      // Resolve the requested path against the current virtual directory so
      // that relative paths behave like the real Wolfram SetDirectory.
      let resolved = crate::vfs::resolve(&dir);
      // Canonicalize both to validate existence and normalize the result.
      match crate::utils::canonicalize(&resolved) {
        Ok(canonical) if canonical.is_dir() => {
          let new_dir = canonical.to_string_lossy().into_owned();
          crate::vfs::push_dir(new_dir.clone());
          return Some(Ok(Expr::String(new_dir)));
        }
        Ok(_) => {
          return Some(Err(InterpreterError::EvaluationError(format!(
            "SetDirectory: {dir} is not a directory."
          ))));
        }
        Err(e) => {
          return Some(Err(InterpreterError::EvaluationError(format!(
            "SetDirectory: {e}"
          ))));
        }
      }
    }
    // ResetDirectory[] — pop the virtual directory stack and return the
    // restored directory (or the process CWD if the stack becomes empty).
    #[cfg(not(target_arch = "wasm32"))]
    "ResetDirectory" if args.is_empty() => match crate::vfs::pop_dir() {
      Some(_) => {
        return Some(Ok(Expr::String(crate::vfs::current_dir())));
      }
      None => {
        return Some(Err(InterpreterError::EvaluationError(
          "ResetDirectory: directory stack is empty.".into(),
        )));
      }
    },
    // DirectoryStack[] — return the directory stack maintained by
    // SetDirectory/ResetDirectory. Fresh sessions report `{}`.
    #[cfg(not(target_arch = "wasm32"))]
    "DirectoryStack" if args.is_empty() => {
      return Some(Ok(Expr::List(
        crate::vfs::directory_stack()
          .into_iter()
          .map(Expr::String)
          .collect(),
      )));
    }
    // FileFormat["name"] — return the format string for a file, or
    // emit `FileFormat::nffil` and `$Failed` when missing. Actual
    // format detection isn't implemented yet.
    #[cfg(not(target_arch = "wasm32"))]
    "FileFormat" if args.len() == 1 => {
      let Expr::String(name) = &args[0] else {
        return Some(Ok(unevaluated("FileFormat", args)));
      };
      if !crate::vfs::exists(name) {
        crate::emit_message(&format!(
          "FileFormat::nffil: File not found during FileFormat[{name}]."
        ));
        return Some(Ok(fail_expr()));
      }
      return Some(Ok(unevaluated("FileFormat", args)));
    }
    // FileDate["name"] / FileDate["name", "type"] — file timestamps.
    // Woxi doesn't implement the date lookup yet; for missing files it
    // still reproduces wolframscript's error path (`fdnfnd` message
    // and an unevaluated FileDate[…] result).
    #[cfg(not(target_arch = "wasm32"))]
    "FileDate" if args.len() == 1 || args.len() == 2 => {
      let Expr::String(name) = &args[0] else {
        return Some(Ok(unevaluated("FileDate", args)));
      };
      if !crate::vfs::exists(name) {
        crate::emit_message(&crate::syntax::lay_out_quoted(
          format!("FileDate::fdnfnd: Directory or file \"{name}\" not found."),
          name,
        ));
      }
      return Some(Ok(unevaluated("FileDate", args)));
    }
    // FileHash[file] / FileHash[file, type] / FileHash[file, type, format] —
    // the hash of the file's bytes, `MD5` as an Integer by default. Anything
    // that cannot be read emits `FileHash::noopen` and returns `$Failed`; a
    // type or format Hash does not know reports it the same way Hash does.
    #[cfg(not(target_arch = "wasm32"))]
    "FileHash" if (1..=3).contains(&args.len()) => {
      let name = match &args[0] {
        Expr::String(s) => s.clone(),
        // `File["…"]` names a file just as its path does.
        Expr::FunctionCall { name, args: inner }
          if name == "File"
            && inner.len() == 1
            && matches!(&inner[0], Expr::String(_)) =>
        {
          match &inner[0] {
            Expr::String(s) => s.clone(),
            _ => unreachable!(),
          }
        }
        _ => return Some(Ok(unevaluated("FileHash", args))),
      };
      let as_string = |i: usize, default: &str| match args.get(i) {
        None => Some(default.to_string()),
        Some(Expr::String(s)) => Some(s.clone()),
        Some(_) => None,
      };
      let (Some(hash_type), Some(format)) =
        (as_string(1, "MD5"), as_string(2, "Integer"))
      else {
        return Some(Ok(unevaluated("FileHash", args)));
      };
      // wolframscript reports the absolute path, so resolve relative paths
      // against the current working directory.
      let path = crate::vfs::resolve(&name);
      let Ok(data) = std::fs::read(&path) else {
        let abs = path.to_string_lossy();
        crate::emit_message(&format!("FileHash::noopen: Cannot open {abs}."));
        return Some(Ok(fail_expr()));
      };
      let Some(hex) =
        crate::functions::string_ast::hash_bytes(&data, &hash_type)
      else {
        crate::emit_message(&format!(
          "Hash::invhash: {hash_type} is not a valid Hash specification."
        ));
        return Some(Ok(fail_expr()));
      };
      return Some(Ok(
        if let Some(result) =
          crate::functions::string_ast::format_digest(&hex, &format)
        {
          result
        } else {
          crate::emit_message(&format!(
            "FileHash::uform: Invalid hash format {format}."
          ));
          unevaluated("FileHash", args)
        },
      ));
    }
    // FileSize["name"] — the size as Quantity[bytes, "Bytes"] with a Real
    // magnitude. Unlike FileByteCount, errors echo the call unevaluated:
    // ::fdnfnd for a missing path, ::fdir for a directory, ::badfile for a
    // non-string argument. A File["…"] wrapper is accepted.
    #[cfg(not(target_arch = "wasm32"))]
    // FileSize maps over a list of files.
    "FileSize" if matches!(args, [Expr::List(_)]) => {
      let Expr::List(files) = &args[0] else {
        unreachable!()
      };
      return Some(
        files
          .iter()
          .map(|f| {
            crate::evaluator::evaluate_function_call_ast(
              "FileSize",
              std::slice::from_ref(f),
            )
          })
          .collect::<Result<Vec<_>, _>>()
          .map(|sizes| Expr::List(sizes.into())),
      );
    }
    "FileSize" if args.len() == 1 => {
      let unevaluated = || Some(Ok(unevaluated("FileSize", args)));
      let name = match &args[0] {
        Expr::String(s) => s.clone(),
        Expr::FunctionCall { name, args: fargs }
          if name == "File"
            && fargs.len() == 1
            && matches!(&fargs[0], Expr::String(_)) =>
        {
          match &fargs[0] {
            Expr::String(s) => s.clone(),
            _ => unreachable!(),
          }
        }
        other => {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "FileSize::badfile: The specified argument, ",
            other,
            ", should be a valid string or File object.",
          ));
          return unevaluated();
        }
      };
      match std::fs::metadata(crate::vfs::resolve(&name)) {
        Ok(meta) if meta.is_file() => {
          return Some(Ok(call(
            "Quantity",
            vec![Expr::Real(meta.len() as f64), str_expr("Bytes")],
          )));
        }
        Ok(meta) if meta.is_dir() => {
          crate::emit_message(&format!(
            "FileSize::fdir: The specified path {name} refers to a directory; a file path was expected."
          ));
          return unevaluated();
        }
        _ => {
          crate::emit_message(&crate::syntax::lay_out_quoted(
            format!(
              "FileSize::fdnfnd: Directory or file \"{name}\" not found."
            ),
            &name,
          ));
          return unevaluated();
        }
      }
    }
    // FileByteCount["name"] — size in bytes, or emit `fdnfnd` and
    // return `$Failed` when the file is missing.
    #[cfg(not(target_arch = "wasm32"))]
    "FileByteCount" if args.len() == 1 => {
      let Expr::String(name) = &args[0] else {
        return Some(Ok(unevaluated("FileByteCount", args)));
      };
      match std::fs::metadata(crate::vfs::resolve(name)) {
        Ok(meta) if meta.is_file() => {
          return Some(Ok(Expr::Integer(meta.len() as i128)));
        }
        _ => {
          crate::emit_message(&crate::syntax::lay_out_quoted(
            format!(
              "FileByteCount::fdnfnd: Directory or file \"{name}\" not found."
            ),
            name,
          ));
          return Some(Ok(fail_expr()));
        }
      }
    }
    // AbsoluteFileName["name"] — return the absolute path if the file
    // exists, otherwise emit `AbsoluteFileName::fdnfnd` and return
    // `$Failed` (matching wolframscript).
    #[cfg(not(target_arch = "wasm32"))]
    "AbsoluteFileName" if args.len() == 1 => {
      let Expr::String(name) = &args[0] else {
        return Some(Ok(unevaluated("AbsoluteFileName", args)));
      };
      if let Ok(p) = crate::utils::canonicalize(name) {
        return Some(Ok(Expr::String(p.to_string_lossy().into_owned())));
      }
      crate::emit_message(&crate::syntax::lay_out_quoted(
        format!(
          "AbsoluteFileName::fdnfnd: Directory or file \"{name}\" not found."
        ),
        name,
      ));
      return Some(Ok(fail_expr()));
    }
    // FindFile["name"] — return the absolute path if the file exists,
    // else `$Failed`. A context string like "MyPaclet`" resolves through
    // the loaded paclet directories and `$Path`, just as `Get` does.
    // A file is named by a string.
    "FindFile"
      if args.first().is_some_and(|a| !matches!(a, Expr::String(_))) =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "FindFile::string: String expected at position 1 in ",
        &unevaluated("FindFile", args),
        ".",
      ));
      return Some(Ok(unevaluated("FindFile", args)));
    }
    #[cfg(not(target_arch = "wasm32"))]
    "FindFile" if args.len() == 1 => {
      let Expr::String(name) = &args[0] else {
        return Some(Ok(unevaluated("FindFile", args)));
      };
      if name.ends_with('`') {
        return Some(Ok(
          match crate::functions::paclet::resolve_context(name) {
            Some(path) => {
              Expr::String(crate::utils::wolfram_path_string(&path))
            }
            None => fail_expr(),
          },
        ));
      }
      // Any other context-ish name can't be resolved to a file on disk.
      // Match wolframscript's `$Failed` return.
      if name.contains('`') {
        return Some(Ok(fail_expr()));
      }
      return Some(Ok(match crate::utils::canonicalize(name) {
        Ok(p) => Expr::String(crate::utils::wolfram_path_string(&p)),
        Err(_) => fail_expr(),
      }));
    }
    // FileNameDrop["path", n] — drop n path components
    "FileNameDrop" if !args.is_empty() && args.len() <= 3 => {
      // The whole family splits and rejoins on the operating system's
      // separator, the one `FileNameSplit` and `FileNameTake` use.
      let sep = file_name_separator(args);
      let positional = positional_args(args);
      if let Some(Expr::String(path)) = positional.first() {
        let n = match positional.get(1) {
          Some(spec) => expr_to_i128(spec)?,
          // Default: drop the last component.
          None => -1,
        };
        let parts = file_name_pieces(path, sep);
        let total = parts.len() as i128;
        let kept: &[&str] = if n >= 0 {
          // Drop first n components
          let skip = (n as usize).min(parts.len());
          &parts[skip..]
        } else {
          // Drop last |n| components
          let keep = (total + n).max(0) as usize;
          &parts[..keep]
        };
        return Some(Ok(Expr::String(file_name_join(
          kept.iter().copied(),
          sep,
        ))));
      }
    }
    "FileNameTake" if !args.is_empty() && args.len() <= 3 => {
      let sep = file_name_separator(args);
      let positional = positional_args(args);
      if let Some(Expr::String(path)) = positional.first() {
        let components = file_name_pieces(path, sep);
        let total = components.len() as i128;
        // Resolve the take specification into a 0-indexed `[start, end)` range.
        let slice: Option<(usize, usize)> = match positional.get(1).copied() {
          // Default: just the last component.
          None => {
            if total == 0 {
              Some((0, 0))
            } else {
              Some(((total - 1) as usize, total as usize))
            }
          }
          Some(Expr::Integer(n)) => {
            if *n >= 0 {
              Some((0, (*n).clamp(0, total) as usize))
            } else {
              Some(((total + *n).max(0) as usize, total as usize))
            }
          }
          Some(Expr::List(range)) if range.len() == 2 => {
            if let (Expr::Integer(m), Expr::Integer(nn)) =
              (&range[0], &range[1])
            {
              let resolve =
                |idx: i128| if idx < 0 { total + idx } else { idx - 1 };
              let s = resolve(*m);
              let e = resolve(*nn);
              if s < 0 || e >= total || s > e {
                None
              } else {
                Some((s as usize, (e + 1) as usize))
              }
            } else {
              None
            }
          }
          _ => None,
        };
        if let Some((s, e)) = slice
          && s <= e
          && e <= components.len()
        {
          return Some(Ok(Expr::String(file_name_join(
            components[s..e].iter().copied(),
            sep,
          ))));
        }
      }
      return Some(Ok(unevaluated("FileNameTake", args)));
    }
    // Input[] / Input[prompt] / InputString[] / InputString[prompt] —
    // wolframscript prints the prompt to stdout (no trailing newline) and
    // then reads one line from stdin, returning `EndOfFile` once stdin is
    // exhausted. `InputString` yields the raw line; `Input` parses and
    // evaluates it as a Wolfram expression (blank line → Null, syntax error
    // → $Failed with the usual message), exactly like ToExpression.
    // Embedders that don't own stdin never get a line, so they keep the
    // non-interactive `EndOfFile` result.
    "Input" | "InputString" if args.len() <= 1 => {
      if let Some(arg) = args.first() {
        let prompt = match arg {
          Expr::String(p) => p.clone(),
          _ => expr_to_string(arg),
        };
        if !crate::is_quiet_print() {
          use std::io::Write as _;
          print!("{prompt}");
          let _ = std::io::stdout().flush();
        }
        crate::capture_stdout_raw(&prompt);
      }
      let Some(line) = crate::read_stdin_line() else {
        return Some(Ok(id_expr("EndOfFile")));
      };
      if name == "InputString" {
        return Some(Ok(Expr::String(line)));
      }
      return Some(crate::functions::string_ast::to_expression_ast_as(
        &[Expr::String(line)],
        "Syntax",
      ));
    }
    _ => {}
  }
  None
}

/// Helper for Read: read a single value of a given type from remaining stream content.
/// Returns (result_expr, bytes_consumed).
/// Where the next line of text lies in `remaining`, read the way
/// wolframscript's `ReadLine` and `Read[stream, String]` read one: leading
/// record separators (`"\r\n"`, `"\n"`, `"\r"`) are skipped — so blank
/// lines never come back as `""` — and the line runs up to the next
/// separator. `None` once only separators (or nothing) remain.
pub(crate) struct LineRecord {
  /// Byte offset where the line starts.
  pub start: usize,
  /// Byte offset just past the line, before its separator.
  pub end: usize,
  /// Byte offset just past the separator.
  pub next: usize,
}

pub(crate) fn line_record(remaining: &str) -> Option<LineRecord> {
  let bytes = remaining.as_bytes();
  let mut start = 0;
  while start < bytes.len() && matches!(bytes[start], b'\n' | b'\r') {
    start += 1;
  }
  if start == bytes.len() {
    return None;
  }
  let end = bytes[start..]
    .iter()
    .position(|b| matches!(b, b'\n' | b'\r'))
    .map_or(bytes.len(), |i| start + i);
  let next = if bytes[end..].starts_with(b"\r\n") {
    end + 2
  } else {
    (end + 1).min(bytes.len())
  };
  Some(LineRecord { start, end, next })
}

/// One `Read`: a single object of `read_type`, or one of each type of a
/// list of them (`{Word, Number}`). A list read that finds nothing at all
/// is a bare `EndOfFile`; one that runs out partway keeps what it read
/// and fills the rest with `EndOfFile`.
pub(crate) fn read_item(
  remaining: &str,
  read_type: &Expr,
  opts: &crate::functions::string_ast::TextReadOptions,
) -> (Expr, usize) {
  let Expr::List(types) = read_type else {
    return read_single_type_with(remaining, read_type, opts);
  };
  let mut results = Vec::with_capacity(types.len());
  let mut position = 0;
  for t in types {
    let rest = &remaining[position.min(remaining.len())..];
    let (value, advance) = read_single_type_with(rest, t, opts);
    position += advance;
    results.push(value);
  }
  let end_of_file =
    |e: &Expr| matches!(e, Expr::Identifier(s) if s == "EndOfFile");
  if !results.is_empty() && results.iter().all(end_of_file) {
    return (id_expr("EndOfFile"), position);
  }
  // One part that fails fails the whole item.
  if results
    .iter()
    .any(|e| matches!(e, Expr::Identifier(s) if s == "$Failed"))
  {
    return (fail_expr(), position);
  }
  (Expr::List(results.into()), position)
}

/// `ReadList` on an open input stream: `Read` repeated from the stream's
/// position until the end (or `max` items), leaving the stream there.
pub(crate) fn read_list_from_stream(
  id: usize,
  read_type: &Expr,
  opts: &crate::functions::string_ast::TextReadOptions,
  max: Option<usize>,
) -> Option<Expr> {
  let (content, position) = get_stream_content(id)?;
  let (items, end) = read_list_text(
    &content,
    position,
    read_type,
    opts,
    max,
    &stream_description(id),
  );
  advance_stream_position(id, end.min(content.len()));
  Some(items)
}

/// `Read` repeated over `text` from byte `start` until the end of the text,
/// the first failed read (which the list keeps), or `max` items. Gives the
/// list and where reading stopped. `source` names the text in a failure
/// message.
pub(crate) fn read_list_text(
  text: &str,
  start: usize,
  read_type: &Expr,
  opts: &crate::functions::string_ast::TextReadOptions,
  max: Option<usize>,
  source: &str,
) -> (Expr, usize) {
  let mut position = start;
  let mut items = Vec::new();
  while max.is_none_or(|m| items.len() < m) {
    let remaining = &text[position.min(text.len())..];
    take_read_failure();
    let (value, advance) = read_item(remaining, read_type, opts);
    position += advance;
    if matches!(&value, Expr::Identifier(s) if s == "EndOfFile") {
      break;
    }
    // The first read that fails ends the list, which keeps its $Failed.
    if let Some(failure) = take_read_failure() {
      emit_read_failure("ReadList", &failure, source);
      items.push(value);
      break;
    }
    items.push(value);
    // A read that consumed nothing would repeat forever.
    if advance == 0 {
      break;
    }
  }
  (Expr::List(items.into()), position)
}

fn read_single_type(remaining: &str, read_type: &Expr) -> (Expr, usize) {
  read_single_type_with(
    remaining,
    read_type,
    &crate::functions::string_ast::TextReadOptions::default(),
  )
}

/// Reads one object of `read_type` from the start of `remaining`, giving it
/// and the number of bytes consumed. Words and records follow the
/// separators of `opts`.
fn read_single_type_with(
  remaining: &str,
  read_type: &Expr,
  opts: &crate::functions::string_ast::TextReadOptions,
) -> (Expr, usize) {
  // `Hold[type]` reads a `type` and wraps it in Hold; an expression read
  // that way is not evaluated.
  if let Expr::FunctionCall { name, args } = read_type
    && name == "Hold"
    && args.len() == 1
  {
    if remaining.is_empty() {
      return (id_expr("EndOfFile"), 0);
    }
    let (value, advance) = match &args[0] {
      Expr::Identifier(t) if t == "Expression" => {
        read_expression(remaining, false)
      }
      inner => read_single_type_with(remaining, inner, opts),
    };
    let wrapped = match &value {
      Expr::Identifier(s) if s == "EndOfFile" || s == "$Failed" => value,
      _ => call1("Hold", value),
    };
    return (wrapped, advance);
  }
  let type_name = match read_type {
    Expr::Identifier(s) => s.as_str(),
    _ => "Expression",
  };

  if remaining.is_empty() {
    return (id_expr("EndOfFile"), 0);
  }

  match type_name {
    // With NullWords -> True the separator after a word is consumed, so
    // that two in a row read as an empty word rather than the same one.
    "Word" => match opts.words(remaining, 0).into_iter().next() {
      Some(t) => {
        let separator = if opts.null_words() {
          {
            opts
              .word_separators()
              .iter()
              .find(|w| remaining[t.end..].starts_with(w.as_str()))
              .map_or(0, String::len)
          }
        } else {
          0
        };
        (Expr::String(t.text), t.end + separator)
      }
      None => (id_expr("EndOfFile"), remaining.len()),
    },
    // Like ReadLine, a record read leaves the separator after it unread
    // and the next read skips it — unless NullRecords -> True, where it is
    // consumed so that an empty record reads as "".
    "Record" => match opts.record_spans(remaining, 0).into_iter().next() {
      Some((start, end, next)) => (
        str_expr(&remaining[start..end]),
        if opts.null_records() { next } else { end },
      ),
      None => (id_expr("EndOfFile"), remaining.len()),
    },
    "Number" => {
      // Skip leading whitespace
      let trimmed = remaining.trim_start();
      let skipped = remaining.len() - trimmed.len();
      if trimmed.is_empty() {
        return (id_expr("EndOfFile"), remaining.len());
      }
      // Try to parse a number
      let mut end = 0;
      let chars: Vec<char> = trimmed.chars().collect();
      // Optional sign
      if end < chars.len() && (chars[end] == '+' || chars[end] == '-') {
        end += 1;
      }
      // Digits before decimal
      let start_digits = end;
      while end < chars.len() && chars[end].is_ascii_digit() {
        end += 1;
      }
      let has_int_part = end > start_digits;
      // Decimal point and more digits
      let mut is_real = false;
      if end < chars.len() && chars[end] == '.' {
        is_real = true;
        end += 1;
        while end < chars.len() && chars[end].is_ascii_digit() {
          end += 1;
        }
      }
      if end == 0 || (!has_int_part && !is_real) {
        note_read_failure(ReadFailure::Number);
        return (fail_expr(), skipped);
      }
      let num_str = &trimmed[..end];
      if is_real {
        if let Ok(f) = num_str.parse::<f64>() {
          return (Expr::Real(f), skipped + end);
        }
      } else if let Ok(n) = num_str.parse::<i128>() {
        return (Expr::Integer(n), skipped + end);
      }
      note_read_failure(ReadFailure::Number);
      (fail_expr(), skipped)
    }
    // Unlike ReadLine, Read[stream, String] consumes the separator after
    // the line. Both skip blank lines.
    "String" => match line_record(remaining) {
      Some(record) => {
        (str_expr(&remaining[record.start..record.end]), record.next)
      }
      None => (id_expr("EndOfFile"), remaining.len()),
    },
    "Character" => {
      let ch = remaining.chars().next().unwrap();
      (Expr::String(ch.to_string()), ch.len_utf8())
    }
    // One raw byte, whatever text it is part of.
    "Byte" => (Expr::Integer(i128::from(remaining.as_bytes()[0])), 1),
    // "Expression", and any unrecognized type, reads a whole expression.
    _ => read_expression(remaining, true),
  }
}

/// Why the last single read failed, for the `readn` / `readt` message its
/// caller owes: the read itself does not know the function or the stream.
#[derive(Clone)]
pub(crate) enum ReadFailure {
  Number,
  /// The text that would not parse.
  Expression(String),
}

thread_local! {
  static LAST_READ_FAILURE: RefCell<Option<ReadFailure>> = const { RefCell::new(None) };
}

fn note_read_failure(failure: ReadFailure) {
  LAST_READ_FAILURE.with(|f| *f.borrow_mut() = Some(failure));
}

/// The failure the last read recorded, if any, clearing it.
pub(crate) fn take_read_failure() -> Option<ReadFailure> {
  LAST_READ_FAILURE.with(|f| f.borrow_mut().take())
}

/// Report a failed read the way wolframscript does: `Read::readn` for a
/// number, `Read::readt` naming the text for an expression. A stream made
/// by `StringToStream` is shown as that call, its text laid out the way a
/// multi-line string prints inside a message — the first line in place and
/// the rest indented to the column it started at.
pub(crate) fn emit_read_failure(
  head: &str,
  failure: &ReadFailure,
  stream: &str,
) {
  let prefix = match failure {
    ReadFailure::Number => {
      format!("{head}::readn: Invalid real number found when reading from ")
    }
    ReadFailure::Expression(text) => {
      format!("{head}::readt: Invalid input found when reading {text} from ")
    }
  };
  let message = if stream.contains('\n') {
    // `StringToStream[` opens the string; everything after its first
    // line hangs below it.
    let opener = stream.find('[').map_or(0, |i| i + 1);
    let column = prefix.chars().count() + stream[..opener].chars().count();
    let body = &stream[opener..stream.len() - 1];
    let lines: Vec<&str> = body.split('\n').collect();
    // The string is a box as wide as its widest line, and `].` follows
    // the box, so the first line is padded out to that width.
    let width = lines.iter().map(|l| l.chars().count()).max().unwrap_or(0);
    let first = lines[0];
    let padding = " ".repeat(width - first.chars().count());
    let mut out = format!("{prefix}{}{first}{padding}].", &stream[..opener]);
    for line in &lines[1..] {
      out.push('\n');
      if !line.is_empty() {
        out.push_str(&" ".repeat(column));
        out.push_str(line);
      }
    }
    out
  } else {
    format!("{prefix}{stream}.")
  };
  crate::emit_message(&message);
}

/// How a stream is named in a read message: `StringToStream["text"]` for a
/// string stream, its name otherwise.
pub(crate) fn stream_description(id: usize) -> String {
  STREAM_REGISTRY.with(|reg| {
    reg
      .borrow()
      .get(&id)
      .map_or_else(String::new, |s| match &s.kind {
        StreamKind::Text(text) => format!("StringToStream[{text}]"),
        // The other stream kinds exist only in the native build.
        #[cfg(not(target_arch = "wasm32"))]
        _ => s.name.clone(),
      })
  })
}

/// Read one expression the way wolframscript's `Read[stream, Expression]`
/// does: line breaks (`\n`, `\r`) before it are skipped, and it runs to
/// the next line break outside brackets and strings. A line of nothing
/// but blanks or comments reads as `Null`; one that does not parse is
/// `$Failed`.
/// Reads one expression; `evaluate` false leaves it as parsed (for
/// `Hold[Expression]`).
fn read_expression(remaining: &str, evaluate: bool) -> (Expr, usize) {
  let bytes = remaining.as_bytes();
  let start = bytes
    .iter()
    .position(|b| !matches!(b, b'\n' | b'\r'))
    .unwrap_or(bytes.len());
  if start == bytes.len() {
    return (id_expr("EndOfFile"), remaining.len());
  }
  // Strings, comments and bracketed groups may span lines, so quote and
  // bracket depth are tracked instead of cutting at the first line break.
  let mut i = start;
  let mut depth: i32 = 0;
  let mut in_string = false;
  while i < bytes.len() {
    let c = bytes[i];
    if in_string {
      if c == b'\\' && i + 1 < bytes.len() {
        i += 2;
        continue;
      }
      if c == b'"' {
        in_string = false;
      }
      i += 1;
      continue;
    }
    match c {
      b'"' => in_string = true,
      b'(' | b'[' | b'{' => depth += 1,
      b')' | b']' | b'}' => depth -= 1,
      b'\n' | b'\r' if depth <= 0 => break,
      _ => {}
    }
    i += 1;
  }
  let line = &remaining[start..i];
  let advance = (i + 1).min(remaining.len());
  if strip_comments(line).trim().is_empty() {
    return (null_expr(), advance);
  }
  // Parse and evaluate the expression itself. Going through `interpret`'s
  // *printed* form and re-reading that loses the head of anything whose
  // output form is not its input form — a quoted `"x"` came back as the
  // symbol `x`, since a string prints bare.
  if let Ok(parsed) = crate::syntax::string_to_expr(line) {
    if !evaluate {
      return (parsed, advance);
    }
    match crate::evaluator::evaluate_expr_to_expr(&parsed) {
      Ok(expr) => (expr, advance),
      Err(_) => (fail_expr(), advance),
    }
  } else {
    note_read_failure(ReadFailure::Expression(line.to_string()));
    (fail_expr(), advance)
  }
}

/// `text` without its `(* … *)` comments (which nest).
fn strip_comments(text: &str) -> String {
  let mut out = String::with_capacity(text.len());
  let mut depth = 0;
  let mut chars = text.chars().peekable();
  while let Some(c) = chars.next() {
    if c == '(' && chars.peek() == Some(&'*') {
      chars.next();
      depth += 1;
    } else if depth > 0 && c == '*' && chars.peek() == Some(&')') {
      chars.next();
      depth -= 1;
    } else if depth == 0 {
      out.push(c);
    }
  }
  out
}

/// What `ExportString` hands back for a text format: the UTF-8 encoding
/// of the text as a string of bytes, one character per byte — `"é"` comes
/// back as `"Ã©"`, the way wolframscript returns it.
fn byte_string(text: &str) -> Expr {
  Expr::String(text.bytes().map(char::from).collect())
}

/// Split an `OpenWrite[…]` / `OpenRead[…]` arg list into the optional
/// filename argument and the remaining option-Rule arguments. Used so the
/// `BinaryFormat -> True` option can be passed through alongside (or
/// instead of) a filename.
#[cfg(not(target_arch = "wasm32"))]
fn io_split_filename_and_options(args: &[Expr]) -> (Option<&Expr>, Vec<&Expr>) {
  let mut filename = None;
  let mut opts = Vec::new();
  for a in args {
    if matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }) {
      opts.push(a);
    } else if filename.is_none() {
      filename = Some(a);
    } else {
      opts.push(a);
    }
  }
  (filename, opts)
}

/// Extract the file path backing an `InputStream[name, id]` /
/// `OutputStream[name, id]` expression. Used by `BinaryWrite` /
/// `BinaryRead` to find the underlying file.
#[cfg(not(target_arch = "wasm32"))]
fn io_stream_path(expr: &Expr) -> Option<String> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "InputStream" && name != "OutputStream" {
    return None;
  }
  if args.is_empty() {
    return None;
  }
  match &args[0] {
    Expr::String(s) => Some(s.clone()),
    _ => None,
  }
}

/// Render a single delimited-table cell. Numeric/symbolic atoms are emitted
/// bare. When `quote_strings` is set (CSV/TSV) strings are wrapped in `"…"`
/// with embedded `"` doubled, matching wolframscript; the `"Table"` format
/// passes `false`, emitting strings verbatim.
fn csv_cell(expr: &Expr, quote_strings: bool) -> String {
  let quoted = |text: String| -> String {
    if quote_strings {
      format!("\"{}\"", text.replace('"', "\"\""))
    } else {
      text
    }
  };
  match expr {
    Expr::String(s) => quoted(s.clone()),
    // Machine numbers are written bare; a bigger integer is quoted, like
    // every other non-machine value.
    Expr::Integer(n) if i64::try_from(*n).is_ok() => n.to_string(),
    Expr::Real(_) => expr_to_string(expr),
    // The booleans are lower-cased and left unquoted.
    Expr::Identifier(name) if name == "True" || name == "False" => {
      name.to_lowercase()
    }
    // A list is written out; any other compound expression has no CSV
    // representation and becomes the placeholder `-Head-`.
    Expr::List(_) => quoted(expr_to_string(expr)),
    Expr::FunctionCall { .. }
    | Expr::BinaryOp { .. }
    | Expr::UnaryOp { .. }
    | Expr::Association(_)
    | Expr::Comparison { .. }
      if !matches!(expr, Expr::FunctionCall { name, .. } if name == "Rational") =>
    {
      let head =
        crate::functions::predicate_ast::head_ast(std::slice::from_ref(expr))
          .map_or_else(|_| "Expression".to_string(), |h| expr_to_string(&h));
      quoted(format!("-{head}-"))
    }
    // Symbols, rationals and the other atoms keep their text, quoted.
    _ => quoted(expr_to_string(expr)),
  }
}

/// Serialize an expression to Wolfram's pretty-printed JSON (tab-indented,
/// `"key":value` with no space after the colon, `true`/`false`/`null`, empty
/// containers inline as `[]` / `{}`). `indent` is the tab depth of the value's
/// opening bracket. Returns `None` for any value JSON cannot represent, so the
/// caller leaves `ExportString` unevaluated.
fn export_string_json(
  expr: &Expr,
  indent: usize,
  compact: bool,
) -> Option<String> {
  // Format a Real as JSON: a finite decimal with at least one fractional
  // digit (3.0 -> "3.0", not Wolfram's bare "3.").
  fn real_json(f: f64) -> Option<String> {
    if !f.is_finite() {
      return None;
    }
    let s = format!("{f}");
    Some(if s.contains('.') || s.contains('e') || s.contains('E') {
      s
    } else {
      format!("{s}.0")
    })
  }
  fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
      match c {
        '"' => out.push_str("\\\""),
        '\\' => out.push_str("\\\\"),
        '\n' => out.push_str("\\n"),
        '\t' => out.push_str("\\t"),
        '\r' => out.push_str("\\r"),
        '\u{8}' => out.push_str("\\b"),
        '\u{c}' => out.push_str("\\f"),
        // Every other control character, and DEL, as a \u escape.
        '\u{0}'..='\u{1f}' | '\u{7f}' => {
          out.push_str(&format!("\\u{:04x}", c as u32));
        }
        _ => out.push(c),
      }
    }
    out
  }
  match expr {
    Expr::Integer(n) => Some(n.to_string()),
    Expr::BigInteger(n) => Some(n.to_string()),
    Expr::Real(f) => real_json(*f),
    // JSON has no rationals, so they go out as their machine value.
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(n), Expr::Integer(d)) if *d != 0 => {
          real_json(*n as f64 / *d as f64)
        }
        _ => None,
      }
    }
    Expr::String(s) => Some(format!("\"{}\"", escape(s))),
    Expr::Identifier(s) if s == "True" => Some("true".to_string()),
    Expr::Identifier(s) if s == "False" => Some("false".to_string()),
    Expr::Identifier(s) if s == "Null" || s == "None" => {
      Some("null".to_string())
    }
    Expr::List(items) => {
      if items.is_empty() {
        return Some("[]".to_string());
      }
      let mut parts = Vec::with_capacity(items.len());
      for it in items {
        parts.push(export_string_json(it, indent + 1, compact)?);
      }
      if compact {
        return Some(format!("[{}]", parts.join(",")));
      }
      let inner = "\t".repeat(indent + 1);
      let body: Vec<String> =
        parts.iter().map(|p| format!("{inner}{p}")).collect();
      Some(format!("[\n{}\n{}]", body.join(",\n"), "\t".repeat(indent)))
    }
    Expr::Association(pairs) => {
      if pairs.is_empty() {
        return Some("{}".to_string());
      }
      let mut parts = Vec::with_capacity(pairs.len());
      for (k, v) in pairs {
        // Only string keys exist in JSON; anything else fails the export
        // rather than being stringified into a key that was never there.
        let Expr::String(key) = k else {
          crate::emit_message(
            "Export::jsonassockeynstr: Association contains a non-string key.",
          );
          return None;
        };
        let key = key.clone();
        parts.push(format!(
          "\"{}\":{}",
          escape(&key),
          export_string_json(v, indent + 1, compact)?
        ));
      }
      if compact {
        return Some(format!("{{{}}}", parts.join(",")));
      }
      let inner = "\t".repeat(indent + 1);
      let body: Vec<String> =
        parts.iter().map(|p| format!("{inner}{p}")).collect();
      Some(format!(
        "{{\n{}\n{}}}",
        body.join(",\n"),
        "\t".repeat(indent)
      ))
    }
    other => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Export::jsonstrictencoding: Expression ",
        other,
        " cannot be exported as JSON.",
      ));
      None
    }
  }
}

/// Serialize an expression to CSV (or TSV when `sep` is `\t`).
/// A list-of-lists is rendered one row per inner list; a flat list is
/// rendered one element per row. Other expressions become a single row.
/// Each row is terminated with a newline (Wolfram's `ExportString` always
/// emits a trailing newline after the last record).
/// Assemble the `URLParse` parts of an association back into a URL.
///
/// A `Domain` (or an absolute `Path` under a scheme, as in `file:///tmp/f`)
/// introduces the `//` authority marker; without one the scheme is followed
/// directly by the path, as in `mailto:a@b.c`. A `Path` given as a list is
/// joined with `/`, so a leading `""` is what makes it absolute.
fn url_build_from_parts(entries: &[(Expr, Expr)]) -> String {
  let lookup = |key: &str| -> Option<&Expr> {
    entries
      .iter()
      .find(|(k, _)| matches!(k, Expr::String(s) if s == key))
      .map(|(_, v)| v)
      .filter(|v| !matches!(v, Expr::Identifier(s) if s == "None"))
  };
  let text = |e: &Expr| match e {
    Expr::String(s) => s.clone(),
    other => expr_to_string(other),
  };

  let scheme = lookup("Scheme").map(text);
  let user = lookup("User").map(text);
  let domain = lookup("Domain").map(text);
  let port = lookup("Port").map(text);
  let path = lookup("Path").map(|p| match p {
    Expr::List(segments) => {
      segments.iter().map(text).collect::<Vec<_>>().join("/")
    }
    other => text(other),
  });
  let fragment = lookup("Fragment").map(text);
  let query = lookup("Query").map(|q| match q {
    Expr::String(s) => s.clone(),
    other => crate::functions::string_ast::encode_query_pairs(
      &crate::functions::string_ast::query_pairs(other).unwrap_or_default(),
      crate::functions::string_ast::ByteCharset::Utf8,
    ),
  });

  let mut url = String::new();
  if let Some(scheme) = &scheme {
    url.push_str(scheme);
    url.push(':');
  }
  let absolute_path = path.as_deref().is_some_and(|p| p.starts_with('/'));
  if domain.is_some() || (scheme.is_some() && absolute_path) {
    url.push_str("//");
    if let Some(user) = &user {
      url.push_str(user);
      url.push('@');
    }
    if let Some(domain) = &domain {
      url.push_str(domain);
    }
    if let Some(port) = &port {
      url.push(':');
      url.push_str(port);
    }
  }
  let has_authority = domain.is_some() || (scheme.is_some() && absolute_path);
  if let Some(path) = &path {
    // A relative path after an authority is joined on with a `/`.
    if has_authority && !path.is_empty() && !path.starts_with('/') {
      url.push('/');
    }
    url.push_str(path);
  }
  if let Some(query) = query.filter(|q| !q.is_empty()) {
    url.push('?');
    url.push_str(&query);
  }
  if let Some(fragment) = &fragment {
    url.push('#');
    url.push_str(fragment);
  }
  url
}

/// The `ByteOrdering` option of the binary I/O functions: `true` for big
/// endian (`+1`), `false` for little endian (`-1`, `$ByteOrdering` here).
/// `None` when an option is unknown or the setting invalid.
#[cfg(not(target_arch = "wasm32"))]
fn byte_ordering_option(opts: &[(String, Expr)]) -> Option<bool> {
  let mut big_endian = false;
  for (name, value) in opts {
    match (name.as_str(), value) {
      ("ByteOrdering", Expr::Integer(1)) => big_endian = true,
      ("ByteOrdering", Expr::Integer(-1)) => big_endian = false,
      _ => return None,
    }
  }
  Some(big_endian)
}

/// The number of bytes of an object of a binary type.
#[cfg(not(target_arch = "wasm32"))]
/// The argument checks `BinaryRead` and `BinaryReadList` share, in
/// wolframscript's order: the source must be a file name or a stream
/// (`::stream`, the call unevaluated: `Some(None)`), and the format a binary
/// type or a list of them (`::format`, `$Failed`: `Some(Some($Failed))`).
#[cfg(not(target_arch = "wasm32"))]
fn check_binary_read_args(
  caller: &str,
  source: &Expr,
  format: Option<&Expr>,
) -> Option<Option<Expr>> {
  let is_stream = matches!(source, Expr::FunctionCall { name, args }
    if (name == "InputStream" || name == "OutputStream") && args.len() == 2);
  if !is_stream && !matches!(source, Expr::String(_)) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{caller}::stream: "),
      source,
      " is not a string, SocketObject, InputStream[ ] or OutputStream[ ].",
    ));
    return Some(None);
  }
  let known =
    |t: &Expr| matches!(t, Expr::String(s) if binary_type_size(s).is_some());
  let bad = match format {
    None => None,
    Some(Expr::List(items)) => items.iter().find(|t| !known(t)),
    Some(t) if known(t) => None,
    Some(t) => Some(t),
  };
  if let Some(bad) = bad {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{caller}::format: "),
      bad,
      " is not a recognized binary format.",
    ));
    return Some(Some(fail_expr()));
  }
  None
}

fn binary_type_size(ty: &str) -> Option<usize> {
  Some(match ty {
    "Byte" | "Character8" | "Integer8" | "UnsignedInteger8" => 1,
    "Integer16" | "UnsignedInteger16" => 2,
    "Integer24" | "UnsignedInteger24" => 3,
    "Integer32" | "UnsignedInteger32" | "Real32" => 4,
    "Integer64" | "UnsignedInteger64" | "Real64" => 8,
    "Integer128" | "UnsignedInteger128" => 16,
    _ => return None,
  })
}

/// The object of binary type `ty` that `bytes` (exactly its size) encode.
#[cfg(not(target_arch = "wasm32"))]
fn decode_binary(bytes: &[u8], ty: &str, big_endian: bool) -> Option<Expr> {
  let mut ordered = bytes.to_vec();
  if !big_endian {
    ordered.reverse();
  }
  // Most significant byte first from here on.
  let mut buf = [0u8; 16];
  buf[16 - ordered.len()..].copy_from_slice(&ordered);
  let unsigned = u128::from_be_bytes(buf);
  let bits = 8 * ordered.len() as u32;
  Some(match ty {
    "Character8" => Expr::String((bytes[0] as char).to_string()),
    "Real32" => Expr::Real(f32::from_bits(unsigned as u32) as f64),
    "Real64" => Expr::Real(f64::from_bits(unsigned as u64)),
    "Byte" | "UnsignedInteger8" | "UnsignedInteger16" | "UnsignedInteger24"
    | "UnsignedInteger32" | "UnsignedInteger64" => {
      Expr::Integer(unsigned as i128)
    }
    "UnsignedInteger128" => {
      return Some(match i128::try_from(unsigned) {
        Ok(n) => Expr::Integer(n),
        Err(_) => Expr::BigInteger(unsigned.into()),
      });
    }
    // Sign-extend the two's complement value.
    _ => Expr::Integer(((unsigned << (128 - bits)) as i128) >> (128 - bits)),
  })
}

/// The bytes of `value` written as binary type `ty`, or `None` when the
/// value does not fit the type.
#[cfg(not(target_arch = "wasm32"))]
fn encode_binary(value: &Expr, ty: &str, big_endian: bool) -> Option<Vec<u8>> {
  let size = binary_type_size(ty)?;
  let mut bytes: Vec<u8> = match (value, ty) {
    (Expr::String(s), "Byte" | "Character8") => {
      return Some(s.as_bytes().to_vec());
    }
    (_, "Real32") => (crate::functions::math_ast::try_eval_to_f64(value)?
      as f32)
      .to_be_bytes()
      .to_vec(),
    (_, "Real64") => crate::functions::math_ast::try_eval_to_f64(value)?
      .to_be_bytes()
      .to_vec(),
    (Expr::Integer(n), _) => n.to_be_bytes()[16 - size..].to_vec(),
    _ => return None,
  };
  if !big_endian {
    bytes.reverse();
  }
  Some(bytes)
}

/// How `Find` and `FindList` match the text they search for against a
/// record.
#[cfg(not(target_arch = "wasm32"))]
struct RecordSearch {
  /// `AnchoredSearch -> True`: the text must start the record.
  anchored: bool,
  /// `WordSearch -> True`: the text must be a whole word.
  word_search: bool,
  /// `IgnoreCase -> True`.
  ignore_case: bool,
  /// `RecordSeparators` and `WordSeparators`.
  read: crate::functions::string_ast::TextReadOptions,
}

#[cfg(not(target_arch = "wasm32"))]
impl RecordSearch {
  /// The search options; `None` when one is unknown or invalid.
  fn parse(opts: &[(String, Expr)]) -> Option<Self> {
    let flag = |v: &Expr| match v {
      Expr::Identifier(b) if b == "True" => Some(true),
      Expr::Identifier(b) if b == "False" => Some(false),
      _ => None,
    };
    let (mut anchored, mut word_search, mut ignore_case) =
      (false, false, false);
    let mut separators = Vec::new();
    for (name, value) in opts {
      match name.as_str() {
        "AnchoredSearch" => anchored = flag(value)?,
        "WordSearch" => word_search = flag(value)?,
        "IgnoreCase" => ignore_case = flag(value)?,
        "RecordSeparators" | "WordSeparators" => {
          separators.push((name.clone(), value.clone()));
        }
        _ => return None,
      }
    }
    let mut read =
      crate::functions::string_ast::TextReadOptions::parse(&separators, false)?;
    // Every record counts, empty ones included, when the records are
    // searched.
    read.keep_null_records();
    Some(RecordSearch {
      anchored,
      word_search,
      ignore_case,
      read,
    })
  }

  /// Whether `record` contains one of `terms` as the options require.
  fn matches(&self, record: &str, terms: &[String]) -> bool {
    let fold = |s: &str| {
      if self.ignore_case {
        s.to_lowercase()
      } else {
        s.to_string()
      }
    };
    let record = fold(record);
    let is_separator_at = |i: usize, before: bool| {
      let text = if before { &record[..i] } else { &record[i..] };
      self.read.word_separators().iter().any(|sep| {
        if before {
          text.ends_with(sep.as_str())
        } else {
          text.starts_with(sep.as_str())
        }
      })
    };
    terms.iter().any(|term| {
      let term = fold(term);
      if term.is_empty() {
        return true;
      }
      record.match_indices(term.as_str()).any(|(i, _)| {
        let end = i + term.len();
        (!self.anchored || i == 0)
          && (!self.word_search
            || ((i == 0 || is_separator_at(i, true))
              && (end == record.len() || is_separator_at(end, false))))
      })
    })
  }
}

/// `url` with the query `pairs` added after the parameters it already has.
/// A URL with an authority but no path gets the root path `/`.
fn url_with_query(
  url: &str,
  pairs: Vec<crate::functions::string_ast::QueryPair>,
  sort_queries: bool,
  remove_empty: bool,
  charset: crate::functions::string_ast::ByteCharset,
) -> String {
  use crate::functions::string_ast as sa;
  let (url, fragment) = match url.split_once('#') {
    Some((u, f)) => (u, Some(f)),
    None => (url, None),
  };
  let (base, existing) = match url.split_once('?') {
    Some((b, q)) => (b, q),
    None => (url, ""),
  };
  let mut all: Vec<sa::QueryPair> = sa::decode_query_pairs(existing)
    .into_iter()
    .map(|(k, v)| (k, Some(v)))
    .collect();
  all.extend(pairs);
  sa::arrange_query_pairs(&mut all, sort_queries, remove_empty);
  let mut out = base.to_string();
  // An empty path stays empty: `URLBuild["https://x.com", {"q" -> 1}]` is
  // "https://x.com?q=1", not "https://x.com/?q=1".
  if !all.is_empty() {
    out.push('?');
    out.push_str(&sa::encode_query_pairs(&all, charset));
  }
  if let Some(f) = fragment {
    out.push('#');
    out.push_str(f);
  }
  out
}

/// How a CSV cell is typed when Wolfram decides how to write a column.
#[derive(Clone, Copy, PartialEq)]
enum CsvKind {
  Int,
  Real,
  Bool,
  Other,
}

fn csv_kind(e: &Expr) -> CsvKind {
  match e {
    Expr::Integer(n) if i64::try_from(*n).is_ok() => CsvKind::Int,
    Expr::Real(_) => CsvKind::Real,
    Expr::Identifier(n) if n == "True" || n == "False" => CsvKind::Bool,
    _ => CsvKind::Other,
  }
}

/// A complex number in a CSV table: `"2 + 1i"`, `"0 - 1i"`, `"1.5 + 2.i"`.
fn csv_complex_text(e: &Expr) -> Option<String> {
  let head =
    crate::functions::predicate_ast::head_ast(std::slice::from_ref(e)).ok()?;
  if !matches!(&head, Expr::Identifier(h) if h == "Complex") {
    return None;
  }
  let part = |f: &str| {
    crate::evaluator::evaluate_expr_to_expr(&crate::helpers::call1(
      f,
      e.clone(),
    ))
    .ok()
  };
  let (re, im) = (part("Re")?, part("Im")?);
  let negative = crate::functions::math_ast::try_eval_to_f64(&im)? < 0.0;
  let im_abs = if negative {
    crate::evaluator::evaluate_expr_to_expr(&crate::helpers::call1("Minus", im))
      .ok()?
  } else {
    im
  };
  Some(format!(
    "{} {} {}i",
    expr_to_string(&re),
    if negative { '-' } else { '+' },
    expr_to_string(&im_abs)
  ))
}

fn csv_quote(text: &str) -> String {
  format!("\"{}\"", text.replace('"', "\"\""))
}

/// The CSV/TSV rows of a rectangular table the way Wolfram writes them: a
/// column whose cells are all machine integers, all machine reals or all
/// booleans is written bare (booleans lower-cased); a column mixing kinds has
/// every cell quoted as text (`"3"`, `"4."`, `"True"`). A first row of
/// strings over rows holding none is a header, left out of the typing.
/// Rows of unequal length are written cell by cell instead, numbers bare and
/// everything else quoted.
fn csv_table_rows(rows: &[Expr], sep: char) -> Option<Vec<String>> {
  let cells: Vec<&[Expr]> = rows
    .iter()
    .map(|r| match r {
      Expr::List(items) => Some(items.as_slice()),
      _ => None,
    })
    .collect::<Option<_>>()?;
  let sep = sep.to_string();
  let width = cells.first().map_or(0, |r| r.len());
  if cells.iter().any(|r| r.len() != width) {
    let cell = |e: &Expr| match e {
      Expr::Integer(n) => n.to_string(),
      Expr::Real(_) => expr_to_string(e),
      Expr::Identifier(n) if n == "True" || n == "False" => csv_quote(n),
      _ => csv_cell(e, true),
    };
    return Some(
      cells
        .iter()
        .map(|r| r.iter().map(cell).collect::<Vec<_>>().join(&sep))
        .collect(),
    );
  }
  let is_string = |e: &Expr| matches!(e, Expr::String(_));
  let header = cells.len() >= 2
    && cells[0].iter().all(is_string)
    && !cells[1..].iter().any(|r| r.iter().any(is_string));
  let data = if header { &cells[1..] } else { &cells[..] };
  let mixed: Vec<bool> = (0..width)
    .map(|j| {
      let kinds: Vec<CsvKind> = data.iter().map(|r| csv_kind(&r[j])).collect();
      kinds.iter().any(|k| *k != kinds[0])
    })
    .collect();
  Some(
    cells
      .iter()
      .enumerate()
      .map(|(i, r)| {
        r.iter()
          .enumerate()
          .map(|(j, e)| {
            let in_data = !(header && i == 0);
            if in_data && mixed[j] && csv_kind(e) != CsvKind::Other {
              csv_quote(&expr_to_string(e))
            } else if let Some(text) = csv_complex_text(e) {
              csv_quote(&text)
            } else {
              csv_cell(e, true)
            }
          })
          .collect::<Vec<_>>()
          .join(&sep)
      })
      .collect(),
  )
}

fn export_string_csv(
  expr: &Expr,
  sep: char,
  quote_strings: bool,
  trailing_newline: bool,
) -> String {
  if quote_strings
    && let Expr::List(items) = expr
    && !items.is_empty()
    && items.iter().all(|e| matches!(e, Expr::List(_)))
    && let Some(rows) = csv_table_rows(items, sep)
  {
    let mut out = rows.join("\n");
    if trailing_newline {
      out.push('\n');
    }
    return out;
  }
  let cell = |e: &Expr| csv_cell(e, quote_strings);
  let row_strs = |row: &Expr| -> String {
    if let Expr::List(items) = row {
      items
        .iter()
        .map(&cell)
        .collect::<Vec<_>>()
        .join(&sep.to_string())
    } else {
      cell(row)
    }
  };
  let rows: Vec<String> = match expr {
    Expr::List(items) => {
      let any_nested = items.iter().any(|e| matches!(e, Expr::List(_)));
      if any_nested {
        items.iter().map(row_strs).collect()
      } else {
        items.iter().map(&cell).collect()
      }
    }
    _ => vec![cell(expr)],
  };
  let mut out = rows.join("\n");
  if trailing_newline {
    out.push('\n');
  }
  out
}

/// Flatten a `FileNames` pattern argument into the individual patterns it
/// stands for. Both `{p1, p2}` and `p1 | p2` mean "any of these" and may be
/// nested arbitrarily; every other expression is a pattern in its own right
/// (a literal string, `RegularExpression[…]`, `__ ~~ ".txt"`, …).
#[cfg(not(target_arch = "wasm32"))]
fn flatten_file_patterns(pattern: &Expr, out: &mut Vec<Expr>) {
  match pattern {
    Expr::List(items) => {
      for item in items {
        flatten_file_patterns(item, out);
      }
    }
    Expr::FunctionCall { name, args } if name == "Alternatives" => {
      for arg in args {
        flatten_file_patterns(arg, out);
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Alternatives,
      left,
      right,
    } => {
      flatten_file_patterns(left, out);
      flatten_file_patterns(right, out);
    }
    other => out.push(other.clone()),
  }
}

/// Whether a file name matches any of the given `FileNames` patterns.
/// Matching is delegated to `StringMatchQ`, so file name patterns support
/// the same string patterns everywhere else in Woxi does — including the
/// `*` and `@` metacharacters of a bare string pattern.
#[cfg(not(target_arch = "wasm32"))]
fn file_name_matches(patterns: &[Expr], file_name: &str) -> bool {
  patterns.iter().any(|pattern| {
    let args = [str_expr(file_name), pattern.clone()];
    matches!(
      crate::functions::string_ast::string_match_q_ast(&args),
      Ok(Expr::Identifier(ref s)) if s == "True"
    )
  })
}

/// The names `FileNames` reports for `patterns` under `dir`, searching
/// `levels` directory levels.
///
/// `dir` is resolved against the working directory that `Directory[]`
/// reports, so a preceding `SetDirectory` is honored, but it keeps its
/// spelling in the result: `FileNames["*", "sub"]` reports `sub/a.txt`,
/// while the current directory reports the bare name.
#[cfg(not(target_arch = "wasm32"))]
fn collect_file_names(
  patterns: &[Expr],
  dir: &str,
  levels: FileNameLevels,
) -> Vec<String> {
  let root = crate::vfs::resolve(if dir.is_empty() { "." } else { dir });
  if levels.is_empty() || !root.is_dir() {
    return Vec::new();
  }

  let mut results = Vec::new();
  collect_files_recursive(&root, &root, dir, patterns, levels, 1, &mut results);
  results
}

/// The range of directory levels a `FileNames` search reports, with level
/// `1` standing for the searched directories themselves. An empty range —
/// one whose `min` exceeds its `max` — matches nothing.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct FileNameLevels {
  min: usize,
  max: usize,
}

#[cfg(not(target_arch = "wasm32"))]
impl FileNameLevels {
  /// Whether the range cannot contain any level at all.
  fn is_empty(self) -> bool {
    self.min > self.max || self.max == 0
  }
}

/// A single level number in a `FileNames` level specification.
/// `Infinity` stands for "no limit"; a non-positive count is clamped to
/// zero, which is a level no file ever sits on.
/// Returns `None` for expressions that aren't a level number.
#[cfg(not(target_arch = "wasm32"))]
fn file_names_level_number(spec: &Expr) -> Option<usize> {
  match spec {
    Expr::Identifier(s) if s == "Infinity" => Some(usize::MAX),
    Expr::Integer(n) => Some(usize::try_from(*n).unwrap_or(0)),
    Expr::Real(r) if r.fract() == 0.0 => {
      Some(if *r <= 0.0 { 0 } else { *r as usize })
    }
    _ => None,
  }
}

/// The directory levels the third `FileNames` argument asks for, following
/// the usual level specifications: `n` searches levels `1` through `n`,
/// `{n}` only level `n`, and `{n1, n2}` the levels from `n1` to `n2`.
/// `Infinity` stands for "no limit" wherever a level number is allowed.
/// Returns `None` for arguments that aren't a level specification.
#[cfg(not(target_arch = "wasm32"))]
fn file_names_levels(spec: &Expr) -> Option<FileNameLevels> {
  match spec {
    Expr::List(items) => match items.as_slice() {
      // `{}` asks for no particular level, which is the default: the
      // searched directories themselves (wolframscript-verified,
      // `FileNames[p, d, {}] === FileNames[p, d, {1}]`).
      [] => Some(FileNameLevels { min: 1, max: 1 }),
      [only] => {
        let n = file_names_level_number(only)?;
        Some(FileNameLevels { min: n, max: n })
      }
      // A level *range* is not part of the specification: wolframscript
      // leaves `FileNames[p, d, {n1, n2}]` unevaluated, so only `{n}` and
      // `{}` are accepted here.
      _ => None,
    },
    other => Some(FileNameLevels {
      min: 1,
      max: file_names_level_number(other)?,
    }),
  }
}

/// Walk `path`, collecting entries whose name matches any of `patterns`.
/// `depth` is the level the entries of `path` sit on, counting the searched
/// directory itself as level `1`; only entries within `levels` are reported
/// and the walk stops once `levels.max` is reached.
///
/// Every match is reported as `base_dir` spells it: entries are named
/// relative to `root` (the resolved `base_dir`) and prefixed with
/// `base_dir` again, so the reported names stay relative wherever the
/// working directory happens to be. An empty `base_dir` — how
/// `FileNames["pat"]`, which names no directory, arrives here — reports the
/// bare relative name; a directory spelled out as `"."` prefixes `./`.
#[cfg(not(target_arch = "wasm32"))]
fn collect_files_recursive(
  path: &std::path::Path,
  root: &std::path::Path,
  base_dir: &str,
  patterns: &[Expr],
  levels: FileNameLevels,
  depth: usize,
  results: &mut Vec<String>,
) {
  let Ok(entries) = std::fs::read_dir(path) else {
    return;
  };

  for entry in entries.flatten() {
    let entry_path = entry.path();
    let file_name = entry.file_name().to_string_lossy().to_string();
    let file_type = entry.file_type();

    if let Ok(ft) = file_type {
      if depth >= levels.min && file_name_matches(patterns, &file_name) {
        let relative = entry_path.strip_prefix(root).unwrap_or(&entry_path);
        let named = if base_dir.is_empty() {
          relative.to_path_buf()
        } else {
          std::path::Path::new(base_dir).join(relative)
        };
        let named = named.to_string_lossy().into_owned();
        // Windows reads either separator but spells a path with only one,
        // and `base_dir` is echoed back as the caller wrote it — so a
        // directory given as `"C:/dir"` would otherwise come back as
        // `"C:/dir\file.txt"`, a spelling no other `FileName*` function
        // produces. On Unix a backslash is an ordinary character in a file
        // name and must survive untouched.
        let named = if std::path::MAIN_SEPARATOR == '\\' {
          named.replace('/', "\\")
        } else {
          named
        };
        results.push(named);
      }
      if ft.is_dir() && depth < levels.max {
        collect_files_recursive(
          &entry_path,
          root,
          base_dir,
          patterns,
          levels,
          depth + 1,
          results,
        );
      }
    }
  }
}

/// Render a text-mode SVG fallback for non-graphics expressions.
fn expr_text_svg(expr: &Expr) -> String {
  let boxes = super::complex_and_special::expr_to_box_form(expr);
  // The box form of a machine/arbitrary-precision Real carries a trailing
  // backtick precision marker (`2.``), matching wolframscript's `MakeBoxes`.
  // A typeset SVG display (which `Export[…, "SVG"]` emulates) suppresses the
  // marker and shows the notebook OutputForm — machine reals at 6 significant
  // figures — so strip it before layout, exactly as `generate_output_svg` does
  // for the Playground/Studio result SVG.
  let boxes = crate::strip_number_precision_markers(&boxes);
  boxes_to_text_svg(&boxes)
}

/// Render box-form expressions to a text SVG.
fn boxes_to_text_svg(boxes: &Expr) -> String {
  let layout = crate::functions::graphics::layout_box(boxes, 14.0);
  crate::functions::graphics::layout_to_svg(&layout, "currentColor")
}

/// Convert an expression to its SVG string representation.
/// True if `expr` is a graphics-like value that `expr_to_svg` will render
/// to a non-trivial SVG. Used to decide whether a `List` passed to
/// `Export[..., "gif"]` should be treated as an animated frame sequence.
#[cfg(not(target_arch = "wasm32"))]
fn is_rasterizable_frame(expr: &Expr) -> bool {
  matches!(expr, Expr::Graphics { .. } | Expr::Image { .. })
    || matches!(
      expr,
      Expr::FunctionCall { name, args }
        if (name == "Graphics" || name == "Graphics3D") && !args.is_empty()
    )
}

/// True if `expr` is an already-rendered graphic that can be drawn as a
/// cell inside a list/grid combination (see the `Expr::List` arms of
/// `expr_to_svg`).
fn is_inline_graphic(expr: &Expr) -> bool {
  match expr {
    Expr::Graphics { .. } | Expr::Image { .. } => true,
    Expr::FunctionCall { name, .. } if name == "Image3D" => {
      crate::functions::image_ast::image3d_is_renderable(expr)
    }
    Expr::FunctionCall { name, args }
      if (name == "Legended" || name == "Pane" || name == "Mouseover")
        && !args.is_empty() =>
    {
      is_inline_graphic(&args[0])
    }
    _ => false,
  }
}

/// The `ImageSize` multiplier a layout gives the automatically sized
/// pictures it holds: a half in a `Grid`, a `Column` or a `Row` with a
/// separator, a quarter in a `Row` of several items set side by side.
/// `None` (the surrounding context decides) for a one-item `Row` and for
/// `Labeled`, which show their content as it would be shown alone.
pub(crate) fn layout_image_size_multiplier(
  name: &str,
  args: &[Expr],
) -> Option<f64> {
  use crate::functions::container_layout::{LIST_MULTIPLIER, ROW_MULTIPLIER};
  match name {
    "Grid" | "Column" => Some(LIST_MULTIPLIER),
    "Row" if args.len() >= 2 => Some(LIST_MULTIPLIER),
    "Row" => match args.first() {
      Some(Expr::List(items)) if items.len() >= 2 => Some(ROW_MULTIPLIER),
      _ => None,
    },
    _ => None,
  }
}

/// A non-empty list whose elements are all graphics or (recursively) such
/// lists — what a notebook shows as `{g1, g2, …}` with the pictures inline.
fn is_graphics_list(expr: &Expr) -> bool {
  let is_graphic = |e: &Expr| {
    is_inline_graphic(e)
      || matches!(e, Expr::FunctionCall { name, args }
        if (name == "Graphics" || name == "Graphics3D") && !args.is_empty())
  };
  matches!(expr, Expr::List(items) if !items.is_empty()
    && items.iter().all(|item| is_graphic(item) || is_graphics_list(item)))
}

/// A list (possibly nested) of graphics drawn as a notebook shows it, or
/// `None` for anything else.
pub(crate) fn graphics_list_layout_svg(expr: &Expr) -> Option<String> {
  if !is_graphics_list(expr) {
    return None;
  }
  match graphics_list_cell(expr)? {
    crate::functions::container_layout::ListCell::List(cells) => {
      crate::functions::container_layout::list_layout_svg(cells)
    }
    crate::functions::container_layout::ListCell::Picture(_) => None,
  }
}

/// The layout cell of a graphics list element: its pictures drawn at the
/// reduced size a list gives an automatically sized graphic. `None` when a
/// picture renders to nothing.
fn graphics_list_cell(
  expr: &Expr,
) -> Option<crate::functions::container_layout::ListCell> {
  use crate::functions::container_layout::{
    LIST_MULTIPLIER, ListCell, with_image_size_multiplier,
  };
  if let Expr::List(items) = expr {
    Some(ListCell::List(
      items
        .iter()
        .map(graphics_list_cell)
        .collect::<Option<Vec<_>>>()?,
    ))
  } else {
    let svg = with_image_size_multiplier(
      crate::functions::container_layout::nested_image_size_multiplier(
        LIST_MULTIPLIER,
      ),
      || expr_to_svg(expr),
    );
    (!svg.is_empty()).then_some(ListCell::Picture(svg))
  }
}

/// Whether a `Button`'s options include `Appearance -> "Frameless"`.
fn is_frameless_button(options: &[Expr]) -> bool {
  options.iter().any(|o| {
    matches!(o, Expr::Rule { pattern, replacement }
      if matches!(pattern.as_ref(), Expr::Identifier(p) if p == "Appearance")
        && matches!(replacement.as_ref(), Expr::String(a) if a == "Frameless"))
  })
}

/// The empty string a Studio-lifted control leaves in a body's layout.
fn is_blank_string(expr: &Expr) -> bool {
  matches!(expr, Expr::String(s) if s.is_empty())
}

/// The layout wrappers whose *cells* `expr_to_svg` composes: each one
/// arranges its parts in a grid, so a picture anywhere inside has to be
/// drawn rather than written out as source.
const LAYOUT_HEADS: &[&str] = &["Grid", "Column", "Row", "Labeled"];

/// Whether `expr` is a `PopupMenu[x, items, …]` menu — its current value
/// `x` either given outright or as `Dynamic[var]` — possibly inside
/// `Style[…]`/`Text[…]` wrappers, which style its label but leave it a menu.
fn is_popup_menu_item(expr: &Expr) -> bool {
  match expr {
    Expr::FunctionCall { name, args } if name == "PopupMenu" => {
      args.len() >= 2
        && (matches!(&args[1], Expr::List(_))
          || matches!(&args[0], Expr::FunctionCall { name: d, .. } if d == "Dynamic"))
    }
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Style" | "Text") && !args.is_empty() =>
    {
      is_popup_menu_item(&args[0])
    }
    _ => false,
  }
}

/// True if `expr` is a picture, or a layout or display wrapper — `Grid`,
/// `Column`, `Row`, `Labeled`, `Pane`, `LocatorPane`, `Dynamic` — that has
/// one somewhere inside. Only then does composing it through
/// [`expr_to_svg`] beat the typeset-text fallback: a `Grid` of plain
/// strings already lays out correctly as text. Kept apart from the
/// "produces a graphic" head test so nothing tries to give a wrapper an
/// `ImageSize` of its own.
pub(crate) fn lays_out_a_graphic(expr: &Expr) -> bool {
  if is_inline_graphic(expr) {
    return true;
  }
  // `Labeled["", label, …]`: the blank spot a lifted control leaves behind,
  // still drawn as its caption.
  if matches!(expr, Expr::FunctionCall { name, args }
    if name == "Labeled" && args.len() >= 2 && is_blank_string(&args[0]))
  {
    return true;
  }
  // A held `Graphics[…]` / `Graphics3D[…]` call is a picture too —
  // `expr_to_svg` renders one — and that is the form the args of a
  // display wrapper like `Labeled` arrive in.
  if matches!(expr, Expr::FunctionCall { name, args }
    if (name == "Graphics" || name == "Graphics3D") && !args.is_empty())
  {
    return true;
  }
  // So is any other held call that produces a picture — `Show[…]`, a plot —
  // the way a held `LocatorPane` body arrives. (`Framed` is a wrapper,
  // judged by what it frames below.)
  if matches!(expr, Expr::FunctionCall { name, args }
    if !args.is_empty()
      && name != "Framed"
      && crate::functions::graphics::is_graphics_producing_head(name))
  {
    return true;
  }
  // A held compound statement shows the value of its last statement
  // (`ptx = Dynamic[…]; Deploy[Show[…]]`).
  if let Expr::CompoundExpr(statements) = expr
    && let Some(last) = statements.last()
  {
    return lays_out_a_graphic(last);
  }
  // A `Frameless` `Button[picture, …]` shows just its picture.
  if let Expr::FunctionCall { name, args } = expr
    && name == "Button"
    && args.len() >= 2
    && is_frameless_button(&args[2..])
    && lays_out_a_graphic(&args[0])
  {
    return true;
  }
  // A static `Manipulator[…]` slider or `SetterBar[…]` button row drawn
  // inside a layout (a Demonstration's own "internal controls").
  if matches!(expr, Expr::FunctionCall { name, args }
    if (name == "Manipulator" || name == "SetterBar") && !args.is_empty())
  {
    return true;
  }
  // A `Checkbox[value, …]` is drawn as its box, so a layout holding one
  // under a `Style[…]` (an "exact value" toggle captioned in a styled
  // `Row`) is a picture rather than source text.
  if matches!(expr, Expr::FunctionCall { name, args }
    if name == "Checkbox" && !args.is_empty())
  {
    return true;
  }
  // A bare `PopupMenu[x, items, …]` (or `PopupMenu[Dynamic[var], …]`)
  // drawn inside a layout shows the item it holds (see
  // `popup_menu_cell_svg`), so it is a picture.
  if is_popup_menu_item(expr) {
    return true;
  }
  // A sound is drawn as its sound box (play button and waveform), so it is
  // a picture too — also under a `Style`/`Text` wrapper, which would
  // otherwise print it as the source text of its samples.
  if matches!(expr, Expr::FunctionCall { name, args }
    if (name == "Sound" || name == "Play") && !args.is_empty())
    && crate::functions::sound::sound_svg(expr).is_some()
  {
    return true;
  }
  // A bare `LineLegend[…]` is a picture too — a Demonstration placing a
  // legend beside its plot rather than attached via `Legended`.
  if matches!(expr, Expr::FunctionCall { name, .. } if name == "LineLegend") {
    return true;
  }
  // Likewise a bare `SwatchLegend[…]` — a color-swatch legend rather than
  // a line-style one.
  if matches!(expr, Expr::FunctionCall { name, .. } if name == "SwatchLegend" || name == "PointLegend")
  {
    return true;
  }
  // And a bare `BarLegend[…]` color bar, when its spec can be drawn.
  if let Expr::FunctionCall { name, args } = expr
    && name == "BarLegend"
    && crate::functions::field_plot::bar_legend_svg(
      args,
      crate::functions::field_plot::BAR_LEGEND_HEIGHT,
      false,
      None,
    )
    .is_some()
  {
    return true;
  }
  // `Animate[expr, spec, …]` nested in a display draws its first frame
  // (see `animate_snapshot_svg`), so it counts as a picture too.
  if matches!(expr, Expr::FunctionCall { name, args } if crate::functions::graphics::is_animate_call(name, args))
  {
    return true;
  }
  // `Rotate[g, θ]` / `Rotate[g, θ, pivot]` used as a *display* wrapper
  // (rather than a primitive inside a `Graphics[{…}]` scene) is a
  // picture too — the whole rendered graphic `g`, rotated.
  if let Expr::FunctionCall { name, args } = expr
    && name == "Rotate"
    && args.len() >= 2
    && lays_out_a_graphic(&args[0])
  {
    return true;
  }
  // Likewise `Magnify[g, s]`: the rendered graphic `g`, scaled by `s`.
  if let Expr::FunctionCall { name, args } = expr
    && name == "Magnify"
    && (args.len() == 1 || args.len() == 2)
    && lays_out_a_graphic(&args[0])
  {
    return true;
  }
  // `TableForm[data, …]` / `MatrixForm[data, …]`, and either wrapped in a
  // `Style[…]` that sets its font, are drawn as an aligned grid picture by
  // `expr_to_svg` — a Demonstration's Manipulate body composing one into a
  // `Column`/`Item` layout must be drawn there too, not printed as the
  // literal `TableForm[…]` source.
  if matches!(expr, Expr::FunctionCall { name, args }
    if (name == "TableForm" || name == "MatrixForm") && !args.is_empty())
  {
    return true;
  }
  // A number-format wrapper around one (`NumberForm[MatrixForm[m], {3, 2}]`)
  // formats the cells of the same grid picture.
  if matches!(expr, Expr::FunctionCall { name, .. } if is_number_format_head(name))
    && distribute_format_over_tableform(expr).is_some()
  {
    return true;
  }
  if matches!(expr, Expr::FunctionCall { name, args }
    if name == "Style" && args.len() >= 2 && is_table_form_layout(&args[0]))
  {
    return true;
  }
  if matches!(expr, Expr::FunctionCall { name, args }
    if name == "Style" && args.len() >= 2 && is_traditional_matrix_form(&args[0]))
  {
    return true;
  }
  match expr {
    Expr::List(items) => items.iter().any(lays_out_a_graphic),
    // A `TabView` shows its selected pane, so it is a picture when that is.
    Expr::FunctionCall { name, args } if name == "TabView" => {
      crate::tabview_selected_content(args).is_some_and(|content| {
        lays_out_a_graphic(&content) || is_tabular_layout(&content)
      })
    }
    // An `OpenerView[{label, content}, …]` is drawn with its disclosure
    // triangle, so it is a picture whatever its label and content are.
    Expr::FunctionCall { name, args }
      if name == "OpenerView"
        && matches!(args.first(), Some(Expr::List(pair)) if pair.len() == 2) =>
    {
      true
    }
    // `Style[content, …]` only sets font/color; the layout underneath it
    // decides whether there is a picture to draw.
    Expr::FunctionCall { name, args }
      if name == "Style"
        && !args.is_empty()
        && lays_out_a_graphic(&args[0]) =>
    {
      true
    }
    // `Invisible[picture]` keeps the picture's room and paints nothing; the
    // grid layout draws it blank (see `grid_cell_graphic`).
    Expr::FunctionCall { name, args }
      if name == "Invisible"
        && args.len() == 1
        && lays_out_a_graphic(&args[0]) =>
    {
      true
    }
    // `Pane` and `Deploy` are transparent here: their own arms export what
    // they wrap. A `Framed` picture is drawn and framed by its own
    // renderer, so it counts as a picture too.
    Expr::FunctionCall { name, args }
      if LAYOUT_HEADS.contains(&name.as_str())
        || name == "Overlay"
        || name == "Pane"
        || name == "Deploy"
        || name == "Framed" =>
    {
      args.iter().any(lays_out_a_graphic)
        || (matches!(name.as_str(), "Grid" | "Column" | "Row")
          && args.first().is_some_and(holds_color_item))
    }
    // `LocatorPane[locators, body, …]` shows `body`; its own arm draws the
    // locators onto it.
    Expr::FunctionCall { name, args }
      if name == "LocatorPane" && args.len() >= 2 =>
    {
      lays_out_a_graphic(&args[1])
    }
    // `Item[expr, opts…]` is a layout cell: what it displays is `expr`.
    Expr::FunctionCall { name, args } if name == "Item" && !args.is_empty() => {
      lays_out_a_graphic(&args[0])
    }
    // `Tooltip[expr, tip]` displays `expr`; the tip only appears on hover.
    // A grid whose cells are all tooltip-wrapped plots is a layout of
    // pictures like any other.
    Expr::FunctionCall { name, args }
      if name == "Tooltip" && !args.is_empty() =>
    {
      lays_out_a_graphic(&args[0])
    }
    // `Text[expr]` displays `expr`, so a matrix inside it is a picture too.
    Expr::FunctionCall { name, args } if name == "Text" && args.len() == 1 => {
      lays_out_a_graphic(&args[0])
    }
    // `Legended[expr, legend]` draws `expr` with the legend beside it, so it
    // is a picture whenever `expr` is.
    Expr::FunctionCall { name, args }
      if name == "Legended" && !args.is_empty() =>
    {
      lays_out_a_graphic(&args[0])
    }
    // `ClickPane[expr, …]` shows `expr`; clicking it is the affordance the
    // handler is for, and contributes nothing to the picture.
    Expr::FunctionCall { name, args }
      if name == "ClickPane" && args.len() >= 2 =>
    {
      lays_out_a_graphic(&args[0])
    }
    // `Mouseover[expr, appearance]` shows `expr`; `appearance` only replaces
    // it while the mouse hovers, which a static export can't represent, so
    // the picture is `expr` — the same as `Tooltip` would be if it wrapped
    // a whole cell instead of a primitive inside a `Graphics`.
    Expr::FunctionCall { name, args }
      if name == "Mouseover" && !args.is_empty() =>
    {
      lays_out_a_graphic(&args[0])
    }
    // `Dynamic[graphic]` is a picture too — its arm shows what it holds.
    Expr::FunctionCall { name, args }
      if name == "Dynamic" && args.len() == 1 =>
    {
      // What it holds may only be a picture once evaluated — a layout whose
      // cells are variables the module assigned (`Dynamic[Grid[{{sq1, sq2}}]]`).
      // The probe is quiet: messages belong to the real evaluation, which
      // may run after other Dynamics have set what this one reads.
      lays_out_a_graphic(&args[0])
        || (matches!(&args[0], Expr::FunctionCall { .. })
          && crate::evaluator::evaluate_expr_to_expr(&crate::helpers::call(
            "Quiet",
            vec![args[0].clone()],
          ))
          .is_ok_and(|value| lays_out_a_graphic(&value)))
    }
    // `picture -> picture` is typeset as the pictures around an arrow.
    Expr::Rule {
      pattern,
      replacement,
    } => lays_out_a_graphic(pattern) || lays_out_a_graphic(replacement),
    _ => false,
  }
}

/// True if the items of a `Grid`, `Column` or `Row` (a list, or a list of
/// rows) include a color directive: the layout typesets it as a swatch,
/// so it has a picture to draw.
fn holds_color_item(items: &Expr) -> bool {
  match items {
    Expr::List(items) => items.iter().any(|item| match item {
      Expr::List(_) => holds_color_item(item),
      _ => crate::functions::graphics::displayed_color(item).is_some(),
    }),
    _ => false,
  }
}

/// The primitives a locator pane draws at one locator position.
///
/// `Appearance -> {g1, g2, …}` gives one picture per locator, each drawn
/// about the origin, so the marker is that picture translated onto the
/// point — this is how a Demonstration labels the vertices of a shape it
/// lets you drag. A single picture is used for every locator, `None` draws
/// nothing, and with no `Appearance` at all the Wolfram default is a small
/// circle with a crosshair through it, sized here as a fraction of the plot
/// range so it keeps its proportions whatever the scale.
///
/// `units` are the x and y data extents that cover the same on-screen
/// length (see [`locator_marker_units`]), so a marker stays round in a pane
/// whose axes are scaled differently (`Plot[…, AspectRatio -> 1]` over an x
/// range far wider than its y range).
fn locator_marker(
  appearance: Option<&Expr>,
  index: usize,
  point: &Expr,
  units: (f64, f64),
) -> Option<Expr> {
  let (ux, uy) = units;
  let translate =
    |prims: &Expr| call("Translate", vec![prims.clone(), point.clone()]);
  // An `Appearance` picture with a numeric `ImageSize -> n` is `n` pixels
  // across whatever the pane's coordinates are, so its primitives are scaled
  // about their own center to that fraction of the pane (taken as 360 pixels
  // across `span`) before being moved to the locator.
  let sized = |g: &Expr, prims: Expr| -> Expr {
    let Expr::FunctionCall { name, args } = g else {
      return translate(&prims);
    };
    let pixels = args.iter().skip(1).find_map(|o| match o {
      Expr::Rule { pattern, replacement }
        if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "ImageSize") =>
      {
        crate::functions::math_ast::try_eval_to_f64(replacement)
      }
      _ => None,
    });
    let range = crate::functions::graphics::absolute_plot_range(g);
    match (name == "Graphics", pixels, range) {
      (true, Some(n), Some(((x0, x1), (y0, y1)))) if n > 0.0 => {
        let extent = (x1 - x0).abs().max((y1 - y0).abs());
        if extent <= 0.0 {
          return translate(&prims);
        }
        let (kx, ky) = (n * ux / 360.0 / extent, n * uy / 360.0 / extent);
        let (cx, cy) = (f64::midpoint(x0, x1), f64::midpoint(y0, y1));
        let center = Expr::List(vec![num(cx), num(cy)].into());
        let factor = if kx == ky {
          num(kx)
        } else {
          Expr::List(vec![num(kx), num(ky)].into())
        };
        let scaled = call("Scale", vec![prims, factor, center]);
        // Move the (scaled-in-place) marker's center onto the locator.
        call(
          "Translate",
          vec![
            scaled,
            call(
              "Plus",
              vec![point.clone(), Expr::List(vec![num(-cx), num(-cy)].into())],
            ),
          ],
        )
      }
      // Without a size to scale to, the picture is still centered on the
      // locator: `Graphics[Point[p]]` as the marker of the locator at `p`
      // draws its point there, not at `p + p`.
      (true, None, Some(((x0, x1), (y0, y1)))) => {
        let (cx, cy) = (f64::midpoint(x0, x1), f64::midpoint(y0, y1));
        if cx == 0.0 && cy == 0.0 {
          return translate(&prims);
        }
        call(
          "Translate",
          vec![
            prims,
            call(
              "Plus",
              vec![point.clone(), Expr::List(vec![num(-cx), num(-cy)].into())],
            ),
          ],
        )
      }
      _ => translate(&prims),
    }
  };
  // The primitives of an `Appearance` picture: `Graphics[prims, opts…]`
  // contributes `prims`; anything else is drawn as given.
  let primitives = |g: &Expr| match g {
    Expr::FunctionCall { name, args }
      if name == "Graphics" && !args.is_empty() =>
    {
      args[0].clone()
    }
    other => other.clone(),
  };
  // A textual `Appearance` — a string, or a `Style`d / `Row` of strings,
  // such as `Style["\[FilledCircle]", 24, Green]` — is not a graphics
  // primitive, so `Translate` cannot draw it. Wolfram centers that label on
  // the locator, the same as `Text[label, point]` does.
  let marker = |g: &Expr| {
    if is_textual_appearance(g) {
      call("Text", vec![g.clone(), point.clone()])
    } else if let Some(image) = image_appearance(g) {
      // A raster `Appearance` is not a graphics primitive either; Wolfram
      // shows the picture at its own pixel size centered on the locator,
      // the same as `Inset[image, point]` does.
      call("Inset", vec![image.clone(), point.clone()])
    } else {
      sized(g, primitives(g))
    }
  };
  match appearance {
    Some(Expr::Identifier(n)) if n == "None" => None,
    Some(Expr::List(items)) if !items.is_empty() => {
      Some(marker(&items[index % items.len()]))
    }
    Some(single) => Some(marker(single)),
    None => {
      let offset = |dx: f64, dy: f64| Expr::List(vec![num(dx), num(dy)].into());
      let radius = if ux == uy {
        num(ux * 0.015)
      } else {
        offset(ux * 0.015, uy * 0.015)
      };
      let (arm_x, arm_y) = (ux * 0.03, uy * 0.03);
      let line =
        |a: Expr, b: Expr| call("Line", vec![Expr::List(vec![a, b].into())]);
      Some(translate(&Expr::List(
        vec![
          call("Circle", vec![offset(0.0, 0.0), radius]),
          line(offset(-arm_x, 0.0), offset(arm_x, 0.0)),
          line(offset(0.0, -arm_y), offset(0.0, arm_y)),
        ]
        .into(),
      )))
    }
  }
}

/// How opaque the locators of a disabled `LocatorPane` are drawn.
const DISABLED_LOCATOR_OPACITY: f64 = 0.3;

/// A locator marker as drawn on its pane: as is when the pane is enabled,
/// faded when its `Enabled` option is `False` (it cannot be dragged).
fn faded_unless_enabled(marker: Expr, enabled: bool) -> Expr {
  if enabled {
    return marker;
  }
  Expr::List(
    vec![call("Opacity", vec![num(DISABLED_LOCATOR_OPACITY)]), marker].into(),
  )
}

/// Whether a locator `Appearance` is a label rather than a picture: a
/// string or number, or a `Style` / `Row` / `Framed` built from such labels.
fn is_textual_appearance(g: &Expr) -> bool {
  match g {
    Expr::String(_) | Expr::Integer(_) | Expr::Real(_) => true,
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Style" | "Framed") && !args.is_empty() =>
    {
      is_textual_appearance(&args[0])
    }
    Expr::FunctionCall { name, args } if name == "Row" && !args.is_empty() => {
      match &args[0] {
        Expr::List(items) => items.iter().all(is_textual_appearance),
        _ => false,
      }
    }
    _ => false,
  }
}

/// The raster image a locator `Appearance` shows: an `Image` given as is,
/// or one wrapped as the sole content of a `Graphics[…]` (optionally in a
/// one-element list).
fn image_appearance(g: &Expr) -> Option<&Expr> {
  match g {
    Expr::Image { .. } => Some(g),
    Expr::FunctionCall { name, args }
      if name == "Graphics" && !args.is_empty() =>
    {
      match &args[0] {
        image @ Expr::Image { .. } => Some(image),
        Expr::List(items) if items.len() == 1 => match &items[0] {
          image @ Expr::Image { .. } => Some(image),
          _ => None,
        },
        _ => None,
      }
    }
    _ => None,
  }
}

/// A machine real as an expression, for the synthesized marker geometry.
fn num(v: f64) -> Expr {
  Expr::Real(v)
}

/// Where a locator pane's locators currently are. `Dynamic[sym]` reads
/// `sym`, and so does the two-argument `Dynamic[sym, setter]` — the setter
/// is what runs when a locator is dragged and says nothing about where it
/// is now. A Demonstration often writes the whole thing as
/// `pt = …; Dynamic[pt, setter]`, computing the position from its sliders
/// first, so a leading statement is evaluated for that effect before the
/// last one is read.
fn locator_positions(arg: &Expr) -> Option<Expr> {
  match arg {
    Expr::CompoundExpr(items) => {
      let (last, leading) = items.split_last()?;
      for item in leading {
        let _ = crate::evaluator::evaluate_expr_to_expr(item);
      }
      locator_positions(last)
    }
    Expr::FunctionCall { name, args }
      if name == "Dynamic" && !args.is_empty() =>
    {
      crate::evaluator::evaluate_expr_to_expr(&args[0]).ok()
    }
    // A locator spec computed by code (`Switch[mode, 1, Dynamic[p, f], …]`)
    // evaluates to the `Dynamic` it selects; read the position from that.
    other => match crate::evaluator::evaluate_expr_to_expr(other).ok()? {
      d @ Expr::FunctionCall { .. } if matches!(&d, Expr::FunctionCall { name, .. } if name == "Dynamic") => {
        locator_positions(&d)
      }
      v => Some(v),
    },
  }
}

/// `LocatorPane[locators, body, …]` as the picture it displays: the body
/// graphic with a marker drawn at every locator. Dragging a locator is a
/// front-end affordance; what the picture itself carries is the markers, so
/// this is what exporting or laying one out has to produce instead of the
/// call written out as source. `None` when the arguments don't fit.
fn locator_pane_graphic(args: &[Expr]) -> Option<Expr> {
  if args.len() < 2 {
    return None;
  }
  let positions = locator_positions(&args[0])?;
  let is_point = |e: &Expr| {
    matches!(e, Expr::List(c) if c.len() == 2
      && c.iter().all(|v| crate::functions::math_ast::try_eval_to_f64(v).is_some()))
  };
  let points: Vec<Expr> = match &positions {
    p if is_point(p) => vec![p.clone()],
    Expr::List(items) if items.iter().all(is_point) => items.to_vec(),
    _ => return None,
  };

  // The body must be a graphic; its options are kept so the pane inherits
  // the plot range, axes and grid lines the body asked for. A pane whose
  // picture depends on the locators is written `Dynamic@Graphics[…]`, and
  // `Dynamic` is HoldFirst, so what it holds is released here.
  let held = match &args[1] {
    Expr::FunctionCall { name, args: inner }
      if name == "Dynamic" && !inner.is_empty() =>
    {
      &inner[0]
    }
    other => other,
  };
  let body = crate::evaluator::evaluate_expr_to_expr(held).ok()?;
  let appearance = args[2..].iter().find_map(|o| match o {
    Expr::Rule { pattern, replacement }
      if matches!(pattern.as_ref(), Expr::Identifier(p) if p == "Appearance") =>
    {
      crate::evaluator::evaluate_expr_to_expr(replacement).ok()
    }
    _ => None,
  });
  // A pane whose `Enabled` option is `False` cannot be dragged, and Wolfram
  // draws its locators faded to show it.
  let enabled = crate::functions::graphics::display_option_enabled(&args[2..]);
  let (body_prims, body_opts) = match &body {
    // The options may come as one list (`Graphics[prims, {opts…}]`, the
    // form `Show[Graphics[…]]` returns); they are read one by one.
    Expr::FunctionCall { name, args }
      if name == "Graphics" && !args.is_empty() =>
    {
      let opts: Vec<Expr> = args[1..]
        .iter()
        .flat_map(|o| match o {
          Expr::List(items) => items.to_vec(),
          other => vec![other.clone()],
        })
        .collect();
      (args[0].clone(), opts)
    }
    // A body that evaluates straight to a rendered picture instead of
    // staying the symbolic `Graphics[prims, opts]` above — `Show[…]`,
    // `ContourPlot[…]`, or a `Which`/`If` switching between such plots
    // (a Demonstration toggling between several plotted methods over
    // the same locator) — can't have its marker spliced into a
    // primitive list that doesn't exist here. Draw it via `Epilog`
    // instead.
    _ => {
      return locator_pane_graphic_via_epilog(
        held,
        &body,
        &points,
        appearance.as_ref(),
        enabled,
      );
    }
  };

  // The default marker is sized against the plot range, so it stays a small
  // fraction of the picture whatever the coordinates are.
  let option = |key: &str| {
    body_opts.iter().find_map(|o| match o {
      Expr::Rule {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(), Expr::Identifier(p) if p == key) => {
        Some(replacement.as_ref())
      }
      _ => None,
    })
  };
  // Every `PlotRange` form counts — `{{x0, x1}, {y0, y1}}`, a lone `r`
  // (`{-r, r}` on both axes), or a `{y0, y1}` pair with the horizontal
  // range following the content — so the range is resolved the way the
  // body is drawn rather than read off one spelling of the option.
  let extents = option("PlotRange").and_then(|_| {
    let ((x0, x1), (y0, y1)) =
      crate::functions::graphics::absolute_plot_range(&body)?;
    Some(((x1 - x0).abs(), (y1 - y0).abs()))
  });
  let aspect =
    option("AspectRatio").and_then(crate::functions::math_ast::try_eval_to_f64);
  let units =
    extents.map_or((1.0, 1.0), |(xs, ys)| locator_marker_units(xs, ys, aspect));

  let mut prims = vec![body_prims];
  for (i, point) in points.iter().enumerate() {
    if let Some(marker) = locator_marker(appearance.as_ref(), i, point, units) {
      prims.push(faded_unless_enabled(marker, enabled));
    }
  }
  let mut graphics_args = vec![Expr::List(prims.into())];
  graphics_args.extend(body_opts);
  Some(call("Graphics", graphics_args))
}

/// The x and y data extents a `LocatorPane` marker's default size is
/// scaled against, given the pane's plot range extents and its
/// height/width `aspect` ratio (`None` = `Automatic`, one unit the same
/// length on both axes). Both cover the same on-screen length — the longer
/// side of the pane — so a marker sized from them keeps its shape however
/// differently the two axes are stretched.
fn locator_marker_units(
  x_extent: f64,
  y_extent: f64,
  aspect: Option<f64>,
) -> (f64, f64) {
  let span = x_extent.max(y_extent);
  match aspect {
    Some(a) if a > 0.0 && x_extent > 0.0 && y_extent > 0.0 => {
      let longer = a.max(1.0);
      (longer * x_extent, longer * y_extent / a)
    }
    _ if span > 0.0 => (span, span),
    _ => (1.0, 1.0),
  }
}

/// Whether `name` is a display wrapper whose first argument is the picture
/// it shows, the rest only captioning, framing or styling it.
fn wraps_displayed_picture(name: &str) -> bool {
  matches!(
    name,
    "Labeled"
      | "Legended"
      | "Framed"
      | "Panel"
      | "Pane"
      | "Deploy"
      | "Style"
      | "Tooltip"
      | "Item"
  )
}

/// The picture shown inside any display wrappers around it
/// (`Labeled[Framed[plot], …]` → `plot`), or `expr` itself.
fn displayed_picture(expr: &Expr) -> &Expr {
  match expr {
    Expr::FunctionCall { name, args }
      if !args.is_empty() && wraps_displayed_picture(name) =>
    {
      displayed_picture(&args[0])
    }
    other => other,
  }
}

/// The display wrappers around `expr`'s picture put back around `f` of it.
fn map_displayed_picture(
  expr: &Expr,
  f: &mut dyn FnMut(&Expr) -> Expr,
) -> Expr {
  match expr {
    Expr::FunctionCall { name, args }
      if !args.is_empty() && wraps_displayed_picture(name) =>
    {
      let mut new_args = args.clone();
      new_args[0] = map_displayed_picture(&args[0], f);
      Expr::FunctionCall {
        name: name.clone(),
        args: new_args,
      }
    }
    other => f(other),
  }
}

/// The per-axis data extents (see [`locator_marker_units`]) a
/// `LocatorPane` marker's default size is scaled against, for a body that
/// only exists as a rendered picture (so there is no `PlotRange` option
/// lying around in a primitive list to read, as `locator_pane_graphic`
/// reads for the symbolic-`Graphics` case): a plot's stored ranges, or a
/// combination's symbolic form. Falls back to `1.0` — matching
/// that case's own fallback — when the picture carries no source range (a
/// plain `Graphics[…]` with no plot data, or a picture kind that keeps
/// none).
fn rendered_graphic_units(body: &Expr) -> (f64, f64) {
  if let Expr::Graphics {
    source: Some(src), ..
  } = body
  {
    let x_extent = (src.x_range.1 - src.x_range.0).abs();
    let y_extent = (src.y_range.1 - src.y_range.0).abs();
    let (w, h) = src.image_size;
    let aspect = src
      .aspect_ratio
      .or_else(|| (w > 0 && h > 0).then(|| f64::from(h) / f64::from(w)));
    return locator_marker_units(x_extent, y_extent, aspect);
  }
  // A combination (`Show[plot, Graphics[…]]`) keeps no plot source, only
  // its symbolic `Graphics[prims, opts]` — the form a drawing inside a
  // display wrapper has as well: it is measured by that, as
  // `PlotRange[g]` is, with an explicit numeric `AspectRatio` (its options
  // given one by one or as one list) or else `Automatic`.
  let structure = match body {
    Expr::Graphics {
      structure: Some(structure),
      is_3d: false,
      ..
    } => Some(structure.as_ref()),
    Expr::FunctionCall { name, .. } if name == "Graphics" => Some(body),
    _ => None,
  };
  if let Some(structure) = structure
    && let Some(((x0, x1), (y0, y1))) =
      crate::functions::graphics::absolute_plot_range(structure)
  {
    let aspect = match structure {
      Expr::FunctionCall { args, .. } => args
        .iter()
        .skip(1)
        .flat_map(|o| match o {
          Expr::List(items) => items.to_vec(),
          other => vec![other.clone()],
        })
        .find_map(|o| match &o {
          Expr::Rule {
            pattern,
            replacement,
          } if matches!(pattern.as_ref(), Expr::Identifier(p) if p == "AspectRatio") => {
            crate::functions::math_ast::try_eval_to_f64(replacement)
          }
          _ => None,
        }),
      _ => None,
    };
    return locator_marker_units((x1 - x0).abs(), (y1 - y0).abs(), aspect);
  }
  (1.0, 1.0)
}

/// The `Epilog` option a rendered picture was drawn with, if any: one its
/// plot source records, or else one among the options of the symbolic
/// `Graphics[prims, opts]` it was rendered from (where a `Show[…]` keeps
/// the `Epilog` it took over from its first graphic).
fn rendered_graphic_epilog(body: &Expr) -> Option<Expr> {
  let Expr::Graphics {
    source, structure, ..
  } = body
  else {
    return None;
  };
  let epilog_in = |options: &[Expr]| {
    options.iter().find_map(|o| match o {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Epilog") => {
        Some(replacement.as_ref().clone())
      }
      _ => None,
    })
  };
  source
    .as_ref()
    .and_then(|src| epilog_in(&src.options))
    .or_else(|| match structure.as_deref() {
      Some(Expr::FunctionCall { name, args })
        if name == "Graphics" && !args.is_empty() =>
      {
        epilog_in(&args[1..])
      }
      _ => None,
    })
}

/// Whether `name` is a graphics-producing head known to accept an
/// `Epilog -> {…}` option — extra primitives drawn on top of the picture,
/// in the same data coordinates, without changing the call's arity the
/// way appending a plain positional argument would.
fn accepts_epilog_option(name: &str) -> bool {
  crate::functions::graphics::is_graphics_producing_head(name)
}

/// Add `Epilog -> markers` (merging with any `Epilog` already there) to a
/// `FunctionCall` with a head [`accepts_epilog_option`] recognizes.
///
/// `inherited` is the `Epilog` the evaluated picture already carries. A
/// `Show[…]` without an `Epilog` option of its own takes the one of its
/// first graphic, but an `Epilog` given to `Show` *replaces* that one, so
/// the markers are appended to it rather than hiding it.
fn with_epilog(
  name: &str,
  args: &[Expr],
  markers: &Expr,
  inherited: Option<&Expr>,
) -> Expr {
  let mut new_args: crate::ExprList = args.to_vec().into();
  let existing = new_args.iter().position(|a| {
    matches!(a, Expr::Rule { pattern, .. }
      if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Epilog"))
  });
  if let Some(pos) = existing {
    let merged = match &new_args[pos] {
      Expr::Rule { replacement, .. } => match replacement.as_ref() {
        Expr::List(items) => {
          let mut v = items.to_vec();
          v.push(markers.clone());
          Expr::List(v.into())
        }
        other => Expr::List(vec![other.clone(), markers.clone()].into()),
      },
      _ => markers.clone(),
    };
    new_args[pos] = rule_expr(id_expr("Epilog"), merged);
  } else {
    let combined = match inherited {
      Some(prior) if name == "Show" => {
        Expr::List(vec![prior.clone(), markers.clone()].into())
      }
      _ => markers.clone(),
    };
    new_args.push(rule_expr(id_expr("Epilog"), combined));
  }
  Expr::FunctionCall {
    name: name.to_string(),
    args: new_args,
  }
}

/// Recursively add `Epilog -> markers` to every graphics-producing call
/// reachable through pure control-flow wrappers (`If`, `Which`, `Switch`,
/// `With`, `Module`, `Block`, the trailing statement of a
/// `CompoundExpr`) and display wrappers (`Labeled[plot, …]`, see
/// [`wraps_displayed_picture`]) — without evaluating anything, so whichever
/// branch such a body picks at evaluation time already draws the given
/// markers. A
/// `LocatorPane` body written `Which[cond1, Show[…], cond2, Show[…], …]`
/// (a Demonstration switching between plotted methods over the same
/// locator) is the motivating case: only the branch a `Which`/`If`
/// actually selects is ever evaluated, so touching the others here is
/// inert — they are never run at all. Anything else is returned
/// unchanged, including a call whose head [`accepts_epilog_option`]
/// does not recognize (appending an option to those could break their
/// arity). `reached` is set once some graphics call took the markers.
fn inject_epilog_through_control_flow(
  expr: &Expr,
  markers: &Expr,
  inherited: Option<&Expr>,
  reached: &mut bool,
) -> Expr {
  match expr {
    Expr::FunctionCall { name, args } if name == "If" && args.len() >= 2 => {
      let mut new_args = args.clone();
      for branch in new_args.iter_mut().skip(1) {
        *branch = inject_epilog_through_control_flow(
          branch, markers, inherited, reached,
        );
      }
      Expr::FunctionCall {
        name: name.clone(),
        args: new_args,
      }
    }
    Expr::FunctionCall { name, args } if name == "Which" && args.len() >= 2 => {
      let mut new_args = args.clone();
      let mut i = 1;
      while i < new_args.len() {
        new_args[i] = inject_epilog_through_control_flow(
          &new_args[i],
          markers,
          inherited,
          reached,
        );
        i += 2;
      }
      Expr::FunctionCall {
        name: name.clone(),
        args: new_args,
      }
    }
    Expr::FunctionCall { name, args }
      if name == "Switch" && args.len() >= 3 =>
    {
      let mut new_args = args.clone();
      let mut i = 2;
      while i < new_args.len() {
        new_args[i] = inject_epilog_through_control_flow(
          &new_args[i],
          markers,
          inherited,
          reached,
        );
        i += 2;
      }
      Expr::FunctionCall {
        name: name.clone(),
        args: new_args,
      }
    }
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "With" | "Module" | "Block")
        && args.len() == 2 =>
    {
      Expr::FunctionCall {
        name: name.clone(),
        args: vec![
          args[0].clone(),
          inject_epilog_through_control_flow(
            &args[1], markers, inherited, reached,
          ),
        ]
        .into(),
      }
    }
    Expr::CompoundExpr(items) if !items.is_empty() => {
      let mut new_items = items.clone();
      let last = new_items.len() - 1;
      new_items[last] = inject_epilog_through_control_flow(
        &new_items[last],
        markers,
        inherited,
        reached,
      );
      Expr::CompoundExpr(new_items)
    }
    Expr::FunctionCall { name, args }
      if !args.is_empty() && wraps_displayed_picture(name) =>
    {
      map_displayed_picture(expr, &mut |picture| {
        inject_epilog_through_control_flow(picture, markers, inherited, reached)
      })
    }
    Expr::FunctionCall { name, args } if accepts_epilog_option(name) => {
      *reached = true;
      with_epilog(name, args, markers, inherited)
    }
    other => other.clone(),
  }
}

/// [`locator_pane_graphic`]'s fallback for a body that evaluates straight
/// to a rendered picture — `Show[…]`, `ContourPlot[…]`, or a `Which`/`If`
/// switching between such plots — rather than staying the symbolic
/// `Graphics[prims, opts]` the primitive-splicing path needs. Re-runs the
/// body once more with the locator markers spliced in as an `Epilog` (see
/// `inject_epilog_through_control_flow`), so they are drawn by the same
/// renderer that drew the rest of the picture, in the same data
/// coordinates. Falls back to the unmarked picture — still far better
/// than the typeset-text fallback `evaluated_wrapper_svg`'s caller uses
/// otherwise — when `body` is not a picture at all, or no graphics call
/// is found to draw the markers on.
fn locator_pane_graphic_via_epilog(
  held: &Expr,
  body: &Expr,
  points: &[Expr],
  appearance: Option<&Expr>,
  enabled: bool,
) -> Option<Expr> {
  if !lays_out_a_graphic(body) {
    return None;
  }
  // A captioned or framed picture (`Labeled[Plot[…], …]`) carries the
  // locators on the picture itself.
  let picture = displayed_picture(body);
  let units = rendered_graphic_units(picture);
  let markers: Vec<Expr> = points
    .iter()
    .enumerate()
    .filter_map(|(i, p)| locator_marker(appearance, i, p, units))
    .map(|m| faded_unless_enabled(m, enabled))
    .collect();
  if markers.is_empty() {
    return Some(body.clone());
  }
  let inherited = rendered_graphic_epilog(picture);
  let markers = Expr::List(markers.into());
  let mut reached = false;
  let augmented = inject_epilog_through_control_flow(
    held,
    &markers,
    inherited.as_ref(),
    &mut reached,
  );
  // No graphics call is in sight in the held body — it is a call of a
  // user-defined function (`LocatorPane[…, graphic[β]]`) or a symbol
  // holding a plot. Draw the markers over the picture it evaluated to,
  // keeping that picture's own `Epilog`.
  let augmented = if reached {
    augmented
  } else {
    map_displayed_picture(body, &mut |picture| {
      with_epilog(
        "Show",
        std::slice::from_ref(picture),
        &markers,
        inherited.as_ref(),
      )
    })
  };
  Some(
    crate::evaluator::evaluate_expr_to_expr(&augmented)
      .unwrap_or_else(|_| body.clone()),
  )
}

/// A string shown through `Text` loses the quotation marks its own
/// OutputForm carries — that is what `Text` asks for. Only a string that
/// would be typeset on its own is affected (directly, or as the content of
/// a `Style`); the parts of a `Row` already render as text.
fn unquoted_display_string(expr: &Expr) -> Expr {
  match expr {
    // A string that spells a symbol with a typeset form of its own (`"E"`,
    // `"Pi"`, `"I"`, `"Null"`) stays a string: as a bare symbol it would be
    // drawn as that symbol's glyph (`ⅇ`, `π`, `ⅈ`, nothing) rather than as
    // the letters the string holds. A string's box is drawn without its
    // quotation marks anyway.
    Expr::String(s)
      if s == "Null"
        || crate::functions::graphics::typeset_constant_glyph(s).is_some() =>
    {
      expr.clone()
    }
    // A string with inline `\!\(\*…\)` boxes is typeset, not printed.
    Expr::String(s) => {
      crate::functions::graphics::inline_box_string_to_box_expr(s).map_or_else(
        || Expr::Identifier(s.clone()),
        |boxes| call1("DisplayForm", boxes),
      )
    }
    Expr::FunctionCall { name, args }
      if name == "Style" && !args.is_empty() =>
    {
      let mut args = args.to_vec();
      args[0] = unquoted_display_string(&args[0]);
      Expr::FunctionCall {
        name: name.clone(),
        args: args.into(),
      }
    }
    other => other.clone(),
  }
}

/// The rows of cells a layout wrapper contributes to a combined grid.
/// `Grid` keeps its own row structure, `Column` stacks, `Row` spreads;
/// rows with no cells (a `{}` spacer row in a `Grid`) are dropped, since
/// the grid engine has nothing to place for them.
fn layout_rows(name: &str, args: &[Expr]) -> Vec<Vec<Expr>> {
  let items: &[Expr] = match args.first() {
    Some(Expr::List(items)) => items,
    _ => return vec![],
  };
  match name {
    "Grid" => items
      .iter()
      .map(|row| match row {
        Expr::List(cells) => cells.iter().map(strip_blank_times).collect(),
        // A row written as an unevaluated product that threads over a list
        // (`"\n" * {cell}`) is the one-cell row `{"\n" * cell}`.
        Expr::FunctionCall { name, .. } if name == "Times" => {
          match &crate::evaluator::evaluate_expr_to_expr(row) {
            Ok(Expr::List(cells)) => {
              cells.iter().map(strip_blank_times).collect()
            }
            _ => vec![row.clone()],
          }
        }
        other => vec![other.clone()],
      })
      .filter(|cells| !cells.is_empty())
      .collect(),
    "Column" => items.iter().map(|c| vec![c.clone()]).collect(),
    // `Row[{a, b, …}, sep]` sets `sep` between neighboring items; a rule in
    // that position is an option (`ImageSize -> …`), not a separator.
    "Row" if args.len() >= 2 && !crate::syntax::is_rule_expr(&args[1]) => {
      let separator =
        crate::functions::graphics::spaced_row_separator(&args[1]);
      let mut cells = Vec::with_capacity(2 * items.len());
      for (i, item) in items.iter().enumerate() {
        if i > 0 {
          cells.push(separator.clone());
        }
        cells.push(item.clone());
      }
      vec![cells]
    }
    _ => vec![items.to_vec()],
  }
}

/// Where a `Column` item sits across the column, as a fraction of the
/// spare width: at the left, unless it is an `Item[…, Alignment -> Center]`
/// (or `Right`, or `{h, v}`).
fn item_horizontal_alignment(item: &Expr) -> f64 {
  let Expr::FunctionCall { name, args } = item else {
    return 0.0;
  };
  if name != "Item" {
    return 0.0;
  }
  let spec = args[1..].iter().find_map(|o| match o {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(k) if k == "Alignment") => {
      Some(replacement.as_ref())
    }
    _ => None,
  });
  let horizontal = match spec {
    Some(Expr::List(pair)) => pair.first(),
    other => other,
  };
  match horizontal {
    Some(Expr::Identifier(h)) if h == "Center" => 0.5,
    Some(Expr::Identifier(h)) if h == "Right" => 1.0,
    _ => 0.0,
  }
}

/// `"\n" * cell` (a newline typed into a layout) draws as `cell`: the
/// blank-string factors only add invisible space.
fn strip_blank_times(cell: &Expr) -> Expr {
  if let Expr::FunctionCall { name, args } = cell
    && name == "Times"
    && args.len() > 1
  {
    let blank = |e: &Expr| matches!(e, Expr::String(s) if s.trim().is_empty());
    let mut others = args.iter().filter(|a| !blank(a));
    if let (Some(only), None) = (others.next(), others.next()) {
      return only.clone();
    }
  }
  cell.clone()
}

/// True if the expression is (or, within nested lists, contains) a `Framed`
/// or `Highlighted` display wrapper.
fn contains_framed_or_highlighted(expr: &Expr) -> bool {
  match expr {
    Expr::FunctionCall { name, .. } => {
      name == "Framed" || name == "Highlighted"
    }
    Expr::List(items) => items.iter().any(contains_framed_or_highlighted),
    _ => false,
  }
}

/// A `Column[…]` / `Row[…]` of text, looked at through the display
/// wrappers (`Pane`, `Text`, `Style`) that merely size or style it. A
/// caption set on one is a laid-out picture too, not a line of echo text.
fn is_text_layout(expr: &Expr) -> bool {
  let mut current = crate::functions::graphics::unwrap_display_wrappers(expr);
  // A `Style[…, directives]` around the layout changes its font only.
  while let Expr::FunctionCall { name, args } = &current
    && crate::functions::graphics::is_style_wrapper(name)
    && !args.is_empty()
  {
    current = crate::functions::graphics::unwrap_display_wrappers(&args[0]);
  }
  matches!(
    current,
    Expr::FunctionCall { ref name, .. } if name == "Column" || name == "Row"
  )
}

/// The composed SVG of `Labeled[graphic, label, pos…]` — the label set
/// beside the picture. `None` when the content is not a picture, so a
/// label on plain text is left to the text renderer. (`Grid`, `Column`
/// and `Row` reach the visual pipeline through passes of their own.)
pub(crate) fn labeled_display_svg(expr: &Expr) -> Option<String> {
  let is_labeled = matches!(expr, Expr::FunctionCall { name, args }
    if name == "Labeled" && args.len() >= 2
      && (is_blank_string(&args[0])
        || lays_out_a_graphic(&args[0])
        || is_text_layout(&args[0])));
  is_labeled.then(|| expr_to_svg(expr))
}

/// Whether `name[args…]` is a `Rotate[expr, θ, …]` that displays as its
/// content turned on the page: a picture rotated by any angle spec
/// `rotate_graphic_svg` understands, or any other displayed expression
/// (text, `Style[…]`, a `Row`/`Column` layout, …) rotated by a numeric
/// angle — a front end shows `Rotate["text", Pi/4]` as the typeset text
/// turned by 45°, not as the source of the call.
pub(crate) fn is_display_rotate(name: &str, args: &[Expr]) -> bool {
  name == "Rotate"
    && args.len() >= 2
    && (lays_out_a_graphic(&args[0])
      || crate::functions::math_ast::try_eval_to_f64(&args[1]).is_some())
}

/// Render `Rotate[g, θ]` / `Rotate[g, θ, {x, y}]` used as a *display*
/// wrapper: the whole picture `g`, rotated by `θ` radians counterclockwise
/// about the center of its own bounding box, or about `{x, y}` (in `g`'s
/// own data coordinates) when a third argument is given.
///
/// When `g` is (or evaluated to) a plain 2-D `Graphics[prims, opts…]`, the
/// rotation is pushed onto `prims` and re-rendered through `graphics_ast`
/// — the same primitive-level `Rotate` a scene inside a `Graphics[{…}]`
/// already implements (`collect_primitives`'s own `"Rotate"` arm), so any
/// angle and any pivot behave identically whether `Rotate` wraps the whole
/// picture or one shape inside it.
///
/// Anything else displayable (`Graphics3D`, `Image`, or a `Graphics` value
/// whose symbolic primitive list was not retained) falls back to rotating
/// the already-rendered SVG about the center of its own canvas; a pivot
/// argument has no meaning there (it names a point in data coordinates
/// this fallback no longer has access to) and is ignored.
pub(crate) fn rotate_graphic_svg(g: &Expr, rest: &[Expr]) -> String {
  let literal_graphics_args = match g {
    Expr::FunctionCall { name, args }
      if name == "Graphics" && !args.is_empty() =>
    {
      Some(args.clone())
    }
    Expr::Graphics {
      is_3d: false,
      structure: Some(structure),
      ..
    } => match structure.as_ref() {
      Expr::FunctionCall { name, args }
        if name == "Graphics" && !args.is_empty() =>
      {
        Some(args.clone())
      }
      _ => None,
    },
    _ => None,
  };
  // A framed or axed picture (a plot) turns as one rigid image, frame and
  // ticks included, and its canvas swaps width and height; rotating only
  // the primitives inside would leave the frame upright, so those go
  // through the rendered-SVG fallback below.
  let literal_graphics_args = literal_graphics_args.filter(|gfx_args| {
    !gfx_args.iter().skip(1).any(|o| match o {
      Expr::Rule {
        pattern,
        replacement,
      } => {
        matches!(pattern.as_ref(), Expr::Identifier(n)
          if n == "Frame" || n == "Axes")
          && !matches!(replacement.as_ref(),
            Expr::Identifier(v) if v == "False" || v == "None")
      }
      _ => false,
    })
  });
  // A picture laid out by its own renderer (a frameless plot pads and sizes
  // its canvas differently from a plain `Graphics` of the same primitives)
  // also turns as its rendered image: re-rendering its primitives would
  // change its size, and `Rotate[plot, Pi]` beside `plot` would no longer
  // line up with it.
  let literal_graphics_args = literal_graphics_args.filter(|gfx_args| {
    let Expr::Graphics { svg, .. } = g else {
      return true;
    };
    match crate::functions::graphics::graphics_ast(gfx_args) {
      Ok(Expr::Graphics { svg: ref plain, .. }) => {
        let (w, h) = crate::functions::graphics::parse_svg_wh(svg);
        let (pw, ph) = crate::functions::graphics::parse_svg_wh(plain);
        (w - pw).abs() < 0.5 && (h - ph).abs() < 0.5
      }
      _ => false,
    }
  });
  if let Some(mut gfx_args) = literal_graphics_args {
    let rotate_args = std::iter::once(gfx_args[0].clone())
      .chain(rest.iter().cloned())
      .collect();
    gfx_args[0] = call("Rotate", rotate_args);
    return match crate::functions::graphics::graphics_ast(&gfx_args) {
      Ok(Expr::Graphics { ref svg, .. }) => svg.clone(),
      _ => String::new(),
    };
  }

  let inner_svg = expr_to_svg(&unquoted_display_string(g));
  let Some(angle) = rest
    .first()
    .and_then(crate::functions::math_ast::try_eval_to_f64)
  else {
    return inner_svg;
  };
  let (w, h) = crate::functions::graphics::parse_svg_wh(&inner_svg);
  if w <= 0.0 || h <= 0.0 {
    return inner_svg;
  }
  // Keep the picture's own root `<svg>` nested inside the rotation: a plot
  // draws in a scaled coordinate system (its `viewBox` is larger than its
  // `width`/`height`), and stripping that root would draw its content at
  // the raw, unscaled coordinates — far outside the rotated canvas.
  let inner = inner_svg
    .find("<svg")
    .map_or(inner_svg.as_str(), |root| &inner_svg[root..]);
  let deg = -angle.to_degrees();
  // The canvas grows to the rotated bounding box, so a quarter turn swaps
  // width and height instead of clipping the picture.
  let (sin, cos) = angle.sin_cos();
  let nw = (w * cos.abs() + h * sin.abs()).max(1.0);
  let nh = (w * sin.abs() + h * cos.abs()).max(1.0);
  let (cx, cy) = (nw / 2.0, nh / 2.0);
  let (ox, oy) = (w / 2.0, h / 2.0);
  format!(
    "<svg width=\"{nw:.0}\" height=\"{nh:.0}\" viewBox=\"0 0 {nw:.0} {nh:.0}\" xmlns=\"http://www.w3.org/2000/svg\">\n<g transform=\"translate({cx:.2} {cy:.2}) rotate({deg:.6}) translate({:.2} {:.2})\">\n{inner}\n</g>\n</svg>",
    -ox, -oy
  )
}

/// The picture behind a wrapper that only shows one once its content
/// evaluates. `None` when it does not, which leaves the call to the arms
/// below — a `Dynamic` whose body errors still prints as itself.
fn evaluated_wrapper_svg(expr: &Expr) -> Option<String> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  match name.as_str() {
    // `Dynamic[expr]` displays the value `expr` has now — a front end
    // shows the content, never the wrapper. (Script-mode *text* output
    // keeps the wrapper, matching wolframscript; this is the picture path,
    // which is what a notebook shows.) Its options (`TrackedSymbols`,
    // `UpdateInterval`, …) only say when the front end refreshes it.
    "Dynamic" if !args.is_empty() => {
      let value = crate::evaluator::evaluate_expr_to_expr(&args[0]).ok()?;
      Some(expr_to_svg(&unquoted_display_string(&value)))
    }
    // `LocatorPane[locators, body, …]` displays `body` with a marker on
    // every locator.
    "LocatorPane" if args.len() >= 2 => {
      let drawn = locator_pane_graphic(args)?;
      Some(expr_to_svg(
        &crate::evaluator::evaluate_expr_to_expr(&drawn).unwrap_or(drawn),
      ))
    }
    _ => None,
  }
}

/// The text of one `Row` item that `wrap_pane_text` can re-flow — a string,
/// possibly under `Style` — with the `Style` directives to put back around
/// the pieces of it. A number is no such text: it cannot break, and it is
/// kept whole so it is drawn as a number (a large one with its digits
/// grouped).
fn pane_row_piece(item: &Expr) -> Option<(String, Option<Vec<Expr>>)> {
  match item {
    Expr::String(s) => Some((s.clone(), None)),
    Expr::FunctionCall { name, args }
      if name == "Style" && !args.is_empty() =>
    {
      let (text, inner) = pane_row_piece(&args[0])?;
      if inner.is_some() {
        return None;
      }
      Some((text, Some(args[1..].to_vec())))
    }
    _ => None,
  }
}

/// The contents of a `Row`'s items when at least one is a `Text[piece]` of
/// text and every other is plain text (a string, possibly under `Style`):
/// the `Text` wrappers dropped, so the row re-flows as one `Text`. `None`
/// for any other list.
fn text_row_pieces(items: &Expr) -> Option<Vec<Expr>> {
  let Expr::List(items) = items else {
    return None;
  };
  let mut any_text = false;
  let pieces = items
    .iter()
    .map(|item| match item {
      Expr::FunctionCall { name, args }
        if name == "Text" && args.len() == 1 =>
      {
        any_text = true;
        text_flow_piece(&args[0])
      }
      piece if pane_row_piece(piece).is_some() => Some(piece.clone()),
      _ => None,
    })
    .collect::<Option<Vec<Expr>>>()?;
  any_text.then_some(pieces)
}

/// The content of a `Text[…]` as a piece of plain text (a string, possibly
/// under `Style`) that re-flows like one: a list, a rule, a number or a
/// symbol (`Text[Style[{"a" -> "b", …}, Bold]]`) is the text it is shown
/// as, its strings unquoted and its rules drawn with an arrow.
fn text_flow_piece(content: &Expr) -> Option<Expr> {
  match content {
    Expr::FunctionCall { name, args }
      if name == "Style" && !args.is_empty() =>
    {
      let mut new_args = vec![text_flow_piece(&args[0])?];
      new_args.extend(args[1..].iter().cloned());
      Some(call("Style", new_args))
    }
    other => shown_plain_text(other).map(Expr::String),
  }
}

/// How a list of strings, rules, numbers and symbols reads as text: strings
/// unquoted, `a -> b` as `a → b` (the arrow held to its sides by no-break
/// spaces, so a line never breaks inside a rule), list items between braces. `None` for
/// anything else.
fn shown_plain_text(expr: &Expr) -> Option<String> {
  match expr {
    Expr::String(s) => Some(s.clone()),
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Identifier(_) => {
      Some(crate::syntax::expr_to_output(expr))
    }
    Expr::List(items) => Some(format!(
      "{{{}}}",
      items
        .iter()
        .map(shown_plain_text)
        .collect::<Option<Vec<_>>>()?
        .join(", ")
    )),
    Expr::Rule {
      pattern,
      replacement,
    } => Some(format!(
      "{}\u{00A0}\u{2192}\u{00A0}{}",
      shown_plain_text(pattern)?,
      shown_plain_text(replacement)?
    )),
    _ => None,
  }
}

/// Whether `item` is text a sized `Row` can re-flow: plain text (a string,
/// possibly under `Style`) or a `Text` of text (see [`text_flow_piece`]).
pub(crate) fn is_flowable_row_text(item: &Expr) -> bool {
  match item {
    Expr::FunctionCall { name, args } if name == "Text" && args.len() == 1 => {
      text_flow_piece(&args[0]).is_some()
    }
    other => pane_row_piece(other).is_some(),
  }
}

/// One unbreakable piece of re-flowed `Pane` text: its source, the columns
/// it takes up, and the `Row` item it came from.
#[derive(Clone)]
struct PaneTextUnit {
  text: String,
  cols: usize,
  idx: usize,
  /// How wide the unit is drawn, in points.
  width: f64,
}

/// Split `text` into the units `wrap_pane_text` lays out: single characters,
/// except that an embedded linear-syntax box (`\!\(\*SubscriptBox[\(d\),
/// \(1\)]\)`) stays whole, counted at the width of the text it shows.
fn pane_text_units(text: &str) -> Vec<(String, usize)> {
  use crate::syntax::{box_escape_closer, box_escape_opener};
  let chars: Vec<char> = text.chars().collect();
  let mut units = Vec::new();
  let mut i = 0;
  while i < chars.len() {
    if let Some(open) = box_escape_opener(&chars, i)
      && let Some(close) = box_escape_closer(&chars, i + open)
    {
      // The closing `\)` is one marker character or a backslash pair.
      let end = if chars[close] == '\\' {
        close + 2
      } else {
        close + 1
      };
      let end = end.min(chars.len());
      let source: String = chars[i..end].iter().collect();
      units.push((source.clone(), linear_syntax_shown_len(&source)));
      i = end;
    } else {
      units.push((chars[i].to_string(), 1));
      i += 1;
    }
  }
  units
}

/// Whether a `Row` item is written out as plain text on its line: a string,
/// a number, a symbol, or a (nested) list of them in braces.
fn is_written_out_atom(expr: &Expr) -> bool {
  match expr {
    Expr::String(s) => !s.contains('\n'),
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(_, _)
    | Expr::Identifier(_) => true,
    Expr::List(items) => items.iter().all(is_written_out_atom),
    _ => false,
  }
}

/// The width in points `expr` is drawn at when it lays out as a picture of
/// its own (a `Column`, a typeset fraction), or `None` for plain text,
/// whose width the caller measures glyph by glyph.
fn drawn_width(expr: &Expr) -> Option<f64> {
  let svg = expr_to_svg(expr);
  if !svg.starts_with("<svg") {
    return None;
  }
  let (w, _) = crate::functions::graphics::parse_svg_wh(&svg);
  (w > 0.0).then_some(w)
}

/// About how many characters a linear-syntax box shows (see
/// [`linear_syntax_shown_text`]).
fn linear_syntax_shown_len(source: &str) -> usize {
  linear_syntax_shown_text(source).chars().count().max(1)
}

/// The characters a linear-syntax box shows: the text of its quoted
/// strings, and the bare text of its `\(…\)` groups, with the escapes, box
/// heads, brackets, separators and the form a `FormBox` names
/// (`TraditionalForm`) left out. A named character (`\[Alpha]`) shows as
/// one glyph.
fn linear_syntax_shown_text(source: &str) -> String {
  let chars: Vec<char> = source.chars().collect();
  let mut shown = String::new();
  let mut quoted = false;
  let mut i = 0;
  while i < chars.len() {
    let c = chars[i];
    // The private-use markers a string holds its escapes as.
    if ('\u{F700}'..='\u{F8FF}').contains(&c) {
      i += 1;
      continue;
    }
    if c == '\\' {
      match chars.get(i + 1) {
        // `\[Name]` is one character.
        Some('[') => {
          let close = chars[i..].iter().position(|&ch| ch == ']');
          shown.push('\u{25A1}');
          i += close.map_or(2, |k| k + 1);
        }
        // An escaped quote or backslash inside a string shows itself.
        Some(&e) if quoted && matches!(e, '"' | '\\') => {
          shown.push(e);
          i += 2;
        }
        // Box escapes (`\(`, `\*`, `\^`, …) show nothing.
        _ => i += 2,
      }
      continue;
    }
    if c == '"' {
      quoted = !quoted;
      i += 1;
      continue;
    }
    if quoted {
      shown.push(c);
      i += 1;
      continue;
    }
    if c.is_ascii_alphabetic() {
      // A box head (`SubscriptBox[`) or the form of a `FormBox` shows
      // nothing.
      let start = i;
      while i < chars.len() && chars[i].is_ascii_alphanumeric() {
        i += 1;
      }
      let word: String = chars[start..i].iter().collect();
      if chars.get(i) != Some(&'[')
        && !matches!(word.as_str(), "TraditionalForm" | "StandardForm")
      {
        shown.push_str(&word);
      }
      continue;
    }
    if !matches!(c, '[' | ']' | ',' | ' ' | '{' | '}') {
      shown.push(c);
    }
    i += 1;
  }
  shown
}

/// A numeric `Pane` size component (`Expr::Integer`/`Expr::Real`). `None`
/// for `Automatic`, `Full`, or anything else that leaves that dimension
/// unconstrained, so a size like `{400, Automatic}` is left for the
/// unconstrained pass-through rather than clipped against a made-up bound.
/// A `Pane[text, {w, h}]` breaks its text into lines that fit the width
/// rather than running it off the edge. `content` is a `Row` of strings
/// (optionally under `Text` and `Style`); it is re-flowed into a `Column`
/// of lines whose length follows the font size, keeping the `Style`.
/// `Row[{…}]` with each run of neighboring plain strings joined into one
/// string, so the row is set as continuous text rather than item by item.
fn merged_text_runs(row: &Expr) -> Expr {
  let Expr::FunctionCall { args, .. } = row else {
    return row.clone();
  };
  let Some(Expr::List(items)) = args.first() else {
    return row.clone();
  };
  let mut pieces: Vec<Expr> = Vec::with_capacity(items.len());
  for item in items {
    match (pieces.last_mut(), item) {
      (Some(Expr::String(run)), Expr::String(s)) => run.push_str(s),
      _ => pieces.push(item.clone()),
    }
  }
  match pieces.len() {
    1 => pieces.remove(0),
    _ => call1("Row", Expr::List(pieces.into())),
  }
}

pub(crate) fn wrap_pane_text(
  content: &Expr,
  width: f64,
  font_size: f64,
) -> Option<Expr> {
  wrap_pane_text_at(content, width, font_size, None, false, false)
}

/// The margin a layout keeps left of the label of a plate-less button.
const BUTTON_LABEL_MARGIN: f64 = 6.0;

/// The room a `Grid` cell keeps beside its text, left and right together.
const GRID_CELL_PADDING: f64 = 6.0;

/// Whether `Grid[args…]` has a single column that leaves its width to its
/// cells (no `ItemSize`), at least one of them text under a hover wrapper
/// or in a plate-less button.
fn is_one_column_grid_of_wrapped_text(args: &[Expr]) -> bool {
  let holds_wrapper = |cell: &Expr| {
    matches!(crate::functions::graphics::strip_style_wrappers(cell),
      Expr::FunctionCall { name, args }
        if crate::functions::graphics::is_hover_wrapper(name)
          || (name == "Button"
            && crate::functions::graphics::is_plateless_button(args)))
  };
  let Some(Expr::List(rows)) = args.first() else {
    return false;
  };
  let one_column = rows
    .iter()
    .all(|r| matches!(r, Expr::List(cells) if cells.len() == 1));
  one_column
    && rows
      .iter()
      .any(|r| matches!(r, Expr::List(cells) if holds_wrapper(&cells[0])))
    && !args[1..].iter().any(|o| {
      matches!(o, Expr::Rule { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Identifier(k) if k == "ItemSize"))
    })
}

/// One item of a stacked layout (a `Column`, a one-column `Grid`) or the
/// content of a display wrapper re-flowed to `width`, breaking at spaces
/// only: a piece of text on its own flows as the `Row` of it. `None` for an
/// item that fits, is no text or holds a word wider than `width`.
fn wrap_pane_item(
  item: &Expr,
  width: f64,
  font_size: f64,
  family: Option<&str>,
  proportional: bool,
) -> Option<Expr> {
  let row;
  let content = if pane_row_piece(item).is_some() {
    row = call1("Row", Expr::List(vec![item.clone()].into()));
    &row
  } else {
    item
  };
  wrap_pane_text_at(content, width, font_size, family, true, proportional)
}

/// `wrap_pane_text`, which with `whole_words` gives up (`None`) rather than
/// break a word too long for a line in two. `family` is the `FontFamily`
/// an enclosing `Style` sets (`None`: the monospace default). With
/// `proportional` the text is measured glyph by glyph in the proportional
/// text face (it sits under a `Text[…]`) rather than at the monospace
/// advance.
fn wrap_pane_text_at(
  content: &Expr,
  width: f64,
  font_size: f64,
  family: Option<&str>,
  whole_words: bool,
  proportional: bool,
) -> Option<Expr> {
  // A list of typeset matrices re-flows as the row of its items between
  // braces.
  if let Expr::List(_) = content
    && let Some(row) =
      crate::functions::graphics::list_with_grids_as_row(content)
  {
    return wrap_pane_text_at(
      &row,
      width,
      font_size,
      family,
      whole_words,
      proportional,
    );
  }
  // A bare string re-flows as the one-piece `Row` of it.
  if let Expr::String(_) = content {
    return wrap_pane_text_at(
      &call1("Row", Expr::List(vec![content.clone()].into())),
      width,
      font_size,
      family,
      whole_words,
      proportional,
    );
  }
  let Expr::FunctionCall { name, args } = content else {
    return None;
  };
  match name.as_str() {
    "Style" if !args.is_empty() => {
      let size = style_font_size(&args[1..]).unwrap_or(font_size);
      let own_family = style_font_family(&args[1..]);
      let inner = wrap_pane_text_at(
        &args[0],
        width,
        size,
        own_family.as_deref().or(family),
        whole_words,
        proportional,
      )?;
      // A `LineSpacing` or `TextAlignment` lays out the lines of one text,
      // which a `Column` of separate items knows nothing of: the broken
      // lines stay one `Row` with hard line breaks, whose text flow
      // honors both.
      let lays_out_lines = args[1..].iter().any(|d| {
        matches!(d, Expr::Rule { pattern, .. }
          if matches!(pattern.as_ref(), Expr::Identifier(k)
            if k == "LineSpacing" || k == "TextAlignment"))
      });
      let inner = match lines_as_flowed_row(&inner) {
        Some(row) if lays_out_lines => row,
        _ => inner,
      };
      let mut new_args = vec![inner];
      new_args.extend(args[1..].iter().cloned());
      Some(call("Style", new_args))
    }
    // `Text[…]` sets its lines in the proportional text face: they are
    // measured in it, and each line keeps the `Text` so it is drawn in it.
    "Text" if args.len() == 1 => {
      wrap_pane_text_at(&args[0], width, font_size, family, whole_words, true)
        .map(|lines| text_display_lines(&lines))
    }
    // `TraditionalForm` only changes how math in the text is typeset; the
    // re-flowed lines keep it.
    "TraditionalForm" if args.len() == 1 => Some(call1(
      "TraditionalForm",
      wrap_pane_text_at(
        &args[0],
        width,
        font_size,
        family,
        whole_words,
        proportional,
      )?,
    )),
    // A `Column` of prose re-flows item by item: each line of text (a
    // `Row` of strings, or one string under `Style`) breaks at the width
    // on its own, at spaces only, and items that are no text (or hold a
    // word wider than the pane) are kept as they are.
    "Column" if !args.is_empty() => {
      let Expr::List(items) = &args[0] else {
        return None;
      };
      let mut changed = false;
      let wrapped: Vec<Expr> = items
        .iter()
        .map(|item| {
          let flowed =
            wrap_pane_item(item, width, font_size, family, proportional);
          changed |= flowed.is_some();
          flowed.unwrap_or_else(|| item.clone())
        })
        .collect();
      if !changed {
        return None;
      }
      let mut new_args = vec![Expr::List(wrapped.into())];
      new_args.extend(args[1..].iter().cloned());
      Some(call("Column", new_args))
    }
    // The cells of a one-column `Grid` share the full width like the items
    // of a `Column`. A grid of plain text, of several columns or one that
    // sizes its own items is fitted as a table instead (see
    // `grid_wrapped_to_pane_width`), which looks inside no hover wrapper
    // and no button.
    "Grid" if is_one_column_grid_of_wrapped_text(args) => {
      let Expr::List(rows) = &args[0] else {
        return None;
      };
      let mut changed = false;
      let wrapped: Vec<Expr> = rows
        .iter()
        .map(|row| {
          let Expr::List(cells) = row else {
            return row.clone();
          };
          match wrap_pane_item(
            &cells[0],
            width - GRID_CELL_PADDING,
            font_size,
            family,
            proportional,
          ) {
            Some(lines) => {
              changed = true;
              Expr::List(vec![lines].into())
            }
            None => row.clone(),
          }
        })
        .collect();
      if !changed {
        return None;
      }
      let mut new_args = vec![Expr::List(wrapped.into())];
      new_args.extend(args[1..].iter().cloned());
      Some(call("Grid", new_args))
    }
    // `Tooltip[content, tip]` (and the other hover wrappers) shows only its
    // content, which re-flows under the wrapper.
    _ if crate::functions::graphics::is_hover_wrapper(name)
      && !args.is_empty() =>
    {
      let mut new_args = vec![wrap_pane_item(
        &args[0],
        width,
        font_size,
        family,
        proportional,
      )?];
      new_args.extend(args[1..].iter().cloned());
      Some(call(name, new_args))
    }
    // A `Button` without a plate shows only its label, set in the
    // proportional text face beside the margin of the layout it sits in.
    "Button" if crate::functions::graphics::is_plateless_button(args) => {
      let line_width = (width - BUTTON_LABEL_MARGIN)
        / crate::functions::graphics::drawn_text_spread(&args[0]);
      // A word too long for a line of its own is broken only when no
      // breaking between words will do.
      let label = [true, false].into_iter().find_map(|whole_words| {
        let row = call1("Row", Expr::List(vec![args[0].clone()].into()));
        let content = if pane_row_piece(&args[0]).is_some() {
          &row
        } else {
          &args[0]
        };
        wrap_pane_text_at(
          content,
          line_width,
          font_size,
          family,
          whole_words,
          true,
        )
      })?;
      let mut new_args = vec![label];
      new_args.extend(args[1..].iter().cloned());
      Some(call("Button", new_args))
    }
    // An inner size-less `Pane` (e.g. a `Switch` branch under a sized outer
    // `Pane[Text[…], {w, h}]`) is looked through; its options are kept.
    "Pane" if !args.is_empty() => {
      let inner = wrap_pane_text_at(
        &args[0],
        width,
        font_size,
        family,
        whole_words,
        proportional,
      )?;
      let mut new_args = vec![inner];
      new_args.extend(args[1..].iter().cloned());
      Some(call("Pane", new_args))
    }
    // A `Framed` box re-flows its content in the room its margins and
    // border leave inside the width.
    "Framed" if !args.is_empty() => {
      let (left, right, _, _) = crate::functions::graphics::framed_margins(
        &args[1..],
        crate::functions::graphics::FRAMED_DEFAULT_MARGIN,
      );
      let inner = wrap_pane_text_at(
        &args[0],
        width - left - right - 2.0,
        font_size,
        family,
        whole_words,
        proportional,
      )?;
      let mut new_args = vec![inner];
      new_args.extend(args[1..].iter().cloned());
      Some(call("Framed", new_args))
    }
    // `Labeled[body, label]` / `Labeled[body, label, Top | Bottom]` stacks
    // its caption over or under the body, which re-flows across the whole
    // width.
    "Labeled"
      if args.len() == 2
        || (args.len() == 3
          && matches!(&args[2], Expr::Identifier(p) if p == "Top" || p == "Bottom")) =>
    {
      let inner = wrap_pane_text_at(
        &args[0],
        width,
        font_size,
        family,
        whole_words,
        proportional,
      )?;
      let mut new_args = vec![inner];
      new_args.extend(args[1..].iter().cloned());
      Some(call("Labeled", new_args))
    }
    // `Row[{e1, e2, …}, sep]` displays the items with `sep` between them,
    // so it re-flows as the one-argument `Row[{e1, sep, e2, sep, …}]`. An
    // operator separator (`"→"`, `"="`) keeps the spacing the row is drawn
    // with, so the lines are measured as wide as they are set and break
    // after it.
    "Row" if args.len() == 2 => {
      let Expr::List(items) = &args[0] else {
        return None;
      };
      let separator =
        crate::functions::graphics::spaced_row_separator(&args[1]);
      let mut joined = Vec::with_capacity(items.len() * 2);
      for (i, item) in items.iter().enumerate() {
        if i > 0 {
          joined.push(separator.clone());
        }
        joined.push(item.clone());
      }
      let joined = call1("Row", Expr::List(joined.into()));
      if let Some(lines) = wrap_pane_text_at(
        &joined,
        width,
        font_size,
        family,
        whole_words,
        proportional,
      ) {
        return Some(lines);
      }
      // The text fits on one line, but the row is drawn item by item, each
      // set apart from the next, which can take more room than the width.
      // It is then set as one line of its text runs, which fits, as the
      // front end fits it, rather than running past the edge.
      let drawn = if proportional {
        drawn_width(&call1("Text", content.clone()))
      } else {
        drawn_width(content)
      }?;
      (drawn > width + 0.5).then(|| {
        call1("Column", Expr::List(vec![merged_text_runs(&joined)].into()))
      })
    }
    // A `Row` of nothing but `Button`s (a strip of choices generated from
    // a list) breaks between buttons: the ones that do not fit the width
    // move onto further lines, as the items of a row do in a notebook.
    "Row"
      if args.len() == 1
        && matches!(&args[0], Expr::List(items)
          if items.len() > 1 && items.iter().all(|i| matches!(i,
            Expr::FunctionCall { name, args } if name == "Button" && args.len() >= 2))) =>
    {
      let Expr::List(items) = &args[0] else {
        return None;
      };
      let mut lines: Vec<Vec<Expr>> = vec![Vec::new()];
      let mut used = 0.0;
      for item in items {
        let Expr::FunctionCall { args: bargs, .. } = item else {
          return None;
        };
        let (w, _) = crate::functions::graphics::parse_svg_wh(
          &crate::functions::graphics::button_svg(bargs),
        );
        if used + w > width && used > 0.0 {
          lines.push(Vec::new());
          used = 0.0;
        }
        used += w;
        lines.last_mut()?.push(item.clone());
      }
      if lines.len() < 2 {
        return None;
      }
      Some(call(
        "Column",
        vec![Expr::List(
          lines
            .into_iter()
            .map(|line| call1("Row", Expr::List(line.into())))
            .collect::<Vec<_>>()
            .into(),
        )],
      ))
    }
    // A `Row` of `Text[…]` pieces (and bare strings between them, such as
    // a trailing `"\n"`) is set in the text face as a whole: it re-flows
    // as the `Text` of the `Row` of the pieces' contents.
    "Row"
      if args.len() == 1
        && let Some(pieces) = text_row_pieces(&args[0]) =>
    {
      wrap_pane_text_at(
        &call1("Text", call1("Row", Expr::List(pieces.into()))),
        width,
        font_size,
        family,
        whole_words,
        proportional,
      )
    }
    "Row" if args.len() == 1 => {
      let Expr::List(items) = &args[0] else {
        return None;
      };
      // Every unit of text (a character, or a whole embedded `\!\(…\)`
      // box, which must not be split) remembers which item (and so which
      // `Style`) it came from, so the styling survives the re-flow.
      //
      // An item that is no plain text (a `Superscript`, a nested `Row`, …)
      // is one unbreakable unit as wide as it displays, kept as it is. A
      // product with a line-breaking string factor flows factor by factor,
      // and `Null` shows nothing. A row of nothing but such items has no
      // text to re-flow.
      let items: Vec<Expr> = items
        .iter()
        .flat_map(|i| {
          crate::functions::graphics::times_flow_factors(i)
            .unwrap_or_else(|| vec![i.clone()])
        })
        .filter(|i| !matches!(i, Expr::Identifier(n) if n == "Null"))
        .collect();
      let mut styles: Vec<Option<Vec<Expr>>> = Vec::new();
      let mut atoms: Vec<Option<Expr>> = Vec::new();
      let mut atom_px: Vec<Option<f64>> = Vec::new();
      let mut units: Vec<PaneTextUnit> = Vec::new();
      for item in &items {
        let idx = styles.len();
        if let Some((text, directives)) = pane_row_piece(item) {
          atom_px.push(None);
          styles.push(directives);
          atoms.push(None);
          units.extend(pane_text_units(&text).into_iter().map(
            |(text, cols)| PaneTextUnit {
              text,
              cols,
              idx,
              width: 0.0,
            },
          ));
        } else {
          let cols = crate::functions::graphics::estimate_display_width(item)
            .ceil() as usize;
          // A typeset matrix or table is as wide as its drawn grid (at its
          // own `Style` size), which its source text says nothing about.
          atom_px.push(
            crate::functions::graphics::is_typeset_grid_item(item)
              .then(|| {
                crate::functions::graphics::parse_svg_wh(&expr_to_svg(item)).0
              })
              .filter(|w| *w > 0.0),
          );
          styles.push(None);
          atoms.push(Some(item.clone()));
          units.push(PaneTextUnit {
            text: String::new(),
            cols: cols.max(1),
            idx,
            width: 0.0,
          });
        }
      }
      if atoms.iter().all(Option::is_some) {
        return None;
      }
      // The line holds as many glyphs as fit at its largest font size
      // (a piece's own `Style` size, else the surrounding one). A piece of
      // white space alone (a trailing `"\n"`) draws no glyph to size.
      let line_size = styles
        .iter()
        .zip(&items)
        .filter(|(_, item)| {
          pane_row_piece(item)
            .is_none_or(|(text, _)| !text.trim().is_empty() || text.is_empty())
        })
        .map(|(d, _)| {
          d.as_deref().and_then(style_font_size).unwrap_or(font_size)
        })
        .fold(0.0_f64, f64::max);
      let line_size = if line_size > 0.0 {
        line_size
      } else {
        font_size
      };
      let mono = line_size * crate::functions::graphics::MONO_ADVANCE;
      let per_line = ((width / mono).floor() as usize).max(1);
      // A line holds `per_line` monospace columns. Text in a proportional
      // `FontFamily` (`"Times"`) advances each glyph by its own, mostly
      // narrower, width instead, so more of it fits.
      // Text under `Text[…]` is set in the proportional text face, so a
      // line holds the pane's width of its glyphs.
      let capacity = if proportional {
        width.max(mono)
      } else {
        per_line as f64 * mono
      };
      // Text beside a number (or another item kept whole) is drawn item by
      // item in the exported text face, each item as wide as it is there.
      let set_item_by_item = proportional && atoms.iter().any(Option::is_some);
      let drawn_text_width = |markup: &str| {
        (crate::functions::plot_padding::exported_text_extent(markup, 1.0).1
          + crate::functions::plot_padding::tspan_shift_em(markup))
          * line_size
      };
      for u in &mut units {
        // A number, a symbol or a flat list of them is written out as text
        // on the line, so under `Text[…]` it is as wide as its glyphs in
        // the proportional text face, like the strings beside it.
        if proportional
          && atom_px[u.idx].is_none()
          && let Some(atom) = atoms[u.idx].as_ref()
          && is_written_out_atom(atom)
        {
          // An arbitrary-precision real shows the digits of its precision,
          // not the full mantissa and backtick marker of its OutputForm.
          // (The markup holds the gaps between the digit groups of a long
          // number.)
          u.width =
            drawn_text_width(&crate::functions::graphics::expr_to_svg_markup(
              &crate::to_display_precision(atom),
            ));
          continue;
        }
        // An item that is no plain text is as wide as it is drawn: a
        // typeset grid, fraction or column is much narrower than the
        // characters of its expression. Under `Text[…]` it is drawn in the
        // proportional text face (`{-1/2, 3/2}` with its fractions set
        // there), so it is measured that way too.
        if let Some(px) = atom_px[u.idx].or_else(|| {
          let atom = atoms[u.idx].as_ref()?;
          if proportional {
            drawn_width(&call1("Text", atom.clone()))
              .or_else(|| drawn_width(atom))
          } else {
            drawn_width(atom)
          }
        }) {
          u.width = px;
          continue;
        }
        // An inline box (`\!\(…\)`) under `Text[…]` is as wide as the
        // glyphs it shows in the proportional text face.
        if proportional
          && atoms[u.idx].is_none()
          && u.text.chars().count() != u.cols
        {
          u.width = linear_syntax_shown_text(&u.text)
            .chars()
            .map(crate::functions::plot_padding::char_width_em)
            .sum::<f64>()
            * line_size;
          continue;
        }
        if proportional
          && atoms[u.idx].is_none()
          && u.text.chars().count() == u.cols
        {
          let advance = if set_item_by_item {
            crate::functions::plot_padding::atkinson_width_em
          } else {
            crate::functions::plot_padding::char_width_em
          };
          u.width = u.text.chars().map(advance).sum::<f64>() * line_size;
          continue;
        }
        let piece_family = styles[u.idx]
          .as_deref()
          .and_then(style_font_family)
          .or_else(|| family.map(str::to_string))
          .filter(|f| !crate::functions::graphics::is_monospace_font_family(f));
        u.width = match (&atoms[u.idx], piece_family) {
          (None, Some(f)) if u.text.chars().count() == 1 => {
            let size = styles[u.idx]
              .as_deref()
              .and_then(style_font_size)
              .unwrap_or(font_size);
            u.text
              .chars()
              .map(crate::functions::plot_padding::char_width_em)
              .sum::<f64>()
              * size
              * crate::functions::graphics::proportional_family_scale(&f)
          }
          _ => u.cols as f64 * mono,
        };
      }
      let is_newline = |u: &PaneTextUnit| u.text == "\n";
      // A blank at the end of the text draws nothing that could overflow.
      let total: f64 = units
        .iter()
        .rev()
        .skip_while(|u| u.text == " ")
        .map(|u| u.width)
        .sum();
      if total <= capacity + 1e-9 && !units.iter().any(is_newline) {
        return None;
      }
      let mut lines: Vec<Vec<PaneTextUnit>> = Vec::new();
      for hard in units.split(is_newline) {
        let mut rest = hard;
        loop {
          // The longest run of units that fits on the line.
          let mut used = 0.0;
          let mut fit = 0;
          for u in rest {
            if used + u.width > capacity + 1e-9 {
              break;
            }
            used += u.width;
            fit += 1;
          }
          // Blanks at the end of the text take no line of their own.
          if rest[fit..].iter().all(|u| u.text == " ") {
            lines.push(rest[..fit].to_vec());
            break;
          }
          // The FrontEnd breaks a row between its items before it breaks
          // inside one: when the text item the line runs out in starts on
          // this line and fits on a line of its own, the line ends before
          // it.
          let overflow_idx = rest[fit].idx;
          let item_start =
            rest[..fit].iter().rposition(|u| u.idx != overflow_idx);
          // A separator (`", "`) the line runs out at stays on the line it
          // follows.
          let starts_with_separator = rest[fit]
            .text
            .chars()
            .next()
            .is_some_and(|c| c.is_whitespace() || ",;:.!?)".contains(c));
          if let Some(prev) = item_start
            && atoms[overflow_idx].is_none()
            && !starts_with_separator
          {
            let start = prev + 1;
            let item_width: f64 = rest[start..]
              .iter()
              .take_while(|u| u.idx == overflow_idx)
              .map(|u| u.width)
              .sum();
            if start > 0 && item_width <= capacity + 1e-9 {
              // The line ends before the item, without trailing blanks.
              let mut end = start;
              while end > 0 && rest[end - 1].text == " " {
                end -= 1;
              }
              lines.push(rest[..end].to_vec());
              rest = &rest[start..];
              continue;
            }
          }
          // Break at the last space that fits, else mid-word.
          match rest[..=fit].iter().rposition(|u| u.text == " ") {
            Some(p) if p > 0 => {
              lines.push(rest[..p].to_vec());
              rest = &rest[p + 1..];
            }
            _ if whole_words => return None,
            _ => {
              let n = fit.max(1);
              lines.push(rest[..n].to_vec());
              rest = &rest[n..];
            }
          }
        }
      }
      let style_key = |d: &Option<Vec<Expr>>| {
        d.as_ref().map(|d| {
          d.iter()
            .map(crate::syntax::expr_to_input_form)
            .collect::<Vec<_>>()
        })
      };
      let rows: Vec<Expr> = lines
        .iter()
        .map(|line| {
          let mut pieces: Vec<Expr> = Vec::new();
          let mut i = 0;
          while i < line.len() {
            let idx = line[i].idx;
            // Neighboring text items in the same style (the items and
            // separators of a `Row[list, sep]`) form one run, so the line
            // is set as one string rather than many abutting pieces.
            let same_text = |u: &&PaneTextUnit| {
              u.idx == idx
                || (atoms[idx].is_none()
                  && atoms[u.idx].is_none()
                  && style_key(&styles[u.idx]) == style_key(&styles[idx]))
            };
            let run: Vec<&PaneTextUnit> =
              line[i..].iter().take_while(same_text).collect();
            i += run.len();
            if let Some(atom) = &atoms[idx] {
              pieces.push(atom.clone());
              continue;
            }
            let text =
              Expr::String(run.iter().map(|u| u.text.as_str()).collect());
            pieces.push(match &styles[idx] {
              Some(d) => {
                let mut a = vec![text];
                a.extend(d.iter().cloned());
                call("Style", a)
              }
              None => text,
            });
          }
          match pieces.len() {
            0 => Expr::String(" ".to_string()),
            1 => pieces.remove(0),
            _ => call1("Row", Expr::List(pieces.into())),
          }
        })
        .collect();
      Some(call1("Column", Expr::List(rows.into())))
    }
    _ => None,
  }
}

/// The `Column[{line, …}]` of lines `wrap_pane_text` broke a `Row` into,
/// restated as the one `Row` of their pieces with a `"\n"` item between
/// two lines. `None` for anything but such a one-argument `Column`.
fn lines_as_flowed_row(lines: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = lines else {
    return None;
  };
  let [Expr::List(rows)] = &args[..] else {
    return None;
  };
  if name != "Column" {
    return None;
  }
  let mut pieces: Vec<Expr> = Vec::new();
  for (i, row) in rows.iter().enumerate() {
    if i > 0 {
      pieces.push(Expr::String("\n".to_string()));
    }
    match row {
      // A blank line holds nothing between its two breaks.
      Expr::String(s) if s == " " => {}
      Expr::FunctionCall { name, args }
        if name == "Row"
          && args.len() == 1
          && matches!(&args[0], Expr::List(_)) =>
      {
        if let Expr::List(items) = &args[0] {
          pieces.extend(items.iter().cloned());
        }
      }
      piece => pieces.push(piece.clone()),
    }
  }
  Some(call1("Row", Expr::List(pieces.into())))
}

/// Mark the lines `wrap_pane_text` broke a `Text[…]` into as `Text`
/// displays, looking through the `Column`s and `Style`s that hold them, so
/// each is drawn in the proportional text face it was measured in.
fn text_display_lines(lines: &Expr) -> Expr {
  match lines {
    // A `Style` around a `Column` of lines is pushed onto each line, so
    // every line stays `Text[Style[line, …]]` as the source wrote it: a
    // weight or slant set outside a `Text` is reset by it, so
    // `Style[Column[{Text[…]}], Bold]` would draw the lines plain.
    Expr::FunctionCall { name, args }
      if name == "Style"
        && args.len() >= 2
        && matches!(args.first(), Some(Expr::FunctionCall { name, args: c })
          if name == "Column" && matches!(c.first(), Some(Expr::List(_)))) =>
    {
      let Expr::FunctionCall { args: col, .. } = &args[0] else {
        unreachable!()
      };
      let Expr::List(items) = &col[0] else {
        unreachable!()
      };
      let styled: Vec<Expr> = items
        .iter()
        .map(|item| {
          let mut style_args = vec![item.clone()];
          style_args.extend(args[1..].iter().cloned());
          text_display_lines(&call("Style", style_args))
        })
        .collect();
      let mut col_args = vec![Expr::List(styled.into())];
      col_args.extend(col[1..].iter().cloned());
      call("Column", col_args)
    }
    // A styled line (a `Row` of hard-broken lines, see
    // `lines_as_flowed_row`, or one piece of text) is one text: the `Text`
    // goes around the style, so its weight and slant reach the text.
    Expr::FunctionCall { name, args }
      if name == "Style"
        && !matches!(args.first(), Some(Expr::FunctionCall { name, .. })
          if matches!(name.as_str(), "Column" | "TraditionalForm" | "Style")) =>
    {
      call1("Text", lines.clone())
    }
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Column" | "Style" | "TraditionalForm")
        && !args.is_empty() =>
    {
      let mut args = args.to_vec();
      args[0] = match (name.as_str(), &args[0]) {
        ("Column", Expr::List(items)) => Expr::List(
          items
            .iter()
            .map(text_display_lines)
            .collect::<Vec<_>>()
            .into(),
        ),
        ("Column", other) => other.clone(),
        (_, inner) => text_display_lines(inner),
      };
      call(name, args)
    }
    other => call1("Text", other.clone()),
  }
}

/// A pane filled with a table/column/row layout (`Text@Grid[…]`, the common
/// way a Demonstration puts prose and data in a tab), looking through the
/// `Text`/`Pane`/`Panel` wrappers around it.
fn is_tabular_layout(expr: &Expr) -> bool {
  let mut layout = expr;
  while let Expr::FunctionCall { name, args } = layout
    && matches!(name.as_str(), "Text" | "Pane" | "Panel")
    && !args.is_empty()
  {
    layout = &args[0];
  }
  matches!(layout, Expr::FunctionCall { name, args }
    if matches!(name.as_str(), "Grid" | "Column" | "Row") && !args.is_empty())
}

/// The `FontFamily` a `Style` directive list sets, if any.
fn style_font_family(directives: &[Expr]) -> Option<String> {
  directives.iter().find_map(|d| match d {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(&**pattern, Expr::Identifier(n) if n == "FontFamily") => {
      match &**replacement {
        Expr::String(f) => Some(f.clone()),
        _ => None,
      }
    }
    _ => None,
  })
}

/// The font size a `Style` directive list sets, if any.
fn style_font_size(directives: &[Expr]) -> Option<f64> {
  directives.iter().find_map(|d| match d {
    Expr::Integer(n) => Some(*n as f64),
    Expr::Real(r) => Some(*r),
    // A directive list (`Style[text, {11, Bold}]`) holds the size too.
    Expr::List(items) => style_font_size(items),
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(&**pattern, Expr::Identifier(n) if n == "FontSize") => {
      match &**replacement {
        Expr::Integer(n) => Some(*n as f64),
        Expr::Real(r) => Some(*r),
        _ => None,
      }
    }
    _ => None,
  })
}

/// Where a `Pane`'s content sits in its fixed box, as the fraction of the
/// spare width / height left before it: `Alignment -> {Center, Center}`
/// gives `(0.5, 0.5)`. A lone horizontal keyword (`Alignment -> Center`)
/// pins the content to the top. `None` when the Pane states no
/// `Alignment`: its content then keeps its natural canvas.
/// The `ImageMargins` `[left, right, bottom, top]` of a `Pane[content,
/// opts…]` with the arguments left once the option is taken out; `None`
/// when the pane has no margins to draw.
fn pane_image_margins(args: &[Expr]) -> Option<([f64; 4], Vec<Expr>)> {
  let mut margins = None;
  let mut rest = vec![args.first()?.clone()];
  for arg in &args[1..] {
    match arg {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } if matches!(&**pattern, Expr::Identifier(n) if n == "ImageMargins") => {
        margins = crate::functions::plot::parse_image_padding(replacement);
      }
      _ => rest.push(arg.clone()),
    }
  }
  margins
    .filter(|m| m.iter().any(|v| *v > 0.0))
    .map(|m| (m, rest))
}

pub(crate) fn pane_alignment(options: &[Expr]) -> Option<(f64, f64)> {
  let fraction = |e: &Expr| match e {
    Expr::Identifier(n) => match n.as_str() {
      "Center" => Some(0.5),
      "Right" | "Bottom" => Some(1.0),
      "Left" | "Top" => Some(0.0),
      _ => None,
    },
    _ => None,
  };
  for opt in options {
    let Expr::Rule {
      pattern,
      replacement,
    } = opt
    else {
      continue;
    };
    if !matches!(&**pattern, Expr::Identifier(n) if n == "Alignment") {
      continue;
    }
    return Some(match &**replacement {
      Expr::List(pair) if pair.len() == 2 => (
        fraction(&pair[0]).unwrap_or(0.0),
        fraction(&pair[1]).unwrap_or(0.0),
      ),
      // `{h}` gives the horizontal alignment alone; the vertical one keeps
      // its default (`Top`).
      Expr::List(single) if single.len() == 1 => {
        (fraction(&single[0]).unwrap_or(0.0), 0.0)
      }
      // A lone `Center` centers on both axes; `Top`/`Bottom` place
      // vertically and `Left`/`Right` horizontally.
      Expr::Identifier(n) if n == "Center" => (0.5, 0.5),
      Expr::Identifier(n) if n == "Top" || n == "Bottom" => {
        (0.0, fraction(replacement).unwrap_or(0.0))
      }
      single => (fraction(single).unwrap_or(0.0), 0.0),
    });
  }
  None
}

/// What a `Pane` does with content larger than its box: `Scrollbars -> …`
/// keeps it at its own size behind scrollbars, `ImageSizeAction ->
/// "ShrinkToFit"` scales it down to fit, `ImageSizeAction -> "ResizeToFit"`
/// scales it up or down to fit, and otherwise it is clipped.
pub(crate) fn pane_overflow(
  options: &[Expr],
) -> crate::functions::graphics::PaneOverflow {
  use crate::functions::graphics::{PaneOverflow, ScrollbarMode};
  // Both `name -> value` and `name :> value` set an option.
  let option =
    |name: &str| crate::functions::graphics::option_value(options, name);
  let mode = |e: &Expr| match e {
    Expr::Identifier(n) if n == "True" => ScrollbarMode::Always,
    Expr::Identifier(n) if n == "Automatic" => ScrollbarMode::WhenNeeded,
    _ => ScrollbarMode::Never,
  };
  // `Scrollbars -> {horizontal, vertical}` sets the two bars apart.
  let (horizontal, vertical) = match option("Scrollbars") {
    Some(Expr::List(bars)) if bars.len() == 2 => {
      (mode(&bars[0]), mode(&bars[1]))
    }
    Some(both) => (mode(both), mode(both)),
    None => (ScrollbarMode::Never, ScrollbarMode::Never),
  };
  if horizontal != ScrollbarMode::Never || vertical != ScrollbarMode::Never {
    return PaneOverflow::Scroll {
      horizontal,
      vertical,
    };
  }
  match option("ImageSizeAction") {
    Some(Expr::String(s)) if s == "ShrinkToFit" => PaneOverflow::ShrinkToFit,
    Some(Expr::String(s)) if s == "ResizeToFit" => PaneOverflow::ResizeToFit,
    _ => PaneOverflow::Clip,
  }
}

/// The width at which the text of a `Pane[text, {w, h}, ImageSizeAction ->
/// "ResizeToFit"]` breaks into lines. The FrontEnd scales the text as a
/// whole to fit the box, and the lines are broken at the width the box has
/// at that scale, so the largest scale is sought at which the text, broken
/// to `w / scale`, is still no taller than `h` once scaled. `None` for any other
/// Pane, or content that does not break into lines.
fn resize_to_fit_wrap_width(args: &[Expr], w: f64, h: f64) -> Option<f64> {
  if pane_overflow(&args[1..])
    != crate::functions::graphics::PaneOverflow::ResizeToFit
    || w <= 0.0
    || h <= 0.0
  {
    return None;
  }
  // Text that needs no break at a width is laid out as it is.
  wrap_pane_text(&args[0], w / 64.0, 14.0)?;
  let fits = |scale: f64| -> Option<bool> {
    let svg = match wrap_pane_text(&args[0], w / scale, 14.0) {
      Some(lines) => expr_to_svg(&lines),
      None => expr_to_svg(&args[0]),
    };
    if !svg.starts_with("<svg") {
      return None;
    }
    // The lines are as wide as the wrap width (give or take the text's
    // own margins, which the final scaling to the box absorbs), so the
    // height of the broken text decides whether the scale fits.
    let (_, nh) = crate::functions::graphics::parse_svg_wh(&svg);
    Some(nh * scale <= h + 0.5)
  };
  let (mut lo, mut hi) = (1.0 / 64.0, 64.0);
  if !fits(lo)? {
    return None;
  }
  if fits(hi)? {
    return Some(w / hi);
  }
  for _ in 0..24 {
    let mid = (lo * hi).sqrt();
    if fits(mid)? {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  Some(w / lo)
}

/// The `{width, height}` of a `Pane[content, {w, h}]` or
/// `Pane[content, ImageSize -> {w, h}]` call.
pub(crate) fn pane_fixed_size(args: &[Expr]) -> Option<Vec<Expr>> {
  let pair = |e: &Expr| match e {
    Expr::List(size) if size.len() == 2 => Some(size.to_vec()),
    _ => None,
  };
  if let Some(size) = args.get(1).and_then(pair) {
    return Some(size);
  }
  args.iter().skip(1).find_map(|opt| match opt {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(&**pattern, Expr::Identifier(n) if n == "ImageSize") => {
      pair(replacement)
    }
    _ => None,
  })
}

/// The width of a `Pane[content, w]` or `Pane[content, ImageSize -> w]`
/// call that sets a width alone (its height follows its content).
pub(crate) fn pane_width_only(args: &[Expr]) -> Option<f64> {
  if let Some(w) = args.get(1).and_then(pane_size_component) {
    return Some(w).filter(|w| *w > 0.0);
  }
  args.iter().skip(1).find_map(|opt| match opt {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(&**pattern, Expr::Identifier(n) if n == "ImageSize") => {
      pane_size_component(replacement).filter(|w| *w > 0.0)
    }
    _ => None,
  })
}

/// One dimension of a `Pane` size, in points: an explicit number, or one of
/// the named box sizes. The FrontEnd sizes a box (`Pane[text, Medium]`)
/// half as wide as a `Graphics` of the same named size, so `Medium` wraps
/// text at 180 points rather than a picture's 360.
pub(crate) fn pane_size_component(expr: &Expr) -> Option<f64> {
  match expr {
    Expr::Integer(n) => Some(*n as f64),
    Expr::Real(r) => Some(*r),
    Expr::Identifier(name) => match name.as_str() {
      "Tiny" => Some(50.0),
      "Small" => Some(90.0),
      "Medium" => Some(180.0),
      "Large" => Some(288.0),
      _ => None,
    },
    _ => None,
  }
}

/// Whether `expr` is a box the FrontEnd lays out in two dimensions rather
/// than prints as a line of source: a display box, a `Pane`, a layout or a
/// picture.
fn is_layout_box(expr: &Expr) -> bool {
  is_display_box(expr)
    || lays_out_a_graphic(expr)
    || matches!(expr, Expr::FunctionCall { name, args }
      if !args.is_empty()
        && (name == "Pane" || LAYOUT_HEADS.contains(&name.as_str())))
}

/// Whether `expr` is a sum, product or power with a framed or stacked box
/// (`Framed`, `Panel`, `Column`, `Grid`) somewhere among its operands.
fn math_with_layout_operand(expr: &Expr) -> bool {
  fn holds_layout_box(e: &Expr) -> bool {
    matches!(e, Expr::FunctionCall { name, args }
      if !args.is_empty()
        && matches!(name.as_str(), "Framed" | "Panel" | "Column" | "Grid"))
      || match e {
        Expr::FunctionCall { name, args }
          if matches!(name.as_str(), "Plus" | "Times" | "Power") =>
        {
          args.iter().any(holds_layout_box)
        }
        _ => false,
      }
  }
  matches!(expr, Expr::FunctionCall { name, args }
    if matches!(name.as_str(), "Plus" | "Times" | "Power")
      && args.iter().any(holds_layout_box))
}

/// The factors of a product that holds a layout box (`Text[…] Pane[…]`, two
/// expressions written one after the other with no separator), which the
/// FrontEnd typesets side by side with a space between them: a `Row` of
/// them, or — when they do not fit the page width together — a `Column` of
/// the `Row`s they break into. `None` for any other expression.
pub(crate) fn display_box_product_flow(expr: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "Times" || args.len() < 2 || !args.iter().any(is_layout_box) {
    return None;
  }
  // A quotient (a factor raised to a power) is set as its fraction.
  if args.iter().any(|f| {
    matches!(f, Expr::BinaryOp { .. })
      || matches!(f, Expr::FunctionCall { name, .. } if name == "Power")
  }) {
    return None;
  }
  let space = str_expr(" ");
  let (space_width, _) =
    crate::functions::graphics::parse_svg_wh(&expr_to_svg(&space));
  let max_width = crate::functions::container_layout::max_line_width();
  let mut lines: Vec<Vec<Expr>> = vec![Vec::new()];
  let mut used = 0.0;
  for factor in args {
    let (width, _) =
      crate::functions::graphics::parse_svg_wh(&expr_to_svg(factor));
    if used > 0.0 && used + space_width + width > max_width {
      lines.push(Vec::new());
      used = 0.0;
    }
    if let Some(line) = lines.last_mut() {
      if !line.is_empty() {
        line.push(space.clone());
        used += space_width;
      }
      line.push(factor.clone());
    }
    used += width;
  }
  let mut rows: Vec<Expr> = lines
    .into_iter()
    .map(|line| call1("Row", Expr::List(line.into())))
    .collect();
  if rows.len() == 1 {
    return rows.pop();
  }
  Some(call1("Column", Expr::List(rows.into())))
}

/// A `Framed[…]` / `Panel[…]` / `Text[…]` call: a display box the FrontEnd
/// typesets rather than prints, so a `Rule` between them is drawn as the
/// boxes around an arrow.
fn is_display_box(expr: &Expr) -> bool {
  matches!(expr, Expr::FunctionCall { name, args }
    if matches!(name.as_str(), "Framed" | "Panel" | "Text") && !args.is_empty())
}

/// Whether the `lines` a sized `Pane` broke its `content` into are drawn as
/// a `Column` that insets them from the pane's edges. A `Column` the content
/// already is keeps the inset it has in any pane.
pub(crate) fn pane_lines_are_inset(content: &Expr, lines: &Expr) -> bool {
  !pane_content_is_column(content)
    && crate::functions::graphics::is_inset_text_column(lines)
}

/// The lines a sized `Pane` broke its text into follow the pane's
/// horizontal `Alignment`: `Alignment -> Center` (or `{Center, Top}`)
/// centers every line in the pane, `Right` sets them flush right.
///
/// A `Column` the pane's `content` already is keeps its own item
/// alignment (`Left` by default): the pane only places the column as a
/// whole, so re-flowing one of its items must not re-align the others.
pub(crate) fn align_pane_lines(
  content: &Expr,
  lines: Expr,
  alignment: Option<(f64, f64)>,
) -> Expr {
  if pane_content_is_column(content) {
    return lines;
  }
  let anchor = match alignment {
    Some((0.5, _)) => "Center",
    Some((1.0, _)) => "Right",
    _ => return lines,
  };
  match &lines {
    Expr::FunctionCall { name, args }
      if name == "Column" && args.len() == 1 =>
    {
      call(
        "Column",
        vec![args[0].clone(), Expr::Identifier(anchor.to_string())],
      )
    }
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Style" | "TraditionalForm")
        && !args.is_empty() =>
    {
      let mut new_args = args.to_vec();
      new_args[0] = align_pane_lines(content, args[0].clone(), alignment);
      call(name.as_str(), new_args)
    }
    _ => lines,
  }
}

/// `Style[TraditionalForm[Style[layout, inner…]], outer…]` — a styled
/// layout put in `TraditionalForm` and styled again (as `Text[…]` does with
/// its text face) — is the layout styled by both: `TraditionalForm[Style[
/// layout, outer…, inner…]]`, the nearer directives last so they win.
/// `None` for anything else.
fn traditional_style_merged(expr: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "Style" || args.len() < 2 {
    return None;
  }
  let Expr::FunctionCall {
    name: form,
    args: form_args,
  } = &args[0]
  else {
    return None;
  };
  if form != "TraditionalForm" || form_args.len() != 1 {
    return None;
  }
  let Expr::FunctionCall {
    name: style,
    args: inner,
  } = &form_args[0]
  else {
    return None;
  };
  if style != "Style"
    || inner.len() < 2
    || !matches!(&inner[0], Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Grid" | "TextGrid" | "Column" | "Row")
        && matches!(args.first(), Some(Expr::List(_))))
  {
    return None;
  }
  let directives = std::iter::once(inner[0].clone())
    .chain(args[1..].iter().cloned())
    .chain(inner[1..].iter().cloned())
    .collect();
  Some(call1("TraditionalForm", call("Style", directives)))
}

/// `Style[Style[layout, inner…], outer…]` around a `Row`, `Column`, `Grid`
/// or `TextGrid` as the one `Style[layout, outer…, inner…]` it amounts to,
/// the nearer directives last so they win: the layout then typesets its
/// items (a stacked fraction in a row) as it does under a single `Style`.
/// `None` for any other expression, and when the inner `Style` names a
/// style (`Style[…, "Section"]`), which must stay its first directive.
fn nested_layout_style_merged(expr: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "Style" || args.len() < 2 {
    return None;
  }
  let Expr::FunctionCall {
    name: style,
    args: inner,
  } = &args[0]
  else {
    return None;
  };
  if style != "Style"
    || inner.len() < 2
    || inner[1..].iter().any(|d| matches!(d, Expr::String(_)))
    || !matches!(&inner[0], Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Grid" | "TextGrid" | "Column" | "Row")
        && matches!(args.first(), Some(Expr::List(_))))
  {
    return None;
  }
  let directives = std::iter::once(inner[0].clone())
    .chain(args[1..].iter().cloned())
    .chain(inner[1..].iter().cloned())
    .collect();
  Some(call("Style", directives))
}

/// Whether pane content is a `Column` of its own, looking through the
/// `Style`/`Text`/`TraditionalForm`/`Pane` wrappers `wrap_pane_text`
/// re-flows through.
fn pane_content_is_column(content: &Expr) -> bool {
  match content {
    Expr::FunctionCall { name, args } if !args.is_empty() => {
      match name.as_str() {
        "Column" => true,
        "Style" | "Text" | "TraditionalForm" | "Pane" => {
          pane_content_is_column(&args[0])
        }
        _ => false,
      }
    }
    _ => false,
  }
}

/// The SVG `Export`/`ExportString` writes for `expr`: its typeset math has
/// upright single-letter symbols, unlike the same math drawn inside a
/// picture or exported as a raster image.
fn export_svg(expr: &Expr) -> String {
  crate::functions::graphics::with_export_upright_letters(true, || {
    expr_to_svg(expr)
  })
}

thread_local! {
  /// Set while [`expr_to_svg`] draws an expression whose user `Format`
  /// definitions it has already applied, so its recursive calls on the
  /// parts do not apply them again.
  static USER_FORMATS_APPLIED: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
}

pub(crate) fn expr_to_svg(expr: &Expr) -> String {
  // A typeset display shows each part with a user's `Format[…]`
  // definition for StandardForm as what that definition makes of it,
  // wherever it sits in the expression.
  if !USER_FORMATS_APPLIED.get()
    && crate::evaluator::assignment::FORMAT_VALUES
      .with(|m| !m.borrow().is_empty())
  {
    let formatted =
      super::complex_and_special::apply_format_top_down(expr, "StandardForm");
    let outer = USER_FORMATS_APPLIED.replace(true);
    let svg = expr_to_svg(&formatted);
    USER_FORMATS_APPLIED.set(outer);
    return svg;
  }
  // `StyleForm` is displayed exactly as `Style`.
  match crate::functions::graphics::style_forms_as_style(expr) {
    Some(styled) => styled_expr_to_svg(&styled),
    None => styled_expr_to_svg(expr),
  }
}

/// The drawing of a `Pane`'s `content`. A magnified text layout
/// (`Magnify[Grid[…], s]`) gets a canvas of the size it is shown at: its own,
/// scaled one marks a picture, which a pane too small for it shrinks to fit
/// rather than cuts off.
fn pane_content_svg(content: &Expr) -> String {
  let svg = expr_to_svg(content);
  let is_magnified_layout = matches!(
    crate::functions::graphics::strip_style_wrappers(content),
    Expr::FunctionCall { name, .. } if name == "Magnify"
  ) && !lays_out_a_graphic(content);
  if !is_magnified_layout || !svg.starts_with("<svg") {
    return svg;
  }
  let (w, h) = crate::functions::graphics::parse_svg_wh(&svg);
  crate::functions::graphics::resize_svg_root(&svg, w, h)
}

/// Whether `expr` is a `Pane[content, …]`, possibly under further
/// `Style[…, directives…]` wrappers: the directives of each level are merged
/// onto the pane's content.
fn is_styled_pane(expr: &Expr) -> bool {
  match expr {
    Expr::FunctionCall { name, args } if name == "Pane" => !args.is_empty(),
    Expr::FunctionCall { name, args }
      if name == "Style" && !args.is_empty() =>
    {
      is_styled_pane(&args[0])
    }
    _ => false,
  }
}

/// [`expr_to_svg`] for an expression whose `StyleForm`s are already
/// respelled as `Style`.
fn styled_expr_to_svg(expr: &Expr) -> String {
  // A `Graphics3D[…]` still in its symbolic form is drawn as the picture
  // it evaluates to.
  if let Expr::FunctionCall { name, args } = expr
    && name == "Graphics3D"
    && !args.is_empty()
    && let Ok(picture @ Expr::Graphics { is_3d: true, .. }) =
      crate::functions::plot3d::render_graphics3d_call(expr.clone())
  {
    return expr_to_svg(&picture);
  }
  // A list of typeset matrices sets each in two dimensions between the
  // braces, not as the source text of the list.
  if let Some(row) = crate::functions::graphics::list_with_grids_as_row(expr) {
    return expr_to_svg(&row);
  }
  if let Some(svg) = evaluated_wrapper_svg(expr) {
    return svg;
  }
  if let Some(merged) = traditional_style_merged(expr) {
    return expr_to_svg(&merged);
  }
  if let Some(merged) = nested_layout_style_merged(expr) {
    return expr_to_svg(&merged);
  }
  // A text `Row[…, ImageSize -> w]` is a paragraph `w` points wide, its
  // text flowing across the items and wrapping at that width.
  if let Some(paragraph) =
    crate::functions::graphics::fixed_width_row_cell(expr, false)
  {
    return expr_to_svg(&paragraph);
  }
  // A volume is drawn as its perspective volume rendering.
  if matches!(expr, Expr::FunctionCall { name, .. } if name == "Image3D")
    && let Some(image) =
      crate::functions::image_ast::image3d_projection_image(expr)
  {
    let svg = expr_to_svg(&image);
    return match (
      crate::functions::image_ast::image3d_axes_svg(expr),
      svg.rfind("</svg>"),
    ) {
      (Some(axes), Some(end)) => format!("{}{axes}</svg>", &svg[..end]),
      _ => svg,
    };
  }
  // A color directive is typeset as its swatch, on its own and as an
  // item of a layout alike.
  if let Some(color) = crate::functions::graphics::displayed_color(expr) {
    return crate::functions::graphics::color_swatch_svg(&color);
  }
  // A sound is drawn as the sound box a notebook shows for it — a play
  // button and the waveform — on its own as much as inside a layout, not
  // as the source text of its samples.
  if matches!(expr, Expr::FunctionCall { name, .. } if name == "Sound")
    && let Some(svg) = crate::functions::sound::sound_svg(expr)
  {
    return svg;
  }
  // A product with a display box among its factors is typeset as the
  // factors side by side, flowing onto further lines at the page width.
  if let Some(flow) = display_box_product_flow(expr) {
    return expr_to_svg(&flow);
  }
  match expr {
    // `TextGrid[…]` is effectively `Text[Grid[…]]`: its cells are set in
    // the proportional text face, so a column of `-1`s is only as wide as
    // that face's narrow minus and digit rather than two monospace advances.
    Expr::FunctionCall { name, args }
      if name == "TextGrid" && !args.is_empty() =>
    {
      expr_to_svg(&call1("Text", call("Grid", args.to_vec())))
    }
    // `picture -> picture` is typeset as the pictures around an arrow.
    Expr::Rule {
      pattern,
      replacement,
    } if lays_out_a_graphic(expr)
      || is_display_box(pattern)
      || is_display_box(replacement) =>
    {
      expr_to_svg(&call1(
        "Row",
        Expr::List(
          vec![
            (**pattern).clone(),
            str_expr("\u{2192}"),
            (**replacement).clone(),
          ]
          .into(),
        ),
      ))
    }
    // Inside a list, `Grid`, `Row`, … an automatically sized picture is
    // drawn again at the container's reduced size.
    Expr::Graphics { svg: svg_data, .. } => {
      crate::functions::graphics::with_export_upright_letters(false, || {
        crate::functions::container_layout::cell_graphic_svg(expr)
      })
      .unwrap_or_else(|| svg_data.clone())
    }
    // `Button[label, action, …]` draws as its button, not its source.
    Expr::FunctionCall { name, args }
      if name == "Button" && args.len() >= 2 =>
    {
      crate::functions::graphics::button_svg(args)
    }
    // `Checkbox[value, …]` (or `Checkbox[Dynamic[var], …]`) draws as its
    // box, ticked when the value is the "on" one, not as its source.
    Expr::FunctionCall { name, args }
      if name == "Checkbox" && !args.is_empty() =>
    {
      crate::functions::graphics::checkbox_cell_svg(args)
    }
    // `Style[Button[label, action, …], directives…]` (a button inside
    // styled text) is still its button, the directives styling the label.
    // Nested `Style`s (a layout's `BaseStyle` inside a styled grid) all
    // reach the label, the innermost directives last so that they win.
    Expr::FunctionCall { name, .. }
      if name == "Style"
        && let Some(button_args) =
          crate::functions::graphics::styled_button_args(expr) =>
    {
      crate::functions::graphics::button_svg(&button_args)
    }
    // `TogglerBar[Dynamic[var], choices]` draws as its row of toggle
    // plates.
    Expr::FunctionCall { name, args }
      if name == "TogglerBar"
        && args.len() >= 2
        && crate::functions::graphics::togglerbar_svg(args).is_some() =>
    {
      crate::functions::graphics::togglerbar_svg(args).unwrap_or_default()
    }
    // `PaneSelector[{v1 -> e1, …}, sel, default]` displays only the pane
    // whose key matches `sel`, so exporting one exports that pane.
    Expr::FunctionCall { name, args }
      if name == "PaneSelector" && args.len() >= 2 =>
    {
      expr_to_svg(&crate::functions::graphics::selected_pane_content(args))
    }
    // `Pane[content, opts…]` only constrains its content's size; the
    // FrontEnd displays the content, so exporting one exports what it
    // wraps. (The notebook display pipeline already unwraps it — without
    // this, `Export[…, Pane[graphic]]` wrote the expression as text.)
    // `Deploy` is the same: it only makes its content non-selectable.
    //
    // A `Pane[content, {width, height}]` fixed-size box is the exception:
    // the FrontEnd reserves exactly that area and clips content that
    // doesn't fit (there is no scrollbar in a static export), so leaving
    // the content at its natural size here would draw it past the box the
    // rest of the layout already sized around — a Demonstration's guess
    // panel overflowing into a sliver of raw markup below it.
    Expr::FunctionCall { name, args }
      if (name == "Pane" || name == "Deploy") && !args.is_empty() =>
    {
      // `Pane[content, …, ImageMargins -> m]`: the pane keeps its own box
      // and sits inside blank margins around it.
      if name == "Pane"
        && let Some((margins, rest)) = pane_image_margins(args)
      {
        return crate::functions::graphics::with_image_margins(
          expr_to_svg(&call("Pane", rest)),
          margins,
        );
      }
      // `Pane[content, BaseStyle -> directives]` sets its content in those
      // directives, the way a `Framed` or `Panel` with a `BaseStyle` does.
      // A `Background` among them fills the whole pane box.
      if name == "Pane"
        && let Some(styled) =
          crate::functions::graphics::frame_base_styled_args(args)
      {
        return crate::functions::graphics::with_pane_base_style_background(
          expr_to_svg(&call("Pane", styled)),
          &args[1..],
        );
      }
      let pane_size = pane_fixed_size(args);
      // A grid in a Pane of known width sizes its `ItemSize -> Scaled[f]`
      // columns at that fraction of the pane's width.
      if name == "Pane" {
        let pane_w = match pane_size.as_ref() {
          Some(size) => pane_size_component(&size[0]),
          None => pane_width_only(args),
        };
        if let Some(w) = pane_w.filter(|w| *w > 0.0)
          && crate::functions::container_layout::scaled_item_basis() != Some(w)
        {
          return crate::functions::container_layout::with_scaled_item_basis(
            Some(w),
            || expr_to_svg(expr),
          );
        }
      }
      // A fixed `{width, height}` Pane is a layout box of its own: an
      // automatically sized picture in it is laid out against the box (and
      // shrunk to fit it), not at the reduced size of the list, `Grid` or
      // `Column` the Pane sits in.
      if name == "Pane"
        && pane_size.is_some()
        && crate::functions::container_layout::image_size_multiplier() < 1.0
      {
        return crate::functions::container_layout::with_image_size_multiplier(
          1.0,
          || expr_to_svg(expr),
        );
      }
      let wrapped = match (name.as_str(), pane_size.as_ref()) {
        ("Pane", Some(size)) => pane_size_component(&size[0])
          .map(|w| {
            pane_size_component(&size[1])
              .and_then(|h| resize_to_fit_wrap_width(args, w, h))
              .unwrap_or(w)
          })
          .and_then(|w| wrap_pane_text(&args[0], w, 14.0))
          .map(|lines| {
            align_pane_lines(&args[0], lines, pane_alignment(&args[1..]))
          }),
        _ => None,
      };
      let flush_lines = wrapped
        .as_ref()
        .is_some_and(|lines| pane_lines_are_inset(&args[0], lines));
      // A list in a grid or column wider than the pane breaks into lines
      // that fit it.
      let wrapped =
        wrapped.or_else(|| match (name.as_str(), pane_size.as_ref()) {
          ("Pane", Some(size)) => {
            crate::functions::graphics::wrap_wide_grid_text(
              &args[0],
              pane_size_component(&size[0])?,
              &|c| crate::functions::graphics::parse_svg_wh(&expr_to_svg(c)).0,
            )
          }
          _ => None,
        });
      // A table wider than the pane, each cell of which fits, wraps the
      // text of its widest column.
      let wrapped =
        wrapped.or_else(|| match (name.as_str(), pane_size.as_ref()) {
          ("Pane", Some(size)) => {
            let w = pane_size_component(&size[0])?;
            let natural =
              crate::functions::graphics::parse_svg_wh(&expr_to_svg(&args[0]))
                .0;
            (natural > w + 0.5)
              .then(|| {
                crate::functions::graphics::grid_wrapped_to_pane_width(
                  &args[0],
                  w,
                  natural - w,
                )
              })
              .flatten()
          }
          _ => None,
        });
      // A grid wider than the pane squeezes its automatically sized
      // pictures to fit. Behind scrollbars the content keeps its own size.
      let squeeze_size = pane_size.as_ref().filter(|_| {
        !matches!(
          pane_overflow(&args[1..]),
          crate::functions::graphics::PaneOverflow::Scroll { .. }
        )
      });
      let wrapped = wrapped.or_else(|| match (name.as_str(), squeeze_size) {
        ("Pane", Some(size)) => {
          let w = pane_size_component(&size[0])?;
          crate::functions::graphics::fit_grid_to_pane_width(
            &args[0],
            w,
            &|c| crate::functions::graphics::parse_svg_wh(&expr_to_svg(c)).0,
          )
        }
        _ => None,
      });
      // An automatically sized tree wider than the pane is squeezed to fit.
      let wrapped = wrapped.or_else(|| match (name.as_str(), squeeze_size) {
        ("Pane", Some(size)) => {
          let w = pane_size_component(&size[0])?;
          crate::functions::graphics::fit_tree_to_pane_width(
            &args[0],
            w,
            &|c| crate::functions::graphics::parse_svg_wh(&expr_to_svg(c)).0,
          )
        }
        _ => None,
      });
      // A plot with `ImageSize -> Full | Scaled[s]` sizes itself from the
      // pane.
      let wrapped = wrapped.or_else(|| match (name.as_str(), squeeze_size) {
        ("Pane", Some(size)) => crate::functions::graphics::size_plot_to_pane(
          &args[0],
          pane_size_component(&size[0])?,
          pane_size_component(&size[1])?,
        ),
        _ => None,
      });
      // A width alone also breaks the text cells of a grid inside the pane
      // (a long list next to pictures) into lines that fit it.
      if name == "Pane"
        && pane_size.is_none()
        && let Some(w) = pane_width_only(args)
        && let Some(grid) =
          crate::functions::graphics::wrap_wide_grid_text(&args[0], w, &|c| {
            crate::functions::graphics::parse_svg_wh(&expr_to_svg(c)).0
          })
      {
        let mut new_args = args.to_vec();
        new_args[0] = grid;
        return expr_to_svg(&call("Pane", new_args));
      }
      // `Pane[text, w]` / `Pane[text, ImageSize -> w]`: a width alone sets
      // the box `w` wide with its text wrapped there, as tall as the lines
      // it takes. A line that cannot break is cut off at the edge. A table
      // wider than the pane wraps the text of its widest column to fit, as
      // it does in a `{width, height}` pane.
      if name == "Pane"
        && pane_size.is_none()
        && let Some(w) = pane_width_only(args)
        && !lays_out_a_graphic(&args[0])
      {
        let wrapped = wrap_pane_text(&args[0], w, 14.0).or_else(|| {
          let natural =
            crate::functions::graphics::parse_svg_wh(&expr_to_svg(&args[0])).0;
          (natural > w + 0.5)
            .then(|| {
              crate::functions::graphics::grid_wrapped_to_pane_width(
                &args[0],
                w,
                natural - w,
              )
            })
            .flatten()
        });
        let inner_svg = pane_content_svg(wrapped.as_ref().unwrap_or(&args[0]));
        if inner_svg.starts_with("<svg") {
          let inner_svg = if wrapped
            .as_ref()
            .is_some_and(|lines| pane_lines_are_inset(&args[0], lines))
          {
            crate::functions::graphics::without_text_column_inset(&inner_svg)
          } else {
            inner_svg
          };
          let (_, h) = crate::functions::graphics::parse_svg_wh(&inner_svg);
          return crate::functions::graphics::clip_svg_to_pane_box(
            &inner_svg,
            w,
            h,
            pane_alignment(&args[1..]),
            false,
            pane_overflow(&args[1..]),
          );
        }
        return inner_svg;
      }
      // A list of pictures breaks into lines at the pane's width rather
      // than the page's.
      let pane_width = match (name.as_str(), pane_size.as_ref()) {
        ("Pane", Some(size)) => pane_size_component(&size[0]),
        ("Pane", None) => pane_width_only(args),
        _ => None,
      }
      .filter(|_| wrapped.is_none() && is_graphics_list(&args[0]));
      let inner_svg = match pane_width {
        Some(w) => {
          crate::functions::container_layout::with_line_width_limit(w, || {
            expr_to_svg(&args[0])
          })
        }
        None => pane_content_svg(wrapped.as_ref().unwrap_or(&args[0])),
      };
      let inner_svg = if flush_lines && inner_svg.starts_with("<svg") {
        crate::functions::graphics::without_text_column_inset(&inner_svg)
      } else {
        inner_svg
      };
      match (name.as_str(), pane_size.as_ref()) {
        ("Pane", Some(size)) => {
          match (pane_size_component(&size[0]), pane_size_component(&size[1])) {
            (Some(w), Some(h)) => {
              crate::functions::graphics::clip_svg_to_pane_box(
                &inner_svg,
                w,
                h,
                pane_alignment(&args[1..]),
                crate::functions::graphics::pane_picture_is_auto_sized(
                  wrapped.as_ref().unwrap_or(&args[0]),
                ),
                pane_overflow(&args[1..]),
              )
            }
            _ => inner_svg,
          }
        }
        // A width alone also fixes the box of a layout holding pictures:
        // the pane is `w` wide (cutting off what runs past it) and as tall
        // as its content, however narrow the content is.
        ("Pane", None) => match pane_width_only(args) {
          Some(w) if w > 0.0 && inner_svg.starts_with("<svg") => {
            let (_, h) = crate::functions::graphics::parse_svg_wh(&inner_svg);
            crate::functions::graphics::clip_svg_to_pane_box(
              &inner_svg,
              w,
              h,
              pane_alignment(&args[1..]),
              false,
              pane_overflow(&args[1..]),
            )
          }
          _ => inner_svg,
        },
        _ => inner_svg,
      }
    }
    // `Item[expr, opts…]` is a layout cell; the options place it and what
    // it displays is `expr`.
    Expr::FunctionCall { name, args } if name == "Item" && !args.is_empty() => {
      expr_to_svg(&args[0])
    }
    // A `PopupMenu[x, items, …]` (`x` a value or `Dynamic[var]`) shows the
    // item it holds, as a menu plate, rather than its source text. Styling
    // around it (`Style[…, 14]`, `Text[…]`, as a styled `Column` pushes
    // onto each of its items) does not turn the menu into text.
    _ if is_popup_menu_item(expr) => {
      let mut inner = expr;
      while let Expr::FunctionCall { name, args } = inner
        && matches!(name.as_str(), "Style" | "Text")
        && !args.is_empty()
      {
        inner = &args[0];
      }
      let Expr::FunctionCall { args, .. } = inner else {
        unreachable!("guarded by is_popup_menu_item")
      };
      crate::functions::graphics::popup_menu_cell_svg(args)
    }
    // `Tooltip[content]` and `Tooltip[content, tip]` display their
    // content; the tip only appears on hover, so it has no place in a
    // static export. (Without this arm a
    // Demonstration's `GraphicsGrid` of tooltipped plots, or a column of
    // tooltipped buttons, was set as the source text of each `Tooltip`.)
    // `EventHandler[content, rules…]` likewise displays its content; the
    // rules only wait for input.
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Tooltip" | "EventHandler")
        && !args.is_empty() =>
    {
      expr_to_svg(&args[0])
    }
    // `OpenerView[{label, content}, open]` is its label beside a
    // disclosure triangle, above the content while it is open.
    Expr::FunctionCall { name, args }
      if name == "OpenerView"
        && let Some(shown) =
          crate::functions::graphics::opener_view_shown(args) =>
    {
      expr_to_svg(&shown)
    }
    // `TabView[{…}, sel]` displays only the pane `sel` selects. Reaching
    // here means the `TabView` sits inside a layout that is being drawn, so
    // a pane of plain text or numbers is set as a cell too instead of
    // leaving the symbolic `TabView[…]` source in the picture.
    Expr::FunctionCall { name, args }
      if name == "TabView"
        && let Some(content) = crate::tabview_selected_content(args) =>
    {
      // A pane sizes its content itself: its pictures are not reduced by
      // the layout the `TabView` sits in.
      crate::functions::container_layout::with_image_size_multiplier(
        1.0,
        || expr_to_svg(&content),
      )
    }
    // `ClickPane[expr, …]` displays `expr`. What it adds is a click
    // handler, which the picture itself does not carry — this is how a
    // Demonstration lets you draw on a grid.
    Expr::FunctionCall { name, args }
      if name == "ClickPane" && args.len() >= 2 =>
    {
      expr_to_svg(
        &crate::evaluator::evaluate_expr_to_expr(&args[0])
          .unwrap_or_else(|_| args[0].clone()),
      )
    }
    // `Rotate[g, θ]` / `Rotate[g, θ, {x, y}]` used as a *display* wrapper
    // (as opposed to a primitive inside a `Graphics[{…}]` scene) rotates
    // the whole picture `g` — the shape an animated Demonstration's
    // `Manipulate` body evaluates to for a spinning picture, e.g.
    // `Rotate[Graphics[…], 2 Pi t]`.
    Expr::FunctionCall { name, args } if is_display_rotate(name, args) => {
      rotate_graphic_svg(&args[0], &args[1..])
    }
    // A `Frameless` `Button[picture, …]` is just its picture; the action is
    // inert in a static rendering.
    Expr::FunctionCall { name, args }
      if name == "Button"
        && args.len() >= 2
        && is_frameless_button(&args[2..])
        && lays_out_a_graphic(&args[0]) =>
    {
      expr_to_svg(&args[0])
    }
    // `Magnify[expr]` / `Magnify[expr, s]` shows `expr` scaled by `s` (1 by
    // default). Without this arm a Demonstration's caption such as
    // `Labeled[plot, Magnify[Text[…], 1.3], Right]` was set as the source
    // text of the `Magnify` call, one enormous line beside the plot.
    Expr::FunctionCall { name, args }
      if name == "Magnify" && (args.len() == 1 || args.len() == 2) =>
    {
      // An image is drawn again at the magnified size rather than having
      // its finished document (which starts with an XML declaration)
      // resized.
      if let Some(image) = crate::functions::image_ast::magnified_image(expr) {
        return expr_to_svg(&image);
      }
      let inner = expr_to_svg(&unquoted_display_string(&args[0]));
      let factor = args
        .get(1)
        .and_then(crate::functions::math_ast::try_eval_to_f64)
        .filter(|f| *f > 0.0)
        .unwrap_or(1.0);
      scale_svg_size(&inner, factor)
    }
    // Outside a `Graphics`, `Text[expr]` only asks for `expr` to be shown
    // in text rather than mathematical form — it contributes no box of its
    // own, so export what it holds. (In a `Grid` cell this is the
    // difference between the typeset row and the string `Text[Row[…]]`.)
    // `Style[Text[expr], d…]` shows the styled `expr` as text, just like
    // `Text[Style[expr, d…]]`.
    Expr::FunctionCall { name, args }
      if name == "Style"
        && args.len() >= 2
        && matches!(&args[0], Expr::FunctionCall { name: t, args: inner }
          if t == "Text" && inner.len() == 1) =>
    {
      let Expr::FunctionCall { args: inner, .. } = &args[0] else {
        unreachable!()
      };
      let mut styled = vec![inner[0].clone()];
      styled.extend(args[1..].iter().cloned());
      expr_to_svg(&call1("Text", call("Style", styled)))
    }
    // Text is set in the proportional text face rather than the monospace
    // output face, so `Text[Row[{"Depth = ", x, " m"}]]` reads as prose; a
    // `FontFamily` given inside still wins, as the innermost style does.
    // Math inside text is set one script level down, so its fractions
    // are drawn at the reduced size of a nested one.
    Expr::FunctionCall { name, args } if name == "Text" && args.len() == 1 => {
      crate::functions::graphics::with_inline_text_math(|| {
        crate::functions::graphics::with_text_display_grids(|| {
          expr_to_svg(&crate::functions::graphics::text_display_face(
            &unquoted_display_string(&args[0]),
          ))
        })
      })
    }
    // `Style[TraditionalForm[Text[expr]], 16]`: the `Text` display face
    // holds for everything it contains, whatever styling or form wrappers
    // sit around it, so it is hoisted outside them and the wrappers style
    // the text it shows.
    _ if let Some(hoisted) =
      crate::functions::graphics::hoist_text_display(expr) =>
    {
      expr_to_svg(&hoisted)
    }
    // `Style[TraditionalForm[Style[Grid[…], 24]], directives…]` — what
    // `Text[TraditionalForm[Style[layout, …]]]` becomes: the form applies
    // to the items of the styled layout, and the outer directives style
    // that layout, rather than the whole being printed as its source.
    Expr::FunctionCall { name, args }
      if name == "Style"
        && args.len() >= 2
        && matches!(&args[0], Expr::FunctionCall { name: tf, args: tf_args }
          if tf == "TraditionalForm"
            && tf_args.len() == 1
            && matches!(&tf_args[0], Expr::FunctionCall { name: w, .. }
              if w == "Style" || w == "Text")
            && crate::functions::graphics::is_traditional_layout(&tf_args[0])) =>
    {
      let Expr::FunctionCall { args: tf_args, .. } = &args[0] else {
        unreachable!()
      };
      let mut styled =
        vec![crate::functions::graphics::traditionalize_layout_items(
          &tf_args[0],
        )];
      styled.extend(args[1..].iter().cloned());
      expr_to_svg(&call("Style", styled))
    }
    // `Style[TraditionalForm[grid], directives…]` (what `Text` makes of
    // `Text[TraditionalForm[Style[Grid[…], 24]]]`): the directives style
    // the typeset grid, so they move inside the `TraditionalForm` and the
    // grid is typeset with them, rather than flattened into one line of
    // text by the styled-text path.
    Expr::FunctionCall { name, args }
      if name == "Style"
        && args.len() >= 2
        && matches!(&args[0], Expr::FunctionCall { name: tf, args: targs }
          if tf == "TraditionalForm"
            && targs.len() == 1
            && typesets_a_grid(&targs[0])) =>
    {
      let Expr::FunctionCall { args: targs, .. } = &args[0] else {
        unreachable!("guarded by the match arm")
      };
      let styled = call(
        "Style",
        std::iter::once(targs[0].clone())
          .chain(args[1..].iter().cloned())
          .collect(),
      );
      expr_to_svg(&call1("TraditionalForm", styled))
    }
    // `Style[DisplayForm[boxes], directives…]` around a box grid (one in a
    // `GraphicsRow` cell, set in the text face) styles the boxes it shows,
    // so it is `DisplayForm[StyleBox[boxes, directives…]]`: a grid cannot
    // be set as the one line of styled text other boxes become.
    Expr::FunctionCall { name, args }
      if name == "Style"
        && args.len() >= 2
        && matches!(&args[0], Expr::FunctionCall { name: form, args: fargs }
        if crate::functions::graphics::is_box_display_wrapper(form, fargs)
          && crate::functions::math_ast::numeric_utils::expr_contains_head(
            &fargs[0], "GridBox",
          )) =>
    {
      let Expr::FunctionCall {
        name: form,
        args: fargs,
      } = &args[0]
      else {
        unreachable!("guarded by the match arm")
      };
      let boxes = crate::functions::graphics::box_display_content(form, fargs);
      let styled = call(
        "StyleBox",
        std::iter::once(boxes)
          .chain(args[1..].iter().cloned())
          .collect(),
      );
      expr_to_svg(&call1("RawBoxes", styled))
    }
    // `Style[Pane[content, size…], directives…]`: the pane only sizes and
    // places its content, so the directives style the content, inside the
    // pane — which keeps its width (and the wrapping of text at it).
    Expr::FunctionCall { name, args }
      if name == "Style"
        && args.len() >= 2
        && matches!(&args[0], Expr::FunctionCall { name: pane, args: pargs }
          if pane == "Pane" && !pargs.is_empty()) =>
    {
      let Expr::FunctionCall { args: pargs, .. } = &args[0] else {
        unreachable!()
      };
      let mut pane_args = pargs.to_vec();
      pane_args[0] = call(
        "Style",
        std::iter::once(pargs[0].clone())
          .chain(args[1..].iter().cloned())
          .collect(),
      );
      expr_to_svg(&call("Pane", pane_args))
    }
    // `Style[content, DefaultOptions -> {Graphics -> {…}}]` draws the
    // graphics inside `content` with those defaults.
    Expr::FunctionCall { name, .. }
      if name == "Style"
        && let Some(applied) =
          crate::functions::graphics::apply_style_default_graphics_options(
            expr,
          ) =>
    {
      expr_to_svg(&applied)
    }
    // `Style[Style[MatrixForm[m], Red], 17]` (or `Style[Style[Grid[…],
    // White], FontFamily -> …]`, how a graphic insets a colored grid in its
    // text face) — a grid (a typeset `TraditionalForm` formula, or a
    // `Pane`, whose arm above then styles its content inside the box)
    // styled at two levels (an outer label size
    // around an inner color) takes both: merge them into one `Style`, the
    // inner directives after (so overriding) the outer ones.
    Expr::FunctionCall { name, args }
      if name == "Style"
        && args.len() >= 2
        && matches!(&args[0], Expr::FunctionCall { name: inner, args: inner_args }
          if inner == "Style"
            && inner_args.len() >= 2
            && (styled_table_core(&inner_args[0])
              || styled_grid_core(&inner_args[0])
              || matches!(&inner_args[0], Expr::FunctionCall { name: tf, args: tf_args }
                if tf == "TraditionalForm" && tf_args.len() == 1)
              || is_styled_pane(&inner_args[0]))) =>
    {
      let Expr::FunctionCall {
        args: inner_args, ..
      } = &args[0]
      else {
        unreachable!()
      };
      let mut merged = vec![inner_args[0].clone()];
      merged.extend(args[1..].iter().cloned());
      merged.extend(inner_args[1..].iter().cloned());
      expr_to_svg(&Expr::FunctionCall {
        name: "Style".to_string(),
        args: merged.into(),
      })
    }
    // `Style[content, directives…]` shows `content`; the directives only
    // change how it is set. The picture path has to look through the
    // wrapper, or a styled layout — `Style[Row[{n, " leaves, ", …}],
    // FontSize -> 16, Blue]`, how a Demonstration captions its plot —
    // falls through to the text renderer, which prints the call's own
    // source instead of the row it wraps. A `Style` is inherited by what
    // it wraps, so its directives are pushed into the layout's items and
    // the item renderer applies them there. A styled `Grid`/`TableForm`/
    // `MatrixForm` is left to the arm below, which hands the directives to
    // the table renderer whole — they color its frame and dividers (or set
    // its cells' font), not only what pushing them cell-by-cell would reach.
    Expr::FunctionCall { name, args }
      if name == "Style"
        && !args.is_empty()
        && !matches!(&args[0], Expr::FunctionCall { name, args }
          if matches!(name.as_str(), "Grid" | "TextGrid" | "TableForm" | "MatrixForm")
            && !args.is_empty())
        && !is_traditional_matrix_form(&args[0])
        && distribute_format_over_tableform(&args[0]).is_none() =>
    {
      // `Style[picture, Magnification -> m]` shows the picture `m` times
      // its size, also as an item of a layout (a `Grid` or `Column` cell).
      if let Some(Expr::Graphics { ref svg, .. }) =
        crate::functions::graphics::magnified_picture(expr)
      {
        return svg.clone();
      }
      // `Style[Framed[content, opts…], dirs…]`: the style is inherited by the
      // framed content, and the box keeps its frame. Typeset as styled text,
      // the frame was dropped and only the content's text was shown.
      if let Expr::FunctionCall {
        name: box_name,
        args: box_args,
      } = &args[0]
        && matches!(box_name.as_str(), "Framed" | "Panel")
        && !box_args.is_empty()
        && args.len() >= 2
      {
        let mut new_box_args = box_args.to_vec();
        new_box_args[0] = call(
          "Style",
          std::iter::once(box_args[0].clone())
            .chain(args[1..].iter().cloned())
            .collect(),
        );
        return expr_to_svg(&call(box_name.as_str(), new_box_args));
      }
      let pushed = crate::functions::graphics::style_pushed_into_layout(
        &args[0],
        &args[1..],
      );
      // Styled math with a layout box among its operands (`Style[2 +
      // Framed[…], Bold]`) is typeset as its boxes, which keep the frame,
      // rather than flattened into one line of styled text.
      if pushed.is_none() && math_with_layout_operand(&args[0]) {
        return expr_text_svg(expr);
      }
      // Styled text (`Style[5, 16, Red]`) keeps its size and color: the
      // row renderer applies the directives to the text it sets.
      if pushed.is_none()
        && !matches!(&args[0], Expr::Graphics { .. })
        && !lays_out_a_graphic(&args[0])
        && let Some(svg) = crate::row_svg_with_rendered_items(&[Expr::List(
          vec![expr.clone()].into(),
        )])
      {
        return svg;
      }
      expr_to_svg(&pushed.unwrap_or_else(|| args[0].clone()))
    }
    // `Labeled[content, label]` (and `…, pos]`) puts the label beside the
    // content — below it by default. The FrontEnd stacks the two whatever
    // the content is (a picture, a string, a list of rules), so exporting
    // one has to compose them instead of writing the whole call out as
    // text. Like the label, a string content is shown without its quotes.
    // `LabelStyle -> spec` styles the labels: push it onto each one.
    Expr::FunctionCall { name, args }
      if name == "Labeled"
        && let Some(styled) =
          crate::functions::graphics::labeled_label_style_pushed(args) =>
    {
      expr_to_svg(&styled)
    }
    Expr::FunctionCall { name, args }
      if name == "Labeled" && args.len() >= 2 =>
    {
      let content = if is_blank_string(&args[0]) {
        String::new()
      } else {
        expr_to_svg(&unquoted_display_string(&args[0]))
      };
      // `RotateLabel -> True` turns the labels at the left and right so
      // they read along the content's height.
      let rotate = args[2..].iter().any(|opt| {
        matches!(opt, Expr::Rule { pattern, replacement }
          if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "RotateLabel")
            && matches!(replacement.as_ref(), Expr::Identifier(v) if v == "True"))
      });
      // `Labeled[g, {l1, l2, …}, {p1, p2, …}]` sets each label at its own
      // side, centered on the content; same-side labels stack. A single
      // turned `Left`/`Right` label takes the same layout.
      let side_labels: Option<Vec<(&Expr, &Expr)>> =
        match (&args[1], args.get(2)) {
          (Expr::List(labels), Some(Expr::List(positions)))
            if labels.len() == positions.len() =>
          {
            Some(labels.iter().zip(positions.iter()).collect())
          }
          (label, Some(position @ Expr::Identifier(p)))
            if rotate && (p == "Left" || p == "Right") =>
          {
            Some(vec![(label, position)])
          }
          // A single `{side, align}` position (`{Top, Left}`).
          (label, Some(position @ Expr::List(_))) => {
            Some(vec![(label, position)])
          }
          _ => None,
        };
      if let Some(side_labels) = side_labels {
        let mut sides: [Vec<(String, f64)>; 4] = Default::default();
        for (label, position) in side_labels {
          let (side, align) =
            crate::functions::graphics::labeled_position(position);
          sides[side]
            .push((expr_to_svg(&unquoted_display_string(label)), align));
        }
        return crate::functions::graphics::labeled_sides_svg(
          &content, &sides, rotate,
        )
        .unwrap_or_else(|| expr_text_svg(expr));
      }
      // A label is shown as text, so a string one loses its quotes.
      let label = expr_to_svg(&unquoted_display_string(&args[1]));
      let position = match args.get(2) {
        Some(Expr::Identifier(p)) => p.as_str(),
        _ => "Bottom",
      };
      let rows = match position {
        "Top" => vec![vec![label], vec![content]],
        "Left" => vec![vec![label, content]],
        "Right" => vec![vec![content, label]],
        _ => vec![vec![content], vec![label]],
      };
      crate::functions::graphics::combine_graphics_svgs(&rows)
        .unwrap_or_else(|| expr_text_svg(expr))
    }
    Expr::FunctionCall { name, args }
      if name == "Manipulator" && !args.is_empty() =>
    {
      crate::functions::graphics::slider_control_svg(name, args)
        .unwrap_or_else(|| expr_text_svg(expr))
    }
    Expr::FunctionCall { name, args }
      if name == "SetterBar" && !args.is_empty() =>
    {
      crate::functions::graphics::setter_bar_svg(args)
        .unwrap_or_else(|| expr_text_svg(expr))
    }
    // A static `CheckboxBar`: a checkbox before each choice's label, the
    // choices in a row or, under `Appearance -> "Vertical"`, a column.
    Expr::FunctionCall { name, args }
      if name == "CheckboxBar"
        && let Some((choices, vertical, enabled)) =
          crate::functions::graphics::checkbox_bar_choices(args) =>
    {
      // A label's tooltip shows only on hover.
      let shown_label = |label: &Expr| {
        let mut label = label;
        while let Expr::FunctionCall {
          name: t,
          args: targs,
        } = label
          && t == "Tooltip"
          && !targs.is_empty()
        {
          label = &targs[0];
        }
        expr_to_svg(&unquoted_display_string(label))
      };
      let pairs: Vec<[String; 2]> = choices
        .iter()
        .map(|(checked, label)| {
          [
            crate::functions::graphics::checkbox_svg(*checked, enabled),
            shown_label(label),
          ]
        })
        .collect();
      let combined = if vertical {
        // One choice per line, the checkboxes lined up at the left.
        let rows: Option<Vec<Vec<String>>> = pairs
          .iter()
          .map(|pair| {
            crate::functions::graphics::combine_layout_svgs(
              &[pair.to_vec()],
              &[],
              4.0,
              Vec::new(),
            )
            .map(|row| vec![row])
          })
          .collect();
        rows.and_then(|rows| {
          let align = vec![0.0; rows.len()];
          crate::functions::graphics::combine_layout_svgs(
            &rows,
            &[],
            4.0,
            align,
          )
        })
      } else {
        crate::functions::graphics::combine_layout_svgs(
          &[pairs.into_iter().flatten().collect()],
          &[],
          4.0,
          Vec::new(),
        )
      };
      combined.unwrap_or_else(|| expr_text_svg(expr))
    }
    // `Overlay[{item, …}]` stacks its items into one picture instead of
    // arranging them in a grid, so it gets its own compositor.
    Expr::FunctionCall { name, args }
      if name == "Overlay" && !args.is_empty() =>
    {
      crate::functions::graphics::overlay_svg(args)
        .unwrap_or_else(|| expr_text_svg(expr))
    }
    // `Grid`/`Column`/`Row` holding a picture are composed cell by cell —
    // pictures drawn, everything else typeset — rather than dumped as
    // source. Layouts of plain text keep the text renderer, which already
    // aligns them.
    Expr::FunctionCall { name, args }
      if LAYOUT_HEADS.contains(&name.as_str())
        && !args.is_empty()
        && lays_out_a_graphic(expr) =>
    {
      // The layout's automatically sized pictures are drawn at its reduced
      // size: lay it out again with that size in effect.
      if let Some(m) = layout_image_size_multiplier(name, args)
        .map(crate::functions::container_layout::nested_image_size_multiplier)
        && m != crate::functions::container_layout::image_size_multiplier()
      {
        return crate::functions::container_layout::with_image_size_multiplier(
          m,
          || expr_to_svg(expr),
        );
      }
      // `Column` places its own items, so an alignment argument is honored
      // — `Column[{picture, legend}, Center]` centers the narrow legend
      // under the wide picture. The generic composition below packs every
      // row to the left instead.
      // A `Button` item stretches to the column's width, which only the
      // `Column` layout knows.
      if name == "Column"
        && (args.len() >= 2
          || matches!(&args[0], Expr::List(items) if items.iter().any(|it| {
            matches!(it, Expr::FunctionCall { name, args }
              if name == "Button" && args.len() >= 2)
          })))
        && let Some(svg) = crate::column_svg_with_rendered_items(args)
      {
        return svg;
      }
      // So does a `Row` given options (`ImageSize`, `Alignment`, `Frame`):
      // its own layout honors them, where the generic composition below
      // knows none of a row's options.
      if name == "Row"
        && args[1..].iter().any(crate::syntax::is_rule_expr)
        && let Some(svg) = crate::row_svg_with_rendered_items(args)
      {
        return svg;
      }
      // A plain-string cell is text, not source: a `Row`/`Column`/`Grid`
      // cell that is just `"label"` prints unquoted, the same as the
      // `Text[…]` arm above — without this, a Demonstration's labeled row
      // of pictures (`Grid[{Join[{"encryption"}, pictures]}]`) showed the
      // label as quoted InputForm text (`"encryption"`) instead of a
      // caption.
      // A `Grid` with merged cells (`SpanFromLeft`/`SpanFromAbove`) needs
      // the table engine, which sizes the columns and rows a span covers
      // and centers its content across them; the picture compositor below
      // only knows one cell per slot.
      // So does a `Grid` that places or sizes its cells itself
      // (`Alignment -> Right`, `ItemSize -> {…}`, or an `Item` cell's own
      // `Alignment`): the compositor centers
      // every cell at its natural size and would drop both options, and it
      // would typeset a text cell beside a picture as math rather than as
      // the grid's text.
      if name == "Grid"
        && (layout_rows(name, args)
          .iter()
          .flatten()
          .any(|c| crate::functions::graphics::span_marker(c).is_some())
          || args[1..].iter().any(|opt| {
          matches!(opt, Expr::Rule { pattern, .. }
          if matches!(pattern.as_ref(), Expr::Identifier(k)
            if matches!(
              k.as_str(),
              "Alignment" | "ItemSize" | "Dividers"
            )))
        })
          // `FrameStyle` only colors the frame, which the picture
          // compositor draws too; it must not change how far apart the
          // pictures sit. A grid with a text cell still takes the table
          // engine, which typesets that cell as text.
          || (args[1..].iter().any(|opt| {
            matches!(opt, Expr::Rule { pattern, .. }
              if matches!(pattern.as_ref(), Expr::Identifier(k) if k == "FrameStyle"))
          }) && !layout_rows(name, args)
            .iter()
            .flatten()
            .all(lays_out_a_graphic))
          || crate::functions::graphics::has_item_layout(args))
        && let Ok(svg) =
          crate::functions::graphics::grid_svg_with_gaps(args, &[])
      {
        return svg;
      }
      // The plots of a grid with a `Background` are transparent, so the
      // background shows through behind them.
      let transparent: Vec<Expr>;
      let args: &[Expr] = if name == "Grid"
        && crate::functions::graphics::sets_background(&args[1..])
      {
        let mut owned = args.to_vec();
        owned[0] = crate::functions::graphics::with_transparent_plots(&args[0]);
        transparent = owned;
        &transparent
      } else {
        args
      };
      let rows: Vec<Vec<String>> = layout_rows(name, args)
        .iter()
        .map(|cells| {
          cells
            .iter()
            .map(|c| match crate::syntax::spacer_width_pts(c) {
              // `Spacer[n]` between pictures is blank space, not a cell to
              // typeset — without this, a Demonstration's `Row[{plot,
              // Spacer[20], plot}]` printed the literal source `Spacer[20]`
              // where the gap belongs.
              Some(w) => format!(
                "<svg width=\"{w}\" height=\"1\" viewBox=\"0 0 {w} 1\" xmlns=\"http://www.w3.org/2000/svg\"></svg>"
              ),
              // `SpanFromLeft`/`SpanFromAbove`/`SpanFromBoth` only continue a
              // merged cell: they hold no content, so they draw as blank
              // space rather than their own name.
              //
              // A `Null` cell (an `If[cond, picture]` that came out false)
              // is empty in a notebook, not the word "Null".
              None if crate::functions::graphics::span_marker(c).is_some()
                || matches!(c, Expr::Identifier(s) if s == "Null") =>
              {
                "<svg width=\"1\" height=\"1\" viewBox=\"0 0 1 1\" xmlns=\"http://www.w3.org/2000/svg\"></svg>".to_string()
              }
              // A grid's `BaseStyle` font family reaches the captions of
              // its `Labeled` pictures.
              None if name == "Grid" => {
                crate::functions::graphics::flush_layout_cell_svg(
                  c,
                  expr_to_svg(&unquoted_display_string(
                    &crate::functions::graphics::labeled_cell_in_grid_options(
                      c,
                      &args[1..],
                    ),
                  )),
                )
              }
              None => crate::functions::graphics::flush_layout_cell_svg(
                c,
                expr_to_svg(&unquoted_display_string(c)),
              ),
            })
            .collect()
        })
        .collect();
      if rows.is_empty() {
        expr_text_svg(expr)
      } else {
        // `Grid`'s own option arguments (`Frame`, `Spacings`, `ImageSize`)
        // are otherwise silently dropped here — a Demonstration's control
        // panel written `Grid[{…pictures…}, Frame -> All]` lost its
        // border. `Row`/`Column` (not `GraphicsRow`/`GraphicsColumn`) take
        // no such options, so they keep the plain default layout.
        let option_args: &[Expr] = if name == "Grid" || name == "TextGrid" {
          &args[1..]
        } else {
          &[]
        };
        // The front end sets a `Row`'s items side by side and a `Grid`'s
        // or `Column`'s cells a fixed distance apart.
        let gap = if name == "Row" {
          0.0
        } else {
          crate::functions::graphics::GRID_ITEM_GAP
        };
        // A `Column` sets its items at the left (its default `Alignment`),
        // or where an `Item[…, Alignment -> …]` asks; a `Grid` centers each
        // cell in its column.
        let row_align: Vec<f64> = if name == "Column" {
          layout_rows(name, args)
            .iter()
            .map(|cells| cells.first().map_or(0.0, item_horizontal_alignment))
            .collect()
        } else {
          Vec::new()
        };
        crate::functions::graphics::combine_layout_svgs(
          &rows,
          option_args,
          gap,
          row_align,
        )
        .map_or_else(
          || expr_text_svg(expr),
          |svg| {
            crate::functions::graphics::with_grid_background(svg, option_args)
          },
        )
      }
    }
    // A list of graphics renders as `{g1, g2, …}` with the plots drawn
    // inline (matching how wolframscript displays such a list), instead
    // of falling through to the text renderer which would dump
    // `GraphicsBox[]` placeholders.
    // Nested lists of graphics are set the same way, each with its own
    // braces (`{{g1, g2}, {g3, g4}}` is one line, not a grid).
    Expr::List(_) if is_graphics_list(expr) => {
      graphics_list_layout_svg(expr).unwrap_or_else(|| expr_text_svg(expr))
    }
    // `Invisible[picture]` is drawn at the picture's size with nothing
    // painted, so a layout keeps its shape.
    Expr::FunctionCall { name, args }
      if name == "Invisible"
        && args.len() == 1
        && lays_out_a_graphic(&args[0]) =>
    {
      crate::functions::graphics::hide_svg_content(&expr_to_svg(&args[0]))
        .unwrap_or_default()
    }
    // Legended[graphics, legend]: a `BarLegend` (optionally `Placed`) is
    // drawn right of the graphics, its bar 5/8 of their height, as Wolfram
    // places a plot's color bar — or, `Placed` `Below` or `Above` them,
    // lying flat across most of their width. Other legends are baked into
    // the wrapped graphics' SVG already (e.g. PeriodicTablePlot["Phase"]).
    Expr::FunctionCall { name, args }
      if name == "Legended" && !args.is_empty() =>
    {
      let graphic = expr_to_svg(&args[0]);
      let (legend, position) = match args.get(1) {
        Some(Expr::FunctionCall { name, args: placed })
          if name == "Placed" && !placed.is_empty() =>
        {
          (Some(&placed[0]), placed.get(1))
        }
        other => (other, None),
      };
      let side = match position {
        Some(Expr::Identifier(p))
          if matches!(p.as_str(), "Below" | "Bottom" | "Above" | "Top") =>
        {
          p.as_str()
        }
        Some(Expr::Identifier(p)) if p == "Before" || p == "Left" => "Before",
        _ => "After",
      };
      let horizontal = matches!(side, "Below" | "Bottom" | "Above" | "Top");
      let bar = match legend {
        Some(Expr::FunctionCall {
          name,
          args: bar_args,
        }) if name == "BarLegend" => {
          let size = crate::functions::graphics::svg_natural_size(&graphic);
          let length = if horizontal {
            size.map_or(300.0, |(w, _)| w * 0.85)
          } else {
            size.map_or(225.0, |(_, h)| h * 0.625)
          };
          // An upright bar beside a plot of an explicit image height is
          // fitted to that height.
          let plot_height = (!horizontal)
            .then(|| explicit_image_height(&args[0]))
            .flatten();
          crate::functions::field_plot::bar_legend_svg(
            bar_args,
            length,
            horizontal,
            plot_height,
          )
        }
        // A swatch or line legend is typeset beside the graphics the same
        // way a bare one is drawn on its own.
        Some(
          legend @ Expr::FunctionCall {
            name: legend_name, ..
          },
        ) if matches!(
          legend_name.as_str(),
          "SwatchLegend" | "LineLegend" | "PointLegend"
        ) =>
        {
          Some(expr_to_svg(legend)).filter(|svg| svg.starts_with("<svg"))
        }
        _ => None,
      };
      let layout = |bar: String| -> Vec<Vec<String>> {
        match side {
          "Below" | "Bottom" => vec![vec![graphic.clone()], vec![bar]],
          "Above" | "Top" => vec![vec![bar], vec![graphic.clone()]],
          "Before" => vec![vec![bar, graphic.clone()]],
          _ => vec![vec![graphic.clone(), bar]],
        }
      };
      match bar.and_then(|bar| {
        crate::functions::graphics::combine_graphics_svgs(&layout(bar))
      }) {
        Some(svg) => svg,
        None => graphic,
      }
    }
    // Mouseover[graphics, appearance]: a static export shows the base
    // appearance, i.e. the wrapped graphics — `appearance` only replaces it
    // while the mouse hovers, which does not exist outside a live front end.
    Expr::FunctionCall { name, args }
      if name == "Mouseover" && !args.is_empty() =>
    {
      expr_to_svg(&args[0])
    }
    // A bare `LineLegend[…]` (not wrapped in `Legended`) is how a
    // Demonstration places a legend beside its plot instead of attached to
    // it — the front end typesets it as swatches either way.
    Expr::FunctionCall { name, args } if name == "LineLegend" => {
      crate::functions::graphics::line_legend_svg(args).unwrap_or_default()
    }
    // A bare `SwatchLegend[…]` (not wrapped in `Legended`) is how a
    // Demonstration places a color-swatch legend beside its plot instead
    // of attached to it — the front end typesets it as filled squares
    // either way.
    Expr::FunctionCall { name, args } if name == "SwatchLegend" => {
      crate::functions::graphics::swatch_legend_svg(args).unwrap_or_default()
    }
    Expr::FunctionCall { name, args } if name == "PointLegend" => {
      crate::functions::graphics::point_legend_svg(args).unwrap_or_default()
    }
    // `Panel[expr, …]` is the light-gray box around `expr` (with its
    // labels), as in a layout.
    Expr::FunctionCall { name, args }
      if name == "Panel"
        && !args.is_empty()
        && let Some(svg) = crate::functions::graphics::panel_to_svg(args) =>
    {
      svg
    }
    // `Short` / `Shallow` show their content with parts elided as
    // `<<k>>` skeletons.
    Expr::FunctionCall { name, args }
      if (name == "Short" || name == "Shallow")
        && (args.len() == 1 || args.len() == 2) =>
    {
      expr_to_svg(&crate::functions::graphics::elided_for_display(name, args))
    }
    Expr::FunctionCall { name, args }
      if name == "BarLegend"
        && let Some(svg) = crate::functions::field_plot::bar_legend_svg(
          args,
          crate::functions::field_plot::BAR_LEGEND_HEIGHT,
          false,
          None,
        ) =>
    {
      svg
    }
    // `Animate[…]` composed into a static display (e.g. `Pane[Animate[…],
    // …]` sitting in a `Grid` cell) rather than being the whole Manipulate
    // output — draw its first frame instead of the unevaluated source.
    Expr::FunctionCall { name, args }
      if crate::functions::graphics::is_animate_call(name, args) =>
    {
      crate::functions::graphics::animate_snapshot_svg(args).unwrap_or_default()
    }
    // ComputationalMusic objects render as musical-staff notation.
    Expr::FunctionCall { name, .. }
      if crate::functions::music_ast::MUSIC_OBJECT_HEADS
        .contains(&name.as_str())
        && crate::functions::music_render::music_to_svg(expr).is_some() =>
    {
      crate::functions::music_render::music_to_svg(expr).unwrap_or_default()
    }
    // A plain list of music events (e.g. {MusicNote[…], MusicNote[…]}) keeps
    // its list structure: `{ <staff>, <staff>, … }`, each element drawn as its
    // own staff rather than a bracketed expression dump.
    _ if crate::functions::music_ast::is_music_object_list(expr) => {
      if let Some(svg) = crate::functions::music_render::music_list_to_svg(expr)
      {
        svg
      } else {
        expr_text_svg(expr)
      }
    }
    Expr::Identifier(s) if s == "-Graphics-" || s == "-Graphics3D-" => {
      crate::get_captured_graphics().unwrap_or_default()
    }
    Expr::FunctionCall {
      name: gfx_name,
      args: gfx_args,
    } if gfx_name == "Graphics" && !gfx_args.is_empty() => {
      // Inside a container an automatically sized picture takes the
      // container's reduced `ImageSize`; what it holds is drawn at its own
      // size again.
      let sized =
        crate::functions::container_layout::symbolic_graphics_args(gfx_args);
      if let Ok(Expr::Graphics {
        svg: ref svg_data, ..
      }) = crate::functions::container_layout::with_image_size_multiplier(
        1.0,
        || {
          crate::functions::graphics::graphics_ast(
            sized.as_deref().unwrap_or(gfx_args),
          )
        },
      ) {
        svg_data.clone()
      } else {
        String::new()
      }
    }
    Expr::FunctionCall {
      name: gfx_name,
      args: gfx_args,
    } if gfx_name == "Graphics3D" && !gfx_args.is_empty() => {
      let sized =
        crate::functions::container_layout::symbolic_graphics_args(gfx_args);
      if let Ok(Expr::Graphics {
        svg: ref svg_data, ..
      }) = crate::functions::container_layout::with_image_size_multiplier(
        1.0,
        || {
          crate::functions::plot3d::graphics3d_ast(
            sized.as_deref().unwrap_or(gfx_args),
          )
        },
      ) {
        svg_data.clone()
      } else {
        String::new()
      }
    }
    Expr::FunctionCall {
      name: grid_name,
      args: grid_args,
    } if (grid_name == "Grid" || grid_name == "TextGrid")
      && !grid_args.is_empty() =>
    {
      if crate::functions::graphics::grid_ast(grid_args).is_ok() {
        crate::get_captured_graphics().unwrap_or_default()
      } else {
        String::new()
      }
    }
    // TraditionalForm[Grid[...]] or TraditionalForm[TextGrid[...]]
    Expr::FunctionCall {
      name: tf_name,
      args: tf_args,
    } if tf_name == "TraditionalForm"
      && tf_args.len() == 1
      && matches!(
        &tf_args[0],
        Expr::FunctionCall { name, args }
        if (name == "Grid" || name == "TextGrid") && !args.is_empty()
      ) =>
    {
      if crate::functions::graphics::traditional_form_grid_ast(&tf_args[0])
        .is_ok()
      {
        crate::get_captured_graphics().unwrap_or_default()
      } else {
        String::new()
      }
    }
    Expr::FunctionCall {
      name: style_name,
      args: style_args,
    } if style_name == "Style"
      && style_args.len() >= 2
      && matches!(
        &style_args[0],
        Expr::FunctionCall { name, args }
        if (name == "Grid" || name == "TextGrid") && !args.is_empty()
      ) =>
    {
      if let Expr::FunctionCall {
        args: grid_args, ..
      } = &style_args[0]
      {
        let style =
          crate::functions::graphics::parse_grid_style(&style_args[1..]);
        if crate::functions::graphics::grid_ast_styled(grid_args, &style)
          .is_ok()
        {
          crate::get_captured_graphics().unwrap_or_default()
        } else {
          String::new()
        }
      } else {
        String::new()
      }
    }
    Expr::FunctionCall {
      name: row_name,
      args: row_args,
    } if row_name == "Row" && !row_args.is_empty() => {
      if let Some(svg) = crate::row_svg_with_rendered_items(row_args) {
        svg
      } else {
        expr_text_svg(expr)
      }
    }
    // `Column[{…}]` holding plain data (not caught by the `LAYOUT_HEADS`
    // arm above, which only fires when a nested item is itself a picture)
    // still stacks its items vertically rather than dumping its source —
    // matching `Row`'s unconditional arm just above. Without this,
    // `ExportString[Column[{Grid[…], Grid[…]}], "SVG"]` (a stack of data
    // tables, no plot inside) rendered as literal `Column[{Grid[…]}]` text
    // instead of the tables themselves.
    Expr::FunctionCall {
      name: column_name,
      args: column_args,
    } if column_name == "Column" && !column_args.is_empty() => {
      if let Some(svg) = crate::column_svg_with_rendered_items(column_args) {
        svg
      } else {
        expr_text_svg(expr)
      }
    }
    Expr::FunctionCall {
      name: fr_name,
      args: fr_args,
    } if fr_name == "Framed" && !fr_args.is_empty() => {
      crate::functions::graphics::framed_to_svg(fr_args)
        .unwrap_or_else(|| expr_text_svg(expr))
    }
    Expr::FunctionCall {
      name: hl_name,
      args: hl_args,
    } if hl_name == "Highlighted" && !hl_args.is_empty() => {
      crate::functions::graphics::highlighted_to_svg(hl_args)
        .unwrap_or_else(|| expr_text_svg(expr))
    }
    // A list with Framed/Highlighted elements renders as a row `{1, |2|, …}`
    // with the wrapped items drawn as boxes, matching the inline display path.
    Expr::List(items) if items.iter().any(contains_framed_or_highlighted) => {
      crate::functions::graphics::row_with_framed_to_svg(items)
        .unwrap_or_else(|| expr_text_svg(expr))
    }
    Expr::FunctionCall {
      name: ds_name,
      args: ds_args,
    } if ds_name == "Dataset" && !ds_args.is_empty() => {
      if let Some(svg) = crate::functions::graphics::dataset_to_svg(&ds_args[0])
      {
        svg
      } else {
        expr_text_svg(expr)
      }
    }
    Expr::FunctionCall {
      name: tab_name,
      args: tab_args,
    } if tab_name == "Tabular" && tab_args.len() >= 2 => {
      if let Some(svg) =
        crate::functions::graphics::tabular_to_svg(&tab_args[0], &tab_args[1])
      {
        svg
      } else {
        expr_text_svg(expr)
      }
    }
    Expr::FunctionCall {
      name: tf_name,
      args: tf_args,
    } if tf_name == "TreeForm" && !tf_args.is_empty() => {
      if let Ok(Expr::Graphics {
        svg: ref svg_data, ..
      }) = crate::functions::tree_form::tree_form_ast(tf_args)
      {
        svg_data.clone()
      } else {
        String::new()
      }
    }
    Expr::FunctionCall {
      name: t_name,
      args: t_args,
    } if t_name == "Tree" && t_args.len() >= 2 => {
      if let Some(Expr::Graphics {
        svg: ref svg_data, ..
      }) = crate::functions::tree_form::tree_object_ast(t_args)
      {
        svg_data.clone()
      } else {
        expr_text_svg(expr)
      }
    }
    Expr::FunctionCall {
      name: tg_name,
      args: tg_args,
    } if tg_name == "TreeGraph" && !tg_args.is_empty() => {
      if let Ok(Expr::Graphics {
        svg: ref svg_data, ..
      }) = crate::functions::tree_form::tree_graph_ast(tg_args)
      {
        svg_data.clone()
      } else {
        String::new()
      }
    }
    Expr::FunctionCall {
      name: g_name,
      args: g_args,
    } if g_name == "Graph" && g_args.len() >= 2 => {
      if let Ok(Expr::Graphics {
        svg: ref svg_data, ..
      }) = crate::functions::graph::graph_ast(g_args)
      {
        svg_data.clone()
      } else {
        String::new()
      }
    }
    Expr::FunctionCall { name: g_name, .. } if g_name == "Graph3D" => {
      if let Some(Expr::Graphics {
        svg: ref svg_data, ..
      }) = crate::functions::graph::graph3d_render(expr)
      {
        svg_data.clone()
      } else {
        expr_text_svg(expr)
      }
    }
    Expr::FunctionCall {
      name: rg_name,
      args: rg_args,
    } if rg_name == "Region" && !rg_args.is_empty() => {
      if let Some(Expr::Graphics { ref svg, .. }) =
        crate::functions::region::region_to_graphics(rg_args)
      {
        svg.clone()
      } else {
        expr_text_svg(expr)
      }
    }
    Expr::FunctionCall {
      name: pc_name,
      args: pc_args,
    } if (pc_name == "PolarCurve" || pc_name == "FilledPolarCurve")
      && !pc_args.is_empty() =>
    {
      if let Some(Expr::Graphics { ref svg, .. }) =
        crate::functions::graphics::polar_curve_to_graphics(pc_name, pc_args)
      {
        svg.clone()
      } else {
        expr_text_svg(expr)
      }
    }
    Expr::FunctionCall { name: do_name, .. } if do_name == "DateObject" => {
      crate::functions::datetime_ast::date_object_panel_svg(expr)
        .unwrap_or_else(|| expr_text_svg(expr))
    }
    Expr::FunctionCall {
      name: mr_name,
      args: mr_args,
    } if (mr_name == "MeshRegion" || mr_name == "BoundaryMeshRegion")
      && mr_args.len() >= 2 =>
    {
      // A `BoundaryMeshRegion` (e.g. `ConvexHullMesh`'s result) carries a
      // `Method` option and possibly `MeshCellStyle`/`WorkingPrecision`
      // too, so it has more than 2 args; a 3D one renders through the
      // ordinary Graphics3D pipeline instead of the flat mesh renderer.
      let is_3d_mesh = matches!(&mr_args[0], Expr::List(items)
        if items.first().is_some_and(|v| matches!(v, Expr::List(c) if c.len() == 3)));
      if is_3d_mesh {
        if let Some(Expr::Graphics { ref svg, .. }) =
          crate::functions::graphics::mesh_region_to_graphics3d(
            &mr_args[0],
            &mr_args[1],
            &mr_args[2..],
          )
        {
          svg.clone()
        } else {
          expr_text_svg(expr)
        }
      } else if let Some(svg) =
        crate::functions::graphics::mesh_region_2d_svg(expr)
      {
        svg
      } else {
        expr_text_svg(expr)
      }
    }
    // DisplayForm[boxes] / RawBoxes[boxes] — render box expressions to SVG
    Expr::FunctionCall {
      name: box_name,
      args: box_args,
    } if (box_name == "DisplayForm" || box_name == "RawBoxes")
      && box_args.len() == 1 =>
    {
      boxes_to_text_svg(&crate::functions::graphics::box_display_content(
        box_name, box_args,
      ))
    }
    // QuestionObject[…] — render as a question panel (prompt, answer
    // choices / input field, Submit button).
    Expr::FunctionCall { name: qo_name, .. } if qo_name == "QuestionObject" => {
      crate::functions::assessment_render::question_object_to_svg(expr)
        .unwrap_or_else(|| expr_text_svg(expr))
    }
    // Molecule[…] — render the 2-D structure diagram, prefixed with an XML
    // declaration as wolframscript's SVG export is (a standalone document).
    Expr::FunctionCall { name: mol_name, .. } if mol_name == "Molecule" => {
      match crate::functions::molecule_render::molecule_to_svg(expr) {
        Some(svg) => {
          format!("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n{svg}")
        }
        None => expr_text_svg(expr),
      }
    }
    // MoleculePlot[mol] — render the full 2-D skeletal structure diagram.
    Expr::FunctionCall {
      name: mp_name,
      args: mp_args,
    } if mp_name == "MoleculePlot" && mp_args.len() == 1 => {
      crate::functions::molecule_render::molecule_to_svg(&mp_args[0])
        .unwrap_or_else(|| expr_text_svg(expr))
    }
    // Image[…] — embed the raster as a base64 PNG inside an <image> element
    // so the SVG stays a valid vector wrapper around the pixel data.
    Expr::Image {
      width,
      height,
      channels,
      data,
      display_size,
      color_space,
      ..
    } => {
      let (ch, px) =
        crate::functions::image_ast::rgb_pixels(*color_space, *channels, data);
      crate::functions::image_ast::image_to_svg_document(
        *width,
        *height,
        ch,
        &px,
        *display_size,
      )
    }
    // TableForm[data, opts…] — render the aligned grid (matching how visual
    // frontends show it), instead of dumping the raw `TableForm[…]` text.
    Expr::FunctionCall { name, args }
      if name == "TableForm" && !args.is_empty() =>
    {
      // A table of Graphics is combined into a grid of the plots.
      if let Some(svg) = tableform_graphics_grid_svg(args) {
        return svg;
      }
      let rendered = crate::render_tableform_if_needed(expr.clone());
      if let Expr::Graphics { svg, .. } = &rendered {
        svg.clone()
      } else {
        expr_text_svg(expr)
      }
    }
    // MatrixForm[data] — render as a parenthesized matrix.
    Expr::FunctionCall { name, args }
      if name == "MatrixForm" && !args.is_empty() =>
    {
      let _ = args;
      let rendered = crate::render_matrixform_if_needed(expr.clone());
      if let Expr::Graphics { svg, .. } = &rendered {
        svg.clone()
      } else {
        expr_text_svg(expr)
      }
    }
    // TraditionalForm[Column[…]] / TraditionalForm[Row[…]] (possibly under
    // Style/Text/Pane/Framed) — the form applies to each item of the layout.
    Expr::FunctionCall { name, args }
      if name == "TraditionalForm"
        && args.len() == 1
        && crate::functions::graphics::is_wrapped_traditional_layout(
          &args[0],
        ) =>
    {
      expr_to_svg(&crate::functions::graphics::traditionalize_layout_items(
        &args[0],
      ))
    }
    // TraditionalForm[matrix] — render a list of lists as a parenthesized
    // matrix; a flat list falls back to its typeset braced form.
    Expr::FunctionCall { name, args }
      if name == "TraditionalForm"
        && args.len() == 1
        && matches!(&args[0], Expr::List(_)) =>
    {
      let _ = args;
      let rendered = crate::render_traditionalform_list_if_needed(expr.clone());
      if let Expr::Graphics { svg, .. } = &rendered {
        svg.clone()
      } else {
        expr_text_svg(expr)
      }
    }
    // Style[TableForm|MatrixForm[data], directives…] — render the styled grid
    // (font size, weight, color) rather than the raw expression text.
    Expr::FunctionCall { name, args }
      if name == "Style"
        && args.len() >= 2
        && (matches!(
          &args[0],
          Expr::FunctionCall { name: inner, args: inner_args }
          if (inner == "TableForm" || inner == "MatrixForm")
            && !inner_args.is_empty()
        ) || is_traditional_matrix_form(&args[0])
          || distribute_format_over_tableform(&args[0]).is_some()) =>
    {
      // `Style[NumberForm[MatrixForm[m], spec], Red]`: the number format
      // goes onto the cells of the styled grid.
      let inner = distribute_format_over_tableform(&args[0])
        .unwrap_or_else(|| args[0].clone());
      if let Some(svg) = styled_tableform_svg(&inner, &args[1..]) {
        svg
      } else {
        expr_text_svg(expr)
      }
    }
    // Number-format wrappers around a table — e.g.
    // `ScientificForm[TableForm[m], 3]` or
    // `PaddedForm[BaseForm[TableForm[m], 2], 8]` — format each cell and render
    // the resulting grid.
    Expr::FunctionCall { name, .. }
      if is_number_format_head(name)
        && distribute_format_over_tableform(expr).is_some() =>
    {
      let table = distribute_format_over_tableform(expr).unwrap();
      let rendered = if matches!(&table,
        Expr::FunctionCall { name, .. } if name == "MatrixForm")
      {
        crate::render_matrixform_if_needed(table)
      } else {
        crate::render_tableform_if_needed(table)
      };
      if let Expr::Graphics { svg, .. } = &rendered {
        svg.clone()
      } else {
        expr_text_svg(expr)
      }
    }
    other => expr_text_svg(other),
  }
}

/// Whether `expr` is a table layout a `Style` draws as a styled grid,
/// possibly under further `Style` wrappers.
/// Whether `expr` is a `Grid`/`TextGrid`, possibly under further `Style`s:
/// the table renderer takes the directives of every level around it.
fn styled_grid_core(expr: &Expr) -> bool {
  match expr {
    Expr::FunctionCall { name, args } if name == "Style" && args.len() >= 2 => {
      styled_grid_core(&args[0])
    }
    Expr::FunctionCall { name, args } => {
      matches!(name.as_str(), "Grid" | "TextGrid") && !args.is_empty()
    }
    _ => false,
  }
}

pub(crate) fn styled_table_core(expr: &Expr) -> bool {
  match expr {
    Expr::FunctionCall { name, args } if name == "Style" && args.len() >= 2 => {
      styled_table_core(&args[0])
    }
    Expr::FunctionCall { name, args }
      if (name == "TableForm" || name == "MatrixForm") && !args.is_empty() =>
    {
      true
    }
    _ => {
      is_traditional_matrix_form(expr)
        || distribute_format_over_tableform(expr).is_some()
    }
  }
}

/// `TableForm[data, …]` or `MatrixForm[data, …]`, possibly under number-format
/// wrappers (`NumberForm[MatrixForm[m], {3, 2}]`): a grid picture that takes
/// the font and color directives of a `Style` around it.
pub(crate) fn is_table_form_layout(expr: &Expr) -> bool {
  matches!(expr, Expr::FunctionCall { name, args }
    if (name == "TableForm" || name == "MatrixForm") && !args.is_empty())
    || matches!(expr, Expr::FunctionCall { name, .. } if is_number_format_head(name))
      && distribute_format_over_tableform(expr).is_some()
}

/// Heads of number-display wrappers that format a value without changing it.
fn is_number_format_head(name: &str) -> bool {
  matches!(
    name,
    "ScientificForm"
      | "EngineeringForm"
      | "NumberForm"
      | "PaddedForm"
      | "AccountingForm"
      | "BaseForm"
  )
}

/// If `expr` is one or more nested number-format wrappers around a
/// `TableForm[data, opts…]` or `MatrixForm[data, opts…]`, push those wrappers
/// down onto every data cell and return the rewritten table. Returns `None`
/// when no such table is found under the wrappers.
fn distribute_format_over_tableform(expr: &Expr) -> Option<Expr> {
  // Peel the format wrappers (outermost first), remembering each head and its
  // trailing arguments, until we reach the TableForm.
  let mut wrappers: Vec<(String, Vec<Expr>)> = Vec::new();
  let mut cur = expr;
  loop {
    match cur {
      Expr::FunctionCall { name, args }
        if is_number_format_head(name) && !args.is_empty() =>
      {
        wrappers.push((name.clone(), args[1..].to_vec()));
        cur = &args[0];
      }
      Expr::FunctionCall { name, args }
        if (name == "TableForm" || name == "MatrixForm")
          && !args.is_empty() =>
      {
        if wrappers.is_empty() {
          return None;
        }
        // Re-wrap each leaf cell, innermost wrapper applied first so nesting
        // order matches the original (outer wrapper stays outermost).
        let new_data = map_leaf_cells(&args[0], &|v| {
          let mut e = v.clone();
          for (head, targs) in wrappers.iter().rev() {
            let mut a = vec![e];
            a.extend(targs.iter().cloned());
            e = Expr::FunctionCall {
              name: head.clone(),
              args: a.into(),
            };
          }
          e
        });
        let mut new_args = vec![new_data];
        new_args.extend(args[1..].iter().cloned());
        return Some(call(name, new_args));
      }
      _ => return None,
    }
  }
}

/// Apply `f` to every non-list leaf of a (possibly nested) list, preserving the
/// list structure.
fn map_leaf_cells(expr: &Expr, f: &dyn Fn(&Expr) -> Expr) -> Expr {
  match expr {
    Expr::List(items) => {
      Expr::List(items.iter().map(|e| map_leaf_cells(e, f)).collect())
    }
    other => f(other),
  }
}

/// Render `TableForm[graphics…]` — a table whose cells are `Graphics`
/// objects — as a combined grid of the plots. Returns `None` when the data
/// isn't a (ragged) 2-D list of inline graphics.
fn tableform_graphics_grid_svg(args: &[Expr]) -> Option<String> {
  let Expr::List(rows) = args.first()? else {
    return None;
  };
  // A cell is a graphic if it is already rendered (`Expr::Graphics`) or is a
  // `Graphics[…]` / `Graphics3D[…]` call that `expr_to_svg` renders on demand.
  fn is_graphic_cell(e: &Expr) -> bool {
    is_inline_graphic(e)
      || matches!(e, Expr::FunctionCall { name, args }
        if (name == "Graphics" || name == "Graphics3D") && !args.is_empty())
  }
  // Every row must itself be a non-empty list of graphics; a table of plain
  // values is handled by the ordinary grid path instead. At least one cell
  // must be a genuinely rendered graphic (not only bare `Graphics[…]` echoes)
  // so ordinary symbolic tables don't get diverted here.
  if rows.is_empty()
    || !rows.iter().all(|r| {
      matches!(r, Expr::List(cells)
        if !cells.is_empty() && cells.iter().all(is_graphic_cell))
    })
  {
    return None;
  }
  // Each picture becomes a rendered cell, laid out by the same TableForm
  // grid as text cells (its spacing, alignment and headings).
  let mut rendered: Vec<Expr> = Vec::with_capacity(rows.len());
  for r in rows {
    let Expr::List(cells) = r else { unreachable!() };
    let mut out = Vec::with_capacity(cells.len());
    for cell in cells {
      // A table draws its automatically sized pictures at half size.
      let svg = crate::functions::container_layout::with_image_size_multiplier(
        crate::functions::container_layout::nested_image_size_multiplier(
          crate::functions::container_layout::LIST_MULTIPLIER,
        ),
        || expr_to_svg(cell),
      );
      if svg.is_empty() {
        return None;
      }
      out.push(crate::graphics_result(svg));
    }
    rendered.push(Expr::List(out.into()));
  }
  let mut table_args = vec![Expr::List(rendered.into())];
  table_args.extend(args[1..].iter().cloned());
  let (grid_args, gaps) = crate::tableform_layout_args(&table_args)?;
  crate::functions::graphics::grid_svg_with_gaps(&grid_args, &gaps).ok()
}

/// `TraditionalForm[{{…}, …}]` typesets a list of lists as a parenthesized
/// matrix, the same drawing `MatrixForm` gets. A flat list is no matrix: it
/// stays a braced list on one line.
fn is_traditional_matrix_form(expr: &Expr) -> bool {
  matches!(expr, Expr::FunctionCall { name, args }
    if name == "TraditionalForm"
      && args.len() == 1
      && matches!(&args[0], Expr::List(rows)
        if rows.iter().all(|r| matches!(r, Expr::List(_)))))
}

/// Render `Style[TableForm|MatrixForm[data], directives…]` to a styled grid
/// SVG. Falls back to `None` when the data can't be reshaped into a grid.
fn styled_tableform_svg(inner: &Expr, directives: &[Expr]) -> Option<String> {
  let Expr::FunctionCall {
    name: head,
    args: inner_args,
  } = inner
  else {
    return None;
  };
  let style = crate::functions::graphics::parse_grid_style(directives);
  let rendered = if head == "MatrixForm"
    && inner_args[1..].iter().all(crate::syntax::is_rule_expr)
    && !matches!(&inner_args[0], Expr::List(items) if crate::is_3d_list(items))
    && let Some(grid_args) =
      crate::matrixform_grid_args(&inner_args[0], &inner_args[1..])
  {
    // A styled matrix keeps the centered cells of an unstyled one.
    crate::functions::graphics::grid_ast_styled_with_parens(&grid_args, &style)
  } else if head == "MatrixForm" || head == "TraditionalForm" {
    // MatrixForm reshapes the same way as TableForm, but is drawn with
    // enclosing parentheses.
    let (grid_args, _gaps) = crate::tableform_grid_args(inner_args)?;
    crate::functions::graphics::grid_ast_styled_with_parens(&grid_args, &style)
  } else {
    let (grid_args, _gaps) = crate::tableform_grid_args(inner_args)?;
    crate::functions::graphics::grid_ast_styled(&grid_args, &style)
  }
  .ok()?;
  if let Expr::Graphics { svg, .. } = &rendered {
    Some(svg.clone())
  } else {
    None
  }
}

/// Fonts bundled for embedding into exported SVGs. These are the same faces the
/// PDF/PNG rasterizers map the generic CSS families onto (see
/// `svg_to_pdf_bytes` and `image_ast::load_embedded_fonts`), so vector export
/// stays visually consistent with raster export and renders identically on
/// systems where the fonts aren't installed.
static ATKINSON_MONO_TTF: &[u8] = woxi_data::ATKINSON_MONO_VARIABLE_TTF;
pub(crate) static ATKINSON_NEXT_TTF: &[u8] =
  woxi_data::ATKINSON_NEXT_VARIABLE_TTF;

/// Base64 `data:` URL for a bundled font, encoded once and cached for reuse
/// across exports.
fn font_data_url(
  cache: &'static std::sync::OnceLock<String>,
  bytes: &'static [u8],
) -> &'static str {
  cache.get_or_init(|| {
    use base64::Engine;
    let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
    format!("data:font/ttf;base64,{b64}")
  })
}

/// A single `@font-face` CSS rule embedding `family` from `data_url`.
/// Both embedded faces are variable fonts with a `wght` axis of 200–800;
/// declaring that range (rather than `normal`) lets a browser draw
/// `font-weight="bold"` text from the axis instead of the regular weight
/// or a synthesized faux bold.
fn font_face_rule(family: &str, data_url: &str) -> String {
  format!(
    "@font-face {{ font-family: \"{family}\"; font-weight: 200 800; \
font-style: normal; src: url(\"{data_url}\") format(\"truetype\"); }}\n"
  )
}

/// Set every `<text>` in the bundled Atkinson faces:
///
/// - a generic `font-family="sans-serif"` / `"monospace"` names the
///   preferred Atkinson family first, keeping the generic one as a
///   fallback (exact-quoted matches keep this idempotent: a rewritten value
///   no longer equals the generic form);
/// - a `<text>` element that neither sets a family itself nor inherits one
///   from an enclosing `<g>`/`<svg>`/`<text>` gets
///   `font-family="Atkinson Hyperlegible Next, sans-serif"` at the end of
///   its opening tag, as WL's default graphics font is a sans-serif one.
pub fn with_default_text_family(svg: &str) -> String {
  const ATTR: &str = " font-family=\"Atkinson Hyperlegible Next, sans-serif\"";
  let svg = &svg
    .replace(
      "font-family=\"sans-serif\"",
      "font-family=\"Atkinson Hyperlegible Next, sans-serif\"",
    )
    .replace(
      "font-family=\"monospace\"",
      "font-family=\"Atkinson Hyperlegible Mono, monospace\"",
    );
  let mut out = String::with_capacity(svg.len());
  // One entry per open container element: whether it sets a family.
  let mut stack: Vec<bool> = Vec::new();
  let mut pos = 0usize;
  let mut copied = 0usize;
  while let Some(rel) = svg[pos..].find('<') {
    let start = pos + rel;
    let Some(end) = svg[start..].find('>').map(|e| start + e) else {
      break;
    };
    let tag = &svg[start..=end];
    pos = end + 1;
    let name_of = |t: &str| {
      t.trim_start_matches(['<', '/'])
        .split(|c: char| c.is_whitespace() || c == '>' || c == '/')
        .next()
        .unwrap_or("")
        .to_string()
    };
    if tag.starts_with("</") {
      if matches!(name_of(tag).as_str(), "g" | "svg" | "text" | "a") {
        stack.pop();
      }
      continue;
    }
    if tag.starts_with("<!") || tag.starts_with("<?") {
      continue;
    }
    // `<style>` content is CSS, not markup.
    if name_of(tag) == "style" && !tag.ends_with("/>") {
      if let Some(close) = svg[pos..].find("</style>") {
        pos += close + "</style>".len();
      }
      continue;
    }
    let name = name_of(tag);
    if !matches!(name.as_str(), "g" | "svg" | "text" | "a") {
      continue;
    }
    let has_family = tag.contains("font-family=");
    let inherited = stack.iter().any(|&f| f);
    // A bare generic `sans-serif` names the default face only by its
    // generic family, which a host maps onto Atkinson Hyperlegible Next;
    // spell that mapping out so a renderer without the host's CSS uses it.
    const GENERIC: &str = " font-family=\"sans-serif\"";
    if name == "text"
      && let Some(at) = tag.find(GENERIC)
    {
      out.push_str(&svg[copied..start + at]);
      out.push_str(ATTR);
      copied = start + at + GENERIC.len();
    }
    if name == "text" && !has_family && !inherited {
      let close_at = if tag.ends_with("/>") { end - 1 } else { end };
      out.push_str(&svg[copied..close_at]);
      out.push_str(ATTR);
      copied = close_at;
    }
    if !tag.ends_with("/>") {
      stack.push(has_family || (name == "text" && !inherited));
    }
  }
  out.push_str(&svg[copied..]);
  out
}

/// Embed the fonts an exported SVG uses so it renders identically without those
/// fonts installed on the viewer's system.
///
/// Woxi's renderers emit only the generic CSS families `monospace`,
/// `sans-serif` and `serif` (and bare `<text>` with no family); hosts normally
/// map these onto the bundled Atkinson faces via their own CSS — see
/// `tests/playground/style.css`. A standalone exported SVG has no such host, so
/// we inline that same mapping together with `@font-face` rules carrying the
/// base64-encoded font data.
///
/// We also bake the preferred Atkinson family directly onto each text
/// element's `font-family` attribute, keeping the generic family as a
/// fallback (e.g. `"Atkinson Hyperlegible Next, sans-serif"`). CSS-aware
/// renderers inherit the default from the SVG root; renderers that read the
/// presentation attribute still pick up the embedded face directly from it.
/// Both paths therefore converge on
/// Atkinson. The Mono face is embedded only when the document actually uses
/// monospace text, to avoid bloating graphics that don't.
fn embed_used_fonts(svg: &str) -> String {
  // Only SVG documents that actually draw text need embedded fonts.
  if !svg.contains("<svg") || !svg.contains("<text") {
    return svg.to_string();
  }
  let svg = &*crate::functions::graphics::pin_outlined_letter_colors(svg);

  // Sans-serif (Atkinson Hyperlegible Next) is the default for every text
  // element, so it is always embedded once there is any text.
  static NEXT_URL: std::sync::OnceLock<String> = std::sync::OnceLock::new();
  let mut style = font_face_rule(
    "Atkinson Hyperlegible Next",
    font_data_url(&NEXT_URL, ATKINSON_NEXT_TTF),
  );

  // Monospace text is tagged with `monospace`, a `Mono` family, or `Courier`
  // (see the selectors below); embed the Mono face only when a `font-family`
  // attribute actually requests one. Scanning attribute values rather than the
  // whole document avoids pulling the face in for a text label that merely
  // contains one of those words.
  let needs_mono = svg.match_indices("font-family=\"").any(|(i, m)| {
    svg[i + m.len()..].split('"').next().is_some_and(|val| {
      val.contains("monospace")
        || val.contains("Mono")
        || val.contains("Courier")
    })
  });
  if needs_mono {
    static MONO_URL: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    style.push_str(&font_face_rule(
      "Atkinson Hyperlegible Mono",
      font_data_url(&MONO_URL, ATKINSON_MONO_TTF),
    ));
  }

  // Set the inherited default on the SVG, rather than selecting unannotated
  // text with :not(). Some SVG renderers do not apply that selector, leaving
  // axis labels without an explicit family in the renderer's default face.
  // Inheritance also preserves family overrides on text and enclosing groups.
  style.push_str(
    "svg { font-family: \"Atkinson Hyperlegible Next\", sans-serif; }\n",
  );
  if needs_mono {
    style.push_str(
      "svg text[font-family=\"Atkinson Hyperlegible Mono, monospace\"] \
{ font-family: \"Atkinson Hyperlegible Mono\", monospace; }\n",
    );
  }

  // Bake the preferred Atkinson family onto each text element's `font-family`
  // attribute, keeping the generic family as a fallback (the generic token is
  // retained so the mono CSS selector above still matches). A bare `<text>`
  // (a `Graphics` `Text` without `FontFamily`) relies on the stylesheet's
  // inherited default, which viewers that ignore `<style>` replace with
  // their own (serif) face, so it gets the default sans family too.
  let mut body = with_default_text_family(svg);
  // Named faces may be absent on the machine rendering the export. Preserve
  // the requested face and provide its generic family for that case.
  for (family, fallback) in [
    ("Times", "serif"),
    ("Times New Roman", "serif"),
    ("Georgia", "serif"),
    ("Courier", "monospace"),
    ("Courier New", "monospace"),
    ("Helvetica", "sans-serif"),
    ("Arial", "sans-serif"),
  ] {
    body = body.replace(
      &format!("font-family=\"{family}\""),
      &format!("font-family=\"{family}, {fallback}\""),
    );
  }

  // Insert the style block immediately after the opening `<svg …>` tag. The
  // tag's attribute values never contain `>`, so the first `>` after `<svg`
  // reliably closes it.
  let Some(open) = body.find("<svg") else {
    return body;
  };
  let Some(rel) = body[open..].find('>') else {
    return body;
  };
  let insert_at = open + rel + 1;
  let style_block =
    format!("\n<defs><style type=\"text/css\">\n{style}</style></defs>");

  let mut out = String::with_capacity(body.len() + style_block.len());
  out.push_str(&body[..insert_at]);
  out.push_str(&style_block);
  out.push_str(&body[insert_at..]);
  out
}

/// Convert an SVG string to PDF bytes using svg2pdf.
#[cfg(not(target_arch = "wasm32"))]
fn svg_to_pdf_bytes(svg_str: &str) -> Result<Vec<u8>, InterpreterError> {
  use std::sync::Arc as StdArc;

  let mut fontdb = svg2pdf::usvg::fontdb::Database::new();
  // Load system fonts first, then embedded fonts + generic-family aliases.
  // load_system_fonts() resets the generic family mappings, so our
  // set_sans_serif_family() etc. must come *after* it.
  fontdb.load_system_fonts();
  crate::functions::image_ast::load_embedded_fonts(&mut fontdb);
  let svg_str =
    &crate::functions::image_ast::prepare_svg_text(svg_str, &fontdb);

  let opt =
    crate::functions::image_ast::svg_render_options(StdArc::new(fontdb));

  let tree = svg2pdf::usvg::Tree::from_str(svg_str, &opt).map_err(|e| {
    InterpreterError::EvaluationError(format!(
      "Export PDF: SVG parse error: {e}"
    ))
  })?;

  let pdf_bytes = svg2pdf::to_pdf(
    &tree,
    svg2pdf::ConversionOptions::default(),
    svg2pdf::PageOptions::default(),
  )
  .map_err(|e| {
    InterpreterError::EvaluationError(format!(
      "Export PDF: conversion error: {e}"
    ))
  })?;

  Ok(pdf_bytes)
}

/// The text `ReadString` returns from the remaining input, plus how many bytes
/// it consumes. Without a terminator that is everything; with one, a leading
/// terminator is skipped first and the read stops *at* the next one, leaving
/// it in place — so repeated reads yield the separated fields while a
/// following plain read still sees the separator. Returns `None` at the end of
/// the input, which `ReadString` reports as `EndOfFile`.
#[cfg(not(target_arch = "wasm32"))]
fn read_string_chunk(
  rest: &str,
  terminator: Option<&str>,
) -> Option<(String, usize)> {
  if rest.is_empty() {
    return None;
  }
  let Some(term) = terminator else {
    return Some((rest.to_string(), rest.len()));
  };
  let (skipped, body) = match rest.strip_prefix(term) {
    Some(after) => (term.len(), after),
    None => (0, rest),
  };
  if body.is_empty() {
    return None;
  }
  let end = body.find(term).unwrap_or(body.len());
  Some((body[..end].to_string(), skipped + end))
}

pub(crate) fn readlist_inputstream(
  args: &[Expr],
) -> Result<String, InterpreterError> {
  let Expr::Integer(id) = &args[1] else {
    return Err(InterpreterError::EvaluationError(
      "ReadList: invalid stream object".into(),
    ));
  };
  let stream_id = *id as usize;
  // `kind` is only inspected by the native file check below.
  #[cfg_attr(target_arch = "wasm32", allow(unused_variables))]
  let Some((kind, _)) = get_stream_kind(stream_id) else {
    return Err(InterpreterError::EvaluationError(
      "ReadList: stream is not open".into(),
    ));
  };
  // A file that cannot be read is the one case with its own message; every
  // other kind (including a command's output) is drained by
  // `get_stream_content`, which reads it whole.
  #[cfg(not(target_arch = "wasm32"))]
  if let StreamKind::File(path) = &kind
    && !crate::vfs::is_file(path)
  {
    return Err(InterpreterError::EvaluationError(format!(
      "ReadList::noopen: Cannot open {path}."
    )));
  }
  Ok(get_stream_content(stream_id).map_or_else(String::new, |(c, _)| c))
}

/// Scale the displayed size of an SVG picture by `factor`, keeping its
/// `viewBox` so the content scales with it. Anything that is not an `<svg
/// width=".." height="..">` root is returned unchanged.
fn scale_svg_size(svg: &str, factor: f64) -> String {
  // A raster `Image` exports with an XML declaration before its root tag;
  // the size lives on the `<svg …>` tag that follows it.
  let svg = match svg.strip_prefix("<?xml") {
    Some(rest) => rest
      .find("?>")
      .map_or(svg, |end| rest[end + 2..].trim_start()),
    None => svg,
  };
  if (factor - 1.0).abs() < f64::EPSILON || !svg.starts_with("<svg") {
    return svg.to_string();
  }
  let Some(end) = svg.find('>') else {
    return svg.to_string();
  };
  let (head, rest) = svg.split_at(end);
  let mut head = head.to_string();
  // Without a viewBox the content would keep its own size inside the
  // resized canvas; pin the original coordinate space so it scales.
  if !head.contains("viewBox=") {
    let (w, h) = crate::functions::graphics::parse_svg_wh(svg);
    if w > 0.0 && h > 0.0 {
      head.push_str(&format!(" viewBox=\"0 0 {w} {h}\""));
    }
  }
  for attr in ["width", "height"] {
    // An `Image`'s root tag quotes its attributes with `'`.
    for quote in ['"', '\''] {
      let key = format!(" {attr}={quote}");
      if let Some(start) = head.find(&key) {
        let vstart = start + key.len();
        if let Some(vlen) = head[vstart..].find(quote)
          && let Ok(v) = head[vstart..vstart + vlen].parse::<f64>()
        {
          head.replace_range(vstart..vstart + vlen, &format!("{}", v * factor));
        }
        break;
      }
    }
  }
  format!("{head}{rest}")
}

/// Whether `expr` is a `Grid`/`TextGrid` call, possibly under `Style`
/// wrappers.
fn typesets_a_grid(expr: &Expr) -> bool {
  match expr {
    Expr::FunctionCall { name, args }
      if (name == "Grid" || name == "TextGrid") && !args.is_empty() =>
    {
      true
    }
    Expr::FunctionCall { name, args }
      if name == "Style" && !args.is_empty() =>
    {
      typesets_a_grid(&args[0])
    }
    _ => false,
  }
}

/// The height a `Graphics[…, ImageSize -> {w, h}]` asks for explicitly,
/// if it gives a positive number for it.
fn explicit_image_height(graphic: &Expr) -> Option<f64> {
  // A rendered plot keeps the expression it was drawn from.
  if let Expr::Graphics {
    structure: Some(structure),
    ..
  } = graphic
  {
    return explicit_image_height(structure);
  }
  let Expr::FunctionCall { name, args } = graphic else {
    return None;
  };
  if name != "Graphics" && name != "Graphics3D" {
    return None;
  }
  // Options may also come grouped in a list (`Graphics[prims, {opts}]`).
  let options = args.iter().skip(1).flat_map(|o| match o {
    Expr::List(items) => items.iter().collect::<Vec<_>>(),
    other => vec![other],
  });
  options.into_iter().find_map(|o| {
    let (opt, value) = crate::functions::graphics::option_name_value(o)?;
    if opt != "ImageSize" {
      return None;
    }
    match &*value {
      Expr::List(wh) if wh.len() == 2 => {
        crate::functions::math_ast::try_eval_to_f64(&wh[1]).filter(|h| *h > 0.0)
      }
      _ => None,
    }
  })
}
