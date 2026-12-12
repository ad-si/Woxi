use std::process::Command;

fn main() {
  // Re-run when the checked-out commit changes (commit, branch switch,
  // rebase). Deliberately does NOT track .git/index: staging files with
  // `git add` would otherwise re-stamp WOXI_GIT_VERSION and force a rebuild
  // and relink of the whole crate plus every test binary. The trade-off is
  // that the `-dirty` suffix reflects the working tree as of the last
  // compile triggered by a source change, which is accurate whenever it
  // matters (any rebuild re-evaluates it).
  println!("cargo:rerun-if-changed=.git/HEAD");
  // HEAD is usually a symbolic ref; track the branch ref file it points to
  // so new commits on the current branch refresh the version stamp.
  if let Ok(head) = std::fs::read_to_string(".git/HEAD")
    && let Some(git_ref) = head.strip_prefix("ref: ")
  {
    let ref_path = format!(".git/{}", git_ref.trim());
    if std::path::Path::new(&ref_path).exists() {
      println!("cargo:rerun-if-changed={ref_path}");
    }
  }

  let version = Command::new("git")
    .args(["describe", "--always", "--long", "--tags", "--dirty"])
    .output()
    .ok()
    .and_then(|out| {
      if out.status.success() {
        Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
      } else {
        None
      }
    })
    .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string());

  println!("cargo:rustc-env=WOXI_GIT_VERSION={version}");

  write_source_names();
}

/// Collect every string literal in the interpreter's source whose whole
/// content is a symbol name (`"Plot"`, `"KSubsets"`, the segments of
/// `"Combinatorica`KSubsets"`), so the evaluator can tell that a head named
/// nowhere in the source has no built-in implementation (see
/// `evaluator::functions::may_have_builtin_dispatch`). Every `"` starts a
/// candidate, so a name is found whatever string state the scan is in;
/// collecting a few spurious names only costs a missed fast path.
fn write_source_names() {
  println!("cargo:rerun-if-changed=src");
  println!("cargo:rerun-if-changed=crates");
  let mut names = std::collections::BTreeSet::new();
  let mut stack = vec![
    std::path::PathBuf::from("src"),
    std::path::PathBuf::from("crates"),
  ];
  while let Some(dir) = stack.pop() {
    let Ok(entries) = std::fs::read_dir(&dir) else {
      continue;
    };
    for entry in entries.flatten() {
      let path = entry.path();
      if path.is_dir() {
        stack.push(path);
      } else if path.extension().is_some_and(|e| e == "rs")
        && let Ok(text) = std::fs::read(&path)
      {
        collect_literal_names(&text, &mut names);
      }
    }
  }
  let body = names.iter().fold(String::new(), |mut body, n| {
    use std::fmt::Write;
    let _ = writeln!(body, "  {n:?},");
    body
  });
  let out = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap())
    .join("source_names.rs");
  std::fs::write(out, format!("&[\n{body}]\n")).unwrap();
}

fn collect_literal_names(
  text: &[u8],
  names: &mut std::collections::BTreeSet<String>,
) {
  let is_start = |b: u8| b.is_ascii_alphabetic() || b == b'$' || b == b'_';
  let is_part = |b: u8| is_start(b) || b.is_ascii_digit() || b == b'`';
  for (i, _) in text.iter().enumerate().filter(|(_, b)| **b == b'"') {
    let rest = &text[i + 1..];
    let len = rest.iter().take_while(|b| is_part(**b)).count();
    if len == 0 || rest.get(len) != Some(&b'"') {
      continue;
    }
    let content = String::from_utf8_lossy(&rest[..len]);
    for segment in content.split('`') {
      if segment.bytes().next().is_some_and(is_start) {
        names.insert(segment.to_string());
      }
    }
  }
}
