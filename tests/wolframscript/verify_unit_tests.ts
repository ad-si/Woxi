#!/usr/bin/env node
/**
 * Extracts assert_eq!(interpret("EXPR").unwrap(), "EXPECTED") pairs
 * from Rust unit test files and verifies them against wolframscript.
 *
 * Usage: npx tsx tests/wolframscript/verify_unit_tests.ts
 */

import {
  readFileSync,
  writeFileSync,
  unlinkSync,
  readdirSync,
  statSync,
} from "fs";
import { execSync, spawnSync } from "child_process";
import { join, dirname } from "path";
import { tmpdir } from "os";
import { fileURLToPath } from "url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = join(__dirname, "../..");

interface TestCase {
  expr: string;
  expected: string;
  file: string;
  line: number;
  /** Setup expressions from prior interpret() calls in the same test function */
  setup?: string[];
}

/** Unescape Rust string escapes: \" → ", \\ → \, \n → newline.
 * A backslash at the end of a line is Rust's line continuation: it and the
 * following indentation are not part of the string.
 *
 * This has to be a single left-to-right pass, not a chain of `replace`s: a
 * source line ending in `\\` is an *escaped* backslash followed by a real
 * newline — a Wolfram line continuation inside the test expression — and a
 * `/\\\r?\n/` pass would consume the second backslash of that pair and leave
 * the first one glued to the next line (`… := 1; \q[…]`, which is a syntax
 * error for both interpreters).
 *
 * Escapes other than `\"`, `\\`, `\n` and `\u{…}` are left untouched (as a
 * backslash plus the character) because in these tests they are Wolfram
 * escapes such as `\t` or `\[Alpha]`, not Rust ones. */
function unescapeRust(s: string): string {
  let out = "";
  for (let i = 0; i < s.length; i++) {
    if (s[i] !== "\\") {
      out += s[i];
      continue;
    }
    const next = s[i + 1];
    if (next === "\n" || next === "\r") {
      // Rust line continuation: drop the newline and the following indent.
      i++;
      if (next === "\r" && s[i + 1] === "\n") i++;
      while (s[i + 1] === " " || s[i + 1] === "\t") i++;
    } else if (next === '"') {
      out += '"';
      i++;
    } else if (next === "\\") {
      out += "\\";
      i++;
    } else if (next === "n") {
      out += "\n";
      i++;
    } else if (next === "u" && s[i + 2] === "{") {
      const end = s.indexOf("}", i + 3);
      const hex = end === -1 ? "" : s.substring(i + 3, end);
      if (/^[0-9a-fA-F]+$/.test(hex)) {
        out += String.fromCodePoint(parseInt(hex, 16));
        i = end;
      } else {
        out += s[i];
      }
    } else {
      out += s[i];
    }
  }
  return out;
}

function escapeRegex(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/**
 * Extract a Rust string literal starting at position `pos` in `src`.
 * Handles both "..." (with escapes) and r#"..."# raw strings.
 * Returns [content, endPos] or null if no string found.
 */
function extractRustString(
  src: string,
  pos: number
): [string, number] | null {
  // Skip whitespace
  while (pos < src.length && /\s/.test(src[pos])) pos++;

  if (pos >= src.length) return null;

  // Raw string: r#"..."#
  if (src.startsWith('r#"', pos)) {
    const start = pos + 3;
    const end = src.indexOf('"#', start);
    if (end === -1) return null;
    return [src.substring(start, end), end + 2];
  }

  // Regular string: "..."
  if (src[pos] === '"') {
    let i = pos + 1;
    let content = "";
    while (i < src.length) {
      if (src[i] === "\\") {
        content += src[i] + src[i + 1];
        i += 2;
      } else if (src[i] === '"') {
        return [unescapeRust(content), i + 1];
      } else {
        content += src[i];
        i++;
      }
    }
    return null;
  }

  return null;
}

/**
 * Extract test cases from a Rust test file using a parser approach
 * instead of a single regex, to correctly handle raw strings.
 *
 * Tracks test function boundaries: if there's a `fn ` declaration
 * between two interpret() calls, the second one starts fresh.
 * Otherwise, the prior expression(s) become setup code.
 */
export function extractTestCases(filePath: string): TestCase[] {
  const content = readFileSync(filePath, "utf-8");
  const cases: TestCase[] = [];
  const relPath = filePath.replace(ROOT + "/", "");

  // File-level `const NAME: &str = "…";` definitions. Tests set the stage
  // with `interpret(PACKAGE)` and then assert on a follow-up expression, so
  // the const's text has to become setup code or the follow-up is compared
  // against a session that never saw the package.
  const consts = new Map<string, string>();
  {
    const constRe = /const\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*&'?\w*\s*str\s*=\s*/g;
    let m: RegExpExecArray | null;
    while ((m = constRe.exec(content)) !== null) {
      const value = extractRustString(content, m.index + m[0].length);
      if (value) consts.set(m[1], value[0]);
    }
  }

  // Track expressions within the current test function for stateful follow-ups.
  let priorExprsInFn: string[] = [];
  let lastInterpretEnd = 0;

  // Find all interpret( calls inside assert_eq! or let result =
  // We search for `interpret(` and classify by context.
  const interpretMarker = "interpret(";

  let searchPos = 0;
  while (searchPos < content.length) {
    const idx = content.indexOf(interpretMarker, searchPos);
    if (idx === -1) break;

    // Look backwards from `interpret(` to determine the form:
    // 1. `assert_eq!(interpret(` — possibly with whitespace/newlines between assert_eq!( and interpret(
    // 2. `let result = interpret(`
    const preceding = content.substring(Math.max(0, idx - 240), idx);
    const isAssertEqForm = /assert_eq!\(\s*$/.test(preceding);
    const letMatch = preceding.match(
      /let\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?::\s*[^=]+)?=\s*$/
    );
    const letVar = letMatch?.[1] ?? null;
    const isLetForm = letVar !== null;

    if (!isAssertEqForm && !isLetForm) {
      // A bare `interpret(…).unwrap();` statement, not asserted on: its
      // expression is state the next assertion in the same test depends on.
      // Either spelled out (`interpret("x = 1")`) or naming one of the
      // file's string consts (`interpret(PACKAGE)`).
      const literal = extractRustString(content, idx + interpretMarker.length);
      const named = content
        .substring(idx + interpretMarker.length)
        .match(/^([A-Za-z_][A-Za-z0-9_]*)\s*\)/);
      let setupText: string | null = null;
      let setupEnd = idx + 1;
      if (literal && /^\s*,?\s*\)/.test(content.substring(literal[1]))) {
        setupText = literal[0];
        setupEnd = literal[1];
      } else if (named && consts.has(named[1])) {
        setupText = consts.get(named[1])!;
        setupEnd = idx + interpretMarker.length + named[0].length;
      }
      if (setupText !== null) {
        const between = content.substring(lastInterpretEnd, idx);
        if (
          /\bfn\s+\w+\s*\(\s*\)/.test(between)
          || /\bclear_state\s*\(\s*\)/.test(between)
        ) {
          priorExprsInFn = [];
        }
        priorExprsInFn.push(setupText);
        lastInterpretEnd = setupEnd;
        searchPos = setupEnd;
        continue;
      }
      searchPos = idx + 1;
      continue;
    }

    const line = content.substring(0, idx).split("\n").length;

    // Check if there's a new test function between last interpret() and this one.
    // If so, reset the accumulated expressions.
    //
    // Also reset on an intervening `clear_state()` call — many tests use
    // `clear_state()` between sequential `interpret(...)` invocations
    // *inside the same test function* to deliberately start over with a
    // fresh evaluator state. Without this reset, the second interpret()
    // would inherit the first one's expression as setup and produce a
    // result that disagrees with running the expression on its own
    // (e.g. function-definition tests that exercise both forward and
    // reversed-arg rules in the same fn).
    const between = content.substring(lastInterpretEnd, idx);
    if (
      /\bfn\s+\w+\s*\(\s*\)/.test(between)
      || /\bclear_state\s*\(\s*\)/.test(between)
    ) {
      priorExprsInFn = [];
    }

    let expr: string | null = null;
    let expected: string | null = null;
    let afterEnd: number = idx + 1;

    // Position right after `interpret(`
    const afterInterpret = idx + interpretMarker.length;

    if (isAssertEqForm) {
      // assert_eq!(interpret("EXPR").unwrap(), "EXPECTED")
      const exprResult = extractRustString(content, afterInterpret);
      if (!exprResult) {
        searchPos = idx + 1;
        continue;
      }
      const [e, afterExpr] = exprResult;

      // Skip .unwrap(), or ).unwrap(),
      const unwrapPattern = /\s*\)\s*\.unwrap\(\)\s*,\s*/;
      const afterExprStr = content.substring(afterExpr);
      const unwrapMatch = afterExprStr.match(unwrapPattern);
      if (!unwrapMatch) {
        searchPos = idx + 1;
        continue;
      }
      const afterUnwrap = afterExpr + unwrapMatch[0].length;

      const expectedResult = extractRustString(content, afterUnwrap);
      if (!expectedResult) {
        searchPos = idx + 1;
        continue;
      }

      expr = e;
      expected = expectedResult[0];
      afterEnd = expectedResult[1];
    } else {
      // let result = interpret("EXPR").unwrap(); assert_eq!(result, "EXPECTED")
      const exprResult = extractRustString(content, afterInterpret);
      if (!exprResult) {
        searchPos = idx + 1;
        continue;
      }
      const [e, afterExpr] = exprResult;

      // Skip ).unwrap(); and find assert_eq!(result,
      const restStr = content.substring(afterExpr);
      const assertPattern = new RegExp(
        "\\s*\\)\\s*\\.unwrap\\(\\)\\s*;\\s*assert_eq!\\(\\s*" +
          escapeRegex(letVar!) +
          "\\s*,\\s*"
      );
      const assertMatch = restStr.match(assertPattern);
      if (!assertMatch) {
        searchPos = idx + 1;
        continue;
      }
      const afterAssert = afterExpr + assertMatch[0].length;

      const expectedResult = extractRustString(content, afterAssert);
      if (!expectedResult) {
        searchPos = idx + 1;
        continue;
      }

      expr = e;
      expected = expectedResult[0];
      afterEnd = expectedResult[1];
    }

    // If there are prior expressions in this test function,
    // attach them as setup code
    const setup = priorExprsInFn.length > 0 ? [...priorExprsInFn] : undefined;

    cases.push({ expr, expected, file: relPath, line, setup });

    // Record this expression for potential follow-ups
    priorExprsInFn.push(expr);
    lastInterpretEnd = afterEnd;

    searchPos = afterEnd;
  }

  return cases;
}

/** Spell every non-ASCII character of WL code as its `\:XXXX` (or, past the
 * BMP, `\|XXXXXX`) escape; everything else is left as written. */
function escapeNonAscii(s: string): string {
  let result = "";
  for (const ch of s) {
    const code = ch.codePointAt(0)!;
    if (code <= 127) result += ch;
    else if (code <= 0xffff) result += "\\:" + code.toString(16).padStart(4, "0");
    else result += "\\|" + code.toString(16).padStart(6, "0");
  }
  return result;
}

/** Escape a string for embedding inside a Wolfram Language string literal.
 * Non-ASCII characters are escaped as \\:XXXX (Wolfram 4-digit hex escape) */
function escapeForWolfram(s: string): string {
  let result = "";
  for (const ch of s) {
    const code = ch.codePointAt(0)!;
    if (code > 127) {
      result += "\\:" + code.toString(16).padStart(4, "0");
    } else if (ch === "\\") {
      result += "\\\\";
    } else if (ch === '"') {
      result += '\\"';
    } else if (ch === "\n") {
      result += "\\n";
    } else if (ch === "\r") {
      result += "\\r";
    } else if (ch === "\t") {
      result += "\\t";
    } else {
      result += ch;
    }
  }
  return result;
}

/**
 * Split a top-level semicolon-separated expression into statements.
 * Respects brackets [], parens (), braces {}, and strings "...".
 */
function splitTopLevelSemicolons(s: string): string[] {
  const parts: string[] = [];
  let depth = 0;
  let inString = false;
  let start = 0;

  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (inString) {
      if (ch === "\\" && i + 1 < s.length) {
        i++; // skip escaped char
      } else if (ch === '"') {
        inString = false;
      }
    } else {
      if (ch === '"') {
        inString = true;
      } else if (ch === "(" || ch === "[" || ch === "{" || ch === "<" && s[i + 1] === "|") {
        depth++;
      } else if (ch === ")" || ch === "]" || ch === "}" || ch === "|" && s[i + 1] === ">") {
        depth--;
      } else if (ch === ";") {
        // `;;` is the Span operator, not two statement separators.
        // The tokenizer is greedy left-to-right, exactly like Wolfram's:
        // `;;;` is a Span followed by a separator.
        if (s[i + 1] === ";") {
          i++;
          continue;
        }
        if (depth !== 0) continue;
        // Make sure it's not /; (Condition)
        if (i > 0 && s[i - 1] === "/") continue;
        parts.push(s.substring(start, i).trim());
        start = i + 1;
      }
    }
  }

  const last = s.substring(start).trim();
  if (last.length > 0) {
    parts.push(last);
  }

  return parts;
}

/**
 * Glue setup statements and the asserted expression into the single input
 * line both engines run.
 *
 * A setup statement lifted out of a unit test usually already ends in a
 * semicolon (`interpret("rules = Table[…];")`). Joining that to the next
 * statement with another `; ` produces `;;`, which is not two separators but
 * the Span operator — so `a = 1;; b = 2` parses as `Span[a = 1, b = 2]` and
 * the line stops meaning what the unit test meant. wolframscript then answers
 * with `TerminatedEvaluation[RecursionLimit]` instead of a result, which the
 * batch runner sees as a missing DONE sentinel.
 */
export function joinStatements(parts: string[]): string {
  return parts
    .map((p, i) =>
      // The final part keeps its trailing `;` — that is what makes the whole
      // line evaluate to Null, exactly as the unit test does.
      i === parts.length - 1 ? p : p.replace(/(?<!;);\s*$/, "").trim()
    )
    .filter((p) => p.length > 0)
    .join("; ");
}

/**
 * Drop the reader's own messages from woxi's stdout.
 *
 * `Syntax::` messages — `"\[Tab]"` reporting `Syntax::sntufn`, say — are
 * emitted while the input is being *parsed*, so the `Quiet` wrapping the
 * expression never gets a chance to suppress them. On the wolframscript side
 * the same message goes to the batch script's own output rather than into the
 * string being compared, so leaving them in here would mismatch every case
 * that carries one even though both interpreters agree. Each message is
 * printed after a blank line, which goes with it.
 */
function stripReadTimeMessages(output: string): string {
  const kept: string[] = [];
  for (const line of output.split("\n")) {
    if (/^Syntax::\w+: /.test(line)) {
      if (kept[kept.length - 1] === "") kept.pop();
      continue;
    }
    kept.push(line);
  }
  return kept.join("\n");
}

/**
 * Run an expression through woxi eval, wrapping it in
 * ToString[expr, InputForm] to get the canonical comparison format.
 *
 * For expressions containing multiple top-level semicolon-separated
 * statements, we only wrap the last one in ToString[(...), InputForm]
 * so that := definitions (which can't appear inside parens) work correctly.
 * Everything stays in a single woxi eval call to preserve state.
 */
function runWoxi(expr: string): string {
  let fullExpr: string;

  // Check if the expression contains := (function definitions) which
  // can't be wrapped inside ToString[(...), InputForm] parens.
  // In that case, split into setup statements and wrap only the last.
  if (expr.includes(":=")) {
    const stmts = splitTopLevelSemicolons(expr);
    if (stmts.length > 1) {
      const setup = stmts.slice(0, -1);
      const last = stmts[stmts.length - 1];
      fullExpr = setup.join("; ") + "; Quiet[ToString[(" + last + "), InputForm]]";
    } else {
      fullExpr = 'Quiet[ToString[(' + expr + '), InputForm]]';
    }
  } else {
    // No function definitions — wrap the whole expression (preserves trailing ;)
    // Quiet suppresses messages (e.g. Prime::intpp) that would otherwise
    // pollute stdout and cause comparison mismatches with wolframscript
    // (which also wraps in Quiet).
    fullExpr = 'Quiet[ToString[(' + expr + '), InputForm]]';
  }

  try {
    const output = execSync(`woxi eval --quiet-print '${fullExpr.replace(/'/g, "'\\''")}'`, {
      encoding: "utf-8",
      timeout: 10_000,
      stdio: ["pipe", "pipe", "ignore"], // suppress stderr (error messages like Part::partw)
    });
    // Preserve leading whitespace (important for OutputForm 2D rendering),
    // only strip trailing line breaks from CLI output.
    return stripReadTimeMessages(output).replace(/[\r\n]+$/, "");
  } catch {
    return "<WOXI_ERROR>";
  }
}

/**
 * Build a wolframscript .wls that evaluates ToString[expr, InputForm]
 * for each test case, comparing against the expected Woxi result.
 * Mismatches are reported via Print.
 */
/** A fresh wolframscript kernel's `$RecursionLimit`. */
const DEFAULT_RECURSION_LIMIT = 1024;
/** What the batch raises it to so deep test expressions can evaluate. */
const RAISED_RECURSION_LIMIT = 4096;

export function buildWolframScript(
  cases: { expr: string; key: string; woxiResult: string; idx: number }[]
): string {
  const lines: string[] = [];
  // Deeply nested test expressions need more headroom than a fresh kernel's
  // 1024, so the batch runs with the limit raised. It is re-set per case
  // below, because a case that *reads* `$RecursionLimit` has to see the
  // default a fresh kernel would give it.
  lines.push("$RecursionLimit = " + RAISED_RECURSION_LIMIT);

  // Numeric-tolerance comparison used for APPROX_MATCH cases (see the note on
  // that set). Both operands are InputForm strings. DateObjects are compared by
  // the AbsoluteTime of their leading date list (so Minute/Instant granularity
  // and the calendar/time-zone tail are ignored); everything else must share
  // the same number-blanked skeleton, then each number is compared within a
  // relative/absolute tolerance.
  // The helpers live in their own context: every case starts with
  // `ClearAll["Global`*"]`, which would take them with it.
  //
  // Their pattern variables and `Module` locals are context-qualified too
  // (`WX`s$` rather than `s$`). Reading a definition *creates* the symbols it
  // names, in whatever context is current — so an unqualified `Module[{a$,
  // b$}, …]` here put `Global`a$` and `Global`b$` in the symbol table before
  // the first case ever ran, and a case whose answer is "which symbols exist"
  // then saw them: `Protect["Global`a*"]` answered `{"aa", "ab", "a$"}` where
  // Woxi's fresh process says `{"aa", "ab"}`. `ClearAll` cannot undo that (it
  // empties symbols, it does not remove them), so the harness creates no
  // `Global`` symbol at all.
  lines.push("WX`DateTol = 90");
  lines.push("WX`NearRelTol = 10^-8");
  lines.push("WX`RelTol = 0.02");
  lines.push("WX`AbsTol = 0.01");
  lines.push(
    "WX`Nums[WX`s$_] := ToExpression /@ StringCases[WX`s$, NumberString]"
  );
  lines.push(
    'WX`Skeleton[WX`s$_] := StringReplace[WX`s$, NumberString -> "#"]'
  );
  lines.push(
    'WX`DateTime[WX`s$_] := AbsoluteTime[ToExpression /@ StringCases[' +
      'StringTake[WX`s$, First[StringPosition[WX`s$, "{"]][[1]] ;; ' +
      'First[StringPosition[WX`s$, "}"]][[1]]], NumberString]]'
  );
  lines.push(
    "WX`ApproxQ[WX`woxi$_, WX`ws$_] := Module[{WX`a$, WX`b$}," +
      ' If[StringContainsQ[WX`woxi$, "DateObject"] && StringContainsQ[WX`ws$, "DateObject"],' +
      " Return[TrueQ[Quiet[Check[" +
      "Abs[WX`DateTime[WX`woxi$] - WX`DateTime[WX`ws$]] <= WX`DateTol, False]]]]];" +
      " If[WX`Skeleton[WX`woxi$] =!= WX`Skeleton[WX`ws$], Return[False]];" +
      " WX`a$ = WX`Nums[WX`woxi$]; WX`b$ = WX`Nums[WX`ws$];" +
      " If[Length[WX`a$] =!= Length[WX`b$] || Length[WX`a$] == 0, Return[False]];" +
      " TrueQ[And @@ MapThread[" +
      "Abs[#1 - #2] <= Max[WX`AbsTol, WX`RelTol*Max[Abs[#1], Abs[#2]]] &," +
      " {WX`a$, WX`b$}]]]"
  );

  // `WX`NearQ` is `WX`ApproxQ` for values that only differ in their last
  // digits (see NEAR_MATCH): same skeleton, numbers within 1e-8 relative.
  lines.push(
    "WX`NearQ[WX`woxi$_, WX`ws$_] := Module[{WX`a$, WX`b$}," +
      " If[WX`Skeleton[WX`woxi$] =!= WX`Skeleton[WX`ws$], Return[False]];" +
      " WX`a$ = WX`Nums[WX`woxi$]; WX`b$ = WX`Nums[WX`ws$];" +
      " If[Length[WX`a$] =!= Length[WX`b$] || Length[WX`a$] == 0, Return[False]];" +
      " TrueQ[And @@ MapThread[" +
      "Abs[#1 - #2] <= WX`NearRelTol*Max[Abs[#1], Abs[#2]] &," +
      " {WX`a$, WX`b$}]]]"
  );

  // A mismatch report is read by a human, so an oversized wolframscript result
  // is shortened before it is printed. Untruncated, one case can bury a whole
  // run: `ExampleData[{"NetworkGraph", "WorldWideWeb"}]` evaluates to a
  // 325,729-vertex Graph whose InputForm is a single 51 MB line, which overruns
  // spawnSync's maxBuffer (ENOBUFS) and costs ~15 minutes of halving retries
  // before the case is finally written off as a flake. Only the printed excerpt
  // is shortened — the comparison itself still uses the full string, so no
  // mismatch is hidden.
  lines.push("WX`MaxReport = 2000");
  lines.push(
    "WX`Report[WX`s$_String] := If[StringLength[WX`s$] > WX`MaxReport," +
      ' StringTake[WX`s$, WX`MaxReport] <> "... (" <>' +
      " ToString[StringLength[WX`s$] - WX`MaxReport] <>" +
      ' " more characters omitted)", WX`s$]'
  );

  // Cases that unprotect a symbol and then define it (`Unprotect[Red];
  // Red = 42`) change what that name means for the rest of the batch, where
  // Woxi runs each case in a fresh process. Collect every name any case in
  // this batch unprotects, remember its definitions once up front, and put
  // them back before each case. Restoring — rather than clearing — is what
  // keeps `Red` the color it was born as.
  // `Unprotect` names the symbol either bare (`Unprotect[Red]`) or as a
  // string (`Unprotect["Style"]`) — both have to be restored, or a later
  // `Unprotect["Style"]` case answers `{}` where a fresh kernel answers
  // `{"Style"}`. A string that is a wildcard or carries a context mark
  // (`"Global`a*"`) names no single symbol and is left alone.
  const unprotected = new Set<string>();
  for (const { expr } of cases) {
    for (const m of expr.matchAll(/\bUnprotect\[([^\]]*)\]/g)) {
      for (const name of m[1].split(",")) {
        const trimmed = name.trim().replace(/^"(.*)"$/, "$1");
        if (/^[A-Za-z$][A-Za-z0-9$]*$/.test(trimmed)) unprotected.add(trimmed);
      }
    }
  }
  const restores: string[] = [];
  for (const name of unprotected) {
    lines.push(
      'WX`Own["' + name + '"] = Quiet[OwnValues[' + name + "]]",
      'WX`Down["' + name + '"] = Quiet[DownValues[' + name + "]]",
      // Whether the name was born Protected. A built-in (`Red`) has to go
      // back to protected; a plain `x` some case protects along the way
      // must not, or the next `Protect[x]` case answers `{}` where a fresh
      // kernel answers `{"x"}`.
      'WX`Prot["' + name + '"] = Quiet[MemberQ[Attributes[' + name +
        "], Protected]]"
    );
    restores.push(
      "Quiet[Unprotect[" + name + "];" +
        " OwnValues[" + name + '] = WX`Own["' + name + '"];' +
        " DownValues[" + name + '] = WX`Down["' + name + '"];' +
        ' If[WX`Prot["' + name + '"], Protect[' + name + "]]]"
    );
  }

  for (const { expr, key, woxiResult, idx } of cases) {
    // A `Protect[x]` case leaves `x` protected for the rest of the batch,
    // and `ClearAll` refuses to touch a protected symbol — so a later
    // `Protect[x]` would answer `{}` (nothing left to protect) where a
    // fresh kernel answers `{"x"}`. Unprotect first, then clear.
    lines.push('Quiet[Unprotect["Global`*"]]');
    lines.push('ClearAll["Global`*"]');
    // `ClearAll` does not touch a `$…` system variable, so a case that
    // assigns `$RecursionLimit` would leak its value into the rest of the
    // batch. Re-set it here — to the *default* for a case that reads the
    // variable, since otherwise the batch preamble's raised value is what
    // such a case would be compared against.
    lines.push(
      "$RecursionLimit = " +
        (expr.includes("$RecursionLimit")
          ? DEFAULT_RECURSION_LIMIT
          : RAISED_RECURSION_LIMIT)
    );
    // Woxi runs every case in a fresh process, so the session state a case
    // leaves behind must not reach the next one. `ClearAll` above only
    // empties `Global``; the context machinery keeps its own state.
    lines.push("$ContextAliases = <||>");
    // A socket outlives the symbol that named it, so `ClearAll` leaves it
    // open and `Sockets[]` keeps growing down the batch — every later case
    // that looks at the list sees the ones its predecessors opened. Woxi
    // runs each case in a fresh process, where the list starts empty.
    //
    // Only socket cases get the cleanup: touching `Sockets[]` autoloads the
    // sockets package, and *that* leaks — it leaves `Automatic` carrying
    // `ReadProtected`, so an unrelated `Attributes[Automatic]` case further
    // down the batch would answer `{Protected, ReadProtected}` where a fresh
    // kernel says `{Protected}`.
    if (/\bSocket(Object|Listener|Open|Connect|Listen|s|ReadMessage|ReadyQ|Wait(Next|All))\b/.test(expr)) {
      lines.push("Quiet[Close /@ Sockets[]]");
    }
    lines.push(...restores);

    const exprEscaped = escapeForWolfram(expr);
    const expectedEscaped = escapeForWolfram(woxiResult);

    // Only split if expression contains := (function definitions can't be inside parens)
    // Wrap the ToString[...] part in Quiet[...] to suppress wolframscript messages
    // (e.g. Prime::intpp) that would otherwise pollute stdout and break the DONE check.
    let wBlock: string;
    if (expr.includes(":=")) {
      const stmts = splitTopLevelSemicolons(expr);
      if (stmts.length > 1) {
        const setup = stmts.slice(0, -1).join("; ");
        const last = stmts[stmts.length - 1];
        wBlock = setup + "; Quiet[ToString[(" + last + "), InputForm]]";
      } else {
        wBlock = "Quiet[ToString[(" + expr + "), InputForm]]";
      }
    } else {
      wBlock = "Quiet[ToString[(" + expr + "), InputForm]]";
    }

    // MatrixPlot materializes its default palette from the front-end theme.
    // A headless kernel gets $Failed for this query and selects dark colors.
    // Match Woxi's default light mode, scoped so other cases retain defaults.
    if (/\bMatrixPlot\[/.test(expr)) {
      wBlock = 'Internal`InheritedBlock[{AbsoluteCurrentValue}, ' +
        'Unprotect[AbsoluteCurrentValue]; ' +
        'AbsoluteCurrentValue[LightDark] = "Light"; ' +
        'Protect[AbsoluteCurrentValue]; ' + wBlock + ']';
    }

    // Astronomy: evaluate with the network switched off, which is both what
    // Woxi does and the only way these cases finish in reasonable time (see
    // OFFLINE_EVAL_PATTERNS).
    if (evaluateOffline(expr)) {
      wBlock = "Block[{$AllowInternet = False}, " + wBlock + "]";
    }

    const wExpected = '"' + expectedEscaped + '"';
    const wLabel = '"FAIL #' + (idx + 1) + ": " + exprEscaped + '"';
    // Approx cases compare within a numeric tolerance; all others by exact
    // string equality.
    // The tolerance sets are keyed by the case's own expression, which is
    // `expr` without the setup statements joined in front of it.
    const mismatchTest = APPROX_MATCH.has(key)
      ? "!WX`ApproxQ[WX`ee$$, WX`rr$$]"
      : NEAR_MATCH.has(key)
        ? "!WX`NearQ[WX`ee$$, WX`rr$$]"
        : "WX`rr$$ =!= WX`ee$$";
    // Wrap in CheckAbort so Abort[]/Interrupt[] calls inside test cases
    // don't kill the entire script run.
    // Strip trailing newlines from both sides before comparison,
    // because runWoxi strips trailing newlines from CLI output which
    // removes content newlines too (e.g. MathMLForm output ends with \n).
    lines.push(
      "Module[{WX`res$$ = CheckAbort[(" + wBlock + '), "$Aborted"], WX`rr$$, WX`ee$$},' +
        " If[!StringQ[WX`res$$], WX`res$$ = ToString[WX`res$$, InputForm]];" +
        ' WX`rr$$ = StringReplace[WX`res$$, RegularExpression["[\\\\r\\\\n]+$"] -> ""];' +
        " WX`ee$$ = " + wExpected + ";" +
        " If[" + mismatchTest + "," +
        " Print[" + wLabel + "];" +
        ' Print["  Woxi:    ' + expectedEscaped + '"];' +
        ' Print["  Wolfram: " <> WX`Report[WX`rr$$]]]]'
    );
  }

  lines.push('Print["DONE"]');
  // `wolframscript -code` mangles non-ASCII input (`λ` arrives as `Î»`, and
  // `»` is a syntax error), so the program spells every non-ASCII character
  // as a `\:XXXX` / `\|XXXXXX` escape, which WL reads as the same character
  // both in code and inside string literals.
  return escapeNonAscii(lines.join(";\n"));
}

export function listRustFiles(dir: string): string[] {
  const files: string[] = [];

  for (const entry of readdirSync(dir)) {
    const fullPath = join(dir, entry);
    const st = statSync(fullPath);
    if (st.isDirectory()) {
      // Skip auxiliary/non-unit trees.
      if (entry.startsWith("_")) continue;
      if (entry === "cli") continue;
      if (entry === "notebooks") continue;
      if (entry === "woxi") continue;
      files.push(...listRustFiles(fullPath));
      continue;
    }
    if (entry.endsWith(".rs")) {
      files.push(fullPath);
    }
  }

  return files;
}

// Astronomy: ephemeris-precision divergences. Woxi computes Sun/Moon positions
// and phase/eclipse times from truncated Meeus series; Wolfram uses full
// proprietary ephemerides (VSOP87/ELP plus eclipse catalogs). The values agree
// to a few arcseconds / a few tens of seconds of time but differ in the last
// reported digits, which no rewrite of a truncated series can reproduce
// (Sunrise/Sunset additionally use Woxi's deliberate Minute granularity versus
// Wolfram's Instant). Rather than skip these outright, compare them numerically
// with a tolerance (see WX`ApproxQ in buildWolframScript): DateObjects within
// WX`DateTol seconds, other numbers within a relative/absolute tolerance, once
// the non-numeric "skeleton" of the two InputForms matches. A real regression
// (wrong structure, or a value off by more than the tolerance) still fails.
const APPROX_MATCH = new Set([
  "MoonPhase[DateObject[{2024, 1, 20, 12, 0, 0}]]",
  "MoonPhase[{2024, 1, 25}]",
  "NewMoon[DateObject[{2024, 4, 1}]]",
  "FullMoon[DateObject[{2024, 1, 1}]]",
  'MoonPhaseDate[DateObject[{2024, 4, 1}], "FullMoon"]',
  "SunPosition[{52.52, 13.405}, DateObject[{2024, 12, 21, 12, 0, 0}]]",
  "Sunrise[GeoPosition[{52.52, 13.405}], DateObject[{2024, 6, 21}]]",
  "Sunset[GeoPosition[{52.52, 13.405}], DateObject[{2024, 6, 21}]]",
  "Sunrise[GeoPosition[{52.52, 13.405}], {2024, 12, 21}]",
  "Sunset[{0, 0}, {2024, 3, 20}]",
  "SolarEclipse[DateObject[{2024, 4, 1}]]",
  "LunarEclipse[DateObject[{2025, 1, 1}]]",
  // An iterated root differs in the last digit or two: where the two solvers
  // stop is their own business. The root of `J0'` is 3.8317059702075123156…,
  // which Woxi reports as 3.831705970207513 and Wolfram as
  // 3.831705970207511 — one and three units in the last place off the
  // correctly rounded double, in opposite directions.
  "FindRoot[D[BesselJ[0, r], r] == 0, {r, 3}]",
  // Same story for the bounded `{var, x0, xmin, xmax}` form of
  // FindMinimum/FindMaximum: a bound switches Wolfram to a method that stops
  // a few units in the eighth decimal short of the optimum
  // (`x -> 2.9999999975704634` where the minimum is at 3, `x ->
  // 1.9999999970699096` where it is clamped to the boundary 2). Woxi's search
  // lands on the exact value. Both are well inside either solver's tolerance,
  // and a structural change or a genuinely different optimum still fails.
  "FindMinimum[(x - 3)^2 + 2., {x, 0, -10, 10}]",
  "FindMinimum[(x - 3)^2, {x, 1, 0, 2}]",
  "FindMaximum[-(x - 3)^2, {x, 0, -5, 1}]",
  "FindMinimum[(x - 3)^2 + (y - 2)^2, {{x, 0, 0, 1}, {y, 0, -10, 10}}]",
]);

// Machine values that differ from wolframscript's in their last digits only,
// compared with `WX`NearQ` (same printed structure, every number within 1e-8
// relative) instead of being skipped. Each is a case where Woxi's double is
// the correctly rounded (or exact) one and wolframscript's is not — see
// "Machine special-function values differ in the last digits" and its
// neighbors in conformance_gaps.md — or where both engines iterate to a
// root and stop in different places.
const NEAR_MATCH = new Set([
  // The digits past its precision depend on how many of Pi the session has
  // computed before.
  "Log[-1.`20]",
  "Quiet[Solve[{(x - 0.3)^2 == -1.*^-17, y == x}, {x, y}]]",
  // Last digits of machine arithmetic, of root finding and of the recorded
  // accuracy of arbitrary-precision numbers (2026-12-25 batch).
  "NSolve[y == -0.5 x && (x + 2.)^2 + y^2 == 1., {x, y}]",
  "N[Gamma[401/2]/Gamma[200.5]]",
  "Precision[N[Sqrt[2] + I, $MachinePrecision]]",
  "(1.`20 + 1.`20 I)^2",
  "(1.`20 + 1.`20 I)(1.`20 - 1.`20 I)",
  "Precision[Sqrt[Log[-2.`400]] + 3.7`30]",
  "Sign[3.`20 + 1.`20 I]",
  "InputForm[{2. Erf[I], ArcSin[2] + 1.`20, Sqrt[2] I + 1.`20 I, Mod[Erf[I], 0.5`20]}]",
  "N[{1/3, 1/7, 2/3, 1/9, Pi}, 0]",
  "{Cos[0.5`20 Pi], Sin[N[Pi, 20]]}",
  "FindMinimum[x^2, {x, 1, 2, 3, 4}]",
  "{Dimensions /@ {GaussianMatrix[1/2], GaussianMatrix[0.4], GaussianMatrix[0.6], GaussianMatrix[1.5], GaussianMatrix[2.5]}, Round[GaussianMatrix[1/2][[2]], 10^-9], Max[Abs[GaussianMatrix[1.5] - GaussianMatrix[{2, 0.75}]]] < 10^-15, Max[Abs[GaussianMatrix[{1.5, 1}] - GaussianMatrix[{2, 1}]]] < 10^-15, GaussianMatrix[0], GaussianMatrix[0.4], GaussianMatrix[{1, 0}]}",
  "NSolve[x^4 - 3. x + 1 == 0, x, Reals]",
  // With machine bounds both integrate the speed numerically; Woxi's
  // quadrature lands on 2. exactly, wolframscript's on 2.000000000000002.
  "ArcLength[{Cos[t], Sin[t]}, {t, 0., 2.}]",
  // Woxi's maximizer is the exact 30 Sqrt[2]; wolframscript stops 5e-10
  // short of it.
  "NMaximize[{Log[Exp[-900/s^2]/s], s > 0}, s]",
  // JacobiAmplitude above m = 1 goes through the reciprocal-parameter
  // transform; its last digits differ from wolframscript's.
  "Table[JacobiAmplitude[u, m], {m, {1.5, 4.}}, {u, {0.5, 3.5, 5.5, 7.5, -7.5}}]",
  // Guard-precision AGM rounds correctly; Wolfram's machine iteration is
  // a few ulps away (documented in conformance_gaps.md).
  "ArithmeticGeometricMean[1.8, 1.2]",
  "ArithmeticGeometricMean[3.0, 7.0]",
  // Automatic plot-range arithmetic differs by a few ulps between the
  // two engines; preserve the whole structure and compare its numbers.
  "{PlotRange[ListPlot[Range[10]]], PlotRange[Plot[x, {x, 2, 10}]], PlotRange[ListLinePlot[{3, 5, 4}]]}",
  "ToString[PlotRange[ListPlot[{1, 2, 3, 10, 5}, PlotRange -> All]], InputForm]",
  // BarChart's layout is reproduced from wolframscript's numbers, but its bar
  // edges and extents come out an ulp or two away (see "Chart functions:
  // symbolic primitives").
  'BarChart[<|"a" -> 1, "b" -> 2, "c" -> 5, "d" -> 3|>]',
  "g = BarChart[{3, 1/2}]; {Cases[g, Point[p_] :> p, Infinity], Cases[g, Rectangle[{a_, _}, {b_, h_}, ___] :> {a, b, h}, Infinity], Cases[g, Tooltip[_, Style[v_, _]] :> v, Infinity], Cases[g, {{} ..}, Infinity]}",
  "Table[First[Cases[BarChart[Range[n]], Rectangle[{a_, _}, _, ___] :> a, Infinity]], {n, {12, 40, 60}}]",
  "PolyGamma[-7.7]",
  "PolyGamma[2, 0.3]",
  "PolyGamma[1.46]",
  "Zeta[3, -2.5]",
  "HurwitzZeta[0.5, -0.5]",
  "ExpIntegralEi[1. + 2. I]",
  // Woxi's inverse transform of the transform is exact, wolframscript's
  // carries FFT round-off (0.9999999999999999, 3.0000000000000004, …).
  "InverseFourier[Fourier[{{1, 2, 3}, {3, 4, 7}}]]",
  // The event time comes out as 6.000000000000001 in wolframscript.
  "Reap[NDSolve[{x'[t] == 1, x[0] == 0, WhenEvent[Mod[t, 2] == 0, Sow[{t, x[t]}]]}, x, {t, 0, 7}]][[2]]",
  // Woxi projects onto the circle exactly; wolframscript's iterative
  // minimization stops ~3e-10 short.
  "RegionNearest[ImplicitRegion[x^2 + y^2 == 1, {x, y}], {3., 4.}]",
  // wolframscript's FFT round-off: 6.249999999999998 for the exact 6.25.
  "PeriodogramArray[{1, 2, 3, 1, 4}, 2]",
  // wolframscript evaluates through Exp/LogGamma: 27647.99999999983 for
  // the exact 4^4 3^3 2^2 = 27648 (and 0.9999999999999999 for 1).
  "Hyperfactorial[4.]",
  "Hyperfactorial[0.]",
  // SphericalBesselJ[2, -5.] = 0.13473121008512521879…: Woxi's …523 is the
  // correctly rounded double, wolframscript's …52 one unit below.
  "SphericalHankelH1[2, -5.]",
  // Woxi projects exactly; wolframscript's orthogonalization leaves
  // 0.9999999999999997, 1.9999999999999996.
  "Projection[{1., 2., 3.}, {{1., 1., 0.}, {0., 1., 0.}}]",
  // (n x)/(n - 2) at 53.2, 1.04: wolframscript's internal evaluation order
  // gives 1.0806250000000002, the formula itself 1.080625 in both.
  "Mean[InverseChiSquareDistribution[53.2, 1.04]]",
  // wolframscript takes Log10 of the number two ways (…175 and …18), so the
  // accuracy it reports is -10.000000000000004 for the requested -10.
  "Accuracy[N[Exp[100], {Infinity, -10}]]",
  // Iterated or least-squares machine results (Solve/NSolve roots, simplex
  // and optimizer stopping points, fits, linear solves, the software
  // bignum arithmetic of an overflow) that differ from wolframscript's in
  // the last digits only; see "Machine results that differ in the last
  // digits" in conformance_gaps.md.
  "Chop[z /. Solve[(0. + 0.*I) + 2.*z + (0. - 4.4*^-16*I)*z - 3.*z^2 + z^3 == 0, z], 10^-12]",
  "LinearProgramming[{1, 1}, {{3, 2}}, {7}, 0, {Integers, Reals}]",
  "LinearProgramming[{1, 1}, {{3, 2}}, {7}, 0, {Integers}]",
  "FindMaximum[{-(x - 1)^2 - (y - 2)^2, x >= 0 && y >= 0}, {x, 5}, {y, 5}]",
  "NSolve[{(0.5 x2/(1 + x2) - 0.25) x1 == 0, (3 - x2) - x2 x1/(1 + x2) == 0}, {x1, x2}]",
  "Quiet[Solve[{x y == 1.5, x + y == 3}, {x, y}]]",
  "(10.^400 + 10.^400) / 10.^399 // N",
  "1.5^3000 / 1.5^2999 // N",
  "(3. E^(29248./10.) + 2. E^(29240./10.)) / (3. E^(29248./10.)) // N",
  "3.5`50 + Sqrt[5]",
  "Sqrt[Abs[2.75`3. - 5]]",
  "NIntegrate[I x, {x, 0, 1}]",
  "th = 0.3; NIntegrate[th^2, {th, 0, 1}]",
  "Eigenvalues[N[{{1, 2}, {-3, 1}}]]",
  "LinearSolve[{{1., 2}, {3, 4}, {5, 6}}, {3, 7, 11}]",
  "LinearSolve[{{1., 1, 0}, {2, 2, 0}}, {1, 2}]",
  "Chop[LinearSolve[{{2., 1.}, {1., 2.}}, Method -> \"Cholesky\"][{1., 2.}]]",
  "g = Interpolation[{{0, 0}, {1, 1}, {2, 4}, {3, 9}}]; FindFit[{{1, 2}, {2, 4.1}, {3, 6}}, a g, {a}, g]",
  "FindFit[{{1, 2}, {2, 4.1}, {3, 6}}, a f[1], {a}, f[1]]",
  "GeneralizedLinearModelFit[{{1, 2}, {2, 4}, {3, 6}}, x, x][4]",
  "NonlinearModelFit[{{0, 1}, {1, 3}, {2, 5}, {3, 7.1}}, {a x + b}, {a, b}, x][\"BestFitParameters\"]",
  "FindFit[{{0, 1}, {1, 3}, {2, 5}, {3, 7.1}}, {a x + b}, {a, b}, x]",
  "QPochhammer[0.3 I, 0.5]",
  "QPochhammer[0.3 + 0.2 I, 0.5 I]",
  "ToString[{Erfc[1.], Erfc[2.5], Erfc[1.1630871536766743], InverseErf[0.9], InverseErfc[0.1], InverseErfc[1.9]}, InputForm]",
  "RecurrenceTable[{y[n + 1] + z[n + 1] == y[n] - 3 z[n] + 7, y[n] + 2 z[n] == 1, y[0] == 0.5, z[0] == 0.25}, {y, z}, {n, 0, 2}]",
  // Woxi's double is the correctly rounded one; wolframscript is an ulp or
  // two off (2026-11-25 batch).
  "Root[#^2 - 2. &, 2]",
  "NIntegrate[X + Y, {X, 0, 1}, {Y, 0, X}]",
  "data = Table[{k 10^-17, k^2}, {k, 0, 6}]; f = Interpolation[data]; g = Interpolation[data, InterpolationOrder -> 1]; {Abs[f[2.5*^-17] - 6.25] < 10^-12, g[1.5*^-17], f[3*^-17], g[3.*^-17]}",
  "y = N[Range[3000]]; r = ListCorrelate[y, y, {1, 1}, 0]; {Length[r], First[r], Last[r]}",
  "Block[{$MinPrecision = 25}, Precision[N[E, 30]^1000]]",
  // Last-digit differences of an exact solve rounded to machine numbers,
  // and of the largest singular value of a rank-one machine matrix
  // (2026-12-04 batch).
  "Quiet[Solve[u a == w q && (1 - u) b == (1 - w) q && l + v == 2 && l (u/7.6 + (1 - u)/6.154) + v c/q == 500 && u l + w v == 2 /. {a -> 0.31234, b -> 0.1, c -> 25.6}, {u, w, q, l, v}]]",
  "Norm[{{-2.8580302530167856*^-7, -4.889001473662447*^-7, -2.749290768377932*^-7}, {0., 0., 0.}, {0., 0., 0.}}]",
]);

/**
 * Astronomy heads that wolframscript evaluates inside `Block[{$AllowInternet =
 * False}, …]` (see buildWolframScript).
 *
 * Every one of them consults `$GeoLocation` — even when the call carries an
 * explicit `GeoPosition` — and `$GeoLocation` is a GeoIP lookup that stalls for
 * ~75 s before giving up with `Missing["NotAvailable"]` (measured 2026-09-12;
 * the failure is not cached, so *every* access pays it again). A single
 * `Sunrise[…]` therefore costs ~150 s and `DaylightQ[…]; DaylightQ[…]` ~300 s,
 * which overruns even the 240 s a one-case batch gets and aborts the whole run
 * as a "hang" — which it is not.
 *
 * Telling the kernel it is offline skips the doomed lookup and returns the
 * identical value in milliseconds: `Sunrise[GeoPosition[{52.52, 13.405}],
 * DateObject[{2024, 6, 21}]]` answers `DateObject[{2024, 6, 21, 2, 42,
 * 45.50856828689575}, …]` either way, in 0.17 s instead of 152 s, and
 * MoonPhase/SolarEclipse/SiderealTime likewise agree to the last digit. That
 * is also the fairer comparison: Woxi computes these from bundled ephemerides
 * with no network at all.
 *
 * Deliberately *not* listed: `LunarEclipse`, the one head with no offline
 * fallback — it answers `LunarEclipse::conopen` and stays unevaluated without
 * internet, so it keeps paying the $GeoLocation stall instead.
 *
 * Caveat: Wolfram downloads its ephemeris data (~5 MB) on first use. On a
 * kernel that has never run an astronomy expression the download has to happen
 * with internet allowed, so warm the cache once (any `Sunrise[…]` call) before
 * a first run on a new machine.
 */
const OFFLINE_EVAL_PATTERNS = [
  /\b(Sunrise|Sunset|DaylightQ|SunPosition|MoonPosition|MoonPhase|MoonPhaseDate|NewMoon|FullMoon|SiderealTime|SolarEclipse)\[/,
];

/** Whether a case is evaluated with internet access disabled. */
function evaluateOffline(expr: string): boolean {
  return OFFLINE_EVAL_PATTERNS.some((p) => p.test(expr));
}

/**
 * stderr of the most recent wolframscript batch. Kept so a failing batch can
 * still report what wolframscript complained about (license flakes, hard
 * kernel errors) even though stderr is no longer forwarded to our terminal.
 */
let lastWolframStderr = "";

/** Keep a stderr dump readable: qhull alone emits ~50 lines per degenerate hull. */
function truncateStderr(stderr: string, maxLines = 40): string {
  const lines = stderr.trimEnd().split("\n");
  return lines.length <= maxLines
    ? lines.join("\n")
    : [
        ...lines.slice(0, maxLines),
        `… (${lines.length - maxLines} more stderr lines omitted)`,
      ].join("\n");
}

/**
 * Run one batch of test cases through wolframscript.
 * Returns the raw output string, or throws on failure.
 */
function runWolframBatch(
  batch: { expr: string; key: string; woxiResult: string; idx: number }[],
  timeoutMs = 300_000
): string {
  const wolframProgram = buildWolframScript(batch);
  // A program past the OS argument limit (Woxi's 1.2 MB InputForm of a
  // ContourPlot3D, embedded as the expected value) makes the spawn fail with
  // E2BIG, so a large one is handed over in a file. `-code` itself reads its
  // argument with ToExpression, so `ToExpression[ReadString[…]]` reads the
  // file as the same single input; the program is ASCII (every non-ASCII
  // character is escaped), so the file's charset cannot mangle it.
  const MAX_INLINE_PROGRAM = 200_000;
  let programFile: string | undefined;
  let codeArg = wolframProgram;
  if (wolframProgram.length > MAX_INLINE_PROGRAM) {
    programFile = join(
      tmpdir(),
      `woxi-verify-${process.pid}-${batch[0]?.idx ?? 0}.wl`
    );
    writeFileSync(programFile, wolframProgram, "ascii");
    codeArg = `ToExpression[ReadString[${JSON.stringify(programFile)}]]`;
  }
  // spawnSync (rather than execSync) so wolframscript's stderr is captured
  // instead of forwarded straight to our own stderr. Wolfram's bundled
  // libraries write diagnostics there that are not test failures — e.g. qhull's
  // multi-page "Initial simplex is flat" report for degenerate ConvexHullMesh /
  // DelaunayMesh inputs — and they would otherwise bury the progress output.
  // The captured text is still reported whenever a batch actually fails.
  const res = spawnSync(
    `wolframscript -charset UTF8 -code ${shellQuoteForExec(codeArg)}`,
    {
      shell: true,
      encoding: "utf-8",
      timeout: timeoutMs,
      maxBuffer: 10 * 1024 * 1024,
      killSignal: "SIGKILL", // SIGTERM is ignored by wolframscript during computation
    }
  );
  if (programFile) unlinkSync(programFile);
  lastWolframStderr = res.stderr ?? "";
  if (res.error) {
    const err: any = new Error(res.error.message || "wolframscript batch failed");
    // Distinguish "took too long" from "died". A timeout means the batch was
    // merely too slow and can be retried in smaller pieces; anything else is a
    // crash or a cold-start flake (see runBatchResilient).
    err.timedOut =
      (res.error as any).code === "ETIMEDOUT" ||
      /ETIMEDOUT/.test(res.error.message ?? "");
    throw err;
  }
  if (res.signal || res.status !== 0) {
    const err = new Error(
      lastWolframStderr.trim() ||
        `wolframscript exited with ${res.signal ?? res.status}`
    );
    Object.assign(err, { output: res.stdout ?? "" });
    throw err;
  }
  return res.stdout ?? "";
}

type BatchCase = { expr: string; key: string; woxiResult: string; idx: number };

/**
 * How long a (sub-)batch may take. Some single expressions are legitimately
 * slow in wolframscript — `SurfaceArea[SphericalShell[]]` alone takes ~30 s —
 * so even a one-case batch gets minutes, while a full batch gets proportionally
 * more. Anything above the ceiling is a hang, not slowness.
 */
function batchTimeoutMs(caseCount: number): number {
  // Flat override, mainly to exercise the split/hang handling below on demand:
  //   WX_BATCH_TIMEOUT_MS=1000 WX_ONLY=… node tests/wolframscript/verify_unit_tests.ts
  const override = Number(process.env.WX_BATCH_TIMEOUT_MS);
  if (Number.isFinite(override) && override > 0) return override;
  return Math.min(600_000, Math.max(240_000, 12_000 * caseCount));
}

/** True iff a batch run reached its `Print["DONE"]` sentinel. */
function hasDoneSentinel(output: string): boolean {
  return output
    .trim()
    .split("\n")
    .some((l) => l.trim() === "DONE");
}

/** Kernel evaluation failures are deterministic, unlike activation flakes. */
export function evaluationFailureReason(output: string): string | null {
  return output.match(/TerminatedEvaluation\[([^\]\r\n]+)\]/)?.[1] ?? null;
}

/** Uncompleted cases must never contribute to the reported pass count. */
export function incompleteCaseCount(failures: string[]): number {
  return failures.filter((line) => /^(?:FLAKY|ERROR) case #/.test(line)).length;
}

/** A single expression that wolframscript cannot finish on its own. */
class HangingCaseError extends Error {
  entry: BatchCase;
  timeoutMs: number;
  constructor(entry: BatchCase, timeoutMs: number) {
    super(`wolframscript hangs on: ${entry.expr}`);
    this.entry = entry;
    this.timeoutMs = timeoutMs;
  }
}

/**
 * A timed-out batch is killed with SIGKILL, which can leave its WolframKernel
 * child running and burning CPU — every following batch would then be slower
 * than the one that already timed out, cascading into more false timeouts.
 *
 * Only kernels reparented to init (i.e. whose wolframscript is gone) are
 * killed; a blanket `pkill -f WolframKernel` would also take out a kernel a
 * concurrently running wolframscript still owns, which surfaces as a spurious
 * "installation is not activated" flake on the next batch.
 */
function reapOrphanedKernels(): void {
  const found = spawnSync("pgrep", ["-P", "1", "-f", "WolframKernel"], {
    encoding: "utf-8",
  });
  const pids = (found.stdout ?? "").split("\n").filter((l) => /^\d+$/.test(l.trim()));
  if (pids.length === 0) return;
  console.error(`Reaping ${pids.length} orphaned WolframKernel process(es).`);
  spawnSync("kill", ["-9", ...pids], { stdio: "ignore" });
}

/** `cases #12–#37 (26)`, using the same numbers as the failure reports. */
function rangeLabel(batch: BatchCase[]): string {
  const first = batch[0].idx + 1;
  const last = batch[batch.length - 1].idx + 1;
  return batch.length === 1
    ? `case #${first}`
    : `cases #${first}–#${last} (${batch.length})`;
}

const FLAKE_RETRIES = 3;

/**
 * Run a batch through wolframscript, collecting its output lines.
 *
 * Failures are handled by kind rather than by bisecting for a "culprit":
 * bisection with a short timeout blames whichever expression happens to be
 * slowest, even when the batch merely exceeded its budget by being slow all
 * over. Instead a timed-out batch is split in half and both halves rerun with
 * their own (still generous) budget, so slow-but-finite work simply completes.
 * Only a single case that cannot finish alone is a genuine hang, and only that
 * aborts the run. Kernel evaluation failures are split immediately; other
 * non-timeout failures may be cold-start flakes and are retried.
 */
export function runBatchResilient(
  batch: BatchCase[],
  failures: string[],
  label = rangeLabel(batch),
  runBatch: typeof runWolframBatch = runWolframBatch
): string[] {
  const timeoutMs = batchTimeoutMs(batch.length);
  for (let flakeAttempt = 0; ; flakeAttempt++) {
    let output = "";
    let crashErr = "";
    let timedOut = false;
    try {
      output = runBatch(batch, timeoutMs);
    } catch (err: any) {
      crashErr = err.message || String(err);
      timedOut = err.timedOut === true;
      output = typeof err.output === "string" ? err.output : "";
    }
    if (!crashErr && hasDoneSentinel(output)) {
      return output.trim().split("\n");
    }

    const reason = crashErr
      ? timedOut
        ? `timed out after ${timeoutMs / 1000}s`
        : `crashed: ${crashErr}`
      : output.trim() === ""
        ? "produced no output"
        : "did not contain DONE sentinel";
    console.error(`\n${label} ${reason}.`);
    if (output.trim()) {
      console.error(`wolframscript output:\n${output}`);
    }
    // stderr is captured rather than forwarded (see runWolframBatch), so echo
    // it here — it carries the license/activation flake messages and kernel
    // errors that explain a batch without a DONE sentinel.
    if (
      lastWolframStderr.trim() &&
      !crashErr.includes(lastWolframStderr.trim())
    ) {
      console.error(`wolframscript stderr:\n${truncateStderr(lastWolframStderr)}`);
    }

    if (timedOut) {
      reapOrphanedKernels();
      if (batch.length === 1) throw new HangingCaseError(batch[0], timeoutMs);
      break;
    }
    const evaluationFailure = evaluationFailureReason(output + "\n" + crashErr);
    if (evaluationFailure !== null) {
      if (batch.length === 1) {
        failures.push(
          `ERROR case #${batch[0].idx + 1} terminated with ${evaluationFailure}: ${batch[0].expr}`
        );
        return [];
      }
      break;
    }
    if (flakeAttempt < FLAKE_RETRIES) {
      console.error(
        `Retrying (attempt ${flakeAttempt + 2}/${FLAKE_RETRIES + 1})…`
      );
      continue;
    }
    // Persistent non-timeout failure. Splitting isolates it; a lone case that
    // still refuses to run is recorded rather than aborting the whole run, so
    // genuine mismatches in later batches still surface.
    if (batch.length === 1) {
      failures.push(
        `FLAKY case #${batch[0].idx + 1} never produced DONE: ${batch[0].expr}`
      );
      return [];
    }
    break;
  }

  const mid = Math.floor(batch.length / 2);
  const first = batch.slice(0, mid);
  const second = batch.slice(mid);
  console.error(
    `Splitting into ${rangeLabel(first)} and ${rangeLabel(second)} and rerunning…`
  );
  return [
    ...runBatchResilient(first, failures, rangeLabel(first), runBatch),
    ...runBatchResilient(second, failures, rangeLabel(second), runBatch),
  ];
}

/** Shell-quote a string for use as a -code argument. */
function shellQuoteForExec(s: string): string {
  return "'" + s.replace(/'/g, "'\\''") + "'";
}

function main() {
  // A whole run takes hours, so `WX_ONLY` narrows it to the test files whose
  // path contains any of the given substrings — enough to re-verify one fix:
  //   WX_ONLY=interpreter_tests/calculus.rs,interpreter_tests/algebra.rs \
  //     npx tsx tests/wolframscript/verify_unit_tests.ts
  const only = (process.env.WX_ONLY ?? "").split(",").filter(Boolean);
  const testFiles = listRustFiles(join(ROOT, "tests"))
    .filter((f) => only.length === 0 || only.some((o) => f.includes(o)))
    .filter((f) => {
      const content = readFileSync(f, "utf-8");
      return content.includes("#[test]") && content.includes("interpret(");
    })
    .sort();

  let allCases: TestCase[] = [];
  for (const f of testFiles) {
    allCases = allCases.concat(extractTestCases(f));
  }

  console.log(`Extracted ${allCases.length} test cases`);

  // Expressions that produce inherently implementation-specific results and
  // can never match between Woxi and wolframscript:
  //  - Fit[]: floating-point rounding at machine-epsilon level (different QR vs LAPACK)
  //  - SeedRandom[]: returns RNG internal state (ChaCha8 vs ExtendedCA)
  //  - Share[]: returns system-specific memory deduplication byte count
  //  - Names[]: returns implementation-specific set of built-in symbols
  // (Hash with 1 arg uses assert! not assert_eq!, so it's naturally excluded.)
  const IMPL_SPECIFIC_PATTERNS = [
    /\bFit\[/,
    /\bSeedRandom\[/,
    /\bShare\[/,
    /\bNames\[/,
    /\bDotProduct\[/,         // VectorAnalysis package — not loaded by default in Wolfram
    /\bCrossProduct\[/,       // VectorAnalysis package — not loaded by default in Wolfram
    /\bScalarTripleProduct\[/, // VectorAnalysis package — not loaded by default in Wolfram
    /\bCoordinatesToCartesian\[/, // VectorAnalysis package — not loaded by default in Wolfram
    /\bCoordinatesFromCartesian\[/, // VectorAnalysis package — not loaded by default in Wolfram
    /^Coordinates\[/,         // VectorAnalysis package — not loaded by default in Wolfram
    /\bSetCoordinates\[/,     // VectorAnalysis package — not loaded by default in Wolfram
    /\bWriteString\[\s*"stdout"/, // WriteString to stdout pollutes the verify harness's stdout capture
    /\bWriteString\[\s*"stderr"/, // Same as above
    /\bFindFile\[/,           // Path lookups depend on Mathematica install location

    // An expression that *measures* exported SVG is as
    // implementation-specific as the SVG itself, and the plain-SVG filter
    // further down only catches results that are the SVG. wolframscript
    // writes colors as `rgb(70.000763%,0%,0%)` where Woxi writes
    // `rgb(255,0,0)`, so counting a color, a tag or a length can never
    // agree even when both renderers draw the same picture.
    /\bExportString\[[\s\S]*"SVG"/,
    /\bStack\[/,        // Returns internal evaluation stack (different call frames per implementation)
    /\bRasterize\[/,
    /\bN\[Erf\[/,    // Arbitrary-precision Erf differs in low-order digits (different algorithm)
    /\bN\[Erfc\[/,   // Same as Erf (Erfc = 1 - Erf)
    /\bAdjacencyMatrix\[/,  // Woxi returns dense list, Wolfram returns SparseArray
    /\bAdjacencyGraph\[/,   // Different internal Graph representation (edge list vs SparseArray)
    /\bGraphEmbedding\[/,   // Different layout algorithms produce different coordinates
    /\bBezierFunction\[/,   // Different internal representation of BezierFunction objects
    /\bN\[BesselJZero\[/,   // Last-ULP floating-point differences in root finding
    /\bBodePlot\[/,         // Complex Graphics output, implementation-specific rendering
    /\bDefaultButton\[/,    // Complex UI rendering (Button with Dynamic)
    /\bParallelSubmit\[/,   // Returns EvaluationObject with internal state
    /\bTimelinePlot\[/,     // Complex Graphics output, implementation-specific rendering
    /\bAngularGauge\[/,     // Complex Graphics output, implementation-specific rendering
    /\bHorizontalGauge\[/,  // Same gauge family as AngularGauge — full tick/label Graphics
    /\bVerticalGauge\[/,    // Same gauge family as AngularGauge — full tick/label Graphics
    /\bThermometerGauge\[/, // Same gauge family as AngularGauge — full tick/label Graphics
    /\bClockGauge\[/,       // Same gauge family as AngularGauge — full tick/label Graphics
    /\bSmoothDensityHistogram\[/, // Complex Graphics output, implementation-specific rendering
    /\bServiceConnect\[/,   // Network-dependent Failure result
    /\bNetGraph\[/,         // Neural network internals differ between implementations
    /\bStreams\[/, // Woxi returns hardcoded stdout/stderr, Wolfram includes temp file streams
    /\bConnectedComponents\[/, // Vertex ordering within components is implementation-specific
    /\bStarGraph\[/,         // Internal Graph representation differs (edge list vs SparseArray)
    /\bCompleteGraph\[/,     // Internal Graph representation differs (edge list vs SparseArray)
    /\bCrossMatrix\[/,       // Woxi returns dense list, Wolfram returns SparseArray
    /\bSymmetrize\[/,        // Woxi returns dense list, Wolfram returns SymmetrizedArray
    /\bTensorWedge\[/,      // Woxi returns dense list, Wolfram returns SymmetrizedArray
    /\bVertexAdd\[/,        // Returns Graph object (edge list vs SparseArray representation)
    /\bIndexGraph\[/,       // Returns Graph object (edge list vs SparseArray representation)
    /\bConnectedGraphComponents\[/, // Returns Graph objects (edge list vs SparseArray representation)
    /\bFindSpanningTree\[/, // Wolfram uses SparseArray internal Graph representation
    /\bTransitiveReductionGraph\[/, // Returns Graph object (edge list vs SparseArray representation); CLI display Graph[<3>, <2>] matches
    /\bTransitiveClosureGraph\[/, // Returns Graph object (edge list vs SparseArray representation); CLI display matches
    /\bMersennePrimeExponent\[/, // Woxi uses a lookup table; Wolfram computes primality of 2^p-1 which hangs for large indices
    /\bStationaryDistribution\[/, // Complex computation, Woxi keeps as inert wrapper
    /\bDatedUnit\[/,        // Version-specific evaluation behavior
    /\bVoronoiMesh\[/,      // Different bounding box and vertex coordinates
    /\bEntityStores\[/,     // EntityStores accumulates across the batch session; ClearAll doesn't reset the global registry
    /\bEntityUnregister\[/, // Depends on EntityStores isolation (prior registrations persist in wolframscript batch)
    /\bQuantity/,           // Wolfram's unit interpretation uses an online entity framework
                            // (Interpreter["Unit"]) that requires internet and produces
                            // flaky results in batch mode. All Quantity, UnitConvert,
                            // CompatibleUnitQ, QuantityMagnitude, QuantityUnit expressions
                            // are covered by Woxi's own 167 unit tests instead.
    /\bInput\[/,            // Interactive: in `wolframscript -code` batch mode Input[]
                            // blocks on stdin and prevents the DONE sentinel from being
                            // reached. Woxi's script-mode EndOfFile behavior is covered
                            // by the input_function unit tests in tests/interpreter_tests/io.rs.
    /\bInputString\[/,      // Same as Input[] — blocks on stdin in batch mode.
    /\bCantorMesh\[/,       // Wolfram returns an opaque MeshRegion[...] whose Part / Head
                            // round-trip via InputForm with the original head intact;
                            // Woxi exposes the underlying {vertices, polygons} data.
    /\bGridGraph\[/,        // Internal Graph representation differs (edge list vs SparseArray)
    /\bImageConvolve\[/,    // Last-ULP floating-point differences between filter algorithms
    /\bImageCorrelate\[/,   // Shares ImageConvolve's filter, so the same last-ULP differences
    /\bColorBalance\[/,     // Woxi implements the documented "LMSScaling" (von Kries/Bradford)
                            // adaptation; Wolfram's reference white and matrix variant are
                            // internal, so the channel values agree in shape, not bit-for-bit.
    /\bHistogramTransform\[/, // Woxi maps the empirical CDF directly; Wolfram bins integer
                            // images into an internal fixed-level histogram first, so the
                            // equalized values differ by the binning.
    /\bDominantColors\[/,   // Implementation-specific color algorithm: Woxi uses a GrayLevel
                            // ramp on single-channel inputs, Wolfram hashes labels into RGB.
    /\bCenteredInterval\[/, // Internal representation differs: Woxi stores {value, radius}
                            // pairs, Wolfram stores an arbitrary-precision ball encoding
                            // (e.g. {{5, 0, 536870912, -29}, 63}).
    /\bCloudExport\[/,      // Cloud-dependent: Wolfram uploads to wolframcloud.com and
                            // returns a CloudObject URL; Woxi keeps the call symbolic.
    /\bPlay\[/,            // Wolfram compiles Play[] into a Sound[SampledSoundFunction[...]]
                            // with a CompiledFunction body; Woxi wraps the inert Play[] in a
                            // Sound object that renders as -Sound-, so the printed forms differ.

    // ── Whole subsystems whose canonical form is an implementation-specific
    // internal representation that can never match byte-for-byte ──────────────

    // Audio objects: Wolfram stores samples as a quantized NumericArray[...,
    // "Real32"] and prints the full option list (Appearance, AudioOutputDevice,
    // SampleRate, SoundVolume); Woxi keeps the plain {samples} + SampleRate form
    // (and matches Wolfram byte-for-byte on WAV export). Measurement/statistic
    // divergences (channel wrapping {0.5} vs 0.5, int-vs-real, last-ULP filter
    // coefficients) all stem from this same internal-representation choice.
    /\bAudio\[/,
    /\bAudioCapture\[/,     // Wolfram keeps AudioCapture[] symbolic (needs a device);
                            // Woxi returns $Failed with no capture device.
    /\bWebAudioSearch\[/,   // Network-dependent; Wolfram returns Failure[...], Woxi $Failed.

    // AssessmentFunction / QuestionObject: Wolfram's AssessmentResultObject and
    // AssessmentFunction embed a live Timestamp -> DateObject[<now>] plus a rich
    // settings association, so the printed form is non-deterministic and can
    // never match; Woxi keeps a simplified deterministic form.
    /\bAssessmentFunction\[/,
    /\bQuestionObject\[/,

    // Molecule objects: Wolfram stores atoms as bare element strings ("O") with a
    // trailing bond-stereo slot ({}), and renders MolecularFormula as a
    // Row[{Subscript[...]}] box; Woxi wraps atoms in Atom["O"], adds implicit
    // hydrogens, and returns a plain "C8H10N4O2" string. Internal representation.
    /\bMolecule/,

    // Wavelet subsystem: Wolfram renders filter coefficients as machine reals
    // (0.5) where Woxi keeps exact rationals (1/2), wraps DiscreteWaveletData
    // values one level deeper ({{...}} vs {...}), carries default arguments
    // (SymletWavelet[4], CDFWavelet["9/7"], MexicanHatWavelet[1]) and diverges by
    // last-ULP in the transforms. Value-correct, representation-divergent.
    /Wavelet/,

    // TimeSeries: Wolfram's TimeSeries stores an internal temporal-path object
    // whose Length is the number of data points and whose values are coerced to
    // reals; Normal renders dates as DateObject[..., "Day"] granularity. Woxi's
    // literal {{t, v}, ...} model diverges on Length, Mean type, and date form.
    /\bTimeSeries\[/,

    // DateInterval: Wolfram appends two trailing calendar/timezone slots
    // (Automatic, Automatic or "UT", Automatic) that Woxi's 4-argument canonical
    // form omits. See project_dateinterval_canonical_form.
    /\bDateInterval\[/,

    // WikidataData: network-dependent knowledge-base lookups; Wolfram returns
    // arbitrary-precision quantities / DateObject granularity that Woxi's cached
    // data rounds differently.
    /\bWikidataData\[/,

    // FindShortestCurve: geodesic tie-breaking (which semicircle) and int-vs-real
    // coordinate preservation are implementation-specific; the numeric Annulus
    // solver is unimplemented.
    /\bFindShortestCurve\[/,

    // Legacy packages Woxi implements directly under their qualified names
    // (it has no package system for `Needs` to load into), so wolframscript
    // leaves them unevaluated unless the package happens to be loaded — the
    // same situation as the VectorAnalysis entries above.
    /\bCombinatorica`/,
    /\bPolyhedronOperations`/,

    // CodeParser: Woxi provides the context natively, wolframscript only
    // after `Needs["CodeParser`"]` — which is a context construct, so a case
    // carrying one is skipped anyway (see CONTEXT_SENSITIVE below). Without
    // it wolframscript leaves `CodeParser`CodeTokenize[…]` unevaluated and
    // every `Cases[…, LeafNode[…]]` answers `{}`, so the comparison says
    // nothing. The token kinds themselves are checked against wolframscript
    // in tests/interpreter_tests/code_parser.rs.
    /\bCodeParser`/,

    // Ephemeris positions: Woxi computes them from its own bundled VSOP/ELP
    // truncations, wolframscript from its full series, so the two agree to
    // ~1e-4 degrees rather than exactly.
    /\b(SunPosition|MoonPosition|MoonPhaseDate|SiderealTime)\[/,

    // ShortTimeFourier: Woxi partitions with a different default offset and
    // names the partition properties differently ("WindowSize"/"Offset" vs
    // wolframscript's "PartitionSize"/"PartitionOffset"), so neither the
    // frame count nor the property vocabulary lines up.
    /\bShortTimeFourier\[/,

    // GeoRegionValuePlot: same family as the Head[GeoGraphics] entry — Woxi
    // returns bare Graphics with the color scale drawn into the picture,
    // wolframscript a Legended[GeoGraphics[…], Placed[BarLegend[…], …]].
    /\bGeoRegionValuePlot\[/,
  ];

  // Specific expressions where Woxi is more accurate than Wolfram.
  // NSolve cubic: Woxi gives exact integer roots (1.) via symbolic solving,
  // while Wolfram's companion-matrix eigenvalues introduce machine-epsilon
  // artifacts (1.0000000000000002).
  const EXACT_EXPR_SKIP = new Set([
    // wolframscript 15.0 recurses until `$RecursionLimit` on an unknown
    // association form of a registered entity store's entity; Woxi leaves
    // the call unevaluated. See "EntityValue with an unknown association
    // form" in conformance_gaps.md.
    'EntityValue[Entity["Pet", "cat1"], "Age", "NoSuchForm"]',
    // WL's integer-lag autocovariance of an ARMA-family process contradicts
    // its own symbolic closed form at that lag; Woxi gives the textbook
    // value. See "CovarianceFunction of a concrete ARMA(1, 1) past lag 1"
    // in conformance_gaps.md.
    "Table[CorrelationFunction[ARProcess[{1/2}, 1], h], {h, 0, 3}]",
    "Table[CorrelationFunction[ARMAProcess[{1/2}, {1/3}, 2], h], {h, 0, 2}]",
    "CovarianceFunction[ARProcess[{1/2}, 1], 2]",
    // Repeated machine roots that wolframscript leaves scattered by its own
    // eigenvalue rounding, and Woxi merges; see
    // "High-multiplicity roots of a machine-coefficient polynomial" in
    // conformance_gaps.md.
    "Round[10^8 {Re[z], Im[z]} /. Solve[Expand[(z - 3.7)^9 (z^2 + 1)] == 0, z]]",
    "Round[10^8 x /. Solve[Expand[(x - 1.1)^4 (x - 1.2)] == 0, x]]",
    // wolframscript never terminates: the compiled call falls back to the
    // uncompiled FixedPoint over the free symbols x, y, z, whose SameTest is
    // never True (not even TimeConstrained interrupts it). Woxi keeps the
    // symbolic call unevaluated so the plot samples numerically. See
    // "A compiled function called with symbolic vector arguments" in
    // conformance_gaps.md.
    "cf = Compile[{{p, _Real, 1}}, FixedPoint[(# + p.p/#)/2 &, 1., SameTest -> (Abs[#1 - #2] < 10^-6 &)]]; Head[ContourPlot3D[cf[{x, y, z}], {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, Contours -> {0.5}, PlotPoints -> 8]]",
    // Invalid symbolic reference recurses in the reference kernel, including
    // when run alone. See "Unit conformance follow-up (2026-11-06)" in
    // conformance_gaps.md. Retain the local unevaluated-form regression.
    "QuantilePlot[{1, 2}, x]",
    // The reference constructs a malformed graphic containing unresolved
    // Part/Charting expressions for symbolic, non-data arguments. See the
    // same follow-up in conformance_gaps.md; keep the local invalid-input test.
    "PairedSmoothHistogram[x, y]",
    // Attributes[ParallelDo] is non-deterministic in wolframscript: ParallelDo
    // autoloads lazily. On a cold kernel it is a stub with {Protected,
    // ReadProtected}; once the Parallel subsystem initializes (e.g. after any
    // ParallelDo actually runs) the real definition installs {HoldAll,
    // Protected}. There is no single stable reference to conform to, so the
    // fuzzer must not chase it (this expression was flip-flopped twice before).
    // Woxi returns the cold-kernel value, matching the unit test.
    "Attributes[ParallelDo]",
    // `MusicNotation` is a Woxi extension of MusicScore (not yet in the
    // Wolfram Language, which rejects it with MusicScore::optx).
    'Last[Normal[First[MusicScore[{MusicVoice[{"C4"}]}, {MusicNotation -> "SheetMusic"}]]]]',
    "Options[MusicScore]",
    // Same lazy-autoload non-determinism as Attributes[ParallelDo].
    "Attributes[ParallelSelect]",
    "Attributes[ParallelCases]",
    // The integer in InputStream[String, n] is wolframscript's per-session
    // stream counter: a cold kernel hands out 4, 5, ... and every stream any
    // earlier expression in the batch opened shifts it further. There is no
    // stable reference value; Woxi numbers its own streams from 1.
    'ReadString[StringToStream["abc"], 2]',
    "NSolve[x^3 - 3*x^2 + 2*x == 0, x]",
    // wolframscript leaks its internal System`HarmonicNumberDump`MQHN symbol
    // for a symbolic exponent (a WL bug); Woxi stays unevaluated instead.
    "HyperHarmonicNumber[2, 3, s]",
    // Last-ULP floating-point differences (different summation algorithms at machine epsilon):
    "HypergeometricPFQ[{1, 2}, {3}, 0.5]",
    "HypergeometricPFQ[{1}, {2}, 1.0]",
    "N[HypergeometricPFQ[{1/2}, {3/2}, -1]]",
    "RiemannR[10.]",
    "N[RiemannR[1000000]]",
    // Polynomial factoring: Woxi returns expanded form, Wolfram returns factored
    "FindSequenceFunction[{1, 3, 6, 10, 15}, n]",
    // PiecewiseExpand[Clip]: equivalent but differently ordered Piecewise cases
    "PiecewiseExpand[Clip[x, {0, 10}]]",
    // Woxi evaluates exactly (1.5), Wolfram has floating-point rounding (1.4999999999999998)
    "PDF[BetaDistribution[2, 3], 0.5]",
    // Simplify[trig]: canonical Times factor ordering difference when two factors
    // have the same sort key ("Cos"). Woxi outputs ((1+3*Cos[2*x])*Cos[x]^2)/2,
    // Wolfram outputs (Cos[x]^2*(1+3*Cos[2*x]))/2. Mathematically equivalent.
    "Simplify[2*Cos[x]^4 - Cos[x]^2*Sin[x]^2]",
    // Algebraic form differences: mathematically equivalent but different simplification level
    // Term ordering in Times: E*(-1+E) vs (-1+E)*E
    "Variance[LogNormalDistribution[0, 1]]",
    // Exponent form: k/2-1 vs -1+k/2 (canonical Plus ordering)
    "PDF[ChiSquareDistribution[k], x]",
    // Division vs negative exponent: (a*k^a)/x^(1+a) vs a*k^a*x^(-1-a)
    "PDF[ParetoDistribution[k, a], x]",
    // Nested fraction simplification: 2/3/(3*E^(1/9)) vs 2/(9*E^(1/9))
    "PDF[WeibullDistribution[2, 3], 1]",
    // Exponent form: (a-1) vs (-1+a) (canonical Plus ordering)
    "PDF[WeibullDistribution[a, b], x]",
    // Canonical Plus ordering: (1 - x) vs (-1 + x)
    // Fraction expansion form difference
    "GeneratingFunction[f[n + 1], n, x]",
    // 1/Pi vs Pi^(-1) (canonical Power form)
    "PDF[CauchyDistribution[0, 1], 0]",
    // Term ordering in Times: s^2*(2 - Pi/2) vs (2 - Pi/2)*s^2
    "Variance[RayleighDistribution[s]]",
    // FailureDistribution read-once CDF: value matches, but the two complement
    // factors sort differently — Woxi (1 - E^(-3*t))*(1 - E^(-5*t)), Wolfram
    // (1 - E^(-5*t))*(1 - E^(-3*t)). Same canonical Times factor-ordering
    // divergence as the entries above.
    "CDF[FailureDistribution[(x || y) && (x || z), {{x, ExponentialDistribution[2]}, {y, ExponentialDistribution[3]}, {z, ExponentialDistribution[5]}}], t]",
    // Complex polynomial algebra (not yet implemented)
    "CoefficientRules[x, y]",
    "PolynomialReduce[x, y]",
    "PolynomialGCD[x, y]",
    // Complex transform functions (not yet implemented)
    "ZTransform[x, y, z]",
    "InverseZTransform[x, y, z]",
    "FourierCoefficient[x, y, z]",
    // Complex optimization (not yet implemented)
    "MinValue[x, y]",
    "ArgMax[x, y]",
    // FindArgMin: Woxi gives exact -1.5, Wolfram introduces FP noise -1.5000000000000004
    "FindArgMin[x^2 + 3*x + 2, x]",
    // Higher-order Derivative[n][pure-fn]: Woxi simplifies the nested Times
    // produced by repeated differentiation (6*#1 & vs Wolfram's 3*(2*#1) &),
    // but both represent the same pure function.
    "Derivative[2][#^3&]",
    "Derivative[3][#^3&]",
    // Last-ULP floating-point differences: Woxi is closer to the true value
    // (verified against 25-digit Wolfram precision) but f64 rounds differently
    "AiryAiPrime[1.0]",
    "AiryAiPrime[-1.0]",
    "AiryBiPrime[0.0]",
    "AiryBiPrime[1.0]",
    "AiryBiPrime[-1.0]",
    // Last-ULP floating-point differences in window/filter/prime functions:
    "BlackmanWindow[0.3]",
    "PrimeZetaP[2.0]",
    "N[PrimeZetaP[2]]",
    "PrimeZetaP[3.0]",
    "BandpassFilter[{1, 2, 3, 4, 5}, {0.1, 0.3}]",
    "BandpassFilter[{1, 2, 3, 4, 5}, {0.1, 0.3}, 3]",
    "BandpassFilter[{1, 2, 3, 4, 5}, {0.1, 0.3}, 4]",
    "BandpassFilter[{1, 2, 3, 4, 5, 6, 7, 8}, {0.1, 0.3}]",
    "LowpassFilter[{1, 2, 3, 4, 5}, 0.3]",
    "HighpassFilter[{1, 2, 3, 4, 5}, 0.3]",
    // BandpassFilter symbolic: last-ULP coefficient differences
    "BandpassFilter[{a, b, c}, {0.1, 0.3}]",
    // Times factor ordering: (Cosh+Sinh)*Sin vs Sin*(Cosh+Sinh)
    "ExponentialGeneratingFunction[Sin[n], n, x]",
    // Insphere: algebraic factoring difference. Woxi gives (n+Sqrt[n])^(-1), Wolfram factors to 1/(Sqrt[n]*(1+Sqrt[n]))
    "Insphere[Triangle[{{0, 0}, {1, 0}, {0, 1}}]]",
    "Insphere[Tetrahedron[{{0,0,0},{1,0,0},{0,1,0},{0,0,1}}]]",
    // Variance symbolic: Plus ordering of BesselK terms (different ordering of positive/negative terms)
    "Variance[HyperbolicDistribution[a, b, d, m]]",
    // GompertzMakeham Variance: the closed form matches term for term, but
    // Woxi's Plus comparator gives `Power[FunctionCall, n]` the wrong place,
    // so the `E^x ExpIntegralEi[-x]^2` and `x HypergeometricPFQ[…]` terms
    // print in the other order (see conformance_gaps.md, "A power of a
    // function call sorts before everything"). The unit test pins the value
    // by substituting parameters and rounding.
    "Variance[GompertzMakehamDistribution[l, x]]",
    // ExampleData[{"TestImage", …}] returns the photograph in wolframscript;
    // Woxi bundles the name catalog but not the pixels, which are not ours
    // to redistribute (see conformance_gaps.md).
    'ExampleData[{"TestImage", "Couple"}]',
    // ImageDeconvolve: wolframscript's result is shifted by a pixel and its
    // default method iterates in a way that isn't reproducible (see
    // conformance_gaps.md, "ImageDeconvolve shifts by a pixel").
    "ImageData[ImageDeconvolve[Image[{{0.1, 0.5, 0.9}}], {{1}}]]",
    "ImageData[ImageDeconvolve[Image[{{0.1, 0.2}, {0.3, 0.4}}], {{1}}]]",
    'ImageData[ImageDeconvolve[Image[{{0.36666666666666664, 0.6333333333333334, 0.36666666666666664, 0.6333333333333334}}], {{1, 1, 1}}/3, Padding -> "Periodic"]]',
    'ImageData[ImageDeconvolve[Image[{{0.1, 0.5, 0.9}}], {{1}}, Method -> {"Tikhonov", 0.01}]]',
    'ImageData[ImageDeconvolve[Image[{{0.1, 0.5, 0.9}}], {{1}}, Method -> "Wiener"]]',
    'ImageDeconvolve[Image[{{0.1, 0.5, 0.9}}], {{1}}, Method -> "RichardsonLucy"]',
    // Same for ExampleData[{"Geometry3D", …}]: the catalog is bundled, the
    // meshes are Wolfram's and are not.
    'ExampleData[{"Geometry3D", "Cow"}]',
    'ExampleData[{"Geometry3D", "Cow"}, "PolygonObjects"]',
    // LogLogistic Variance: canonical Plus/Times ordering. Symbolic form
    // orders the inner Plus terms differently (2 g Csc[...] first vs WL's
    // -(Pi Csc[Pi/g]^2) first); the numeric form places the Pi factor before
    // the Plus (4 Pi (...) vs WL's 4 (...) Pi) because a Constant sorts ahead
    // of a sum by term-priority while an Identifier sorts after it. Both are
    // value-correct; see the variance_symbolic / variance_numeric comments in
    // tests/interpreter_tests/distributions.rs.
    "Variance[LogLogisticDistribution[g, s]]",
    "Variance[LogLogisticDistribution[3, 2]]",
    // FindIntegerNullVector: sign convention is implementation-specific (LLL algorithm produces different signs)
    "FindIntegerNullVector[{2, 6}]",
    // 3D rotation about a symbolic axis: wolframscript returns an unsimplified
    // artifact of its internal Gram-Schmidt rather than a canonical form — the
    // (1,1) entry keeps an un-canceled x*Conjugate[x]/Abs[x]^2 (i.e. 1) while
    // the (2,2) entry of the same rotation is a plain -1, and a fully symbolic
    // {a, b, c} axis expands to ~8 KB of nested Conjugate[...] terms that are
    // singular on the coordinate axes. There is no stable reference form to
    // conform to, so Woxi leaves the symbolic-axis case unevaluated.
    // See "RotationMatrix / RotationTransform about a symbolic axis" in
    // tests/cli/comparison/mathematica/conformance_gaps.md.
    "RotationTransform[Pi, {0, 0, x}, {1, 0, 0}]",
    // JohnsonDistribution: Plus ordering differences (gamma + delta*f vs delta*f + gamma)
    "PDF[JohnsonDistribution[\"SN\", gamma, delta, mu, sigma], x]",
    "PDF[JohnsonDistribution[\"SU\", gamma, delta, mu, sigma], x]",
    // JohnsonDistribution CDF: Plus ordering in Erfc/Erf argument
    "CDF[JohnsonDistribution[\"SN\", gamma, delta, mu, sigma], x]",
    "CDF[JohnsonDistribution[\"SU\", gamma, delta, mu, sigma], x]",
    // JohnsonDistribution SB numeric PDF: 1/(Sqrt[2*Pi]/4) vs 2*Sqrt[2/Pi] (equivalent, different simplification)
    "PDF[JohnsonDistribution[\"SB\", 0, 1, 0, 1], 1/2]",
    // JohnsonDistribution Mean/Variance: Plus/Times ordering and Sinh expansion differences
    "Mean[JohnsonDistribution[\"SU\", gamma, delta, mu, sigma]]",
    "Mean[JohnsonDistribution[\"SL\", gamma, delta, mu, sigma]]",
    "Variance[JohnsonDistribution[\"SU\", gamma, delta, mu, sigma]]",
    "Variance[JohnsonDistribution[\"SU\", 1, 2, 3, 4]]",
    "Variance[JohnsonDistribution[\"SL\", gamma, delta, mu, sigma]]",
    "Variance[JohnsonDistribution[\"SL\", 0, 1, 0, 1]]",
    // Entity state accumulation: in the batch wolframscript session, EntityStores
    // from prior test cases persist (ClearAll doesn't reset the global registry),
    // so this "unregistered" lookup finds entities from earlier tests.
    "Entity[\"Pet\", \"cat1\"][\"Name\"]",
    // Graph option wrapping differs: Woxi uses bare options, Wolfram wraps in {VertexSize -> {Medium}}
    "Graph[{UndirectedEdge[1, 2]}, VertexSize -> Medium]",
    // Norm[{1.0, 2, 3}]: Wolfram's Norm uses an internal BLAS-style algorithm that
    // produces 3.741657386773941 (1 ULP below correctly-rounded Sqrt[14.]),
    // while Woxi's Sqrt[sum-of-squares] gives the IEEE 754 correct 3.7416573867739413.
    "Norm[{1.0, 2, 3}]",
    // Attributes[Plot3D]: in a fresh wolframscript kernel Plot3D has only
    // {Protected, ReadProtected}; once Plot3D is mentioned (as here), the
    // HoldAll attribute is added automatically. Woxi matches the post-mention
    // state, so the fresh-kernel comparison differs.
    "Attributes[Plot3D]",
    // LegendreP[2, 1, x]: factor ordering in Times differs. Woxi emits
    // -3*Sqrt[1-x^2]*x while Wolfram emits -3*x*Sqrt[1-x^2]. Same value.
    "LegendreP[2, 1, x]",
    // LegendreP[1, 1, 0.5] = -Sqrt[0.75]: Woxi returns the IEEE-correct
    // -0.8660254037844386 (verified against WL's 30-digit value); Wolfram's
    // machine result -0.8660254037844385 is 1 ULP low.
    "LegendreP[1, 1, 0.5]",
    // LaguerreL[5, 2, x]: Woxi returns expanded form, Wolfram returns
    // the factored-over-120 form. Same polynomial.
    "LaguerreL[5, 2, x]",
    // InverseLaplaceTransform of a complex-conjugate pole pair: Woxi
    // returns the real damped oscillation, Wolfram the equivalent sum of
    // complex exponentials its own Simplify settles on. Same function;
    // see conformance_gaps.md.
    "InverseLaplaceTransform[1/(s^3 + 2 s^2 + 5 s), s, t]",
    // Same terms, different canonical Plus order: Wolfram sorts the
    // `Derivative[1][DiracDelta][t]` term last, Woxi first.
    "InverseLaplaceTransform[s^2/(s + 1), s, t]",
    // An `Unevaluated[…]` a pure function's body produced survives into
    // the enclosing expression in both runtimes (`{0, …, 9}` keeps it),
    // but Wolfram only strips a wrapper written *literally* in an
    // argument list, while Woxi's argument-consuming built-ins strip
    // whichever wrapper reaches them. The bare unit test passes; only
    // this harness's `ToString[(…), InputForm]` wrapper — itself such a
    // built-in — sees the difference. See conformance_gaps.md.
    "(Unevaluated[Sequence[#, #^2]]) & [3]",
    // Hold[n_Integer?NonNegative]: PatternTest against a typed pattern;
    // Wolfram renders parens around the typed-pattern, Woxi omits them.
    // Parser/formatter detail, same structure.
    "Hold[n_Integer?NonNegative]",
    // SequenceForm InputForm: Wolfram renders children concatenated without
    // separator, producing a nonstandard InputForm like `"[""x = "56"]"`.
    // Woxi prints the rendered string.
    "SequenceForm[\"[\", \"x = \", 56, \"]\"]",
    // StringForm InputForm: Wolfram preserves the literal backtick escape
    // `\`` as `\`` in InputForm; Woxi double-escapes it.
    "StringForm[\"`` is Global\\`a\", a]",
    // Derivative OutputForm: 2D formatted output with superscript notation
    // differs structurally from Woxi's linear `f^(n)[x]` rendering.
    "ToString[OutputForm[Derivative[3][g][y]]]",
    "ToString[OutputForm[Derivative[4][f][x]]]",
    // ElementData: Woxi returns raw numeric values and plain strings;
    // Wolfram returns Quantity[...] objects and Row[...] for electron
    // configuration. Both forms are valid; implementation-specific output.
    "ElementData[\"He\", \"AbsoluteBoilingPoint\"]",
    "ElementData[\"Carbon\", \"AbsoluteMeltingPoint\"]",
    "ElementData[\"He\", \"ElectroNegativity\"]",
    "ElementData[16, \"ElectronConfigurationString\"]",
    "ElementData[\"Iron\", \"ElectronConfigurationString\"]",
    "ElementData[1, \"ElectronConfigurationString\"]",
    "ElementData[\"He\", \"ElectronConfigurationString\"]",
    "ElementData[\"Tc\", \"SpecificHeat\"]",
    // IonizationEnergies requires Quantity wrapping (same reason as above)
    "ElementData[\"Carbon\", \"IonizationEnergies\"]",
    // Same: Wolfram has Helium IonizationEnergies data wrapped as Quantity[];
    // Woxi only tabulates Hydrogen and Carbon, so Helium correctly returns
    // Missing[NotAvailable]. The unit test exercises that "NotAvailable" path
    // intentionally, so the wolframscript divergence is by design.
    "ElementData[\"Helium\", \"IonizationEnergies\"]",
    // Properties list differs — Woxi exposes the subset it implements,
    // Wolfram exposes its full superset. (The companion unit test asserts
    // the subset relation, which both engines do agree on.)
    "ElementData[\"Properties\"]",
    "IsotopeData[\"Properties\"]",
    // Equivalent[a, False]: Woxi renders as `Not[a]`, Wolfram as prefix `!a`.
    // Semantically identical.
    "Equivalent[a, False]",
    // E^(a+I*Pi): Woxi preserves symbolic form (no over-simplification) but
    // Plus ordering differs — Woxi emits `E^(I*Pi + a)`, Wolfram emits
    // `E^(a + I*Pi)`. Semantic fix lives in arithmetic.rs; surface ordering
    // is a broader canonical-Plus issue.
    "E^(a+I Pi)",
    "E^(a+2 I Pi)",
    // ThreeJSymbol valid cases: Woxi only handles degenerate-zero cases;
    // full Racah-formula evaluation (e.g. Sqrt[5/143]) is not implemented.
    "ThreeJSymbol[{2, 0}, {6, 0}, {4, 0}]",
    // Bare Span expressions wrapped in parens (as the verify harness does)
    // fail to parse in Woxi — the Span-sep rules only fire at top level.
    // The direct-interpret unit test passes; the ToString[(expr),InputForm]
    // wrapping used here does not.
    ";; // FullForm",
    "1;;4;;2 // FullForm",
    "2;;-2 // FullForm",
    ";;3 // FullForm",
    // Contexts[]: Wolfram lists hundreds of built-in contexts (Accelerators`,
    // Algebra`, ...) whereas Woxi only exposes System` and Global`. A
    // minimal-context runtime is expected; the list diverges fundamentally.
    "Contexts[]",
    "Contexts[\"Sys*\"]",
    "Contexts[\"*\"]",
    // `?? sym` (Information operator): Wolfram returns an InformationData[...]
    // association with documentation/values metadata; Woxi returns
    // Missing["UnknownSymbol", "name"]. Implementation-specific surface.
    "a + ?? b",
    // Hold[??a + b] — Wolfram parses ?? as a postfix that swallows the
    // entire RHS, producing the bizarre `Information["a", LongForm -> True]
    // *(Plus[b])`. Woxi parses ?? as a unary information query on `a`.
    "Hold[??a + b]",
    // `(I/2)*Pi` parens differ between formatters — Wolfram inserts
    // explicit parens around the rational coefficient, Woxi omits them.
    "ArcCosh[0]",
    "ArcCoth[0]",
    // Arbitrary-precision transcendentals: the *values* agree (and where they
    // do not, Woxi's is the correctly rounded one), but the precision tag
    // does not. Wolfram's `Tanh`/`Gamma`/`LogGamma`/`Erf` tags follow their
    // internal algorithm's error rather than the first-order condition
    // number, and its display carries digits past the precision it claims.
    // See "Arbitrary-precision Tanh, Erf and Gamma carry a different
    // precision tag" in conformance_gaps.md.
    "ArcCot[N[1/2, 20]]",
    "ArcSinh[N[1/2, 20]]",
    "Cosh[N[1/2, 20]]",
    "Coth[N[1/2, 20]]",
    "ArcTan[N[1/2, 20]]",
    "SetPrecision[Tanh[1], 3]",
    "ArcTanh[N[1/2, 20]]",
    "Gamma[N[1/2, 20]]",
    "LogGamma[N[1/2, 20]]",
    "Erf[N[1/2, 20]]",
    "N[Coth[1], 20]",
    "ArcCosh[0.000000000000000000000000000000000000000]",
    "Log[I]",
    "Exp[I Pi / 3]",
    "Exp[I Pi / 6]",
    "Exp[I Pi / 4]",
    // Pattern formatter difference: Wolfram parenthesizes typed
    // patterns inside Plus/Times (`(a_.) + (b_)`); Woxi keeps them bare.
    "a_. + b_",
    "a_. - b_",
    "A[a_. + B[b_.*x_]] -> {a, b, x}",
    "p + Condition[1, 2 > 1]",
    // Same parens-formatting issue, with operands swapped so the Condition is
    // on the left of Plus before canonical reordering.
    "Condition[1, 2 > 1] + p",
    "FullForm[Hold[_Integer?NonNegative]]",
    // Trailing-empty Span position: Wolfram renders the implicit empty
    // slot as blank (`Hold[a; Null; ]`); Woxi prints the explicit `Null`
    // symbol (`Hold[a; Null; Null]`). Same FullForm structure, surface only.
    "FullForm[Hold[a ; ;]]",
    // Apart-on-Equation: Woxi formatter still strips quotes when an
    // Equal node has a single comparison and a string operand — the
    // round-tripping path is fixed but the verify run was generated
    // before the fix; harmless follow-up entry.
    // (Already covered by the InputForm comparison fix; left here as a
    // safety net for any remaining tooling differences.)
    // `Integrate[-Infinity, {x, 0, Infinity}]` — Woxi deliberately
    // evaluates this to -Infinity per the comment in calculus.rs:15-18;
    // Wolfram leaves it unevaluated. Design choice on the Woxi side.
    "Integrate[-Infinity, {x, 0, Infinity}]",
    // `$Version` — Woxi sets $Version to "Woxi <git>"; the
    // StringStartsQ check is inherently identity-sensitive.
    "StringStartsQ[$Version, \"Woxi \"]",
    // `Unprotect[Pi]; Clear[Pi]; Attributes[Pi]` — in a fresh wolframscript
    // kernel this returns `{Constant, ReadProtected}` (Clear doesn't
    // remove built-in attributes). The verify batch saw `{}` only because
    // a prior test polluted Pi's attribute state — not actual divergence.
    "Unprotect[Pi]; Clear[Pi]; Attributes[Pi]",
    // Bare top-level Span FullForm — see "Hold[Out[-1]]" comment block;
    // these forms exercise the parser at top level and don't round-trip
    // identically through the Quiet[ToString[(...), InputForm]] wrapper.
    "ToString[FullForm[1 ;; All]]",
    // ReadList with a fresh StringToStream stream — the InputStream ID is
    // session-specific (Woxi starts from 1 in a fresh kernel; wolframscript
    // accumulates IDs across the batch session). Surface form is otherwise
    // identical and the unit test asserts the Woxi-side ID directly.
    "ReadList[StringToStream[\"a 1 b 2\"], {Word, Number}, -1]",
    // `E^(I Pi/n)` paren formatting — same root cause as the existing
    // `Exp[I Pi/n]` block above (Wolfram wraps `(I/n)` in explicit parens
    // when it appears as a coefficient of Pi; Woxi prints `I/n*Pi`).
    // The bare-Power surface form has the same divergence as the
    // function-call form.
    "E^(I Pi/4)",
    "E^(I Pi/3)",
    "E^(I Pi/6)",
    "Gudermannian[Pi I / 4]",
    // MakeBoxes[OutputForm[expr]] / MakeBoxes[expr // OutputForm] —
    // Wolfram's MakeBoxes unwraps the OutputForm[…] head inside the
    // generated `InterpretationBox` (second argument is the underlying
    // expression, not the form-wrapper). Woxi keeps the wrapper visible.
    // Box-structure is otherwise identical.
    "MakeBoxes[Graphics[{Disk[{0,0}, 1]}]//OutputForm]",
    "MakeBoxes[Graphics3D[{Sphere[{0,0,0}, 1]}]//OutputForm]",
    "MakeBoxes[OutputForm[3.142`3]]",
    "MakeBoxes[OutputForm[3.14`5]]",
    // MakeBoxes[Format[F[x], <form>]] — Wolfram emits the `#1` pure-function
    // slot quoted as `"#1" &` inside the TagBox; Woxi emits it bare as `#1 &`.
    // For TraditionalForm, Wolfram also renders `F[x]` as `F(x)` (parens
    // instead of brackets) — surface rendering of the inner FormBox.
    "MakeBoxes[Format[F[x], StandardForm]]",
    "MakeBoxes[Format[F[x], TraditionalForm]]",
    // Colorize — implementation-specific color algorithm. Wolfram hashes
    // integer labels to RGB triplets (`UnsignedInteger8`, ColorSpace -> "RGB");
    // Woxi maps to a Real64 grayscale ramp. Both produce a valid Image; the
    // unit tests assert against the `-Image-` placeholder only.
    "Colorize[{{1, 2}, {2, 2}, {2, 3}}, ColorFunction -> (Blend[{White, Blue}, #]&)]",
    "Colorize[{{1, 2}, {3, 4}}]",
    // `N[c, p_?(#>10&)] := p; N[c, 11]` — Wolfram's NValues mechanism
    // coerces the rule's return to Real (`11.`) because the outer call is
    // `N[…]`; Woxi returns the bound pattern variable as-is (`11`). The
    // unit test asserts Woxi's integer-passthrough behavior.
    "N[c, p_?(#>10&)] := p; N[c, 11]",
    // Reduce[Exists[…], a] — Woxi proves the inner system has a witness for
    // every real a and returns True; Wolfram preserves the implicit domain
    // marker and returns Element[a, Reals]. Both descriptions are equivalent
    // over the reals; surface-form divergence in the Reduce result.
    "Reduce[Exists[{x, y}, x^2 + a*y^2 <= 1 && x - y >= 1], a]",
    // `Sin[x_] := y` — Sin is Protected on a fresh kernel, so this fails
    // with SetDelayed::write and returns $Failed. Inside the verify batch a
    // prior `Unprotect[Sin]` test leaves Sin unprotected, so wolframscript
    // sets a DownValue and returns Null. The Woxi unit test asserts the
    // fresh-kernel $Failed behavior.
    "Sin[x_] := y",
    // A Manipulate control bound that reads a symbol its own
    // `Initialization` defines. Woxi runs Initialization at evaluation time
    // (it has no DynamicModule to defer it to, and Woxi Studio reads its
    // controls out of this very expression), so the bound resolves to 4 —
    // the slider maximum a notebook front end shows. A text front end never
    // displays the DynamicModule, so wolframscript never runs Initialization
    // and evaluates `Length[func]` against an undefined symbol, printing 0.
    // See "Manipulate's Initialization is not scoped" in conformance_gaps.md.
    'Manipulate[func[[n]], {{n, 1, "which"}, 1, Length[func], 1}, Initialization :> (func = {a, b, c, d})]',
    // Attributes[Manipulate]: in a fresh wolframscript kernel Manipulate has
    // only {Protected, ReadProtected}; once Manipulate is mentioned, HoldAll
    // is added automatically. Same root cause as Attributes[Plot3D] above.
    "Attributes[Manipulate]",
    // Attributes[FunctionInterpolation]: in a fresh wolframscript kernel it has
    // only {Protected, ReadProtected} (Woxi matches this); once
    // FunctionInterpolation is used the autoloaded definition adds HoldAll.
    // Same batch-pollution root cause as Attributes[Plot3D]/Attributes[Manipulate].
    "Attributes[FunctionInterpolation]",
    // Expectation[x*y, Distributed[{x, y}, BinormalDistribution[r]]] = r;
    // Wolfram computes the covariance/correlation moment directly, Woxi
    // keeps the call symbolic (no joint-distribution evaluator yet).
    "Expectation[x*y, Distributed[{x, y}, BinormalDistribution[1/3]]]",
    // InverseFunction[(a*#1 + b)/(c*#1 + d) &] — Möbius inverse. Surface form
    // differs only in Times factor ordering: Woxi `#1*d` vs Wolfram `d*#1`.
    "InverseFunction[(a*#1 + b)/(c*#1 + d) &]",
    // Multinomial[3, x] — Woxi keeps the Binomial[3+x, x] reduction; Wolfram
    // expands to the polynomial ((1+x)(2+x)(3+x))/6. Mathematically equal.
    "Multinomial[3, x]",
    // Series[x!!, {x, 0, 2}] — Woxi factors the third-order coefficient
    // (`6*(EulerGamma - Log[2])^2 + Pi^2*(1 + Log[64] - 6*Log[Pi])`), Wolfram
    // expands it. Same value, different surface.
    "Series[x!!, {x, 0, 2}]",
    // Series[Pochhammer[x, 1/2], {x, 0, 2}] — Woxi uses the closed form
    // `-Sqrt[Pi]*Log[4]` for the linear coefficient; Wolfram leaves it as
    // `Sqrt[Pi]*(EulerGamma + PolyGamma[0, 1/2])`. These are equal:
    // EulerGamma + PolyGamma[0, 1/2] = -Log[4].
    "Series[Pochhammer[x, 1/2], {x, 0, 2}]",
    // GaussianFilter — last-ULP floating-point difference at the kernel
    // sampling points (Woxi 0.09938048320860668 vs Wolfram 0.09938048320860672).
    "GaussianFilter[{0., 0., 1., 0., 0.}, 1]",
    // Series[BarnesG[x], {x, 0, 2}] — Plus ordering inside the linear
    // coefficient: Woxi `(-1 + Log[2*Pi])/2 + EulerGamma`, Wolfram
    // `EulerGamma + (-1 + Log[2*Pi])/2`.
    "Series[BarnesG[x], {x, 0, 2}]",
    // WeberE[v, 0] = (1 - Cos[Pi*v]) / (Pi*v); Wolfram rewrites this as
    // (Pi*v*Sinc[(Pi*v)/2]^2)/2 via the half-angle identity. Equivalent.
    "WeberE[v, 0]",
    // AngerJ[v, 0] = Sin[Pi*v]/(Pi*v); Wolfram folds this to Sinc[Pi*v].
    "AngerJ[v, 0]",
    // CDF[StudentTDistribution[v], 0] — Woxi uses the symmetry shortcut
    // (the StudentT distribution is symmetric about 0, so the CDF at 0 is
    // exactly 1/2 for any v > 0). Wolfram leaves the BetaRegularized form.
    "CDF[StudentTDistribution[v], 0]",
    // Around[x, Scaled[0.1]] — Wolfram resolves Scaled[0.1] to 0.1*x at
    // evaluation time; Woxi keeps the Scaled[] uncertainty marker symbolic.
    "Around[x, Scaled[0.1]]",
    // Median[ChiDistribution[3]] — algebraic surface difference: Woxi gives
    // Sqrt[2]*Sqrt[InverseGammaRegularized[3/2, 0, 1/2]], Wolfram fuses the
    // square roots to Sqrt[2*InverseGammaRegularized[3/2, 0, 1/2]].
    "Median[ChiDistribution[3]]",
    // Benini PDF/CDF with symbolic α: value-correct form divergence. Wolfram
    // keeps the survival factor as a single exponential
    // E^(-(a*Log[x/s]) - b*Log[x/s]^2); Woxi's core evaluator folds
    // E^(-a*Log[x/s]) back into (x/s)^(-a), yielding the equivalent
    // 1/(E^(b*Log[x/s]^2)*(x/s)^a). Reconciling would require suppressing the
    // general E^(k*Log[y]) -> y^k normalization (a risky core-normalizer change).
    "PDF[BeniniDistribution[a, b, s], x]",
    "CDF[BeniniDistribution[a, b, s], x]",
    // Distribution/geometry closed forms Woxi keeps unevaluated where Wolfram
    // computes a special-function or numerically-factored result. Each is a
    // scoped feature gap documented at the corresponding unit test:
    //  - Coxian PDF with a repeated phase rate needs Erlang-style terms and
    //    Wolfram's Together-factored form (same rabbit hole as the
    //    Hypoexponential {2, 2} case below).
    "PDF[CoxianDistribution[{1/2, 1/3}, {2, 2, 3}], x]",
    //  - Hypoexponential PDF with repeated rates: Wolfram folds the Erlang
    //    terms into a single E^(-max*x)-denominator fraction (e.g.
    //    (12*(1 - E^x + E^x*x))/E^(3*x)); matching that factoring is a
    //    Together/Simplify form-divergence rabbit hole.
    "PDF[HypoexponentialDistribution[{2, 2}], x]",
    //  - TsallisQGaussian CDF for q != 1 needs the incomplete-Beta /
    //    hypergeometric machinery Woxi has not wired for the CDF.
    "CDF[TsallisQGaussianDistribution[0, 2, 3/2], x]",
    //  - Hoyt CDF is expressed via MarcumQ, which Woxi does not implement.
    "CDF[HoytDistribution[q, w], x]",
    //  - FirstPassageTime PDF with a symbolic argument needs the Markov-chain
    //    eigendecomposition closed form (2^(-x) for this 2-state chain).
    "PDF[FirstPassageTimeDistribution[DiscreteMarkovProcess[1, {{1/2, 1/2}, {1/3, 2/3}}], 2], x]",
    //  - DiskSegment perimeter for an *elliptical* disk needs the elliptic
    //    integral EllipticE (6 + 4*EllipticE[-5/4]); the circular cases match.
    "Perimeter[DiskSegment[{0, 0}, {3, 2}, {0, Pi}]]",
    //  - HalfSpace symbolic membership requires Wolfram's Reduce
    //    linear-inequality canonicalization (Element[x | y, Reals] && x <= 2,
    //    with sign-flip / coefficient-division normalization for general n).
    "RegionMember[HalfSpace[{1, 0}, 2], {x, y}]",
    //  - RegionMoment for a Polygon: Wolfram uses numerical quadrature whose
    //    last-ULP noise (e.g. {2,0} -> 0.08333333333333331, off from exact
    //    1/12) cannot be reproduced; Woxi keeps polygon moments exact/inert.
    "RegionMoment[Polygon[{{0, 0}, {1, 0}, {0, 1}}], {1, 1}]",

    // ───────────────────────────────────────────────────────────────────────
    // CAS capabilities Woxi returns unevaluated where Wolfram computes a closed
    // form (parametric/underdetermined solving, nonlinear ODEs, symbolic
    // transforms/sums, Piecewise/DiscreteDelta results, sum-to-product
    // factoring). Woxi's own unit tests assert the unevaluated/symbolic result.
    "Solve[x + y == 3]", // underdetermined linear system
    // 2F1 closed forms Woxi keeps as HypergeometricPFQ: Wolfram reduces
    // 2F1(1/2, 1/2; 3/2; z) -> ArcSin[Sqrt[z]]/Sqrt[z] (a tabulated special
    // identity Woxi does not carry) and 2F1(3, 1; 2; x) -> (2-x)/(2(-1+x)^2)
    // (value-correct via the Euler transform, but the denominator-factoring /
    // power-base sign of the rational form diverges — a Together canonical-form
    // rabbit hole). Woxi's unit tests assert the unevaluated PFQ form.
    "HypergeometricPFQ[{1/2, 1/2}, {3/2}, z]",
    "HypergeometricPFQ[{3, 1}, {2}, x]",
    "GroebnerBasis[{Sin[x]}, {x}]", // non-polynomial generator passthrough
    "PadeApproximant[1/(1 - x), {x, 0, {2, 2}}]", // rank-deficient Padé system
    "TrigFactor[Sin[2 x] + Sin[4 x]]", // sum-to-product factoring
    "DSolve[y'[x] == y[x]^2, y[x], x]", // nonlinear first-order ODE
    "DSolve[y'[x] == Sin[y[x]], y[x], x]",
    "FunctionRange[Gamma[x], x, y]",
    "ZTransform[Sin[n], n, z]",
    "ZTransform[n^2 + n + 1, n, z]",
    "FourierCoefficient[Sin[t], t, n]", // Piecewise result
    "FourierSinCoefficient[Sin[t], t, n]", // DiscreteDelta result
    "Sum[Binomial[n, k], {k, 1, n}]", // symbolic binomial sums
    "Sum[k Binomial[n, k], {k, 0, n}]",
    "Sum[k/k!, {k, 1, Infinity}]",
    "SumConvergence[Sin[n], n]", // n-th-term divergence test
    "HazardFunction[PoissonDistribution[2], x]", // Piecewise result
    "PDF[MultinormalDistribution[{0, 0}, {{2, 1}, {1, 3}}], {x, y}]",
    "EmpiricalDistribution[{x, y}]", // DataDistribution wrapper
    "PDF[MinStableDistribution[2, 3, 0], x]",
    "Covariance[{{a, b}, {c, d}}]", // Conjugate expansion
    "LogLikelihood[ExponentialDistribution[a], {x1, x2}]", // Piecewise result
    "JordanDecomposition[{{1, 1, 0}, {0, 1, 0}, {0, 0, 2}}]",
    "Threshold[{1., -2., 3., 4.}, {\"Firm\", 1, 3}]", // "Firm" shrinkage mode
    // RSolve: non-arithmetic forcing term / non-unit coefficient recurrences;
    // Woxi keeps them symbolic, Wolfram returns the closed-form a[n] -> ...
    "RSolve[a[n] == a[n-1] + n, a[n], n]",
    "RSolve[a[n] == 3 a[n-1] + 1, a[n], n]",
    // DSolve: separable nonlinear first-order ODEs (y' = x y^2, y' = x^2 y^2);
    // kept unevaluated like the existing bare-y^2 skips above.
    "DSolve[y'[x] == x y[x]^2, y[x], x]",
    "DSolve[y'[x] == x^2 y[x]^2, y[x], x]",
    // An inexact-coefficient linear ODE: both engines find the same two
    // frequencies (the companion assertion in the same unit test checks
    // exactly that, and does conform), but which arbitrary constant pairs
    // with which frequency is not canonical, and Wolfram's inexact
    // arithmetic prefixes every term with a `1.*` factor.
    "DSolve[y''''[t] + 2.04*y''[t] + y[t] == 0, y[t], t]",
    // InverseSurvivalFunction[BetaDistribution[...]]: Wolfram returns a Root
    // object (Head -> Root); Woxi keeps the call symbolic (Head ->
    // InverseSurvivalFunction).
    "Head[InverseSurvivalFunction[BetaDistribution[2, 3], 1/4]]",
    // BooleanFunction called with fewer arguments than it takes: both emit
    // ::argr, but Wolfram then leaks its internal `BooleanConvert[...]`
    // wrapper into the result instead of leaving the call as it stands.
    // The BDD encoding itself matches — see the boolean_function tests.
    "BooleanFunction[7, 2][True]",
    "BooleanFunction[7, 2, {a}]",
    // MinMax[Interval[{a, b}]] with symbolic bounds: Wolfram returns the nested
    // {{Interval[...]}, {Interval[...]}} form; Woxi keeps it unevaluated.
    "MinMax[Interval[{a, b}]]",
    // ArrayFilter with a list-valued radius {1}: Woxi leaves it unevaluated;
    // Wolfram applies the filter (the {1} radius is a per-level spec).
    "ArrayFilter[Mean, {1, 2, 3, 4}, {1}]",
    // Gamma[3, 2.0, 5.0]: last-ULP float difference in the incomplete-gamma
    // difference (Woxi ...648, Wolfram ...645).
    "Gamma[3, 2.0, 5.0]",
    // Sum[k 2^k]: divergent, both stay unevaluated; only the Times factor order
    // differs (Woxi k*2^k vs Wolfram 2^k*k) — core canonical-ordering gap.
    "Sum[k 2^k, {k, 1, Infinity}]",

    // Canonical Plus/Times ordering differences (mathematically identical):
    // FunctionExpand[Gamma[0, z]] and its ExpIntegralE[1, z] spelling: same
    // three terms, but Wolfram orders a `c (p + q)` term by the sum's LAST
    // element, so `-ExpIntegralEi[-z]` leads; Woxi's Plus comparator puts the
    // halved logarithm difference first. Wolfram's own generic ordering agrees
    // with Woxi's here (`ExpIntegralEi[-z] + (b + c)/2` prints the sum first),
    // so there is no single rule to follow. See conformance_gaps.md.
    "FunctionExpand[Gamma[0, z]]",
    "FunctionExpand[Gamma[0, -z]]",
    "FunctionExpand[ExpIntegralE[1, z]]",
    // The negative orders carry that same order-zero group, and Wolfram
    // additionally regroups around it: it collects the elementary part over
    // the single denominator `E^z z^(m+1)` and distributes `ExpIntegralE`'s
    // leading `z^(n-1)` inward (`E^(-z) - z (…)` against Woxi's `z (E^-z/z +
    // …)`). Value identical, verified by the recurrence and numerically in
    // the incomplete_gamma_of_negative_order / generalized_exponential_
    // integral tests. See conformance_gaps.md.
    "FunctionExpand[Gamma[-1, z]]",
    "FunctionExpand[Gamma[-2, z]]",
    "FunctionExpand[ExpIntegralE[2, z]]",
    // Same regrouping for the half-integer orders away from the two Wolfram
    // writes bare (`Gamma[1/2, z]` and `Gamma[3/2, z]` match exactly).
    "FunctionExpand[Gamma[-1/2, z]]",
    "ZTransform[a^n, n, z]", // -(z/(a - z)) vs z/(-a + z)
    "ZTransform[n^2 a^n, n, z]",
    "Log[E^(a + 3 I)]", // a + 3*I vs 3*I + a (numeric-imaginary term first)
    // Together keeps a complex-conjugate denominator factored
    // ((a - I*x)*(a + I*x)); Woxi multiplies it out to a^2 + x^2.
    "Together[3 (1/(a - I x) + 1/(a + I x))]",
    // Reduce[Cos[x] == 1/2, x]: Woxi wraps each periodic branch in
    // ConditionalExpression; Wolfram factors out Element[C[1], Integers] && (...).
    "Reduce[Cos[x] == 1/2, x]",
    // Cos[x]/Sin[x]: Wolfram canonicalizes to Cot[x]; Woxi keeps the quotient
    // (a separate, form-divergent trig canonicalization Woxi does not perform).
    "Cos[x]/Sin[x]",
    // D[x Sign[x], x]: Plus term ordering — Woxi x*Sign'[x] + Sign[x] vs
    // Wolfram Sign[x] + x*Sign'[x].
    "D[x Sign[x], x]",

    // PermutationProduct prints with the private-use centered-dot infix glyph
    // (U+F3DE); Woxi keeps the call symbolic with the standard head.
    "PermutationProduct[{2, 1, 4}, {1, 3, 2}]",

    // FailureDistribution constructor: wolframscript wraps each normalized
    // event index in an invisible private-use glyph (U+F7D7) in its InputForm
    // output (e.g. "\[F7D7]1 || \[F7D7]2"), so the printed forms can never
    // match byte-for-byte. Woxi emits the plain indices (structurally identical).
    // Same un-matchable rendering artifact as the PermutationProduct glyph above.
    "FailureDistribution[x || y, {{x, ExponentialDistribution[a]}, {y, ExponentialDistribution[b]}}]",

    // Symbol[]-in-Set: Woxi's dynamic_variable_names feature assigns to `xy`
    // (returns 99); Wolfram's Set holds Symbol["xy"] literally so `xy` stays
    // unbound. Intentional Woxi divergence (rosetta_script_fixes). This test is
    // a single interpret() call, so the verify's c.expr is the whole chain.
    "Set[Symbol[\"xy\"], 99]; xy",

    // DeleteCases at level {0} deletes the root → Sequence[]. Wolfram's empty
    // Sequence[] flattens into the verify harness's ToString[(...), InputForm]
    // wrapper, yielding the literal "InputForm"; Woxi returns Null.
    "DeleteCases[{1, a, 2}, _, {0}]",

    // Entity / CountryData: Woxi's bundled entity data differs from Wolfram's
    // online knowledge base (canonical names, population figures, Failure head).
    "Interpreter[\"Country\"][\"USA\"]",
    "Interpreter[\"Country\"][\"Bosnia & Herzegovina\"]",
    "Head[Interpreter[\"Country\"][\"Scotland\"]]",
    "CountryData[\"Qatar\", \"Population\"]",

    // TopologicalSort tie-break among simultaneously-ready vertices: Wolfram's
    // order tracks its internal vertex hashing, not the graph — the same
    // one-edge graph gives {3, 6, 7, 1, 2, 5, 4} for integer vertices and
    // {c, d, e, f, g, b, a} for the matching string ones, and reversing
    // VertexList changes it again. Woxi returns the lexicographically smallest
    // valid order. Both are valid topological orders. See conformance_gaps.md.
    "TopologicalSort[Graph[{1 -> 2, 1 -> 3, 2 -> 4, 3 -> 4}]]",
    "TopologicalSort[Graph[{1, 2, 3}, {1 -> 3}]]",

    // PieChart renders straight to SVG, so `PieChart[…][[1]]` has no symbolic
    // primitive list to index into and stays an unevaluated Part; Wolfram's
    // Graphics expression gives Head -> List. Same rendered-object gap the
    // harness's Graphics/Image placeholder skip covers.
    "Head[PieChart[{0.3, 0.7}][[1]] /. Disk[c_, r_, a_] :> Disk[c, r*2, a]]",

    // Graph-valued results: Wolfram stores graphs as an internal SparseArray
    // adjacency encoding (and attaches GraphLayout/VertexCoordinates options);
    // Woxi uses an explicit edge list. Same reason as the AdjacencyGraph /
    // StarGraph / CompleteGraph / GridGraph skips above.
    "TransitiveClosureGraph[Graph[{1 -> 2, 2 -> 3}]]",
    "TransitiveClosureGraph[{1 -> 2}]",
    "WeightedAdjacencyGraph[{{Infinity, 2, Infinity}, {2, Infinity, 5}, {Infinity, 5, Infinity}}]",
    "NearestNeighborGraph[{{0, 0}, {1, 0}, {5, 5}, {6, 5}}]",
    "HararyGraph[2, 8]",
    "HararyGraph[4, 9]",
    "HararyGraph[3, 7, PlotLabel -> x]",
    "EdgeConnectivity[CycleGraph[5], 1, 7]",
    "VertexConnectivity[CycleGraph[5], 9, 2]",
    "KCoreComponents[CycleGraph[5], 2, \"Bogus\"]",
    "KCoreComponents[CycleGraph[5], 1.5]",
    "KCoreComponents[CycleGraph[5]]",
    "FindClique[CycleGraph[5], 0]",
    "FindClique[CycleGraph[5], {1, 2, 3}]",
    "Subgraph[CycleGraph[5], {1, 9}]",
    "Subgraph[CycleGraph[5], 3]",
    "Subgraph[CycleGraph[3], {1, 2}, 7]",
    // Wolfram's result carries rounding noise (19.999999999999996, 20.,
    // 20.000000000000007); two parts of precision 20 give exactly 20.
    "Union[Flatten[Table[Precision[Complex[N[a/97, 20], N[b/89, 20]]], {a, 1, 40}, {b, 1, 40}]]]",
    "AdjacencyList[CycleGraph[5], 9]",
    "EdgeIndex[CycleGraph[5], 1 <-> 3]",

    // Large-real OutputForm: Wolfram renders scientific notation as a 2D
    // `mantissa 10^exp` superscript; Woxi emits the 1D `*^` form.
    "ToString[15000000000.]",
    "ToString[12000000000.]",
    "ToString[2.0*^10]",
    "ToString[123456789012.]",

    // Last-ULP f64 differences at machine precision (different algorithms):
    "SphericalBesselJ[0, {1., 2.}]",
    "StruveH[0, {1., 2.}]",

    // Geodesic last-ULP divergence: geographiclib-rs agrees with WL's own
    // geodesic to ~12 significant figures, but the 15th–17th digit differs
    // because the two libraries use different float implementations. Invisible
    // at map-pixel scale (the only rendering use of these helpers).
    "GeoDistance[{40, -100}, {34, -118}]",
    "GeoDistance[GeoPosition[{40, -100}], GeoPosition[{34, -118}]]",
    "GeoDestination[{40, -100}, {100000, 45}]",
    "GeoLength[GeoPath[{{40, -100}, {34, -118}}]]",
    // GeoBounds: Woxi takes the exact min/max of the input coordinates; WL runs
    // them through its geodesic bounding-box machinery, which injects last-ULP
    // noise (-118.00000000000001 / -99.99999999999999) that can't be reproduced.
    "GeoBounds[{GeoPosition[{40, -100}], GeoPosition[{34, -118}]}]",
    // GeoNearest: Woxi returns the human-readable country name; WL returns its
    // internal canonical entity id (no spaces, "of the" dropped):
    // "UnitedStates", "DemocraticRepublicCongo". Reproducing those exactly needs
    // WL's per-country entity-id table, which is not derivable from the name.
    "GeoNearest[\"Country\", GeoPosition[{40, -100}]]",
    "GeoNearest[\"Country\", GeoPosition[{-2, 23}]]",
    // Head[GeoGraphics[...]]: Woxi renders GeoGraphics to a Graphics object (head
    // Graphics) so it flows through the shared SVG export pipeline; WL keeps the
    // head GeoGraphics. Changing the head would break SVG export.
    "Head[GeoGraphics[Entity[\"Country\", \"France\"]]]",

    // Integrating a Laurent series with a 1/x term needs 1/x -> Log[x], which
    // Woxi leaves unevaluated by design (the series engine has no Log support).
    "Integrate[Series[1/x + x, {x, 0, 3}], x]",
    // Transcendental digamma sum: Sum[1/(9 n^2 - 1)] = (9 - Sqrt[3] Pi)/18.
    // Woxi has no general PolyGamma-difference summation, so it stays symbolic.
    "Sum[1/(9 n^2 - 1), {n, 1, Infinity}]",

    // MakeBoxes of number-display forms: Woxi's box FullForm omits the inner
    // ShowStringCharacters quoting WL stores around the mantissa/exponent string
    // leaves (e.g. "\"1.23456\"" vs "1.23456") and keeps spaces around the "×"
    // operator. The rendered SVG and the computed value are already correct; only
    // the internal box representation differs.
    "MakeBoxes[ScientificForm[12345.6]]",
    "MakeBoxes[EngineeringForm[12345.6]]",
    "MakeBoxes[NumberForm[12345.6]]",
    "MakeBoxes[NumberForm[1234567.8]]",
    "MakeBoxes[NumberForm[3.14159, {6, 2}]]",

    // LyapunovSolve with a NON-diagonal symbolic matrix: WL emits a page-long
    // unsimplified Conjugate quotient from its general symbolic solver. Woxi
    // solves the decoupled diagonal case (which matches WL exactly) and
    // leaves non-diagonal symbolic input unevaluated.
    "LyapunovSolve[{{a, 1}, {0, b}}, {{1, 0}, {0, 1}}]",
    // RotationTransform / RotationMatrix about a symbolic 3D axis {a,b,c}: WL
    // emits a page-long unsimplified Conjugate/Sqrt expression from its generic
    // Householder construction. Woxi has no symbolic-axis rotation builder and
    // leaves it unevaluated; reproducing WL's exact unsimplified form is not
    // feasible.
    "RotationTransform[Pi/2,{a,b,c}]",
    "RotationMatrix[Pi/2,{a,b,c}]",
    // FullSimplify[n!/(n-4)!]: WL's smallest-LeafCount form keeps a Gamma
    // denominator (n!/Gamma[-3+n]) rather than the falling-factorial polynomial.
    // Woxi keeps n!/(-4+n)!; matching WL's Gamma representation choice is a
    // simplification-form rabbit hole.
    "FullSimplify[n! / (n - 4)!]",
    // Integrate[Sqrt[1-x^2],{x,0,2}]: the interval leaves the radical's domain,
    // so WL emits a combined complex closed form ((2*I)*Sqrt[3]+ArcSin[2])/2.
    // Woxi splits the range at the branch point x = 1 and gives the same
    // value as I*Sqrt[3] + (Pi - I*ArcTanh[2/Sqrt[3]])/2, which is not
    // WL's form (conformance_gaps.md).
    "Integrate[Sqrt[1 - x^2], {x, 0, 2}]",
    // WL answers with four terms in Cos[1/2], Sin[1/2] and powers of
    // (Cos[1/2] + I Sin[1/2])/(Cos[1/2] - I Sin[1/2]) — an artifact of its
    // exponential rewrite, not a closed form (see the DiscreteAsymptotic
    // entry in conformance_gaps.md); Woxi leaves it unevaluated.
    "DiscreteAsymptotic[Sin[n], n -> Infinity]",
    // Sum[1/(2 n - 1), ...]: a divergent harmonic sum both engines echo
    // unevaluated; only the held body's Plus ordering differs (Woxi 2*n - 1 vs
    // WL -1 + 2*n). Woxi's standalone canonical order matches WL, but held
    // (HoldAll) bodies aren't Orderless-sorted — a broad held-expression form
    // difference, not specific to Sum.
    "Sum[1/(2 n - 1), {n, 1, Infinity}]",
    // Residue[Gamma[z]/(z + 1), {z, -1}] = -1 + EulerGamma: a Gamma pole
    // model times another pole at a NONZERO point produces a pathologically
    // slow Simplify blowup (PolyGamma constants over non-monomial pole
    // quotients), so Woxi deliberately leaves it unevaluated. See the comment
    // in tests/interpreter_tests/calculus.rs.
    "Residue[Gamma[z]/(z + 1), {z, -1}]",

    // ── Individual CAS form / gap divergences (value-correct or unimplemented) ──

    // Trace: Wolfram wraps each evaluation step in HoldCompleteForm[...]; Woxi
    // uses HoldForm[...]. Step-wrapper head differs, content matches.
    "Trace[1 + 2]",
    "Trace[3 * 4]",
    // GeometricTest["Collinear"]: Wolfram expands to the collinearity
    // determinant equation; Woxi keeps the predicate symbolic.
    "GeometricTest[{{a, b}, {c, d}, {e, f}}, \"Collinear\"]",
    // ShortTimeFourier / WienerFilter: STFT windowing convention (sum vs mean,
    // complex vs real first bin) and last-ULP filter differences.
    "ShortTimeFourier[{1., 2., 3., 4., 5., 6., 7., 8.}][\"Data\"][[1, 1]]",
    "WienerFilter[{1., 2., 3., 4.}, 1, 0]",
    // MovingMap[Mean, ...]: value-correct windows but Woxi keeps exact rationals
    // (5/2) where Wolfram coerces to reals (2.5).
    "MovingMap[Mean, {1, 2, 3, 4, 5}, 3]",
    // SeriesCoefficient[Exp[x^2], {x, 0, n}]: Wolfram returns a symbolic-n
    // Piecewise/Gamma closed form; Woxi keeps it unevaluated.
    "SeriesCoefficient[Exp[x^2], {x, 0, n}]",
    // Fourier transforms: Pi/Sqrt[2*Pi] vs Sqrt[Pi/2] — value-equal, differ only
    // in the radical-folding of the normalization constant.
    "FourierTransform[1/t, t, w]",
    "FourierSinTransform[Cos[t]/t, t, 2]",
    "FourierSinTransform[Cos[t]/t, t, 1]",
    // AsymptoticIntegrate at x -> 0: Wolfram returns the leading asymptotic term
    // (0); Woxi computes the exact integral (x^2/3, x^5/6).
    "AsymptoticIntegrate[(t*x)^2, {t, 0, 1}, x -> 0]",
    "AsymptoticIntegrate[(t*x)^5, {t, 0, 1}, x -> 0]",
    // MidDate: seconds field renders as 0 (Wolfram) vs 0. (Woxi) in the midpoint
    // DateObject.
    "MidDate[{DateObject[{2024, 10, 1}], DateObject[{2024, 10, 7}, \"Week\"]}]",
    // RiceDistribution Mean: Sqrt[Pi/2] vs Sqrt[Pi]/Sqrt[2] — value-equal radical
    // folding difference.
    "Mean[RiceDistribution[1, 1]]",
    "Mean[RiceDistribution[1, 2]]",
    // ShortestCurveDistance on a 1D line: 1 (Wolfram) vs 1. (Woxi).
    "ShortestCurveDistance[Line[{{0}, {1}}], {0}, {1}]",
    // Region[Style[...]]: Wolfram lowers the style into a {Properties -> {...}}
    // region-properties record; Woxi keeps the Style[...] wrapper.
    "Region[Style[Ball[], Yellow]]",
    "Region[Style[Disk[{a, b}], Green]]",
    // Torus[]: Wolfram fills in default arguments Torus[{0,0,0}, {1/2, 1}]; Woxi
    // keeps the bare Torus[] symbolic.
    "Torus[]",
    // RegionMeasure[Parallelogram[3D]]: Woxi computes the area (2); Wolfram
    // leaves the higher-embedding parallelogram measure unevaluated.
    "RegionMeasure[Parallelogram[{0, 0, 0}, {{1, 0, 0}, {0, 2, 0}}]]",
    // Dendrogram: Wolfram returns a full Graphics[...] rendering; Woxi keeps the
    // call symbolic for a non-clusterable input.
    "Dendrogram[{1, \"a\"}]",
    // HTTPRequest: Wolfram keeps the URL[...] wrapper and normalizes a lone
    // options association into the two-argument HTTPRequest[<||>, opts] form;
    // Woxi unwraps URL[...] and keeps the single-argument association form.
    // Changing either ripples through the property-extraction path.
    "HTTPRequest[URL[\"https://example.com\"]]",
    "HTTPRequest[<|\"Method\" -> \"POST\"|>]",
    // PolyGamma[-1.5]: last-ULP floating-point difference.
    "PolyGamma[-1.5]",
    // PolyhedronData Volume: (5*GoldenRatio^2)/6 vs (5*(3 + Sqrt[5]))/12 —
    // value-equal, GoldenRatio-folding difference.
    "PolyhedronData[\"Icosahedron\", \"Volume\"]",
    // GeneratingFunction[1/(2n+1), n, x]: Wolfram returns ArcTanh[Sqrt[x]]/Sqrt[x];
    // Woxi keeps the sum unevaluated.
    "GeneratingFunction[1/(2 n + 1), n, x]",
    // Transliterate to non-Latin scripts (Hiragana) is unimplemented; Woxi keeps
    // the call symbolic.
    "Transliterate[\"tadaima\", \"Hiragana\"]",
    // Around[<distribution>]: last-digit std difference (Uniform) and Woxi
    // evaluating Poisson to Around[4., 2.] where Wolfram keeps it symbolic.
    "Around[UniformDistribution[{0, 1}]]",
    "Around[PoissonDistribution[4]]",
    // SurfaceArea of a spherical shell with symbolic radii: wolframscript itself
    // hangs (never terminates) on this integral, causing the batch to ETIMEDOUT.
    // Woxi intentionally keeps it unevaluated to match.
    "SurfaceArea[SphericalShell[{0, 0, 0}, {a, b}]]",
    // An explicit billion-cell window: wolframscript really does print a
    // billion cells, which overruns spawnSync's buffer (ENOBUFS) and costs the
    // run ~15 minutes of halving retries before it gives up. Woxi declines the
    // window instead of allocating it — a documented conformance gap, not
    // something this harness can compare.
    "CellularAutomaton[90, {1, 0, 1}, {{{1}}, {0, 1000000000}}]",
    // Astronomy: two cases that a numeric tolerance cannot rescue (the
    // ephemeris-precision cases are handled by APPROX_MATCH below instead).
    // Svalbard around the December solstice: Woxi reports Missing[NotApplicable]
    // for the day, while Wolfram rolls forward to the next actual sunrise
    // (2025-02-15) — a semantic difference, not a rounding one.
    "Sunrise[GeoPosition[{78.22, 15.63}], DateObject[{2024, 12, 21}]]",
    // $GeoLocation needs a GeoIP lookup. Woxi is offline, so it matches
    // no-internet wolframscript: Missing["NotAvailable"]. The conformance
    // harness runs wolframscript *with* internet, so it returns the running
    // machine's real location instead — environment-dependent, no stable
    // reference value to conform to.
    "$GeoLocation",
    // Complex elementary functions: last-ULP floating-point differences. Woxi
    // computes these from f64 libm primitives whose last reported digit rounds
    // differently from Wolfram's; the values agree to ~1 ULP (verified against
    // 20-digit references) and no reimplementation reproduces Wolfram's exact
    // machine rounding.
    "ArcTan[1.0 + 1.0 I]",
    "ArcSin[1.0 + 1.0 I]",
    "ArcCos[0.5 + 0.5 I]",
    "ArcSinh[1.0 + 1.0 I]",
    "Sqrt[2.0 + 3.0 I]",
    // NMinimize/NMaximize: Woxi lands on the exact extremum (Pi/2 -> 1.,
    // -Pi/2 -> -1.) because it recognizes the closed-form critical point,
    // while Wolfram's numeric optimizer stops a few ULPs short of the exact
    // argument. Woxi is the more accurate result; there is nothing to conform.
    "NMaximize[{Sin[x], 0 < x < 2*Pi}, x]",
    "NMinimize[Sin[x], x]",
    // ListPlay: Woxi normalizes the sample list to a clean 0. where Wolfram's
    // resampling leaves a 6.9*^-17 rounding artifact. Value-identical audio;
    // Woxi's zero is the cleaner representation.
    "ListPlay[{0.1, 0.2, 0.3, -0.1}]",
    // Sunrise/SunPosition without an explicit location need $GeoLocation, which
    // requires a GeoIP lookup. Woxi is offline so it keeps the call symbolic
    // (matching no-internet wolframscript); the conformance harness runs
    // wolframscript with internet, so it resolves the running machine's real
    // location and computes a value — environment-dependent, no stable
    // reference. (Located Sunrise/SunPosition are covered by APPROX_MATCH.)
    "Sunrise[DateObject[{2024, 6, 21}]]",
    "SunPosition[DateObject[{2024, 6, 21, 12, 0, 0}]]",
    // Constrained FindMinimum/FindMaximum/NArgMin/NArgMax: same story as the
    // NMinimize/NMaximize entries above. Woxi returns the exact optimum where
    // Wolfram's interior-point method stops short of it (1.000000013282579 for
    // `FindMinimum[{x^2, x >= 1}, x]`, 0.7071076183816036 for the unit-circle
    // maximum). Woxi is the more accurate answer; bit-equality is impossible.
    "FindMinimum[{x^2, x >= 1}, {x, 0}]",
    "FindMinimum[{x^2, x >= 1}, x]",
    "FindMaximum[{x + y, x^2 + y^2 <= 1}, {{x, 0.5}, {y, 0.5}}]",
    "FindMinimum[{x^2 + y^2, x + y == 1 && x >= 0.7}, {{x, 0}, {y, 0}}]",
    "NArgMax[{x + y, x^2 + y^2 <= 1}, {x, y}]",
    "NArgMin[{x^2, x >= 1}, x]",
    // An NDSolve result that is printed rather than sampled: Wolfram's
    // InterpolatingFunction shows its internal solver state verbatim — the
    // {5, 7, 1, {25}, {4}, 0, ...} header, the adaptive step grid, and a
    // Developer`PackedArrayForm coefficient block. Woxi carries a plain {x, y}
    // sample table on a fixed grid. The solutions agree; only the internal
    // representation differs (the tests that sample the result do conform).
    "NDSolve[{y'[x] == y[x], y[0] == 1}, y[x], {x, 0, 1}]",
    "NDSolve[{y'[x] == y[x], y[0] == 1}, y, {x, 0, 1}]",
    // The antiderivative of Log[Sin[x]] is known, but the definite value
    // Wolfram prints — (-1/12*I)*(6 + (-6 + Pi)*Pi - (12*I)*Log[2] -
    // 6*PolyLog[2, E^(2*I)]) — is a Simplify-collected complex form Woxi will
    // not land on, so implementing the antiderivative would only trade
    // "unevaluated" for "different form". Woxi keeps it unevaluated.
    "Integrate[Log[Sin[x]], {x, 0, 1}]",
    // AsymptoticLess: the multivariate `{x, y} -> {Infinity, Infinity}` form
    // needs multivariate limits, and `AsymptoticLess[x^a, x^2, x -> Infinity]`
    // needs assumption-aware limits to produce Wolfram's
    // ConditionalExpression[True, a < 2]. Both are deliberately unevaluated —
    // see the `undecided_forms_stay_unevaluated` test.
    "AsymptoticLess[x + y, x^2 + y^2, {x, y} -> {Infinity, Infinity}]",
    "AsymptoticLess[x^a, x^2, x -> Infinity]",
    // 3D ConvexHullMesh: Woxi now computes the hull itself (matching
    // wolframscript's facet triangles and their winding exactly, verified by
    // hand — see conformance_gaps.md), but Wolfram delegates to qhull and
    // prints its facet bookkeeping verbatim: facet creation order, in-face
    // vertex rotation and coplanar-triangle merging are qhull internals this
    // does not replicate, so the printed form still differs.
    "ConvexHullMesh[{{0,0,0},{1,0,0},{0,1,0},{0,0,1},{1,1,1}}]",
    // PascalBinomial[6.0, -2]: Wolfram returns 0``15.954589770191005 — an
    // arbitrary-precision zero whose accuracy is $MachinePrecision — where
    // Woxi returns a machine 0. Reproducing it needs precision/accuracy
    // tracking through the Gamma-ratio path from a machine-real input.
    "PascalBinomial[6.0, -2]",

    // ── Inexact-zero imaginary parts ────────────────────────────────────────
    // Wolfram keeps a machine-zero imaginary part visible (`1.6487… + 0.*I`,
    // `Im[…] -> 0.`); Woxi collapses `x + 0.*I` to the real `x`, so the
    // imaginary part comes back as exact 0. This is the complex-float
    // representation rabbit hole documented at `times_ast` in arithmetic.rs:
    // the non-folding of `scalar * (0. + c*I)` is deliberate (it keeps the
    // `c*I` monomial mergeable inside an enclosing Plus) and every attempt to
    // make `N[I]` inexact regressed `N[2 + 3 I]`, `N[Sin[I]]` and `N[2 I]`.
    "E^(0.5 + 0.*I)",
    "2.^(0.5 + 0.*I)",
    "Im[Total[x /. NSolve[x^10 - 3 x + 1 == 0, x]]]",

    // Last-ULP float differences where Woxi lands on the exact value and
    // Wolfram's numeric path does not: the cubic Bernoulli root is exactly 1/2
    // (Wolfram reports 0.5000000000000001) and Sqrt[2] rounds to
    // 1.4142135623730951 (Wolfram's companion-matrix eigenvalue gives
    // 1.414213562373095). Same story as the existing NSolve cubic skip.
    "Solve[N[Table[BernoulliB[n, z], {n, 3, 3}] == 0]]",
    "Solve[N[BernoulliB[3, z]] == 0, z]",
    "NSolve[x^2 == 2]",
    // Wilkinson's polynomial: wolframscript's machine root finder loses up
    // to half the digits (10.001339216032882 for the root 10); Woxi refines
    // the roots in arbitrary precision. See "`NSolve` of an ill-conditioned
    // exact polynomial is accurate in Woxi" in conformance_gaps.md.
    "Sort[x /. NSolve[Expand[Product[x - k, {k, 1, 20}]] == 0, x]]",
    // Machine overflow promoted to arbitrary precision: the value agrees,
    // but wolframscript's precision is off by an ulp or two from
    // $MachinePrecision - Log10[x] (Cosh/Sinh more, through its own bignum
    // error propagation) and it prints one more guard digit. See "Machine
    // floats overflow where wolframscript promotes to arbitrary precision"
    // in conformance_gaps.md.
    "N[Exp[750]]",
    "Cosh[750.]",
    "Sinh[-750.]",
    // WL writes the rise G[t] - G[2] of a step primitive in a simplified
    // form no tested rule (Simplify, Together, content factoring, the
    // definite integral) reproduces for every case. See "The rise of a step
    // primitive is not simplified like WL's" in conformance_gaps.md.
    "DSolve[y'[t] == -3 y[t] + 2 UnitStep[t - 2], y[t], t]",
    // Sharpen: last-ULP differences in the unsharp-mask convolution
    // (1.7058721780776978 vs 1.7058720588684082).
    "ImageData[Sharpen[Image[{{1., 0., 0., 0., 0., 0.}}], 10]]",
    // ComplexExpand: canonical Plus ordering — Woxi puts the real part first
    // ((2*Sqrt[2])/3 + I/3), Wolfram the imaginary one (I/3 + (2*Sqrt[2])/3).
    // Same core ordering gap as the `Log[E^(a + 3 I)]` entry above.
    "ComplexExpand[E^(I*ArcSin[1/3])]",

    // NDSolve results that are *printed* rather than sampled: Wolfram shows
    // its internal solver state (the {5, 7, 1, {52}, …} header, the adaptive
    // step grid and a Developer`PackedArrayForm coefficient block) where Woxi
    // carries a plain sample table on a fixed grid. Same reason as the
    // `NDSolve[{y'[x] == y[x], …}]` entries above; the tests that sample the
    // solution do conform.
    "NDSolve[{y'[t] == -y[t], y[0] == 1}, y, {t, 0, 5}]",
    "NDSolve[{y'[t] == -y[t], y[1] == 1}, y, {t, 1, 3.5}]",
    // The same for a ParametricFunction: Wolfram prints its internal state
    // (an Internal`Bag, a HashTable of the parameters, the solver options).
    "pf = y /. ParametricNDSolve[{y'[t] == -k y[t]^n, y[0] == 1}, y, {t, 0, 10}, {k, n}]; pf[a, b][2.]",
    "y /. ParametricNDSolve[{y'[t] == -k y[t], y[0] == 1}, y, {t, 0, 1}, {k}]",
    // A genuinely complex-valued ODE is unimplemented (see "NDSolve does not
    // integrate complex-valued equations" in conformance_gaps.md).
    "NDSolve[{x'[t] == I x[t], x[0] == 1}, x[t], {t, 0, 1}]",

    // DynamicModule: Wolfram keeps the wrapper around the evaluated body
    // (`DynamicModule[{x = 2}, 4, DynamicModuleValues :> {}]`) because the
    // front end owns the local state between redraws. Woxi hands back the
    // body's value so a Grid or a Graphics inside one displays as itself —
    // a deliberate choice, documented at the `dynamic_module_scoping` tests.
    "DynamicModule[{x = 2}, x^2]",
    "DynamicModule[{a}, a = 3; a + 1]",
    "DynamicModule[{a = 1}, a + 1, SaveDefinitions -> True]",
    "x = 1; DynamicModule[{x = 5}, x] + x",
    "f[] := x; DynamicModule[{x = 3}, f[]]",

    // 3D plot internals: Wolfram wraps the surface in per-function layers of
    // lists and directives — Plot3D gives `{{GraphicsComplex[…], {}}}`,
    // SphericalPlot3D a two-element list of those, ParametricPlot3D neither —
    // with no rule that carries across the family. Woxi stores every 3D plot
    // as a plain `Graphics3D[GraphicsComplex[…]]` so `First[plot]` is the
    // surface itself and can be redrawn inside another graphic.
    // (GraphPlot lists the sampled points of curved double edges as well.)
    "GraphPlot[{2 -> 1, 3 -> 2, 2 -> 1, 3 -> 2}, DirectedEdges -> True][[1, 1]]",
    "Head[SphericalPlot3D[1, {t, 0, Pi}, {p, 0, 2 Pi}][[1]]]",
    "Head[First[Plot3D[x y, {x, 0, 1}, {y, 0, 1}]]]",
    "Head[First[RegionPlot3D[x^2 + z^2 < 1, {x, 0, 1}, {y, 0, 0.001}, {z, -1, 1}]]]",
    "First[RevolutionPlot3D[{1, 2, 3}, {t, 0, 1}, {theta, 0, Pi}]][[1, 1]]",
    "Round[Last[First[RevolutionPlot3D[{1, 2, 3}, {t, 0, 1}, {theta, 0, Pi}]][[1]]], 0.001]",

    // PolyhedronData: the vertex coordinates are value-identical but written
    // with a different radical nesting (Woxi `Sqrt[5/8 + Sqrt[5]/8]`, Wolfram
    // `5/Sqrt[50 - 10*Sqrt[5]]`) — the same folding difference as the
    // `PolyhedronData["Icosahedron", "Volume"]` entry above. The property and
    // solid catalogs are the subset Woxi implements against Wolfram's full
    // curated database, like `ElementData["Properties"]`.
    "PolyhedronData[\"Icosahedron\", \"VertexCoordinates\"]",
    "PolyhedronData[\"Properties\"]",
    "PolyhedronData[All]",

    // CSV import has no stable reference: an earlier `ImportString["", "Table"]`
    // in the same wolframscript session swaps the converter for the rest of it.
    // Cold, `"HeaderLines" -> 1` is ignored and "true"/"false" become booleans;
    // once a "Table" import has run, the header line is dropped and the
    // booleans stay strings. Reproduce with
    //   wolframscript -code 'Quiet[ImportString["", "Table"]];
    //     Print[ToString[{ImportString["a,b\n1,2", "CSV", "HeaderLines" -> 1],
    //       ImportString["true,false", "CSV"]}, InputForm]]'
    // against the same line without the warm-up. Woxi implements the
    // cold-kernel behavior, which is what these expressions see on their own;
    // the io.rs cases only differ once ~20 earlier cases share the batch.
    // Same "no single stable reference" situation as Attributes[ParallelDo].
    "ToString[ImportString[\"a,b\\n1,2\", \"CSV\", \"HeaderLines\" -> 1], InputForm]",
    "ToString[ImportString[\"true,false\", \"CSV\"], InputForm]",
    "ToString[ImportString[\"True,FALSE,tRue,yes\", \"CSV\"], InputForm]",

    // `"ColumnTypes"` of a labeled table whose text does not end in a newline:
    // Wolfram reports the last column as "String" no matter what is in it,
    // while the same import reads that field as a number. Reproduce with
    //   wolframscript -code 'ToString[{ImportString["a,b,c\n1,2,3", "CSV"],
    //     ImportString["a,b,c\n1,2,3", {"CSV", "ColumnTypes"}],
    //     ImportString["a,b,c\n1,2,3\n", {"CSV", "ColumnTypes"}]}, InputForm]'
    // -> the data is `{{"a","b","c"},{1,2,3}}`, the types are
    // `<|"a" -> "Integer64", "b" -> "Integer64", "c" -> "String"|>` without the
    // trailing newline and all "Integer64" with it. The unterminated last field
    // is the only difference, so this is Wolfram contradicting itself rather
    // than a type rule; Woxi types the column from the value it imported.
    "ToString[ImportString[\"a,b,c\\n1,2,3\", {\"CSV\", \"ColumnTypes\"}], InputForm]",

    // TraditionalForm boxes: Wolfram hands a special function or a Row to a
    // named FrontEnd template (`TemplateBox[{n, x}, "LegendreP"]`,
    // `TemplateBox[{2, x, t}, "RowDefault"]`) that knows how to draw it.
    // Woxi has no FrontEnd behind it, so `tf()` writes the same layout out
    // inline as Sub/SubsuperscriptBox rows its own box renderer can draw.
    // The picture and the TagBox/FormBox wrapper agree; only the inner box
    // representation differs — same class as the MakeBoxes number-form
    // entries above. See the `traditional_form_boxes_special_functions_inline`
    // test and tests/cli/math/utility/TraditionalForm.md.
    "ToBoxes[TraditionalForm[LegendreP[n, x]]]",
    "ToBoxes[TraditionalForm[LegendreP[n, m, x]]]",
    "ToBoxes[TraditionalForm[Row[{2, x, t}]]]",

    // ── Aug 2026 batch ───────────────────────────────────────────────────
    // Which solution of a system comes first, and in which order its rules
    // are written, follows each engine's own elimination order. Same
    // solutions, different sequence.
    "Solve[{p*(1 - p/100 - 3/500*q) == 0, q*(1 - q/100 - 1/200*p) == 0}, {p, q}]",
    "Solve[{0.5*p*(1 - p/100 - 0.6*q/100) == 0, 0.5*q*(1 - q/100 - 0.5*p/100) == 0}, {p, q}, Reals]",
    "Solve[{yy^2 == 20 xx, {xx, yy} == t*{0.6, 0.8} + {5, 0}}, {t, xx, yy}]",
    "NSolve[y == -0.8090169943749475 && (x - 0.7694208842938133)^2 + (y - (-0.25))^2 == 1.090330521158122^2, {x, y}]",

    // Arbitrary-precision Root: both engines print more digits than were
    // asked for, and past digit ~17 they are each other's padding. Woxi's
    // continuation is the correct one (checked against the plastic constant
    // and the quartic's root to 40 digits).
    "N[Root[#^3 - # - 1 &, 1], 10]",
    "N[Root[#^3 - # - 1 &, 1], 30]",
    "N[Root[#^4 - # - 1 &, 1], 15]",

    // Euler's sum-of-powers conjecture needs 27^5+84^5+110^5+133^5 == 144^5;
    // wolframscript's Diophantine machinery finds it, Woxi's bounded search
    // does not reach that far and stays unevaluated.
    "FindInstance[x0^5 + x1^5 + x2^5 + x3^5 == y^5 && x0 > 0 && x1 > 0 && x2 > 0 && x3 > 0, {x0, x1, x2, x3, y}, Integers]",

    // Unprotect[x] on a cold kernel is {} in both engines; inside a verify
    // batch an earlier Protect[x] has already run, so wolframscript answers
    // {"x"}. No stable reference value.
    "Unprotect[x]",

    // NDSolve's InterpolatingFunction grid: Woxi integrates on its nominal
    // 1000-step grid, wolframscript on its own adaptive one, so the number
    // of stored samples differs (13 vs 1001). Same solution, sampled
    // differently — the NDSolve tests that *evaluate* the result conform.
    "s = NDSolve[{y'[t] == -y[t], y[0] == 1}, y, {t, 0, 5}]; Length[(y /. s[[1]])[[2]]]",

    // A *list* of Graphics prints as `-Graphics-` placeholders in Woxi
    // (the RENDERED_PLACEHOLDERS filter only catches a bare one).
    "ArrayPlot /@ CellularAutomaton[{942, {2, {{0, 2, 0}, {2, 1, 2}, {0, 2, 0}}}, {1, 1}}, {{{1}}, 0}, {{10, 30, 10}}]",

    // MidDate on sub-second instants: Woxi carries the instant as one f64
    // count of seconds since the epoch, whose resolution near 1.7e9 is
    // ~2.4e-7 s, so the mean of fractional seconds differs in the 8th
    // decimal. wolframscript averages exactly.
    "MidDate[{DateObject[{2024, 12, 30, 18, 1, 56.77401781082153}], DateObject[{2024, 4, 8, 12, 54, 47.175180435180664}], DateObject[{2024, 8, 13, 22, 45, 35.52135992050171}]}]",

    // Woxi bundles its own NetworkGraph data and exposes properties
    // wolframscript's catalog does not have ("VertexList", "EdgeRules",
    // "AdjacencyMatrix"). Deliberate: the catalog is Wolfram's.
    'ExampleData[{"NetworkGraph", "ZacharyKarateClub"}, "VertexList"][[1 ;; 3]]',
    'ExampleData[{"NetworkGraph", "LesMiserables"}, "VertexList"][[1 ;; 2]]',
    // The mirror image: a name Wolfram's catalog has but whose data Woxi does
    // not bundle stays unevaluated (that is what the unit test pins), while
    // wolframscript returns the actual 325,729-vertex web graph — a 51 MB
    // InputForm that no comparison can use. See conformance_gaps.md.
    'ExampleData[{"NetworkGraph", "WorldWideWeb"}]',

    // TriangleCenter of a triangle embedded in 3D: wolframscript only
    // handles the 2D case and stays unevaluated.
    'TriangleCenter[Triangle[{{0, 0, 0}, {4, 0, 0}, {0, 3, 0}}], "Circumcenter"]',

    // Last-ULP float differences: a polyline length summed in a different
    // order, and two image filters wolframscript accumulates in Real32
    // where Woxi accumulates in f64 before snapping.
    "ShortestCurveDistance[Line[{{1, 0}, {2, 1}, {3, 0}, {4, 1}}], {1, 0}, {3, 0}]",
    "ImageData[RecurrenceFilter[{{1, -0.5}, {1}}, Image[{{0.1, 0.5, 0.9}, {0.2, 0.4, 0.6}}]]]",
    "ImageData[Sharpen[Image[{{0., 0., 0.}, {0., 1., 0.}, {0., 0., 0.}}], {0, 1}]]",

    // The InputStream counter, same story as the ReadString entry above.
    'StringToStream["abc"]',

    // InputForm-only bracketing: as a *string* wolframscript brackets a
    // PatternTest's list left side (`({1, 2})?f`), while the same
    // expression printed at top level is `{1, 2}?f`, which is what Woxi
    // returns. Ditto a Graph's options, which InputForm wraps in a List.
    "Hold[{1, 2}?f]",
    'Graph[{UndirectedEdge[1, 2], UndirectedEdge[2, 3], UndirectedEdge[3, 1]}, VertexLabels -> {1 -> "one"}]',

    // Batch artifact: an earlier case in the same wolframscript session
    // loads GraphUtilities`, so the "not loaded" probe sees the package
    // (run alone, wolframscript agrees with Woxi).
    "{Dimensions[GraphUtilities`GraphCoordinates3D[{1 -> 2, 2 -> 3, 3 -> 1, 3 -> 4}]], Dimensions[GraphUtilities`GraphCoordinates[{a -> b, b -> c, c -> a}]], Max[Abs[GraphUtilities`GraphCoordinates3D[{1 -> 2, 2 -> 3}]]]}",

    // Plot internals: Woxi builds its plots with its own primitive layout
    // (see the three-renderers note), so the sampling grid, the wrapper
    // heads (GraphicsComplex / Annotation / Legended) and where a style
    // directive sits inside the returned expression all differ, even though
    // the picture and the public options agree.
    "Length[SphericalPlot3D[1, {t, 0, Pi/3}, {p, 0, Pi/3}, PlotPoints -> 2][[1, 1]]]",
    "Min[SphericalPlot3D[1, {t, 0, Pi}, {p, 0, 2 Pi}, RegionFunction -> ({#1, #2, #3} . {0, 0, 1} > 0 &)][[1, 1]][[All, 3]]] > -1/1000",
    'Cases[SphericalPlot3D[1, {t, 0, Pi/2}, {p, 0, Pi}, BoundaryStyle -> Black][[1, 2]], _Line, Infinity] =!= {}',
    "Length[Cases[ListVectorPlot[{{{0, 0}, {1, 0}}, {{1, 1}, {0, 1}}}][[1]], _Line | _Arrow, Infinity]] > 0",
    "With[{prims = (ContourPlot[x == y, {x, -3, 3}, {y, -3, 3}, ContourStyle -> {Pink}] /. Tooltip[q_, ___] :> q)[[1]]}, {prims[[1]], Head[prims[[2]]]}]",
    "p = ParametricPlot[{Sin[t], Cos[t]}, {t, 0, 3}][[1]]; {Head[p], Head[p[[1, 2]]]}",
    "Head[First[RevolutionPlot3D[{Cos[t], 1 + Sin[t]}, {t, -Pi/2, 0}, Mesh -> None]]]",
    "First[RevolutionPlot3D[{Cos[t], 1 + Sin[t]}, {t, -Pi/2, 0}, Mesh -> None, PlotStyle -> Opacity[0.2]]][[2, 1]]",
    "Length[DeleteDuplicates[Cases[ParametricPlot3D[{Cos[t], Sin[t], t}, {t, 0, 6}, ColorFunction -> Function[{x, y, z}, ColorData[\"SouthwestColors\"][z]]][[1]], _RGBColor, Infinity]]] > 10",
    "Length[Cases[ParametricPlot3D[{t, Cos[u], Sin[u]}, {t, -3, 3}, {u, 0, 2 Pi}, RegionFunction -> (Abs[#1] < 1 &)], _Polygon, Infinity]] < Length[Cases[ParametricPlot3D[{t, Cos[u], Sin[u]}, {t, -3, 3}, {u, 0, 2 Pi}], _Polygon, Infinity]]",
    "Max[Abs[Cases[ParametricPlot3D[{t, Cos[u], Sin[u]}, {t, -3, 3}, {u, 0, 2 Pi}, RegionFunction -> (Abs[#1] < 1 &)], GraphicsComplex[pts_, _] :> pts[[All, 1]], Infinity][[1]]]] < 1",
    "FreeQ[ParametricPlot3D[{u, v, u v}, {u, 0, 1}, {v, 0, 1}, PlotPoints -> 3][[1]], _RGBColor]",
    "Map[Length, Cases[ParametricPlot3D[{u, v, u v}, {u, 0, 1}, {v, 0, 1}, Mesh -> 3][[1]], Line[l_] :> l, Infinity]]",
    "Length[ParametricPlot3D[{t, 0, 0}, {t, 0, 1}, PlotRange -> {{0, 0.5}, {-1, 1}, {-1, 1}}][[1]]]",
    "RevolutionPlot3D[{Sin[t], Cos[t]}, {t, 0, Pi}, {z, 0, 1}][[1, 2, 1]]",
    "Head[First[RevolutionPlot3D[{{-Sin[s], s}, {Sin[s], s}}, {s, 0, 1}]][[1]]]",
    "First[RevolutionPlot3D[{Cos[t], 1 + Sin[t]}, {t, -Pi/2, 0}, Mesh -> None, PlotStyle -> Opacity[0.2]]][[2, 2]]",
    "MemberQ[Part[SphericalPlot3D[1, {u, 0, Pi}, {v, 0, 2 Pi}], 1, 2], EdgeForm[]]",
    "ContourPlot3D[x^2 + y^2 + z^2 == 1, {x, 0, 1}, {y, 0, 1}, {z, 0, 1}, Mesh -> None, PlotPoints -> 4][[1, 2, 1]]",
    "d = DensityPlot[x y, {x, -3, 3}, {y, -2, 2}]; r = First[d][[1]]; {Head[r], Dimensions[r[[1]]], r[[2]], AspectRatio /. Options[d], Frame /. Options[d]}",
    "d = DensityPlot[x, {x, 0, 1}, {y, 0, 1}, PlotRange -> {-3, 1}, ColorFunction -> \"TemperatureMap\", PlotLegends -> Automatic]; {Head[d], d[[2]]}",
    "Round[Cases[RegionPlot[y > x/2 + 1 && y < 3 x/2 - 1, {x, -5, 5}, {y, -5, 5}][[1]], Polygon[p_] :> p, Infinity], 1/1000]",
    "Cases[RegionPlot[x < 0, {x, -2, 2}, {y, -2, 2}][[1]], Polygon[p_] :> p, Infinity]",
    "Length[Cases[RegionPlot[{y > x/2 + 1, y < 3 x/2 - 1}, {x, -5, 5}, {y, -5, 5}][[1]], _Polygon, Infinity]]",
    "Cases[RegionPlot[{y > x/2 + 1, y < 3 x/2 - 1}, {x, -5, 5}, {y, -5, 5}][[1]], RGBColor[c__] :> Round[{c}, 1/100], {3}]",
    "Length[RegionPlot[{y > x/2 + 1 && y < 3 x/2 - 1}, {x, -5, 5}, {y, -5, 5}][[1]]]",
    "Cases[RegionPlot[y > x, {x, -1, 1}, {y, -1, 1}, PlotStyle -> Red][[1]], _EdgeForm, Infinity]",
    "Length[Cases[RegionPlot[x^2 + y^2 < 1, {x, -2, 2}, {y, -2, 2}][[1]], _Polygon, Infinity]]",
    "Cases[RegionPlot[x^2 + y^2 < 1, {x, -2, 2}, {y, -2, 2}, BoundaryStyle -> Thick][[1]], _EdgeForm, Infinity]",
    "diskCond = x^2 + y^2 < 1; Length[Cases[RegionPlot[diskCond, {x, -2, 2}, {y, -2, 2}][[1]], _Polygon, Infinity]]",
    "Cases[RegionPlot[x^2 + y^2 > 1, {x, -2, 2}, {y, -2, 2}][[1]], Polygon[outer_ -> holes_] :> {Length[outer], Length[holes]}, Infinity]",
    "s = StreamPlot[{x + 2, 0}, {x, -1, 1}, {y, -1, 1}]; segs = SortBy[Cases[s, {Arrowheads[{{a_, _}}], c_RGBColor, Arrow[p_]} :> {Mean[p][[1]], List @@ c, a}, Infinity], First]; {Round[segs[[1, 2]], 0.25], Round[segs[[-1, 2]], 0.25], Max[segs[[All, 3]]]}",
    "Max[Flatten[Cases[StreamPlot[{x, y}, {x, 0, 1}, {y, 0, 1}, RegionFunction -> Function[{x, y}, x + y < 0.5]][[1]], (Line[p_] | Arrow[p_]) :> (#[[1]] + #[[2]] & /@ p), Infinity]]] < 0.5",
    // Charts expose no symbolic primitive list (see "Chart functions have no
    // symbolic primitive list at all" in conformance_gaps.md).
    "Head[BarChart[{0.3, 0.7}][[1]] /. Disk[c_, r_, a_] :> Disk[c, r*2, a]]",
    "Length[PieChart[{1, 2, 3}][[1]]]",

    // Manipulate's Initialization: Woxi has no DynamicModule to scope it
    // to, and its controls re-resolve the body on every frame, so the
    // definitions have to stay in the global scope after the Manipulate
    // returns. wolframscript keeps them inside the module.
    "Manipulate[myhelper[a], {a, 0, 10}, Initialization :> (myhelper[x_] := x^2 + 1)]; myhelper[3]",

    // A branching runaway recursion: both engines answer
    // `TerminatedEvaluation[RecursionLimit]`, but wolframscript's
    // termination unwinds through every boundary in its way — `CheckAbort`
    // included, verified in tests/interpreter_tests/control_flow.rs — so it
    // also tears down the rest of the batch script, which then never
    // reaches its DONE sentinel. The harness reads that as a flake and
    // bisects the whole batch down to this one case, ten kernel starts
    // deep, before writing it off.
    "$RecursionLimit = 40; b[n_] := b[n - 1] + b[n - 2] + b[n - 3]; b[1]",
    // The same termination, from a value that re-reads its own symbol.
    "ys = Append[ys, 1]; Head[ys]",

    // Socket failure model: wolframscript answers every operation on an
    // unusable socket with a Failure["SocketsLink", …] carrying the live
    // SocketObject (and so its random UUID); Woxi returns a bare $Failed by
    // design. Documented in conformance_gaps.md — the UUID alone makes the
    // comparison unrepeatable.
    'srv = SocketOpen[0]; p = srv["DestinationPort"]; Close[srv]; {IntegerQ[p], srv["DestinationPort"], srv["UUID"], srv["Properties"]}',

    // `Needs` takes effect for the *next* input unit, and a batch is one
    // CompoundExpression — so wolframscript has already read
    // `InterpolatingFunctionDomain` into `Global`` by the time the `Needs`
    // on its left evaluates, and answers with the shadowed `Global`` symbol
    // instead of the package one. Run as two lines of a file (which is what
    // the unit test's own two statements amount to) it gives `{{1, 4}}`,
    // matching Woxi. Same reason the CONTEXT_SENSITIVE filter below drops
    // cases whose *setup* is a context construct; here the construct is in
    // the expression itself.
    'Needs["DifferentialEquations`InterpolatingFunctionAnatomy`"]; InterpolatingFunctionDomain[Interpolation[{1, 4, 9, 16}]]',

    // wolframscript's Hurwitz zeta at a negative s is off in the third digit
    // (-0.0033354818…; mpmath and Woxi agree on -0.0033395080…). See
    // "Machine `PolyGamma` and Hurwitz `Zeta` values" in conformance_gaps.md.
    "Zeta[-5.817415911509695, 0.1295065568974257]",

    // Sin[t] == Sin[t + 2 Pi/5]: wolframscript writes the roots 3 Pi/10 and
    // -7 Pi/10 as unsimplified ArcTan expressions in nested radicals (see
    // "Trig equations whose roots wolframscript leaves as ArcTan forms" in
    // conformance_gaps.md).
    "Solve[Sin[t] == Sin[t + 2 Pi/5], t]",
    "Reduce[Sin[t] == Sin[t + 2 Pi/5] && 0 <= t < 2 Pi, t, Reals]",
    "Reduce[z == Sin[t] && Sin[t] == Sin[t + 2 Pi/5] && Inequality[0, LessEqual, t, Less, 2 Pi] && z > 0, {z, t}, Reals]",
    // When Reduce factors a shared equation out of its disjunction is not
    // decoded (see "Reduce keeps a common equation inside each branch").
    "Reduce[z == Sin[t] && Sin[t] == 1/2 && 0 <= t < 2 Pi && z > 0, {z, t}, Reals]",
    // RegionCentroid of a difference: wolframscript discretizes an inexact
    // disk (…11784 against the exact …11841), and works out the part of a
    // hole that sticks out, which Woxi leaves unevaluated (see
    // "RegionCentroid of a region difference" in conformance_gaps.md).
    "RegionCentroid[RegionDifference[Rectangle[{-1, -1}, {1, 1}], Disk[{0.38, 0.38}, 0.55]]]",
    "RegionCentroid[RegionDifference[Rectangle[{0, 0}, {2, 2}], Disk[{2, 2}, 1]]]",
    // HighlightImage rasterizes through the front end at the display's
    // scale (twice the pixels on a Retina Mac, with a minimum height), see
    // "HighlightImage returns the image at its own size".
    "img = ConstantImage[Black, {20, 10}]; r = HighlightImage[img, ImageMarker[{{10, 0}, {10, 10}}, Graphics[{White, Thick, Line[{{0, 0}, {0, 10}}]}]]]; {ImageDimensions[r], ImageData[r][[5, 10]][[1]] > 0.5, ImageData[r][[5, 3]][[1]]}",
    // Apart / ApartSquareFree with Modulus: WL mixes partial fractions taken
    // over the rationals with coefficients reduced mod p in a way no model
    // reproduces (see "Apart with Modulus" in conformance_gaps.md).
    "Apart[1/(x^2 + x), Modulus -> 3]",
    "ApartSquareFree[(1 - x^2)/(x^4 + 2 x^2 + 1), Modulus -> 2]",
    // BooleanMaxterms/BooleanMinterms without variables return a
    // BooleanFunction whose InputForm is WL's internal BDD encoding
    // ("BDD" -> {…}); Woxi leaves the call unevaluated.
    "BooleanMaxterms[{{0, 1, 1}}]",
    // Symbolic MatrixPower of a matrix with radical eigenvalues: WL's
    // sign normalization of the eigenvector factors is not decoded (see
    // "Symbolic MatrixPower with irrational or complex eigenvalues").
    "MatrixPower[{{a, b}, {c, d}}, n, {1, 0}]",
    // ConstantImage with options: WL appends Magnification -> Automatic to
    // the image's options; Woxi's Image has no magnification slot (the
    // ColorSpace and ImageSize parts are tested with Options).
    "ConstantImage[RGBColor[0, 0.5, 1], {50, 50}, ImageSize -> 100]",
    // Graph layouts: WL's spring-electrical and layered layouts (and its
    // GraphicsComplex output with curved self-loops) are not reproduced
    // coordinate for coordinate.
    "GraphPlot[{1 -> 4, 1 -> 5, 2 -> 3, 2 -> 5, 3 -> 5, 4 -> 5, 5 -> 5}]",
    "LayeredGraphPlot[PetersenGraph[]]",
    "LayeredGraphPlot[{1 -> 2, 1 -> 3, 2 -> 3, 1 -> 4, 2 -> 4, 1 -> 5}, Left]",
    // CountryData: WL's curated data (finer outlines and its own
    // coordinate scale for the shapes, full official names, entity lists for
    // the groups) against Woxi's bundled 1:110m outlines and names.
    "Map[Length, CountryData[\"Belgium\", \"SchematicCoordinates\"]] === {Length[CountryData[\"Belgium\", \"Polygon\"][[1]]]}",
    "w = CountryData[\"World\", \"SchematicCoordinates\"]; a = CountryData[\"Antarctica\", \"SchematicCoordinates\"]; {Head[w], Length[w] > 100, MatchQ[w[[1, 1]], {_Real, _Real}], Max[a[[All, All, 1]] /. l_List :> Max[l]] < -60}",
    "pts = Flatten[CountryData[\"Egypt\", {\"Shape\", {\"Equirectangular\", {0, 0}}}][[1, All, 1]], 1]; {0.4 < Min[pts[[All, 1]]] < 0.5, 0.45 < Max[pts[[All, 1]]] < 0.65}",
    "pts = Flatten[CountryData[\"World\", {\"Shape\", {\"Equirectangular\", {0, 180}}}][[1, All, 1]], 1]; {Max[Abs[pts[[All, 1]]]] <= Pi, Min[pts[[All, 1]]] < -3.1, Max[pts[[All, 1]]] > 3.1}",
    "pts = Flatten[CountryData[\"World\", {\"Shape\", {\"Orthographic\", {0, 0}}}][[1, All, 1]], 1]; Max[Norm /@ pts] <= 1.0000001",
    "MemberQ[CountryData[\"EU\"], \"CzechRepublic\"]",
    "CountryData[\"Italy\", \"FullName\"]",
    "CountryData[\"CzechRepublic\", \"FullName\"]",
    "CountryData[\"Italy\", \"Polygon\"] === CountryData[\"Italy\", \"SchematicPolygon\"]",
    // WL's outline is Polygon[GeoPosition[{{{lat, lon}, …}}]] (Mean stays
    // unevaluated on it) and exists for territories too small for Woxi's
    // 1:110m outlines; Woxi's is a bare Polygon of {lon, lat} points.
    "Round[Mean[First[CountryData[\"WesternSahara\", \"SchematicPolygon\"]]], 5]",
    "CountryData[\"Gibraltar\", \"SchematicPolygon\"]",

    // The cases below are cataloged under "Unit-test conformance sweep
    // (misc cluster, 2026-11)" in conformance_gaps.md.
    // Audio`Waveform is Woxi's stand-in for the sound player of a
    // Demonstration notebook; a plain kernel has no definition for it.
    "Length[First[Audio`Waveform[Audio`Square, 440., 0.1, Overtones -> 5, SampleRate -> 65536]]]",
    "Take[First[Audio`Waveform[Audio`Triangle, 1., 1., SampleRate -> 8]], 8]",
    // Before their first use the plot functions are autoload stubs in
    // wolframscript ({Protected, ReadProtected}); once loaded they are
    // HoldAll, which is what Woxi reports (same story as ParallelDo).
    "Attributes[{Plot, DensityPlot3D, BodePlot, ListPlot}]",
    // Same story: a fresh kernel gives Woxi's {Listable, NumericFunction,
    // Protected}; ReadProtected appears once an earlier case in the batch
    // has loaded the function's definitions.
    "Attributes[Hypergeometric0F1Regularized]",
    // A bare `∑`/`∏` glyph is WL's prefix Sum/Product operator, so
    // `Hold[∑]` is a syntax error there; Woxi reads it as a symbol so the
    // Demonstrations that use the glyph only for display load.
    "Head[Hold[∑]]",
    "Head[Hold[∏]]",
    "Hold[Subscript[∑, i = 1]]",
    // Stored objects in an older internal form, from Demonstration
    // notebooks: Woxi evaluates them, wolframscript 14 rejects them.
    'z = TemporalData[EventSeries, {{{3.5, 4.5, 6.}}, {{0, 2, 1}}, 1}]; {z["Values"], z["Times"]}',
    'TemporalData[EventSeries, {{{1, 2, 3}}, {{10, 14, 2}}, 1}]["Times"]',
    "ci = CompiledFunction[{Blank[Real]}, {{3, 0, 0}}, {0, 2, 3, 0, 0}, {{1}}, Function[{x}, {Round[x], 2}], Evaluate]; cr = CompiledFunction[{Blank[Real]}, {{3, 0, 0}}, {0, 2, 3, 0, 0}, {{1}}, Function[{x}, {x, 1}], Evaluate]; {ci[2.4], cr[2.4]}",
    "cf = CompiledFunction[{Blank[Real], Blank[Integer]}, {{3, 0, 0}, {2, 0, 0}, {3, 0, 1}}, {0, 2, 3, 0, 0}, {{1}}, Function[{x, n}, NestList[#/3 &, x, n]], Evaluate]; cf[1/2, 3]",
    // A version-10 serialized CompiledFunction with rank-1 arguments:
    // wolframscript 15's kernel crashes on it every time ("The product
    // exited for an unknown reason"), so the case never reports.
    "f = CompiledFunction[{10, 10.1, 5848}, {{Blank[Real], 1}, {Blank[Real], 1}}, {{3, 1, 0}}, {{0., {3, 0, 4}}}, {0, 3, 5, 0, 5}, {{1}}, Function[{a, b}, Cross[{-Part[a, 2] + Part[b, 2], Part[a, 1] - Part[b, 1], 0.}, a/Norm[a]], Listable], Evaluate]; {f[{{1., 0., 0.}, {0., 1., 0.}}, {0., 0.}], f[{1., 0., 0.}, {0., 0.}]}",
    "f = NearestFunction[1, {3, 1}, 1, {1, 2, 3}, Automatic, Hold[Nearest[{1, 2, 3} -> {a, b, c}]]]; {f[2.2], f[2.6, 2]}",
    // ExampleData content is generated (see "ExampleData content is
    // generated by design"): a TimeSeries rather than TemporalData, and the
    // 494BUS bandwidth is the generated matrix's.
    'Head[ExampleData[{"Statistics", "AirlinePassengerMiles"}, "TimeSeries"]]',
    'm = ExampleData[{"Matrix", "494BUS"}]; Max[Abs[Subtract @@@ m["NonzeroPositions"]]]',
    // Woxi's word list is English only.
    'DictionaryWordQ["pomme", Language -> "French"]',
    // wolframscript holds stream 3 for its own output file, so its first
    // StringToStream is InputStream[String, 4] where a kernel's is 3.
    'ReadList[StringToStream["a b"], Word, Foo -> 1]',
    // TraditionalForm templates (see "TraditionalForm boxes are written out
    // inline instead of as TemplateBoxes").
    'ToBoxes[TraditionalForm[Subsuperscript[q, 1, "*"]]]',
    // TreePlot's Graphics internals: wolframscript draws the legacy
    // GraphPlot picture (a GraphicsComplex with Hue directives and a disk
    // radius from its own heuristics); Woxi lays the tree out its own way.
    "TreePlot[{1 -> 2, 2 -> 3}, Top]",
    "TreePlot[{1 -> 2, 2 -> 3}]",
    // Bare package names read on a line after the package was loaded: the
    // harness joins the setup and the case into one line, where they would
    // be read before the Get runs.
    "{Context[ClusterFlatten], Context[Linkage]}",
    // Image[Graphics[…]] and SetAlphaChannel[Graphics[…], …] rasterize
    // through the front end at the display's scale (twice the pixels on a
    // Retina Mac), see "Rasterizing a Graphics depends on the display scale".
    "ImageDimensions[Image[Graphics[{White, Disk[]}, PlotRange -> {{-1, 1}, {-1, 1}}, ImageSize -> {{246, 246}, {246, 246}}, Background -> Black]]]",
    "m = Image[{{1, 0}, {1, 1}}]; {ImageData[AlphaChannel[SetAlphaChannel[Image[Table[0.5, {3}, {4}]], m]]], ImageData[AlphaChannel[SetAlphaChannel[m, Image[{{1, 0.5, 0}, {0.25, 0.75, 0.5}, {1, 1, 1}}]]]], ImageDimensions[SetAlphaChannel[Graphics[Disk[]], m]]}",
    // Adaptive sampling and the nesting of the 3D plot primitives are not
    // decoded (see "3D plots sample and nest differently"); likewise the
    // ParametricPlot / ComplexRegionPlot region meshes, ComplexPlot3D's grid
    // (just inside the range) with its Legended wrapper, and textured
    // surfaces (see "Plot parts nest differently").
    "ParametricPlot[{(v + u)*Cos[u], (v + u)*Sin[u]}, {u, 0, 2*Pi}, {v, 0, 5}, PlotStyle -> {Opacity[1], Texture[Image[{{{0.5, 0.5, 0.5}, {0.6, 0.6, 0.6}}, {{0.7, 0.7, 0.7}, {0.8, 0.8, 0.8}}}]]}]",
    "gc = SphericalPlot3D[1, {t, 0, Pi}, {p, 0, 2 Pi}, PlotPoints -> 5, TextureCoordinateFunction -> ({#5, 1 - #4} &), PlotStyle -> Directive[Texture[Image[{{0, 1}, {1, 0}}]]]][[1]]; {Length[Cases[gc[[2]], _Texture]], Length[gc[[3]][[2]]] == Length[gc[[1]]]}",
    "Block[{conv = 2, dis = -3, icos = 1, sep = 0}, v = PolyhedronData[\"Icosahedron\", \"VertexCoordinates\"]; h1a = SphericalPlot3D[Norm[v[[2]]], {theta, 0, VectorAngle[v[[2]], v[[4]]]}, {phi, 0, (2 Pi)/5}, RegionFunction -> ({#1, #2, #3} . v[[4]] \\[Cross] v[[12]] > 0 &), MaxRecursion -> 0, PlotPoints -> conv, Mesh -> None, BoundaryStyle -> Black][[1]]; h1 = Translate[h1a, dis Mean[v[[{2, 4, 12}]]]]; h2 = Rotate[h1, -(1/5) (2 Pi), v[[4]]]; h3 = Translate[(Rotate[{h1, h2}, (2 Pi #1)/5, {0, 0, 1}] &) /@ Range[5], {0, 0, sep}]; h4 = {RGBColor[0.3, 1, 0.8], Rotate[h3, Pi, {0, 1, 0}]}; Graphics3D[{{RGBColor[0.9, 1, 0.5], PolyhedronData[\"Icosahedron\", \"Insphere\"]}, {Scale[GraphicsComplex[PolyhedronData[\"Icosahedron\", \"VertexCoordinates\"], Line[PolyhedronData[\"Icosahedron\", \"EdgeIndices\"]]], icos {1, 1, 1}, {0, 0, 0}]}, {RGBColor[0.7, 1, 1], h3}, h4}, Boxed -> False, SphericalRegion -> True, ViewAngle -> 0.09, ViewPoint -> {3.2, -10, 5.2}, PlotRange -> 1.7, ImageSize -> 380]]",
    "ListPlot3D[{{1,2,3},{4,5,6},{7,8,9}}]",
    "ComplexRegionPlot[Abs[z] <= 1, {z, -1 - I, 1 + I}]",
    "ComplexRegionPlot[{Re[z^2] < 1, Im[z^2] < 1}, {z, 2}]",
    "ComplexPlot3D[Sin[z], {z, -Pi - 2*I, Pi + 2*I}, PlotLegends -> Automatic]",
    "ComplexPlot3D[z^3, {z, -3 - 3*I, 3 + 3*I}, PlotLegends -> Automatic]",
    "ComplexPlot3D[AiryAi[z], {z, -2 - 2*I, 2 + 2*I}, PlotLegends -> Automatic]",
    "ComplexPlot3D[WeberE[2, z], {z, -2 - 2*I, 2 + 2*I}, PlotLegends -> Automatic]",
    "ComplexPlot3D[HermiteH[1/2, z], {z, -1 - I, 1 + I}, PlotLegends -> Automatic]",
    "w[x_] := Piecewise[{{{Sin[x], x}, x > 0.5}, {{x, -1}, x <= 0.5}}]; p = First[Cases[ParametricPlot3D[With[{temp = w[t]}, Flatten@{AngleVector[{temp[[1]], t}], temp[[2]] + 1}], {t, 0, 1}], Line[q_] :> q, Infinity]]; {First[p], Last[p]}",
    "Max[ParametricPlot3D[{u, v, 0}, {u, 0, 2}, {v, 0, u}, PlotPoints -> 5][[1, 1]][[All, 2]]]",
    "pts = First[RevolutionPlot3D[2, {t, 1, 3}, {th, 0, 2 Pi}, RevolutionAxis -> {1, 0, 0}]][[1]]; {Round[Min[pts[[All, 1]]], 0.01], Round[Max[pts[[All, 1]]], 0.01], Round[Max[pts[[All, 2]]], 0.01]}",
    "Length[Cases[ParametricPlot3D[{Cos[t], Sin[t], t}, {t, 0, 6}], Line[p_] :> p, Infinity][[1]]]",
    "Length[Cases[ParametricPlot3D[{t, 0, 0}, {t, 0, 1}, PlotRange -> {{0, 0.5}, {-1, 1}, {-1, 1}}][[1]], _Line]]",
    "p = ParametricPlot3D[{Cos[t] Sin[q], Sin[t] Sin[q], -Cos[q]}, {t, 0, 2 Pi}, {q, 0, Pi}, Mesh -> None, ColorFunction -> (RGBColor[#4/7, #5/4, 0.3] &), ColorFunctionScaling -> False, PlotPoints -> 4]; Take[p[[1, 2]], {2, 3}]",
    "p = ParametricPlot3D[{3 Cos[t], 3 Sin[t], u}, {t, 0, 2 Pi}, {u, 5, 9}, ColorFunction -> (RGBColor[#4, #5, #3] &), PlotPoints -> 3]; Cases[p[[1, 2]], RGBColor[r_, g_, b_] /; 0 <= r <= 1 && 0 <= g <= 1 && 0 <= b <= 1, Infinity] // Length",
    "ListPlot3D[{{0,0,0},{1,0,1},{0,1,2},{1,1,3}}]",
    "ListPlot3D[{{1,2,3},{4,5,6}}, Mesh -> None]",
    "g = ContourPlot3D[(x^2 + y^2 + z^2 + 0.9991)^2 == 4 (x^2 + z^2), {x, -1.2, 1.2}, {y, -3., 3.}, {z, -3., 3.}, PlotPoints -> 20]; c = First[g]; {Head[c], Length[c[[1]]] > 0, Length[c[[3, 2]]] == Length[c[[1]]], c[[3, 1]]}",
    "c = First[ContourPlot3D[x^2 + y^2 + z^2, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, Contours -> {0.25, 0.64}, PlotPoints -> 10]]; tris = Cases[c[[2]], Polygon[t_] :> t, Infinity]; {Length[tris], 3 Total[Length /@ tris] > 2 Length[c[[1]]], Max[Flatten[tris]] == Length[c[[1]]]}",
    "ContourPlot3D[x^2 + y^2 - z^2, {x, -2, 2}, {y, -2, 2}, {z, -2, 2}, Contours -> 5, Mesh -> None]",
    "ContourPlot3D[x^2 + y^2 - z^2, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}]",
    "ContourPlot3D[x^2 + y^2 - z^2, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, Mesh -> None, ContourStyle -> Opacity[0.4]]",
    "pts = First[RevolutionPlot3D[2, {t, 1, 3}, RevolutionAxis -> {1, 0, 0}]][[1]]; {Round[Min[pts[[All, 1]]], 0.01], Round[Max[pts[[All, 1]]], 0.01], Round[Max[pts[[All, 2]]], 0.01], Round[Max[pts[[All, 3]]], 0.01]}",
    "First[RevolutionPlot3D[t, {t, 1, 3}, RevolutionAxis -> {0, 0, 1}]] === First[RevolutionPlot3D[t, {t, 1, 3}]]",
    // Plot's adaptive sampler starts a hair inside the endpoints, so its
    // y range is 0.99999995… rather than 1 (see "`Plot` samples just inside
    // the interval's ends").
    "PlotRange[Plot[x^2, {x, 0, 1}]]",
    // wolframscript never runs a Manipulate's (Synchronous)Initialization,
    // Woxi does (see "`Manipulate`'s `Initialization` is not scoped").
    "Manipulate[x + q, {x, 0, 1}, SynchronousInitialization :> {q = 5}]; q",
    // ImageLines' Hough-transform peak picking is not decoded: WL reports
    // several near-duplicate lines per stroke (see "ImageLines finds other
    // lines").
    "Round[First /@ ImageLines[Image[Table[If[x == 10 || y == 5, 1, 0], {y, 20}, {x, 30}]]], 0.01]",
    "Round[First /@ ImageLines[Image[Table[If[x == y, 1, 0], {y, 20}, {x, 20}]]], 0.01]",
    // NSolve/N[Solve] of a numeric system: wolframscript orders (and for
    // the restricted three-body system repeats) the roots its homotopy
    // continuation finds; Woxi sorts the distinct roots. See "NSolve root
    // order and multiplicity" in conformance_gaps.md.
    "s = NSolve[{11.464832350802919 == Sqrt[x^2 + (y - 3.5)^2] + Sqrt[(x + 5.)^2 + (y + 5.)^2], 12.476647545814785 == Sqrt[(x - 6.)^2 + (y + 4.)^2] + Sqrt[(x + 5.)^2 + (y + 5.)^2]}, {x, y}]; Round[{x, y} /. s, 0.001]",
    "mu = 0.1; s = NSolve[{-x == -((1 - mu) (x + mu)/Sqrt[(x + mu)^2 + y^2]^3) + (-mu) (x - 1 + mu)/Sqrt[(x - 1 + mu)^2 + y^2]^3, -y == (-((1 - mu)/Sqrt[(x + mu)^2 + y^2]^3 - (-mu)/Sqrt[(x - 1 + mu)^2 + y^2]^3)) y}, {x, y}]; {Length[s], Sort[Round[{x, y} /. s, 0.001]]}",
    "r = Rationalize[#, 0] &; s = N[Solve[{x^2 + (r[-0.532088886237956] - y)^2 == r[0.4679111137620437], (r[0.5652579374235682] - x)^2 + (r[-0.32635182233306964] - y)^2 == r[0.05643698595227112]}, {x, y}]]; Round[10^6 {x, y} /. s]",
    // NSolve of a system in the cosines and sines of several unknowns:
    // Woxi lists the principal angles, wolframscript 15 a sample of 16
    // period-shifted instances of its own choosing (and 16 complex roots of
    // the system Woxi leaves unevaluated). These pin Woxi's own list; the
    // same tests compare the cosines and sines, which both agree on. See
    // "NSolve of a system in the cosines and sines of several unknowns" in
    // conformance_gaps.md.
    "Round[10^4 {x, y} /. NSolve[{Cos[x] == 1 + 1.5 Cos[y], Sin[x] == 1.5 Sin[y]}, {x, y}]]",
    "Round[10^4 {a, b} /. NSolve[Cos[a] == 2 - 2 Cos[Pi - b] && Sin[a] == 2 Sin[Pi - b], {a, b}]]",
    "Round[10^4 {x, y} /. NSolve[{Cos[x] == 1/2, Sin[y] == 1/2}, {x, y}]]",
    "Round[10^4 {x, y, z} /. NSolve[{Cos[x] + Cos[y] == z, Sin[x] == Sin[y], z == 1}, {x, y, z}]]",
    "Length[NSolve[{Cos[x] == 4 + 1.5 Cos[y], Sin[x] == 1.5 Sin[y]}, {x, y}]]",
    "NSolve[{x + Cos[x] == Cos[y], Sin[x] == Sin[y]}, {x, y}]",
    // FindInstance picks a point by an internal heuristic (1027, -1075).
    "FindInstance[x > 1000, x]",
    "FindInstance[x < -1000, x]",
    // The optimizer stops 5*10^-7 short in L, which Round makes visible.
    "Round[10^6 {#[[1]], {L, a} /. #[[2]]} &[FindMaximum[{100 a Exp[-a^2/2] + Exp[-(L - 52)^2/100], a > 0 && L >= 45}, {{L, 45}, {a, 0.05}}]]]",
    // Arbitrary-precision complex parts and overflowing machine products
    // follow wolframscript's internal bignum error tracking (per-part
    // precisions, General::munfl and 0. for an exact 1); see "Software
    // arithmetic past the machine range" in conformance_gaps.md.
    "{N[(2 + I)^5, 20], N[(1 + I)^(-2), 20]}",
    "1.*^200 * 1.*^200 / (1.*^300 * 1.*^100) // N",
    // wolframscript's machine closed form for the integral cancels away
    // eight digits (-6.3*10^-8 off); Woxi's value is exact to the last digit.
    "Chop[Integrate[Sqrt[6.5 - 0.18*h + 0.002*h^2], {h, 0, 40}] - 78.81253032630696]",
    // A DifferentialEquations`InterpolatingFunctionAnatomy` function, which
    // wolframscript only knows after Needs; Woxi provides it built in.
    "InterpolatingFunctionDomain[Interpolation[{{1}, {4}, {9}}]]",
    // A difference of symbolic order takes wolframscript minutes, past the
    // batch timeout (the forms were checked one by one).
    "DifferenceDelta[i^2, {i, n}]",
    "DifferenceDelta[i, {i, n}]",
    "DifferenceDelta[i^2, {i, n, h}]",
    // NDSolve / NDEigensystem / FEM / FindFit numerics: wolframscript's
    // methods meet the asserted tolerances differently (or, for the DAE,
    // fail); see "NDSolve accuracy and step control" in conformance_gaps.md.
    "eqns = {50 (1 - 100 r^2) D[ca[z, r], z] == D[r D[ca[z, r], r], r]/(10^9 r) - 2500 Exp[-721.674/T[z, r]] ca[z, r], 50 (1 - 100 r^2) D[cb[z, r], z] == D[r D[cb[z, r], r], r]/(10^9 r) + 2500 Exp[-721.674/T[z, r]] ca[z, r] - 2500 Exp[-1202.79/T[z, r]] cb[z, r], 3.75 (1 - 100 r^2) D[T[z, r], z] == 0.1 D[r D[T[z, r], r], r]/r + 25000 Exp[-721.674/T[z, r]] ca[z, r] + 25000 Exp[-1202.79/T[z, r]] cb[z, r], D[Tx[z, r], z] == -5 (Tx[z, r] - T[z, r]), T[0, r] == 350., Tx[0, r] == 350., ca[0, r] == 1, cb[0, r] == 0., (D[ca[z, r], r] /. r -> 10^-6) == 0, (D[ca[z, r], r] /. r -> 0.1) == 0, (D[cb[z, r], r] /. r -> 10^-6) == 0, (D[cb[z, r], r] /. r -> 0.1) == 0, (D[T[z, r], r] /. r -> 10^-6) == 0, 0.1 (D[T[z, r], r] /. r -> 0.1) == -5 (T[z, 0.1] - Tx[z, 0.1])}; {tr, tx, a, b, cc0} = NDSolveValue[eqns, {T, Tx, ca, cb, cc}, {z, 0, 1}, {r, 10^-6, 0.1}]; {Abs[tr[0.405, 0.015] - 385.463] < 0.05, cc0}",
    "k = 2 Pi/10.; s = NDSolve[{I D[u[t, x], t] + D[u[t, x], x, x] == 0, u[0, x] == E^(I k x), u[t, -5.] == u[t, 5.]}, u, {t, 0, 2}, {x, -5., 5.}]; (Abs[u[1.5, 0.7] - E^(I (k 0.7 - k^2 1.5))] /. First[s]) < 10^-4",
    "k = 2 Pi/10.; s = NDSolve[{I D[u[x, t], t] + D[u[x, t], x, x] == 0, u[x, 0] == E^(I k x), u[-5., t] == u[5., t]}, u, {x, -5., 5.}, {t, 0, 2}]; (Abs[u[0.7, 1.5] - E^(I (k 0.7 - k^2 1.5))] /. First[s]) < 10^-4",
    "data = Table[{t, Exp[-1.3 t^1.2]}, {t, 0, 3, 0.25}]; f[a_?NumericQ, b_?NumericQ][t_?NumericQ] := Exp[-a t^b]; {a, b} /. FindFit[data, f[a, b][t], {{a, 1.0, 2.0}, {b, 1.5, 2.0}}, t] // Chop[# - {1.3, 1.2}, 10^-6] &",
    "e = {x1'[t] == -x1[t] + 0.1 z2[t], x2'[t] == -2 x2[t] + 0.1 z1[t], z1[t] + Exp[z1[t]] == 2 + x1[t], z2[t]^3 + z2[t] == 3 + x2[t], x1[0] == 1, x2[0] == 2}; s1 = NDSolve[e, {x1, x2, z1, z2}, {t, 0, 2}, AccuracyGoal -> 12, PrecisionGoal -> 12]; s2 = NDSolve[e, {x1, x2, z1, z2}, {t, 0, 2}, AccuracyGoal -> 3, PrecisionGoal -> 3]; {Length[(x1 /. s2[[1]])[[2]]] < Length[(x1 /. s1[[1]])[[2]]] / 2, Abs[(x1[2] /. s2[[1]]) - 0.2446458436321119] < 10^-3, Abs[(x1[2] /. s1[[1]]) - 0.2446458436321119] < 10^-7}",
    "s = NDSolve[{x'[t] == -x[t] + w[t], u[t] + 100 (w[t] - x[t]) == 0, (1 - u[t])^1.5 == w[t] + x[t]/10, x[0] == 0.5}, {x, u, w}, {t, 0, 3}]; Max[Abs[({x[3], u[3], w[3]} /. First[s]) - {0.4899212327677134, 0.34055710629697045, 0.4865156617047437}]] < 10^-6",
    "{v, f} = NDEigensystem[{-Derivative[2][u][x], DirichletCondition[u[x] == 0, True]}, u[x], {x, 0, Pi}, 3]; {Round[v, 10.^-4], Round[Table[g /. x -> 0.3, {g, f}], 10.^-3]}",
    "Round[NDEigenvalues[(0.9*x^2 + 0.5*x^4)*u[x] - Derivative[2][u][x]/2, u[x], {x, -3.5, 3.5}, 3], 10.^-3]",
    // A large sparse system: wolframscript's iterative solver leaves a
    // residual above 10^-12.
    "n = 60; idx[i_, j_] := (i - 1) n + j; rules = Flatten[Table[{{idx[i, j], idx[i, j]} -> 4.1, If[i > 1, {idx[i, j], idx[i - 1, j]} -> -1., Nothing], If[i < n, {idx[i, j], idx[i + 1, j]} -> -1.2, Nothing], If[j > 1, {idx[i, j], idx[i, j - 1]} -> -0.9, Nothing], If[j < n, {idx[i, j], idx[i, j + 1]} -> -1., Nothing]}, {i, n}, {j, n}]]; perm = Mod[37 Range[n^2], n^2] + 1; rules = rules /. ({r_, c_} -> v_) :> ({perm[[r]], c} -> v); A = SparseArray[rules, {n^2, n^2}]; b = N[Table[Sin[k], {k, n^2}]][[perm]]; x = LinearSolve[A, b]; {Length[x], Max[Abs[A . x - b]] < 10^-12}",
    // A rounding tie at 10^-6 decided by the last bit of the ANOVA sum.
    "lm = LinearModelFit[{{1, 2, 2.}, {2, 1, 3.5}, {3, 5, 7.}, {4, 3, 8.}, {5, 5, 9.}}, {x, y}, {x, y}]; e = lm[\"ANOVATableEntries\"]; {e[[All, 1]], Round[e[[All, 2]], 10^-6], Round[lm[\"ANOVATableFStatistics\"], 10^-6]}",
    // "IndependentVariables" is not a FittedModel property in
    // wolframscript (FittedModel::elmntav, the internal association
    // printed back).
    "fm = LinearModelFit[{{1, 2, 3}, {2, 3, 5}, {3, 5, 6}, {4, 4, 9}}, {Subscript[x, 1], Subscript[x, 1] Subscript[x, 2]}, {Subscript[x, 1], Subscript[x, 2]}]; {Rationalize[fm[\"BestFitParameters\"], 10^-6], fm[\"IndependentVariables\"], Rationalize[fm[2, 3], 10^-6]}",
    // N of the last convergent hits $MaxExtraPrecision in wolframscript,
    // whose fuzzy zero then fails the < 10^-70 test.
    "c = Convergents[ContinuedFraction[N[Sqrt[13], 80]]]; {Take[c, 3], Abs[N[Last[c] - Sqrt[13], 20]] < 10^-70}",
    // A symbolic axis: wolframscript's general rotation formula carries
    // Conjugate and Abs of every component, unsimplified.
    "RotationMatrix[t, {a, 1, 0}]",
    // Root[{f, x0}] keeps an ~20-digit x0 in wolframscript (cataloged under
    // "Transcendental Root[{f, x0}] objects").
    "{Solve[2^x + 3^x == 5, x, Reals], Solve[2^x + 3^x == 10, x, Reals], Solve[3^x + 5^x == 8 x, x, Reals], Solve[E^x + 2^x == 0, x, Reals], N[t /. Solve[2/2^t + 2/3^t == 1, t, Reals]]}",
    // WL 15 leaves very-high-degree Root objects unevaluated (no canonical
    // index form, N does nothing) and Reduce answers with Root[{f, x0}]
    // approximations; Woxi isolates and evaluates the roots.
    "Reduce[x^10000 - 3 x^7 + 1 == 0, x, Reals]",
    "Reduce[x^1001 + 3 x^7 + 1 == 0, x, Reals]",
    "Reduce[x^1001 - 3 x^8 + 2 x == 0, x, Reals]",
    "Reduce[x^1002 - x^1001 - 3 x^9 + x^8 + 2 x^7 == 0, x, Reals]",
    "Root[#^10000 - 3 #^7 + 1 &, 2]",
    "N[Root[#^10000 - 3 #^7 + 1 &, 1]] == N[(1/3)^(1/7)]",
    "Round[10^6 (N[Root[#^10000 - 3 #^7 + 1 &, 2]] - 1)]",
    // Inexact-coefficient Solve/NSolve: wolframscript's factored float forms
    // (0.125*(5. - 1.*Sqrt[…])), its rule order {y -> …, x -> …} and its
    // conjugate-root order come from its numeric pipeline; values agree.
    "Solve[x (1 - x) (x - 0.25) == 0.5 e x, x]",
    "Solve[-2. x^2 + x + a == 0, x]",
    "NSolve[{y == 0., (x - 0.6743742537909496)^2 + (y - 0.2685912942633248)^2 == 0.2685912942633248^2}, {x, y}]",
    "NSolve[{y == 2. x, x^2 + y^2 == -1.}, {x, y}]",
    "Solve[{a/(1 - a) x + y == 1, x - y/(a + 1) == 2}, {x, y}]",
    // Huge-exponent bignums: digits beyond the stated precision (and the last
    // ulp of the precision mark) differ between the two arbitrary-precision
    // kernels; SetPrecision of a binary mantissa is not an exact decimal in
    // WL.
    "10.^30000.",
    "2.^1.*^6",
    "-1 + E^1.*^9",
    "N[Exp[1.*^6] - Exp[1.*^6]/2]",
    "Log[Exp[1.*^6]]",
    "SetPrecision[1.5`20*^10002, Infinity] == 15*10^10001",
    "Exp[10.`30^5]",
    "Exp[-10.`30^5]",
    // Symbolic result forms: DSolve combining (-1 + x)(1 + x) into -1 + x^2,
    // Times order of EllipticK[#1] vs (1 - #1) inside a pure function, and
    // the unimplemented x*Log[1 + E^x] + PolyLog[2, -E^x] antiderivative
    // (cataloged in conformance_gaps.md).
    "DSolve[z[x]/(2 (x - 1)) + z[x]/(2 (x + 1)) + 4 z'[x] == x, z[x], x]",
    "Derivative[1][EllipticK]",
    "Integrate[x E^x/(1 + E^x), x]",
    // NDSolve numerics/internals: wolframscript's method-of-lines grid (25
    // points, coarser accuracy), its Plot re-evaluation counts,
    // NDSolve`StateData reference semantics, and its unevaluated
    // DirichletCondition-in-equation form; Woxi's solution is the more
    // accurate one.
    "g[t_?NumericQ] := (calls++; t); calls = 0; NDSolve[{y'[t] == g[t], y[0] == 0}, y, {t, 0, 1}]; single = calls; calls = 0; Plot[(y /. First[NDSolve[{y'[t] == g[t], y[0] == 0}, y, {t, 0, 1}]])[x], {x, 0, 1}]; {single > 0, calls == single}",
    "w = 3*^15; s = NDSolve[{x'[t] == u[t], u'[t] == -w^2 x[t], x[0] == 1, u[0] == 0}, {x, u}, {t, 0, 5*^-15}]; Max[Table[Abs[(x[t] /. s[[1]]) - Cos[w t]], {t, 0, 5*^-15, 1.3*^-17}]] < 10^-6",
    "u = NDSolveValue[{D[w[t, x], t] == D[w[t, x], x, x] + DirichletCondition[w[t, x] == 0, x == 0] + DirichletCondition[w[t, x] == 0, x == 1], w[0, x] == Sin[Pi x]}, w, {t, 0, 0.1}, {x, 0, 1}]; Round[{u[0.1, 0.5], u[0.1, 0.25]}, 10^-3] == Round[Exp[-Pi^2 0.1] {1, Sin[Pi/4]}, 10^-3]",
    "f = NDSolveValue[{D[u[t, a], t] == -a u[t, a], u[0, a] == 1 + a}, u, {t, 0, 2}, {a, 0, 3}]; {Head[f], f[\"Domain\"], Last[Dimensions[f[\"ValuesOnGrid\"]]], Abs[f[1.5, 2.] - 3 Exp[-3.]] < 10^-6, Abs[f[0.7, 0.33] - 1.33 Exp[-0.231]] < 10^-6}",
    "sol = NDSolve[{D[x[t, k], t, t] == -k^2 x[t, k], x[0, k] == 1, Derivative[1, 0][x][0, k] == 0}, x, {t, 0, 3}, {k, 1, 2}]; Abs[(x[2., 1.5] /. sol[[1]]) - Cos[3.]] < 10^-6",
    "sol = NDSolve[{D[x[t, k], t] == y[t, k], D[y[t, k], t] == -k^2 x[t, k], x[0, k] == 1, y[0, k] == 0}, {x, y}, {t, 0, 3}, {k, 1, 2}]; Max[Abs[({x[2., 1.5], y[2., 1.5]} /. sol[[1]]) - {Cos[3.], -1.5 Sin[3.]}]] < 10^-6",
    "h = NDSolveValue[{D[u[t, a], t] == -u[t, a], u[0, a] == Exp[-200 (a - 1)^2]}, u, {t, 0, 1}, {a, 0, 2}]; {Last[Dimensions[h[\"ValuesOnGrid\"]]], Abs[h[1., 1.03] - Exp[-1. - 200 0.03^2]] < 10^-4}",
    "h = NDSolveValue[{D[u[t, a], t] == -a u[t, a], u[0, a] == 1}, u, {t, 0, 1}, {a, 0, 2}, \"MinPoints\" -> 101]; Last[Dimensions[h[\"ValuesOnGrid\"]]]",
    "f = NDSolveValue[{D[u[t, a], t] == -a u[t, a], u[0, a] == 1 + a}, u, {t, 0, 2}, {a, 0, 3}]; {Abs[Derivative[1, 0][f][1.5, 2.] + 6 Exp[-3.]] < 10^-5, Abs[Derivative[0, 1][f][1.5, 2.] + 3.5 Exp[-3.]] < 10^-5, Abs[Derivative[1, 0][f][0., 3.] + 12.] < 10^-2, Abs[Derivative[1, 0][f][2., 0.] - 0.] < 10^-4}",
    "R = 1/80; {b, d} = NDSolveValue[{2 (1 - (r/R)^2) D[cb[x, r], x] - 5*10^-6/(r + 10^-6) D[r D[cb[x, r], r], r] == NeumannValue[-(cb[x, r] - cd[x, r])/100, r == -R] + NeumannValue[-(cb[x, r] - cd[x, r])/100, r == R], cb[0, r] == 1, -D[cd[x, r], x] == (cb[x, r] - cd[x, r])/10, cd[25, r] == 0}, {cb, cd}, {x, 0, 25}, {r, -R, R}]; v = Table[b[x, r], {x, {1, 5, 25}}, {r, {-R/2, 0, R/2}}]; {Max[v] <= 1, v[[1, 2]] > v[[2, 2]] > v[[3, 2]] > 0, 0 < d[0, 0] < 1}",
    "u = NDSolveValue[{D[w[x, y, t], t] == D[w[x, y, t], x, x] + D[w[x, y, t], y, y], w[x, y, 0] == Sin[Pi x] Sin[Pi y], DirichletCondition[w[x, y, t] == 0, x == 0 || x == 1 || y == 0 || y == 1]}, w, {x, 0, 1}, {y, 0, 1}, {t, 0, 0.2}]; {Head[u], Round[1000 u[0.5, 0.5, 0.1]], Round[1000 Exp[-2 Pi^2 0.1]], Round[10^4 u[0.25, 0.5, 0.2]], Round[10^4 Exp[-2 Pi^2 0.2] Sin[Pi/4]]}",
    "s = NDSolve[{y'[t] == x[t], x'[t] == -y[t], y[0] == 1, x[0] == 0}, {y[t], x[t], y'[t]}, {t, 0, 1}]; Round[10^6 ({y[t], y'[t]} /. First[s] /. t -> 0.5)]",
    "s = NDSolve[{Derivative[0, 1][u][1, t] == u[2, t], Derivative[0, 1][u][2, t] == -u[1, t], u[1, 0] == 1, u[2, 0] == 0}, {u[1, t], u[2, t], Derivative[0, 1][u][1, t]}, {t, 0, 1}]; Round[10^6 (Derivative[0, 1][u][1, t] /. First[s] /. t -> 0.5)]",
    "s = First[NDSolve`ProcessEquations[{x'[t] == x[t], x[0] == 1}, {x}, t]]; s2 = s; NDSolve`Iterate[s2, 1]; Chop[(x[1] /. NDSolve`ProcessSolutions[s]) - E, 10^-5]",
    // ClassifierFunction internals: wolframscript returns the whole
    // ClassifierFunction association for c["Method"]/c["Classes"] queries.
    "c = Classify[{3 -> \"z\", 1 -> \"x\", 2 -> \"y\", 3.2 -> \"z\"}, Method -> \"NearestNeighbors\"]; {c[\"Classes\"], c[\"Method\"]}",
    "c = Classify[{1, 2, 3, 10, 11, 12} -> {0, 0, 0, 1, 1, 1}]; {c[1.5], c[11.5], c[{0, 20}], c[\"Method\"]}",
    // Curated entity data drift (CityData ordering, CountryData
    // figures/flags/descriptions, ProteinData names and GO terms) between
    // Woxi's bundled tables and the live Wolfram knowledgebase.
    "CityData[{All, \"China\"}][[;; 2]]",
    "Map[With[{v = CountryData[\"Germany\", #]}, {Head[v], 0 < v < 1}] &, {\"PovertyFraction\", \"UnemploymentFraction\", \"InfantMortalityFraction\", \"GiniIndex\"}]",
    "EntityValue[Entity[\"Country\", \"Germany\"], \"LifeExpectancy\"] === CountryData[\"Germany\", \"LifeExpectancy\"]",
    "CountryData[\"UnitedStatesMinorOutlyingIslands\", \"BirthRateFraction\"]",
    "CountryData[\"UnitedStates\", {\"Population\", 2008}]",
    "Union[Head /@ CountryData[All, \"Flag\"]]",
    "Head[Entity[\"Country\", \"Japan\"][\"Flag\"]]",
    "Union[ImageQ /@ CountryData[\"Europe\", \"Flag\"]]",
    "CountryData[\"France\", \"FlagDescription\"]",
    "Count[CountryData[All, \"FlagDescription\"], _String] > 230",
    "CountryData[\"Reunion\", \"FlagDescription\"]",
    "SubsetQ[CountryData[\"France\", \"InternationalOrganizations\"], {\"EU\", \"NATO\", \"UN\", \"GroupOf7\"}]",
    "MemberQ[CountryData[\"France\", \"InternationalOrganizations\"], \"OAS\"]",
    "CountryData[\"Reunion\", \"InternationalOrganizations\"]",
    "Union[StringQ /@ Entity[\"Country\", \"Japan\"][\"InternationalOrganizations\"]]",
    "Length[Select[CountryData[], MemberQ[CountryData[#, \"InternationalOrganizations\"], \"EU\"] &]]",
    "ProteinData[\"CFL1\", \"Name\"]",
    "StringLength[ProteinData[\"CFL1\", \"Sequence\"]] == ProteinData[\"CFL1\", \"SequenceLength\"]",
    "ProteinData[\"CFL2\", \"MolecularFunctions\"]",
    "ProteinData[\"CFL2\", \"MolecularFunctions\", \"Name\"]",
    "MemberQ[ProteinData[\"Classes\"], \"ActinBinding\"]",
    // A property the bundled table lacks: Woxi says Missing["NotAvailable"],
    // WL has a curated value (`Quantity[18371, "Daltons"]`).
    "ProteinData[\"CFL1\", \"MolecularWeight\"]",
    // Wolfram quirks Woxi does not reproduce: FindShortestTour refusing
    // DistanceFunction -> GeoDistance, Det/NullSpace not simplifying
    // radical/rational entries, CoordinateTransform failing on a point list,
    // FittedModel::dof leaving RSquared unevaluated, TranslationTransform
    // re-nesting a Line, ImageResize's nearest-neighbor upscale,
    // Normal[GraphicsComplex] dropping Text coordinates.
    "{Head[First[#]], Last[#]} &[FindShortestTour[{{37.2, -93.3}, {42.1, -72.6}, {39.8, -89.6}, {40.7, -74.0}}, DistanceFunction -> GeoDistance]]",
    "Det[{{1/(1 + Sqrt[2]), 1}, {1, 1/(1 - Sqrt[2])}}]",
    "Det[{{1/Sqrt[1 + Sin[1]^2], Sin[1]/Sqrt[1 + Sin[1]^2]}, {-Sin[1]/Sqrt[1 + Sin[1]^2], 1/Sqrt[1 + Sin[1]^2]}}]",
    // A speed ratio of Woxi's own Det (no simplification pass for a large
    // constant matrix); WL's Det is slower than 4x the plain products.
    "rot[t_] := {{Cos[t], -Sin[t]}, {Sin[t], Cos[t]}}; pt[k_] := {Cos[2 Pi k/17], Sin[2 Pi k/17]}; dir[t_, a_, b_] := rot[t] . Normalize[pt[a] - pt[b]]; ms = Table[{rot[Pi/3] . dir[2 Pi/3, k, k + 1], dir[-Pi/3, k + 1, k]}, {k, 30}]; plain = First[AbsoluteTiming[Table[m[[1, 1]] m[[2, 2]] - m[[1, 2]] m[[2, 1]], {m, ms}]]]; time = First[AbsoluteTiming[dets = Det /@ ms]]; {time < 4 plain, AllTrue[dets, NumericQ], Max[Abs[N[dets] + Sqrt[3.]/2]] < 10^-12}",
    "Det[{{(1 - Sqrt[5])/4, 1/2, (-3 + Sqrt[5] - 8/(1 + Sqrt[5]))/4}, {1/2, 1/2 + 1/(1 + Sqrt[5]), 1/(1 + Sqrt[5])}, {(-1 - Sqrt[5])/4, (-1 + Sqrt[5])/4, 1/2}}]",
    "NullSpace[{{1, a}, {a/(1 - a) + a/(a - 1), 0}}]",
    "Rest /@ CoordinateTransform[\"Spherical\" -> \"Cartesian\", {{1, Pi/2, 0}, {2, 0, 0}}]",
    "fm = NonlinearModelFit[{{0.078, 2.5}, {0.176, 4.7}, {0.33, 7.2}}, {p (x^q + x^r), q < 1}, {{p, 13.}, {q, 0.5}, {r, 2.5}}, x]; {Round[10^6 {p, q} /. fm[\"BestFitParameters\"]], (r > 10 && r < 1000) /. fm[\"BestFitParameters\"], Round[10^6 fm[\"RSquared\"]], $MessageList}",
    "TranslationTransform[{1, 2}][Line[{{0, 0}, {1, 1}}]]",
    "ImageData[ImageResize[Image[{{0., 1.}}], {4, 1}]]",
    "Normal[GraphicsComplex[{{0, 0}, {1, 2}, {3, 4}}, {Text[\"a\", 3], Text[2, 2, {-1, 0}]}]]",
    // The legacy `EdgeRenderingFunction` gets the pre-`Graph` arguments the
    // Demonstrations were written against (`{u, v}`, the edge's label);
    // wolframscript 15 hands it `UndirectedEdge[u, v]` twice. See
    // "GraphPlot's legacy EdgeRenderingFunction arguments" in
    // conformance_gaps.md.
    "g = GraphPlot3D[{a -> b, c -> b}, EdgeRenderingFunction -> (e[#2] &)]; {Cases[g, _e, Infinity], Length[Cases[g, _Tube, Infinity]]}",
    // Signs and degenerate bases of arbitrary-precision eigenvectors, see
    // "Eigenvectors of arbitrary-precision symmetric matrices" in
    // conformance_gaps.md.
    "m = N[{{2, 1, 0}, {1, 3, 1}, {0, 1, 4}}, 30]; {vals, vecs} = Eigensystem[m]; {Union[Precision /@ Flatten[{vals, vecs}]], Max[Abs[vals - {3 + Sqrt[3], 3, 3 - Sqrt[3]}]] < 10^-29, Max[Abs[Flatten[m . Transpose[vecs] - Transpose[vecs] . DiagonalMatrix[vals]]]] < 10^-28, Sign[vecs] == Sign[Chop[Eigenvectors[N[m]]]]}",
    "m = {{-1.`20, -3, -3}, {-3, -1.`20, -3}, {-3, -3, -1.`20}}; {vals, vecs} = Eigensystem[m]; {vals, Max[Abs[Flatten[vecs . Transpose[vecs] - IdentityMatrix[3]]]] < 10^-19, Max[Abs[Flatten[vecs - Eigenvectors[N[m]]]]] < 10^-15, vecs[[2, 3]] == 0}",
    // A held `Rational[n, d]` call prints as the fraction, see
    // conformance_gaps.md.
    "Hold[Rational[1, 4]/(1 + x)]",
    "Hold[Rational[3, 4]/y]",
    // Solutions that wolframscript merges, writes with its own digits or
    // selects otherwise, and integer families Woxi does not parametrize. See
    // "Solutions that differ in form or choice" in conformance_gaps.md.
    "Length[Quiet[Solve[{(u - 0.31818181818181834)^2 + (v - 0.4090909090909094)^2 == 0.43121968093205165^2, u == -0.5 k, v == 1.5 k}, {u, v, k}]]]",
    "Reduce[Sin[z] == z/2 && Abs[z] < 3, z]",
    "Reduce[z - Sin[z] + 3/20 == 0 && Abs[z] < 2, z]",
    "N[Root[{(3/20 + #1 - Sin[#1])^2 &, 0.46805807809846134 + 0.8356461500273599*I}]]",
    "Solve[x^2 - y^2 == 0, {x, y}, Integers]",
    "FindInstance[x^2 + y^2 == 25, {x, y}, Integers, 3]",
    // wolframscript's integration misses the event, and loses the solution of
    // the distillation column after 0.2 of 5000 time units.
    "sol = NDSolve[{y'[t] == -1000 (y[t] - Cos[t]), z'[t] == 1/(5 - t)^2, y[0] == 0, z[0] == 0}, {y, z}, {t, 0, 1000}, Method -> {\"EventLocator\", \"Event\" :> z[t] - 1/4, \"EventAction\" :> Throw[tEnd = t, \"StopIntegration\"]}]; {Abs[tEnd - 25/9] < 10^-8, Abs[Last[First[(y /. sol[[1]])[\"Domain\"]]] - 25/9] < 10^-8, Abs[(y /. sol[[1]])[1] - Cos[1.]] < 10^-2}",
    "pa[T_] := 10^(6.90565 - 1211.033/(T + 220.79)); pb[T_] := 10^(6.95464 - 1344.8/(T + 219.482)); hl[x_, T_] := (138.2 x + 167.5 (1 - x)) (T - 80.1); hv[y_, T_] := 30820 y + 34223.65 (1 - y) + (96.3 y + 138.2 (1 - y)) (T - 80.1); eqs = {d[t] + l0[t] == v1[t], pa[T0[t]] y1[t] + pb[T0[t]] (1 - y1[t]) == 760, 5 D[hl[y1[t], T0[t]], t] + (d[t] + l0[t]) hl[y1[t], T0[t]] == v1[t] hv[y1[t], T1[t]] + qc[t], v1[t] + l1[t] == v2[t] + l0[t], x1'[t] + v1[t] y1[t] + l1[t] x1[t] == v2[t] y2[t] + l0[t] y1[t], 760 y1[t] == x1[t] pa[T1[t]], pa[T1[t]] x1[t] + pb[T1[t]] (1 - x1[t]) == 760, D[hl[x1[t], T1[t]], t] + v1[t] hv[y1[t], T1[t]] + l1[t] hl[x1[t], T1[t]] == v2[t] hv[y2[t], T2[t]] + l0[t] hl[y1[t], T0[t]], v2[t] + l2[t] == v3[t] + l1[t] + 10, x2'[t] + v2[t] y2[t] + l2[t] x2[t] == v3[t] y3[t] + l1[t] x1[t] + 5, 760 y2[t] == x2[t] pa[T2[t]], pa[T2[t]] x2[t] + pb[T2[t]] (1 - x2[t]) == 760, D[hl[x2[t], T2[t]], t] + v2[t] hv[y2[t], T2[t]] + l2[t] hl[x2[t], T2[t]] == v3[t] hv[y3[t], T3[t]] + l1[t] hl[x1[t], T1[t]] + 10 hl[0.5, 95.], v3[t] + b[t] == l2[t], 10 x3'[t] + v3[t] y3[t] + b[t] x3[t] == l2[t] x2[t], 760 y3[t] == x3[t] pa[T3[t]], pa[T3[t]] x3[t] + pb[T3[t]] (1 - x3[t]) == 760, 10 D[hl[x3[t], T3[t]], t] + v3[t] hv[y3[t], T3[t]] + b[t] hl[x3[t], T3[t]] == l2[t] hl[x2[t], T2[t]] + qr[t], l0[t] == r[t] d[t], r[t] == 3 + 5 (v1[t] - 19), v3[t] == s[t] b[t], s[t] == 2.5 + 5 (x3[t] - 0.1)}; ics = {x1[0] == 0.8, x2[0] == 0.55, x3[0] == 0.2, y1[0] == 0.911046010241833}; sol = First[NDSolve[Join[eqs, ics], {x1, x2, x3, y1, y2, y3, T0, T1, T2, T3, d, b, l0, l1, l2, v1, v2, v3, qc, qr, r, s}, {t, 0, 5000}]]; {(x1 /. sol)[\"Domain\"], Abs[(d[5000] + b[5000] /. sol) - 10] < 10^-8, Abs[(d[5000] y1[5000] + b[5000] x3[5000] /. sol) - 5] < 10^-6, Abs[(s[5000] - 2.5 - 5 (x3[5000] - 0.1) /. sol)] < 10^-8}",
    // Plot internals (2027-01-01 batch, see the Plot internals note above):
    // sampled points and mesh points on a boundary, primitives indexed into a
    // GraphicsComplex, the number of fill polygons, and streamline extents.
    "p = Plot[x, {x, 0, 1}]; {Head /@ ({p} /. x_ :> f[x]), {p, 1} /. {a_, b_} :> a}",
    "g = Plot3D[Piecewise[{{1, y <= 1}}, 0], {x, 0, 1}, {y, 0, 1}]; pts = Cases[g, {_Real, _Real, _Real}, Infinity]; {Max[pts[[All, 2]]], MinMax[pts[[All, 3]]]}",
    "g = ParametricPlot3D[{s, t, s t}, {s, 0, 1}, {t, 0, 2}, MeshFunctions -> {#3 &, Function[{x, y, z, u, v}, v]}, Mesh -> {{0.5}, {{1.5, Green}}}, MeshStyle -> {Red, {Blue, Thick}}, PlotPoints -> 5, MaxRecursion -> 0]; gc = First[g]; pts = First[gc]; at[style__] := Union[Flatten[Cases[gc, {___, style, Line[l_]} :> l, Infinity]]]; red = at[RGBColor[1, 0, 0]]; green = at[RGBColor[0, 0, 1], Thick, RGBColor[0, 1, 0]]; {Length[red] > 0, Max[Abs[pts[[red, 3]] - 0.5]] < 10^-9, Length[green] > 0, Max[Abs[pts[[green, 2]] - 1.5]] < 10^-9}",
    "g = ParametricPlot3D[{Cos[u], Sin[u], t}, {u, 0, 2 Pi}, {t, -2, 2}, Mesh -> {0, {0.9}}, RegionFunction -> (#3 < 1 + #1/2 &)]; pts = g[[1, 1]]; ring = Select[Flatten[Cases[g, Line[l_] :> Map[pts[[#]] &, l, {2}], Infinity], 2], Abs[#[[3]] - 0.9] < 10^-6 &]; {Length[ring] > 10, Abs[Min[ring[[All, 1]]] + 0.2] < 10^-3}",
    "First /@ Split[Head /@ Cases[ListLinePlot[{{1, 2, 3}, {2, 3, 4}, {0, 1, 2}}, Filling -> {2 -> {3}}][[1]], _Polygon | _Line, Infinity]]",
    "Count[Show[ListLinePlot[{{{0, 0}, {1, 1}}, {{0, 1}, {1, 2}}}, Filling -> {1 -> Axis}], Graphics[Point[{0, 0}]]], _Polygon, Infinity]",
    "s = StreamPlot[{1, 0}, {x, -1, 1}, {y, -1, 1}, StreamPoints -> {{0, 0.5}, {0.25, -0.5}}, StreamScale -> None]; pts = Flatten[Cases[s[[1]], Line[p_] :> p, Infinity], 1]; {Union[Round[pts[[All, 2]], 0.01]], Round[{Min[pts[[All, 1]]], Max[pts[[All, 1]]]}, 0.01]}",
    "s = StreamPlot[{{1, 0}, {0, 1}}, {x, -1, 1}, {y, -1, 1}, StreamPoints -> {{0.5, 0.25}}, StreamScale -> Full]; Sort[Cases[s[[1]], Arrow[p_] :> Round[Max /@ Transpose[p], 0.01], Infinity]]",
    "p = ParametricPlot3D[{t^2, t, 1 - t}, {t, 0, 4}, Mesh -> 3, MeshShading -> {Red, Blue, Green}]; Cases[p, {Directive[c_], Line[l_]} :> {c, Round[{l[[1, 2]], l[[-1, 2]]}, 0.001]}, Infinity]",
    "Count[ParametricPlot3D[{t, t, t}, {t, 0, 1}, PlotPoints -> 11, Mesh -> Full], _Point, Infinity]",
    "p = ParametricPlot3D[{t, t, t}, {t, 0, 3}, Mesh -> 2, MeshStyle -> Orange, MeshShading -> {Automatic, None, Red}]; {Cases[p, {___, Directive[c_], Point[_]} :> c, Infinity], Cases[p, {d___, Line[l_]} :> {{d}, Round[{l[[1, 1]], l[[-1, 1]]}, 0.001]}, Infinity]}",
    "Count[First[Cases[DensityPlot[If[y < 7/10, x, Indeterminate], {x, 0, 1}, {y, 0, 1}, PlotPoints -> {150, 2}, PlotRange -> All], Raster[c_, ___] :> c, Infinity]][[All, 50, 4]], 1.]",
    // Plot internals (2026-12-01 batch): wolframscript expands an automatic
    // BarLegend into its full internal form (a Blend function, contour
    // directives, LegendLayout, LegendMarkerSize, Charting` options).
    "Last[ContourPlot[x, {x, 0, 4}, {y, 0, 1}, Contours -> 1, PlotLegends -> Placed[BarLegend[All, LegendLabel -> \"x\"], Below]]]",
    // A symbolic-argument Interpolation prints WL's internal
    // InterpolatingFunction state (spline data, packed flags).
    "Interpolation[{1, 4, 9, 16}, y]",
    // Woxi reads an NDSolve solution's derivatives off the equation at each
    // step; wolframscript differentiates its interpolant, which is off by
    // ~5e-6 (first order) and ~1e-7 (second derivative), so these accuracy
    // assertions are Woxi-only.
    "s = First[NDSolve[{y'[t] == Cos[t] y[t], y[0] == 1}, y, {t, 0, 40}]]; {y'[0] /. s, Abs[y'[20.3] - Cos[20.3] y[20.3] /. s] < 10^-7}",
    "s = First[NDSolve[{x''[t] == -x[t], x[0] == 0, x'[0] == 1}, x, {t, 0, 1}]]; Abs[x''[0.5] + Sin[0.5] /. s] < 10^-12",
    // Nonlinear stationary PDEs by finite elements are not implemented;
    // wolframscript solves this one. See "NDSolve of a nonlinear stationary
    // PDE on a region" in conformance_gaps.md.
    "Head[NDSolveValue[{-Laplacian[u[x, y], {x, y}] + u[x, y]^2 == 1, DirichletCondition[u[x, y] == 0, True]}, u, Element[{x, y}, Disk[]]]]",
    // Plot internals (2026-11-25 batch): primitive layout,
    // GraphicsComplex/List wrappers, option lists, legend structures,
    // sampling counts and per-primitive styling differ from wolframscript's
    // (see the Plot internals note above).
    "g = DistributionChart[{{0, 1, 1, 2, 2, 2, 2, 3, 9}, {5, 5, 6}}, ChartElementFunction -> \"HistogramDensity\"]; {Length[Cases[g, _Polygon, Infinity]], Cases[g, Rectangle[{x0_, y0_}, {x1_, y1_}] :> Round[{x1 - x0, y0, y1}, 0.01], Infinity]}",
    "Cases[GraphPlot[{{1 -> 2, \"x\"}, {2 -> 3, \"y\"}, {3 -> 1, \"z\"}}, EdgeRenderingFunction -> ({Line[#1]} &)], _Text, Infinity]",
    "Cases[GraphPlot[{{1 -> 2, \"x\"}, {2 -> 3, \"y\"}, {3 -> 1, \"z\"}}, EdgeRenderingFunction -> ({Line[#1], Text[#3, Mean[#1]]} &)], Text[s_, _] :> s, Infinity]",
    "Cases[GraphPlot[{{Style[a -> 0, \"TraditionalForm\"] -> b, \"x\"}, {c -> b, \"y\"}}, DirectedEdges -> True, VertexLabeling -> True], Text[Style[s_String, ___], ___] :> s, Infinity]",
    "Cases[GraphPlot[{{a -> b, \"x\"}, {a -> b, \"y\"}, {c -> b, \"z\"}}, DirectedEdges -> True, VertexLabeling -> True], Text[Style[s_String, ___], ___] :> s, Infinity]",
    "edges = Table[Floor[i/2] -> i, {i, 2, 63}]; pts = GraphPlot[edges][[1, 1]]; {Length[Union[Round[pts[[All, 2]], 0.001]]] > 6, Round[Mean[EuclideanDistance[pts[[#1]], pts[[#2]]] & @@@ (List @@@ edges)], 0.001]}",
    "Needs[\"GraphUtilities`\"]; Cases[GraphUtilities`ExpressionTreePlot[f[a, b], VertexLabeling -> None], Tooltip[Point[i_], l_] :> {i, l}, Infinity]",
    "VertexLabeling /. Options[GraphUtilities`ExpressionTreePlot]",
    "Needs[\"GraphUtilities`\"]; First[GraphUtilities`ExpressionTreePlot[f[a, g[b]], Left, 1]][[1]]",
    "g = GraphPlot3D[{a -> b, b -> c}, VertexLabeling -> True, VertexRenderingFunction -> None, Method -> \"SpringEmbedding\"]; {Cases[g, Text[Style[l_, z_], i_, o_] :> {l, z, i, o}, Infinity], Length[Cases[g, _Sphere, Infinity]], Options[g]}",
    "g = GraphPlot3D[{1 -> 2, 2 -> 3}, PlotStyle -> Gray, VertexLabeling -> False, ImageSize -> 300]; {Cases[g[[1]], _GrayLevel | _Hue, Infinity], Rest[List @@ g]}",
    "Cases[LayeredGraphPlot[{1 -> 5, 2 -> 5, 3 -> 5, 4 -> 5}], Disk[p_, ___] :> p, Infinity]",
    "Cases[LayeredGraphPlot[{1 -> 4, 2 -> 4, 3 -> 4}], Disk[p_, ___] :> p, Infinity]",
    "Cases[LayeredGraphPlot[{1 -> 2, 1 -> 3, 1 -> 4, 2 -> 5, 2 -> 6, 3 -> 5, 3 -> 7, 4 -> 6, 4 -> 7, 5 -> 8, 6 -> 8, 7 -> 8}], Disk[p_, ___] :> p[[1]], Infinity]",
    "e = Union[Flatten[Table[With[{p = Permutations[Range[4]][[k]]}, Table[If[p[[i]] < p[[i + 1]], p -> ReplacePart[p, {i -> p[[i + 1]], i + 1 -> p[[i]]}], Nothing], {i, 3}]], {k, 24}]]]; pts = Cases[LayeredGraphPlot[e], Disk[q_, ___] :> q, Infinity]; pos = AssociationThread[VertexList[Graph[e]], pts]; mid = (Max[pts[[All, 1]]] + Min[pts[[All, 1]]])/2; rows = GatherBy[pts, Round[#[[2]], 10.^-6] &]; {Abs[pos[{1, 2, 3, 4}][[1]] - mid] <= 1/2, Abs[pos[{4, 3, 2, 1}][[1]] - mid] <= 1/2, Length[rows], Min[Map[Min[Differences[Sort[#[[All, 1]]]] /. {} -> {1}] &, rows]] >= 1}",
    "Union[Cases[LayeredGraphPlot[{1 -> 2, 2 -> 3}, PlotStyle -> Gray], _GrayLevel | _RGBColor, Infinity]]",
    "Union[Cases[GraphPlot[{1 -> 2}, PlotStyle -> Gray, EdgeStyle -> Red], _GrayLevel | _RGBColor, Infinity]]",
    "g = GraphPlot[Table[i -> Mod[i, 30] + 1, {i, 30}], VertexRenderingFunction -> (f[#1] &)]; p = Cases[g, f[q_] :> q, Infinity]; {Length[p], Round[Mean[Table[EuclideanDistance[p[[i]], p[[Mod[i, 30] + 1]]], {i, 30}]], 0.01]}",
    "With[{p = Cases[LayeredGraphPlot[{1 -> 2, 1 -> 3, 3 -> 4}, AspectRatio -> 1/4], Disk[q_, ___] :> q, Infinity]}, Chop[(Max[p[[All, 2]]] - Min[p[[All, 2]]]) / (Max[p[[All, 1]]] - Min[p[[All, 1]]]) - 1/4]]",
    "l = First[Cases[ParametricPlot[{Sin[7 t], Cos[3 t]}, {t, 0, 50}], Line[l_] :> l, Infinity]]; d = Differences[l]; Max[MapThread[VectorAngle, {Most[d], Rest[d]}]] < 0.27",
    "l = First[Cases[ParametricPlot[{Exp[-t/20] Cos[t]/100, Exp[-t/20] Sin[t]}, {t, 0, 2000}, AspectRatio -> 1], Line[l_] :> l, Infinity]]; d = Differences[{100 #[[1]], #[[2]]} & /@ l]; {Max[MapThread[If[Norm[#1] > 0.01 && Norm[#2] > 0.01, VectorAngle[#1, #2], 0] &, {Most[d], Rest[d]}]] < 0.27, Length[l] < 3000}",
    "Round[Exp[Cases[Options[Show[LogPlot[Exp[x], {x, 0, 7}, GridLines -> Automatic], Graphics[Point[{1, 1}]]], GridLines], {_, y_List} :> y, Infinity][[1]]]]",
    "First[ArrayPlot[{{0, 1}, {1, 2}}, PlotRange -> {0, 2}]]",
    "First[ArrayPlot[{{0, 1}, {1, 4}}, PlotRange -> 2]]",
    "Options[Plot3D[undefinedF[x], {x, -2, 2}, {y, -2, 2}]]",
    "Options[Plot3D[undefinedF[x], {x, -2, 2}, {y, -2, 2}, Axes -> False]]",
    "Options[ParametricPlot3D[undefinedF[t], {t, 0, 1}]]",
    "r = RegionPlot3D[x > -1/2 && x < 21/2 && y > -4 && y < 4 && (x - 5)^2 + (z - 5)^2 > 25, {x, -.5, 10.5}, {y, -5, 5}, {z, -.5, 5}]; pts = Select[First[First[r]], -3.5 < #[[2]] < 3.5 && 0.5 < #[[1]] < 9.5 && -0.2 < #[[3]] < 4 &]; {Length[pts] > 1000, Max[Abs[Norm[{#[[1]] - 5, #[[3]] - 5}] - 5] & /@ pts] < 0.08}",
    "g = RegionPlot3D[x^2 + y^2 + z^2 < 1 && x + y > 0, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, ColorFunction -> (Directive[Green, Opacity[0.3]] &), Mesh -> None]; {Head[First[g]], Union[Cases[First[g], _RGBColor | _Opacity, Infinity]], MemberQ[List @@ First[g], VertexNormals -> _]}",
    "Cases[Plot[x, {x, 0, 1}, PlotStyle -> Opacity[0.5]][[1]], Directive[__], Infinity]",
    "cols = Cases[ParametricPlot3D[{Cos[t], Sin[t], t}, {t, 0, 6}, ColorFunction -> 52], _RGBColor, Infinity]; {Length[DeleteDuplicates[cols]] > 10, Max[Abs[List @@ cols[[1]] - List @@ ColorData[52, 1]]] < 0.02, Max[Abs[List @@ cols[[-1]] - List @@ ColorData[52, 10]]] < 0.02}",
    "FreeQ[ParametricPlot3D[{u, v, u v}, {u, 0, 1}, {v, 0, 1}, PlotPoints -> 3, PlotStyle -> Red][[1, 2]], {___, _RGBColor, _Polygon}]",
    "Union[Cases[ParametricPlot3D[{Cos[u], v, Sin[u]}, {u, 0, 2 Pi}, {v, 0, 1}, PlotPoints -> 3, PlotStyle -> FaceForm[Yellow, Brown]][[1, 2]], {f_FaceForm, _Polygon} :> f]]",
    "Cases[ParametricPlot3D[{u, v, u v}, {u, 0, 1}, {v, 0, 1}, PlotPoints -> 3][[1, 2]], Directive[_Specularity, c_RGBColor, Lighting -> _] :> c]",
    "Cases[ParametricPlot3D[{{u, v, u v}, {u, v, 1 + u v}}, {u, 0, 1}, {v, 0, 1}, PlotPoints -> 3][[1, 2, 2]], Directive[_, c_RGBColor, ___] :> c]",
    "Cases[ParametricPlot3D[{u, v, u v}, {u, 0, 1}, {v, 0, 1}, PlotPoints -> 3, Mesh -> None, BoundaryStyle -> Red][[1, 2]], {_AbsoluteThickness, c_, Line[segs_]} :> {c, Length[segs]}]",
    "Cases[ParametricPlot3D[{u, v, u v}, {u, 0, 1}, {v, 0, 1}, PlotPoints -> 3, Mesh -> None, BoundaryStyle -> Black][[1]], {t_AbsoluteThickness, _, _Line} :> t, Infinity]",
    "Cases[ParametricPlot3D[{u, v, u v}, {u, 0, 1}, {v, 0, 1}, PlotPoints -> 3, Mesh -> None, PlotStyle -> Red, BoundaryStyle -> AbsoluteThickness[3]][[1]], {_AbsoluteThickness, s_, _Line} :> s, Infinity]",
    "PlotRangePadding /. Options[RevolutionPlot3D[{t, t^2}, {t, 0, 1}]]",
    "PlotRangePadding /. Options[RevolutionPlot3D[{t, t^2}, {t, 0, 1}, PlotRange -> {0, 2}]]",
    "Length[Union[Cases[First /@ (Cases[#, _RGBColor, Infinity] & /@ First[RevolutionPlot3D[{{t}, {-t}, {2 t}}, {t, 0, 1}]]), _RGBColor]]]",
    "PlotRange /. Options[RevolutionPlot3D[{{Log[t + 1]}, {-Log[t + 1]}}, {t, 0, 5}, PlotRange -> 20]]",
    "PlotRange /. Options[RevolutionPlot3D[t, {t, 0, 5}, PlotRange -> 2]]",
    "g = RevolutionPlot3D[r, {r, 0, 1}, ColorFunction -> Function[{x, y, z}, Hue[z]]]; {Length[Cases[g, (VertexColors -> c_) :> c, Infinity][[1]]], Length[g[[1, 1]]]}",
    "BoxRatios /. Options[RevolutionPlot3D[{t, t}, {t, 0, 1}]]",
    "g = ParametricPlot3D[{t, 2 t, 3 t}, {t, 0, 1}, PlotPoints -> 1000]; {Length[First[Cases[g, Line[p_] :> p, Infinity]]], FreeQ[g, PlotPoints]}",
    "Length[First[Cases[ParametricPlot3D[{t, 2 t, 3 t}, {t, 0, 1}], Line[p_] :> p, Infinity]]]",
    "First /@ Split[Head /@ Cases[Plot[{-Sqrt[1 - x^2], Sqrt[1 - x^2]}, {x, -1, 1}, Filling -> {1 -> {2}}][[1]], _Polygon | _Line, Infinity]]",
    "First /@ Split[Head /@ Cases[Show[Plot[{x, x^2, x^3}, {x, 0, 1}, Filling -> {1 -> {3}, 2 -> Axis}]], _Polygon | _Line, Infinity]]",
    "First /@ Split[Head /@ Cases[Show[Plot[{x, x^2}, {x, 0, 1}, Filling -> {2 -> {1}}], Graphics[Point[{0, 0}]]], _Polygon | _Line, Infinity]]",
    "Cases[ParametricPlot[{2 Cos[t], 2 Sin[t]}, {t, 0, 2 Pi}, RegionFunction -> Function[{x, y}, x > 0]], Line[p_] :> Round[{First[p], Last[p]}, 0.001], Infinity]",
    "pts = Cases[ParametricPlot[{2 Cos[t], 2 Sin[t]}, {t, 0, 2 Pi}, RegionFunction -> Function[{x, y}, (x - 3/2)^2 + y^2 <= 25/4 && (x - 1/2)^2 + y^2 >= 9/4]], Line[p_] :> p, Infinity]; {Length[pts], AllTrue[Flatten[pts, 1], (#[[1]] - 3/2)^2 + #[[2]]^2 <= 25/4 + 10^-6 &]}",
    "p = Plot[{PolyGamma[x + 1], Log[x]}, {x, 0, 5}]; g = Show[p, Graphics[Point[{1, 0}]]]; lo = Min[Cases[g, Line[pts_] :> pts[[All, 2]], Infinity]]; {Abs[lo - PlotRange[p][[2, 1]]] < 10^-9, lo > PlotRange[g][[2, 1]]}",
    "n = 0; ParametricPlot[{u, v}, {u, 0, 1}, {v, 0, 1}, ColorFunction -> ((n++; Blend[{Red, Blue}, #3]) &), PlotPoints -> 3, MaxRecursion -> 0]; n",
    "p = ParametricPlot[{Cos[t], Sin[t]}, {t, 0, Pi}, PlotStyle -> Dashed, ColorFunction -> Function[{x, y, u}, Hue[u]]]; g = Show[p, Graphics[Point[{0, 0}]]]; {Count[g, _Line, Infinity], Count[g, VertexColors, Infinity]}",
    "First[Cases[PolarPlot[1, {t, 0, 2 Pi}, ColorFunctionScaling -> False, ColorFunction -> If[1 < 2, (Hue[#4/3] &), Automatic]], _RGBColor, Infinity]]",
    "Cases[BubbleChart[{{1, 2, 3}, {2, 3, 4}, {3, 1, 2}}, ChartStyle -> {Red, Blue}], {Directive[_, c_], Disk[p_, _]} :> {p, c}, Infinity]",
    "f[x_?NumericQ, y_?NumericQ] := (n++; x y); {n = 0; ContourPlot[f[x, y], {x, -1, 1}, {y, -1, 1}, MaxRecursion -> 0, PlotPoints -> 5]; n, n = 0; ContourPlot[f[x, y], {x, -1, 1}, {y, -1, 1}, PlotPoints -> 9, MaxRecursion -> 0]; n, n = 0; ContourPlot[f[x, y], {x, -1, 1}, {y, -1, 1}, MaxRecursion -> 0]; n}",
    "Resampling /. Cases[First[DensityPlot[x y, {x, 0, 1}, {y, 0, 1}]], r_Raster :> Last[r], Infinity]",
    "c = ContourPlot[x y, {x, 0, 1}, {y, 0, 1}, PlotLegends -> Automatic]; {Head[c], c[[2]]}",
    "Last[ContourPlot[x + y, {x, 0, 1}, {y, 0, 1}, Contours -> 3, PlotLegends -> Placed[Automatic, Below]]]",
    "{Options[DensityPlot[x y, {x, 0, 1}, {y, 0, 1}, PlotRange -> All], PlotRangePadding], Options[ContourPlot[x y, {x, 0, 1}, {y, 0, 1}], PlotRangePadding], Options[DensityPlot[x y, {x, 0, 1}, {y, 0, 1}, PlotRangePadding -> None], PlotRangePadding]}",
    "g = ContourPlot[1 - Exp[-20 x], {x, 0, 1}, {y, 0, 1}, Contours -> 9]; xs = Flatten[Cases[Normal[g], Line[p_] :> p[[All, 1]], Infinity]]; {Length[Cases[Normal[g], _Line, Infinity]], Min[xs] < 0.02, Length[DeleteDuplicates[Cases[g,            _RGBColor | _Hue, Infinity]]]}",
    "Head[First[ContourPlot[{{x^2 - y^2, 2 x y}, {x, y}}, {x, -4, 4}, {y, -4, 4}, Contours -> {0}, ContourShading -> None]]]",
    "Max[Abs[Flatten[Cases[Normal[ContourPlot[{2 y - 1/3}, {x, -1, 1}, {y, -1, 1}]], Line[p_] :> p[[All, 2]], Infinity]] - 1/6]] < 10^-6",
    "g = ContourPlot[x^2 + y^2 == 4, {x, -3, 3}, {y, -3, 3}, ContourStyle -> Thick]; {Length[g], Head[g[[1]]], Head[g[[2]]], Head[Graphics[g[[1]], g[[2]]]]}",
    "FrameLabel /. Options[ContourPlot[u w, {u, 0, 1}, {w, 0, 1}, FrameLabel -> Automatic]]",
    "cg = CompiledFunction[{11, 15., 5470}, {_Real, _Real}, {{3, 0, 0}, {3, 0, 1}, {3, 0, 2}}, {}, {0, 0, 3, 0, 0}, {{1}}, Function[{x, t}, x - t], Evaluate]; Cases[RegionPlot[cg[x, 0] < cg[y, 0], {x, -1, 1}, {y, -1, 1}][[1]], Polygon[p_] :> Length[p], Infinity] =!= {}",
    "Round[Cases[RegionPlot[y > 0 && y < x && x + 2 y < 1, {x, -2, 2}, {y, -2, 2}, PlotPoints -> 25], Polygon[p_] :> p, Infinity], 1/1000]",
    "Round[Cases[RegionPlot[y > 0 && (y < x && x + 2 y < 1 || y < -x && 2 y - x < 1), {x, -2, 2}, {y, -2, 2}, PlotPoints -> 25], Polygon[p_] :> Sort[p], Infinity], 1/1000]",
    "Cases[RegionPlot[{y > x/2 + 1, y < 3 x/2 - 1}, {x, -5, 5}, {y, -5, 5}][[1]], Directive[RGBColor[c__], Opacity[_]] :> Round[{c}, 1/100], Infinity]",
    "Length[Cases[RegionPlot[{y > x/2 + 1 && y < 3 x/2 - 1}, {x, -5, 5}, {y, -5, 5}][[1]], _Polygon, Infinity]]",
    "g = RegionPlot[{y > x, y < 2 x}, {x, 0, 1}, {y, 0, 1}][[1]]; Map[Head, Cases[g, _Polygon | _Line, Infinity]]",
    "g = VectorPlot[{1, y}, {x, 0, 1}, {y, 0, 1}, VectorPoints -> 4, VectorStyle -> Arrowheads[0]]; {Length[Cases[g[[1]], _Line, Infinity]], Length[Cases[g[[1]], _Arrow, Infinity]]}",
    "g = VectorPlot[{1, 0}, {x, 0, 1}, {y, 0, 1}, VectorPoints -> 4, StreamPoints -> Coarse, StreamScale -> None, StreamColorFunction -> None, StreamStyle -> Red]; {Length[Cases[g[[1]], {RGBColor[1., 0., 0.], _Line}, Infinity]] > 5, MemberQ[g[[1]], {___, RGBColor[1., 0., 0.], _Arrow}, Infinity]}",
    "segs = SortBy[Cases[StreamPlot[{1, 0}, {x, 0, 1}, {y, 0, 1}, StreamColorFunction -> Function[{x, y}, GrayLevel[x]]], {_Arrowheads, c_, Arrow[p_]} :> {Mean[p][[1]], List @@ c}, Infinity], First]; {Round[segs[[1, 2]], 0.2], Round[segs[[-1, 2]], 0.2]}",
    "p = ParametricPlot[{r Cos[t], r Sin[t]}, {r, 1, 2}, {t, 0, 3 Pi/2}, PlotPoints -> 20]; Length[Union[Round[Select[Flatten[Cases[p, Polygon[pts_] :> pts, Infinity], 1], Abs[Norm[#] - 2] < 10^-9 &], 10^-6]]] >= 77",
    "Cases[ArrayPlot[{{0, 1}, {1, 0}}, Mesh -> {{1}, False}], _Line, Infinity]",
    "m = {{1, 2, 3}, {2, 3, 4}, {3, 4, 5}}; pts[r_] := Flatten[Cases[Normal[ListContourPlot[m, RegionFunction -> r]], Polygon[q_] :> q, Infinity], 1]; a = pts[#1 + #2 < 4 &]; b = pts[#3 > 3 &]; {Max[Total /@ a] <= 4, Max[Total /@ a] > 3.9, Min[Total /@ b] >= 4, Min[Total /@ b] < 4.1}",
    "Cases[First[ParametricPlot[{Cos[t], Sin[t]}, {t, 0, 2 Pi}]], _AbsoluteThickness, Infinity]",
    "Cases[First[Plot[Sin[t], {t, 0, 3}, PlotStyle -> AbsoluteThickness[5]]], _AbsoluteThickness, Infinity]",
    "Cases[First[PolarPlot[1, {t, 0, Pi}, PlotStyle -> {Thickness[0.006], AbsoluteThickness[3]}]], _Thickness | _AbsoluteThickness, Infinity]",
    "Cases[First[PolarPlot[1, {t, 0, Pi}, PlotStyle -> {Thickness[0.006]}]], _Thickness | _AbsoluteThickness, Infinity]",
    "Cases[Show[ListPolarPlot[{{0, 1}, {Pi/2, 2}}], Graphics[Circle[]]], Point[p_] :> Round[p, 0.01], Infinity]",
    "g = ContourPlot3D[x == 0, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, ColorFunction -> Function[{x, y, z, f}, If[y < 0.5, Red, Black]], Mesh -> None]; {Union[Cases[First[g], _RGBColor, Infinity]], FreeQ[Rest[List @@ g], ColorFunction]}",
    "c = First[ContourPlot3D[x^2 + y^2 + z^2 == 1, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, Mesh -> 3, PlotPoints -> 12]]; lines = Cases[c[[2]], Line[l_] :> l, Infinity]; xs = Union[Round[Cases[lines[[1]], {x_, _, _} :> x, {2}], 0.01]]; {Head[c], Length[lines], Length[xs], xs == -Reverse[xs]}",
    "c = First[ContourPlot3D[x^2 + y^2 + z^2 == 1, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, Mesh -> 2, MeshStyle -> {Blue, Red}, PlotPoints -> 10]]; Cases[c[[2]], {___, s_, Line[_]} :> s, Infinity]",
    "g = ParametricPlot3D[{{{Cos[t], Sin[t], 0}, {0, Cos[t], Sin[t]}}, {Sin[t], 0, Cos[t]}}, {t, 0, 2 Pi}]; Length[Union[Cases[g, Directive[c_RGBColor, _] :> c, Infinity]]]",
    "Map[Length, Cases[ParametricPlot3D[{u, v, u v}, {u, 0, 1}, {v, 0, 1}, Mesh -> 0][[1]], Line[l_] :> l, Infinity]]",
    "Head[ContourPlot[x == y, {x, -3, 3}, {y, -3, 3}][[1]]]",
    "With[{prims = (ContourPlot[x == y, {x, -3, 3}, {y, -3, 3}, ContourStyle -> {Pink}] /. Tooltip[q_, ___] :> q)[[1]]}, {Head[prims], Cases[prims, _RGBColor, Infinity], Head[First[Cases[prims, _Line, Infinity]]]}]",
    "lineA = -5 - 3*x + 2*y; Head[ContourPlot[lineA == 0, {x, -9, 9}, {y, -9, 9}][[1]]]",
    "Options[RevolutionPlot3D[t^2, {t, 0, 2}], BoxRatios]",
    "tube = True; r = 0.05; g = ParametricPlot3D[{Cos[t], Sin[t], t/5}, {t, 0, 6}, PlotStyle -> If[tube, {Tube[r]}, Automatic]]; {Cases[g, h_Tube :> Length[h], Infinity], Count[g, _Line, Infinity]}",
    "Options[ListPlot[{1, 2, 3}, Epilog -> {Disk[]}, Frame -> True], Frame]",
    "g = Plot[x, {x, 0, 1}, Epilog -> {Point[{0, 0}]}]; Cases[Show[g, Epilog -> Join[Lookup[Options[g, Epilog], Epilog], {Point[{1, 1}]}]][[2]], _Rule]",
    "MatchQ[ParametricPlot3D[{u, v, u v}, {u, 0, 1}, {v, 0, 1}, ColorFunction -> Hue, PlotPoints -> 3][[1, 2, 2]], Lighting -> _]",
    "p = ParametricPlot3D[{Cos[t] Sin[q], Sin[t] Sin[q], -Cos[q]}, {t, 0, 2 Pi}, {q, 0, Pi}, Mesh -> None, ColorFunction -> (RGBColor[#4/7, #5/4, 0.3] &), ColorFunctionScaling -> False, PlotPoints -> 4]; Take[p[[1, 2]], {3, 4}]",
    "p = ParametricPlot3D[{3 Cos[t], 3 Sin[t], u}, {t, 0, 2 Pi}, {u, 5, 9}, ColorFunction -> (RGBColor[#4, #5, #3] &), PlotPoints -> 3, Mesh -> None]; Cases[p[[1, 2]], RGBColor[r_, g_, b_] /; 0 <= r <= 1 && 0 <= g <= 1 && 0 <= b <= 1, Infinity] // Length",
    "InputForm[ColorData[\"Atoms\", \"Image\"][[1, 2, 9, 4]]]",
    "{ColorData[\"Atoms\", \"Image\"][[1, 2, 7, 3]], ColorData[\"Atoms\", \"Image\"][[1, 2, 7, 4, 3, 1]]}",
    "Count[Show[ListPlot[{1, 2, 3}, Joined -> True, PlotMarkers -> \"x\"], Graphics[{}]], _Text, Infinity]",
    "Cases[ContourPlot[x + y, {x, 0, 1}, {y, 0, 1}, ContourStyle -> {{Opacity[0.5], Red}, {Thick, Blue}}][[1]], _Directive, Infinity]",
    "pts = Flatten[Cases[Normal[ContourPlot[(y - x^2) (y - 2 x^2) == 0, {x, -1, 1}, {y, -1, 1}]], Line[p_] :> p, Infinity], 1]; Length[Select[pts, Abs[#[[2]] - 2 #[[1]]^2] < 10^-3 && 0 < Abs[#[[1]]] < 0.08 &]] > 0",
    "AspectRatio /. Options[Show[ListPlot[{1, 2, 3}, ImageSize -> {550, 400}], Graphics[Point[{0, 0}]]]]",
    "Options[ListPlot3D[{{1, 2}, {2, 3}}]]",
    "Options[ListPlot3D[{{1, 2}, {2, 3}}, Axes -> False, BoxRatios -> {1, 1, 1}]]",
    "g = ListPlot3D[Table[i, {i, 5}, {j, 5}], Mesh -> 3, MeshFunctions -> {#3 &}]; Union[Cases[g, Line[s_] :> Flatten[s], Infinity] // Flatten // Map[g[[1, 1, #, 3]] &, #] &]",
    "g = ListPlot3D[{{0, 0, 0}, {1, 0, 1}, {0, 1, 0}, {1, 1, 1}}, Mesh -> {{0.5}}, MeshFunctions -> {#3 &}]; MemberQ[Cases[g, Line[s_] :> Flatten[s], Infinity] // Flatten // Map[g[[1, 1, #, 3]] &, #] &, 0.5]",
    "Cases[Plot[x^2, {x, 0, 1}, PlotStyle -> {{Red, Arrowheads[{0.05, 0.05, 0.05}]}}], _Arrowheads, Infinity]",
    "ParametricPlot3D[{Cos[u], 2 v, Sin[u]}, {u, 2 Pi, 0.9}, {v, 1, 0}, PlotStyle -> FaceForm[Black, Blue]] === ParametricPlot3D[{Cos[u], 2 v, Sin[u]}, {u, 0.9, 2 Pi}, {v, 0, 1}, PlotStyle -> FaceForm[Black, Blue]]",
    "ParametricPlot3D[{Cos[t], Sin[t], t}, {t, 3, -1}] === ParametricPlot3D[{Cos[t], Sin[t], t}, {t, -1, 3}]",
    "Plot3D[x^2 - y, {x, 2, -1}, {y, 1, 0}, PlotRange -> {{0, 1}, All, All}] === Plot3D[x^2 - y, {x, -1, 2}, {y, 0, 1}, PlotRange -> {{0, 1}, All, All}]",
    "(Ticks /. Options[RectangleChart3D[{{1, 2, 3}, {2, 1, 2}, {3, 3, 1}}]])[[2]]",
    "Cases[Plot3D[x^2, {x, -1, 1}, {y, -1, 1}, Mesh -> None, Filling -> -3], Polygon[q_?(ArrayDepth[#] == 3 &)] :> Min[q[[All, All, 3]]], Infinity]",
    "Cases[Plot3D[y, {x, 0, 1}, {y, 0, 1}, Filling -> Bottom, FillingStyle -> Red], {EdgeForm[], c_RGBColor, Polygon[_]} :> c, Infinity]",
    "PlotRange /. Options[ParametricPlot3D[{u, v, u v}, {u, 0, 1}, {v, 0, 2}]]",
    "PlotRange /. Options[ParametricPlot3D[{u, v, u v}, {u, 0, 1}, {v, 0, 2}, PlotRange -> {0, 1}]]",
    "PlotRangePadding /. Options[ParametricPlot3D[{u, v, u v}, {u, 0, 1}, {v, 0, 1}, PlotPoints -> 3]]",
    "g = VectorPlot3D[{-y, x, z}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, VectorPoints -> 4]; {Max[Abs[Cases[g, Arrowheads[{{s_, _}}, ___] :> s, Infinity] - 0.0525]] < 10^-9, Max[Abs[Cases[g, Tube[_, r_] :> r, Infinity] - 0.0175]] < 10^-9, Count[g, CapForm[\"Butt\"], Infinity]}",
    "g = RevolutionPlot3D[r, {r, 0, 1}] /. Graphics3D[p_, o___] :> Graphics3D[{p, Scale[p, 1/2]}, o]; {Head[g], Head /@ g[[1]]}",
    "Plot[x, {x, 0, 1}, PlotStyle -> {Red, Thickness[0.01]}, PlotPoints -> 3, MaxRecursion -> 0][[1, 1, 1]]",
    "g = SliceContourPlot3D[x, z == 0.5, {x, 0, 1}, {y, 0, 1}, {z, 0, 1}, Contours -> {0.25, 0.5, 0.75}, ColorFunction -> Hue, PlotPoints -> 3, PlotLegends -> Automatic]; g[[2]]",
    "SliceDensityPlot3D[10 x, z == 0.5, {x, 0, 1}, {y, 0, 1}, {z, 0, 1}, ColorFunction -> Hue, PlotPoints -> 3, PlotLegends -> Automatic][[2]]",
    "g = ContourPlot3D[z == 0, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, Mesh -> None, BoundaryStyle -> Directive[Red, Thick]]; ls = Cases[g, {___, Directive[Red, Thick], Line[l_]} :> l, Infinity]; e = Flatten[ls, 2]; {Length[ls], Length[e] > 0, AllTrue[e, Abs[#[[1]]] == 1 || Abs[#[[2]]] == 1 &], AllTrue[e, #[[3]] == 0 &]}",
    "g = ContourPlot3D[z == 0, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, Mesh -> None, BoundaryStyle -> Blue, RegionFunction -> Function[{x, y, z}, x^2 + y^2 < 1/4]]; e = Flatten[Cases[g, {___, Blue, Line[l_]} :> l, Infinity], 2]; {Length[e] > 0, AllTrue[e, Abs[Norm[Most[#]] - 1/2] < 10^-4 &]}",
    "Count[ContourPlot3D[z == 0, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, Mesh -> None], _Line, Infinity]",
    // Past astro-float's 32-bit binary exponent (~10^646456993): Woxi
    // overflows where wolframscript still returns a bignum (cataloged under
    // "Software arithmetic past the machine range").
    "Exp[2.*^9]",
    "Exp[1.*^9]*Exp[1.*^9]",
    "Exp[1.*^9]^2",
    "Exp[1.*^9]^-2",
    // The zero's accuracy differs from wolframscript's by one ulp of its own
    // Log10 rounding (-49980.47712125472 vs …473).
    "x = 1.5`20*^50000; {x > 10^50000, x < 10^50001, Sqrt[x], 1/x, x - x, Precision[x], x === 1.5`20*^50000}",
    // Same roots, but wolframscript tags them as ``15.95… bignums.
    "Solve[(x^2 - 1.)/(x - 1) == 3, x]",
    "Solve[(x^2 - 1.)/(x - 1) == 2 x^2, x]",
    // Simplify[(1 - Cos[9])/9]: a leaf-count tie WL breaks toward 2 Sin[9/2]^2/9.
    "InverseLaplaceTransform[Exp[-2 s]/(s (s^2 + a^2)), s, t] /. {a -> 3, t -> 5} // Simplify",
    // ToString[FullForm[…], InputForm] brackets the Xor; the compared
    // top-level output agrees (`FullForm[a || Xor[b, c]]`), so this is the
    // harness's InputForm wrapper, not a divergence.
    "FullForm[a || Xor[b, c]]",
    // wolframscript overflows a machine-integer year (from ~1e15) and prints
    // its own artifact; recorded in conformance_gaps.md.
    "DateString[{200000000000000000007, 4, 15}, \"ISODate\"]",
    // Without a front end wolframscript's Beep[] is FrontEndObject::notavail
    // + $Failed; Woxi beeps and returns Null like a notebook kernel.
    "Beep[] === Null",
    "x = Beep[]; x === Null",
    // AnnotationRules come out in WL's internal hash order.
    "ToString[Options[SetProperty[{Graph[Tooltip[#, #] & /@ {1, 2}, {1 -> 2}], 2}, VertexStyle -> Red]], InputForm]",
    // A held literal Rational[n, d] call is indistinguishable from the number
    // in Woxi's representation (conformance_gaps.md).
    "Hold[Rational[1, 2]]",
    "Hold[Rational[-3, 4]]",
    // Unit-test conformance batch (2026-12-03) in conformance_gaps.md:
    // wolframscript writes two of the logarithms in the shifted variable
    // 1 + x, `Log[1 + 2*(1 + x)]` and `Log[2 - 2*(1 + x) + (1 + x)^2]`.
    "Integrate[1/((x + 1)*(x + 2)*(2*x + 3)*(x^2 + 1)), x]",
    // wolframscript steps over the short `If` pulse (x[151] is 0.8738...).
    "s = NDSolve[{x'[t] == If[300 < 2 t < 302, 1, 0] - y[t], y'[t] == x[t] - y[t], x[0] == 0, y[0] == 0}, {x, y}, {t, 0, 1000}]; x[151] > 0.5 /. s[[1]]",
    // The grid nodes Woxi keeps on both sides of a discontinuity.
    'g = Flatten[x["Grid"] /. s[[1]]]; {Count[g, 50.], Count[g, 51.]}',
    // Woxi's refinement of the sampling cells along the rim of the real
    // domain; wolframscript's mesh is built differently.
    "g = Plot3D[Sqrt[1 - x^2 - y^2], {x, -2, 2}, {y, -2, 2}, Mesh -> None]; {p, polys} = First[Cases[g, GraphicsComplex[pts_, prims_, ___] :> {pts, Cases[prims, Polygon[i_] :> i, Infinity]}, Infinity]]; polys = Join @@ (If[VectorQ[#, IntegerQ], {#}, #] & /@ polys); xy[i_] := Most[p[[i]]]; rim = Select[polys, AnyTrue[#, Norm[xy[#]] > 0.999 &] &]; side[q_] := Max[Norm /@ (xy /@ q - xy /@ RotateLeft[q])]; {Length[rim] > 500, Max[side /@ rim] < 0.08}",
    // Unit-test conformance batch (2026-12-04), each in
    // conformance_gaps.md. The guard digits of a sum of SetAccuracy'd
    // machine numbers (Woxi adds 20-digit decimal strings, WL the binary
    // values: ...2664 against ...2665 past the 4 accurate digits).
    "Simplify[SetAccuracy[1.5 (1 - t)^2 - 3.2 (1 - t) t + 1.6 t^2, 4]]",
    // FullSimplify settles on a different equally small trig form.
    "Expand[FullSimplify[7 (2 Pi/7 - 2 Cos[Pi/7] Sin[Pi/7] + 2 Cos[3 Pi/14] Sin[3 Pi/14])]]",
    // ArcCoth-based value of an integral across the branch step (equal to
    // wolframscript's 2*ArcTanh[Sin[1]]).
    "Integrate[Sec[x], {x, -1, 1}]",
    // The InterpolatingFunction prints WL's internal spline state.
    "{f'[0.5] == f'[3.5] == f'[-5.5], f}",
    // Wolfram's glycine record has its own atom order and depiction
    // ({C, C, N, O, O, …}); Woxi's is PubChem's ({O, O, N, C, C, …}).
    "ChemicalData[\"Glycine\", \"VertexTypes\"]",
    // KnotData's "BraidImage" and "KnotDiagram" pictures are not bundled.
    "Head[KnotData[{6, 2}, \"BraidImage\"]]",
    "Head[KnotData[{4, 1}, \"KnotDiagram\"]]",
    // ToBoxes of Text: WL's InterpretationBox[Cell[BoxData[…], "InlineText"]].
    "ToBoxes[DisplayForm[Text[GridBox[{{Text[\"a\"]}}]]]]",
    // FindFit's Levenberg-Marquardt steps: same fit, different path.
    "data = Table[{t, 600./(1 + 59 Exp[-0.5 t])}, {t, 0, 18}]; model = m/(1 + (m/10 - 1) Exp[-r m t]); Table[With[{s = Reap[FindFit[data, model, {{m, s0[[1]]}, {r, s0[[2]]}}, t, StepMonitor :> Sow[{m, r}]]][[2, 1]]}, {Length[s], Round[{1, 10^7} # & /@ Take[s, 3]], Round[{1, 10^6} Last[s]]}], {s0, {{400, 0.0005}, {900, 0.002}}}]",
    // Plot internals (2026-12-04 batch, see the Plot internals note above):
    // GraphPlot3D's default sphere size and label primitives and its layout
    // orientation, ParametricPlot sampling, BubbleChart/BarChart3D/
    // VectorPlot/RegionPlot3D primitive layout, Plot mesh points and
    // VertexColors in a GraphicsComplex, DiscretePlot3D's option list,
    // ArrayPlot's SparseArray raster.
    "g = GraphPlot3D[{1 -> 2, 2 -> 3}, VertexShapeFunction -> (v[#2, #3] &)]; Cases[g, v[n_, {d_, d_, d_}] :> {n, Round[d, 0.001]}, Infinity]",
    "g = GraphPlot3D[{1 -> 2, 2 -> 3}, VertexLabels -> Automatic, VertexShapeFunction -> None, EdgeShapeFunction -> None]; {Cases[g, Text[Style[l_, _], _, _] :> l, Infinity], Length[Cases[g, _Sphere | _Tube, Infinity]], Options[g, VertexLabels]}",
    "p = Cases[GraphPlot3D[Table[i -> i + 1, {i, 9}], VertexRenderingFunction -> (f[#1] &)], f[q_] :> q, Infinity]; s = Max[#] - Min[#] & /@ Transpose[p]; {s[[1]] > s[[2]] >= s[[3]], p[[1, 1]] < 0 < p[[-1, 1]]}",
    "l = First[Cases[ParametricPlot[{Sin[7 t], Cos[3 t]}, {t, 0, 100}], Line[l_] :> l, Infinity]]; d = Differences[l]; {Length[l] > 4000, Max[MapThread[VectorAngle, {Most[d], Rest[d]}]] < 0.27}",
    "Cases[BubbleChart[{Callout[Style[{1, 5, 3}, Green], \"a\"], Tooltip[{4, 6, 9}, 0.5], Labeled[{2, 4, 1}, \"c\"]}], {Directive[_, c_], Disk[p_, _]} :> {p, c === Green}, Infinity]",
    "Cases[BubbleChart[{Callout[Style[{1, 5, 3}, Green], \"a\"], Tooltip[{4, 6, 9}, 0.5], Labeled[{2, 4, 1}, \"c\"]}], Text[l_, p_] :> {l, p}, Infinity]",
    "g = BarChart3D[{{1, 2, 3}, {4, 5, 6}}, ChartLayout -> \"Grid\"]; Cases[g, GraphicsComplex[p_, ___] :> {Mean[MinMax[p[[All, 1]]]], Mean[MinMax[p[[All, 2]]]], Max[p[[All, 3]]]}, Infinity]",
    "g = BarChart3D[{{1, 2}, {3, 4}, {5, 6}}, ChartLayout -> \"Grid\"]; {Cases[g, {EdgeForm[_], c_RGBColor, Style[_GraphicsComplex, ___]} :> c, Infinity], (Ticks /. Options[g])[[;; 2]]}",
    "Length[Cases[VectorPlot[{1, 1}, {x, 0, 2}, {y, 0, 2}, VectorPoints -> {{1, 1}, {5, 5}}][[1]], _Arrow, Infinity]]",
    "Round[10^4 Cases[VectorPlot[{0, 1}, {x, 0, 1}, {y, 0, 2}, VectorPoints -> {{0.5, 1}}, VectorScale -> 0.1][[1]], Arrow[{p_, q_}] :> q - p, Infinity]]",
    "Union[Cases[VectorPlot[{1, 1}, {x, 0, 1}, {y, 0, 1}, VectorPoints -> 2, VectorStyle -> {Thickness[0.01]}][[1]], Directive[t_Thickness, ___] :> t, Infinity]]",
    "Reap[Plot[x, {x, 0, 1}, Mesh -> {{0.5}}] /. p_Point :> (Sow[p]; p)][[2]]",
    "Reap[LogPlot[x, {x, 1, 10}, Mesh -> {{5}}] /. Point[q_] :> (Sow[Round[q, 0.001]]; Point[q])][[2]]",
    "Union[Cases[First[Plot[t^2, {t, 0, 1}, ColorFunction -> (RGBColor[0, 0.5, 0] &)]], Line[_, VertexColors -> c_] :> Union[c], Infinity]]",
    // The reference kernel multiplies 2^63 factors one by one and dies of
    // memory; Woxi stops at the factor that is zero.
    "FactorialPower[5, 2^63]",
    "FactorialPower[5/2, 2^63, 1/2]",
    "FactorialPower[-3, -2^63]",
    // Plot and graphics internals (2026-12-25 batch, "Plot and graphics
    // internals" in conformance_gaps.md): which primitives, sample points,
    // directives and options the plot functions put in their Graphics.
    "z = Flatten[Cases[Plot3D[x^2, {x, -2, 2}, {y, 0, 1}, Mesh -> None, PlotRange -> {0, 1}], {_AbsoluteThickness, _, Line[l_]} :> l, Infinity], 2][[All, 3]]; {Length[z] > 0, Min[z] >= 0, Max[z] <= 1}",
    "Length[First[Cases[Normal@RegionPlot[x^2 + y^2 < 1, {x, -2, 2}, {y, -2, 2}, PlotPoints -> 25], Polygon[p_] :> p, Infinity]]] > 30",
    "g = VectorPlot3D[{-y, x, z}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, VectorPoints -> 2, VectorStyle -> Red]; {Length[Cases[g, Arrow[_Tube], Infinity]], Union[Cases[g, {c_, Arrow[_]} :> c, Infinity]]}",
    "g = GraphPlot3D[{{a -> b, \"x\"}, {c -> b, \"y\"}}, EdgeRenderingFunction -> (e[#2, #3] &)]; {Sort[Cases[g, _e, Infinity]], Length[Cases[g, _Text, Infinity]]}",
    "Cases[ContourPlot[x, {x, 0, 1}, {y, 0, 1}, Contours -> {0.25, 0.5, 0.75}, ContourShading -> None, ContourStyle -> {Red, Blue}][[1]], {c_RGBColor, l__Line} :> {c, Length[{l}]}, Infinity]",
    "r = RegionPlot[x^2 + y^2 < 1, {x, -1, 1}, {y, -1, 1}]; {Head[r[[1]]], MatrixQ[r[[1, 1]]], Max[Abs[Flatten[r[[1, 1]]]]] <= 1, Cases[r[[1, 2]], Polygon[i_] :> VectorQ[i, IntegerQ], Infinity]}",
    "e = Cases[Plot3D[x + y, {x, 0, 1}, {y, 0, 1}, Mesh -> None], {AbsoluteThickness[t_], s_, Line[l_]} :> {t, s, l}, Infinity]; {Length[e], e[[1, 1]], e[[1, 2]], AllTrue[Flatten[e[[1, 3]], 1], MemberQ[{0., 1.}, #[[1]]] || MemberQ[{0., 1.}, #[[2]]] &]}",
    "Cases[Plot3D[x y, {x, 0, 1}, {y, 0, 1}, Mesh -> False, BoundaryStyle -> {Red, Dashed}], {_AbsoluteThickness, s_, _Line} :> s, Infinity]",
    "p = Plot3D[1000 x, {x, -1, 1}, {y, -1, 1}, PlotRange -> {-1, 1}, ColorFunction -> \"BlueGreenYellow\"]; vc = Cases[p, Polygon[_, VertexColors -> c_] :> c[[All, 1]], Infinity]; {Length[vc] > 0, Max[Max /@ vc - Min /@ vc] > 0.5}",
    "Length[Cases[Plot3D[x y, {x, 0, 1}, {y, 0, 1}, Mesh -> {{0.5}, None}], _Line, Infinity]]",
    "g = RegionPlot3D[x^2 + y^3 - z^2 > 0, {x, -2, 2}, {y, -2, 2}, {z, -2, 2}]; segs = Flatten[Cases[g, Line[l_] :> If[Depth[l] == 4, l, {l}], Infinity], 1]; {Length[segs] > 1000, Length[segs] == Length[DeleteDuplicates[Sort /@ segs]]}",
    "pts = First[First[RegionPlot3D[Nand[x^2 + y^2 < 1, z < 2], {x, -3/2, 3/2}, {y, -3/2, 3/2}, {z, 0, 1}]]]; wall = Select[pts, Abs[#[[1]]] < 1.4 && Abs[#[[2]]] < 1.4 && 0.05 < #[[3]] < 0.95 &]; {Length[wall] > 100, Max[Abs[Norm[Most[#]] - 1] & /@ wall] < 0.02}",
    "g = RegionPlot3D[a b >= c^2, {a, 0, 1}, {b, 0, 1}, {c, -1, 1}, MeshFunctions -> {#3 &}, Mesh -> 3]; {Count[g, _Line, Infinity], Union[Round[Flatten[Cases[g, Line[l_] :> l[[All, All, 3]], Infinity]], 0.001]]}",
    "g = RegionPlot3D[x^2 + y^2 + z^2 <= 1, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, MeshFunctions -> {#1 + #2 &}, Mesh -> {{0}}]; pts = Flatten[Cases[g, Line[l_] :> l, Infinity], 2]; {Length[pts] > 100, Max[Abs[#[[1]] + #[[2]]] & /@ pts] < 10^-9}",
    "Length[ParametricPlot3D[{Cos[u] Sin[v], Sin[u] Sin[v], Cos[v]}, {u, 0, 2 Pi}, {v, 0, Pi}, PlotPoints -> 10, MaxRecursion -> 0, Mesh -> None][[1, 1]]]",
    "SphericalPlot3D[1, 5, 6]",
    "ListPointPlot3D[{}]",
    "ListPointPlot3D[{{1, 2, x}}]",
    "ListLinePlot3D[{}]",
    "ListLinePlot3D[{{}}]",
    "Options[Plot3D[x y, {x, 0, Pi}, {y, 2, 0}, PlotRange -> {0, 1}], PlotRange]",
    "p = ParametricPlot[{a t, t^2} /. {{a -> 1}, {a -> 2}}, {t, 0, 1}, PlotStyle -> {Red, Thickness[0.02]}]; Union[Cases[p, _Directive, Infinity]]",
    "p = ParametricPlot[{a t, t^2} /. {{a -> 1}, {a -> 2}}, {t, 0, 1}]; Length[Union[Cases[p, _Directive, Infinity]]]",
    "p = ParametricPlot[{{t, t^2}, {2 t, t^2}}, {t, 0, 1}]; Length[Union[Cases[p, _Directive, Infinity]]]",
    "Cases[First[Plot[Cos[x], {x, 0, 5}, Filling -> {1 -> {0, {Red, Blue}}}]], {s_Opacity, p__Polygon} :> {s, Length[{p}]}, Infinity]",
    "Round[Exp[AxesOrigin /. Options[Show[ListLogLogPlot[Range[100]^2, PlotRange -> {0.01, 10^4}], Graphics[Point[{1, 1}]]]]], 0.001]",
    "Round[Exp[Last[AxesOrigin /. Options[Show[ListLogPlot[{0.5, 2, 30}], Graphics[Point[{1, 1}]]]]]], 0.001]",
    "{AbsoluteOptions[ParametricPlot[{3 Cos[t], 3 Sin[t]}, {t, 0, 2 Pi}, PlotRange -> {-1, 1}], PlotRange], AbsoluteOptions[PolarPlot[3, {t, 0, 2 Pi}, PlotRange -> {-1, 2}], PlotRange]}",
    "Round[Cases[Normal@RegionPlot[y > x/2 + 1 && y < 3 x/2 - 1, {x, -5, 5}, {y, -5, 5}][[1]], Polygon[p_] :> p, Infinity], 1/1000]",
    "Cases[Normal@RegionPlot[x < 0, {x, -2, 2}, {y, -2, 2}][[1]], Polygon[p_] :> p, Infinity]",
    "Round[Cases[Normal@RegionPlot[y > 0 && y < x && x + 2 y < 1, {x, -2, 2}, {y, -2, 2}, PlotPoints -> 25], Polygon[p_] :> p, Infinity], 1/1000]",
    "Round[Cases[Normal@RegionPlot[y > 0 && (y < x && x + 2 y < 1 || y < -x && 2 y - x < 1), {x, -2, 2}, {y, -2, 2}, PlotPoints -> 25], Polygon[p_] :> Sort[p], Infinity], 1/1000]",
    "f[a_] := x - a; g[a_] := y + a; {Length[Cases[VectorPlot3D[{f[1], g[1], 0}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, VectorPoints -> 2], _Arrow, Infinity]], Length[Cases[VectorPlot3D[{x - 1, y + 1, 0}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, VectorPoints -> 2], _Arrow, Infinity]]}",
    "Union[Cases[VectorPlot3D[{1, 0, 0}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, VectorPoints -> 3, ColorFunction -> Function[Blue]], _RGBColor, Infinity]]",
    "Union[Cases[VectorPlot3D[{1, y, 0}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, VectorPoints -> 2, ColorFunction -> (Hue[#5] &)], _Hue, Infinity]]",
    "Union[Cases[VectorPlot3D[{1, 0, 0}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, VectorPoints -> 2, VectorScale -> 0.2, ColorFunction -> Function[Blue]], _RGBColor, Infinity]]",
    "Union[Cases[VectorPlot3D[{1, y, 0}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, VectorPoints -> 2, VectorColorFunction -> (Hue[#5] &)], _Hue, Infinity]]",
    "Union[Cases[VectorPlot3D[{1, y, 0}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, VectorPoints -> 2, VectorColorFunction -> (Hue[#1] &)], _Hue, Infinity]]",
    "Union[Cases[VectorPlot3D[{1, y, 0}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, VectorPoints -> 2, VectorColorFunction -> (Hue[#5] &), VectorColorFunctionScaling -> False], _Hue, Infinity]]",
    "Union[Cases[VectorPlot3D[{1, y, 0}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, VectorPoints -> 2, VectorColorFunctionScaling -> False, VectorColorFunction -> (Directive[Opacity[Abs[#5] + 0.25], Blue] &)], _Opacity, Infinity]]",
    "ToString[InputForm[VectorPlot3D[{1, 0, 0}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, VectorPoints -> {{0, 0, 0}, {0.5, 0.5, 0.5}}, VectorScale -> 0.5][[1]]]]",
    "Cases[VectorPlot3D[{1, 0, 0}, {x, -2, 2}, {y, -1, 1}, {z, -1, 1}, VectorPoints -> {{0, 0, 0}}, VectorScale -> {0.25, Automatic}], _Tube, Infinity]",
    "ToString[InputForm[VectorPlot3D[{1, 0, 0}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, VectorPoints -> {{0, 0, 0}}, VectorScale -> 0.3, VectorStyle -> {Orange, Thickness[0.01], Arrowheads[0.05]}][[1, 3]]]]",
    "Head[RegionPlot[x^2 + y^2 < 1, {x, -2, 2}, {y, -2, 2}][[1]]]",
    "pts = First[RevolutionPlot3D[t^2 Cos[th]^2, {t, 0, 2}, {th, 0, 3 Pi/2}]][[1]]; {Round[Max[Norm /@ pts[[All, 1 ;; 2]]], 0.01], Round[Min[pts[[All, 3]]], 0.01], Round[Max[pts[[All, 3]]], 0.01]}",
    "p = ParametricPlot3D[{Cos[t] Sin[q], Sin[t] Sin[q], -Cos[q]}, {t, 0, 2 Pi}, {q, 0, Pi}, Mesh -> None, ColorFunction -> (RGBColor[#4/7, #5/4, 0.3] &), ColorFunctionScaling -> False, PlotPoints -> 4, MaxRecursion -> 0]; Take[p[[1, 2]], {3, 4}]",
    "p = ParametricPlot3D[{3 Cos[t], 3 Sin[t], u}, {t, 0, 2 Pi}, {u, 5, 9}, ColorFunction -> (RGBColor[#4, #5, #3] &), PlotPoints -> 3, MaxRecursion -> 0, Mesh -> None]; Cases[p[[1, 2]], RGBColor[r_, g_, b_] /; 0 <= r <= 1 && 0 <= g <= 1 && 0 <= b <= 1, Infinity] // Length",
    "Needs[\"BarCharts`\"]; ToString[BarCharts`BarChart[{3, 5}], InputForm]",
    "Needs[\"BarCharts`\"]; ToString[BarCharts`BarChart[{1, 2, 4}, BarCharts`BarLabels -> {a, b, c}, BarSpacing -> 0.5, Axes -> {Automatic, None}], InputForm]",
    "Needs[\"BarCharts`\"]; Cases[Options[BarCharts`GeneralizedBarChart[{{0, 3, 1}}, AspectRatio -> 2]], HoldPattern[AspectRatio -> _]]",
    "Length[Cases[DiscretePlot[{n, 2 n}, {n, 1, 4}, ExtentSize -> Full, PlotMarkers -> Style[\"\\[FilledDiamond]\", FontSize -> 10]], _Polygon, Infinity]]",
    "Max[Abs[#[[1]]] & /@ Last[Cases[SphericalPlot3D[1, {u, 0, 1}, {v, 0, 2 Pi}, Mesh -> {0, {3 Pi/2}}], Line[p_] :> p, Infinity]]] < 10^-9",
    "g[t_?NumericQ] := {{Cos[t], Sin[t], 0}, {Cos[t], Sin[t], 1}}; p = ParametricPlot3D[g[t], {t, 0, 1}]; Length[Union[Cases[p, _Directive, Infinity]]]",
    "p = ParametricPlot3D[{a u, u^2, u} /. {{a -> 1}, {a -> 2}}, {u, 0, 1}, PlotStyle -> {Red, Thickness[0.02]}]; Count[Cases[p, Directive[s___] :> Flatten[{s}], Infinity], {RGBColor[1, 0, 0], Thickness[0.02]}]",
    "p = ParametricPlot3D[{a u, u^2, u} /. {{a -> 1}, {a -> 2}}, {u, 0, 1}]; Length[Union[Cases[p, _Directive, Infinity]]]",
    "p = ParametricPlot3D[{(1 - v) Cos[t], (1 - v) Sin[t], v}, {t, 0, 2 Pi}, {v, 0, 1}, Mesh -> {0, 0}, PlotPoints -> 10]; Length /@ Cases[p, Line[l_] :> l, Infinity]",
    "p = ParametricPlot3D[{Cos[t], Sin[t], v}, {t, 0, Pi}, {v, 0, 1}, Mesh -> {0, 0}, PlotPoints -> 5]; Length /@ Cases[p, Line[l_] :> l, Infinity]",
    "p = ListPointPlot3D[{{1, 2, 5}}, Filling -> 1, PlotStyle -> Red]; {Cases[p, {o_Opacity, ___, Red, _Line} :> o, Infinity], FreeQ[Options[p], Filling]}",
    "g = VectorPlot3D[{-y, x, 1}, {x, -1, 1}, {y, -1, 1}, {z, -1, 1}, VectorPoints -> 3, VectorStyle -> {Darker[Green], Arrowheads[Medium]}]; {Length[Cases[g, Arrow[_Tube], Infinity]], Union[Cases[g, {c_, Arrowheads[Medium], Arrow[_Tube]} :> c, Infinity]]}",
    "g = ListDensityPlot3D[Table[i + 2 j + 3 k, {k, 2}, {j, 3}, {i, 4}]]; {Head[g], Dimensions[g[[1, 1, 1]]], g[[1, 1, 2]], PlotRange /. Options[g]}",
    "g = ListDensityPlot3D[Table[x y z, {z, 3}, {y, 3}, {x, 3}], DataRange -> {{-1, 1}, {0, 2}, {-2, 2}}, Axes -> False]; {g[[1, 1, 2]], Axes /. Options[g]}",
    "g = ListDensityPlot3D[Table[x, {z, 2}, {y, 2}, {x, 3}], RegionFunction -> Function[{x, y, z, f}, f < 3]]; Union[Flatten[g[[1, 1, 1]][[All, All, 3]]]]",
    "g = ListSliceContourPlot3D[Table[x + y + z, {z, 3}, {y, 3}, {x, 3}], \"ZStackedPlanes\", DataRange -> {{0, 1}, {0, 1}, {0, 1}}, Contours -> 3]; {Head[g], Length[g[[1, 1, 2]]] - 1, PlotRange /. Options[g]}",
    "count[g_] := Length[Cases[g, Polygon[__], Infinity]]; d = Table[x, {z, 5}, {y, 5}, {x, 5}]; {count[ListSliceDensityPlot3D[d, \"ZStackedPlanes\"]], count[ListSliceDensityPlot3D[d, \"ZStackedPlanes\", RegionFunction -> Function[{x, y, z}, x <= 3]]]}",
    "g = GraphPlot3D[{{1 -> 2, \"x\"}, {2 -> 3, \"y\"}, {3 -> 1, \"z\"}}]; {Head[g], Length[Cases[g, _Tube, Infinity]], Length[Cases[g, _Sphere, Infinity]], Sort[Cases[g, Text[Style[l_, 10], {_, _, _}] :> l, Infinity]]}",
    "g = GraphPlot3D[{{a -> b, 7}}]; pts = g[[1, 1]]; Cases[g, Text[_, p_] :> Chop[p - Mean[pts]], Infinity]",
    "Length /@ Cases[GraphPlot[{1 -> 2, 2 -> 1}, MultiedgeStyle -> False, VertexShapeFunction -> (Disk[#, .1] &)], Line[p_] :> p, Infinity]",
    // TraditionalForm: Wolfram wraps these in a TemplateBox; Woxi writes out
    // what the template displays.
    "ToBoxes[TraditionalForm[PrimePi[x]]]",
    "ToString[HoldForm[TraditionalForm[Limit[(x - 1)/(x^2 - 1), x -> 1]]]]",
    "ToBoxes[TraditionalForm[LogIntegral[n] - PrimePi[n]]]",
    "ToBoxes[TraditionalForm[UnitStep[x, y]]]",
    "ToBoxes[TraditionalForm[t UnitStep[t]]]",
    "ToString[ToBoxes[TraditionalForm[StirlingS2[n, k]]], InputForm]",
    "ToString[ToBoxes[TraditionalForm[StirlingS1[n, k]]], InputForm]",
    "ToString[ToString[FresnelS[x], TraditionalForm], InputForm]",
    "ToString[ToString[FresnelC[x], TraditionalForm], InputForm]",
    // Speak returns Null only where a speech engine can play; the reference
    // kernel runs without one.
    "Speak[\"hello\"] === Null",
    "Speak[7] === Null",
    "Speak[x^2 + 1] === Null",
    "Speak[\"hi\", SpeechSynthesisOptions -> {}] === Null",
    "Column[{a, Speak[2], b}] === Column[{a, Null, b}]",
    // Time limits: these assert that Woxi gives up within the limit. The faster
    // reference kernel finishes the computation instead.
    "Table[TimeConstrained[Factor[e], 0.002, \"to\"], {3}]",
    "Table[TimeConstrained[Simplify[e], 0.01, \"to\"], {5}]",
    // Order of strings and patterns among the terms of a sum.
    "Together[Plus[2, Pi, \"a\", Hold[\"a\"], ((\"#\"^(-2))^n)^(E^__), __, (9*b)/\"a\"^2, -\"x\", Hold[\"q\"]]]",
    "Simplify[Plus[2, Pi, \"a\", Hold[\"a\"], ((\"#\"^(-2))^n)^(E^__), __, (9*b)/\"a\"^2, -\"x\"]]",
    // Numerical methods that stop elsewhere or fail in Wolfram: FindArgMin on
    // a saddle, NSum of an oscillating series, regularized ListDeconvolve,
    // the sensitivity of MathieuC, NSolve with an exponent past 10^20.
    "f = 16 E^(-x^2 - y^2 - z^2) (x^2 (1 - 2 y^2)^2 + y^2 (1 - 2 z^2)^2 + 2 x y (-1 + 2 y^2) (-1 + 2 z^2) Cos[0.4]); p = FindArgMin[Chop[f], {{x, 1}, {y, 1}, {z, 1}}, Method -> \"Newton\", MaxIterations -> 50, AccuracyGoal -> 2, PrecisionGoal -> 2]; {Norm[p] < 1.5, Round[Abs[Rest[p]], 0.01]}",
    "Abs[NSum[Sin[0.3 n]/n, {n, 1, Infinity}] - (Pi - 0.3)/2] < 10^-12",
    "x0 = {0, 0, 1, 3, 1, 0, 0, 2, 0, 0}; b = ListConvolve[{1, 2, 1}/4, x0, 2]; Norm[ListDeconvolve[{1, 2, 1}/4, b, Method -> {\"TotalVariation\", \"Regularization\" -> 0.001}, MaxIterations -> 20] - x0] < Norm[b - x0]",
    "Round[ListDeconvolve[{1, 2, 1}/4, ListConvolve[{1, 2, 1}/4, {0, 0, 1, 3, 1, 0, 0, 2, 0, 0}, 2], Method -> {\"TotalVariation\", \"Regularization\" -> 0}, MaxIterations -> 1], 10.^-6]",
    "With[{a1 = MathieuCharacteristicA[1, 0.5]}, Abs[MathieuC[a1, 0.5, 0.3] - MathieuC[a1 + 10^-8, 0.5, 0.3]] < 10^-3]",
    "NSolve[x^2 x^10^20 == 2, x, Reals]",
    // ParametricNDSolve: the reference kernel answers with argument messages.
    "count = 0; g[a_?NumericQ] := (count++; a); pf = ParametricNDSolve[{y'[t] == -g[a] y[t], y[0] == 1, z'[t] == y[t], z[0] == 0}, {y, z}, {t, 0, 1}, {a}]; {py, pz} = {y, z} /. pf; v1 = py[2.][0.5]; c1 = count; v2 = pz[2.][0.5]; v3 = py[2.][1.]; c2 = count; v4 = pz[3.][0.5]; c3 = count; v5 = py[3.][0.5]; c4 = count; {c1 > 0, c2 == c1, c3 > c2, c4 == c3, Round[10000 {v1, v2, v3}], Round[10000 {v5, v4}]}",
    // Forms and values recorded under "Remaining differences of the 2026-12-25
    // conformance run" in conformance_gaps.md.
    "g = ToExpression[GraphicsBox[RasterBox[NumericArray[{{{1, 2, 3}, {4, 5, 6}}}, \"UnsignedInteger8\"], {{0, 1}, {2, 0}}, {0, 255}, ColorFunction -> RGBColor], BaseStyle -> \"ImageGraphics\"]]; {Head[g], Head[g[[1, 1]]], Normal[g[[1, 1]]], g[[1, 2]], ToString[g[[2]], InputForm], Head[ToExpression[GraphicsBox[TagBox[RasterBox[NumericArray[{{{1, 2, 3}}}, \"UnsignedInteger8\"], {{0, 1}, {1, 0}}, {0, 255}], BoxForm`ImageTag[\"Byte\", ColorSpace -> \"RGB\"]]]]]}",
    "Series[q ExpIntegralEi[x], {x, Infinity, 2}]",
    "cnt = 0; p[a_List] := (cnt++; Total[a]); s = Compile[{{v, _Integer, 1}, {k, _Integer}}, If[k == 0, 0, p[v] + s[v, k - 1]]]; {s[Range[100], 5], cnt}",
    "MeshPrimitives[BoundaryDiscretizeRegion[Polygon[{{{0,0},{1,0},{1,1},{0,1}}, {{3,0},{4,0},{4,1},{3,1}}}]], 2]",
    "Length[MeshCoordinates[BoundaryDiscretizeRegion[Polygon[Flatten[Table[{{i,j},{i+1,j},{i+1,j+1},{i,j+1}}, {i,0,9}, {j,0,9}], 1]]]]]",
    "Manipulate[g[t], {{t, 2}, 0, 5}, Initialization :> (g[t_] := t^2)]; g[x]",
    "MathieuS[1.5, 0.5, I 0.]",
    "Cases[First[Plot[t, {t, 0, 2}, PlotPoints -> 3, MaxRecursion -> 0, ColorFunction -> (GrayLevel[#] &)]], Line[p_, VertexColors -> c_] :> Length[p] == Length[c], Infinity]",
    "DiscretePlot3D[x + y, {x, 0, 3}, {y, 0, 3}]",
    "Count[Plot3D[x y, {x, 0, 1}, {y, 0, 1}, Mesh -> {2, 3}, PlotPoints -> 5, MeshStyle -> {Red, Green}], {___, c_ /; c === Red || c === Green, Line[_]}, Infinity]",
    "g = First[ArrayPlot[{{0, 1}, {1, 0}}, ColorRules -> {0 -> White, 1 -> Black}]]; h = g; h[[1, 1, 1]] = {1, 0, 0}; {g[[1, 1, 1]], h[[1, 1, 1]]}",
    "r = RegionPlot3D[x + z < 1, {x, 0, 1}, {y, 0, 1}, {z, 0, 1}, Mesh -> None][[1]]; pts = r[[1]]; ns = VertexNormals /. Rest[Rest[List @@ r]]; front = Flatten[Position[pts[[All, 2]], 0.]]; {Length[front] > 0, Union[Round[Abs[ns[[front]]], 0.01]] === {{0., 0., 1.}, {0., 1., 0.}, {0.71, 0., 0.71}, {1., 0., 0.}}}",
    "pts = RegionPlot3D[x^2 y^2 z < 0.6, {x, 0, 1}, {y, -1, 0}, {z, 0, 1}, Mesh -> None][[1, 1]]; Length[pts] > Length[Union[pts]]",
  ]);

  /** Names whose meaning depends on where one input unit ends and the next
   * begins — see the filter below. */
  const CONTEXT_SENSITIVE =
    /\$Context|\$Packages|BeginPackage\[|EndPackage\[|Begin\[|End\[|Needs\[/;

  // Filter out multiline expressions (they break the generated scripts).
  // Also skip Interrupt[] — it sends a kernel interrupt that crashes wolframscript
  // even inside CheckAbort, so it cannot be tested via batch conformance.
  // Also skip bare Goto[tag] without a matching Label — it fatally aborts the
  // wolframscript session (uncatchable, even by CheckAbort/Catch).
  const cases = allCases.filter(
    (c) =>
      !c.expr.includes("\n") &&
      // A follow-up whose setup is itself multiline (a package definition,
      // where the line breaks are what separates the inputs) cannot be
      // joined into the one-liner both sides run. Comparing it without that
      // setup would test a different expression than the unit test does.
      !(c.setup ?? []).some((s) => s.includes("\n")) &&
      // Context constructs take effect for the *next* input unit, so a case
      // whose setup was a separate `interpret()` call means something else
      // once the two are joined with a semicolon into one unit.
      !(
        (c.setup?.length ?? 0) > 0 &&
        CONTEXT_SENSITIVE.test([...(c.setup ?? []), c.expr].join("; "))
      ) &&
      !c.expr.includes("Interrupt[]") &&
      !/[^\x00-\x7F]/.test(c.expr) && // Non-ASCII chars get garbled by wolframscript encoding
      !(c.expr.match(/^Goto\[/) && !c.expr.includes("Label[")) &&
      !IMPL_SPECIFIC_PATTERNS.some((p) => p.test(c.expr)) &&
      !EXACT_EXPR_SKIP.has(c.expr)
  );
  // `WX_MATCH=<regex>` keeps only the cases whose expression (or a setup
  // statement) matches — enough to re-check a handful of fixes against
  // wolframscript without running whole files.
  if (process.env.WX_MATCH) {
    const re = new RegExp(process.env.WX_MATCH);
    const kept = cases.filter(
      (c) => re.test(c.expr) || (c.setup ?? []).some((s) => re.test(s))
    );
    cases.length = 0;
    cases.push(...kept);
  }

  const skipped = allCases.length - cases.length;
  const tested = cases.length;

  // `WX_LIST=1` prints the cases that would be compared — `file:line` and
  // the exact expression a skip-list entry has to name — and stops before
  // running anything.
  if (process.env.WX_LIST) {
    for (const c of cases) {
      console.log(`${c.file.replace(ROOT + "/", "")}:${c.line}\t${JSON.stringify(c.expr)}`);
    }
    return;
  }

  // Step 1: Run each expression through woxi eval with ToString[_, InputForm]
  // Woxi is fast (~20ms per call), so this takes ~10s for 500 tests.
  console.log(`Running ${tested} test cases through woxi eval (${skipped} skipped)...`);
  const woxiResults: { expr: string; key: string; woxiResult: string; idx: number }[] = [];
  for (let i = 0; i < tested; i++) {
    const { expr, setup } = cases[i];
    // For expressions with setup, prepend setup code. Drop setup entries that
    // are in EXACT_EXPR_SKIP: those are skipped precisely because wolframscript
    // hangs or diverges on them, and a skip-listed setup expression would hang
    // the batch even though the case's own expr is fine (they set no state).
    const fullExpr = setup
      ? joinStatements([
          ...setup.filter(
            (s) => !s.includes("\n") && !EXACT_EXPR_SKIP.has(s)
          ),
          expr,
        ])
      : expr;
    const result = runWoxi(fullExpr);
    woxiResults.push({ expr: fullExpr, key: expr, woxiResult: result, idx: i });
  }

  // Filter out rendered-object placeholders: Graphics/Image objects render
  // to SVG/pixels internally so their InputForm is implementation-specific
  // (different sampling points, coordinate transforms, etc.) and will never
  // match between Woxi and wolframscript.
  const RENDERED_PLACEHOLDERS = ["-Graphics-", "-Graphics3D-"];
  const beforeFilter = woxiResults.length;
  const filteredResults = woxiResults.filter(
    (r) => !RENDERED_PLACEHOLDERS.includes(r.woxiResult)
      // PDF output differs between generators — skip byte-level comparison
      && !r.woxiResult.startsWith("%PDF-")
      // Box-formatted output (DisplayForm[RowBox[...]]) uses private-use Unicode
      // code points in wolframscript but plain ASCII in Woxi — the visual output
      // is identical but byte-level comparison fails.
      && !r.woxiResult.startsWith("DisplayForm[")
      // SVG output from ExportString[_, "SVG"] differs structurally between
      // implementations (different renderers, coordinate systems, fonts) so
      // byte-level comparison is meaningless.
      && !r.woxiResult.startsWith("<svg")
      && !r.woxiResult.startsWith('"<svg')
      && !r.woxiResult.startsWith('"<?xml')
  );
  const renderedSkipped = beforeFilter - filteredResults.length;
  if (renderedSkipped > 0) {
    console.log(`Skipped ${renderedSkipped} rendered-object tests (Graphics/Image placeholders).`);
  }
  const woxiResultsFiltered = filteredResults;

  // Step 2: Run wolframscript in batches to avoid server timeout/buffer limits.
  // Each batch runs independently; we accumulate failures across all batches.
  const BATCH_SIZE = 50;

  // A case whose answer is "which symbols exist" cannot share a batch. The
  // whole batch is one CompoundExpression, so wolframscript creates every
  // Global` symbol any case in it mentions at read time — `Protect["Global`a*"]`
  // then finds the `a` and `abc` of its batch-mates on top of its own `aa`
  // and `ab`, where Woxi's fresh process sees only the latter. Clearing
  // cannot undo that (the symbols exist without definitions, and `Remove`
  // would poison the already-parsed rest of the script), so these run alone.
  // The batch preamble's own helpers are context-qualified for the same
  // reason (see buildWolframScript).
  const SYMBOL_TABLE_SENSITIVE = /\bNames\[|\b(Un)?Protect\["[^"]*[`*]/;
  // A case that loads a package ends its batch. The package stays loaded for
  // the rest of the session, which changes what a later case sees: a
  // `Needs["GraphUtilities`"]` read in an *earlier* input unit leaves
  // `GraphUtilities`VertexList[…]` unevaluated (with `VertexList::shdw`),
  // where the same `Needs` in the case's own unit — Woxi's fresh process —
  // evaluates it.
  const LOADS_PACKAGE = /\b(Needs|Get)\[|<</;
  const batches: typeof woxiResultsFiltered[] = [];
  for (const entry of woxiResultsFiltered) {
    const alone = SYMBOL_TABLE_SENSITIVE.test(entry.expr);
    const last = batches[batches.length - 1];
    if (
      alone ||
      last === undefined ||
      last.length >= BATCH_SIZE ||
      SYMBOL_TABLE_SENSITIVE.test(last[0].expr) ||
      LOADS_PACKAGE.test(last[last.length - 1].expr)
    ) {
      batches.push([entry]);
    } else {
      last.push(entry);
    }
  }
  const totalBatches = batches.length;
  console.log(`Running wolframscript in ${totalBatches} batches of up to ${BATCH_SIZE}...`);

  const failures: string[] = [];
  let failCount = 0;

  for (let b = 0; b < totalBatches; b++) {
    const batch = batches[b];

    let outputLines: string[];
    try {
      outputLines = runBatchResilient(
        batch,
        failures,
        `Batch ${b + 1}/${totalBatches} (${rangeLabel(batch)})`
      );
    } catch (err: any) {
      if (!(err instanceof HangingCaseError)) throw err;
      const culprit = err.entry;
      const tc = cases[culprit.idx];
      console.error(
        `\nwolframscript could not evaluate this expression on its own ` +
          `within ${err.timeoutMs / 1000}s — it hangs:`
      );
      console.error(`\nFailing expression (case #${culprit.idx + 1}): ${culprit.expr}`);
      console.error(`Woxi result: ${culprit.woxiResult}`);
      if (tc) console.error(`Source: ${tc.file}:${tc.line}`);
      console.error(
        `\nIf wolframscript genuinely never terminates here, add the expression ` +
          `to EXACT_EXPR_SKIP with a comment explaining why.`
      );
      process.exit(2);
    }

    // Collect failures from this batch. A failure is a `FAIL #…` line
    // immediately followed by its indented `Woxi:`/`Wolfram:` lines. Other
    // indented output belongs to the test cases themselves — TracePrint, for
    // one, prints indented lines while it evaluates — and must not be
    // reported as part of a failure.
    let inFailure = false;
    for (const line of outputLines) {
      if (line.startsWith("FAIL")) {
        failures.push(line);
        failCount++;
        inFailure = true;
      } else if (inFailure && /^ {2}(Woxi|Wolfram): /.test(line)) {
        failures.push(line);
      } else {
        inFailure = false;
      }
    }

    if (totalBatches > 1) {
      process.stdout.write(`  batch ${b + 1}/${totalBatches} done\r`);
    }
  }

  if (totalBatches > 1) {
    process.stdout.write("\n");
  }

  const testedFiltered = woxiResultsFiltered.length;
  const incompleteCount = incompleteCaseCount(failures);
  const passCount = testedFiltered - failCount - incompleteCount;
  const flakyCases = failures.filter((l) => l.startsWith("FLAKY case"));
  const erroredCases = failures.filter((l) => l.startsWith("ERROR case"));

  if (failCount === 0 && incompleteCount === 0) {
    console.log(`All ${testedFiltered} test cases match between Woxi and wolframscript.`);
  } else {
    console.error(`\n${passCount}/${testedFiltered} passed, ${failCount} differ, ${incompleteCount} incomplete:\n`);
    for (const line of failures) {
      const m = line.match(/^(?:FAIL|(?:ERROR|FLAKY) case) #(\d+)/);
      if (m) {
        const idx = parseInt(m[1]) - 1;
        const tc = cases[idx];
        if (tc) {
          console.error(`\n${tc.file}:${tc.line}`);
        }
      }
      console.error(line);
    }
    if (flakyCases.length > 0) {
      console.error(
        `\n${flakyCases.length} case(s) were skipped after repeated wolframscript ` +
          `cold-start flakes; re-run to verify them.`
      );
    }
    if (erroredCases.length > 0) {
      console.error(
        `\n${erroredCases.length} case(s) terminated with kernel evaluation errors; ` +
          `these are not cold-start flakes or passing comparisons.`
      );
    }

    process.exit(1);
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) main();
