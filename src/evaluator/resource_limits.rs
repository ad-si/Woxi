//! Resource limits of `TimeConstrained` and `MemoryConstrained`.
//!
//! Each constrained evaluation pushes a limit onto a thread-local stack.
//! The evaluator polls the limits at a cheap checkpoint ([`check_limits`],
//! called on every `evaluate_expr_to_expr` and by the arithmetic primitives
//! the native CAS loops run on): once a deadline passes or the memory
//! allocated since a budget was set exceeds it, the limit fires and the
//! evaluation unwinds with an abort. The abort stays in flight — every later
//! checkpoint raises it again — until the constrained call that owns the
//! fired limit catches it, so native code that swallows an evaluation error
//! cannot keep a runaway computation alive.
//!
//! Memory is measured by a counting global allocator that keeps the net
//! number of bytes allocated by the current thread; a checkpoint compares
//! the memory in use then with the budget, so short-lived temporaries
//! between two checkpoints do not count, but sustained growth does.

use crate::InterpreterError;
use crate::syntax::Expr;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::{Cell, RefCell};
use web_time::Instant;

/// Everything a checkpoint reads, in one thread-local so that a checkpoint
/// costs a single thread-local lookup.
struct LimitState {
  /// Some limit is active (or an abort of one is in flight).
  active: Cell<bool>,
  /// An abort raised by a fired limit is unwinding (`CheckAbort` propagates
  /// those by default, unlike `Abort[]`).
  abort: Cell<bool>,
  /// The earliest unfired `TimeConstrained` deadline.
  deadline: Cell<Option<Instant>>,
  /// Net bytes allocated by this thread.
  bytes: Cell<i64>,
  /// The lowest unfired `MemoryConstrained` ceiling on `bytes`.
  ceiling: Cell<i64>,
}

thread_local! {
  // Const-initialized and without a destructor, so the allocator can use
  // it without allocating or registering anything itself.
  static STATE: LimitState = const {
    LimitState {
      active: Cell::new(false),
      abort: Cell::new(false),
      deadline: Cell::new(None),
      bytes: Cell::new(0),
      ceiling: Cell::new(i64::MAX),
    }
  };
}

/// Forwards to the system allocator, counting the bytes of each thread.
struct CountingAllocator;

#[inline]
fn note_allocation(delta: i64) {
  let _ = STATE.try_with(|s| s.bytes.set(s.bytes.get().wrapping_add(delta)));
}

#[allow(clippy::cast_possible_wrap)]
unsafe impl GlobalAlloc for CountingAllocator {
  unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
    let ptr = unsafe { System.alloc(layout) };
    if !ptr.is_null() {
      note_allocation(layout.size() as i64);
    }
    ptr
  }

  unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
    let ptr = unsafe { System.alloc_zeroed(layout) };
    if !ptr.is_null() {
      note_allocation(layout.size() as i64);
    }
    ptr
  }

  unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
    unsafe { System.dealloc(ptr, layout) };
    note_allocation(-(layout.size() as i64));
  }

  unsafe fn realloc(
    &self,
    ptr: *mut u8,
    layout: Layout,
    new_size: usize,
  ) -> *mut u8 {
    let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
    if !new_ptr.is_null() {
      note_allocation(new_size as i64 - layout.size() as i64);
    }
    new_ptr
  }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

#[derive(Clone, Copy)]
enum Limit {
  /// A `TimeConstrained` deadline.
  Time(Instant),
  /// A `MemoryConstrained` ceiling on this thread's net allocated bytes.
  Memory(i64),
}

thread_local! {
  /// The enclosing limits, innermost last, each with whether it has fired.
  static LIMITS: RefCell<Vec<(Limit, bool)>> = const { RefCell::new(Vec::new()) };
}

/// Recompute the checkpoint state from the limit stack.
fn sync_state(limits: &[(Limit, bool)]) {
  let unfired = || limits.iter().filter(|(_, fired)| !fired);
  let deadline = unfired()
    .filter_map(|(l, _)| match l {
      Limit::Time(d) => Some(*d),
      Limit::Memory(_) => None,
    })
    .min();
  let ceiling = unfired()
    .filter_map(|(l, _)| match l {
      Limit::Memory(c) => Some(*c),
      Limit::Time(_) => None,
    })
    .min()
    .unwrap_or(i64::MAX);
  STATE.with(|s| {
    s.deadline.set(deadline);
    s.ceiling.set(ceiling);
    s.active.set(!limits.is_empty() || s.abort.get());
  });
}

/// Evaluate `body` under `limit`, returning its result and whether that
/// limit fired during it.
fn with_limit(
  limit: Limit,
  body: impl FnOnce() -> Result<Expr, InterpreterError>,
) -> (Result<Expr, InterpreterError>, bool) {
  struct Guard;
  impl Drop for Guard {
    fn drop(&mut self) {
      LIMITS.with(|l| {
        let mut l = l.borrow_mut();
        l.pop();
        sync_state(&l);
      });
    }
  }
  LIMITS.with(|l| {
    let mut l = l.borrow_mut();
    l.push((limit, false));
    sync_state(&l);
  });
  let guard = Guard;
  let mut result = body();
  // A native computation that ran past the limit after the last checkpoint
  // (a `Range` allocating far beyond the budget) is aborted all the same.
  if result.is_ok()
    && let Err(e) = check_limits()
  {
    result = Err(e);
  }
  let fired = LIMITS.with(|l| l.borrow().last().is_some_and(|(_, f)| *f));
  drop(guard);
  (result, fired)
}

/// Evaluate `body` under a `TimeConstrained` deadline `secs` seconds away.
pub(crate) fn with_time_limit(
  secs: f64,
  body: impl FnOnce() -> Result<Expr, InterpreterError>,
) -> (Result<Expr, InterpreterError>, bool) {
  let deadline = std::time::Duration::try_from_secs_f64(secs)
    .ok()
    .and_then(|d| Instant::now().checked_add(d));
  match deadline {
    Some(deadline) => with_limit(Limit::Time(deadline), body),
    // Too far away to represent: no limit.
    None => (body(), false),
  }
}

/// Evaluate `body` under a `MemoryConstrained` budget of `bytes` bytes.
pub(crate) fn with_memory_limit(
  bytes: i64,
  body: impl FnOnce() -> Result<Expr, InterpreterError>,
) -> (Result<Expr, InterpreterError>, bool) {
  // Room for the limit itself is made first, so it does not count.
  LIMITS.with(|l| l.borrow_mut().reserve(1));
  let ceiling = STATE.with(|s| s.bytes.get()).saturating_add(bytes);
  with_limit(Limit::Memory(ceiling), body)
}

/// The resource-limit checkpoint: an abort once an enclosing
/// `TimeConstrained` deadline has passed or a `MemoryConstrained` budget is
/// exceeded, and again at every checkpoint until the owner catches it.
/// Outside any limit it is a single thread-local load.
#[inline]
pub(crate) fn check_limits() -> Result<(), InterpreterError> {
  if STATE.with(|s| s.active.get()) {
    check_active_limits()
  } else {
    Ok(())
  }
}

/// Whether an enclosing `TimeConstrained` / `MemoryConstrained` limit has
/// run out, firing it if it just did. Infallible CAS code (expansion,
/// `Together`, `Cancel`, the `Simplify` pipeline) uses it to stop early:
/// once a limit fires the evaluator calls it relies on only abort, so
/// carrying on computes nothing useful — like terms stop merging and the
/// expressions grow — while the result is discarded anyway.
#[inline]
pub(crate) fn limit_reached() -> bool {
  // A termination on its way out (`General::nomem` from a memory claim)
  // stops the computation just as a fired limit does.
  check_limits().is_err() || crate::termination_in_flight().is_some()
}

#[inline(never)]
fn check_active_limits() -> Result<(), InterpreterError> {
  let (abort, bytes, ceiling, deadline) = STATE.with(|s| {
    (
      s.abort.get(),
      s.bytes.get(),
      s.ceiling.get(),
      s.deadline.get(),
    )
  });
  if abort {
    return Err(InterpreterError::Abort);
  }
  if bytes > ceiling {
    fire_limits(|limit| matches!(limit, Limit::Memory(c) if c < bytes));
    return Err(raise_limit_abort());
  }
  if let Some(deadline) = deadline {
    let now = Instant::now();
    if now >= deadline {
      fire_expired_deadlines(now);
      return Err(raise_limit_abort());
    }
  }
  Ok(())
}

/// Mark every unfired limit that `fires` selects as fired.
fn fire_limits(fires: impl Fn(Limit) -> bool) {
  LIMITS.with(|l| {
    let mut l = l.borrow_mut();
    for (limit, fired) in l.iter_mut() {
      if !*fired && fires(*limit) {
        *fired = true;
      }
    }
    sync_state(&l);
  });
}

fn fire_expired_deadlines(now: Instant) {
  fire_limits(|limit| matches!(limit, Limit::Time(d) if d <= now));
}

/// Raise the abort of a fired limit.
fn raise_limit_abort() -> InterpreterError {
  set_limit_abort(true);
  InterpreterError::Abort
}

/// Seconds left until the earliest enclosing `TimeConstrained` deadline
/// (`TimeRemaining[]`), `None` outside any.
pub(crate) fn time_remaining() -> Option<f64> {
  STATE
    .with(|s| s.deadline.get())
    .map(|d| d.saturating_duration_since(Instant::now()).as_secs_f64())
}

/// Whether an abort now unwinding came from a fired limit, clearing the
/// mark when `clear` is set (the abort has been handled).
pub(crate) fn limit_abort_active(clear: bool) -> bool {
  let active = STATE.with(|s| s.abort.get());
  if clear {
    set_limit_abort(false);
  }
  active
}

/// Set or clear the in-flight mark of a limit abort (a `CheckAbort`
/// handler ran with it cleared and now re-raises the abort).
pub(crate) fn set_limit_abort(active: bool) {
  STATE.with(|s| s.abort.set(active));
  LIMITS.with(|l| sync_state(&l.borrow()));
}

/// A constrained call caught the abort of its own limit (already popped).
/// The abort stays in flight only if an enclosing limit has fired too.
pub(crate) fn finish_limit_abort() {
  let pending = LIMITS.with(|l| l.borrow().iter().any(|(_, fired)| *fired));
  set_limit_abort(pending);
}

/// Sleep `secs` seconds, stopping at the earliest pending `TimeConstrained`
/// deadline: that limit then fires and the pause raises an abort.
pub(crate) fn pause_seconds(secs: f64) -> Result<(), InterpreterError> {
  check_limits()?;
  let now = Instant::now();
  let wanted = std::time::Duration::from_secs_f64(secs);
  let (sleep, fires) = match STATE.with(|s| s.deadline.get()) {
    Some(d) if now + wanted >= d => (d.saturating_duration_since(now), true),
    _ => (wanted, false),
  };
  if !sleep.is_zero() {
    #[cfg(not(target_arch = "wasm32"))]
    std::thread::sleep(sleep);
    #[cfg(target_arch = "wasm32")]
    crate::wasm::sleep_seconds(sleep.as_secs_f64());
  }
  if fires {
    // The sleep may wake a hair early; the deadline it aimed at fires.
    fire_expired_deadlines(Instant::now().max(now + sleep));
    return Err(raise_limit_abort());
  }
  Ok(())
}

/// Physical memory of the machine in bytes (4 GiB where it cannot be
/// read, as in the browser).
fn physical_memory() -> u128 {
  #[cfg(all(unix, not(target_arch = "wasm32")))]
  {
    // SAFETY: sysconf has no preconditions.
    let (pages, page_size) = unsafe {
      (
        libc::sysconf(libc::_SC_PHYS_PAGES),
        libc::sysconf(libc::_SC_PAGESIZE),
      )
    };
    if pages > 0 && page_size > 0 {
      return pages as u128 * page_size as u128;
    }
  }
  1 << 32
}

/// Claim `bytes` for a result before building it, for builtins whose
/// output size follows from an argument (an array dimension, a precision):
/// an allocation that cannot succeed must not reach the allocator, which
/// would abort the whole process.
///
/// Within a `MemoryConstrained` budget the request is measured against
/// it, so the limit fires as if the memory had been allocated. Otherwise a
/// request past the machine's physical memory fails the way it does in
/// wolframscript: `General::nomem`, then an uncaught `SystemException`
/// that ends the evaluation with no result.
pub(crate) fn reserve_memory(bytes: u128) -> Result<(), InterpreterError> {
  let (used, ceiling) = STATE.with(|s| (s.bytes.get(), s.ceiling.get()));
  let wanted = i64::try_from(bytes).unwrap_or(i64::MAX);
  if used.saturating_add(wanted) > ceiling {
    let total = used.saturating_add(wanted);
    fire_limits(|limit| matches!(limit, Limit::Memory(c) if c < total));
    return Err(raise_limit_abort());
  }
  if bytes > physical_memory() {
    // A second claim made while the first failure unwinds (a caller that
    // falls back to another method) reports nothing more.
    if crate::termination_in_flight() != Some(OUT_OF_MEMORY) {
      report_out_of_memory();
    }
    return Err(crate::start_termination(OUT_OF_MEMORY));
  }
  Ok(())
}

/// Claim the memory of a nested array of `dims` before building it, so a
/// request no machine can satisfy (`RandomReal[1, {10^9, 10^9}]`) fails
/// with `General::nomem` instead of aborting the process (see
/// [`reserve_memory`]). Every list node
/// counts, not just the leaves: `{10^18, 0}` holds no element but still
/// 10^18 empty rows.
pub(crate) fn reserve_nested_array(
  dims: &[usize],
) -> Result<(), InterpreterError> {
  let mut nodes: u128 = 0;
  let mut level: u128 = 1;
  for &d in dims {
    level = level.saturating_mul(d as u128);
    nodes = nodes.saturating_add(level);
  }
  reserve_memory(nodes.saturating_mul(std::mem::size_of::<Expr>() as u128))
}

/// wolframscript's message for a computation aborted for want of memory.
/// The `SystemException` it throws is reported when it reaches the top
/// level ([`report_uncaught_system_exception`]), outside any `Quiet`.
pub(crate) fn report_out_of_memory() {
  crate::emit_message(
    "General::nomem: The current computation was aborted because there \
     was insufficient memory available to complete the computation.",
  );
}

/// The message of a `SystemException` that reached the top level.
pub(crate) fn report_uncaught_system_exception() {
  crate::emit_message(
    "Throw::sysexc: Uncaught SystemException returned to top level. Can \
     be caught with Catch[..., _SystemException].",
  );
}

/// The termination tag of a failed [`reserve_memory`]; the top level
/// shows no result for it.
pub(crate) const OUT_OF_MEMORY: &str = "SystemException";
