//! List storage backing `Expr::List` and `Expr::FunctionCall { args }`.
//!
//! See `/Users/adrian/.claude/plans/plan-the-refactor-delegated-panda.md`.
//!
//! # Design — hybrid Vec / Shared / Tree
//!
//! `ExprList` has three internal representations:
//!
//! - `Inner::Vec(Vec<Expr>)` — the default. Same shape and cost as the
//!   pre-refactor storage. Index, slice, iter, push_back, len, etc. are
//!   all O(1) (or O(N) where they were before). Clones are O(N).
//!
//! - `Inner::Shared(Arc<SharedList>)` — opted into via `share` for a
//!   symbol's large OwnValue. O(1) clone; mutation goes through
//!   `Arc::make_mut`, copying only while another clone is alive.
//!
//! - `Inner::Tree(Box<TreeData>)` — only used after a `push_front` is
//!   performed. `imbl::Vector` is an RRB-tree-backed persistent vector:
//!   O(1) clone (Arc-shared backbone), O(log N) `push_front` /
//!   `push_back` / `insert`. The contiguous-slice view needed by
//!   `Deref<[Expr]>` and range indexing is materialized on demand into
//!   `OnceLock<Box<[Expr]>>` — populated on first read, invalidated on
//!   every mutating call. The `Box` keeps `Inner` the same size as
//!   `Vec<Expr>`, which matters for stack frames in recursive evaluator
//!   and parser code paths that hold `Expr` values.
//!
//! # Why hybrid?
//!
//! A pure-`imbl` design forces every `Expr::List` ever constructed to
//! pay an O(N) materialization on its first read access. That is
//! catastrophic for typical Wolfram evaluation, which builds and reads
//! thousands of small `FunctionCall` argument lists per expression.
//!
//! Most lists never see a `push_front`, so they stay in `Inner::Vec`
//! and behave exactly like before — zero overhead.
//!
//! The recursive `Prepend` chain in `parseLevel` (build_summary.wls) is
//! the case the upgrade is for: the very first `push_front` upgrades to
//! `Tree`; every subsequent `push_front` is O(log N). The result list
//! is read once at the end of the chain → one O(N) materialization for
//! the whole 1462-element accumulation.
//!
//! Total: O(N log N) for the chain (was O(N²)).

use std::iter::FromIterator;
use std::ops::{Deref, DerefMut, Index, IndexMut, RangeBounds};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use crate::syntax::Expr;

/// The symbols an expression mentions (see `cached_mentions`): each name
/// once, flagged when it occurs as the head of a call. `None` when the
/// expression holds something whose dependencies are not just its symbols
/// (a pure function, a rule, a curried call, …).
pub type Mentions = Option<Arc<Vec<(String, bool)>>>;

/// When an expression holding a list was last found to evaluate to itself
/// (see `ExprList::mark_evaluated`): the epoch it was marked with, and the
/// protected epoch and own-value sequence number current at the time, so a
/// later read can tell which own values were assigned since.
#[derive(Debug, Default)]
struct EvalMark {
  epoch: AtomicU64,
  protected_epoch: AtomicU64,
  own_value_seq: AtomicU64,
  owner: AtomicU64,
}

impl EvalMark {
  fn store(&self, epoch: u64, owner: u64) {
    self.epoch.store(epoch, Ordering::Relaxed);
    self.owner.store(owner, Ordering::Relaxed);
    self
      .protected_epoch
      .store(crate::epoch::current_protected_epoch(), Ordering::Relaxed);
    self
      .own_value_seq
      .store(crate::epoch::own_value_seq(), Ordering::Relaxed);
  }

  fn load(&self) -> EvaluatedMark {
    EvaluatedMark {
      epoch: self.epoch.load(Ordering::Relaxed),
      protected_epoch: self.protected_epoch.load(Ordering::Relaxed),
      own_value_seq: self.own_value_seq.load(Ordering::Relaxed),
      owner: self.owner.load(Ordering::Relaxed),
    }
  }
}

/// A snapshot of a list's evaluated mark (see `ExprList::evaluated_mark`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvaluatedMark {
  /// The epoch the list was marked with; 0 when it never was.
  pub epoch: u64,
  /// The protected epoch current when the mark was set.
  pub protected_epoch: u64,
  /// The own-value sequence number current when the mark was set.
  pub own_value_seq: u64,
  /// The `owner_key` of the expression that was found to evaluate to
  /// itself. The same elements under another head (the items of a list
  /// reused as the arguments of `Min`) are a different expression.
  pub owner: u64,
}

/// The `owner_key` of a `List`.
pub const LIST_OWNER: u64 = 1;

/// Identifies the head of the expression that holds a list as its
/// elements (`List`) or arguments (a call), for `EvaluatedMark::owner`.
pub fn owner_key(expr: &Expr) -> u64 {
  match expr {
    Expr::List(_) => LIST_OWNER,
    Expr::FunctionCall { name, .. } => call_owner_key(name),
    _ => 0,
  }
}

/// The `owner_key` of a call with head `name`.
pub fn call_owner_key(name: &str) -> u64 {
  use std::hash::{Hash, Hasher};
  let mut h = std::collections::hash_map::DefaultHasher::new();
  name.hash(&mut h);
  // Never 0 or `LIST_OWNER`, which stand for "unmarked" and `List`.
  h.finish() | 2
}

#[derive(Debug)]
struct TreeData {
  data: imbl::Vector<Expr>,
  cache: OnceLock<Box<[Expr]>>,
  /// The memoized flag of `cached_all`. Clones of a tree hold the same
  /// elements, so they share it; any mutation gives the tree a fresh one.
  flag: Arc<OnceLock<bool>>,
  /// The epoch mark of `evaluated_at`, shared and reset like `flag`.
  evaluated_at: Arc<EvalMark>,
  /// The memo of `cached_mentions`, shared and reset like `flag`.
  mentions: Arc<OnceLock<Mentions>>,
}

/// Payload of the shared representation: the elements plus a lazily computed
/// flag that callers cache per list (see `cached_all`) and the epoch at
/// which the expression owning the list was last verified to evaluate to
/// itself (see `evaluated_at`). Both are reset when a mutation goes through
/// `Arc::make_mut`.
#[derive(Debug)]
struct SharedList {
  items: Vec<Expr>,
  flag: OnceLock<bool>,
  evaluated_at: EvalMark,
  /// The memo of `cached_mentions`.
  mentions: OnceLock<Mentions>,
  /// The list's text in each form (see `cached_rendering`), `None` when its
  /// rendering depends on more than the elements.
  rendered: [OnceLock<Option<Arc<str>>>; 2],
  /// A second memoized property of the elements (see `cached_all`): what
  /// kind of numeric data they are (see `cached_numeric_kind`).
  numeric: OnceLock<u8>,
}

impl Clone for SharedList {
  fn clone(&self) -> Self {
    Self {
      items: self.items.clone(),
      flag: self.flag.clone(),
      evaluated_at: EvalMark::default(),
      mentions: self.mentions.clone(),
      rendered: Default::default(),
      numeric: self.numeric.clone(),
    }
  }
}

#[derive(Debug)]
enum Inner {
  Vec(Vec<Expr>),
  /// Copy-on-write vector: O(1) clone, mutation copies only while another
  /// clone is still alive. Chosen explicitly via `share` for long-lived large
  /// data (a symbol's OwnValue) that is read far more often than written.
  Shared(Arc<SharedList>),
  Tree(Box<TreeData>),
}

/// Read view that folds `Shared` into `Vec`, so the methods below handle two
/// representations instead of three.
enum Repr<'a> {
  Vec(&'a Vec<Expr>),
  Tree(&'a TreeData),
}

enum ReprMut<'a> {
  Vec(&'a mut Vec<Expr>),
  Tree(&'a mut TreeData),
}

#[derive(Debug)]
pub struct ExprList {
  inner: Inner,
}

impl Default for ExprList {
  fn default() -> Self {
    Self::new()
  }
}

impl ExprList {
  fn repr(&self) -> Repr<'_> {
    match &self.inner {
      Inner::Vec(v) => Repr::Vec(v),
      Inner::Shared(s) => Repr::Vec(&s.items),
      Inner::Tree(t) => Repr::Tree(t),
    }
  }

  /// Mutable view; a `Shared` list is made unique first (copying it only if
  /// another clone still refers to it) and its cached flag is dropped.
  fn repr_mut(&mut self) -> ReprMut<'_> {
    match &mut self.inner {
      Inner::Vec(v) => ReprMut::Vec(v),
      Inner::Shared(s) => {
        let s = Arc::make_mut(s);
        s.flag = OnceLock::new();
        s.evaluated_at = EvalMark::default();
        s.mentions = OnceLock::new();
        s.rendered = Default::default();
        s.numeric = OnceLock::new();
        ReprMut::Vec(&mut s.items)
      }
      Inner::Tree(t) => {
        t.flag = Arc::default();
        t.evaluated_at = Arc::default();
        t.mentions = Arc::default();
        ReprMut::Tree(t)
      }
    }
  }

  /// Switch a `Vec` list to the shared representation so later clones are
  /// O(1). No-op for lists already shared or tree-backed.
  pub fn share(&mut self) {
    if let Inner::Vec(v) = &mut self.inner {
      let items = std::mem::take(v);
      self.inner = Inner::Shared(Arc::new(SharedList {
        items,
        flag: OnceLock::new(),
        evaluated_at: EvalMark::default(),
        mentions: OnceLock::new(),
        rendered: Default::default(),
        numeric: OnceLock::new(),
      }));
    }
  }

  pub fn is_shared(&self) -> bool {
    matches!(self.inner, Inner::Shared(_))
  }

  /// Whether both lists are clones of one shared list (the same storage),
  /// so data derived from one holds for the other.
  pub fn same_shared_storage(&self, other: &ExprList) -> bool {
    match (&self.inner, &other.inner) {
      (Inner::Shared(a), Inner::Shared(b)) => Arc::ptr_eq(a, b),
      _ => false,
    }
  }

  /// Whether `pred` holds for every element, memoized on a shared or
  /// tree-backed list until its next mutation. A tree is walked in place,
  /// never materialized as a slice (each kept `AppendTo` version would
  /// otherwise get a full copy).
  /// Callers must pass a property of the elements alone (not of outside
  /// state), since every clone of the list sees the same cached answer.
  pub fn cached_all(&self, pred: impl Fn(&Expr) -> bool) -> bool {
    match &self.inner {
      Inner::Shared(s) => *s.flag.get_or_init(|| s.items.iter().all(pred)),
      // In-place edits (`DerefMut`, `iter_mut`) live in the materialized
      // slice until the next sync, so that is what holds the elements.
      Inner::Tree(t) => *t.flag.get_or_init(|| match t.cache.get() {
        Some(slice) => slice.iter().all(pred),
        None => t.data.iter().all(pred),
      }),
      Inner::Vec(v) => v.iter().all(pred),
    }
  }

  /// Like `cached_all`, for a second property: the kind of numeric data
  /// the elements are (`compute` must answer exactly that; see
  /// `crate::syntax::numeric_data_kind`).
  pub fn cached_numeric_kind(&self, compute: impl FnOnce(&[Expr]) -> u8) -> u8 {
    match &self.inner {
      Inner::Shared(s) => *s.numeric.get_or_init(|| compute(&s.items)),
      _ => compute(self.as_slice_internal()),
    }
  }

  /// The text of a shared list in form number `form` (0 or 1), computed by
  /// `compute` once until the next mutation; `None` for a list that is not
  /// shared or whose `compute` declined (its text depends on outside
  /// state). A table held by a symbol (an InterpolatingFunction's data) is
  /// otherwise printed again by every comparison that renders it.
  pub fn cached_rendering(
    &self,
    form: usize,
    compute: impl FnOnce(&[Expr]) -> Option<String>,
  ) -> Option<Arc<str>> {
    match &self.inner {
      Inner::Shared(s) => s.rendered[form]
        .get_or_init(|| compute(&s.items).map(Arc::from))
        .clone(),
      _ => None,
    }
  }

  /// The epoch (see `crate::epoch`) at which the expression holding this
  /// list as its elements or arguments was last found to evaluate to
  /// itself; 0 when it never was, or the list is a plain `Vec`.
  pub fn evaluated_at(&self) -> u64 {
    self.evaluated_mark().epoch
  }

  /// The full mark behind `evaluated_at`.
  pub fn evaluated_mark(&self) -> EvaluatedMark {
    match &self.inner {
      Inner::Shared(s) => s.evaluated_at.load(),
      Inner::Tree(t) => t.evaluated_at.load(),
      Inner::Vec(_) => EvaluatedMark {
        epoch: 0,
        protected_epoch: 0,
        own_value_seq: 0,
        owner: 0,
      },
    }
  }

  /// Record that `owner`, the expression holding this list, evaluated to
  /// itself at `epoch`. Every clone of a shared or tree-backed list sees
  /// the mark; it is dropped by the next mutation. No-op for a plain `Vec`
  /// list.
  pub fn mark_evaluated(&self, epoch: u64, owner: &Expr) {
    self.mark_evaluated_for(epoch, owner_key(owner));
  }

  /// `mark_evaluated` with the owner given by its `owner_key`.
  pub fn mark_evaluated_for(&self, epoch: u64, owner: u64) {
    match &self.inner {
      Inner::Shared(s) => s.evaluated_at.store(epoch, owner),
      Inner::Tree(t) => t.evaluated_at.store(epoch, owner),
      Inner::Vec(_) => {}
    }
  }

  /// The symbols the elements mention, computed by `compute` once until
  /// the next mutation of a shared or tree-backed list (every time for a
  /// plain `Vec`). `compute` must answer from the elements alone.
  pub fn cached_mentions(
    &self,
    compute: impl FnOnce(&mut dyn Iterator<Item = &Expr>) -> Mentions,
  ) -> Mentions {
    match &self.inner {
      Inner::Shared(s) => s
        .mentions
        .get_or_init(|| compute(&mut s.items.iter()))
        .clone(),
      Inner::Tree(t) => t
        .mentions
        .get_or_init(|| match t.cache.get() {
          Some(slice) => compute(&mut slice.iter()),
          None => compute(&mut t.data.iter()),
        })
        .clone(),
      Inner::Vec(v) => compute(&mut v.iter()),
    }
  }

  /// Whether `cached_mentions` answers from a memo.
  pub fn memoizes(&self) -> bool {
    !matches!(self.inner, Inner::Vec(_))
  }

  /// Whether `self` and `other` are clones of one shared list.
  pub fn same_shared(&self, other: &Self) -> bool {
    match (&self.inner, &other.inner) {
      (Inner::Shared(a), Inner::Shared(b)) => Arc::ptr_eq(a, b),
      _ => false,
    }
  }

  /// The elements when this is the last reference to them, `None` when the
  /// list is a shared clone (whose elements stay alive elsewhere). Used by
  /// the iterative `Expr` drop, which must not copy shared data to free it.
  pub fn into_unique_elements(self) -> Option<Vec<Expr>> {
    match self.inner {
      Inner::Shared(s) => Arc::try_unwrap(s).ok().map(|s| s.items),
      // A tree's chunks may be shared with other trees; consuming it would
      // copy them, so it is left to drop itself.
      Inner::Tree(_) => None,
      Inner::Vec(v) => Some(v),
    }
  }

  pub fn new() -> Self {
    Self {
      inner: Inner::Vec(Vec::new()),
    }
  }

  pub fn with_capacity(cap: usize) -> Self {
    Self {
      inner: Inner::Vec(Vec::with_capacity(cap)),
    }
  }

  pub fn len(&self) -> usize {
    match self.repr() {
      Repr::Vec(v) => v.len(),
      Repr::Tree(t) => t.data.len(),
    }
  }

  pub fn is_empty(&self) -> bool {
    match self.repr() {
      Repr::Vec(v) => v.is_empty(),
      Repr::Tree(t) => t.data.is_empty(),
    }
  }

  pub fn first(&self) -> Option<&Expr> {
    match self.repr() {
      Repr::Vec(v) => v.first(),
      Repr::Tree(t) => t.data.front(),
    }
  }

  pub fn last(&self) -> Option<&Expr> {
    match self.repr() {
      Repr::Vec(v) => v.last(),
      Repr::Tree(t) => t.data.back(),
    }
  }

  pub fn get(&self, i: usize) -> Option<&Expr> {
    match self.repr() {
      Repr::Vec(v) => v.get(i),
      Repr::Tree(t) => t.data.get(i),
    }
  }

  pub fn get_mut(&mut self, i: usize) -> Option<&mut Expr> {
    self.invalidate_tree_cache();
    match self.repr_mut() {
      ReprMut::Vec(v) => v.get_mut(i),
      ReprMut::Tree(t) => t.data.get_mut(i),
    }
  }

  /// Drop the Tree variant's materialization cache and (if it was used
  /// for in-place edits via DerefMut) sync any changes back into the
  /// Tree's `data`. No-op for the Vec variant.
  fn invalidate_tree_cache(&mut self) {
    if let Inner::Tree(t) = &mut self.inner
      && let Some(slice) = t.cache.take()
    {
      t.data = slice.iter().cloned().collect();
    }
  }

  /// If currently in `Vec` mode, upgrade to `Tree`. After this call the
  /// inner is guaranteed to be `Tree`. Used by `push_front`.
  pub fn upgrade_to_tree(&mut self) {
    if matches!(self.inner, Inner::Shared(_)) {
      let shared = std::mem::replace(&mut self.inner, Inner::Vec(Vec::new()));
      if let Inner::Shared(s) = shared {
        self.inner = Inner::Vec(Arc::unwrap_or_clone(s).items);
      }
    }
    if let Inner::Vec(v) = &mut self.inner {
      let v = std::mem::take(v);
      self.inner = Inner::Tree(Box::new(TreeData {
        data: v.into_iter().collect(),
        cache: OnceLock::new(),
        flag: Arc::default(),
        evaluated_at: Arc::default(),
        mentions: Arc::default(),
      }));
    }
  }

  /// True if the list is backed by the Tree variant (cheap clone via
  /// shared imbl::Vector backbone).
  pub fn is_tree(&self) -> bool {
    matches!(self.inner, Inner::Tree(_))
  }

  pub fn iter(&self) -> ExprListIter<'_> {
    match self.repr() {
      Repr::Vec(v) => ExprListIter::Vec(v.iter()),
      Repr::Tree(t) => ExprListIter::Tree(Box::new(t.data.iter())),
    }
  }

  /// Mutable iteration. Forces materialization for the Tree variant.
  pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, Expr> {
    self.invalidate_tree_cache();
    match self.repr_mut() {
      ReprMut::Vec(v) => v.iter_mut(),
      ReprMut::Tree(t) => {
        let _ = t.cache.get_or_init(|| {
          t.data
            .iter()
            .cloned()
            .collect::<Vec<_>>()
            .into_boxed_slice()
        });
        t.cache.get_mut().unwrap().iter_mut()
      }
    }
  }

  pub fn push_back(&mut self, e: Expr) {
    // A shared list another clone still holds would be copied whole by
    // `Arc::make_mut`; as a tree the push copies only the path it touches,
    // so repeated `AppendTo`s whose results are kept (`AppendTo[l, #] & /@
    // big`) cost O(log N) each instead of O(N).
    if let Inner::Shared(s) = &self.inner
      && Arc::strong_count(s) > 1
    {
      self.upgrade_to_tree();
    }
    self.invalidate_tree_cache();
    match self.repr_mut() {
      ReprMut::Vec(v) => v.push(e),
      ReprMut::Tree(t) => t.data.push_back(e),
    }
  }

  /// O(log N) push_front via imbl::Vector. The `Vec → Tree` upgrade
  /// happens on the first call — that's a one-time O(N) cost; every
  /// subsequent push_front is O(log N).
  pub fn push_front(&mut self, e: Expr) {
    self.invalidate_tree_cache();
    self.upgrade_to_tree();
    if let Inner::Tree(t) = &mut self.inner {
      t.flag = Arc::default();
      t.evaluated_at = Arc::default();
      t.mentions = Arc::default();
      t.data.push_front(e);
    }
  }

  pub fn pop_back(&mut self) -> Option<Expr> {
    self.invalidate_tree_cache();
    match self.repr_mut() {
      ReprMut::Vec(v) => v.pop(),
      ReprMut::Tree(t) => t.data.pop_back(),
    }
  }

  pub fn pop_front(&mut self) -> Option<Expr> {
    self.invalidate_tree_cache();
    match self.repr_mut() {
      ReprMut::Vec(v) => {
        if v.is_empty() {
          None
        } else {
          Some(v.remove(0))
        }
      }
      ReprMut::Tree(t) => t.data.pop_front(),
    }
  }

  pub fn push(&mut self, e: Expr) {
    self.push_back(e);
  }

  pub fn pop(&mut self) -> Option<Expr> {
    self.pop_back()
  }

  pub fn insert(&mut self, i: usize, e: Expr) {
    self.invalidate_tree_cache();
    match self.repr_mut() {
      ReprMut::Vec(v) => v.insert(i, e),
      ReprMut::Tree(t) => t.data.insert(i, e),
    }
  }

  pub fn remove(&mut self, i: usize) -> Expr {
    self.invalidate_tree_cache();
    match self.repr_mut() {
      ReprMut::Vec(v) => v.remove(i),
      ReprMut::Tree(t) => t.data.remove(i),
    }
  }

  pub fn clear(&mut self) {
    self.inner = Inner::Vec(Vec::new());
  }

  pub fn truncate(&mut self, len: usize) {
    self.invalidate_tree_cache();
    match self.repr_mut() {
      ReprMut::Vec(v) => v.truncate(len),
      ReprMut::Tree(t) => {
        while t.data.len() > len {
          t.data.pop_back();
        }
      }
    }
  }

  pub fn extend<I: IntoIterator<Item = Expr>>(&mut self, iter: I) {
    self.invalidate_tree_cache();
    match self.repr_mut() {
      ReprMut::Vec(v) => v.extend(iter),
      ReprMut::Tree(t) => {
        for e in iter {
          t.data.push_back(e);
        }
      }
    }
  }

  pub fn resize(&mut self, new_len: usize, value: Expr) {
    self.invalidate_tree_cache();
    match self.repr_mut() {
      ReprMut::Vec(v) => v.resize(new_len, value),
      ReprMut::Tree(t) => {
        let cur = t.data.len();
        if new_len > cur {
          for _ in cur..new_len - 1 {
            t.data.push_back(value.clone());
          }
          t.data.push_back(value);
        } else {
          while t.data.len() > new_len {
            t.data.pop_back();
          }
        }
      }
    }
  }

  pub fn reverse(&mut self) {
    self.invalidate_tree_cache();
    match self.repr_mut() {
      ReprMut::Vec(v) => v.reverse(),
      ReprMut::Tree(t) => {
        let reversed: imbl::Vector<Expr> =
          t.data.iter().rev().cloned().collect();
        t.data = reversed;
      }
    }
  }

  #[must_use]
  pub fn split_off(&mut self, at: usize) -> Self {
    self.invalidate_tree_cache();
    match self.repr_mut() {
      ReprMut::Vec(v) => Self {
        inner: Inner::Vec(v.split_off(at)),
      },
      ReprMut::Tree(t) => {
        let tail = t.data.split_off(at);
        Self {
          inner: Inner::Tree(Box::new(TreeData {
            data: tail,
            cache: OnceLock::new(),
            flag: Arc::default(),
            evaluated_at: Arc::default(),
            mentions: Arc::default(),
          })),
        }
      }
    }
  }

  pub fn sort_by<F>(&mut self, compare: F)
  where
    F: FnMut(&Expr, &Expr) -> std::cmp::Ordering,
  {
    self.invalidate_tree_cache();
    let mut v = self.to_vec();
    v.sort_by(compare);
    self.inner = Inner::Vec(v);
  }

  pub fn sort_by_key<K: Ord, F: FnMut(&Expr) -> K>(&mut self, f: F) {
    self.invalidate_tree_cache();
    let mut v = self.to_vec();
    v.sort_by_key(f);
    self.inner = Inner::Vec(v);
  }

  pub fn dedup_by<F>(&mut self, same_bucket: F)
  where
    F: FnMut(&mut Expr, &mut Expr) -> bool,
  {
    self.invalidate_tree_cache();
    let mut v = self.to_vec();
    v.dedup_by(same_bucket);
    self.inner = Inner::Vec(v);
  }

  pub fn retain<F: FnMut(&Expr) -> bool>(&mut self, f: F) {
    self.invalidate_tree_cache();
    let mut v = self.to_vec();
    v.retain(f);
    self.inner = Inner::Vec(v);
  }

  pub fn drain<R: RangeBounds<usize>>(
    &mut self,
    range: R,
  ) -> std::vec::IntoIter<Expr> {
    self.invalidate_tree_cache();
    match self.repr_mut() {
      ReprMut::Vec(v) => v.drain(range).collect::<Vec<_>>().into_iter(),
      ReprMut::Tree(t) => {
        let len = t.data.len();
        let start = match range.start_bound() {
          std::ops::Bound::Included(&n) => n,
          std::ops::Bound::Excluded(&n) => n + 1,
          std::ops::Bound::Unbounded => 0,
        };
        let end = match range.end_bound() {
          std::ops::Bound::Included(&n) => n + 1,
          std::ops::Bound::Excluded(&n) => n,
          std::ops::Bound::Unbounded => len,
        };
        let start = start.min(len);
        let end = end.min(len);
        let tail = t.data.split_off(end);
        let middle = t.data.split_off(start);
        t.data.append(tail);
        let drained: Vec<Expr> = middle.into_iter().collect();
        drained.into_iter()
      }
    }
  }

  /// Slice — returns a fresh `ExprList`. O(N) for Vec, O(log N) for Tree.
  #[must_use]
  pub fn slice(&self, range: impl RangeBounds<usize>) -> Self {
    let len = self.len();
    let start = match range.start_bound() {
      std::ops::Bound::Included(&n) => n,
      std::ops::Bound::Excluded(&n) => n + 1,
      std::ops::Bound::Unbounded => 0,
    };
    let end = match range.end_bound() {
      std::ops::Bound::Included(&n) => n + 1,
      std::ops::Bound::Excluded(&n) => n,
      std::ops::Bound::Unbounded => len,
    };
    let start = start.min(len);
    let end = end.min(len);
    if start >= end {
      Self::new()
    } else {
      match self.repr() {
        Repr::Vec(v) => Self {
          inner: Inner::Vec(v[start..end].to_vec()),
        },
        Repr::Tree(t) => {
          let mut copy = t.data.clone();
          let _ = copy.slice(start..end);
          Self {
            inner: Inner::Tree(Box::new(TreeData {
              data: copy,
              cache: OnceLock::new(),
              flag: Arc::default(),
              evaluated_at: Arc::default(),
              mentions: Arc::default(),
            })),
          }
        }
      }
    }
  }

  /// Materialize as a `Vec<Expr>` — O(N) copy.
  pub fn to_vec(&self) -> Vec<Expr> {
    match self.repr() {
      Repr::Vec(v) => v.clone(),
      Repr::Tree(t) => t.data.iter().cloned().collect(),
    }
  }

  pub fn into_inner(self) -> Vec<Expr> {
    match self.inner {
      Inner::Vec(v) => v,
      Inner::Shared(s) => Arc::unwrap_or_clone(s).items,
      Inner::Tree(t) => t.data.into_iter().collect(),
    }
  }

  /// Force materialization for the Tree variant; return `&[Expr]`.
  fn as_slice_internal(&self) -> &[Expr] {
    match self.repr() {
      Repr::Vec(v) => v,
      Repr::Tree(t) => t.cache.get_or_init(|| {
        t.data
          .iter()
          .cloned()
          .collect::<Vec<_>>()
          .into_boxed_slice()
      }),
    }
  }

  pub fn as_slice(&self) -> &[Expr] {
    self.as_slice_internal()
  }
}

// --- Iterator wrapper ---

/// Iteration adapter that handles both internal representations.
///
/// `imbl::vector::Iter` is parameterized by an extra
/// `P: SharedPointerKind` we don't want to expose, so we box-erase it
/// (only on the Tree branch — Vec iteration stays inline).
pub enum ExprListIter<'a> {
  Vec(std::slice::Iter<'a, Expr>),
  Tree(Box<dyn DoubleEndedIterator<Item = &'a Expr> + 'a>),
}

impl<'a> Iterator for ExprListIter<'a> {
  type Item = &'a Expr;
  fn next(&mut self) -> Option<&'a Expr> {
    match self {
      ExprListIter::Vec(it) => it.next(),
      ExprListIter::Tree(it) => it.next(),
    }
  }
  fn size_hint(&self) -> (usize, Option<usize>) {
    match self {
      ExprListIter::Vec(it) => it.size_hint(),
      ExprListIter::Tree(it) => it.size_hint(),
    }
  }
}

impl<'a> DoubleEndedIterator for ExprListIter<'a> {
  fn next_back(&mut self) -> Option<&'a Expr> {
    match self {
      ExprListIter::Vec(it) => it.next_back(),
      ExprListIter::Tree(it) => it.next_back(),
    }
  }
}

// --- Trait impls ---

impl Clone for ExprList {
  fn clone(&self) -> Self {
    match &self.inner {
      Inner::Vec(v) => Self {
        inner: Inner::Vec(v.clone()),
      },
      Inner::Shared(s) => Self {
        inner: Inner::Shared(Arc::clone(s)),
      },
      Inner::Tree(t) => Self {
        // O(1) Arc::clone of the imbl backbone; the cache is reset.
        inner: Inner::Tree(Box::new(TreeData {
          data: t.data.clone(),
          cache: OnceLock::new(),
          flag: Arc::clone(&t.flag),
          evaluated_at: Arc::clone(&t.evaluated_at),
          mentions: Arc::clone(&t.mentions),
        })),
      },
    }
  }
}

impl FromIterator<Expr> for ExprList {
  fn from_iter<I: IntoIterator<Item = Expr>>(iter: I) -> Self {
    Self {
      inner: Inner::Vec(Vec::from_iter(iter)),
    }
  }
}

impl Extend<Expr> for ExprList {
  fn extend<I: IntoIterator<Item = Expr>>(&mut self, iter: I) {
    self.invalidate_tree_cache();
    match self.repr_mut() {
      ReprMut::Vec(v) => v.extend(iter),
      ReprMut::Tree(t) => {
        for e in iter {
          t.data.push_back(e);
        }
      }
    }
  }
}

impl IntoIterator for ExprList {
  type Item = Expr;
  type IntoIter = std::vec::IntoIter<Expr>;
  fn into_iter(self) -> Self::IntoIter {
    self.into_inner().into_iter()
  }
}

impl<'a> IntoIterator for &'a ExprList {
  type Item = &'a Expr;
  type IntoIter = ExprListIter<'a>;
  fn into_iter(self) -> Self::IntoIter {
    self.iter()
  }
}

impl<'a> IntoIterator for &'a mut ExprList {
  type Item = &'a mut Expr;
  type IntoIter = std::slice::IterMut<'a, Expr>;
  fn into_iter(self) -> Self::IntoIter {
    self.iter_mut()
  }
}

impl Index<usize> for ExprList {
  type Output = Expr;
  fn index(&self, i: usize) -> &Expr {
    match self.repr() {
      Repr::Vec(v) => &v[i],
      Repr::Tree(t) => &t.data[i],
    }
  }
}

impl IndexMut<usize> for ExprList {
  fn index_mut(&mut self, i: usize) -> &mut Expr {
    self.invalidate_tree_cache();
    match self.repr_mut() {
      ReprMut::Vec(v) => &mut v[i],
      ReprMut::Tree(t) => &mut t.data[i],
    }
  }
}

// Range indexing — go through `as_slice_internal` (free for Vec, cached
// for Tree).
macro_rules! range_index_impl {
  ($T:ty) => {
    impl Index<$T> for ExprList {
      type Output = [Expr];
      fn index(&self, r: $T) -> &[Expr] {
        &self.as_slice_internal()[r]
      }
    }
  };
}
range_index_impl!(std::ops::Range<usize>);
range_index_impl!(std::ops::RangeFrom<usize>);
range_index_impl!(std::ops::RangeTo<usize>);
range_index_impl!(std::ops::RangeFull);
range_index_impl!(std::ops::RangeInclusive<usize>);
range_index_impl!(std::ops::RangeToInclusive<usize>);

impl Deref for ExprList {
  type Target = [Expr];
  fn deref(&self) -> &[Expr] {
    self.as_slice_internal()
  }
}

impl DerefMut for ExprList {
  fn deref_mut(&mut self) -> &mut [Expr] {
    match self.repr_mut() {
      ReprMut::Vec(v) => v,
      ReprMut::Tree(t) => {
        let _ = t.cache.get_or_init(|| {
          t.data
            .iter()
            .cloned()
            .collect::<Vec<_>>()
            .into_boxed_slice()
        });
        t.cache.get_mut().unwrap()
      }
    }
  }
}

impl From<Vec<Expr>> for ExprList {
  fn from(v: Vec<Expr>) -> Self {
    Self {
      inner: Inner::Vec(v),
    }
  }
}

impl From<ExprList> for Vec<Expr> {
  fn from(l: ExprList) -> Self {
    l.into_inner()
  }
}

impl From<&ExprList> for Vec<Expr> {
  fn from(l: &ExprList) -> Self {
    l.to_vec()
  }
}

/// Shorthand constructor matching the call shape of `vec![…]`.
#[macro_export]
macro_rules! expr_list {
  () => { $crate::expr_list::ExprList::new() };
  ($($x:expr),+ $(,)?) => {
    $crate::expr_list::ExprList::from(vec![$($x),+])
  };
  ($x:expr; $n:expr) => {
    $crate::expr_list::ExprList::from(vec![$x; $n])
  };
}

#[cfg(test)]
mod tests {
  use super::*;
  use std::cell::Cell;

  fn tree_of_ints(n: i128) -> ExprList {
    let mut list: ExprList = (1..=n).map(Expr::Integer).collect();
    list.push_front(Expr::Integer(0));
    assert!(list.is_tree());
    list
  }

  /// `cached_all` with a predicate that counts the elements it visits and
  /// reports whether each is an integer.
  fn all_integers(list: &ExprList, visits: &Cell<usize>) -> bool {
    list.cached_all(|x| {
      visits.set(visits.get() + 1);
      matches!(x, Expr::Integer(_))
    })
  }

  #[test]
  fn a_tree_memoizes_its_flag_across_clones() {
    let visits = Cell::new(0);
    let list = tree_of_ints(40);
    assert!(all_integers(&list, &visits));
    let copy = list.clone();
    assert!(all_integers(&copy, &visits));
    assert!(all_integers(&list, &visits));
    // One walk over the 41 elements, shared by the clone.
    assert_eq!(visits.get(), 41);
  }

  #[test]
  fn mutating_a_tree_resets_its_flag() {
    let visits = Cell::new(0);
    let mut list = tree_of_ints(40);
    let copy = list.clone();
    assert!(all_integers(&list, &visits));

    *list.get_mut(3).unwrap() = Expr::Identifier("y".into());
    assert!(!all_integers(&list, &visits));
    // The untouched clone keeps its elements and its answer.
    assert!(all_integers(&copy, &visits));

    let mut list = copy.clone();
    list[5] = Expr::Identifier("z".into());
    assert!(!all_integers(&list, &visits));

    let mut list = copy.clone();
    list.push_front(Expr::Identifier("w".into()));
    assert!(!all_integers(&list, &visits));

    let mut list = copy.clone();
    list.push_back(Expr::Identifier("v".into()));
    assert!(!all_integers(&list, &visits));

    let mut list = copy;
    for x in &mut list {
      *x = Expr::Identifier("u".into());
    }
    assert!(!all_integers(&list, &visits));
  }
}
