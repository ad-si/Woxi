//! `SymmetrizedArray` and the tensor symmetries it stores: `Symmetrize`,
//! `TensorSymmetry`, `SymmetrizedArrayRules`, parts and arithmetic.

use super::*;
use crate::syntax::{MessagePiece, format_message_pieces};

/// How an entry changes when its slots are permuted.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct SlotOp {
  negate: bool,
  conjugate: bool,
}

impl SlotOp {
  const KEEP: Self = SlotOp {
    negate: false,
    conjugate: false,
  };
  const NEGATE: Self = SlotOp {
    negate: true,
    conjugate: false,
  };
  const CONJUGATE: Self = SlotOp {
    negate: false,
    conjugate: true,
  };

  fn then(self, other: Self) -> Self {
    SlotOp {
      negate: self.negate != other.negate,
      conjugate: self.conjugate != other.conjugate,
    }
  }

  /// The unevaluated entry this makes of `e`.
  fn apply(self, e: Expr) -> Expr {
    let e = if self.conjugate {
      call1("Conjugate", e)
    } else {
      e
    };
    if self.negate { neg(e) } else { e }
  }
}

/// The named symmetries and what an odd permutation of their slots does.
const NAMED: [(&str, SlotOp); 4] = [
  ("Symmetric", SlotOp::KEEP),
  ("Antisymmetric", SlotOp::NEGATE),
  ("Hermitian", SlotOp::CONJUGATE),
  (
    "Antihermitian",
    SlotOp {
      negate: true,
      conjugate: true,
    },
  ),
];

/// A slot permutation (0-based) and what it does to an entry:
/// `t[p] = op(t[p ∘ slots])`.
type SlotPermutation = (Vec<usize>, SlotOp);

/// The symmetry of a tensor: the group of slot permutations that leave it
/// unchanged up to a sign or a conjugation.
#[derive(Clone)]
struct Symmetry {
  group: Vec<SlotPermutation>,
  /// `ZeroSymmetric`: every entry is zero.
  zero: bool,
}

/// Why a symmetry specification was refused.
enum SymmetryError {
  /// Not a symmetry at all, or a repeated slot.
  Invalid,
  /// The slot lies beyond the tensor's rank.
  BeyondRank(usize),
}

fn permuted(pos: &[usize], perm: &[usize]) -> Vec<usize> {
  perm.iter().map(|&k| pos[k]).collect()
}

/// Every permutation of `0..n` in lexicographic order, paired with whether it
/// is odd.
fn permutations_with_parity(n: usize) -> Vec<(Vec<usize>, bool)> {
  let mut out = Vec::new();
  let mut perm: Vec<usize> = (0..n).collect();
  loop {
    // The parity of a permutation is the parity of its number of inversions.
    let inversions = (0..n)
      .flat_map(|i| ((i + 1)..n).map(move |j| (i, j)))
      .filter(|&(i, j)| perm[i] > perm[j])
      .count();
    out.push((perm.clone(), inversions % 2 == 1));
    // Next permutation in lexicographic order.
    let Some(i) = (0..n.saturating_sub(1))
      .rev()
      .find(|&i| perm[i] < perm[i + 1])
    else {
      return out;
    };
    let j = (i + 1..n)
      .rev()
      .find(|&j| perm[j] > perm[i])
      .unwrap_or(i + 1);
    perm.swap(i, j);
    perm[i + 1..].reverse();
  }
}

fn slot_list(slots: &[usize]) -> Expr {
  Expr::List(
    slots
      .iter()
      .map(|&s| Expr::Integer(s as i128 + 1))
      .collect::<Vec<_>>()
      .into(),
  )
}

impl Symmetry {
  fn trivial(rank: usize) -> Self {
    Symmetry {
      group: vec![((0..rank).collect(), SlotOp::KEEP)],
      zero: false,
    }
  }

  /// A named symmetry over the 0-based `slots`.
  fn named(odd: SlotOp, slots: &[usize], rank: usize) -> Self {
    let group = permutations_with_parity(slots.len())
      .into_iter()
      .map(|(perm, is_odd)| {
        let mut full: Vec<usize> = (0..rank).collect();
        for (k, &from) in perm.iter().enumerate() {
          full[slots[k]] = slots[from];
        }
        (full, if is_odd { odd } else { SlotOp::KEEP })
      })
      .collect();
    Symmetry { group, zero: false }
  }

  /// The group a list of generators spans. A group that negates an entry
  /// without moving any slot leaves only zero.
  fn generated(generators: &[SlotPermutation], rank: usize) -> Self {
    let mut group = Symmetry::trivial(rank).group;
    let mut next = 0;
    while next < group.len() {
      let (perm, op) = group[next].clone();
      next += 1;
      for (by, by_op) in generators {
        let product = (permuted(&perm, by), op.then(*by_op));
        if !group.contains(&product) {
          group.push(product);
        }
      }
    }
    let zero = group
      .iter()
      .any(|(p, op)| *op == SlotOp::NEGATE && p.iter().copied().eq(0..rank));
    Symmetry { group, zero }
  }

  /// The tag a `SymmetrizedArray` stores: a named symmetry, a list of
  /// generators, or an empty list when nothing is related.
  fn tag(&self) -> Expr {
    let nothing = || Expr::List(Vec::new().into());
    if self.zero || self.group.len() < 2 {
      return nothing();
    }
    let rank = self.group[0].0.len();
    let moved: Vec<usize> = (0..rank)
      .filter(|&s| self.group.iter().any(|(p, _)| p[s] != s))
      .collect();
    for (name, odd) in NAMED {
      let named = Symmetry::named(odd, &moved, rank).group;
      if named.len() == self.group.len()
        && named.iter().all(|g| self.group.contains(g))
      {
        return call1(name, slot_list(&moved));
      }
    }
    // A strong generating set: for each slot from the last to the first, the
    // permutations fixing the slots before it that reach a new image.
    let mut generators: Vec<SlotPermutation> = Vec::new();
    for k in (0..rank).rev() {
      for image in k + 1..rank {
        let reached = Symmetry::generated(&generators, rank);
        if reached
          .group
          .iter()
          .any(|(p, _)| p[k] == image && (0..k).all(|i| p[i] == i))
        {
          continue;
        }
        let mut candidates: Vec<&SlotPermutation> = self
          .group
          .iter()
          .filter(|(p, _)| p[k] == image && (0..k).all(|i| p[i] == i))
          .collect();
        candidates.sort_by(|a, b| a.0.cmp(&b.0));
        if let Some(first) = candidates.first() {
          generators.push((*first).clone());
        }
      }
    }
    Expr::List(
      generators
        .iter()
        .map(|(perm, op)| {
          let mut seen = vec![false; rank];
          let mut cycles = Vec::new();
          for start in 0..rank {
            let mut cycle = Vec::new();
            let mut at = start;
            while !seen[at] {
              seen[at] = true;
              cycle.push(at);
              at = perm[at];
            }
            if cycle.len() > 1 {
              cycles.push(slot_list(&cycle));
            }
          }
          let sign = Expr::Integer(if op.negate { -1 } else { 1 });
          Expr::List(
            vec![
              call1("Cycles", Expr::List(cycles.into())),
              if op.conjugate {
                call1("Conjugate", sign)
              } else {
                sign
              },
            ]
            .into(),
          )
        })
        .collect::<Vec<_>>()
        .into(),
    )
  }

  /// Read a symmetry specification for a tensor of this rank: a named
  /// symmetry over slots or `All`, a list of one, a list of
  /// `{Cycles[…], ±1}` generators, or nothing at all.
  fn parse(spec: &Expr, rank: usize) -> Result<Self, SymmetryError> {
    let slot = |e: &Expr| match e {
      Expr::Integer(i) if *i >= 1 => match usize::try_from(*i) {
        Ok(s) if s <= rank => Ok(s - 1),
        // A slot past the machine integers is no slot.
        Ok(s) if i64::try_from(*i).is_ok() => Err(SymmetryError::BeyondRank(s)),
        _ => Err(SymmetryError::Invalid),
      },
      _ => Err(SymmetryError::Invalid),
    };
    match spec {
      Expr::Identifier(none) if none == "None" => Ok(Symmetry::trivial(rank)),
      Expr::List(items) if items.is_empty() => Ok(Symmetry::trivial(rank)),
      Expr::List(items) if items.iter().all(|i| matches!(i, Expr::List(_))) => {
        let mut generators = Vec::with_capacity(items.len());
        for item in items {
          let Expr::List(pair) = item else {
            return Err(SymmetryError::Invalid);
          };
          let [Expr::FunctionCall { name, args }, phase] = &pair[..] else {
            return Err(SymmetryError::Invalid);
          };
          let ("Cycles", [Expr::List(cycles)]) = (name.as_str(), &args[..])
          else {
            return Err(SymmetryError::Invalid);
          };
          let op = match phase {
            Expr::Integer(1) => SlotOp::KEEP,
            Expr::Integer(-1) => SlotOp::NEGATE,
            _ => return Err(SymmetryError::Invalid),
          };
          let mut perm: Vec<usize> = (0..rank).collect();
          for cycle in cycles {
            let Expr::List(cycle) = cycle else {
              return Err(SymmetryError::Invalid);
            };
            let cycle: Vec<usize> =
              cycle.iter().map(slot).collect::<Result<_, _>>()?;
            for (i, &s) in cycle.iter().enumerate() {
              if perm[s] != s {
                return Err(SymmetryError::Invalid);
              }
              perm[s] = cycle[(i + 1) % cycle.len()];
            }
          }
          generators.push((perm, op));
        }
        Ok(Symmetry::generated(&generators, rank))
      }
      Expr::List(items) if items.len() == 1 => Symmetry::parse(&items[0], rank),
      Expr::FunctionCall { name, args } => {
        let odd = NAMED.iter().find(|(n, _)| n == name).map(|(_, op)| *op);
        if odd.is_none() && name != "ZeroSymmetric" {
          return Err(SymmetryError::Invalid);
        }
        let mut slots: Vec<usize> = match &args[..] {
          [Expr::Identifier(all)] if all == "All" => (0..rank).collect(),
          [Expr::List(items)] => {
            let (mut slots, mut beyond) = (Vec::new(), None);
            for item in items {
              match slot(item) {
                Ok(s) => slots.push(s),
                // (The highest one is reported.)
                Err(SymmetryError::BeyondRank(s)) => {
                  beyond = beyond.max(Some(s));
                }
                Err(invalid) => return Err(invalid),
              }
            }
            if let Some(s) = beyond {
              return Err(SymmetryError::BeyondRank(s));
            }
            slots
          }
          _ => return Err(SymmetryError::Invalid),
        };
        let given = slots.len();
        slots.sort_unstable();
        slots.dedup();
        if slots.len() != given || (slots.is_empty() && odd.is_some()) {
          return Err(SymmetryError::Invalid);
        }
        Ok(match odd {
          Some(odd) => Symmetry::named(odd, &slots, rank),
          None => Symmetry {
            zero: true,
            ..Symmetry::trivial(rank)
          },
        })
      }
      _ => Err(SymmetryError::Invalid),
    }
  }

  /// Whether every permutation only exchanges slots of the same length.
  fn fits(&self, dims: &[usize]) -> bool {
    self
      .group
      .iter()
      .all(|(perm, _)| permuted(dims, perm) == dims)
  }

  /// The position that stands for `pos`, the first of its orbit, and what
  /// turns the entry at one into the entry at the other.
  fn canonical(&self, pos: &[usize]) -> (Vec<usize>, SlotOp) {
    self
      .group
      .iter()
      .map(|(perm, op)| (permuted(pos, perm), *op))
      .min_by(|a, b| a.0.cmp(&b.0))
      .unwrap_or_else(|| (pos.to_vec(), SlotOp::KEEP))
  }

  /// Whether the symmetry forces the entry at `pos` to be zero.
  fn vanishes(&self, pos: &[usize]) -> bool {
    self.zero
      || self
        .group
        .iter()
        .any(|(perm, op)| *op == SlotOp::NEGATE && permuted(pos, perm) == pos)
  }

  /// What is left of the symmetry once the slots not in `free` are fixed.
  fn restricted(&self, free: &[usize]) -> Self {
    let index = |s: usize| free.iter().position(|&f| f == s);
    let group = self
      .group
      .iter()
      .filter(|(perm, _)| {
        perm
          .iter()
          .enumerate()
          .all(|(s, &to)| s == to || (free.contains(&s) && free.contains(&to)))
      })
      .map(|(perm, op)| {
        (free.iter().filter_map(|&f| index(perm[f])).collect(), *op)
      })
      .collect();
    Symmetry {
      group,
      zero: self.zero,
    }
  }
}

fn pos_to_linear(pos: &[usize], dims: &[usize]) -> usize {
  pos.iter().zip(dims).fold(0, |acc, (&p, &d)| acc * d + p)
}

/// The 0-based position `dims` assigns to row-major linear index `lin`.
fn linear_to_pos(mut lin: usize, dims: &[usize]) -> Vec<usize> {
  let mut pos = vec![0; dims.len()];
  for k in (0..dims.len()).rev() {
    pos[k] = lin % dims[k];
    lin /= dims[k];
  }
  pos
}

fn is_zero(e: &Expr) -> bool {
  matches!(e, Expr::Integer(0)) || matches!(e, Expr::Real(f) if *f == 0.0)
}

fn position_expr(pos: &[usize]) -> Expr {
  slot_list(pos)
}

/// A `SymmetrizedArray` taken apart: its dimensions, the non-zero entries at
/// canonical positions in order, and the symmetry that gives the others.
#[derive(Clone)]
struct Symmetrized {
  dims: Vec<usize>,
  entries: std::collections::BTreeMap<Vec<usize>, Expr>,
  symmetry: Symmetry,
}

impl Symmetrized {
  /// Read `SymmetrizedArray[StructuredArray`StructuredData[dims, {rules,
  /// tag}]]`; `None` for anything else.
  fn parse(e: &Expr) -> Option<Self> {
    let Expr::FunctionCall { name, args } = e else {
      return None;
    };
    let ("SymmetrizedArray", [Expr::FunctionCall { name, args: data }]) =
      (name.as_str(), &args[..])
    else {
      return None;
    };
    let (
      "StructuredArray`StructuredData",
      [Expr::List(dims), Expr::List(payload)],
    ) = (name.as_str(), &data[..])
    else {
      return None;
    };
    let [Expr::List(rules), tag] = &payload[..] else {
      return None;
    };
    let integers = |items: &[Expr]| -> Option<Vec<usize>> {
      items
        .iter()
        .map(|i| match i {
          Expr::Integer(i) => usize::try_from(*i).ok().filter(|&i| i > 0),
          _ => None,
        })
        .collect()
    };
    let dims = integers(dims)?;
    let mut entries = std::collections::BTreeMap::new();
    for rule in rules {
      let (pos, value) = rule_parts(rule)?;
      let Expr::List(pos) = pos else { return None };
      let pos: Vec<usize> = integers(pos)?.into_iter().map(|p| p - 1).collect();
      if pos.len() != dims.len() || pos.iter().zip(&dims).any(|(p, d)| p >= d) {
        return None;
      }
      entries.insert(pos, value.clone());
    }
    let symmetry = Symmetry::parse(tag, dims.len()).ok()?;
    Some(Symmetrized {
      dims,
      entries,
      symmetry,
    })
  }

  fn rules(&self) -> Vec<Expr> {
    self
      .entries
      .iter()
      .map(|(pos, value)| call("Rule", vec![position_expr(pos), value.clone()]))
      .collect()
  }

  fn to_expr(&self) -> Expr {
    let dims = Expr::List(
      self
        .dims
        .iter()
        .map(|&d| Expr::Integer(d as i128))
        .collect::<Vec<_>>()
        .into(),
    );
    let payload = Expr::List(
      vec![Expr::List(self.rules().into()), self.symmetry.tag()].into(),
    );
    call1(
      "SymmetrizedArray",
      call("StructuredArray`StructuredData", vec![dims, payload]),
    )
  }

  /// Keep the entries of a dense array with this symmetry that sit at
  /// canonical positions.
  fn from_symmetric(
    flat: &[Expr],
    dims: Vec<usize>,
    symmetry: Symmetry,
  ) -> Self {
    let entries = flat
      .iter()
      .enumerate()
      .filter(|(_, value)| !is_zero(value))
      .map(|(lin, value)| (linear_to_pos(lin, &dims), value))
      .filter(|(pos, _)| symmetry.canonical(pos).0 == *pos)
      .map(|(pos, value)| (pos, value.clone()))
      .collect();
    Symmetrized {
      dims,
      entries,
      symmetry,
    }
  }

  /// Project a dense array onto a symmetry. Each canonical position holds the
  /// group average `(1/|G|) Σ_σ op_σ(t[σ·p])`.
  fn project(
    flat: &[Expr],
    dims: Vec<usize>,
    symmetry: Symmetry,
  ) -> Result<Self, InterpreterError> {
    let mut entries = std::collections::BTreeMap::new();
    for lin in 0..if symmetry.zero { 0 } else { flat.len() } {
      let pos = linear_to_pos(lin, &dims);
      if symmetry.canonical(&pos).0 != pos || symmetry.vanishes(&pos) {
        continue;
      }
      // The average runs over the *distinct* terms the group produces, not
      // over the group itself: a position whose orbit is smaller than the
      // group (a repeated index) contributes each orbit element once, which
      // is why wolframscript reports (a[1,1,2] + a[1,2,1] + a[2,1,1])/3
      // rather than the same sum doubled over 6. A term is only a duplicate
      // of another when its sign and conjugation match too.
      let mut seen: Vec<(Vec<usize>, SlotOp)> = Vec::new();
      for (perm, op) in &symmetry.group {
        let term = (permuted(&pos, perm), *op);
        if !seen.contains(&term) {
          seen.push(term);
        }
      }
      let value = average(
        seen
          .into_iter()
          .map(|(from, op)| op.apply(flat[pos_to_linear(&from, &dims)].clone()))
          .collect(),
      )?;
      if !matches!(value, Expr::Integer(0)) {
        entries.insert(pos, value);
      }
    }
    Ok(Symmetrized {
      dims,
      entries,
      symmetry,
    })
  }

  /// The elements in row-major order, with 0 wherever nothing is stored.
  fn flat(&self) -> Result<Vec<Expr>, InterpreterError> {
    let mut flat = vec![Expr::Integer(0); self.dims.iter().product()];
    for (pos, value) in &self.entries {
      for (perm, op) in &self.symmetry.group {
        let at = permuted(pos, perm);
        // The stored entry itself is not conjugated or negated.
        if at == *pos && *op != SlotOp::KEEP {
          continue;
        }
        flat[pos_to_linear(&at, &self.dims)] = if *op == SlotOp::KEEP {
          value.clone()
        } else {
          evaluate_expr_to_expr(&op.apply(value.clone()))?
        };
      }
    }
    Ok(flat)
  }

  fn dense(&self) -> Result<Expr, InterpreterError> {
    Ok(build_from_flat(&self.flat()?, &self.dims))
  }

  /// Apply `f` to the stored entries and drop those that become zero.
  fn map_entries(
    &self,
    symmetry: Symmetry,
    f: impl Fn(&Expr) -> Expr,
  ) -> Result<Self, InterpreterError> {
    let mut entries = std::collections::BTreeMap::new();
    for (pos, value) in &self.entries {
      let value = evaluate_expr_to_expr(&f(value))?;
      if !is_zero(&value) {
        entries.insert(pos.clone(), value);
      }
    }
    Ok(Symmetrized {
      dims: self.dims.clone(),
      entries,
      symmetry,
    })
  }

  /// The part with 0-based index `Some(i)` or every index (`None`) in each
  /// slot: an element, or the array over the free slots with the symmetry
  /// that is left on them.
  fn part(&self, indices: &[Option<usize>]) -> Result<Expr, InterpreterError> {
    let flat = self.flat()?;
    let free: Vec<usize> = (0..self.dims.len())
      .filter(|&s| indices.get(s).copied().flatten().is_none())
      .collect();
    let full = |at: &[usize]| {
      let mut pos: Vec<usize> = (0..self.dims.len())
        .map(|s| indices.get(s).copied().flatten().unwrap_or(0))
        .collect();
      for (&slot, &i) in free.iter().zip(at) {
        pos[slot] = i;
      }
      flat[pos_to_linear(&pos, &self.dims)].clone()
    };
    if free.is_empty() {
      return Ok(full(&[]));
    }
    let dims: Vec<usize> = free.iter().map(|&s| self.dims[s]).collect();
    let elements: Vec<Expr> = (0..dims.iter().product())
      .map(|lin| full(&linear_to_pos(lin, &dims)))
      .collect();
    Ok(
      Symmetrized::from_symmetric(
        &elements,
        dims,
        self.symmetry.restricted(&free),
      )
      .to_expr(),
    )
  }

  /// The parts at the first level.
  fn parts(&self) -> Result<Vec<Expr>, InterpreterError> {
    (0..self.dims[0]).map(|i| self.part(&[Some(i)])).collect()
  }

  /// Move slot `k` to slot `to[k]`.
  fn transposed(&self, to: &[usize]) -> Result<Expr, InterpreterError> {
    let rank = self.dims.len();
    let mut from = vec![0; rank];
    for (k, &t) in to.iter().enumerate() {
      from[t] = k;
    }
    let flat = self.flat()?;
    let dims: Vec<usize> = from.iter().map(|&k| self.dims[k]).collect();
    let elements: Vec<Expr> = (0..flat.len())
      .map(|lin| {
        let pos = linear_to_pos(lin, &dims);
        flat[pos_to_linear(&permuted(&pos, to), &self.dims)].clone()
      })
      .collect();
    let group = self
      .symmetry
      .group
      .iter()
      .map(|(perm, op)| (from.iter().map(|&k| to[perm[k]]).collect(), *op))
      .collect();
    let symmetry = Symmetry {
      group,
      zero: self.symmetry.zero,
    };
    Ok(Symmetrized::from_symmetric(&elements, dims, symmetry).to_expr())
  }
}

fn average(terms: Vec<Expr>) -> Result<Expr, InterpreterError> {
  let count = terms.len() as i128;
  scaled_sum(terms, count)
}

/// The sum of the terms over `divisor`.
fn scaled_sum(
  terms: Vec<Expr>,
  divisor: i128,
) -> Result<Expr, InterpreterError> {
  let sum = plus(terms);
  evaluate_expr_to_expr(&if divisor == 1 {
    sum
  } else {
    times(vec![
      call("Rational", vec![Expr::Integer(1), Expr::Integer(divisor)]),
      sum,
    ])
  })
}

fn rule_parts(rule: &Expr) -> Option<(&Expr, &Expr)> {
  match rule {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => Some((pattern, replacement)),
    Expr::FunctionCall { name, args }
      if (name == "Rule" || name == "RuleDelayed") && args.len() == 2 =>
    {
      Some((&args[0], &args[1]))
    }
    _ => None,
  }
}

/// The symmetry a dense array has: every slot permutation that reproduces
/// it, possibly negated or (for numbers) conjugated.
fn detect_symmetry(flat: &[Expr], dims: &[usize]) -> Symmetry {
  let rank = dims.len();
  if flat.iter().all(is_zero) {
    return Symmetry {
      zero: true,
      ..Symmetry::trivial(rank)
    };
  }
  let equal = |a: &Expr, b: &Expr| {
    crate::evaluator::expr_equal(a, b)
      || (crate::functions::predicate_ast::is_numeric_q(a)
        && crate::functions::predicate_ast::is_numeric_q(b)
        && matches!(
          evaluate_expr_to_expr(&call("Equal", vec![a.clone(), b.clone()])),
          Ok(Expr::Identifier(ref t)) if t == "True"
        ))
  };
  let image = |op: SlotOp| -> Vec<Expr> {
    flat
      .iter()
      .map(|e| {
        evaluate_expr_to_expr(&op.apply(e.clone()))
          .unwrap_or_else(|_| e.clone())
      })
      .collect()
  };
  let negated = image(SlotOp::NEGATE);
  // Conjugation is only recognized among numbers.
  let conjugated = flat
    .iter()
    .all(crate::functions::predicate_ast::is_numeric_q)
    .then(|| image(SlotOp::CONJUGATE));
  let mut candidates: Vec<(SlotOp, &[Expr])> =
    vec![(SlotOp::KEEP, flat), (SlotOp::NEGATE, &negated)];
  if let Some(conjugated) = &conjugated {
    candidates.push((SlotOp::CONJUGATE, conjugated));
  }
  let relation = |perm: &[usize]| {
    if permuted(dims, perm) != dims {
      return None;
    }
    candidates
      .iter()
      .find(|(_, image)| {
        flat.iter().enumerate().all(|(lin, e)| {
          let from = permuted(&linear_to_pos(lin, dims), perm);
          equal(e, &image[pos_to_linear(&from, dims)])
        })
      })
      .map(|(op, _)| (perm.to_vec(), *op))
  };
  // All permutations of up to five slots; the exchanges of two beyond that.
  let generators: Vec<SlotPermutation> = if rank <= 5 {
    permutations_with_parity(rank)
      .iter()
      .filter_map(|(perm, _)| relation(perm))
      .collect()
  } else {
    (0..rank)
      .flat_map(|i| (i + 1..rank).map(move |j| (i, j)))
      .filter_map(|(i, j)| {
        let mut perm: Vec<usize> = (0..rank).collect();
        perm.swap(i, j);
        relation(&perm)
      })
      .collect()
  };
  Symmetry::generated(&generators, rank)
}

/// `TensorSymmetry[t, slots]`, the symmetry under permutations of the given
/// slots alone.
pub fn tensor_symmetry_of_slots_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let stays = || unevaluated("TensorSymmetry", args);
  let dims = match &args[0] {
    Expr::List(_) => tensor_dims(&args[0]),
    _ => None,
  };
  let Some(dims) = dims else {
    return Ok(stays());
  };
  let rank = dims.len();
  let slots: Option<Vec<usize>> = match &args[1] {
    Expr::List(items) => items
      .iter()
      .map(|i| match i {
        Expr::Integer(n) if (1..=rank as i128).contains(n) => Some(*n as usize),
        _ => None,
      })
      .collect(),
    _ => None,
  };
  let slots = slots
    .filter(|s| s.iter().enumerate().all(|(i, slot)| !s[..i].contains(slot)));
  let Some(slots) = slots else {
    use crate::syntax::MessagePiece;
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      MessagePiece::Text(
        "TensorSymmetry::slrank: The second argument, ".to_string(),
      ),
      MessagePiece::Expr(&args[1]),
      MessagePiece::Text(format!(
        ", should be a list of different integers not greater than the \
         tensor rank {rank}."
      )),
    ]));
    return Ok(stays());
  };
  if slots.len() < 2 {
    return Ok(Expr::List(Vec::new().into()));
  }
  if slots.len() == rank {
    return tensor_symmetry_ast(&args[0]);
  }
  Ok(stays())
}

/// `TensorSymmetry[t]`.
pub fn tensor_symmetry_ast(expr: &Expr) -> Result<Expr, InterpreterError> {
  if let Some(array) = Symmetrized::parse(expr) {
    return Ok(array.symmetry.tag());
  }
  if matches!(expr, Expr::FunctionCall { name, args }
    if name == "IdentityMatrix" && args.len() == 1)
  {
    return Ok(call1(
      "Symmetric",
      Expr::List(vec![Expr::Integer(1), Expr::Integer(2)].into()),
    ));
  }
  let nothing = || Expr::List(Vec::new().into());
  let dense = if matches!(expr, Expr::FunctionCall { name, .. }
    if name == "SparseArray")
  {
    evaluate_expr_to_expr(&call1("Normal", expr.clone()))?
  } else {
    expr.clone()
  };
  if !matches!(dense, Expr::List(_)) {
    // A number or string is no tensor of positive rank.
    return Ok(
      if matches!(dense, Expr::String(_))
        || crate::functions::predicate_ast::is_numeric_q(&dense)
      {
        if is_zero_array(&dense) {
          call1("ZeroSymmetric", nothing())
        } else {
          nothing()
        }
      } else {
        call1("TensorSymmetry", expr.clone())
      },
    );
  }
  let Some(dims) = tensor_dims(&dense) else {
    crate::emit_message(
      "TensorSymmetry::rect: Nonrectangular array encountered.",
    );
    return Ok(if is_zero_array(&dense) {
      call1("ZeroSymmetric", nothing())
    } else {
      nothing()
    });
  };
  let symmetry = detect_symmetry(&flatten_tensor(&dense), &dims);
  Ok(if symmetry.zero {
    call1("ZeroSymmetric", nothing())
  } else {
    symmetry.tag()
  })
}

/// Symmetrize[t] / Symmetrize[t, sym] — project the array `t` onto a symmetry,
/// as a `SymmetrizedArray`. Without `sym` the whole tensor is symmetrized.
pub fn symmetrize_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("Symmetrize", args);
  let render =
    |e: &Expr| crate::syntax::format_expr(e, crate::syntax::ExprForm::Output);
  let dense = match Symmetrized::parse(&args[0]) {
    Some(array) => array.dense()?,
    None => args[0].clone(),
  };
  let Some(dims) = tensor_dims(&dense) else {
    if let Expr::List(rows) = &dense {
      crate::emit_message(
        "Symmetrize::rect: Nonrectangular array encountered.",
      );
      if args.len() == 1 {
        crate::emit_message(&crate::syntax::format_message_slots(
          "SymmetrizedArray::rect: Rectangular array or list of rules of \
           homogeneous rank expected instead of {}.",
          &[&dense],
        ));
      }
      // Only the levels at which it is an array have slots.
      let widths: Vec<Option<usize>> = rows
        .iter()
        .map(|r| match r {
          Expr::List(row) => Some(row.len()),
          _ => None,
        })
        .collect();
      let rank = if widths.windows(2).all(|w| w[0] == w[1]) {
        2
      } else {
        1
      };
      if let Some(spec) = args.get(1)
        && let Err(SymmetryError::BeyondRank(slot)) =
          Symmetry::parse(spec, rank)
      {
        crate::emit_message(&format!(
          "Symmetrize::symmrank: Symmetry specification moves index {slot} \
           beyond tensor rank {rank}."
        ));
      }
    }
    return Ok(unevaluated());
  };
  // A scalar has no slots to permute, and no symmetry asks for nothing.
  if dims.is_empty()
    || matches!(args.get(1), Some(Expr::List(none)) if none.is_empty())
  {
    return Ok(args[0].clone());
  }
  let rank = dims.len();
  let symmetry = match args.get(1) {
    None => Ok(Symmetry::named(
      SlotOp::KEEP,
      &(0..rank).collect::<Vec<_>>(),
      rank,
    )),
    Some(spec) => Symmetry::parse(spec, rank),
  };
  let symmetry = match symmetry {
    Ok(symmetry) => symmetry,
    Err(SymmetryError::Invalid) => {
      crate::emit_message(&format!(
        "Symmetrize::symm: Invalid symmetry specification {}.",
        render(args.get(1).unwrap_or(&args[0]))
      ));
      return Ok(unevaluated());
    }
    Err(SymmetryError::BeyondRank(slot)) => {
      crate::emit_message(&format!(
        "Symmetrize::symmrank: Symmetry specification moves index {slot} beyond \
         tensor rank {rank}."
      ));
      return Ok(unevaluated());
    }
  };
  // Permuting two slots only makes sense when they are the same length.
  if !symmetry.fits(&dims) {
    crate::emit_message(&format!(
      "Symmetrize::symmcomp: Symmetry specification {} is incompatible with \
       expression {}.",
      render(&symmetry.tag()),
      render(&Expr::List(
        dims.iter().map(|&d| Expr::Integer(d as i128)).collect()
      ))
    ));
    return Ok(unevaluated());
  }
  Ok(Symmetrized::project(&flatten_tensor(&dense), dims, symmetry)?.to_expr())
}

/// `SymmetrizedArray[data]`, `SymmetrizedArray[data, dims]` and
/// `SymmetrizedArray[data, dims, sym]` for a dense array or a list of
/// `position -> value` rules. A dense array without `sym` keeps the symmetry
/// it has.
pub fn symmetrized_array_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("SymmetrizedArray", args));
  let refuse = |pieces: &[MessagePiece]| {
    crate::emit_message(&format_message_pieces(pieces));
    Ok(crate::functions::unevaluated("SymmetrizedArray", args))
  };
  let text = |s: &str| MessagePiece::Text(s.to_string());
  let data = match args {
    [] => return unevaluated(),
    [Expr::FunctionCall { name, .. }]
      if name == "StructuredArray`StructuredData" =>
    {
      return unevaluated();
    }
    [data, ..] => match data {
      Expr::FunctionCall { name, .. }
        if name == "SparseArray" || name == "SymmetrizedArray" =>
      {
        evaluate_expr_to_expr(&call1("Normal", data.clone()))?
      }
      // A single rule needs no list around it.
      rule if rule_parts(rule).is_some() => {
        Expr::List(vec![rule.clone()].into())
      }
      _ => data.clone(),
    },
  };
  let dims_spec = args
    .get(1)
    .filter(|d| !matches!(d, Expr::Identifier(a) if a == "Automatic"));
  let rules: Option<Vec<(Expr, Expr, Expr)>> = match &data {
    Expr::List(items) if !items.is_empty() => items
      .iter()
      .map(|r| rule_parts(r).map(|(l, v)| (l.clone(), v.clone(), r.clone())))
      .collect(),
    _ => None,
  };

  // Without elements the dimensions alone describe the array.
  let rules = match (&data, dims_spec) {
    (Expr::List(items), Some(_)) if items.is_empty() => Some(Vec::new()),
    _ => rules,
  };

  // Every rule is for a position, or a pattern of one.
  let is_pattern = crate::evaluator::pattern_matching::contains_pattern;
  if let Some(rules) = &rules {
    for (lhs, _, rule) in rules {
      let Expr::List(indices) = lhs else {
        return refuse(&[
          text("SymmetrizedArray::rule1: The rule "),
          MessagePiece::Expr(rule),
          text(" is not of the form indices -> value."),
        ]);
      };
      if indices
        .iter()
        .any(|i| !is_pattern(i) && !matches!(i, Expr::Integer(n) if *n > 0))
      {
        return refuse(&[
          text("SymmetrizedArray::pind: The indices in "),
          MessagePiece::Expr(rule),
          text(" are not all positive."),
        ]);
      }
    }
  }
  let index = |e: &Expr| match e {
    Expr::Integer(n) => usize::try_from(*n).ok(),
    _ => None,
  };
  // The dimensions the data itself has or needs.
  let own_dims: Vec<usize> = match &rules {
    // Any dimensions fit; a single number `d` stands for `d` of them.
    Some(rules) if rules.is_empty() => {
      vec![
        0;
        match dims_spec {
          Some(Expr::List(items)) => items.len(),
          Some(single) => index(single).unwrap_or(0),
          None => 0,
        }
      ]
    }
    Some(rules) => {
      let Some(Expr::List(first)) = rules.first().map(|(l, _, _)| l) else {
        return unevaluated();
      };
      let rank = first.len();
      for (lhs, _, rule) in rules {
        if !matches!(lhs, Expr::List(l) if l.len() == rank) {
          return refuse(&[
            text("SymmetrizedArray::posr: The left-hand side of "),
            MessagePiece::Expr(rule),
            text(" in "),
            MessagePiece::Expr(&data),
            text(&format!(
              " is not a position or a pattern that will match the position \
               of an element in an array with depth {rank}."
            )),
          ]);
        }
      }
      (0..rank)
        .map(|slot| {
          rules
            .iter()
            .filter_map(|(l, _, _)| match l {
              Expr::List(l) => index(&l[slot]),
              _ => None,
            })
            .max()
            .unwrap_or(1)
        })
        .collect()
    }
    None => match tensor_dims(&data) {
      Some(dims) => dims,
      None => return unevaluated(),
    },
  };
  let rank = own_dims.len();
  let dims: Vec<usize> = match dims_spec {
    None => own_dims.clone(),
    Some(spec) => {
      let given = match spec {
        Expr::List(items) => items
          .iter()
          .map(|d| index(d).filter(|&d| d > 0))
          .collect::<Option<Vec<_>>>(),
        // With rules one number `d` stands for `d` dimensions of `d`.
        single => index(single)
          .filter(|&d| d > 0)
          .map(|d| vec![d; if rules.is_some() { d } else { rank }]),
      };
      let Some(given) = given else {
        return refuse(&[
          text("SymmetrizedArray::pdims: The dimensions "),
          MessagePiece::Expr(spec),
          text(" are not given as a list of positive machine integers."),
        ]);
      };
      if given.len() != rank {
        return refuse(&[
          text("SymmetrizedArray::drnk: The requested dimensions, "),
          MessagePiece::Expr(&Expr::List(
            given.iter().map(|&d| Expr::Integer(d as i128)).collect(),
          )),
          text(&format!(
            ", have length inconsistent with the tensor rank ({rank}) of the \
             input."
          )),
        ]);
      }
      if given.iter().zip(&own_dims).any(|(g, o)| g < o) {
        return refuse(&[
          text("SymmetrizedArray::idims: The requested dimensions, "),
          MessagePiece::Expr(spec),
          text(", are incompatible with the first argument of "),
          MessagePiece::Expr(&args[0]),
          text("."),
        ]);
      }
      given
    }
  };
  // A scalar is its own array, and so is one without elements.
  if rank == 0 {
    return Ok(data);
  }
  if dims == [0] {
    return refuse(&[
      text(
        "SymmetrizedArray::exdims: Dimensions of array cannot be determined \
         from ",
      ),
      MessagePiece::Expr(&data),
      text("."),
    ]);
  }
  if dims.contains(&0) {
    return Ok(data);
  }

  let symmetry = match args.get(2) {
    None => None,
    Some(spec) => {
      let incompatible = |shown: &Expr| {
        refuse(&[
          text("SymmetrizedArray::symmdims: Symmetry specification "),
          MessagePiece::Expr(shown),
          text(" is incompatible with dimensions "),
          MessagePiece::Expr(&Expr::List(
            dims.iter().map(|&d| Expr::Integer(d as i128)).collect(),
          )),
          text("."),
        ])
      };
      match Symmetry::parse(spec, rank) {
        Ok(symmetry) if symmetry.fits(&dims) => Some(symmetry),
        Ok(_) | Err(SymmetryError::BeyondRank(_)) => {
          return incompatible(spec);
        }
        Err(SymmetryError::Invalid) => {
          return refuse(&[
            text("SymmetrizedArray::symm: Invalid symmetry specification "),
            MessagePiece::Expr(spec),
            text("."),
          ]);
        }
      }
    }
  };

  let Some(rules) = rules else {
    // A dense array, padded with zeros up to the dimensions asked for.
    let own = flatten_tensor(&data);
    let flat: Vec<Expr> = if dims == own_dims {
      own
    } else {
      (0..dims.iter().product())
        .map(|lin| {
          let pos = linear_to_pos(lin, &dims);
          if pos.iter().zip(&own_dims).all(|(p, d)| p < d) {
            own[pos_to_linear(&pos, &own_dims)].clone()
          } else {
            Expr::Integer(0)
          }
        })
        .collect()
    };
    let symmetry = symmetry.unwrap_or_else(|| detect_symmetry(&flat, &dims));
    return Ok(Symmetrized::project(&flat, dims, symmetry)?.to_expr());
  };

  // Rules that give the same entry, directly or by symmetry, are averaged.
  let symmetry = symmetry.unwrap_or_else(|| Symmetry::trivial(rank));
  let mut given: std::collections::BTreeMap<Vec<usize>, Vec<Expr>> =
    std::collections::BTreeMap::new();
  for (lhs, value, rule) in &rules {
    let Expr::List(indices) = lhs else {
      return unevaluated();
    };
    let positions: Vec<Vec<usize>> = if indices.iter().any(is_pattern) {
      (0..dims.iter().product())
        .map(|lin| linear_to_pos(lin, &dims))
        .collect()
    } else {
      vec![indices.iter().filter_map(index).map(|i| i - 1).collect()]
    };
    let patterned = indices.iter().any(is_pattern);
    for pos in positions {
      let value = if patterned {
        let at = position_expr(&pos);
        let replaced = evaluate_expr_to_expr(&call(
          "Replace",
          vec![at.clone(), rule.clone()],
        ))?;
        if crate::evaluator::expr_equal(&replaced, &at) {
          continue;
        }
        replaced
      } else {
        value.clone()
      };
      if symmetry.vanishes(&pos) {
        if !is_zero(&value) {
          crate::emit_message(&format_message_pieces(&[
            text("SymmetrizedArray::symmval0: The value of rule "),
            MessagePiece::Expr(rule),
            text(" must be zero by symmetry."),
          ]));
        }
        continue;
      }
      let (canonical, op) = symmetry.canonical(&pos);
      given.entry(canonical).or_default().push(op.apply(value));
    }
  }
  let mut entries = std::collections::BTreeMap::new();
  for (pos, terms) in given {
    let value = average(terms)?;
    if !is_zero(&value) {
      entries.insert(pos, value);
    }
  }
  Ok(
    Symmetrized {
      dims,
      entries,
      symmetry,
    }
    .to_expr(),
  )
}

/// `SymmetrizedArrayRules[array]`: the stored entries of a symmetrized array,
/// all rules of any other one.
pub fn symmetrized_array_rules_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if let Some(array) = Symmetrized::parse(&args[0]) {
    let blank = || call("Blank", Vec::new());
    let mut rules = array.rules();
    rules.push(call(
      "Rule",
      vec![
        Expr::List(
          array
            .dims
            .iter()
            .map(|_| blank())
            .collect::<Vec<_>>()
            .into(),
        ),
        Expr::Integer(0),
      ],
    ));
    return evaluate_expr_to_expr(&Expr::List(rules.into()));
  }
  let is_array = match &args[0] {
    Expr::List(_) => tensor_dims(&args[0]).is_some(),
    Expr::FunctionCall { name, .. } => name == "SparseArray",
    _ => false,
  };
  if !is_array {
    crate::emit_message(
      "SymmetrizedArrayRules::rect: Nonrectangular array encountered.",
    );
    return Ok(unevaluated("SymmetrizedArrayRules", args));
  }
  crate::evaluator::evaluate_function_call_ast("ArrayRules", args)
}

/// Whether `e` is a `SymmetrizedArray` in its stored form.
pub(super) fn is_symmetrized_array(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, args }
    if name == "SymmetrizedArray"
      && matches!(&args[..], [Expr::FunctionCall { name: sd, .. }]
        if sd == "StructuredArray`StructuredData"))
}

/// The dense array a `SymmetrizedArray` stands for.
pub(super) fn symmetrized_array_to_dense(e: &Expr) -> Option<Expr> {
  Symmetrized::parse(e)?.dense().ok()
}

/// `array[[i, j, …]]` with integers and `All`: an element or a smaller
/// symmetrized array; a list or span first gives the list of such parts.
/// `None` for indices that are left to the dense array.
pub fn symmetrized_array_part(
  e: &Expr,
  indices: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let array = Symmetrized::parse(e)?;
  if indices.is_empty() || indices.len() > array.dims.len() {
    return None;
  }
  let resolve = |index: &Expr, dim: usize| -> Option<Option<usize>> {
    match index {
      Expr::Identifier(all) if all == "All" => Some(None),
      Expr::Integer(i) => {
        let dim = dim as i128;
        let at = if *i > 0 { i - 1 } else { dim + i };
        (*i != 0 && (0..dim).contains(&at)).then_some(Some(at as usize))
      }
      _ => None,
    }
  };
  if matches!(&indices[0], Expr::List(_))
    || matches!(&indices[0], Expr::FunctionCall { name, .. } if name == "Span")
  {
    let positions: Vec<Expr> =
      (1..=array.dims[0] as i128).map(Expr::Integer).collect();
    let taken = crate::evaluator::part_extraction::extract_part_ast(
      &Expr::List(positions.into()),
      &indices[0],
    );
    let Ok(Expr::List(ref taken)) = taken else {
      return None;
    };
    let mut parts = Vec::with_capacity(taken.len());
    for at in taken {
      let mut each = indices.to_vec();
      each[0] = at.clone();
      match symmetrized_array_part(e, &each)? {
        Ok(part) => parts.push(part),
        Err(err) => return Some(Err(err)),
      }
    }
    return Some(Ok(Expr::List(parts.into())));
  }
  let resolved: Vec<Option<usize>> = indices
    .iter()
    .zip(&array.dims)
    .map(|(i, &d)| resolve(i, d))
    .collect::<Option<_>>()?;
  if resolved.iter().all(Option::is_none) {
    return Some(Ok(e.clone()));
  }
  Some(array.part(&resolved))
}

/// The value of `array["property"]`.
pub fn symmetrized_array_property(e: &Expr, property: &str) -> Option<Expr> {
  let array = Symmetrized::parse(e)?;
  match property {
    "Symmetry" => Some(array.symmetry.tag()),
    "Dimensions" => Some(Expr::List(
      array
        .dims
        .iter()
        .map(|&d| Expr::Integer(d as i128))
        .collect(),
    )),
    "ArrayRules" => symmetrized_array_rules_ast(std::slice::from_ref(e)).ok(),
    "Properties" => Some(Expr::List(
      [
        "ArrayRules",
        "Symmetry",
        "Properties",
        "Structure",
        "StructuredData",
        "StructuredAlgorithms",
        "Summary",
      ]
      .iter()
      .map(|p| str_expr(p))
      .collect::<Vec<_>>()
      .into(),
    )),
    "Structure" => Some(id_expr("SymmetrizedArray")),
    _ => None,
  }
}

/// The operations that keep a `SymmetrizedArray` structured, or work on its
/// parts. `None` leaves the call to the dense array.
pub(super) fn symmetrized_array_call(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let array = args.first().and_then(Symmetrized::parse);
  match (name, &array, args) {
    ("Times", _, _) => {
      let at = args.iter().position(is_symmetrized_array)?;
      let array = Symmetrized::parse(&args[at])?;
      let factors: Vec<Expr> = args
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != at)
        .map(|(_, f)| f.clone())
        .collect();
      if factors.iter().any(|f| {
        matches!(f, Expr::List(_) | Expr::Association(_))
          || is_structured_matrix(f)
          || matches!(f, Expr::FunctionCall { name, .. }
            if name == "SparseArray" || name == "NumericArray")
      }) {
        return None;
      }
      let factor = times(factors);
      let mut symmetry = array.symmetry.clone();
      if symmetry.group.iter().any(|(_, op)| op.conjugate) {
        // A real factor keeps a conjugating symmetry, an imaginary one
        // exchanges Hermitian and Antihermitian.
        let part =
          |head: &str| evaluate_expr_to_expr(&call1(head, factor.clone())).ok();
        if !crate::functions::predicate_ast::is_numeric_q(&factor) {
          return None;
        }
        if part("Im").is_some_and(|im| is_zero(&im)) {
        } else if part("Re").is_some_and(|re| is_zero(&re)) {
          for (_, op) in &mut symmetry.group {
            op.negate = op.negate != op.conjugate;
          }
        } else {
          return None;
        }
      }
      Some(
        array
          .map_entries(symmetry, |e| times2(factor.clone(), e.clone()))
          .map(|a| a.to_expr()),
      )
    }
    ("Plus", _, _) => {
      let arrays: Vec<Symmetrized> = args
        .iter()
        .map(Symmetrized::parse)
        .collect::<Option<Vec<_>>>()?;
      let (first, rest) = arrays.split_first()?;
      let tag = first.symmetry.tag();
      if rest.iter().any(|a| {
        a.dims != first.dims
          || !crate::evaluator::expr_equal(&a.symmetry.tag(), &tag)
      }) {
        return None;
      }
      let mut sums: std::collections::BTreeMap<Vec<usize>, Expr> =
        first.entries.clone();
      for array in rest {
        for (pos, value) in &array.entries {
          let sum = match sums.remove(pos) {
            Some(sum) => plus2(sum, value.clone()),
            None => value.clone(),
          };
          sums.insert(pos.clone(), sum);
        }
      }
      let sum = Symmetrized {
        entries: sums,
        ..first.clone()
      };
      Some(
        sum
          .map_entries(first.symmetry.clone(), Expr::clone)
          .map(|a| a.to_expr()),
      )
    }
    ("Transpose" | "ConjugateTranspose", Some(array), [_, spec @ ..]) => {
      let rank = array.dims.len();
      let to: Vec<usize> = match spec {
        [] if rank >= 2 => {
          let mut to: Vec<usize> = (0..rank).collect();
          to.swap(0, 1);
          to
        }
        [Expr::List(items)] => {
          let mut to: Vec<usize> = items
            .iter()
            .map(|i| match i {
              Expr::Integer(i) if *i >= 1 && *i <= rank as i128 => {
                Some(*i as usize - 1)
              }
              _ => None,
            })
            .collect::<Option<_>>()?;
          to.extend(to.len()..rank);
          let mut sorted = to.clone();
          sorted.sort_unstable();
          if !sorted.into_iter().eq(0..rank) {
            return None;
          }
          to
        }
        _ => return None,
      };
      let conjugated = if name == "ConjugateTranspose" {
        array.map_entries(array.symmetry.clone(), |e| {
          call1("Conjugate", e.clone())
        })
      } else {
        Ok(array.clone())
      };
      Some(conjugated.and_then(|a| a.transposed(&to)))
    }
    (
      "N" | "Chop" | "Simplify" | "FullSimplify" | "Together",
      Some(array),
      [_, rest @ ..],
    ) => Some(
      array
        .map_entries(array.symmetry.clone(), |e| {
          let mut each = vec![e.clone()];
          each.extend(rest.iter().cloned());
          call(name, each)
        })
        .map(|a| a.to_expr()),
    ),
    ("TensorProduct", _, _) => {
      let factors: Vec<(Vec<Expr>, Vec<usize>, Symmetry)> = args
        .iter()
        .map(|a| match Symmetrized::parse(a) {
          Some(array) => {
            let flat = array.flat().ok()?;
            Some((flat, array.dims, array.symmetry))
          }
          None => match dense_with_dims(a) {
            Some((flat, dims)) => {
              let rank = dims.len();
              Some((flat, dims, Symmetry::trivial(rank)))
            }
            None => crate::functions::predicate_ast::is_numeric_q(a)
              .then(|| (vec![a.clone()], Vec::new(), Symmetry::trivial(0))),
          },
        })
        .collect::<Option<_>>()?;
      let rank = factors.iter().map(|(_, dims, _)| dims.len()).sum();
      let mut dims = Vec::with_capacity(rank);
      let mut flat = vec![Expr::Integer(1)];
      let mut generators: Vec<SlotPermutation> = Vec::new();
      for (elements, factor_dims, symmetry) in factors {
        let offset = dims.len();
        dims.extend(factor_dims);
        generators.extend(symmetry.group.into_iter().map(|(perm, op)| {
          let mut full: Vec<usize> = (0..rank).collect();
          for (k, to) in perm.into_iter().enumerate() {
            full[offset + k] = offset + to;
          }
          (full, op)
        }));
        let products: Result<Vec<Expr>, _> = flat
          .iter()
          .flat_map(|a| elements.iter().map(move |b| (a, b)))
          .map(|(a, b)| evaluate_expr_to_expr(&times2(a.clone(), b.clone())))
          .collect();
        flat = match products {
          Ok(products) => products,
          Err(e) => return Some(Err(e)),
        };
      }
      let symmetry = Symmetry::generated(&generators, rank);
      Some(Ok(
        Symmetrized::from_symmetric(&flat, dims, symmetry).to_expr(),
      ))
    }
    ("Flatten", Some(array), [_]) => Some(array.flat().map(|flat| {
      let dims = vec![flat.len()];
      Symmetrized::from_symmetric(&flat, dims, Symmetry::trivial(1)).to_expr()
    })),
    ("First", Some(array), [_]) => Some(array.part(&[Some(0)])),
    ("Last", Some(array), [_]) => Some(array.part(&[Some(array.dims[0] - 1)])),
    ("Take" | "Drop" | "Rest" | "Most", Some(array), [_, rest @ ..]) => {
      Some(array.parts().and_then(|parts| {
        let mut on_parts = vec![Expr::List(parts.into())];
        on_parts.extend(rest.iter().cloned());
        crate::evaluator::evaluate_function_call_ast(name, &on_parts)
      }))
    }
    ("Map", _, [f, array]) => {
      let parts = Symmetrized::parse(array)?.parts();
      Some(parts.and_then(|parts| {
        crate::evaluator::evaluate_function_call_ast(
          name,
          &[f.clone(), Expr::List(parts.into())],
        )
      }))
    }
    _ => None,
  }
}

/// A `SymmetrizedArray` with `f` applied to its entries; `None` for anything
/// else.
pub fn map_symmetrized_array(
  e: &Expr,
  f: impl Fn(&Expr) -> Result<Expr, InterpreterError>,
) -> Option<Result<Expr, InterpreterError>> {
  let array = Symmetrized::parse(e)?;
  let mut entries = std::collections::BTreeMap::new();
  for (pos, value) in &array.entries {
    match f(value) {
      Ok(value) if is_zero(&value) => {}
      Ok(value) => {
        entries.insert(pos.clone(), value);
      }
      Err(e) => return Some(Err(e)),
    }
  }
  Some(Ok(Symmetrized { entries, ..array }.to_expr()))
}

/// The parts of a `SymmetrizedArray` at the first level.
pub(super) fn symmetrized_array_parts(e: &Expr) -> Option<Vec<Expr>> {
  Symmetrized::parse(e)?.parts().ok()
}

/// The dense array `e` stands for, with its dimensions; `None` for anything
/// that is no rectangular array.
fn dense_with_dims(e: &Expr) -> Option<(Vec<Expr>, Vec<usize>)> {
  let dense = if list_helpers_ast::is_sparse_array_object(e) {
    evaluate_expr_to_expr(&call1("Normal", e.clone())).ok()?
  } else if is_structured_matrix(e) {
    structured_matrix_to_dense(e)?
  } else {
    e.clone()
  };
  let Expr::List(_) = &dense else {
    return None;
  };
  let dims = tensor_dims(&dense)?;
  Some((flatten_tensor(&dense), dims))
}

/// Refuse a fully antisymmetric tensor over so many slots that its group
/// alone would not fit into memory.
fn reserve_antisymmetric(rank: usize) -> Result<(), InterpreterError> {
  let bytes = (1..=rank as u128)
    .try_fold(1u128, u128::checked_mul)
    .unwrap_or(u128::MAX)
    .saturating_mul(
      (rank as u128 + 4) * std::mem::size_of::<usize>() as u128 * 2,
    );
  crate::evaluator::reserve_memory(bytes)
}

fn is_odd(sequence: &[usize]) -> bool {
  let inversions = (0..sequence.len())
    .flat_map(|i| (i + 1..sequence.len()).map(move |j| (i, j)))
    .filter(|&(i, j)| sequence[i] > sequence[j])
    .count();
  inversions % 2 == 1
}

/// The increasing index tuples of length `k` below `n`, in order.
fn increasing(n: usize, k: usize) -> Vec<Vec<usize>> {
  let mut out = Vec::new();
  let mut at: Vec<usize> = (0..k).collect();
  if k > n {
    return out;
  }
  loop {
    out.push(at.clone());
    let Some(i) = (0..k).rev().find(|&i| at[i] < n - k + i) else {
      return out;
    };
    at[i] += 1;
    for j in i + 1..k {
      at[j] = at[j - 1] + 1;
    }
  }
}

/// `LeviCivitaTensor[n, SymmetrizedArray]`.
pub fn levi_civita_tensor_symmetrized_ast(
  n: usize,
) -> Result<Expr, InterpreterError> {
  reserve_antisymmetric(n)?;
  let slots: Vec<usize> = (0..n).collect();
  Ok(
    Symmetrized {
      dims: vec![n; n],
      entries: [(slots.clone(), Expr::Integer(1))].into(),
      symmetry: Symmetry::named(SlotOp::NEGATE, &slots, n),
    }
    .to_expr(),
  )
}

/// Contract `slots` of a tensor with the first slots of the Levi-Civita
/// tensor in `n` dimensions and divide by `divisor`. The slots of the
/// Levi-Civita tensor that are left come first in the result, those of the
/// tensor after them; without any slot left it is a scalar.
fn levi_civita_contraction(
  flat: &[Expr],
  dims: &[usize],
  slots: &[usize],
  n: usize,
  divisor: i128,
) -> Result<Expr, InterpreterError> {
  let left = n - slots.len();
  reserve_antisymmetric(left.max(slots.len()))?;
  let free: Vec<usize> =
    (0..dims.len()).filter(|s| !slots.contains(s)).collect();
  let free_dims: Vec<usize> = free.iter().map(|&s| dims[s]).collect();
  let perms = permutations_with_parity(slots.len());
  let mut entries = std::collections::BTreeMap::new();
  for outer in increasing(n, left) {
    let inner: Vec<usize> = (0..n).filter(|i| !outer.contains(i)).collect();
    let odd = is_odd(&[&inner[..], &outer[..]].concat());
    for lin in 0..free_dims.iter().product() {
      let rest = linear_to_pos(lin, &free_dims);
      let mut pos = vec![0; dims.len()];
      for (&slot, &i) in free.iter().zip(&rest) {
        pos[slot] = i;
      }
      let terms: Vec<Expr> = perms
        .iter()
        .map(|(perm, perm_odd)| {
          for (&slot, &k) in slots.iter().zip(perm) {
            pos[slot] = inner[k];
          }
          let term = flat[pos_to_linear(&pos, dims)].clone();
          if odd == *perm_odd { term } else { neg(term) }
        })
        .collect();
      let value = scaled_sum(terms, divisor)?;
      if free.is_empty() && left == 0 {
        return Ok(value);
      }
      if !is_zero(&value) {
        entries.insert([&outer[..], &rest[..]].concat(), value);
      }
    }
  }
  let rank = left + free.len();
  let outer_slots: Vec<usize> = (0..left).collect();
  Ok(
    Symmetrized {
      dims: [&vec![n; left][..], &free_dims[..]].concat(),
      entries,
      symmetry: Symmetry::named(SlotOp::NEGATE, &outer_slots, rank),
    }
    .to_expr(),
  )
}

/// The curl in `n` dimensions from the gradient `D[t[[i, …]], x_j]`, given
/// flat with the index `j` of the variable first.
pub fn curl_of_gradient(
  gradient: &[Expr],
  rank: usize,
  n: usize,
) -> Result<Expr, InterpreterError> {
  let slots: Vec<usize> = (0..rank).collect();
  let divisor = (1..rank as i128).product();
  levi_civita_contraction(gradient, &vec![n; rank], &slots, n, divisor)
}

/// `HodgeDual[t]`, `HodgeDual[t, n]` and `HodgeDual[t, n, slots]`.
pub fn hodge_dual_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let original = || unevaluated("HodgeDual", args);
  let refuse = |pieces: &[MessagePiece]| {
    crate::emit_message(&format_message_pieces(pieces));
    Ok(original())
  };
  let numeric = crate::functions::predicate_ast::is_numeric_q(&args[0]);
  let (flat, dims) = match dense_with_dims(&args[0]) {
    Some(array) => array,
    None if numeric => (vec![args[0].clone()], Vec::new()),
    None => return Ok(original()),
  };
  let n = match args.get(1) {
    None => match dims.split_first() {
      None => {
        return refuse(&[MessagePiece::Text(
          "HodgeDual::dualdim: Cannot determine dualization dimension."
            .to_string(),
        )]);
      }
      Some((&first, rest)) if rest.iter().all(|&d| d == first) => first,
      Some(_) => return Ok(original()),
    },
    Some(Expr::Integer(n)) if *n >= 1 => match usize::try_from(*n) {
      Ok(n) => n,
      Err(_) => return Ok(original()),
    },
    Some(n)
      if crate::functions::predicate_ast::is_numeric_q(n)
        && !matches!(n, Expr::Integer(0)) =>
    {
      return refuse(&[
        MessagePiece::Text(
          "HodgeDual::nodim: Invalid dimension specification ".to_string(),
        ),
        MessagePiece::Expr(n),
        MessagePiece::Text(".".to_string()),
      ]);
    }
    Some(_) => return Ok(original()),
  };
  let slots: Vec<usize> = match args.get(2) {
    None => (0..dims.len()).filter(|&s| dims[s] == n).collect(),
    Some(spec) => {
      let given: Option<Vec<usize>> = match spec {
        Expr::List(items) => items
          .iter()
          .map(|i| match i {
            Expr::Integer(i) if *i >= 1 && i64::try_from(*i).is_ok() => {
              usize::try_from(*i).ok()
            }
            _ => None,
          })
          .collect(),
        _ => None,
      };
      let Some(mut given) = given else {
        return refuse(&[
          MessagePiece::Text(
            "HodgeDual::pmints: Expected a list of positive machine-sized \
             integers instead of "
              .to_string(),
          ),
          MessagePiece::Expr(spec),
          MessagePiece::Text(".".to_string()),
        ]);
      };
      let count = given.len();
      given.sort_unstable();
      given.dedup();
      if given.len() != count {
        return refuse(&[
          MessagePiece::Text(
            "HodgeDual::hodgerep: Hodge dualization slots ".to_string(),
          ),
          MessagePiece::Expr(spec),
          MessagePiece::Text(" contain repeated integers.".to_string()),
        ]);
      }
      if given.last().is_some_and(|&s| s > dims.len()) {
        return refuse(&[
          MessagePiece::Text(
            "HodgeDual::hodgerank: Cannot take Hodge dual in slots "
              .to_string(),
          ),
          MessagePiece::Expr(spec),
          MessagePiece::Text(format!(" of a tensor of rank {}.", dims.len())),
        ]);
      }
      if given.iter().any(|&s| dims[s - 1] != n) {
        return Ok(original());
      }
      given.into_iter().map(|s| s - 1).collect()
    }
  };
  if slots.len() > n {
    return refuse(&[MessagePiece::Text(format!(
      "HodgeDual::hodgedim: Cannot take Hodge dual in {} slots in dimension \
       {n}.",
      slots.len()
    ))]);
  }
  if matches!(&args[0], Expr::Integer(0)) {
    return Ok(args[0].clone());
  }
  let divisor = (1..=slots.len() as i128).product();
  levi_civita_contraction(&flat, &dims, &slots, n, divisor)
}

/// Whether an argument of `TensorWedge` has no tensor indices: a number, a
/// sum with one, or an inactive function of numbers.
fn is_scalar_factor(e: &Expr) -> bool {
  use crate::functions::predicate_ast::is_numeric_q;
  is_numeric_q(e)
    || matches!(e, Expr::FunctionCall { name, args } if name == "Plus"
      && args.iter().any(is_scalar_factor))
    || matches!(e, Expr::CurriedCall { func, args }
      if matches!(func.as_ref(), Expr::FunctionCall { name, .. }
        if name == "Inactive")
        && args.iter().all(is_numeric_q))
}

/// `TensorWedge` of arguments that hold symbols, with its scalar factors in
/// front.
fn wedge_without_scalars(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let mut scalars = Vec::new();
  let mut tensors = Vec::new();
  let mut removed = 0;
  for arg in args {
    if is_scalar_factor(arg) {
      scalars.push(arg.clone());
      removed += 1;
      continue;
    }
    let (numbers, rest): (Vec<Expr>, Vec<Expr>) =
      crate::functions::polynomial_ast::collect_multiplicative_factors(arg)
        .into_iter()
        .partition(is_scalar_factor);
    if numbers.is_empty() || rest.is_empty() {
      tensors.push(arg.clone());
    } else {
      scalars.extend(numbers);
      tensors.push(crate::evaluator::evaluate_expr_to_expr(&times(rest))?);
    }
  }
  if scalars.is_empty() || args.len() == 1 {
    return Ok(unevaluated("TensorWedge", args));
  }
  if scalars.iter().any(|s| matches!(s, Expr::Integer(0))) {
    return Ok(Expr::Integer(0));
  }
  if tensors.is_empty() {
    crate::emit_message(&format_message_pieces(&[MessagePiece::Text(
      "TensorWedge::wedgea: Cannot take wedge product of arrays with \
       different dimensions {}, respectively."
        .to_string(),
    )]));
    return Ok(unevaluated("TensorWedge", args));
  }
  // (A lone factor beside a single number stands bare.)
  scalars.push(if removed == 1 && tensors.len() == 1 {
    tensors.remove(0)
  } else {
    call("TensorWedge", tensors)
  });
  crate::evaluator::evaluate_expr_to_expr(&times(scalars))
}

/// `TensorWedge[t1, t2, …]`: the antisymmetrized product of arrays over the
/// same space, times any numbers among the factors.
pub fn tensor_wedge_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // The empty product is 1.
  if args.is_empty() {
    return Ok(Expr::Integer(1));
  }
  let mut scalars = Vec::new();
  let mut arrays = Vec::new();
  for arg in args {
    if let Some(array) = dense_with_dims(arg) {
      arrays.push(array);
    } else if crate::functions::predicate_ast::is_numeric_q(arg) {
      scalars.push(arg.clone());
    } else {
      // A symbol may stand for any tensor.
      return wedge_without_scalars(args);
    }
  }
  if arrays.is_empty() && args.len() == 1 {
    return Ok(unevaluated("TensorWedge", args));
  }
  let dim_list = |dims: &[usize]| {
    Expr::List(dims.iter().map(|&d| Expr::Integer(d as i128)).collect())
  };
  let n = arrays.first().map_or(0, |(_, dims)| dims[0]);
  if arrays.is_empty()
    || arrays.iter().any(|(_, dims)| dims.iter().any(|&d| d != n))
  {
    if args.len() == 1 {
      return Ok(unevaluated("TensorWedge", args));
    }
    // Listed one after the other, each in a list of its own when one of the
    // arrays is empty.
    let dims = if arrays.iter().any(|(_, dims)| dims.contains(&0)) {
      Expr::List(arrays.iter().map(|(_, dims)| dim_list(dims)).collect())
    } else {
      dim_list(
        &arrays
          .iter()
          .flat_map(|(_, dims)| dims.iter().copied())
          .collect::<Vec<_>>(),
      )
    };
    crate::emit_message(&format_message_pieces(&[
      MessagePiece::Text(
        "TensorWedge::wedgea: Cannot take wedge product of arrays with \
         different dimensions "
          .to_string(),
      ),
      MessagePiece::Expr(&dims),
      MessagePiece::Text(", respectively.".to_string()),
    ]));
    return Ok(unevaluated("TensorWedge", args));
  }
  if n == 0 {
    return Ok(Expr::List(Vec::new().into()));
  }
  if scalars.iter().any(|s| matches!(s, Expr::Integer(0))) {
    return Ok(Expr::Integer(0));
  }
  let rank = arrays.iter().map(|(_, dims)| dims.len()).sum();
  reserve_antisymmetric(rank)?;

  // The products that make up the entry at each increasing position: every
  // way of sharing its indices out among the factors.
  type Products = Vec<(bool, Vec<Expr>)>;
  let mut products: std::collections::BTreeMap<Vec<usize>, Products> =
    [(Vec::new(), vec![(false, scalars)])].into();
  // Past the dimension some index repeats, and nothing is left.
  if rank > n {
    products.clear();
  }
  for (flat, dims) in arrays.into_iter().filter(|_| rank <= n) {
    let slots: Vec<usize> = (0..dims.len()).collect();
    let symmetry = Symmetry::named(SlotOp::NEGATE, &slots, dims.len());
    let factor = Symmetrized::project(&flat, dims, symmetry)?;
    let mut next: std::collections::BTreeMap<Vec<usize>, Products> =
      std::collections::BTreeMap::new();
    for (at, terms) in &products {
      for (by, value) in &factor.entries {
        if by.iter().any(|i| at.contains(i)) {
          continue;
        }
        let joined = [&at[..], &by[..]].concat();
        let odd = is_odd(&joined);
        let mut sorted = joined;
        sorted.sort_unstable();
        next.entry(sorted).or_default().extend(terms.iter().map(
          |(negative, factors)| {
            let mut factors = factors.clone();
            factors.push(value.clone());
            (*negative != odd, factors)
          },
        ));
      }
    }
    products = next;
  }
  let mut entries = std::collections::BTreeMap::new();
  for (pos, terms) in products {
    let terms = terms
      .into_iter()
      .map(|(negative, mut factors)| {
        if negative {
          factors.insert(0, Expr::Integer(-1));
        }
        times(factors)
      })
      .collect();
    let value = evaluate_expr_to_expr(&plus(terms))?;
    if !is_zero(&value) {
      entries.insert(pos, value);
    }
  }
  let slots: Vec<usize> = (0..rank).collect();
  Ok(
    Symmetrized {
      dims: vec![n; rank],
      entries,
      symmetry: Symmetry::named(SlotOp::NEGATE, &slots, rank),
    }
    .to_expr(),
  )
}

/// Whether a (possibly ragged) array holds nothing but zeros.
fn is_zero_array(e: &Expr) -> bool {
  match e {
    Expr::List(items) => items.iter().all(is_zero_array),
    Expr::Integer(0) => true,
    Expr::Real(r) => *r == 0.0,
    _ => false,
  }
}
