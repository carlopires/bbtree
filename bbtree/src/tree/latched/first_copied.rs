//! The first entry of a range of a latched tree, read without latching its
//! leaf, for keys and values that are copies of their bytes: `Copy`, and
//! owning nothing. A seek: what a versioned read does many times a query,
//! "the first entry at or after this key", into the leaves every thread is
//! reading. As a lookup copies one value unlatched (`lookup.rs`, D57), a
//! copied first places the range's start among a leaf's keys, reads the
//! entries that may be the first, one at a time with the version checked
//! after each, and settles among the copies: a binary search among the keys
//! whose inline keys tie with the bound's.
//!
//! - **Placed by the inline keys**, as a latched search is (D18): the keys
//!   whose inline keys sort below the bound's are before it, those above are
//!   past it, and the few that tie are compared in full, on copies. Tied
//!   separators during descent are likewise compared on version-validated
//!   copies (`CopiedSeparator`), since `K: Copy` owns nothing.
//! - **Into the next leaf when past the last key.** If the bound sorts past
//!   every key in the descent's leaf (as happens when a versioned bound sorts
//!   just before the next leaf's head separator), the seeker walks down the
//!   nearest ancestor's next edge optimistically and reads that leaf's head,
//!   checking every version along the way. A bound past the rightmost leaf
//!   returns `None` unlatched; one before every key's shared prefix reads the
//!   leftmost leaf's first entry unlatched. An unbounded start or a concurrent
//!   change sends the read the latched way (`scan.rs`).
//!
//! No latch is taken on this path, so seekers write nothing to the leaves
//! they read (`design/09-concurrency.md`, principle 3).

use core::borrow::Borrow;
use core::cmp::Ordering as KeyOrdering;
use core::ops::{Bound, ControlFlow, RangeBounds};

use super::super::node::Node;
use super::super::node::inline_keys::SearchKey;
use super::super::node::internal::Internal;
use super::super::node::latch::{Latched, Version};
use super::super::node::optimistic::CopiedSeparator;
use super::LatchedTree;
use super::descent::{HeldLeaf, Optimistic, PathLevel, TreePath};
use crate::strategy::InlineKeyStrategy;

impl<K: Copy, V: Copy, S: InlineKeyStrategy<K>> LatchedTree<K, V, S> {
    /// A copy of the first entry whose key lies between `start` and `end`,
    /// in key order, without latching its leaf where its version holds
    /// (module documentation). `None` if no key does.
    pub(crate) fn first_copied<Q>(&self, start: Bound<&Q>, end: Bound<&Q>) -> Option<(K, V)>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.root_page()?;
        let key = match start {
            Bound::Unbounded => return self.first_latched(start, end),
            Bound::Included(key) | Bound::Excluded(key) => SearchKey::new(key),
        };
        let mut path = TreePath::new();
        let (held, at_separator) =
            match self.descend_with::<Q, Optimistic, CopiedSeparator, _>(&key, &mut path) {
                Ok(at) => at,
                // The bound lacks what every key shares and sorts before them
                // all: the first entry is the tree's first, read unlatched from
                // the leftmost leaf.
                Err(KeyOrdering::Less) => return self.first_in_leftmost_leaf(&key, start, end),
                // The bound sorts after every key.
                Err(_) => return None,
            };
        let leaf = held.leaf();
        if at_separator {
            // The bound matched the separator left of the leaf: the head's
            // key, unless the head went since (`descend`), so the head is
            // confirmed on a copy. A head at the bound is the first entry if
            // the bound includes it, and before the range otherwise; a head
            // past the bound is the first entry, every other key of the leaf
            // being past the head.
            let head = leaf.load_racing_head_entry();
            if !held.is_unchanged() {
                return self.first_latched(start, end);
            }
            let Some(head) = head else {
                return self.first_latched(start, end);
            };
            // SAFETY: the leaf stayed at the version the descent read, with
            // no thread holding it exclusively, from before the read to
            // after it, and it had a head as read. A `Copy` key and value
            // own nothing.
            let (stored, value) = unsafe { head.assume_read() };
            match key.cmp_full(&stored) {
                KeyOrdering::Equal if matches!(start, Bound::Excluded(_)) => {}
                KeyOrdering::Equal | KeyOrdering::Less => {
                    return Self::within_end(*stored, *value, end);
                }
                // A head before the bound: not the leaf the bound belongs
                // to any more; the latched way finds it.
                KeyOrdering::Greater => return self.first_latched(start, end),
            }
        }
        let placed = leaf.racing_place(&key);
        // Checked before anything the place read chooses, even the latched
        // way (`node/optimistic.rs`).
        if !held.is_unchanged() {
            return self.first_latched(start, end);
        }
        let Some(placed) = placed else {
            return self.first_latched(start, end);
        };
        let (ties, len) = (placed.ties.clone(), placed.len);
        if ties.start >= len {
            // Every key sorts before the bound: the first entry is the next
            // leaf's head, if any.
            return self.first_in_next_leaf(&key, start, end, &held, &path);
        }
        // The first entry at or past the bound among the ties, compared in
        // full on copies: a binary search, each entry read in place and the
        // version checked after it, so a long run of ties (keys that share
        // more than an inline key) settles in a few reads, not latched. If
        // every tie is before the bound, the key after them is the first.
        let (mut lo, mut hi) = (ties.start, ties.end);
        // A copy of the entry at `hi`, once read.
        let mut at_hi = None;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let entry = leaf.load_racing_entry(mid);
            if !held.is_unchanged() {
                return self.first_latched(start, end);
            }
            // SAFETY: the index is below the length as read, and the leaf
            // stayed at the version the descent read, with no thread holding
            // it exclusively, from before the read to after it (checked just
            // above). `Copy` keys and values own nothing.
            let (stored, value) = unsafe { entry.assume_read() };
            let before = match placed.cmp_tied(&key, &stored) {
                KeyOrdering::Greater => true,
                KeyOrdering::Equal => matches!(start, Bound::Excluded(_)),
                KeyOrdering::Less => false,
            };
            if before {
                lo = mid + 1;
            } else {
                hi = mid;
                at_hi = Some((*stored, *value));
            }
        }
        if let Some((stored, value)) = at_hi {
            return Self::within_end(stored, value, end);
        }
        if ties.end >= len {
            // Every tie sorts before the bound, and no key follows them here.
            return self.first_in_next_leaf(&key, start, end, &held, &path);
        }
        let entry = leaf.load_racing_entry(ties.end);
        if !held.is_unchanged() {
            return self.first_latched(start, end);
        }
        // SAFETY: as above, for the index past the ties, below the length.
        let (stored, value) = unsafe { entry.assume_read() };
        Self::within_end(*stored, *value, end)
    }

    /// The first entry at or past `start` when every key in `held` sorted
    /// before `start`: the next leaf's head, read unlatched via `path`, or
    /// `None` if `held` is the tree's rightmost leaf. Falls back to
    /// [`Self::first_latched`] if any node along the path changed.
    fn first_in_next_leaf<Q>(
        &self,
        key: &SearchKey<'_, K, Latched<S>, Q>,
        start: Bound<&Q>,
        end: Bound<&Q>,
        held: &HeldLeaf<K, V, S, Optimistic>,
        path: &TreePath<K, V, S>,
    ) -> Option<(K, V)>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        let depth = path.depth();
        let Some((level, next_edge)) = (0..depth).rev().find_map(|level| {
            let routed = path.level(level).routed;
            (routed.edge < routed.len).then_some((level, routed.edge + 1))
        }) else {
            // `held` is the tree's rightmost leaf, and every key in it sorts
            // before the bound: no entry lies in the range if the path from the
            // root down to `held` still stands.
            let still_rightmost = held.is_unchanged()
                && if depth == 0 {
                    self.is_root(held.leaf())
                } else {
                    self.is_root_internal(path.level(0).node)
                        && (0..depth).all(|i| {
                            let PathLevel { node, version, .. } = path.level(i);
                            node.latch().is_unchanged(version)
                        })
                };
            return if still_rightmost {
                None
            } else {
                self.first_latched(start, end)
            };
        };
        let PathLevel { node, version, .. } = path.level(level);
        let Some(next_held) = Self::walk_down_leftmost_optimistic(node, version, next_edge) else {
            return self.first_latched(start, end);
        };
        let head = next_held.leaf().load_racing_head_entry();
        // Validate `next_held` first (the racing read's immediate check), then
        // `held` and every ancestor from `level` down so `held` and `next_held`
        // were adjacent at the moment `head` was read and `held` still held no
        // key at or past `start`.
        let valid = next_held.is_unchanged()
            && held.is_unchanged()
            && (level..depth).all(|i| {
                let PathLevel { node, version, .. } = path.level(i);
                node.latch().is_unchanged(version)
            });
        if !valid {
            return self.first_latched(start, end);
        }
        let Some(head) = head else {
            return self.first_latched(start, end);
        };
        // SAFETY: `next_held` stayed at its read version from before the read
        // to after it, with no thread holding it exclusively, and it had a head
        // as read. A `Copy` key and value own nothing.
        let (stored, value) = unsafe { head.assume_read() };
        match key.cmp_full(&stored) {
            KeyOrdering::Equal if matches!(start, Bound::Excluded(_)) => {
                self.first_latched(start, end)
            }
            KeyOrdering::Equal | KeyOrdering::Less => Self::within_end(*stored, *value, end),
            KeyOrdering::Greater => self.first_latched(start, end),
        }
    }

    /// The tree's first entry when `descend_with` found `key` before every
    /// key's shared prefix, read unlatched from the leftmost leaf after
    /// re-checking the shared prefix against the leaf's and root's versions.
    fn first_in_leftmost_leaf<Q>(
        &self,
        key: &SearchKey<'_, K, Latched<S>, Q>,
        start: Bound<&Q>,
        end: Bound<&Q>,
    ) -> Option<(K, V)>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        let root_page = self.root_page()?;
        let (held, root_internal) = match root_page.node() {
            Node::Leaf(leaf) => {
                let held = HeldLeaf::<K, V, S, Optimistic>::lock(leaf);
                if !self.is_root(leaf) {
                    return self.first_latched(start, end);
                }
                (held, None)
            }
            Node::Internal(root) => {
                let Some(root_ver) = self.root_version(root) else {
                    return self.first_latched(start, end);
                };
                let Some(held) = Self::walk_down_leftmost_optimistic(root, root_ver, 0) else {
                    return self.first_latched(start, end);
                };
                (held, Some((root, root_ver)))
            }
        };
        let leaf = held.leaf();
        let shared = self.load_racing_shared_prefix();
        let len = leaf.racing_len();
        let has_head = leaf.racing_has_head();
        let first = leaf.load_racing_entry(0);
        // Validate `held` first (the racing read's immediate check), then the
        // root internal node if the tree has height > 1. Any shrink of the
        // shared prefix locks both the root and the leftmost leaf exclusively.
        let valid = held.is_unchanged()
            && root_internal.is_none_or(|(root, root_ver)| root.latch().is_unchanged(root_ver));
        if !valid {
            return self.first_latched(start, end);
        }
        if shared.and_then(|s| s.place_outside(key)) != Some(KeyOrdering::Less)
            || has_head
            || len == 0
        {
            return self.first_latched(start, end);
        }
        // SAFETY: `held` stayed at its read version from before the read to
        // after it, with no thread holding it exclusively, and `len > 0` as
        // read, so slot 0 was initialized. `Copy` keys and values own nothing.
        let (stored, value) = unsafe { first.assume_read() };
        match key.cmp_full(&stored) {
            KeyOrdering::Less => Self::within_end(*stored, *value, end),
            KeyOrdering::Equal if matches!(start, Bound::Included(_)) => {
                Self::within_end(*stored, *value, end)
            }
            KeyOrdering::Equal | KeyOrdering::Greater => self.first_latched(start, end),
        }
    }

    /// Walks down from `node`, read at `version`, leaving through `first_edge`
    /// and then through edge 0 of every internal node below, checking each
    /// node's version hand over hand without taking any latch. Returns the
    /// reached leaf as an optimistic handle, or `None` if any version check
    /// fails or an edge reads null.
    #[inline(always)]
    fn walk_down_leftmost_optimistic(
        mut node: Internal<K, V, Latched<S>>,
        mut version: Version,
        first_edge: usize,
    ) -> Option<HeldLeaf<K, V, S, Optimistic>> {
        let mut edge = first_edge;
        loop {
            let child = node.racing_child(edge);
            // Followed only once the node's version vouches for it, checked
            // first even if the edge read null (`node/optimistic.rs`).
            if !node.latch().is_unchanged(version) {
                return None;
            }
            let child = child?;
            match child {
                Node::Leaf(leaf) => {
                    let held = HeldLeaf::<K, V, S, Optimistic>::lock(leaf);
                    return node.latch().is_unchanged(version).then_some(held);
                }
                Node::Internal(child) => {
                    let child_version = child.latch().read_version();
                    if !node.latch().is_unchanged(version) {
                        return None;
                    }
                    (node, version) = (child, child_version);
                    edge = 0;
                }
            }
        }
    }

    /// The entry, if its key is not past `end`.
    fn within_end<Q>(key: K, value: V, end: Bound<&Q>) -> Option<(K, V)>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        (Bound::Unbounded, end)
            .contains::<Q>(key.borrow())
            .then_some((key, value))
    }

    /// The first entry the latched way (`scan.rs`).
    #[cold]
    #[inline(never)]
    fn first_latched<Q>(&self, start: Bound<&Q>, end: Bound<&Q>) -> Option<(K, V)>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.scan(start, end, None, |key, value, _| {
            ControlFlow::Break((*key, *value))
        })
    }
}
