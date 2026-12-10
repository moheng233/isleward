//! Persistent, deterministic AVL index for owned input snapshots (not Scene wiring).
//! Cloning retains only the root and ledger Arcs. Updates copy O(log n) nodes;
//! values should be `Arc<Entry>` when their payload is expensive to clone.
//! Accounting is requested Node/Arc allocation layout only, NOT RSS, allocator
//! overhead, K/V external heaps, or whole-model source retention.

use std::{
    alloc::Layout,
    cmp::Ordering,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering as AtomicOrdering},
    },
};

type Link<K, V> = Option<Arc<Node<K, V>>>;

struct Charge {
    ledger: Arc<AtomicUsize>,
    bytes: usize,
}

impl Drop for Charge {
    fn drop(&mut self) {
        self.ledger.fetch_sub(self.bytes, AtomicOrdering::AcqRel);
    }
}

struct Node<K, V> {
    key: K,
    value: V,
    left: Link<K, V>,
    right: Link<K, V>,
    height: usize,
    len: usize,
    // Rust drops fields in declaration order: release children/value BEFORE charge.
    _charge: Charge,
    _lease: Option<Arc<dyn Send + Sync>>,
}

/// Persistent AVL map. All versions of a lineage share the supplied ledger.
/// No mutation of a node reachable through an older snapshot is ever performed.
pub(crate) struct PersistentMap<K, V> {
    root: Link<K, V>,
    ledger: Arc<AtomicUsize>,
    lease: Option<Arc<dyn Send + Sync>>,
}

impl<K, V> Clone for PersistentMap<K, V> {
    fn clone(&self) -> Self {
        Self {
            root: self.root.clone(),
            ledger: self.ledger.clone(),
            lease: self.lease.clone(),
        }
    }
}

fn height<K, V>(node: &Link<K, V>) -> usize {
    node.as_ref().map_or(0, |n| n.height)
}

fn len<K, V>(node: &Link<K, V>) -> usize {
    node.as_ref().map_or(0, |n| n.len)
}

impl<K: Ord + Clone, V: Clone> Default for PersistentMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Ord + Clone, V: Clone> PersistentMap<K, V> {
    pub(crate) fn new() -> Self {
        Self::with_ledger(Arc::new(AtomicUsize::new(0)))
    }

    pub(crate) fn with_ledger(ledger: Arc<AtomicUsize>) -> Self {
        Self {
            root: None,
            ledger,
            lease: None,
        }
    }

    // A prepaid owner covers allocation peaks before worker execution. Every
    // newly allocated node retains it; older nodes keep their original owner.
    pub(crate) fn set_lease(&mut self, lease: Arc<dyn Send + Sync>) {
        self.lease = Some(lease);
    }

    /// Give only future nodes an independent actual-layout counter. Existing
    /// nodes retain their original counter, so concurrent snapshot drops cannot
    /// affect settlement of the new update's prepaid lease.
    pub(crate) fn set_allocation_ledger(&mut self, ledger: Arc<AtomicUsize>) {
        self.ledger = ledger;
    }

    /// Build exactly one balanced node per item from strictly sorted entries.
    /// The caller owns sorting/deduplication and prepays the temporary storage.
    pub(crate) fn replace_sorted(&mut self, entries: impl ExactSizeIterator<Item = (K, V)>) {
        fn build<K: Ord + Clone, V: Clone>(
            map: &PersistentMap<K, V>,
            entries: &mut impl Iterator<Item = (K, V)>,
            n: usize,
        ) -> Link<K, V> {
            if n == 0 {
                return None;
            }
            let left = build(map, entries, n / 2);
            let (key, value) = entries.next().expect("exact sorted entry count");
            let right = build(map, entries, n - n / 2 - 1);
            Some(map.node(key, value, left, right))
        }
        let mut entries = entries;
        let len = entries.len();
        self.root = build(self, &mut entries, len);
    }

    pub(crate) fn len(&self) -> usize {
        len(&self.root)
    }
    // Retained for the full persistent-map contract and its regression tests.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn is_empty(&self) -> bool {
        self.root.is_none()
    }

    /// std Arc's allocation is two atomic usize counters, padding for T, then T.
    /// Layout::extend + pad_to_align also handles over-aligned keys/values.
    pub(crate) fn node_layout_bytes() -> usize {
        Layout::new::<[AtomicUsize; 2]>()
            .extend(Layout::new::<Node<K, V>>())
            .expect("Node/Arc layout overflow")
            .0
            .pad_to_align()
            .size()
    }

    /// Conservative additional allocated bytes for ONE insert OR remove, before
    /// freeing any nodes, even while all older versions remain alive. Saturates
    /// at usize::MAX (callers must reject an unreservable budget, not wrap it).
    ///
    /// Proof: each unwind frame allocates at most 3 nodes (double rotation),
    /// otherwise 1 or 2. Insert visits <= h existing nodes plus one new leaf.
    /// Remove visits <= h nodes: its search prefix and extract-min successor
    /// suffix form one descending path; replacing the target adds one frame,
    /// not a second full traversal. Thus <= 3*(h+1) allocations, including all
    /// intermediates, suffices. 8*(h+2) is intentionally wider. No other helper
    /// allocates Nodes. K/V Clone allocations are deliberately outside this bound.
    pub(crate) fn update_allocation_upper_bound(&self) -> usize {
        height(&self.root)
            .saturating_add(2)
            .saturating_mul(8)
            .saturating_mul(Self::node_layout_bytes())
    }

    pub(crate) fn get(&self, key: &K) -> Option<&V> {
        let mut node = self.root.as_deref();
        while let Some(n) = node {
            match key.cmp(&n.key) {
                Ordering::Less => node = n.left.as_deref(),
                Ordering::Greater => node = n.right.as_deref(),
                Ordering::Equal => return Some(&n.value),
            }
        }
        None
    }

    pub(crate) fn insert(&mut self, key: K, value: V) -> Option<V> {
        let (root, old) = self.insert_at(&self.root, key, value);
        self.root = Some(root);
        old
    }

    // Production views currently insert/replace; deletion remains regression-tested.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn remove(&mut self, key: &K) -> Option<V> {
        let (root, old) = self.remove_at(&self.root, key);
        self.root = root;
        old
    }

    pub(crate) fn iter(&self) -> Iter<'_, K, V> {
        let mut iter = Iter {
            stack: Vec::new(),
            remaining: self.len(),
        };
        iter.push_left(self.root.as_deref());
        iter
    }

    fn node(&self, key: K, value: V, left: Link<K, V>, right: Link<K, V>) -> Arc<Node<K, V>> {
        let height = 1 + height(&left).max(height(&right));
        let len = 1 + len(&left) + len(&right);
        let bytes = Self::node_layout_bytes();
        let charge = Charge {
            ledger: self.ledger.clone(),
            bytes,
        };
        self.ledger.fetch_add(bytes, AtomicOrdering::AcqRel);
        #[cfg(test)]
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        Arc::new(Node {
            key,
            value,
            left,
            right,
            height,
            len,
            _charge: charge,
            _lease: self.lease.clone(),
        })
    }

    // Construct rotations directly: never allocate an unbalanced intermediate.
    fn balance(&self, key: K, value: V, left: Link<K, V>, right: Link<K, V>) -> Arc<Node<K, V>> {
        if height(&left) > height(&right) + 1 {
            let l = left.as_ref().expect("left-heavy");
            if height(&l.left) >= height(&l.right) {
                let r = self.node(key, value, l.right.clone(), right);
                return self.node(l.key.clone(), l.value.clone(), l.left.clone(), Some(r));
            }
            let m = l.right.as_ref().expect("left-right rotation");
            let a = self.node(
                l.key.clone(),
                l.value.clone(),
                l.left.clone(),
                m.left.clone(),
            );
            let b = self.node(key, value, m.right.clone(), right);
            return self.node(m.key.clone(), m.value.clone(), Some(a), Some(b));
        }
        if height(&right) > height(&left) + 1 {
            let r = right.as_ref().expect("right-heavy");
            if height(&r.right) >= height(&r.left) {
                let l = self.node(key, value, left, r.left.clone());
                return self.node(r.key.clone(), r.value.clone(), Some(l), r.right.clone());
            }
            let m = r.left.as_ref().expect("right-left rotation");
            let a = self.node(key, value, left, m.left.clone());
            let b = self.node(
                r.key.clone(),
                r.value.clone(),
                m.right.clone(),
                r.right.clone(),
            );
            return self.node(m.key.clone(), m.value.clone(), Some(a), Some(b));
        }
        self.node(key, value, left, right)
    }

    fn insert_at(&self, node: &Link<K, V>, key: K, value: V) -> (Arc<Node<K, V>>, Option<V>) {
        let Some(n) = node else {
            return (self.node(key, value, None, None), None);
        };
        match key.cmp(&n.key) {
            Ordering::Equal => (
                self.node(n.key.clone(), value, n.left.clone(), n.right.clone()),
                Some(n.value.clone()),
            ),
            Ordering::Less => {
                let (left, old) = self.insert_at(&n.left, key, value);
                (
                    self.balance(n.key.clone(), n.value.clone(), Some(left), n.right.clone()),
                    old,
                )
            }
            Ordering::Greater => {
                let (right, old) = self.insert_at(&n.right, key, value);
                (
                    self.balance(n.key.clone(), n.value.clone(), n.left.clone(), Some(right)),
                    old,
                )
            }
        }
    }

    // Helper for the retained, regression-tested deletion operation.
    #[cfg_attr(not(test), allow(dead_code))]
    fn remove_at(&self, node: &Link<K, V>, key: &K) -> (Link<K, V>, Option<V>) {
        let Some(n) = node else { return (None, None) };
        match key.cmp(&n.key) {
            Ordering::Less | Ordering::Greater => {
                let less = key < &n.key;
                let (child, old) = self.remove_at(if less { &n.left } else { &n.right }, key);
                if old.is_none() {
                    return (node.clone(), None);
                }
                let (left, right) = if less {
                    (child, n.right.clone())
                } else {
                    (n.left.clone(), child)
                };
                (
                    Some(self.balance(n.key.clone(), n.value.clone(), left, right)),
                    old,
                )
            }
            Ordering::Equal => {
                let old = Some(n.value.clone());
                match (&n.left, &n.right) {
                    (None, _) => (n.right.clone(), old),
                    (_, None) => (n.left.clone(), old),
                    (Some(_), Some(right)) => {
                        let (rest, key, value) = self.extract_min(right);
                        (Some(self.balance(key, value, n.left.clone(), rest)), old)
                    }
                }
            }
        }
    }

    // Helper for the retained, regression-tested deletion operation.
    #[cfg_attr(not(test), allow(dead_code))]
    fn extract_min(&self, n: &Arc<Node<K, V>>) -> (Link<K, V>, K, V) {
        let Some(left) = &n.left else {
            return (n.right.clone(), n.key.clone(), n.value.clone());
        };
        let (rest, key, value) = self.extract_min(left);
        (
            Some(self.balance(n.key.clone(), n.value.clone(), rest, n.right.clone())),
            key,
            value,
        )
    }
}

/// Sorted borrowed traversal, O(height) stack and O(n) total; never nth-rescans.
/// Its lifetime borrows the map/root, so the originating snapshot stays alive.
pub(crate) struct Iter<'a, K, V> {
    stack: Vec<&'a Node<K, V>>,
    remaining: usize,
}

impl<'a, K, V> Iter<'a, K, V> {
    fn push_left(&mut self, mut node: Option<&'a Node<K, V>>) {
        while let Some(n) = node {
            self.stack.push(n);
            node = n.left.as_deref();
        }
    }
}

impl<'a, K, V> Iterator for Iter<'a, K, V> {
    type Item = (&'a K, &'a V);
    fn next(&mut self) -> Option<Self::Item> {
        let n = self.stack.pop()?;
        self.push_left(n.right.as_deref());
        self.remaining -= 1;
        Some((&n.key, &n.value))
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}
impl<K, V> ExactSizeIterator for Iter<'_, K, V> {}
impl<K, V> std::iter::FusedIterator for Iter<'_, K, V> {}

#[cfg(test)]
thread_local! { static ALLOCATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::Cell, collections::BTreeMap};

    fn validate<K: Ord, V>(root: &Link<K, V>) -> (usize, usize) {
        let Some(n) = root else { return (0, 0) };
        let (lh, ll) = validate(&n.left);
        let (rh, rl) = validate(&n.right);
        assert!(lh.abs_diff(rh) <= 1, "AVL balance violated");
        assert_eq!(n.height, 1 + lh.max(rh));
        assert_eq!(n.len, 1 + ll + rl);
        if let Some(l) = &n.left {
            assert!(l.key < n.key);
        }
        if let Some(r) = &n.right {
            assert!(r.key > n.key);
        }
        (n.height, n.len)
    }

    fn compare(map: &PersistentMap<i32, i32>, expected: &BTreeMap<i32, i32>) {
        validate(&map.root);
        assert_eq!(map.len(), expected.len());
        assert_eq!(map.is_empty(), expected.is_empty());
        assert_eq!(
            map.iter().collect::<Vec<_>>(),
            expected.iter().collect::<Vec<_>>()
        );
        assert_eq!(map.iter().len(), expected.len());
    }

    #[test]
    fn deterministic_sequences_match_btree_and_preflight() {
        for seed in [1_u64, 7, 42, 0xdeadbeef] {
            let mut rng = seed;
            let ledger = Arc::new(AtomicUsize::new(0));
            let mut map = PersistentMap::with_ledger(ledger.clone());
            let mut expected = BTreeMap::new();
            let mut snapshots = Vec::new();
            for step in 0..6000 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let key = ((rng >> 32) % 400) as i32;
                let upper = map.update_allocation_upper_bound();
                let before = ALLOCATIONS.with(Cell::get);
                match rng % 4 {
                    0 | 1 => assert_eq!(map.insert(key, step), expected.insert(key, step)),
                    2 => assert_eq!(map.remove(&key), expected.remove(&key)),
                    _ => assert_eq!(map.get(&key), expected.get(&key)),
                }
                let allocated = (ALLOCATIONS.with(Cell::get) - before)
                    * PersistentMap::<i32, i32>::node_layout_bytes();
                // Total new bytes dominates the transient high-water increment,
                // even if every old snapshot is retained and no node is freed.
                assert!(allocated <= upper, "{allocated} > {upper}");
                if step % 97 == 0 {
                    compare(&map, &expected);
                    snapshots.push((map.clone(), expected.clone()));
                }
            }
            compare(&map, &expected);
            for (snapshot, expected) in &snapshots {
                compare(snapshot, expected);
            }
            drop(map);
            assert!(ledger.load(AtomicOrdering::Acquire) > 0);
            drop(snapshots);
            assert_eq!(ledger.load(AtomicOrdering::Acquire), 0);
        }
    }

    #[test]
    fn ordered_ten_thousand_and_mass_two_child_deletion() {
        for reverse in [false, true] {
            let mut map = PersistentMap::new();
            for i in 0..10_000 {
                let key = if reverse { 9999 - i } else { i };
                let upper = map.update_allocation_upper_bound();
                let before = ALLOCATIONS.with(Cell::get);
                assert_eq!(map.insert(key, key), None);
                assert!(
                    (ALLOCATIONS.with(Cell::get) - before)
                        * PersistentMap::<i32, i32>::node_layout_bytes()
                        <= upper
                );
            }
            let (h, count) = validate(&map.root);
            assert_eq!(count, 10_000);
            assert!(h <= 20);
            let snapshot = map.clone();
            // Removing the root repeatedly exercises two children and successor
            // replacement, including deletion-only single-rotation tie cases.
            while let Some(root) = &map.root {
                let key = root.key;
                let upper = map.update_allocation_upper_bound();
                let before = ALLOCATIONS.with(Cell::get);
                assert_eq!(map.remove(&key), Some(key));
                assert!(
                    (ALLOCATIONS.with(Cell::get) - before)
                        * PersistentMap::<i32, i32>::node_layout_bytes()
                        <= upper
                );
                validate(&map.root);
            }
            assert_eq!(
                snapshot.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
                (0..10_000).collect::<Vec<_>>()
            );
            assert!(map.is_empty());
        }
    }

    struct CloneProbe(Arc<AtomicUsize>);
    impl Clone for CloneProbe {
        fn clone(&self) -> Self {
            self.0.fetch_add(1, AtomicOrdering::Relaxed);
            Self(self.0.clone())
        }
    }

    #[test]
    fn clone_is_constant_and_unchanged_payload_arcs_are_shared() {
        let clones = Arc::new(AtomicUsize::new(0));
        let mut probes = PersistentMap::new();
        for i in 0..128 {
            probes.insert(i, CloneProbe(clones.clone()));
        }
        clones.store(0, AtomicOrdering::Relaxed);
        let allocated = ALLOCATIONS.with(Cell::get);
        let old = probes.clone();
        assert_eq!(clones.load(AtomicOrdering::Relaxed), 0);
        assert_eq!(ALLOCATIONS.with(Cell::get), allocated);
        assert!(Arc::ptr_eq(
            old.root.as_ref().unwrap(),
            probes.root.as_ref().unwrap()
        ));
        let mut map = PersistentMap::new();
        for i in 0..128 {
            map.insert(i, Arc::new(i));
        }
        let old = map.clone();
        map.insert(128, Arc::new(128));
        map.remove(&63);
        for (key, value) in map.iter() {
            if let Some(previous) = old.get(key) {
                assert!(Arc::ptr_eq(value, previous));
            }
        }
        assert_eq!(old.get(&63).map(|v| **v), Some(63));
        assert!(old.get(&128).is_none());
    }

    #[test]
    fn empty_duplicate_missing_and_exact_ledger() {
        let ledger = Arc::new(AtomicUsize::new(0));
        let mut map = PersistentMap::with_ledger(ledger.clone());
        assert!(map.is_empty());
        assert_eq!(map.get(&1), None);
        assert_eq!(map.remove(&1), None);
        assert_eq!(map.iter().next(), None);
        assert_eq!(ledger.load(AtomicOrdering::Acquire), 0);
        assert_eq!(map.insert(1, 10), None);
        let bytes = PersistentMap::<i32, i32>::node_layout_bytes();
        assert_eq!(ledger.load(AtomicOrdering::Acquire), bytes);
        let old = map.clone();
        assert_eq!(map.insert(1, 20), Some(10));
        assert_eq!(ledger.load(AtomicOrdering::Acquire), 2 * bytes);
        assert_eq!(old.get(&1), Some(&10));
        assert_eq!(map.len(), 1);
        let before = ALLOCATIONS.with(Cell::get);
        assert_eq!(map.remove(&2), None);
        assert_eq!(ALLOCATIONS.with(Cell::get), before);
        assert_eq!(map.remove(&1), Some(20));
        assert_eq!(ledger.load(AtomicOrdering::Acquire), bytes);
        drop(old);
        assert_eq!(ledger.load(AtomicOrdering::Acquire), 0);
        drop(map);
        assert_eq!(ledger.load(AtomicOrdering::Acquire), 0);
        for count in [0, 1, 2, 3, 17, 1024] {
            let mut bulk = PersistentMap::with_ledger(ledger.clone());
            let before = ALLOCATIONS.with(Cell::get);
            bulk.replace_sorted((0..count).map(|key| (key, key * 2)));
            validate(&bulk.root);
            assert_eq!(bulk.len(), count as usize);
            assert_eq!(ALLOCATIONS.with(Cell::get) - before, count as usize);
            assert_eq!(ledger.load(AtomicOrdering::Acquire), count as usize * bytes);
            let snapshot = bulk.clone();
            let old_counter = ledger.load(AtomicOrdering::Acquire);
            let new_counter = Arc::new(AtomicUsize::new(0));
            bulk.set_allocation_ledger(new_counter.clone());
            bulk.insert(count + 1, 42);
            assert_eq!(ledger.load(AtomicOrdering::Acquire), old_counter);
            assert!(new_counter.load(AtomicOrdering::Acquire) > 0);
            drop((snapshot, bulk));
            assert_eq!(ledger.load(AtomicOrdering::Acquire), 0);
            assert_eq!(new_counter.load(AtomicOrdering::Acquire), 0);
        }
    }

    #[test]
    fn over_aligned_layout_and_charge_drop_order() {
        #[repr(align(128))]
        #[derive(Clone)]
        struct Aligned;
        let layout = PersistentMap::<i32, Aligned>::node_layout_bytes();
        assert_eq!(layout % 128, 0);
        assert!(layout >= 2 * size_of::<usize>() + size_of::<Node<i32, Aligned>>());
        #[derive(Clone)]
        struct ObserveDrop(Arc<AtomicUsize>);
        impl Drop for ObserveDrop {
            fn drop(&mut self) {
                assert!(
                    self.0.load(AtomicOrdering::Acquire)
                        >= PersistentMap::<i32, Self>::node_layout_bytes()
                );
            }
        }
        let ledger = Arc::new(AtomicUsize::new(0));
        let mut map = PersistentMap::with_ledger(ledger.clone());
        for i in 0..64 {
            map.insert(i, ObserveDrop(ledger.clone()));
        }
        drop(map);
        assert_eq!(ledger.load(AtomicOrdering::Acquire), 0);
    }
}
