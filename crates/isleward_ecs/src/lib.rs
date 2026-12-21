use std::{
    collections::BTreeSet,
    sync::atomic::{AtomicU64, Ordering},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Scope(u64);

// Only the allocator owns a range. A cancelled installation never returns a key.
pub struct IdSource {
    scope: Scope,
    last: u64,
    end: u64,
}

impl IdSource {
    const BLOCK: u64 = 1 << 16;

    fn reserve() -> Option<u64> {
        static END: AtomicU64 = AtomicU64::new(0);
        END.try_update(Ordering::Relaxed, Ordering::Relaxed, |end| {
            end.checked_add(Self::BLOCK)
        })
        .ok()
    }

    pub fn scope(&self) -> Scope {
        self.scope
    }

    pub fn issue(&mut self) -> Option<u64> {
        if self.last == self.end {
            self.last = Self::reserve()?;
            self.end = self.last + Self::BLOCK;
        }
        self.last += 1;
        Some(self.last)
    }
}

impl Default for IdSource {
    fn default() -> Self {
        let start = Self::reserve().expect("process identity space exhausted");
        Self {
            scope: Scope(start),
            last: start,
            end: start + Self::BLOCK,
        }
    }
}

pub struct DueIndex<K>(BTreeSet<(u64, K)>);

impl<K> Default for DueIndex<K> {
    fn default() -> Self {
        Self(BTreeSet::new())
    }
}

impl<K: Ord> DueIndex<K> {
    pub fn insert(&mut self, due: u64, key: K) {
        assert!(self.0.insert((due, key)), "duplicate deadline");
    }

    pub fn remove(&mut self, due: u64, key: K) {
        assert!(self.0.remove(&(due, key)), "missing deadline");
    }

    pub fn first_tick(&self) -> Option<u64> {
        Some(self.0.first()?.0)
    }

    pub fn pop_due(&mut self, tick: u64) -> Option<(u64, K)> {
        if self.first_tick()? > tick {
            return None;
        }
        self.0.pop_first()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_ranges_are_unique_monotone_and_do_not_change_scope() {
        let mut a = IdSource::default();
        let scope = a.scope();
        let mut b = IdSource::default();
        assert_ne!(scope, b.scope());
        let mut seen = BTreeSet::new();
        for source in [&mut a, &mut b] {
            let mut prev = 0;
            for _ in 0..IdSource::BLOCK + 1 {
                let id = source.issue().unwrap();
                assert!(id > prev && seen.insert(id));
                prev = id;
            }
        }
        assert_eq!(scope, a.scope());
    }

    #[test]
    fn deadlines_are_ordered_by_tick_then_key_and_removed_eagerly() {
        let mut index = DueIndex::default();
        for (tick, key) in [(10, 7), (9, 3), (10, 2), (9, 1)] {
            index.insert(tick, key);
        }
        index.remove(9, 1);
        assert_eq!(index.first_tick(), Some(9));
        assert_eq!(index.pop_due(8), None);
        assert_eq!(index.pop_due(9), Some((9, 3)));
        assert_eq!(index.first_tick(), Some(10));
        assert_eq!(index.pop_due(9), None);
        assert_eq!(index.pop_due(10), Some((10, 2)));
        assert_eq!(index.pop_due(11), Some((10, 7)));
        assert_eq!(index.first_tick(), None);
        assert!(index.is_empty());
    }
}
