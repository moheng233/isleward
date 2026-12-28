use std::{cell::Cell, ops};

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Key(u32, u32);

impl Key {
    pub const INVALID: Self = Self(u32::MAX, u32::MAX);

    pub fn from_raw_parts(slot: u32, generation: u32) -> Self {
        Self(slot, generation)
    }

    pub fn into_raw_parts(self) -> (u32, u32) {
        (self.0, self.1)
    }
}

impl Default for Key {
    fn default() -> Self {
        Self::INVALID
    }
}

type Slot<T> = Option<(u32, T)>;

#[derive(Clone, Debug)]
pub struct Slots<T> {
    entries: Vec<Slot<T>>,
    recycled: Vec<Key>,
    live: usize,
    epoch: u32,
}

impl<T> Default for Slots<T> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            recycled: Vec::new(),
            live: 0,
            epoch: 0,
        }
    }
}

impl<T> Slots<T> {
    pub fn insert(&mut self, value: T) -> Key {
        // 保持原句柄的哈希顺序。全局计数耗尽后只使用每个槽自己的下界。
        let epoch = if self.epoch == u32::MAX {
            0
        } else {
            self.epoch
        };
        let key = if let Some(Key(slot, floor)) = self.recycled.pop() {
            Key(slot, epoch.max(floor))
        } else {
            assert!(self.entries.len() < u32::MAX as usize);
            let key = Key(self.entries.len() as u32, epoch);
            self.entries.push(None);
            key
        };
        self.entries[key.0 as usize] = Some((key.1, value));
        self.live += 1;
        key
    }

    pub fn remove(&mut self, Key(slot, generation): Key) -> Option<T> {
        let entry = self.entries.get_mut(slot as usize)?;
        let (_, value) = entry.take_if(|(version, _)| *version == generation)?;
        self.live -= 1;
        self.epoch = self.epoch.saturating_add(1);
        if generation < u32::MAX - 1 {
            self.recycled.push(Key(slot, generation + 1));
        }
        Some(value)
    }

    pub fn len(&self) -> usize {
        self.live
    }

    pub fn contains(&self, key: Key) -> bool {
        self.get(key).is_some()
    }

    pub fn get_unknown_gen(&self, slot: u32) -> Option<(&T, Key)> {
        let (version, value) = self.entries.get(slot as usize)?.as_ref()?;
        Some((value, Key(slot, *version)))
    }

    pub fn get(&self, key: Key) -> Option<&T> {
        let (value, current) = self.get_unknown_gen(key.0)?;
        (key == current).then_some(value)
    }

    pub fn get_mut(&mut self, key: Key) -> Option<&mut T> {
        let (version, value) = self.entries.get_mut(key.0 as usize)?.as_mut()?;
        (*version == key.1).then_some(value)
    }

    pub fn iter(&self) -> impl Iterator<Item = (Key, &T)> {
        self.entries.iter().enumerate().filter_map(|(slot, entry)| {
            let (version, value) = entry.as_ref()?;
            Some((Key(slot as u32, *version), value))
        })
    }

    pub fn slots(&mut self) -> Claims<'_, T> {
        Claims(Cell::from_mut(&mut self.entries[..]).as_slice_of_cells())
    }
}

impl<T> ops::Index<Key> for Slots<T> {
    type Output = T;

    fn index(&self, key: Key) -> &T {
        self.get(key).expect("stale physics handle")
    }
}

impl<T> ops::IndexMut<Key> for Slots<T> {
    fn index_mut(&mut self, key: Key) -> &mut T {
        self.get_mut(key).expect("stale physics handle")
    }
}

pub struct Claims<'a, T>(&'a [Cell<Slot<T>>]);

// SAFETY: 独占借用冻结表长，只有领取对应槽的工作线程能读写其内容。
unsafe impl<T: Send> Sync for Claims<'_, T> {}

impl<T> Claims<'_, T> {
    // SAFETY: 调用者须确保该槽在返回引用的生命周期内没有其他读写。
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn claim(&self, key: Key) -> &mut T {
        let entry = unsafe { &mut *self.0[key.0 as usize].as_ptr() };
        let (version, value) = entry.as_mut().expect("vacant physics slot");
        assert_eq!(*version, key.1);
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuse_preserves_order_and_rejects_stale_handles() {
        let mut slots = Slots::default();
        let [a, b, c] = [1, 2, 3].map(|v| slots.insert(v));
        assert_eq!(slots.remove(a), Some(1));
        assert_eq!(slots.remove(c), Some(3));
        let [d, e] = [4, 5].map(|v| slots.insert(v));
        assert_eq!([d, e], [Key(2, 2), Key(0, 2)]);
        assert_eq!(slots.remove(c), None);
        assert!(slots.get_mut(a).is_none());
        assert!(!slots.contains(Key::INVALID));
        assert_eq!(
            slots.iter().map(|(k, v)| (k, *v)).collect::<Vec<_>>(),
            [(e, 5), (b, 2), (d, 4)]
        );
    }

    #[test]
    fn exhausted_epoch_never_reactivates_an_old_key() {
        let mut slots = Slots::default();
        let old = slots.insert(1);
        slots.epoch = u32::MAX - 1;
        let last = slots.insert(2);
        slots.remove(old).unwrap();
        slots.remove(last).unwrap();
        let next = slots.insert(3);
        assert_eq!(next, Key(0, 1));
        assert_eq!(slots.insert(4), Key(2, 0));
        assert_eq!(slots.len(), 2);
        assert!(!slots.contains(old));
        assert!(slots.get_unknown_gen(last.0).is_none());
    }
}
