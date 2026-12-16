use super::edit::EditError;
use crate::STATE_COUNT;
use crate::consts::{MAX_SYMBOLS, VOXELS};
use crate::symbol::Symbol;

const MATERIAL_COUNT: usize = 1 << u8::BITS;
const STATE_MATERIAL_COUNT: usize = STATE_COUNT * MATERIAL_COUNT;
const MAX_WIDE_CAPACITY: usize = if STATE_MATERIAL_COUNT < VOXELS {
    STATE_MATERIAL_COUNT
} else {
    VOXELS
};
const _: () = assert!(VOXELS <= u16::MAX as usize);

type Entry = (Symbol, u16);

#[derive(Clone)]
struct SmallSlots {
    entries: [Entry; MAX_SYMBOLS],
    len: u8,
}

impl SmallSlots {
    const fn new() -> Self {
        Self {
            entries: [(Symbol::AIR, 0); MAX_SYMBOLS],
            len: 0,
        }
    }
}

#[derive(Clone)]
struct IndexPage {
    slots: [u16; MATERIAL_COUNT],
    len: u16,
}

struct WideSlots {
    entries: Vec<Entry>,
    pages: [Option<Box<IndexPage>>; STATE_COUNT],
}

impl Clone for WideSlots {
    fn clone(&self) -> Self {
        let mut entries = Vec::with_capacity(self.entries.capacity());
        entries.extend_from_slice(&self.entries);
        Self {
            entries,
            pages: self.pages.clone(),
        }
    }
}

impl WideSlots {
    fn push(&mut self, entry: Entry) -> u16 {
        let capacity = self.entries.capacity();
        if self.entries.len() == capacity {
            assert!(capacity < MAX_WIDE_CAPACITY, "槽位数不得超过块内组合上界");
            let next = (capacity * 2).min(MAX_WIDE_CAPACITY);
            self.entries.reserve_exact(next - capacity);
        }
        let slot = self.entries.len() as u16;
        let (sym, _) = entry;
        let page = self.pages[usize::from(sym.state().as_u8())].get_or_insert_with(|| {
            Box::new(IndexPage {
                slots: [0; MATERIAL_COUNT],
                len: 0,
            })
        });
        page.slots[usize::from(sym.material())] = slot + 1;
        page.len += 1;
        self.entries.push(entry);
        slot
    }

    fn slot_of(&self, sym: Symbol) -> Option<u16> {
        let page = self.pages[usize::from(sym.state().as_u8())].as_ref()?;
        page.slots[usize::from(sym.material())].checked_sub(1)
    }

    fn remove(&mut self, slot: u16) {
        let (sym, _) = self.entries.swap_remove(usize::from(slot));
        let page = &mut self.pages[usize::from(sym.state().as_u8())];
        let index = page.as_mut().unwrap();
        index.slots[usize::from(sym.material())] = 0;
        index.len -= 1;
        if index.len == 0 {
            *page = None;
        }
        if let Some(&(moved, _)) = self.entries.get(usize::from(slot)) {
            self.pages[usize::from(moved.state().as_u8())]
                .as_mut()
                .unwrap()
                .slots[usize::from(moved.material())] = slot + 1;
        }
    }

    fn requested_bytes(&self) -> usize {
        size_of::<Self>()
            + self.entries.capacity() * size_of::<Entry>()
            + self.pages.iter().flatten().count() * size_of::<IndexPage>()
    }
}

#[derive(Clone)]
enum Slots {
    Small(SmallSlots),
    Wide(Box<WideSlots>),
}

/// 直存主体的派生符号计数。组成改变时槽号可能变化，与对应块版本绑定。
#[derive(Clone)]
pub struct SymbolTable(Slots);

impl Default for SymbolTable {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for SymbolTable {
    fn eq(&self, other: &Self) -> bool {
        self.entries() == other.entries()
    }
}

impl Eq for SymbolTable {}

impl SymbolTable {
    pub(crate) const MAX_EXTRA_BYTES: usize = size_of::<WideSlots>()
        + MAX_WIDE_CAPACITY * size_of::<Entry>()
        + STATE_COUNT * size_of::<IndexPage>();

    pub const fn new() -> Self {
        Self(Slots::Small(SmallSlots::new()))
    }

    fn entries(&self) -> &[Entry] {
        match &self.0 {
            Slots::Small(small) => &small.entries[..usize::from(small.len)],
            Slots::Wide(wide) => &wide.entries,
        }
    }

    pub fn len(&self) -> usize {
        self.entries().len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries().is_empty()
    }

    pub fn slot_of(&self, sym: Symbol) -> Option<u16> {
        if !sym.is_valid() {
            return None;
        }
        self.slot_of_valid(sym)
    }

    fn slot_of_valid(&self, sym: Symbol) -> Option<u16> {
        match &self.0 {
            Slots::Small(small) => small.entries[..usize::from(small.len)]
                .iter()
                .position(|&(candidate, _)| candidate == sym)
                .map(|i| i as u16),
            Slots::Wide(wide) => wide.slot_of(sym),
        }
    }

    pub fn symbol_of(&self, slot: u16) -> Option<Symbol> {
        self.entries().get(usize::from(slot)).map(|&(sym, _)| sym)
    }

    pub fn count_of(&self, slot: u16) -> u16 {
        self.entries()[usize::from(slot)].1
    }

    pub fn insert(&mut self, sym: Symbol) -> Result<u16, EditError> {
        EditError::validate(sym)?;
        Ok(self
            .slot_of_valid(sym)
            .unwrap_or_else(|| self.push_new((sym, 0))))
    }

    pub fn inc(&mut self, sym: Symbol) -> Result<(u16, bool), EditError> {
        EditError::validate(sym)?;
        Ok(self.inc_valid(sym))
    }

    pub(crate) fn inc_valid(&mut self, sym: Symbol) -> (u16, bool) {
        self.add_valid(sym, 1)
    }

    pub(crate) fn add_valid(&mut self, sym: Symbol, count: u16) -> (u16, bool) {
        debug_assert!(count > 0);
        let Some(slot) = self.slot_of_valid(sym) else {
            return (self.push_new((sym, count)), true);
        };
        self.entry_mut(slot).1 += count;
        (slot, false)
    }

    pub fn dec(&mut self, sym: Symbol) -> bool {
        if !sym.is_valid() {
            return false;
        }
        self.dec_valid(sym)
    }

    pub(crate) fn dec_valid(&mut self, sym: Symbol) -> bool {
        let Some(slot) = self.slot_of_valid(sym) else {
            debug_assert!(false, "dec 作用于不在槽位表中的符号");
            return false;
        };
        let count = &mut self.entry_mut(slot).1;
        *count = count.saturating_sub(1);
        if *count != 0 {
            return false;
        }
        match &mut self.0 {
            Slots::Small(small) => {
                small.len -= 1;
                small.entries[usize::from(slot)] = small.entries[usize::from(small.len)];
            }
            Slots::Wide(wide) => wide.remove(slot),
        }
        true
    }

    pub(crate) fn compact(&mut self) {
        let Slots::Wide(wide) = &mut self.0 else {
            return;
        };
        let len = wide.entries.len();
        if len <= MAX_SYMBOLS {
            let mut small = SmallSlots::new();
            small.entries[..len].copy_from_slice(&wide.entries);
            small.len = len as u8;
            self.0 = Slots::Small(small);
        } else if wide.entries.capacity() > 2 * len {
            wide.entries.shrink_to_fit();
        }
    }

    pub(crate) fn extra_requested_bytes(&self) -> usize {
        match &self.0 {
            Slots::Small(_) => 0,
            Slots::Wide(wide) => wide.requested_bytes(),
        }
    }

    fn entry_mut(&mut self, slot: u16) -> &mut Entry {
        let i = usize::from(slot);
        match &mut self.0 {
            Slots::Small(small) => &mut small.entries[i],
            Slots::Wide(wide) => &mut wide.entries[i],
        }
    }

    fn push_new(&mut self, entry: Entry) -> u16 {
        match &mut self.0 {
            Slots::Small(small) if usize::from(small.len) < MAX_SYMBOLS => {
                let slot = small.len;
                small.entries[usize::from(slot)] = entry;
                small.len += 1;
                u16::from(slot)
            }
            Slots::Small(small) => {
                let mut wide = Box::new(WideSlots {
                    entries: Vec::with_capacity(2 * MAX_SYMBOLS),
                    pages: core::array::from_fn(|_| None),
                });
                for existing in small.entries {
                    wide.push(existing);
                }
                let slot = wide.push(entry);
                self.0 = Slots::Wide(wide);
                slot
            }
            Slots::Wide(wide) => wide.push(entry),
        }
    }
}

impl core::fmt::Debug for SymbolTable {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SymbolTable")
            .field("len", &self.len())
            .field("entries", &self.entries())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(n: u16) -> Symbol {
        Symbol::from_geometry(1 + (n / 256) as u8, n as u8)
    }

    #[test]
    fn insert_and_lookup() {
        let mut t = SymbolTable::new();
        assert!(t.is_empty());
        let a = t.insert(s(1)).unwrap();
        let b = t.insert(s(2)).unwrap();
        assert_eq!(t.insert(s(1)).unwrap(), a);
        assert_eq!(t.len(), 2);
        assert_eq!(t.slot_of(s(1)), Some(a));
        assert_eq!(t.symbol_of(a), Some(s(1)));
        assert_eq!(t.symbol_of(b), Some(s(2)));
        assert_eq!(t.symbol_of(2), None);
    }

    #[test]
    fn inc_dec_counts() {
        let mut t = SymbolTable::new();
        let (a, inserted) = t.inc(s(1)).unwrap();
        assert!(inserted);
        let (a2, inserted2) = t.inc(s(1)).unwrap();
        assert!(!inserted2);
        assert_eq!(a, a2);
        assert_eq!(t.count_of(a), 2);
        assert!(!t.dec(s(1)));
        assert_eq!(t.count_of(a), 1);
        assert!(t.dec(s(1)));
        assert!(t.is_empty());
    }

    #[test]
    fn swap_removal_keeps_others_valid() {
        let mut t = SymbolTable::new();
        for i in 1..=5u16 {
            t.insert(s(i)).unwrap();
        }
        assert!(t.dec(s(2)));
        assert_eq!(t.slot_of(s(2)), None);
        assert_eq!(t.len(), 4);
        assert_eq!(t.slot_of(s(1)), Some(0));
        assert_eq!(t.slot_of(s(3)), Some(2));
        assert_eq!(t.slot_of(s(4)), Some(3));
        assert_eq!(t.slot_of(s(5)), Some(1));
        assert_eq!(t.symbol_of(1), Some(s(5)));
    }

    #[test]
    fn wide_table_preserves_counts_through_swap_and_compaction() {
        let mut t = SymbolTable::new();
        for i in 0..513 {
            assert_eq!(t.inc(s(i)).unwrap(), (i, true));
            assert_eq!(t.inc(s(i)).unwrap(), (i, false));
        }
        assert_eq!(t.len(), 513);
        let wide_bytes = t.extra_requested_bytes();
        assert!(wide_bytes > 0);
        let lease = t.clone();
        assert_eq!(lease.extra_requested_bytes(), wide_bytes);
        assert!(!t.dec(s(0)));
        assert!(t.dec(s(0)));
        assert_eq!(t.slot_of(s(512)), Some(0));
        assert_eq!(t.count_of(0), 2);
        for i in 33..=512 {
            assert!(!t.dec(s(i)));
            assert!(t.dec(s(i)));
        }
        assert_eq!(t.len(), MAX_SYMBOLS);
        t.compact();
        assert_eq!(t.extra_requested_bytes(), 0);
        assert_eq!(lease.len(), 513);
        assert_eq!(lease.slot_of(s(512)), Some(512));
        for i in 1..=32 {
            let slot = t.slot_of(s(i)).unwrap();
            assert_eq!(t.symbol_of(slot), Some(s(i)));
            assert_eq!(t.count_of(slot), 2);
        }
    }
}
