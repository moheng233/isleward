use std::collections::{BTreeMap, BTreeSet};

use super::{BANKS, PAGE_BYTES, PoolConfig, PoolUsage};

const PAGE_WORDS: u32 = PAGE_BYTES as u32 / 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Span {
    pub bank: usize,
    pub first: u32,
    pub count: u32,
}

impl Span {
    pub fn end(self) -> u32 {
        self.first + self.count
    }
    pub fn size(self) -> u64 {
        u64::from(self.count) * 4
    }
    pub fn offset(self) -> u64 {
        u64::from(self.first) * 4
    }
}

/// 4 KiB 物理页按字追踪占用。子表/砖用紧排可变长 slice（可跨页，不跨 GPU buffer）；
/// 空闲区间合并和按大小重用，最后一段空闲回到零碎片的未用页尾部。没有搬移活对象。
struct Heap {
    end: u32,
    capacity: u32,
    used: u32,
    peak: u32,
    occupied_pages: u32,
    pages: Vec<u16>,
    by_address: BTreeMap<u32, u32>,
    by_size: BTreeSet<(u32, u32)>, // (words, first)
}

impl Heap {
    fn new(capacity: u32) -> Self {
        Self {
            end: 0,
            capacity,
            used: 0,
            peak: 0,
            occupied_pages: 0,
            pages: vec![0; (capacity / PAGE_WORDS) as usize],
            by_address: BTreeMap::new(),
            by_size: BTreeSet::new(),
        }
    }

    fn remove_hole(&mut self, first: u32, count: u32) {
        assert_eq!(self.by_address.remove(&first), Some(count));
        assert!(self.by_size.remove(&(count, first)));
    }

    fn insert_hole(&mut self, first: u32, count: u32) {
        assert!(self.by_address.insert(first, count).is_none());
        assert!(self.by_size.insert((count, first)));
    }

    fn alloc(&mut self, count: u32) -> Option<u32> {
        assert!(count != 0);
        let first = if let Some(&(available, first)) = self.by_size.range((count, 0)..).next() {
            self.remove_hole(first, available);
            if count < available {
                self.insert_hole(first + count, available - count);
            }
            first
        } else {
            if count > self.capacity - self.end {
                return None;
            }
            let first = self.end;
            self.end += count;
            first
        };
        self.used += count;
        self.update_pages(first, count, true);
        Some(first)
    }

    fn update_pages(&mut self, mut first: u32, count: u32, add: bool) {
        let end = first + count;
        while first < end {
            let page = first / PAGE_WORDS;
            let next = end.min((page + 1) * PAGE_WORDS);
            let n = (next - first) as u16;
            let used = &mut self.pages[page as usize];
            if add {
                self.occupied_pages += u32::from(*used == 0);
                *used += n;
                assert!(*used <= PAGE_WORDS as u16);
            } else {
                *used -= n;
                self.occupied_pages -= u32::from(*used == 0);
            }
            first = next;
        }
    }

    fn release(&mut self, mut first: u32, mut count: u32) {
        assert!(count != 0 && first + count <= self.end);
        if let Some((&left, &n)) = self.by_address.range(..=first).next_back() {
            assert!(left + n <= first);
            if left + n == first {
                self.remove_hole(left, n);
                self.used -= count;
                self.update_pages(first, count, false);
                first = left;
                count += n;
            } else {
                self.used -= count;
                self.update_pages(first, count, false);
            }
        } else {
            self.used -= count;
            self.update_pages(first, count, false);
        }
        if let Some((&right, &n)) = self.by_address.range(first..).next() {
            assert!(first + count <= right);
            if first + count == right {
                self.remove_hole(right, n);
                count += n;
            }
        }
        if first + count == self.end {
            self.end = first;
        } else {
            self.insert_hole(first, count);
        }
    }

    fn verify(&self, occupied: &mut [(u32, u32)]) -> bool {
        occupied.sort_unstable();
        let mut holes = self.by_address.iter();
        let mut cursor = 0;
        let mut used = 0;
        let mut pages = vec![0_u16; self.pages.len()];
        for &(first, count) in occupied.iter() {
            if count == 0 || first < cursor || first > self.end || count > self.end - first {
                return false;
            }
            if first != cursor
                && holes.next().map(|(&a, &b)| (a, b)) != Some((cursor, first - cursor))
            {
                return false;
            }
            cursor = first + count;
            used += count;
            let mut p = first;
            while p < cursor {
                let page = p / PAGE_WORDS;
                let end = ((page + 1) * PAGE_WORDS).min(cursor);
                pages[page as usize] += (end - p) as u16;
                p = end;
            }
        }
        cursor == self.end
            && holes.next().is_none()
            && used == self.used
            && pages == self.pages
            && pages.iter().filter(|&&n| n != 0).count() == self.occupied_pages as usize
            && self.by_size.len() == self.by_address.len()
            && self
                .by_address
                .iter()
                .all(|(&a, &b)| self.by_size.contains(&(b, a)))
    }
}

pub(super) struct Arenas([Heap; BANKS]);

impl Arenas {
    pub fn new(config: PoolConfig) -> Self {
        Self(config.bytes().map(|n| Heap::new((n / 4) as u32)))
    }

    pub fn alloc(&mut self, bank: usize, count: u32) -> Option<Span> {
        let first = self.0[bank].alloc(count)?;
        Some(Span { bank, first, count })
    }

    pub fn release(&mut self, s: Span) {
        self.0[s.bank].release(s.first, s.count);
    }
    pub fn free_bytes(&self, bank: usize) -> u64 {
        u64::from(self.0[bank].capacity - self.0[bank].used) * 4
    }
    pub fn used_prefix(&self, bank: usize) -> u64 {
        u64::from(self.0[bank].end) * 4
    }

    // Commit high-water only after successful admission; rollback doesn't change public counters.
    pub fn mark_peak(&mut self) {
        for h in &mut self.0 {
            h.peak = h.peak.max(h.used);
        }
    }

    pub fn usage(&self, retired_bytes: [u64; BANKS]) -> PoolUsage {
        let mut out = PoolUsage {
            retired_bytes,
            ..Default::default()
        };
        for (i, h) in self.0.iter().enumerate() {
            out.reserved_bytes[i] = u64::from(h.capacity) * 4;
            out.live_bytes[i] = u64::from(h.used) * 4 - retired_bytes[i];
            out.free_bytes[i] = self.free_bytes(i);
            out.occupied_pages[i] = h.occupied_pages;
            out.free_pages[i] = (h.capacity / PAGE_WORDS) - h.occupied_pages;
            out.peak_occupied_bytes[i] = u64::from(h.peak) * 4;
        }
        out
    }

    pub fn verify(&self, spans: &mut [Vec<(u32, u32)>; BANKS]) -> Option<usize> {
        self.0
            .iter()
            .zip(spans)
            .position(|(heap, occupied)| !heap.verify(occupied))
    }
}
