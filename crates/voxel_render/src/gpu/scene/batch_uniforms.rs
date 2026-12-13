use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

use super::prepare_profile::{PreparePhase, PrepareRecorder};
use crate::gpu::abi::DrawUniform;

pub(super) const UNIFORM_BYTES: u64 = std::mem::size_of::<DrawUniform>() as u64;
const PAGE_SLOTS: u32 = u128::BITS;
const MAX_POOL_BYTES: u64 = 4 * 1024 * 1024;

/// GPU backing layout for the optional instance-uniform batch pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchUniformLayout {
    pub record_bytes: u64,
    /// Effective common alignment of uniform binding offsets and queue writes.
    pub offset_alignment_bytes: u64,
    pub stride_bytes: u64,
    pub slots_per_page: u32,
    pub page_bytes: u64,
    /// Cap on shared GPU pages and, separately, their equal-size CPU mirrors.
    /// Cells that cannot obtain a shared slot use dedicated uniform buffers.
    pub max_pool_bytes: u64,
}

impl BatchUniformLayout {
    fn new(limits: &wgpu::Limits, max_pool_bytes: u64) -> Self {
        let uniform_alignment = u64::from(limits.min_uniform_buffer_offset_alignment).max(1);
        let mut offset_alignment_bytes = uniform_alignment;
        while !offset_alignment_bytes.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT) {
            offset_alignment_bytes += uniform_alignment;
        }
        let stride_bytes = UNIFORM_BYTES.next_multiple_of(offset_alignment_bytes);
        let max_page_bytes = limits.max_buffer_size.min(max_pool_bytes);
        assert!(
            max_page_bytes >= UNIFORM_BYTES,
            "at least one uniform must fit"
        );
        let slots_per_page = 1
            + ((max_page_bytes - UNIFORM_BYTES) / stride_bytes).min(u64::from(PAGE_SLOTS - 1))
                as u32;
        let page_bytes = u64::from(slots_per_page - 1) * stride_bytes + UNIFORM_BYTES;
        Self {
            record_bytes: UNIFORM_BYTES,
            offset_alignment_bytes,
            stride_bytes,
            slots_per_page,
            page_bytes,
            max_pool_bytes,
        }
    }

    fn offset(self, index: u32) -> usize {
        debug_assert!(index < self.slots_per_page);
        (u64::from(index) * self.stride_bytes) as usize
    }

    fn slot_mask(self) -> u128 {
        u128::MAX >> (PAGE_SLOTS - self.slots_per_page)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct UniformSlot {
    page: usize,
    index: u32,
}

pub(super) enum CellUniform {
    Dedicated(wgpu::Buffer),
    Paged(UniformSlot),
}

impl CellUniform {
    pub(super) fn new(device: &wgpu::Device, pages: &mut Option<UniformPages>) -> Self {
        if let Some(slot) = pages.as_mut().and_then(|pages| pages.allocate(device)) {
            return Self::Paged(slot);
        }
        Self::Dedicated(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene cell uniform"),
            size: UNIFORM_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }))
    }

    pub(super) fn binding<'a>(
        &'a self,
        pages: Option<&'a UniformPages>,
    ) -> wgpu::BufferBinding<'a> {
        match self {
            Self::Dedicated(buffer) => buffer.as_entire_buffer_binding(),
            Self::Paged(slot) => {
                let pool = pages.expect("paged cell must have a uniform pool");
                wgpu::BufferBinding {
                    buffer: &pool.pages[&slot.page].buffer,
                    offset: pool.layout.offset(slot.index) as u64,
                    size: wgpu::BufferSize::new(UNIFORM_BYTES),
                }
            }
        }
    }
}

/// Exactly one CPU mirror per backing buffer. Slot payloads not marked dirty
/// are never sent. Interior alignment padding starts zero and stays zero.
struct StagedPage {
    bytes: Box<[u8]>,
    dirty: u128,
}

impl StagedPage {
    fn new(layout: BatchUniformLayout) -> Self {
        Self {
            bytes: vec![0; layout.page_bytes as usize].into_boxed_slice(),
            dirty: 0,
        }
    }

    fn stage(&mut self, layout: BatchUniformLayout, index: u32, data: &[u8]) {
        let start = layout.offset(index);
        self.bytes[start..start + UNIFORM_BYTES as usize].copy_from_slice(data);
        self.dirty |= 1 << index;
    }

    fn next_run(&mut self, layout: BatchUniformLayout) -> Option<Range<usize>> {
        if self.dirty == 0 {
            return None;
        }
        let first = self.dirty.trailing_zeros();
        let end = first + (self.dirty >> first).trailing_ones();
        // `end` is in 1..=128. Keeping only bits above it also handles a
        // full 128-slot run without a shift by 128.
        self.dirty &= !(u128::MAX >> (PAGE_SLOTS - end));
        Some(layout.offset(first)..layout.offset(end - 1) + UNIFORM_BYTES as usize)
    }
}

struct UniformPage {
    buffer: wgpu::Buffer,
    staged: StagedPage,
    free: u128,
}

pub(super) struct UniformPages {
    layout: BatchUniformLayout,
    pages: BTreeMap<usize, UniformPage>,
    available: BTreeSet<usize>,
    next_page: usize,
    used_slots: u64,
    fallback_cells: u64,
}

impl UniformPages {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        Self::with_budget(&device.limits(), MAX_POOL_BYTES)
    }

    pub(super) fn with_budget(limits: &wgpu::Limits, max_pool_bytes: u64) -> Self {
        Self {
            layout: BatchUniformLayout::new(limits, max_pool_bytes),
            pages: BTreeMap::new(),
            available: BTreeSet::new(),
            next_page: 0,
            used_slots: 0,
            fallback_cells: 0,
        }
    }

    pub(super) fn layout(&self) -> BatchUniformLayout {
        self.layout
    }

    fn capacity_bytes(&self) -> u64 {
        self.page_count() as u64 * self.layout.page_bytes
    }

    pub(super) fn page_count(&self) -> usize {
        self.pages.len()
    }

    pub(super) fn used_slots(&self) -> u64 {
        self.used_slots
    }

    pub(super) fn resident_bytes(&self) -> u64 {
        self.capacity_bytes() + self.fallback_cells * UNIFORM_BYTES
    }

    pub(super) fn fallback_cells(&self) -> u64 {
        self.fallback_cells
    }

    fn allocate(&mut self, device: &wgpu::Device) -> Option<UniformSlot> {
        let page = if let Some(&page) = self.available.first() {
            page
        } else {
            if self.capacity_bytes() + self.layout.page_bytes > self.layout.max_pool_bytes {
                self.fallback_cells += 1;
                return None;
            }
            let page = self.next_page;
            // IDs are never reused, and dropped pages leave no tombstones.
            self.next_page = page.checked_add(1).expect("uniform page IDs exhausted");
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene cell uniform page"),
                size: self.layout.page_bytes,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.pages.insert(
                page,
                UniformPage {
                    buffer,
                    staged: StagedPage::new(self.layout),
                    free: self.layout.slot_mask(),
                },
            );
            self.available.insert(page);
            page
        };
        let entry = self.pages.get_mut(&page).expect("available uniform page");
        let index = entry.free.trailing_zeros();
        entry.free &= entry.free - 1;
        if entry.free == 0 {
            self.available.remove(&page);
        }
        self.used_slots += 1;
        Some(UniformSlot { page, index })
    }

    /// Called only once the owning cell's retirement completion is observed.
    pub(super) fn release(&mut self, uniform: CellUniform) {
        let CellUniform::Paged(slot) = uniform else {
            self.fallback_cells -= 1;
            return;
        };
        let page = self
            .pages
            .get_mut(&slot.page)
            .expect("retired uniform page");
        let bit = 1 << slot.index;
        debug_assert!(page.free & bit == 0 && page.staged.dirty & bit == 0);
        page.free |= bit;
        self.used_slots -= 1;
        if page.free == self.layout.slot_mask() {
            self.pages.remove(&slot.page);
            self.available.remove(&slot.page);
        } else {
            self.available.insert(slot.page);
        }
    }

    pub(super) fn stage(&mut self, slot: UniformSlot, data: &[u8]) {
        let page = self.pages.get_mut(&slot.page).expect("active uniform page");
        debug_assert_eq!(page.free & (1 << slot.index), 0);
        page.staged.stage(self.layout, slot.index, data);
    }

    /// Returns actual shared-buffer calls and bytes, including interior padding.
    pub(super) fn flush(
        &mut self,
        queue: &wgpu::Queue,
        profiler: &mut impl PrepareRecorder,
    ) -> (u64, u64) {
        let mut calls = 0;
        let mut bytes = 0;
        for page in self.pages.values_mut() {
            while let Some(run) = page.staged.next_run(self.layout) {
                let offset = run.start as u64;
                let data = &page.staged.bytes[run];
                profiler.end(PreparePhase::UniformPack);
                queue.write_buffer(&page.buffer, offset, data);
                profiler.end(PreparePhase::QueueWrite);
                profiler.write_queue(data.len());
                calls += 1;
                bytes += data.len() as u64;
            }
        }
        (calls, bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> BatchUniformLayout {
        BatchUniformLayout::new(
            &wgpu::Limits {
                min_uniform_buffer_offset_alignment: 256,
                ..Default::default()
            },
            MAX_POOL_BYTES,
        )
    }

    #[test]
    fn layout_respects_binding_copy_and_device_limits() {
        assert_eq!(layout().stride_bytes, 256);
        assert_eq!(layout().slots_per_page, 128);
        assert_eq!(layout().page_bytes, 127 * 256 + 144);
        let max_pages = layout().max_pool_bytes / layout().page_bytes;
        assert!(max_pages * layout().page_bytes <= MAX_POOL_BYTES);
        assert!((max_pages + 1) * layout().page_bytes > MAX_POOL_BYTES);

        let limits = wgpu::Limits {
            min_uniform_buffer_offset_alignment: 50,
            max_buffer_size: 544,
            ..Default::default()
        };
        let compact = BatchUniformLayout::new(&limits, MAX_POOL_BYTES);
        assert_eq!(compact.offset_alignment_bytes, 100);
        assert_eq!(compact.stride_bytes, 200);
        assert_eq!(compact.slots_per_page, 3);
        assert_eq!(compact.page_bytes, limits.max_buffer_size);
        let capped = BatchUniformLayout::new(&limits, UNIFORM_BYTES);
        assert_eq!(capped.slots_per_page, 1);
        assert_eq!(capped.page_bytes, UNIFORM_BYTES);
        assert_eq!(capped.slot_mask(), 1);
    }

    #[test]
    fn runs_omit_clean_slots_and_trailing_padding() {
        let layout = layout();
        let mut page = StagedPage::new(layout);
        let stable = [0x66; UNIFORM_BYTES as usize];
        page.stage(layout, 3, &stable);
        assert_eq!(page.next_run(layout), Some(768..912));

        let first = [0xaa; UNIFORM_BYTES as usize];
        let second = [0xbb; UNIFORM_BYTES as usize];
        let isolated = [0xcc; UNIFORM_BYTES as usize];
        for (i, data) in [(4, &isolated), (2, &second), (1, &first)] {
            page.stage(layout, i, data);
        }
        let run = page.next_run(layout).unwrap();
        assert_eq!(run, 256..656);
        let payload = &page.bytes[run];
        assert_eq!(payload[..144], first);
        assert_eq!(payload[144..256], [0; 112]);
        assert_eq!(payload[256..], second);
        let run = page.next_run(layout).unwrap();
        assert_eq!(run, 1024..1168);
        assert_eq!(page.bytes[run], isolated);
        assert_eq!(page.next_run(layout), None);
        assert_eq!(page.bytes[768..912], stable);
    }

    #[test]
    fn full_and_alternating_128_slot_masks_stay_within_page() {
        let layout = layout();
        let mut page = StagedPage::new(layout);
        let record = [1; UNIFORM_BYTES as usize];
        for i in (0..PAGE_SLOTS).rev() {
            page.stage(layout, i, &record);
        }
        assert_eq!(page.next_run(layout), Some(0..layout.page_bytes as usize));
        assert_eq!(page.next_run(layout), None);

        for i in (1..PAGE_SLOTS).step_by(2) {
            page.stage(layout, i, &record);
        }
        for i in (1..PAGE_SLOTS).step_by(2) {
            let start = layout.offset(i);
            assert_eq!(page.next_run(layout), Some(start..start + 144));
        }
        assert_eq!(page.next_run(layout), None);
    }
}
