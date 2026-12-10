//! Shared GPU geometry pages. The residency state machine owns allocations and
//! decides when a range's old draws have been submitted/completed before reuse.

use std::{
    future::Future,
    num::NonZeroU64,
    ops::Range,
    task::{Context, Poll, Waker},
};

const COPY_ALIGN: u64 = wgpu::COPY_BUFFER_ALIGNMENT;
const DEFAULT_PAGE_BYTES: u64 = 2 * 1024 * 1024;
const MAX_PAGE_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ArenaError {
    InvalidSizes,
    TooLarge,
    Capacity,
    DeviceAllocation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GeometryStream {
    Rects = 0,
    Keys,
    Vertices,
    Indices,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct GeometrySizes {
    pub rects: u64,
    pub keys: u64,
    pub vertices: u64,
    pub indices: u64,
}

impl GeometrySizes {
    fn layout(self, alignment: u64, max_storage: u64) -> Result<CellLayout, ArenaError> {
        if self.keys == 0
            || (self.rects == 0 && self.indices == 0)
            || (self.vertices == 0) != (self.indices == 0)
        {
            return Err(ArenaError::InvalidSizes);
        }
        let sizes = [self.rects, self.keys, self.vertices, self.indices];
        let strides = [
            size_of::<voxel::surface_ir::RecordWords>() as u64,
            size_of::<super::entity_buffers::GpuMergeKey>() as u64,
            size_of::<super::abi::GpuTemplateVertex>() as u64,
            size_of::<u32>() as u64,
        ];
        if sizes.iter().zip(strides).any(|(n, stride)| n % stride != 0) {
            return Err(ArenaError::InvalidSizes);
        }
        if self.rects.max(self.keys) > max_storage {
            return Err(ArenaError::TooLarge);
        }
        let mut streams = std::array::from_fn(|_| 0..0);
        let mut end = 0;
        for (index, bytes) in sizes.into_iter().enumerate() {
            if bytes == 0 {
                continue;
            }
            // VBO/IBO are bound as slices; only the storage bindings require the
            // adapter's storage-offset alignment. All upload offsets are 4-byte aligned.
            let stream_align = if index <= GeometryStream::Keys as usize {
                alignment
            } else {
                COPY_ALIGN
            };
            let start = align_up(end, stream_align).ok_or(ArenaError::TooLarge)?;
            end = start.checked_add(bytes).ok_or(ArenaError::TooLarge)?;
            streams[index] = start..end;
        }
        // Trailing padding means every free range starts on an aligned boundary.
        let charged = align_up(end, alignment).ok_or(ArenaError::TooLarge)?;
        Ok(CellLayout {
            streams,
            charged,
            payload: sizes.into_iter().sum(),
        })
    }
}

fn align_up(value: u64, alignment: u64) -> Option<u64> {
    debug_assert!(alignment.is_power_of_two());
    value
        .checked_add(alignment - 1)
        .map(|n| n & !(alignment - 1))
}

#[derive(Debug)]
struct CellLayout {
    streams: [Range<u64>; 4],
    charged: u64,
    payload: u64,
}

/// Linear owner of a Cell's page range. Move it into `release` exactly once;
/// while it is live, several draw entries can borrow it.
#[derive(Debug)]
#[must_use]
pub(crate) struct GeometryAllocation {
    page: usize,
    base: u64,
    layout: CellLayout,
}

impl GeometryAllocation {
    pub fn page_id(&self) -> usize {
        self.page
    }

    pub fn charged_bytes(&self) -> u64 {
        self.layout.charged
    }

    pub fn upload_bytes(&self) -> u64 {
        self.layout.payload
    }

    fn range(&self, stream: GeometryStream) -> Range<u64> {
        let range = &self.layout.streams[stream as usize];
        self.base + range.start..self.base + range.end
    }
}

/// Sorted free ranges with immediate adjacent-range coalescing. All offsets
/// and capacities are aligned; no allocation from this list moves live data.
struct FreeRanges(Vec<Range<u64>>);

impl FreeRanges {
    fn new(bytes: u64) -> Self {
        Self(std::iter::once(0..bytes).collect())
    }

    fn take(&mut self, bytes: u64) -> Option<u64> {
        let i = self
            .0
            .iter()
            .position(|range| range.end - range.start >= bytes)?;
        let range = &mut self.0[i];
        let base = range.start;
        range.start += bytes;
        if range.is_empty() {
            self.0.remove(i);
        }
        Some(base)
    }

    fn give(&mut self, mut range: Range<u64>) {
        let mut i = self.0.partition_point(|free| free.start < range.start);
        if i > 0 {
            assert!(self.0[i - 1].end <= range.start);
            if self.0[i - 1].end == range.start {
                i -= 1;
                range.start = self.0.remove(i).start;
            }
        }
        if let Some(next) = self.0.get(i) {
            assert!(range.end <= next.start);
            if range.end == next.start {
                range.end = self.0.remove(i).end;
            }
        }
        self.0.insert(i, range);
    }
}

struct Page {
    buffer: wgpu::Buffer,
    free: FreeRanges,
    used: u64,
}

pub(crate) struct GeometryArena {
    pages: Vec<Option<Page>>,
    max_pages: usize,
    max_bytes: u64,
    max_page_bytes: u64,
    max_storage: u64,
    alignment: u64,
    page_count: usize,
    page_bytes: u64,
    page_creations: u64,
    charged_bytes: u64,
}

impl GeometryArena {
    pub fn new(device: &wgpu::Device, max_pages: usize, max_bytes: u64) -> Self {
        let limits = device.limits();
        let alignment = u64::from(limits.min_storage_buffer_offset_alignment).max(COPY_ALIGN);
        let max_page_bytes = limits.max_buffer_size.min(MAX_PAGE_BYTES) & !(alignment - 1);
        Self {
            pages: Vec::new(),
            max_pages,
            max_bytes,
            max_page_bytes,
            max_storage: limits.max_storage_buffer_binding_size,
            alignment,
            page_count: 0,
            page_bytes: 0,
            page_creations: 0,
            charged_bytes: 0,
        }
    }

    /// Includes empty retained pages that can be reused without a driver allocation.
    pub fn page_count(&self) -> usize {
        self.page_count
    }

    /// Sum of requested wgpu buffer sizes, not measured driver or VRAM bytes.
    pub fn page_bytes(&self) -> u64 {
        self.page_bytes
    }

    /// Bytes reserved by unreleased Cells including their alignment padding.
    pub fn charged_bytes(&self) -> u64 {
        self.charged_bytes
    }

    /// Successful physical page-buffer creations over the arena's lifetime.
    pub fn page_creations(&self) -> u64 {
        self.page_creations
    }

    pub fn reserve_sizes(
        &mut self,
        device: &wgpu::Device,
        sizes: GeometrySizes,
    ) -> Result<GeometryAllocation, ArenaError> {
        let layout = sizes.layout(self.alignment, self.max_storage)?;
        let bytes = layout.charged;
        if bytes > self.max_page_bytes || bytes > self.max_bytes {
            return Err(ArenaError::TooLarge);
        }
        for (id, slot) in self.pages.iter_mut().enumerate() {
            let Some(page) = slot else { continue };
            if let Some(base) = page.free.take(bytes) {
                page.used += bytes;
                self.charged_bytes += bytes;
                return Ok(GeometryAllocation {
                    page: id,
                    base,
                    layout,
                });
            }
        }

        // When a size-class change would hit either bound, release *only* empty
        // pages and only if freeing them suffices; a failed request cannot evict
        // live or partially uploaded allocations.
        let mut evict = Vec::new();
        let mut count = self.page_count;
        let mut remaining = self.max_bytes - self.page_bytes;
        if count >= self.max_pages || remaining < bytes {
            for (id, page) in self.pages.iter().enumerate() {
                if let Some(page) = page.as_ref().filter(|page| page.used == 0) {
                    evict.push(id);
                    count -= 1;
                    remaining += page.buffer.size();
                    if count < self.max_pages && remaining >= bytes {
                        break;
                    }
                }
            }
            if count >= self.max_pages || remaining < bytes {
                return Err(ArenaError::Capacity);
            }
        }
        for id in evict {
            let page = self.pages[id].take().unwrap();
            self.page_count -= 1;
            self.page_bytes -= page.buffer.size();
        }
        let page_bytes = bytes
            .max(DEFAULT_PAGE_BYTES)
            .next_power_of_two()
            .min(self.max_page_bytes)
            .min(remaining & !(self.alignment - 1));
        let buffer = create_page(device, page_bytes)?;
        let mut free = FreeRanges::new(page_bytes);
        let base = free.take(bytes).unwrap();
        let page = Page {
            buffer,
            free,
            used: bytes,
        };
        let id = if let Some(id) = self.pages.iter().position(Option::is_none) {
            self.pages[id] = Some(page);
            id
        } else {
            let id = self.pages.len();
            self.pages.push(Some(page));
            id
        };
        self.page_count += 1;
        self.page_bytes += page_bytes;
        self.page_creations += 1;
        self.charged_bytes += bytes;
        Ok(GeometryAllocation {
            page: id,
            base,
            layout,
        })
    }

    /// The caller must no longer have draws waiting to submit against this
    /// allocation. Already-submitted work is ordered before subsequent queue writes.
    pub fn release(&mut self, allocation: GeometryAllocation) {
        let page = self.pages[allocation.page].as_mut().unwrap();
        let bytes = allocation.charged_bytes();
        page.free.give(allocation.base..allocation.base + bytes);
        page.used -= bytes;
        self.charged_bytes -= bytes;
    }

    /// Write one 4-byte-aligned fragment; the caller tracks the shared frame budget.
    pub fn write(
        &self,
        queue: &wgpu::Queue,
        allocation: &GeometryAllocation,
        stream: GeometryStream,
        offset_bytes: u64,
        data: &[u8],
    ) {
        let range = allocation.range(stream);
        assert!(offset_bytes.is_multiple_of(COPY_ALIGN));
        assert!((data.len() as u64).is_multiple_of(COPY_ALIGN));
        assert!(offset_bytes <= range.end - range.start);
        assert!(data.len() as u64 <= range.end - range.start - offset_bytes);
        if !data.is_empty() {
            queue.write_buffer(self.buffer(allocation), range.start + offset_bytes, data);
        }
    }

    fn buffer(&self, allocation: &GeometryAllocation) -> &wgpu::Buffer {
        &self.pages[allocation.page].as_ref().unwrap().buffer
    }

    pub fn binding(
        &self,
        allocation: &GeometryAllocation,
        stream: GeometryStream,
    ) -> Option<wgpu::BufferBinding<'_>> {
        assert!(matches!(
            stream,
            GeometryStream::Rects | GeometryStream::Keys
        ));
        let range = allocation.range(stream);
        Some(wgpu::BufferBinding {
            buffer: self.buffer(allocation),
            offset: range.start,
            size: Some(NonZeroU64::new(range.end - range.start)?),
        })
    }

    pub fn slice(
        &self,
        allocation: &GeometryAllocation,
        stream: GeometryStream,
    ) -> Option<wgpu::BufferSlice<'_>> {
        let range = allocation.range(stream);
        (!range.is_empty()).then(|| self.buffer(allocation).slice(range))
    }
}

/// Largest aligned copy size that fits both the pending stream and frame budget.
pub(crate) fn upload_fragment_bytes(remaining_stream: u64, remaining_frame: u64) -> u64 {
    remaining_stream.min(remaining_frame) & !(COPY_ALIGN - 1)
}

fn create_page(device: &wgpu::Device, bytes: u64) -> Result<wgpu::Buffer, ArenaError> {
    let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("shared cell geometry page"),
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::VERTEX
            | wgpu::BufferUsages::INDEX
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    // wgpu-core's `pop_error_scope` returns `Ready` for native backends. Never
    // register an unconfirmed allocation on a backend with asynchronous scopes.
    let mut context = Context::from_waker(Waker::noop());
    let errors = [
        std::pin::pin!(validation.pop()).poll(&mut context),
        std::pin::pin!(internal.pop()).poll(&mut context),
        std::pin::pin!(oom.pop()).poll(&mut context),
    ];
    if errors
        .iter()
        .any(|status| !matches!(status, Poll::Ready(None)))
    {
        return Err(ArenaError::DeviceAllocation);
    }
    Ok(buffer)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_aligns_bindings_and_accounts_without_padding_upload() {
        let layout = GeometrySizes {
            rects: 24,
            keys: 32,
            vertices: 108,
            indices: 12,
        }
        .layout(256, 1024)
        .unwrap();
        assert_eq!(layout.streams, [0..24, 256..288, 288..396, 396..408]);
        assert_eq!(layout.charged, 512);
        assert_eq!(layout.payload, 176);
    }

    #[test]
    fn ranges_reuse_holes_and_coalesce_in_both_directions() {
        let mut intervals = FreeRanges::new(1024);
        assert_eq!(intervals.take(256), Some(0));
        assert_eq!(intervals.take(256), Some(256));
        assert_eq!(intervals.take(256), Some(512));
        intervals.give(0..256);
        intervals.give(512..768);
        assert_eq!(intervals.take(768), None);
        assert_eq!(intervals.take(256), Some(0));
        intervals.give(0..256);
        intervals.give(256..512);
        assert_eq!(intervals.take(1024), Some(0));
        assert_eq!(intervals.take(256), None);
    }

    #[test]
    fn device_limit_and_bad_stream_lengths_reject_before_allocating() {
        let sizes = GeometrySizes {
            rects: 40,
            keys: 16,
            ..Default::default()
        };
        assert_eq!(sizes.layout(256, 32).unwrap_err(), ArenaError::TooLarge);
        let invalid = GeometrySizes { rects: 4, ..sizes };
        assert_eq!(
            invalid.layout(256, 1024).unwrap_err(),
            ArenaError::InvalidSizes
        );
        let overflow = GeometrySizes {
            rects: !7u64,
            ..sizes
        };
        assert_eq!(
            overflow.layout(256, u64::MAX).unwrap_err(),
            ArenaError::TooLarge
        );
    }

    #[test]
    fn fragmented_writes_never_exceed_the_frame_budget() {
        let mut pending = 128;
        let mut chunks = Vec::new();
        for budget in [3, 41, 41, 41, 41] {
            let bytes = upload_fragment_bytes(pending, budget);
            assert!(bytes <= budget && bytes.is_multiple_of(COPY_ALIGN));
            pending -= bytes;
            chunks.push(bytes);
        }
        assert_eq!(chunks, [0, 40, 40, 40, 8]);
        assert_eq!(pending, 0);
    }

    #[test]
    fn physical_pages_are_reused_and_capacity_is_not_overcommitted() {
        use crate::gpu::test_support::headless::HeadlessContext;
        let Ok(ctx) = HeadlessContext::create() else {
            return;
        };
        let a = u64::from(ctx.device.limits().min_storage_buffer_offset_alignment).max(COPY_ALIGN);
        let small = GeometrySizes {
            rects: 8,
            keys: 16,
            ..Default::default()
        };
        let cap = small.layout(a, u64::MAX).unwrap().charged * 2;
        let mut arena = GeometryArena::new(&ctx.device, 1, cap);
        let first = arena.reserve_sizes(&ctx.device, small).unwrap();
        let second = arena.reserve_sizes(&ctx.device, small).unwrap();
        assert_eq!(first.page_id(), second.page_id());
        assert_ne!(first.base, second.base);
        assert_eq!(
            (
                arena.page_count(),
                arena.page_bytes(),
                arena.charged_bytes()
            ),
            (1, cap, cap)
        );
        assert_eq!(
            arena.reserve_sizes(&ctx.device, small).unwrap_err(),
            ArenaError::Capacity
        );
        assert_eq!(arena.page_creations(), 1);
        let first_base = first.base;
        arena.release(first);
        let reused = arena.reserve_sizes(&ctx.device, small).unwrap();
        assert_eq!(reused.base, first_base);
        assert_eq!(arena.page_creations(), 1);
        arena.release(second);
        arena.release(reused);
        assert_eq!(arena.charged_bytes(), 0);
    }
}
