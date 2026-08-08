//! 持久 GPU 源堆与稳定平面任务构造（PLAN §9.2 缓冲区清单前 3 行）。
//!
//! 本模块落地 Phase 4 切片二：
//!
//! - **条带记录堆**：持久不可变 [`RecordWords`] 段，`STORAGE | COPY_DST`
//!   （debug 可加 `COPY_SRC`）；
//! - **源段描述符堆**：[`GpuSourceSegment`] 数组（G0 binding 1 需要），按
//!   upload range 分配，持久；
//! - **模板堆**：[`GpuTemplateInstance`] 数组，`STORAGE | COPY_DST`；
//! - **key 表**：[`GpuMergeKey`] 数组，`STORAGE | COPY_DST`；key 表全局唯一，
//!   首次分配固定从 offset 0 开始、后续相同表复用，切片三按 offset 0 绑定；
//!   空表不上传也不建立 shadow（避免锁死后续首个非空表）；
//! - [`SourceHeap::upload_region`] 构造稳定的 [`GpuPlaneTask`] CPU 列表，
//!   每个 task 引用完整当前来源描述符 range；
//! - 固定容量：超容量显式错误，不自动扩容、不裁剪、不部分发布；
//! - 描述符/模板 upload range 按 [`SubmissionId`] 延迟回收；条带物理段只在
//!   CPU [`StripeSourceArena`] 已标记并 `collect_retired` 后才回收。
//!
//! 本切片**不实现** mesher / workspace / pipeline / bind group / headless
//! 读回；`GpuPlaneTask` 由 [`SourceHeap`] 返回，切片三的 Mesher 负责上传
//! plane task buffer。
//!
//! ## 资源所有权
//!
//! CPU [`StripeSourceArena`] 是当前/历史源段生命周期的权威。`SourceHeap`
//! **不主动**调用 `arena.retire_after`——相同 `SegmentId` 可能仍是当前 CPU
//! source 或被其他 upload 复用。条带物理 range 仅在
//! [`SourceHeap::collect_retired_segments`] 看到 arena 已回收的 ID 后释放。
//! 若一个 CPU 段被多个 upload 复用仍安全：调用方只有等所有引用它的 GPU
//! submission 完成后才给 arena 设置正确的 `retire_after`。
//!
//! ## 事务性
//!
//! [`SourceHeapState::plan_upload`] 在可 Clone 的 first-fit
//! [`RangeAllocator`] 副本上 dry-run 全部新段/描述符/模板/key 分配；任一
//! 校验或分配失败返回 [`SourceHeapError`]，且不修改任何状态、不产生
//! upload id、不调用 `queue.write_buffer`。只有全部成功才 commit。

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use voxel::model::RegionKey;
use voxel::surface_ir::codec::{MergeKeyId, SurfaceRecord};
use voxel::surface_ir::{RecordWords, SurfaceFamily, SurfaceFamilyInfo};

use crate::cpu::cache::{CpuStripeCache, PlaneLineSource, PlaneSource};
use crate::cpu::journal::BuildToken;
use crate::cpu::source_arena::{SegmentId, StripeSourceArena, SubmissionId};
use crate::gpu::abi::{
    GpuMergeKey, GpuPlaneTask, GpuSourceSegment, GpuTemplateInstance, LAYER_CODE_MASK,
    LAYER_CODE_SHIFT, REGION_BLOCKS_AXIS, SOURCE_SEGMENT_FLAG_COLUMN_MASK_VALID,
    SOURCE_SEGMENT_FLAG_PACKED_PLANE,
};

// ---------------------------------------------------------------------------
// 物理字节常量（元素 → 字节）
// ---------------------------------------------------------------------------

/// `RecordWords` 物理字节数（8B，ABI 编译期锁定）。
const RECORD_WORDS_BYTES: u64 = std::mem::size_of::<RecordWords>() as u64;
/// `GpuSourceSegment` 物理字节数（16B）。
const SEGMENT_DESCRIPTOR_BYTES: u64 = std::mem::size_of::<GpuSourceSegment>() as u64;
/// `GpuTemplateInstance` 物理字节数（32B）。
const TEMPLATE_INSTANCE_BYTES: u64 = std::mem::size_of::<GpuTemplateInstance>() as u64;
/// `GpuMergeKey` 物理字节数（32B）。
const MERGE_KEY_BYTES: u64 = std::mem::size_of::<GpuMergeKey>() as u64;

// ---------------------------------------------------------------------------
// 配置与容量校验
// ---------------------------------------------------------------------------

/// 源堆容量配置（固定容量，不自动扩容）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceHeapConfig {
    /// 条带记录堆元素容量（`RecordWords` 为单位）。
    pub stripe_word_capacity: u32,
    /// 源段描述符堆元素容量（`GpuSourceSegment` 为单位）。
    pub segment_capacity: u32,
    /// 模板堆元素容量（`GpuTemplateInstance` 为单位）。
    pub template_capacity: u32,
    /// key 表元素容量（`GpuMergeKey` 为单位）。
    pub key_capacity: u32,
    /// debug 构建为条带记录/源段描述符缓冲追加 `COPY_SRC`。
    pub debug_copy_src: bool,
}

impl Default for SourceHeapConfig {
    /// 推荐容量（低于常见 128 MiB storage binding 上限；低 limits 设备上
    /// [`SourceHeap::new`] 必须返回错误而非截断）。
    fn default() -> Self {
        Self {
            stripe_word_capacity: 1 << 20,
            segment_capacity: 1 << 16,
            template_capacity: 1 << 16,
            key_capacity: u16::MAX as u32 + 1,
            debug_copy_src: false,
        }
    }
}

/// 缓冲字节尺寸（[`validate_config`] 的结果）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceHeapSizes {
    /// 条带记录堆字节数。
    pub stripe_bytes: u64,
    /// 源段描述符堆字节数。
    pub segment_bytes: u64,
    /// 模板堆字节数。
    pub template_bytes: u64,
    /// key 表字节数。
    pub key_bytes: u64,
}

/// 校验配置并计算缓冲字节尺寸（对照设备 limits；任何失败返回结构化错误，
/// 不 panic、不截断）。
pub fn validate_config(
    config: &SourceHeapConfig,
    limits: &wgpu::Limits,
) -> Result<SourceHeapSizes, SourceHeapError> {
    if config.stripe_word_capacity == 0 {
        return Err(SourceHeapError::ZeroCapacity("stripe_word_capacity"));
    }
    if config.segment_capacity == 0 {
        return Err(SourceHeapError::ZeroCapacity("segment_capacity"));
    }
    if config.template_capacity == 0 {
        return Err(SourceHeapError::ZeroCapacity("template_capacity"));
    }
    if config.key_capacity == 0 {
        return Err(SourceHeapError::ZeroCapacity("key_capacity"));
    }
    // 逐个 checked_mul 成字节尺寸。
    let stripe_bytes = u64::from(config.stripe_word_capacity)
        .checked_mul(RECORD_WORDS_BYTES)
        .ok_or(SourceHeapError::ByteSizeOverflow("stripe_records"))?;
    let segment_bytes = u64::from(config.segment_capacity)
        .checked_mul(SEGMENT_DESCRIPTOR_BYTES)
        .ok_or(SourceHeapError::ByteSizeOverflow("source_segments"))?;
    let template_bytes = u64::from(config.template_capacity)
        .checked_mul(TEMPLATE_INSTANCE_BYTES)
        .ok_or(SourceHeapError::ByteSizeOverflow("templates"))?;
    let key_bytes = u64::from(config.key_capacity)
        .checked_mul(MERGE_KEY_BYTES)
        .ok_or(SourceHeapError::ByteSizeOverflow("keys"))?;
    // 设备 limits：storage 单 binding 上限 + 总缓冲上限。
    let max_binding = limits.max_storage_buffer_binding_size;
    for (resource, size) in [
        ("stripe_records", stripe_bytes),
        ("source_segments", segment_bytes),
        ("templates", template_bytes),
        ("keys", key_bytes),
    ] {
        if size > max_binding {
            return Err(SourceHeapError::BufferTooLarge {
                resource,
                size,
                limit: max_binding,
            });
        }
        if size > limits.max_buffer_size {
            return Err(SourceHeapError::BufferTooLarge {
                resource,
                size,
                limit: limits.max_buffer_size,
            });
        }
    }
    Ok(SourceHeapSizes {
        stripe_bytes,
        segment_bytes,
        template_bytes,
        key_bytes,
    })
}

// ---------------------------------------------------------------------------
// 错误
// ---------------------------------------------------------------------------

/// 源堆操作的结构化错误（不 panic、不静默裁剪）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceHeapError {
    /// 配置容量为零。
    ZeroCapacity(&'static str),
    /// 容量 → 字节尺寸溢出。
    ByteSizeOverflow(&'static str),
    /// 缓冲字节尺寸超过设备限制。
    BufferTooLarge {
        /// 缓冲名。
        resource: &'static str,
        /// 请求字节数。
        size: u64,
        /// 设备限制。
        limit: u64,
    },
    /// `cache.baked_revision() != token.target_revision`。
    TokenRevisionMismatch {
        /// 令牌目标版本。
        expected: u64,
        /// 缓存实际版本。
        actual: u64,
    },
    /// 来源平面区域与上传目标区域不匹配。
    PlaneRegionMismatch {
        /// 规范排序后的 plane 索引。
        index: usize,
    },
    /// 来源平面 `target_revision` 与令牌不匹配。
    PlaneRevisionMismatch {
        /// 规范排序后的 plane 索引。
        index: usize,
        /// 令牌目标版本。
        expected: u64,
        /// 平面实际版本。
        actual: u64,
    },
    /// 同一 (family, layer) 重复。
    DuplicatePlane {
        /// 族编号。
        family: u32,
        /// 层。
        layer: i16,
    },
    /// `build_epoch` 溢出 u32（不能截断）。
    BuildEpochOverflow(u64),
    /// 层无法编码进 `layer_code` 位段（与 `SurfaceRecord::encode` 一致拒绝）。
    LayerOutOfRange {
        /// 族编号。
        family: u32,
        /// 层。
        layer: i16,
    },
    /// `stripe_segments.len() != stripe_line_sources.len()`。
    StripesMismatch {
        /// 规范排序后的 plane 索引。
        index: usize,
        /// 段引用数。
        segments: usize,
        /// 行来源侧车数。
        line_sources: usize,
    },
    /// 引用了竞技场中不存在的段。
    MissingSegment {
        /// 规范排序后的 plane 索引。
        index: usize,
        /// 段 ID。
        segment: SegmentId,
    },
    /// Phase 2 `PlaneSource.template_segments` 必须恒空（无 template arena）。
    TemplateSegmentsUnsupported {
        /// 规范排序后的 plane 索引。
        index: usize,
    },
    /// key 表与已上传表不同（拒绝覆盖仍被在途 build 引用的 key buffer）。
    KeyTableMismatch,
    /// 固定容量不足（不自动扩容、不裁剪、不部分发布）。
    Capacity {
        /// 资源名。
        resource: &'static str,
        /// 请求元素数。
        requested: u32,
        /// 当前最大连续空闲元素数。
        available: u32,
    },
    /// 上传 ID 单调递增溢出。
    UploadIdOverflow,
    /// 长度/索引从 `usize` 转换到 `u32` 溢出（不静默截断）。
    CountOverflow {
        /// 计数来源名。
        resource: &'static str,
        /// 溢出前的实际值。
        value: usize,
    },
    /// 来源区块沿 family u 轴越出区域区块范围。
    ColumnBlockOutOfRange {
        /// 规范排序后的 plane 索引。
        plane: usize,
        /// 段在平面内下标。
        segment: usize,
        /// family 的 u 轴（0/1/2）。
        axis: u8,
        /// 世界区块坐标分量。
        world_block: i32,
        /// 区域区块原点分量。
        origin: i32,
    },
    /// 世界区块坐标与区域原点的 i32 减法溢出（极端坐标）。
    ColumnBlockCoordinateOverflow {
        /// family 的 u 轴（0/1/2）。
        axis: u8,
        /// 世界区块坐标分量。
        world_block: i32,
        /// 区域区块原点分量。
        origin: i32,
    },
    /// 未知 upload id。
    UnknownUpload(SourceUploadId),
}

// ---------------------------------------------------------------------------
// first-fit 元素分配器（可 Clone，dry-run 事务性）
// ---------------------------------------------------------------------------

/// 固定容量 first-fit 元素分配器（以元素为单位，非字节）。
///
/// 可 [`Clone`]（事务性 dry-run）；[`free`](Self::free) 合并相邻 free 区间；
/// 容量固定，不自动扩容。分配/释放是纯内存操作，不接触 GPU。
#[derive(Clone, Debug, PartialEq, Eq)]
struct RangeAllocator {
    /// 总容量（元素）。
    capacity: u32,
    /// 空闲区间（升序，(start, len)）。
    free: Vec<(u32, u32)>,
}

impl RangeAllocator {
    fn new(capacity: u32) -> Self {
        debug_assert!(capacity > 0, "容量必须非零");
        Self {
            capacity,
            free: vec![(0, capacity)],
        }
    }

    /// first-fit 分配 `len` 个元素，返回起始下标（无足够区间 → `None`）。
    fn alloc(&mut self, len: u32) -> Option<u32> {
        if len == 0 || len > self.capacity {
            return None;
        }
        for i in 0..self.free.len() {
            let (start, avail) = self.free[i];
            if avail >= len {
                if avail == len {
                    self.free.remove(i);
                } else {
                    self.free[i] = (start + len, avail - len);
                }
                return Some(start);
            }
        }
        None
    }

    /// 释放 `[start, start+len)` 并合并相邻 free 区间。
    fn free(&mut self, start: u32, len: u32) {
        debug_assert!(len > 0, "释放长度必须非零");
        debug_assert!(
            start
                .checked_add(len)
                .is_some_and(|end| end <= self.capacity),
            "释放区间越出容量"
        );
        let mut i = 0;
        while i < self.free.len() && self.free[i].0 < start {
            i += 1;
        }
        // 与左侧相邻：先并入左侧，再看是否与右侧连续并一并合并。
        if i > 0 && self.free[i - 1].0 + self.free[i - 1].1 == start {
            self.free[i - 1].1 += len;
            if i < self.free.len() && self.free[i - 1].0 + self.free[i - 1].1 == self.free[i].0 {
                self.free[i - 1].1 += self.free[i].1;
                self.free.remove(i);
            }
            return;
        }
        // 与右侧相邻：并入右侧。
        if i < self.free.len() && start + len == self.free[i].0 {
            self.free[i] = (start, len + self.free[i].1);
            return;
        }
        self.free.insert(i, (start, len));
    }

    /// 当前最大连续空闲区间（容量不足诊断用）。
    fn max_free(&self) -> u32 {
        self.free.iter().map(|(_, len)| *len).max().unwrap_or(0)
    }
}

// ---------------------------------------------------------------------------
// 上传身份与 live 记录
// ---------------------------------------------------------------------------

/// 源上传 ID（单调递增；`checked_add`，溢出显式错误）。
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct SourceUploadId(pub u64);

/// 一次 live upload 持有的 GPU 区间（按 `SubmissionId` 延迟回收）。
#[derive(Clone, Debug, PartialEq, Eq)]
struct LiveUpload {
    /// 源段描述符区间起始（`source_segments` 数组）。
    segment_begin: u32,
    /// 源段描述符数量。
    segment_count: u32,
    /// 模板区间起始（`templates` 数组）。
    template_begin: u32,
    /// 模板数量。
    template_count: u32,
    /// 标记在指定 submission 完成后可回收（`None` = 尚未标记）。
    retire_after: Option<SubmissionId>,
}

// ---------------------------------------------------------------------------
// 规划（纯 CPU，不触 GPU）
// ---------------------------------------------------------------------------

/// 一次 `upload_region` 的完整规划结果（dry-run 成功后 commit）。
#[derive(Clone, Debug)]
struct PlannedUpload {
    /// 本次上传 ID。
    upload_id: SourceUploadId,
    /// commit 后应设置的 `next_upload_id`。
    next_upload_id: u64,
    /// 稳定排序后的平面任务（`segment_begin` 指向全局描述符数组）。
    plane_tasks: Vec<GpuPlaneTask>,
    /// 全局描述符数组中的连续区间起始。
    descriptor_begin: u32,
    /// 按 plane 顺序排列的描述符（每 (plane, segment) 引用一个）。
    descriptor_entries: Vec<GpuSourceSegment>,
    /// 模板区间起始。
    template_begin: u32,
    /// 模板条目（转换后，顺序 = `templates_for_region` 稳定序）。
    template_entries: Vec<GpuTemplateInstance>,
    /// key 区间起始（恒 0：key 表全局唯一，首次分配从 offset 0 开始，且
    /// key buffer 永不回收重分配，故复用/空表路径也恒为 0）。
    key_begin: u32,
    /// key 条目数。
    key_count: u32,
    /// key 条目（转换后）。
    key_entries: Vec<GpuMergeKey>,
    /// 本次是否需要写 key buffer（首次；相同则复用）。
    key_upload: bool,
    /// 需要上传的新物理段（(段 ID, 字节偏移, 数据)），去重后每段一次。
    new_segments: Vec<(SegmentId, u64, Arc<[RecordWords]>)>,
    /// 新分配的物理记录 range（commit 写入 `segment_map`）。
    new_stripe_ranges: Vec<(SegmentId, (u32, u32))>,
    /// 段 ID 按首次出现顺序去重（供调用方标记 CPU arena 段 retire）。
    source_segment_ids: Vec<SegmentId>,
    /// 复用已上传物理 range 的段引用数。
    reused_segments: u32,
    /// 本次实际写入字节数（不含复用）。
    uploaded_bytes: u64,
    /// dry-run 后的分配器（commit 回写）。
    stripe_alloc: RangeAllocator,
    /// dry-run 后的分配器（commit 回写）。
    segment_alloc: RangeAllocator,
    /// dry-run 后的分配器（commit 回写）。
    template_alloc: RangeAllocator,
    /// dry-run 后的分配器（commit 回写）。
    key_alloc: RangeAllocator,
    /// 首次上传的 key shadow（commit 写入；之后用于一致性比较）。
    new_key_shadow: Option<Vec<GpuMergeKey>>,
}

/// 源堆纯 CPU 状态（不含 wgpu buffer；事务性 dry-run 的全部可变状态）。
///
/// 公开以便测试直接驱动 plan/commit/回收；字段保持私有，访问经方法。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceHeapState {
    /// 条带物理记录字分配器。
    stripe_alloc: RangeAllocator,
    /// 源段描述符分配器。
    segment_alloc: RangeAllocator,
    /// 模板分配器。
    template_alloc: RangeAllocator,
    /// key 分配器。
    key_alloc: RangeAllocator,
    /// 已上传 CPU 段的物理记录字区间（`SegmentId -> (start, len)`）。
    segment_map: BTreeMap<SegmentId, (u32, u32)>,
    /// 已上传 key 表（首次上传后保留；相同复用、不同拒绝）。
    key_shadow: Option<Vec<GpuMergeKey>>,
    /// live upload 区间（回收前不可复用）。
    live_uploads: BTreeMap<SourceUploadId, LiveUpload>,
    /// 下一个 upload ID。
    next_upload_id: u64,
}

impl SourceHeapState {
    /// 空状态（容量来自配置）。
    fn new(config: &SourceHeapConfig) -> Self {
        Self {
            stripe_alloc: RangeAllocator::new(config.stripe_word_capacity),
            segment_alloc: RangeAllocator::new(config.segment_capacity),
            template_alloc: RangeAllocator::new(config.template_capacity),
            key_alloc: RangeAllocator::new(config.key_capacity),
            segment_map: BTreeMap::new(),
            key_shadow: None,
            live_uploads: BTreeMap::new(),
            next_upload_id: 0,
        }
    }

    /// 校验输入并 dry-run 全部分配（不修改自身；失败不产生 upload id）。
    fn plan_upload(
        &self,
        arena: &StripeSourceArena<RecordWords>,
        cache: &CpuStripeCache,
        region: RegionKey,
        sources: &[PlaneSource],
        token: BuildToken,
    ) -> Result<PlannedUpload, SourceHeapError> {
        // 1. 令牌与纪元校验。
        if cache.baked_revision() != token.target_revision {
            return Err(SourceHeapError::TokenRevisionMismatch {
                expected: token.target_revision,
                actual: cache.baked_revision(),
            });
        }
        let build_epoch: u32 = token
            .build_epoch
            .try_into()
            .map_err(|_| SourceHeapError::BuildEpochOverflow(token.build_epoch))?;
        let upload_id = SourceUploadId(self.next_upload_id);
        let next_upload_id = self
            .next_upload_id
            .checked_add(1)
            .ok_or(SourceHeapError::UploadIdOverflow)?;

        // 2. 不信任调用方顺序：按 (family, layer) 规范排序，重复拒绝。
        let mut sorted: Vec<&PlaneSource> = sources.iter().collect();
        sorted.sort_by_key(|s| (s.family, s.layer));
        for pair in sorted.windows(2) {
            if pair[0].family == pair[1].family && pair[0].layer == pair[1].layer {
                return Err(SourceHeapError::DuplicatePlane {
                    family: pair[0].family.as_u8() as u32,
                    layer: pair[0].layer,
                });
            }
        }

        // 3. dry-run：可 Clone 分配器副本。
        let mut stripe_alloc = self.stripe_alloc.clone();
        let mut segment_alloc = self.segment_alloc.clone();
        let mut template_alloc = self.template_alloc.clone();
        let mut key_alloc = self.key_alloc.clone();

        let mut plane_tasks = Vec::with_capacity(sorted.len());
        let mut descriptor_entries: Vec<GpuSourceSegment> = Vec::new();
        let mut new_stripe_ranges: Vec<(SegmentId, (u32, u32))> = Vec::new();
        let mut pending_ranges: BTreeMap<SegmentId, (u32, u32)> = BTreeMap::new();
        let mut new_segments: Vec<(SegmentId, u64, Arc<[RecordWords]>)> = Vec::new();
        let mut source_segment_ids: Vec<SegmentId> = Vec::new();
        let mut seen_ids: BTreeSet<SegmentId> = BTreeSet::new();
        let mut reused_segments: u32 = 0;
        let mut uploaded_bytes: u64 = 0;
        let mut descriptor_begin: u32 = 0;

        // 4. 逐 plane 校验与规划。
        for (plane_idx, source) in sorted.iter().enumerate() {
            if source.region != region {
                return Err(SourceHeapError::PlaneRegionMismatch { index: plane_idx });
            }
            if source.target_revision != token.target_revision {
                return Err(SourceHeapError::PlaneRevisionMismatch {
                    index: plane_idx,
                    expected: token.target_revision,
                    actual: source.target_revision,
                });
            }
            if !source.template_segments.is_empty() {
                return Err(SourceHeapError::TemplateSegmentsUnsupported { index: plane_idx });
            }
            if source.stripe_segments.len() != source.stripe_line_sources.len() {
                return Err(SourceHeapError::StripesMismatch {
                    index: plane_idx,
                    segments: source.stripe_segments.len(),
                    line_sources: source.stripe_line_sources.len(),
                });
            }
            let layer_code = encode_layer_code(source.family, source.layer)?;
            for (seg_idx, &seg_id) in source.stripe_segments.iter().enumerate() {
                if seen_ids.insert(seg_id) {
                    source_segment_ids.push(seg_id);
                }
                let seg = arena.get(seg_id).ok_or(SourceHeapError::MissingSegment {
                    index: plane_idx,
                    segment: seg_id,
                })?;
                // 物理记录 range：本批 pending → 已上传 → 新分配（first-fit）。
                let (record_range, reused) = if let Some(range) = pending_ranges.get(&seg_id) {
                    (*range, false)
                } else if let Some(range) = self.segment_map.get(&seg_id) {
                    (*range, true)
                } else {
                    let len = count_to_u32("stripe_records", seg.data.len())?;
                    let start =
                        stripe_alloc
                            .alloc(len)
                            .ok_or_else(|| SourceHeapError::Capacity {
                                resource: "stripe_records",
                                requested: len,
                                available: stripe_alloc.max_free(),
                            })?;
                    let range = (start, len);
                    pending_ranges.insert(seg_id, range);
                    new_stripe_ranges.push((seg_id, range));
                    new_segments.push((
                        seg_id,
                        u64::from(start) * RECORD_WORDS_BYTES,
                        Arc::clone(&seg.data),
                    ));
                    uploaded_bytes += u64::from(len) * RECORD_WORDS_BYTES;
                    (range, false)
                };
                if reused {
                    reused_segments += 1;
                }
                let mask = compute_column_block_mask(
                    plane_idx,
                    seg_idx,
                    source.family,
                    region,
                    &source.stripe_line_sources[seg_idx],
                )?;
                let mut flags = SOURCE_SEGMENT_FLAG_PACKED_PLANE;
                if mask != 0 {
                    flags |= SOURCE_SEGMENT_FLAG_COLUMN_MASK_VALID;
                }
                descriptor_entries.push(GpuSourceSegment {
                    word_offset: record_range.0,
                    word_count: record_range.1,
                    column_block_mask: mask,
                    flags,
                });
            }
            // segment_begin 占位，descriptor_begin 确定后统一重写。
            plane_tasks.push(GpuPlaneTask {
                segment_begin: 0,
                segment_count: count_to_u32("stripe_segments", source.stripe_segments.len())?,
                template_begin: 0,
                template_count: 0,
                family: source.family.as_u8() as u32,
                layer_code,
                plane_order: count_to_u32("plane_index", plane_idx)?,
                build_epoch,
            });
        }

        // 5. 描述符 / 模板 range。
        let total_descriptor = count_to_u32("source_segments", descriptor_entries.len())?;
        if total_descriptor > 0 {
            descriptor_begin =
                segment_alloc
                    .alloc(total_descriptor)
                    .ok_or_else(|| SourceHeapError::Capacity {
                        resource: "source_segments",
                        requested: total_descriptor,
                        available: segment_alloc.max_free(),
                    })?;
            uploaded_bytes += u64::from(total_descriptor) * SEGMENT_DESCRIPTOR_BYTES;
        }
        let templates = cache.templates_for_region(region);
        let template_entries: Vec<GpuTemplateInstance> = templates
            .iter()
            .map(|&t| GpuTemplateInstance::from(t))
            .collect();
        let template_count = count_to_u32("templates", template_entries.len())?;
        let template_begin = if template_count == 0 {
            0
        } else {
            let begin =
                template_alloc
                    .alloc(template_count)
                    .ok_or_else(|| SourceHeapError::Capacity {
                        resource: "templates",
                        requested: template_count,
                        available: template_alloc.max_free(),
                    })?;
            uploaded_bytes += u64::from(template_count) * TEMPLATE_INSTANCE_BYTES;
            begin
        };

        // 6. key 表：首次分配并上传；字节相同复用；不同拒绝。
        let key_entries: Vec<GpuMergeKey> = cache
            .key_table
            .keys
            .iter()
            .map(|&k| GpuMergeKey::from(k))
            .collect();
        let key_count = count_to_u32("keys", key_entries.len())?;
        let (key_begin, key_upload, new_key_shadow) = match &self.key_shadow {
            Some(shadow) if *shadow == key_entries => (0u32, false, None),
            Some(_) => return Err(SourceHeapError::KeyTableMismatch),
            // key 表为空：不上传、不建立 shadow、不占用 key 分配器。空表没有
            // 需要固定的全局键空间；若在此建立空 shadow，后续首个非空表会被
            // 误判为 KeyTableMismatch 锁死。
            None if key_count == 0 => (0u32, false, None),
            None => {
                let b = key_alloc
                    .alloc(key_count)
                    .ok_or_else(|| SourceHeapError::Capacity {
                        resource: "keys",
                        requested: key_count,
                        available: key_alloc.max_free(),
                    })?;
                uploaded_bytes += u64::from(key_count) * MERGE_KEY_BYTES;
                (b, true, Some(key_entries.clone()))
            }
        };

        // 7. 重写 plane task 的 segment_begin（全局描述符数组下标）。
        let mut offset = 0u32;
        for task in &mut plane_tasks {
            task.segment_begin = descriptor_begin + offset;
            offset += task.segment_count;
        }

        Ok(PlannedUpload {
            upload_id,
            next_upload_id,
            plane_tasks,
            descriptor_begin,
            descriptor_entries,
            template_begin,
            template_entries,
            key_begin,
            key_count,
            key_entries,
            key_upload,
            new_segments,
            new_stripe_ranges,
            source_segment_ids,
            reused_segments,
            uploaded_bytes,
            stripe_alloc,
            segment_alloc,
            template_alloc,
            key_alloc,
            new_key_shadow,
        })
    }

    /// 把规划结果提交到状态（plan 已保证不会失败）。
    fn commit(&mut self, planned: PlannedUpload) -> SourceUploadId {
        self.stripe_alloc = planned.stripe_alloc;
        self.segment_alloc = planned.segment_alloc;
        self.template_alloc = planned.template_alloc;
        self.key_alloc = planned.key_alloc;
        for (id, range) in planned.new_stripe_ranges {
            self.segment_map.insert(id, range);
        }
        if let Some(shadow) = planned.new_key_shadow {
            self.key_shadow = Some(shadow);
        }
        self.live_uploads.insert(
            planned.upload_id,
            LiveUpload {
                segment_begin: planned.descriptor_begin,
                segment_count: planned.descriptor_entries.len() as u32,
                template_begin: planned.template_begin,
                template_count: planned.template_entries.len() as u32,
                retire_after: None,
            },
        );
        self.next_upload_id = planned.next_upload_id;
        planned.upload_id
    }

    /// 标记 upload 在指定 submission 完成后可回收（`false` = 未知 id）。
    ///
    /// 单调语义：`retire_after` 取所有标记的最大值。`None -> Some(after)`；
    /// 已有值只在 `after > existing` 时更新，`after <= existing` 保持原值。
    /// 防止重复标记把回收点提前，导致仍在途的 submission 引用的区间被释放。
    fn retire_upload(&mut self, upload_id: SourceUploadId, after: SubmissionId) -> bool {
        match self.live_uploads.get_mut(&upload_id) {
            Some(upload) => {
                match upload.retire_after {
                    None => upload.retire_after = Some(after),
                    Some(existing) if after > existing => upload.retire_after = Some(after),
                    Some(_) => {}
                }
                true
            }
            None => false,
        }
    }

    /// 释放 `retire_after <= completed` 的 upload 区间（未标记永不回收）。
    fn collect_completed_uploads(&mut self, completed: SubmissionId) -> UploadRetireReport {
        let mut report = UploadRetireReport::default();
        let mut to_release: Vec<(SourceUploadId, u32, u32, u32, u32)> = Vec::new();
        for (id, upload) in &self.live_uploads {
            if let Some(after) = upload.retire_after
                && after <= completed
            {
                to_release.push((
                    *id,
                    upload.segment_begin,
                    upload.segment_count,
                    upload.template_begin,
                    upload.template_count,
                ));
            }
        }
        for (id, seg_begin, seg_count, tpl_begin, tpl_count) in to_release {
            self.live_uploads.remove(&id);
            if seg_count > 0 {
                self.segment_alloc.free(seg_begin, seg_count);
            }
            if tpl_count > 0 {
                self.template_alloc.free(tpl_begin, tpl_count);
            }
            report.released_uploads += 1;
            report.freed_descriptors += seg_count;
            report.freed_templates += tpl_count;
        }
        report
    }

    /// 条带物理段回收：内部先 `arena.collect_retired(completed)`，只释放 CPU
    /// arena 已证明可回收的 `SegmentId` 对应物理 range。`SourceHeap` 不主动
    /// 标记 CPU 段 retire；未标记段永不回收。
    fn collect_retired_segments(
        &mut self,
        arena: &mut StripeSourceArena<RecordWords>,
        completed: SubmissionId,
    ) -> SegmentRetireReport {
        let retired = arena.collect_retired(completed);
        let mut report = SegmentRetireReport::default();
        for id in retired {
            report.retired_segments += 1;
            if let Some((start, len)) = self.segment_map.remove(&id) {
                self.stripe_alloc.free(start, len);
                report.freed_ranges += 1;
                report.freed_words += len;
            }
        }
        report
    }
}

// ---------------------------------------------------------------------------
// 辅助：layer_code 与列区块掩码
// ---------------------------------------------------------------------------

/// 把 (family, layer) 编码为 `layer_code`，与 [`SurfaceRecord::encode`] 位段
/// 完全一致（最稳做法：用 dummy 记录调 encode，再用 abi 掩码解出）。非法层
/// 返回结构化错误，**不**把有符号层直接 `as u32`。
fn encode_layer_code(family: SurfaceFamily, layer: i16) -> Result<u32, SourceHeapError> {
    let dummy = SurfaceRecord {
        family,
        layer,
        row: 0,
        start: 0,
        width: 1,
        height: 1,
        key: MergeKeyId(0),
    };
    let words = dummy
        .encode()
        .map_err(|_| SourceHeapError::LayerOutOfRange {
            family: family.as_u8() as u32,
            layer,
        })?;
    let bits = (words.lo as u64) | ((words.hi as u64) << 32);
    Ok(((bits & LAYER_CODE_MASK) >> LAYER_CODE_SHIFT) as u32)
}

/// 把 `usize` 计数转换为 `u32`（溢出返回结构化错误，不静默截断）。
fn count_to_u32(resource: &'static str, value: usize) -> Result<u32, SourceHeapError> {
    u32::try_from(value).map_err(|_| SourceHeapError::CountOverflow { resource, value })
}

/// 计算段沿 family u 轴的列区块覆盖掩码（低 [`REGION_BLOCKS_AXIS`] 位）。
///
/// 区域区块原点 = `region.decode()[u_axis] * REGION_BLOCKS_AXIS`；每个 line
/// source 的 owner block 在 u 轴上的本地下标必须落在 `0..REGION_BLOCKS_AXIS`，
/// 越界返回结构化错误。family 的 u 轴实际参与，不写死 X 轴。
fn compute_column_block_mask(
    plane_index: usize,
    segment_index: usize,
    family: SurfaceFamily,
    region: RegionKey,
    line_sources: &[PlaneLineSource],
) -> Result<u32, SourceHeapError> {
    let axis = family.mapping().u_axis;
    let origin = region.decode()[axis as usize] * REGION_BLOCKS_AXIS as i32;
    let mut mask = 0u32;
    for src in line_sources {
        let world = src.owner_block[axis as usize];
        let local =
            world
                .checked_sub(origin)
                .ok_or(SourceHeapError::ColumnBlockCoordinateOverflow {
                    axis,
                    world_block: world,
                    origin,
                })?;
        if local < 0 || local >= REGION_BLOCKS_AXIS as i32 {
            return Err(SourceHeapError::ColumnBlockOutOfRange {
                plane: plane_index,
                segment: segment_index,
                axis,
                world_block: world,
                origin,
            });
        }
        mask |= 1u32 << (local as u32);
    }
    Ok(mask)
}

// ---------------------------------------------------------------------------
// 上传结果与回收报告
// ---------------------------------------------------------------------------

/// 一次区域上传的结果（`GpuPlaneTask` 由本结构返回，切片三 Mesher 负责上传
/// plane task buffer）。
#[derive(Clone, Debug)]
pub struct SourceUpload {
    /// 上传 ID（用于延迟回收标记）。
    pub id: SourceUploadId,
    /// 区域。
    pub region: RegionKey,
    /// 构建令牌。
    pub token: BuildToken,
    /// 本 upload 的源段描述符区间起始（全局 `source_segments` 数组）。
    pub segment_begin: u32,
    /// 本 upload 的源段描述符数量。
    pub segment_count: u32,
    /// 区域模板区间起始（全局 `templates` 数组）。
    pub template_begin: u32,
    /// 区域模板数量。
    pub template_count: u32,
    /// key 表条目数（key buffer 全局共享：key 表全局唯一，首次分配固定从
    /// offset 0 开始、相同表复用，切片三按 offset 0 绑定；key 表为空时不上
    /// 传也不建立 shadow，首个非空表仍按首次上传处理）。
    pub key_count: u32,
    /// 稳定排序后的平面任务（`segment_begin/count` 指向全局描述符数组）。
    pub plane_tasks: Vec<GpuPlaneTask>,
    /// 段 ID 按首次出现顺序去重（供调用方标记 CPU arena 段 retire）。
    pub source_segment_ids: Vec<SegmentId>,
    /// 本次实际写入字节数（不含复用的物理段）。
    pub uploaded_bytes: u64,
    /// 复用已上传物理 range 的段引用数。
    pub reused_segments: u32,
}

/// 描述符/模板区间回收报告。
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct UploadRetireReport {
    /// 释放的 upload 数。
    pub released_uploads: u32,
    /// 释放的源段描述符数。
    pub freed_descriptors: u32,
    /// 释放的模板数。
    pub freed_templates: u32,
}

/// 条带物理段回收报告。
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct SegmentRetireReport {
    /// arena 回收的段数。
    pub retired_segments: u32,
    /// 释放物理 range 数（已上传过才有）。
    pub freed_ranges: u32,
    /// 释放记录字数。
    pub freed_words: u32,
}

// ---------------------------------------------------------------------------
// SourceHeap：GPU 缓冲所有权
// ---------------------------------------------------------------------------

/// 持久 GPU 源堆：4 个缓冲 + 上传/回收状态。
///
/// 本切片不创建 bind group / pipeline（只读 getter 供切片三使用）。
pub struct SourceHeap {
    /// 纯 CPU 状态（分配器 / 映射 / live upload）。
    state: SourceHeapState,
    /// 条带记录堆：`array<RecordWords>`，`STORAGE | COPY_DST`（debug 可加
    /// `COPY_SRC`），持久不可变段。
    stripe_records: wgpu::Buffer,
    /// 源段描述符堆：`array<GpuSourceSegment>`（expand.wgsl binding 1），
    /// `STORAGE | COPY_DST`（debug 可加 `COPY_SRC`），持久。
    source_segments: wgpu::Buffer,
    /// 模板堆：`array<GpuTemplateInstance>`，`STORAGE | COPY_DST`。
    templates: wgpu::Buffer,
    /// key 表：`array<GpuMergeKey>`，`STORAGE | COPY_DST`。
    keys: wgpu::Buffer,
}

impl SourceHeap {
    /// 创建源堆（校验容量与设备 limits；失败返回结构化错误）。
    pub fn new(device: &wgpu::Device, config: &SourceHeapConfig) -> Result<Self, SourceHeapError> {
        let sizes = validate_config(config, &device.limits())?;
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let debug = if config.debug_copy_src {
            wgpu::BufferUsages::COPY_SRC
        } else {
            wgpu::BufferUsages::empty()
        };
        let stripe_records = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_render.source_heap.stripe_records"),
            size: sizes.stripe_bytes,
            usage: storage | debug,
            mapped_at_creation: false,
        });
        let source_segments = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_render.source_heap.source_segments"),
            size: sizes.segment_bytes,
            usage: storage | debug,
            mapped_at_creation: false,
        });
        let templates = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_render.source_heap.templates"),
            size: sizes.template_bytes,
            usage: storage,
            mapped_at_creation: false,
        });
        let keys = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_render.source_heap.keys"),
            size: sizes.key_bytes,
            usage: storage,
            mapped_at_creation: false,
        });
        Ok(Self {
            state: SourceHeapState::new(config),
            stripe_records,
            source_segments,
            templates,
            keys,
        })
    }

    /// 条带记录堆（只读；切片三 bind group 用）。
    pub fn stripe_records(&self) -> &wgpu::Buffer {
        &self.stripe_records
    }

    /// 源段描述符堆（只读；expand.wgsl binding 1）。
    pub fn source_segments(&self) -> &wgpu::Buffer {
        &self.source_segments
    }

    /// 模板堆（只读）。
    pub fn templates(&self) -> &wgpu::Buffer {
        &self.templates
    }

    /// key 表（只读）。
    pub fn keys(&self) -> &wgpu::Buffer {
        &self.keys
    }

    /// 校验 + 规划 + 上传 + 提交一次区域构建。
    ///
    /// 事务性：验证或容量不足时状态不变、不调用 `queue.write_buffer`、
    /// 不产生 upload id。全部成功后才 commit 并执行写入。
    pub fn upload_region(
        &mut self,
        queue: &wgpu::Queue,
        arena: &StripeSourceArena<RecordWords>,
        cache: &CpuStripeCache,
        region: RegionKey,
        sources: &[PlaneSource],
        token: BuildToken,
    ) -> Result<SourceUpload, SourceHeapError> {
        let planned = self
            .state
            .plan_upload(arena, cache, region, sources, token)?;
        // 写入阶段（全部来自计划；失败即 panic，进程级不可恢复，不半提交）。
        for (_, byte_offset, data) in &planned.new_segments {
            queue.write_buffer(
                &self.stripe_records,
                *byte_offset,
                bytemuck::cast_slice(data.as_ref()),
            );
        }
        if !planned.descriptor_entries.is_empty() {
            queue.write_buffer(
                &self.source_segments,
                u64::from(planned.descriptor_begin) * SEGMENT_DESCRIPTOR_BYTES,
                bytemuck::cast_slice(&planned.descriptor_entries),
            );
        }
        if !planned.template_entries.is_empty() {
            queue.write_buffer(
                &self.templates,
                u64::from(planned.template_begin) * TEMPLATE_INSTANCE_BYTES,
                bytemuck::cast_slice(&planned.template_entries),
            );
        }
        if planned.key_upload {
            queue.write_buffer(
                &self.keys,
                u64::from(planned.key_begin) * MERGE_KEY_BYTES,
                bytemuck::cast_slice(&planned.key_entries),
            );
        }
        let id = self.state.commit(planned.clone());
        Ok(SourceUpload {
            id,
            region,
            token,
            segment_begin: planned.descriptor_begin,
            segment_count: planned.descriptor_entries.len() as u32,
            template_begin: planned.template_begin,
            template_count: planned.template_entries.len() as u32,
            key_count: planned.key_count,
            plane_tasks: planned.plane_tasks,
            source_segment_ids: planned.source_segment_ids,
            uploaded_bytes: planned.uploaded_bytes,
            reused_segments: planned.reused_segments,
        })
    }

    /// 标记 upload 在指定 submission 完成后可回收（仅释放描述符/模板区间）。
    pub fn retire_upload(&mut self, upload_id: SourceUploadId, after: SubmissionId) -> bool {
        self.state.retire_upload(upload_id, after)
    }

    /// 释放 `retire_after <= completed` 的 upload 区间（未标记永不回收）。
    pub fn collect_completed_uploads(&mut self, completed: SubmissionId) -> UploadRetireReport {
        self.state.collect_completed_uploads(completed)
    }

    /// 条带物理段回收：内部先 `arena.collect_retired(completed)`，只释放 CPU
    /// arena 已证明可回收的段对应物理 range（不主动标记 CPU 段）。
    pub fn collect_retired_segments(
        &mut self,
        arena: &mut StripeSourceArena<RecordWords>,
        completed: SubmissionId,
    ) -> SegmentRetireReport {
        self.state.collect_retired_segments(arena, completed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::cache::{PlaneSurface, TemplateKey};
    use voxel::model::I3;
    use voxel::surface_ir::TemplateInstance;
    use voxel::surface_ir::codec::{KeyTable, MergeKey, RenderClass};

    // -----------------------------------------------------------------------
    // 测试辅助
    // -----------------------------------------------------------------------

    fn test_config() -> SourceHeapConfig {
        SourceHeapConfig {
            stripe_word_capacity: 128,
            segment_capacity: 32,
            template_capacity: 32,
            // Phase 2 固定 256 键（CpuStripeCache::default 的 key_table）。
            key_capacity: 256,
            debug_copy_src: false,
        }
    }

    fn test_cache(revision: u64) -> CpuStripeCache {
        let mut cache = CpuStripeCache::new();
        cache.target_revision = revision;
        cache
    }

    fn test_token(revision: u64) -> BuildToken {
        BuildToken {
            source_id: 1,
            target_revision: revision,
            dependency_revision: 0,
            build_epoch: 0,
        }
    }

    fn words(n: u32, base: u32) -> Vec<RecordWords> {
        (0..n)
            .map(|i| RecordWords {
                lo: base + i,
                hi: 0,
            })
            .collect()
    }

    fn sample_surface(
        family: SurfaceFamily,
        layer: i16,
        owner_block: I3,
        row: u16,
        records: Vec<RecordWords>,
        revision: u64,
    ) -> PlaneSurface {
        let record_count = records.len() as u16;
        PlaneSurface {
            family,
            layer,
            rows: vec![(row, records)],
            line_sources: vec![PlaneLineSource {
                owner_block,
                row,
                record_count,
            }],
            target_revision: revision,
        }
    }

    /// 插入一个平面段并返回引用它的 `PlaneSource`。
    ///
    /// 测试辅助函数：参数平铺透传（与 `sample_surface` 一一对应），20+ 调用点
    /// 直接对照构造字段；clippy 参数上限对辅助函数不适用，不做归并重构。
    #[allow(clippy::too_many_arguments)]
    fn insert_plane(
        arena: &mut StripeSourceArena<RecordWords>,
        region: RegionKey,
        family: SurfaceFamily,
        layer: i16,
        owner_block: I3,
        row: u16,
        recs: Vec<RecordWords>,
        revision: u64,
    ) -> PlaneSource {
        let surface = sample_surface(family, layer, owner_block, row, recs, revision);
        arena.insert_plane_surface(&surface, region, revision)
    }

    fn test_region() -> RegionKey {
        RegionKey::encode(I3::new(0, 0, 0))
    }

    // -----------------------------------------------------------------------
    // RangeAllocator / 容量
    // -----------------------------------------------------------------------

    #[test]
    fn range_allocator_first_fit_is_stable() {
        let mut a = RangeAllocator::new(10);
        assert_eq!(a.alloc(3), Some(0));
        assert_eq!(a.alloc(2), Some(3));
        assert_eq!(a.alloc(5), Some(5));
        // 容量不足：无单个 >= 1 的空闲区间。
        assert_eq!(a.alloc(1), None);
        assert!(a.free.is_empty());
        // 释放后 first-fit 从最小地址分配。
        a.free(0, 3);
        a.free(3, 2);
        // 相邻合并成 [0, 5)。
        assert_eq!(a.free, vec![(0, 5)]);
        assert_eq!(a.alloc(2), Some(0));
        assert_eq!(a.free, vec![(2, 3)]);
    }

    #[test]
    fn range_allocator_free_merges_three_adjacent_ranges() {
        let mut a = RangeAllocator::new(8);
        assert_eq!(a.alloc(2), Some(0));
        assert_eq!(a.alloc(2), Some(2));
        assert_eq!(a.alloc(4), Some(4));
        a.free(2, 2);
        a.free(0, 2);
        // 左 + 新 + 右三区间全部相邻 → 合并为 [0, 8)。
        a.free(4, 4);
        assert_eq!(a.free, vec![(0, 8)]);
        assert_eq!(a.max_free(), 8);
    }

    #[test]
    fn range_allocator_alloc_failure_does_not_mutate() {
        let mut a = RangeAllocator::new(4);
        assert_eq!(a.alloc(2), Some(0));
        let before = a.clone();
        assert_eq!(a.alloc(5), None);
        assert_eq!(a.alloc(0), None);
        assert_eq!(a, before);
    }

    #[test]
    fn capacity_exhaustion_returns_error_and_preserves_state() {
        let mut config = test_config();
        config.stripe_word_capacity = 8;
        let mut arena = StripeSourceArena::new();
        let region = test_region();
        let cache = test_cache(5);
        let token = test_token(5);
        let a = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosX,
            1,
            I3::new(1, 0, 0),
            1,
            words(5, 10),
            5,
        );
        let b = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosZ,
            2,
            I3::new(1, 0, 0),
            1,
            words(5, 20),
            5,
        );
        let mut state = SourceHeapState::new(&config);
        let u1 = state
            .plan_upload(&arena, &cache, region, std::slice::from_ref(&a), token)
            .unwrap();
        state.commit(u1);
        let before = state.clone();
        // 第二个平面需要 5 words，只有 3 空闲 → Capacity 错误。
        let err = state
            .plan_upload(&arena, &cache, region, &[b], token)
            .unwrap_err();
        assert!(matches!(
            err,
            SourceHeapError::Capacity {
                resource: "stripe_records",
                ..
            }
        ));
        // 状态不变：live upload 数不变、分配器不变。
        assert_eq!(state, before);
        assert_eq!(state.live_uploads.len(), 1);
        assert_eq!(state.next_upload_id, 1);
    }

    // -----------------------------------------------------------------------
    // 列区块掩码
    // -----------------------------------------------------------------------

    #[test]
    fn column_block_mask_blocks_4_5_6_is_0x70() {
        let region = test_region();
        let lines: Vec<PlaneLineSource> = [4, 5, 6]
            .into_iter()
            .map(|x| PlaneLineSource {
                owner_block: I3::new(x, 0, 0),
                row: 0,
                record_count: 1,
            })
            .collect();
        // PosZ 的 u_axis = X。
        let mask = compute_column_block_mask(0, 0, SurfaceFamily::PosZ, region, &lines).unwrap();
        assert_eq!(mask, 0x70);
    }

    #[test]
    fn column_block_mask_all_blocks_is_0xff() {
        let region = test_region();
        let lines: Vec<PlaneLineSource> = (0..8)
            .map(|x| PlaneLineSource {
                owner_block: I3::new(x, 0, 0),
                row: 0,
                record_count: 1,
            })
            .collect();
        let mask = compute_column_block_mask(0, 0, SurfaceFamily::PosZ, region, &lines).unwrap();
        assert_eq!(mask, 0xFF);
    }

    #[test]
    fn column_block_mask_negative_region_maps_to_lsb() {
        // 区域坐标 -1：world block 沿 u 轴 = -8..=-1，本地下标 0..7。
        let region = RegionKey::encode(I3::new(-1, 0, 0));
        let lines: Vec<PlaneLineSource> = (-8..0)
            .map(|x| PlaneLineSource {
                owner_block: I3::new(x, 0, 0),
                row: 0,
                record_count: 1,
            })
            .collect();
        let mask = compute_column_block_mask(0, 0, SurfaceFamily::PosZ, region, &lines).unwrap();
        assert_eq!(mask, 0xFF);
        // 单独 world block -5 → local 3 → bit 3。
        let single = vec![PlaneLineSource {
            owner_block: I3::new(-5, 0, 0),
            row: 0,
            record_count: 1,
        }];
        let mask = compute_column_block_mask(0, 0, SurfaceFamily::PosZ, region, &single).unwrap();
        assert_eq!(mask, 1 << 3);
    }

    #[test]
    fn column_block_mask_out_of_region_errors() {
        let region = test_region();
        let lines = vec![PlaneLineSource {
            owner_block: I3::new(8, 0, 0), // local = 8 越界
            row: 0,
            record_count: 1,
        }];
        assert!(matches!(
            compute_column_block_mask(2, 3, SurfaceFamily::PosZ, region, &lines),
            Err(SourceHeapError::ColumnBlockOutOfRange {
                plane: 2,
                segment: 3,
                ..
            })
        ));
    }

    #[test]
    fn column_block_mask_coordinate_sub_overflow_errors() {
        // 区域 (X=-1) → origin = -8；world = i32::MAX 时 `world - origin`
        // 溢出 i32：必须返回结构化错误，而不是 debug panic / release wrap。
        let region = RegionKey::encode(I3::new(-1, 0, 0));
        let lines = vec![PlaneLineSource {
            owner_block: I3::new(i32::MAX, 0, 0),
            row: 0,
            record_count: 1,
        }];
        assert!(matches!(
            compute_column_block_mask(1, 2, SurfaceFamily::PosZ, region, &lines),
            Err(SourceHeapError::ColumnBlockCoordinateOverflow {
                axis: 0,
                world_block: i32::MAX,
                origin: -8,
            })
        ));
    }

    #[test]
    fn column_block_mask_uses_family_u_axis() {
        // PosX 的 u_axis = Y：owner block 的 X 分量被忽略，Y 分量参与。
        let region = test_region();
        let lines: Vec<PlaneLineSource> = [4, 5, 6]
            .into_iter()
            .map(|y| PlaneLineSource {
                owner_block: I3::new(100, y, 0),
                row: 0,
                record_count: 1,
            })
            .collect();
        let mask = compute_column_block_mask(0, 0, SurfaceFamily::PosX, region, &lines).unwrap();
        assert_eq!(mask, 0x70);
    }

    // -----------------------------------------------------------------------
    // layer_code
    // -----------------------------------------------------------------------

    #[test]
    fn layer_code_matches_surface_record_encode_bits() {
        // 轴向族正层 32：与 dummy encode 解出的位段一致（不做有符号 cast）。
        assert_eq!(encode_layer_code(SurfaceFamily::PosX, 32).unwrap(), 32);
        let rec = SurfaceRecord {
            family: SurfaceFamily::PosX,
            layer: 32,
            row: 0,
            start: 0,
            width: 1,
            height: 1,
            key: MergeKeyId(0),
        };
        let words = rec.encode().unwrap();
        let bits = (words.lo as u64) | ((words.hi as u64) << 32);
        assert_eq!(
            ((bits & LAYER_CODE_MASK) >> LAYER_CODE_SHIFT) as u32,
            encode_layer_code(SurfaceFamily::PosX, 32).unwrap()
        );
        // 层 256（区域上缘，正方向面层）仍合法。
        assert_eq!(encode_layer_code(SurfaceFamily::PosX, 256).unwrap(), 256);
        // 非法层显式拒绝，不静默截断。
        assert!(matches!(
            encode_layer_code(SurfaceFamily::PosX, 5000),
            Err(SourceHeapError::LayerOutOfRange { .. })
        ));
    }

    #[test]
    fn count_to_u32_rejects_overflow() {
        assert_eq!(count_to_u32("stripe_records", 42).unwrap(), 42);
        // 仅 64 位 usize 能表示超过 u32::MAX 的值；32 位平台上该转换不可能溢出。
        #[cfg(target_pointer_width = "64")]
        {
            let big = u32::MAX as usize + 1;
            let err = count_to_u32("keys", big).unwrap_err();
            assert!(matches!(
                err,
                SourceHeapError::CountOverflow {
                    resource: "keys",
                    value,
                } if value == big
            ));
        }
    }

    // -----------------------------------------------------------------------
    // 上传规划
    // -----------------------------------------------------------------------

    #[test]
    fn plan_sorts_sources_and_assigns_consecutive_plane_order() {
        let region = test_region();
        let mut arena = StripeSourceArena::new();
        let cache = test_cache(5);
        let token = test_token(5);
        // 故意乱序：PosZ(layer 2) 在前，PosX(layer 1) 在后。
        let a = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosZ,
            2,
            I3::new(1, 0, 0),
            1,
            words(2, 10),
            5,
        );
        let b = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosX,
            1,
            I3::new(1, 2, 0),
            1,
            words(2, 20),
            5,
        );
        let state = SourceHeapState::new(&test_config());
        let planned = state
            .plan_upload(&arena, &cache, region, &[a, b], token)
            .unwrap();
        assert_eq!(planned.plane_tasks.len(), 2);
        // 排序后 (PosX, 1) 在前，(PosZ, 2) 在后；plane_order 连续。
        assert_eq!(
            planned.plane_tasks[0].family,
            u32::from(SurfaceFamily::PosX.as_u8())
        );
        assert_eq!(planned.plane_tasks[0].layer_code, 1);
        assert_eq!(planned.plane_tasks[0].plane_order, 0);
        assert_eq!(
            planned.plane_tasks[1].family,
            u32::from(SurfaceFamily::PosZ.as_u8())
        );
        assert_eq!(planned.plane_tasks[1].layer_code, 2);
        assert_eq!(planned.plane_tasks[1].plane_order, 1);
        // 描述符区间连续且互不重叠。
        assert_eq!(planned.plane_tasks[0].segment_count, 1);
        assert_eq!(planned.plane_tasks[1].segment_count, 1);
        assert_eq!(
            planned.plane_tasks[1].segment_begin,
            planned.plane_tasks[0].segment_begin + 1
        );
        // 模板区间恒 0（Phase 2 模板不属单个 plane）。
        assert_eq!(planned.plane_tasks[0].template_begin, 0);
        assert_eq!(planned.plane_tasks[0].template_count, 0);
        // 默认 256 键的 key 表首次上传。
        assert!(planned.key_upload);
        assert_eq!(planned.key_count, 256);
    }

    #[test]
    fn plan_rejects_duplicate_plane() {
        let region = test_region();
        let mut arena = StripeSourceArena::new();
        let cache = test_cache(5);
        let token = test_token(5);
        let a = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosX,
            1,
            I3::new(1, 0, 0),
            1,
            words(1, 10),
            5,
        );
        let b = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosX,
            1,
            I3::new(2, 0, 0),
            1,
            words(1, 20),
            5,
        );
        let state = SourceHeapState::new(&test_config());
        let err = state
            .plan_upload(&arena, &cache, region, &[a, b], token)
            .unwrap_err();
        assert!(matches!(err, SourceHeapError::DuplicatePlane { .. }));
    }

    #[test]
    fn plan_rejects_token_and_plane_revision_mismatch() {
        let region = test_region();
        let mut arena = StripeSourceArena::new();
        // cache 版本与 token 版本不匹配。
        let cache = test_cache(5);
        let token = test_token(4);
        let src = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosX,
            1,
            I3::new(1, 0, 0),
            1,
            words(1, 10),
            4,
        );
        let state = SourceHeapState::new(&test_config());
        let err = state
            .plan_upload(&arena, &cache, region, std::slice::from_ref(&src), token)
            .unwrap_err();
        assert!(matches!(err, SourceHeapError::TokenRevisionMismatch { .. }));

        // cache/token 一致，但 source.target_revision 落后。
        let cache = test_cache(5);
        let token = test_token(5);
        let stale = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosZ,
            2,
            I3::new(1, 0, 0),
            1,
            words(1, 30),
            4,
        );
        let err = state
            .plan_upload(&arena, &cache, region, &[stale], token)
            .unwrap_err();
        assert!(matches!(err, SourceHeapError::PlaneRevisionMismatch { .. }));
        let _ = src;
    }

    #[test]
    fn plan_rejects_region_mismatch() {
        let region0 = test_region();
        let region1 = RegionKey::encode(I3::new(1, 0, 0));
        let mut arena = StripeSourceArena::new();
        let cache = test_cache(5);
        let token = test_token(5);
        let src = insert_plane(
            &mut arena,
            region0,
            SurfaceFamily::PosX,
            1,
            I3::new(1, 0, 0),
            1,
            words(1, 10),
            5,
        );
        let state = SourceHeapState::new(&test_config());
        let err = state
            .plan_upload(&arena, &cache, region1, &[src], token)
            .unwrap_err();
        assert!(matches!(
            err,
            SourceHeapError::PlaneRegionMismatch { index: 0 }
        ));
    }

    #[test]
    fn plan_rejects_build_epoch_overflow() {
        let region = test_region();
        let mut arena = StripeSourceArena::new();
        let cache = test_cache(5);
        let src = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosX,
            1,
            I3::new(1, 0, 0),
            1,
            words(1, 10),
            5,
        );
        let token = BuildToken {
            build_epoch: u64::from(u32::MAX) + 1,
            ..test_token(5)
        };
        let state = SourceHeapState::new(&test_config());
        let err = state
            .plan_upload(&arena, &cache, region, &[src], token)
            .unwrap_err();
        assert!(matches!(err, SourceHeapError::BuildEpochOverflow(_)));
    }

    #[test]
    fn plan_rejects_stripes_sidecar_length_mismatch() {
        let region = test_region();
        let mut arena = StripeSourceArena::new();
        let cache = test_cache(5);
        let token = test_token(5);
        let a = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosX,
            1,
            I3::new(1, 0, 0),
            1,
            words(1, 10),
            5,
        );
        let mut broken = a.clone();
        broken.stripe_line_sources = Vec::new(); // 长度 0 != segments 1
        let state = SourceHeapState::new(&test_config());
        let err = state
            .plan_upload(&arena, &cache, region, &[broken], token)
            .unwrap_err();
        assert!(matches!(err, SourceHeapError::StripesMismatch { .. }));
    }

    #[test]
    fn plan_rejects_missing_segment() {
        let region = test_region();
        let mut arena = StripeSourceArena::new();
        let cache = test_cache(5);
        let token = test_token(5);
        let a = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosX,
            1,
            I3::new(1, 0, 0),
            1,
            words(1, 10),
            5,
        );
        let mut broken = a.clone();
        let line_sources = broken.stripe_line_sources.clone();
        broken.stripe_segments = vec![SegmentId(999)];
        broken.stripe_line_sources = vec![line_sources[0].clone()];
        let state = SourceHeapState::new(&test_config());
        let err = state
            .plan_upload(&arena, &cache, region, &[broken], token)
            .unwrap_err();
        assert!(matches!(
            err,
            SourceHeapError::MissingSegment {
                segment: SegmentId(999),
                ..
            }
        ));
    }

    #[test]
    fn plan_rejects_nonempty_template_segments() {
        let region = test_region();
        let mut arena = StripeSourceArena::new();
        let cache = test_cache(5);
        let token = test_token(5);
        let a = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosX,
            1,
            I3::new(1, 0, 0),
            1,
            words(1, 10),
            5,
        );
        let mut broken = a.clone();
        broken.template_segments = vec![SegmentId(0)];
        let state = SourceHeapState::new(&test_config());
        let err = state
            .plan_upload(&arena, &cache, region, &[broken], token)
            .unwrap_err();
        assert!(matches!(
            err,
            SourceHeapError::TemplateSegmentsUnsupported { .. }
        ));
    }

    #[test]
    fn plan_uploads_same_segment_once_and_shares_word_offset() {
        let region = test_region();
        let mut arena = StripeSourceArena::new();
        let cache = test_cache(5);
        let token = test_token(5);
        // 两个 plane 引用同一个段（手动构造第二个）。
        let a = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosX,
            1,
            I3::new(1, 2, 0),
            1,
            words(3, 10),
            5,
        );
        let b = PlaneSource {
            region,
            family: SurfaceFamily::PosZ,
            layer: 2,
            stripe_segments: a.stripe_segments.clone(),
            stripe_line_sources: a.stripe_line_sources.clone(),
            template_segments: Vec::new(),
            target_revision: 5,
        };
        let state = SourceHeapState::new(&test_config());
        let planned = state
            .plan_upload(&arena, &cache, region, &[a.clone(), b], token)
            .unwrap();
        // 同一段只计划一次记录上传；两个描述符引用同一物理 range。
        assert_eq!(planned.new_segments.len(), 1);
        assert_eq!(planned.new_stripe_ranges.len(), 1);
        assert_eq!(
            planned.descriptor_entries[0].word_offset,
            planned.descriptor_entries[1].word_offset
        );
        assert_eq!(
            planned.descriptor_entries[0].word_count,
            planned.descriptor_entries[1].word_count
        );
        // 同 upload 内重复引用不算跨 upload 复用。
        assert_eq!(planned.reused_segments, 0);
        // 段 ID 按首次出现顺序去重。
        assert_eq!(planned.source_segment_ids, vec![a.stripe_segments[0]]);
    }

    #[test]
    fn plan_reuses_physical_range_across_uploads() {
        let region = test_region();
        let mut arena = StripeSourceArena::new();
        let cache = test_cache(5);
        let token = test_token(5);
        let a = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosZ,
            2,
            I3::new(1, 0, 0),
            1,
            words(3, 10),
            5,
        );
        let b = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosX,
            1,
            I3::new(0, 1, 0),
            1,
            words(2, 30),
            5,
        );
        // 第二个 plane 复用 a 的段（手动引用）。
        let c = PlaneSource {
            region,
            family: SurfaceFamily::PosY,
            layer: 3,
            stripe_segments: a.stripe_segments.clone(),
            stripe_line_sources: a.stripe_line_sources.clone(),
            template_segments: Vec::new(),
            target_revision: 5,
        };
        let mut state = SourceHeapState::new(&test_config());
        let u1 = state
            .plan_upload(&arena, &cache, region, std::slice::from_ref(&a), token)
            .unwrap();
        state.commit(u1.clone());
        // 排序：(PosX,1) < (PosY,3) < (PosZ,2)？——不，(PosZ,2) 与 PosX/PosY
        // 不冲突，见断言。
        let u2 = state
            .plan_upload(&arena, &cache, region, &[b, c], token)
            .unwrap();
        // 只有 b 是新段（1 次上传）；c 复用 a 的物理 range。
        assert_eq!(u2.new_segments.len(), 1);
        assert_eq!(u2.reused_segments, 1);
        // b 的段 = pack_plane_segment(1 行 2 记录) = header + 行表 + 记录池 = 4 字。
        let expected_bytes =
            4 * RECORD_WORDS_BYTES + u2.descriptor_entries.len() as u64 * SEGMENT_DESCRIPTOR_BYTES;
        assert_eq!(u2.uploaded_bytes, expected_bytes);
        // 找到引用 a 段的描述符（c 的 plane），断言 word_offset 与第一次一致。
        let c_idx = u2
            .plane_tasks
            .iter()
            .position(|t| t.family == u32::from(SurfaceFamily::PosY.as_u8()))
            .expect("存在 PosY plane");
        assert_eq!(
            u2.descriptor_entries[c_idx].word_offset,
            u1.descriptor_entries[0].word_offset
        );
    }

    #[test]
    fn key_table_first_accepted_then_reused_then_rejected_on_change() {
        let region = test_region();
        let mut arena = StripeSourceArena::new();
        let mut cache = test_cache(5);
        let token = test_token(5);
        let src = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosX,
            1,
            I3::new(1, 0, 0),
            1,
            words(1, 10),
            5,
        );
        let mut state = SourceHeapState::new(&test_config());
        // 首次：接受并上传。
        let u1 = state
            .plan_upload(&arena, &cache, region, std::slice::from_ref(&src), token)
            .unwrap();
        assert!(u1.key_upload);
        let u1_key_count = u1.key_count;
        state.commit(u1);
        // 相同表：复用，不重传。
        let u2 = state
            .plan_upload(&arena, &cache, region, std::slice::from_ref(&src), token)
            .unwrap();
        assert!(!u2.key_upload);
        assert_eq!(u2.key_count, u1_key_count);
        state.commit(u2);
        // 不同表：显式拒绝，不静默覆盖在途 key buffer。
        cache.key_table = KeyTable::canonicalize([MergeKey {
            material: 5,
            ..sample_key()
        }]);
        let err = state
            .plan_upload(&arena, &cache, region, &[src], token)
            .unwrap_err();
        assert!(matches!(err, SourceHeapError::KeyTableMismatch));
    }

    #[test]
    fn empty_key_table_does_not_lock_first_nonempty_upload() {
        let region = test_region();
        let mut arena = StripeSourceArena::new();
        let mut cache = test_cache(5);
        let token = test_token(5);
        let src = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosX,
            1,
            I3::new(1, 0, 0),
            1,
            words(1, 10),
            5,
        );
        let mut state = SourceHeapState::new(&test_config());
        // 空 key 表：不上传、不建立 shadow、不占用 key 分配器（事务性）。
        cache.key_table = KeyTable::canonicalize([]);
        let u_empty = state
            .plan_upload(&arena, &cache, region, std::slice::from_ref(&src), token)
            .unwrap();
        assert_eq!(u_empty.key_count, 0);
        assert!(!u_empty.key_upload);
        assert_eq!(u_empty.key_begin, 0);
        let key_alloc_before = state.key_alloc.clone();
        state.commit(u_empty);
        assert!(state.key_shadow.is_none());
        assert_eq!(state.key_alloc, key_alloc_before);
        // 恢复到默认 256 键表：仍按首次上传处理（不被空 shadow 锁死）。
        cache.key_table = CpuStripeCache::new().key_table;
        let u1 = state
            .plan_upload(&arena, &cache, region, std::slice::from_ref(&src), token)
            .unwrap();
        assert!(u1.key_upload);
        assert_eq!(u1.key_count, 256);
        assert_eq!(u1.key_begin, 0);
        state.commit(u1);
        assert_eq!(state.key_shadow.as_ref().map(Vec::len), Some(256));
        // 相同 256 键表再传：复用，不重传。
        let u2 = state
            .plan_upload(&arena, &cache, region, std::slice::from_ref(&src), token)
            .unwrap();
        assert!(!u2.key_upload);
        assert_eq!(u2.key_count, 256);
        // 非空表之后再出现空表：仍按既有语义拒绝（空表不等于已固定的 256 键表）。
        cache.key_table = KeyTable::canonicalize([]);
        let err = state
            .plan_upload(&arena, &cache, region, std::slice::from_ref(&src), token)
            .unwrap_err();
        assert!(matches!(err, SourceHeapError::KeyTableMismatch));
    }

    fn sample_key() -> MergeKey {
        MergeKey {
            material: 0,
            render_class: RenderClass::Opaque,
            family_variant: 0,
            uv_mode: 0,
            uv_flags: 0,
            geometry_flags: 0,
            sample_flags: 0,
        }
    }

    #[test]
    fn failed_plan_does_not_change_state_or_consume_upload_id() {
        let region = test_region();
        let mut arena = StripeSourceArena::new();
        let cache = test_cache(5);
        let token = test_token(5);
        let a = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosX,
            1,
            I3::new(1, 0, 0),
            1,
            words(1, 10),
            5,
        );
        let mut state = SourceHeapState::new(&test_config());
        let u1 = state
            .plan_upload(&arena, &cache, region, std::slice::from_ref(&a), token)
            .unwrap();
        state.commit(u1.clone());
        let before = state.clone();
        // 失败：duplicate plane。
        let err = state
            .plan_upload(&arena, &cache, region, &[a.clone(), a.clone()], token)
            .unwrap_err();
        assert!(matches!(err, SourceHeapError::DuplicatePlane { .. }));
        // 状态完全不变，upload id 未被消耗。
        assert_eq!(state, before);
        let u2 = state
            .plan_upload(&arena, &cache, region, &[a], token)
            .unwrap();
        assert_eq!(u2.upload_id, SourceUploadId(1));
        // 失败 plan 不污染分配器：新 plan 的 descriptor 区间与预期一致。
        assert_eq!(u2.descriptor_begin, 1);
    }

    #[test]
    fn templates_converted_in_stable_order() {
        let region = test_region();
        let mut arena = StripeSourceArena::new();
        let mut cache = test_cache(5);
        let token = test_token(5);
        let src = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosX,
            1,
            I3::new(1, 0, 0),
            1,
            words(1, 10),
            5,
        );
        let t0 = TemplateInstance {
            template_id: 1,
            shape: 2,
            visible_face_mask: 3,
            position: [0, 0, 0],
            key: MergeKeyId(4),
            flags: 5,
        };
        let t1 = TemplateInstance {
            template_id: 1,
            shape: 2,
            visible_face_mask: 3,
            position: [1, 2, 3],
            key: MergeKeyId(4),
            flags: 5,
        };
        // 插入顺序无关：BTreeMap 迭代序（block, position）决定稳定顺序。
        cache.templates.insert(
            TemplateKey {
                block: [0, 0, 0],
                position: [1, 2, 3],
            },
            t1,
        );
        cache.templates.insert(
            TemplateKey {
                block: [0, 0, 0],
                position: [0, 0, 0],
            },
            t0,
        );
        let state = SourceHeapState::new(&test_config());
        let planned = state
            .plan_upload(&arena, &cache, region, &[src], token)
            .unwrap();
        assert_eq!(planned.template_entries.len(), 2);
        assert_eq!(planned.template_entries.len() as u32, 2);
        // t0（position 0,0,0）在前，t1 在后；字段级转换正确。
        assert_eq!(planned.template_entries[0].position_x, 0);
        assert_eq!(planned.template_entries[0].key, 4);
        assert_eq!(planned.template_entries[0].flags, 5);
        assert_eq!(planned.template_entries[1].position_z, 3);
        assert_eq!(planned.template_entries[1].shape, 2);
    }

    // -----------------------------------------------------------------------
    // 回收
    // -----------------------------------------------------------------------

    #[test]
    fn upload_not_marked_never_released() {
        let region = test_region();
        let mut arena = StripeSourceArena::new();
        let cache = test_cache(5);
        let token = test_token(5);
        let src = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosX,
            1,
            I3::new(1, 0, 0),
            1,
            words(1, 10),
            5,
        );
        let mut state = SourceHeapState::new(&test_config());
        let u1 = state
            .plan_upload(&arena, &cache, region, &[src], token)
            .unwrap();
        state.commit(u1);
        // 未标记：即使 completed 极大也不回收。
        let r = state.collect_completed_uploads(SubmissionId(u64::MAX));
        assert_eq!(r.released_uploads, 0);
        assert_eq!(r.freed_descriptors, 0);
        assert_eq!(state.live_uploads.len(), 1);
        // 未知 upload id 标记失败。
        assert!(!state.retire_upload(SourceUploadId(99), SubmissionId(0)));
    }

    #[test]
    fn upload_range_released_after_retire_submission_and_reusable() {
        let region = test_region();
        let mut arena = StripeSourceArena::new();
        let cache = test_cache(5);
        let token = test_token(5);
        let a = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosX,
            1,
            I3::new(1, 0, 0),
            1,
            words(1, 10),
            5,
        );
        let mut state = SourceHeapState::new(&test_config());
        let u1 = state
            .plan_upload(&arena, &cache, region, std::slice::from_ref(&a), token)
            .unwrap();
        let id1 = state.commit(u1);
        // 未到 retire_after 不回收。
        assert!(state.retire_upload(id1, SubmissionId(5)));
        let r = state.collect_completed_uploads(SubmissionId(4));
        assert_eq!(r.released_uploads, 0);
        // 到达后：descriptor + template range 释放。
        let r = state.collect_completed_uploads(SubmissionId(5));
        assert_eq!(r.released_uploads, 1);
        assert_eq!(r.freed_descriptors, 1);
        assert_eq!(r.freed_templates, 0);
        assert!(state.live_uploads.is_empty());
        // 释放的 descriptor 区间可被新 upload 复用（first-fit 从 0 开始）。
        // 用 a 的段（已上传）：物理段不受 upload 区间回收影响，仍在 segment_map。
        let u2 = state
            .plan_upload(&arena, &cache, region, std::slice::from_ref(&a), token)
            .unwrap();
        assert_eq!(u2.descriptor_begin, 0);
        assert!(u2.new_segments.is_empty());
        assert_eq!(u2.reused_segments, 1);
    }

    #[test]
    fn retire_upload_monotonic_never_regresses_retire_point() {
        let region = test_region();
        let mut arena = StripeSourceArena::new();
        let cache = test_cache(5);
        let token = test_token(5);
        let src = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosX,
            1,
            I3::new(1, 0, 0),
            1,
            words(1, 10),
            5,
        );
        let mut state = SourceHeapState::new(&test_config());
        let u1 = state
            .plan_upload(&arena, &cache, region, std::slice::from_ref(&src), token)
            .unwrap();
        let id1 = state.commit(u1);
        // 先标记 (10) 再标记 (5)：后标不得把回收点提前。
        assert!(state.retire_upload(id1, SubmissionId(10)));
        assert!(state.retire_upload(id1, SubmissionId(5)));
        assert_eq!(
            state.live_uploads[&id1].retire_after,
            Some(SubmissionId(10))
        );
        // completed=5：10 <= 5 不成立，不回收。
        let r = state.collect_completed_uploads(SubmissionId(5));
        assert_eq!(r.released_uploads, 0);
        assert_eq!(state.live_uploads.len(), 1);
        // completed=10：回收。
        let r = state.collect_completed_uploads(SubmissionId(10));
        assert_eq!(r.released_uploads, 1);
        assert!(state.live_uploads.is_empty());
        // 正向方向：先标 (5) 再标 (10)，回收点推进到 10。
        let u2 = state
            .plan_upload(&arena, &cache, region, std::slice::from_ref(&src), token)
            .unwrap();
        let id2 = state.commit(u2);
        assert!(state.retire_upload(id2, SubmissionId(5)));
        assert!(state.retire_upload(id2, SubmissionId(10)));
        assert_eq!(
            state.live_uploads[&id2].retire_after,
            Some(SubmissionId(10))
        );
        let r = state.collect_completed_uploads(SubmissionId(9));
        assert_eq!(r.released_uploads, 0);
        let r = state.collect_completed_uploads(SubmissionId(10));
        assert_eq!(r.released_uploads, 1);
    }

    #[test]
    fn stripe_physical_range_released_only_after_arena_retires() {
        let region = test_region();
        let mut arena = StripeSourceArena::new();
        let cache = test_cache(5);
        let token = test_token(5);
        let a = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosX,
            1,
            I3::new(1, 0, 0),
            1,
            words(3, 10),
            5,
        );
        let seg_id = a.stripe_segments[0];
        let mut state = SourceHeapState::new(&test_config());
        let u1 = state
            .plan_upload(&arena, &cache, region, std::slice::from_ref(&a), token)
            .unwrap();
        state.commit(u1);
        // a 的段 = pack_plane_segment(1 行 3 记录) = 5 字。
        assert_eq!(state.segment_map.get(&seg_id), Some(&(0, 5)));
        // 调用方在 GPU 完成后标记 arena 段（SourceHeap 不主动标记）。
        assert!(arena.retire_after(seg_id, SubmissionId(5)));
        // completed=4：arena 未回收 → 物理 range 不释放。
        let r = state.collect_retired_segments(&mut arena, SubmissionId(4));
        assert_eq!(r.retired_segments, 0);
        assert!(state.segment_map.contains_key(&seg_id));
        // completed=5：arena 回收该段 → 物理 range 释放。
        let r = state.collect_retired_segments(&mut arena, SubmissionId(5));
        assert_eq!(r.retired_segments, 1);
        assert_eq!(r.freed_ranges, 1);
        assert_eq!(r.freed_words, 5);
        assert!(!state.segment_map.contains_key(&seg_id));
        // 释放的物理 range 可复用于新段（first-fit 从 0 开始）。
        let b = insert_plane(
            &mut arena,
            region,
            SurfaceFamily::PosZ,
            2,
            I3::new(1, 0, 0),
            1,
            words(2, 30),
            5,
        );
        let u2 = state
            .plan_upload(&arena, &cache, region, &[b], token)
            .unwrap();
        assert_eq!(u2.new_segments.len(), 1);
        assert_eq!(u2.descriptor_entries[0].word_offset, 0);
        // b 的段 = header + 行表 + 2 记录 = 4 字。
        assert_eq!(u2.descriptor_entries[0].word_count, 4);
    }

    // -----------------------------------------------------------------------
    // 配置校验
    // -----------------------------------------------------------------------

    #[test]
    fn validate_config_rejects_zero_capacity() {
        let limits = wgpu::Limits::default();
        let mut config = test_config();
        config.stripe_word_capacity = 0;
        assert!(matches!(
            validate_config(&config, &limits),
            Err(SourceHeapError::ZeroCapacity("stripe_word_capacity"))
        ));
        let mut config = test_config();
        config.segment_capacity = 0;
        assert!(matches!(
            validate_config(&config, &limits),
            Err(SourceHeapError::ZeroCapacity("segment_capacity"))
        ));
        let mut config = test_config();
        config.template_capacity = 0;
        assert!(matches!(
            validate_config(&config, &limits),
            Err(SourceHeapError::ZeroCapacity("template_capacity"))
        ));
        let mut config = test_config();
        config.key_capacity = 0;
        assert!(matches!(
            validate_config(&config, &limits),
            Err(SourceHeapError::ZeroCapacity("key_capacity"))
        ));
    }

    #[test]
    fn validate_config_rejects_buffers_over_limits() {
        // storage binding 上限过小。
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: 64,
            ..wgpu::Limits::default()
        };
        let err = validate_config(&test_config(), &limits).unwrap_err();
        assert!(matches!(
            err,
            SourceHeapError::BufferTooLarge {
                resource: "stripe_records",
                ..
            }
        ));
        // 总缓冲上限过小。
        let limits = wgpu::Limits {
            max_buffer_size: 64,
            ..wgpu::Limits::default()
        };
        let err = validate_config(&test_config(), &limits).unwrap_err();
        assert!(matches!(err, SourceHeapError::BufferTooLarge { .. }));
    }

    #[test]
    fn validate_config_computes_byte_sizes() {
        let limits = wgpu::Limits::default();
        let sizes = validate_config(&test_config(), &limits).unwrap();
        assert_eq!(sizes.stripe_bytes, 128 * 8);
        assert_eq!(sizes.segment_bytes, 32 * 16);
        assert_eq!(sizes.template_bytes, 32 * 32);
        assert_eq!(sizes.key_bytes, 256 * 32);
    }

    #[test]
    fn default_config_has_recommended_capacities() {
        let config = SourceHeapConfig::default();
        assert_eq!(config.stripe_word_capacity, 1 << 20);
        assert_eq!(config.segment_capacity, 1 << 16);
        assert_eq!(config.template_capacity, 1 << 16);
        assert_eq!(config.key_capacity, u16::MAX as u32 + 1);
        assert!(!config.debug_copy_src);
    }
}
