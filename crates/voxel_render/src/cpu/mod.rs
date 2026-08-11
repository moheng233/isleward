//! CPU 矩形管线：把 [`voxel::ModelVersion`] 不可变快照变成区域矩形/模板 IR。
//!
//! ```text
//! voxel::ChangeJournal（体素级变更）
//!         │  build_render_dirty_journal
//!         ▼
//! RenderDirtyJournal（面粒度任务 + 光晕依赖 + 提交组）
//!         │  CpuRectCache::rebuild_journal（增量；空日志/缓存 → 全量重建）
//!         ▼
//! RectBuildTask（只读快照 + 区块 + 精确范围 + 受影响平面）
//!         │  build_rects（四态遮挡 -> 键矩阵 -> 贪婪合并 -> 批次键表）
//!         ▼
//! RectBuildBatch（RectPlaneOutput 矩形 + 模板候选 + 规范 KeyTable）
//!         │  按 RectPlaneKey 替换/销槽 + 全量键表重映射
//!         ▼
//! CpuRectCache（平面级矩形缓存）
//!         │  region_surface（canonicalize 后输出；与 oracle 全量逐字节对照）
//!         ▼
//! CpuRegionSurface（区域面片：FullRect 面 + 模板池）
//! ```
//!
//! [`crate::cpu::oracle::build_region_surface`] 是「全量快照 → 区域面片」的
//! 对照基准（v2 Phase A T3 迁移：v1 条带路径 `strips.rs`/`cache.rs` 已删除，
//! oracle 消费 rect 链路）。本模块只依赖 `voxel` 共享逻辑层，不依赖 `wgpu`
//! （PLAN §3.2 依赖边界）。

pub mod journal;
pub mod lod;
pub mod oracle;
pub mod rect_builder;
pub mod rect_cache;
pub mod source_arena;
pub mod template_mesh;

pub use journal::{
    build_render_dirty_journal, BlockDependency, BuildToken, CommitGroup, CommitGroupId, PlaneKey,
    RenderChange, RenderDirtyJournal, ALL_SURFACE_FAMILIES, AXIAL_FAMILIES, REGION_VOXELS,
};
pub use lod::{build_lod1_region_surface, downsample_model_2x, lod1_profile};
pub use oracle::{build_region_surface, OracleError};
pub use rect_builder::{
    build_rects, PlaneRect, RectBuildBatch, RectBuildError, RectBuildTask, RectPlaneKey,
    RectPlaneOutput,
};
pub use rect_cache::{CachedRectPlane, CpuRectCache, RectDelta};
pub use source_arena::{
    CompactReport, ImmutableSegment, SegmentId, StripeSourceArena, SubmissionId,
};
pub use template_mesh::{build_template_mesh, CpuTemplateMesh, TemplateVertex};
