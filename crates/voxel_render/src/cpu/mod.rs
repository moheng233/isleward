//! CPU 条带管线：把 [`voxel::ModelVersion`] 不可变快照变成区块条带/模板 IR。
//!
//! ```text
//! voxel::ChangeJournal（体素级变更）
//!         │  build_render_dirty_journal
//!         ▼
//! RenderDirtyJournal（面粒度任务 + 光晕依赖 + 提交组）
//!         │  journal_to_tasks
//!         ▼
//! StripeTask（只读快照 + 区块 + 精确范围）
//!         │  build_stripes（遮挡判定 -> 面分类 -> 行内 RLE）
//!         ▼
//! StripeBatch（StripeLine 扫描线 + 模板实例 + 规范 KeyTable）
//!         │  CpuStripeCache::rebuild_dirty_lines
//!         ▼
//! CpuStripeCache（区块/扫描线索引缓存）
//!         │  plane_surfaces -> StripeSourceArena::insert_plane_surface
//!         ▼
//! PlaneSource（引用完整平面当前条带的不可变段；GPU 上传输入）
//! ```
//!
//! 本模块只依赖 `voxel` 共享逻辑层，不依赖 `wgpu`（PLAN §3.2 依赖边界）。

pub mod cache;
pub mod journal;
pub mod oracle;
pub mod source_arena;
pub mod strips;

pub use cache::{
    full_stripe_tasks, journal_to_tasks, CachedLine, CpuStripeCache, LineKey, PlaneLineSource,
    PlaneSource, PlaneSurface, StripeDelta, TemplateKey,
};
pub use journal::{
    build_render_dirty_journal, BlockDependency, BuildToken, CommitGroup, CommitGroupId, PlaneKey,
    RenderChange, RenderDirtyJournal, ALL_SURFACE_FAMILIES, AXIAL_FAMILIES, REGION_VOXELS,
};
pub use oracle::{
    build_region_surface, expand_plane, ExpandedPlane, OracleConflict, OracleError,
    RecordProvenance,
};
pub use source_arena::{
    CompactReport, ImmutableSegment, SegmentId, StripeSourceArena, SubmissionId,
};
pub use strips::{build_stripes, CpuBuildError, StripeBatch, StripeLine, StripeSource, StripeTask};
