//! # 共享表面 IR（surface_ir）
//!
//! 体素→表面的**逻辑中间表示**，由 [`voxel_render`](crate) 的 CPU 条带/模板
//! 管线与未来的碰撞适配共同消费。本模块只依赖 voxel 自身的数学与存储类型，
//! **不依赖** `wgpu`、`rayon`、`serde` 或网络库——若碰撞需要三角面，应复用
//! 这里的 CPU 几何描述，而不是回读 GPU buffer。
//!
//! ## 14 个表面族
//!
//! 6 个轴向完整格面 + 8 个 45 度斜面（4 水平朝向 × 朝上/朝下）。族编号是
//! 规范顺序的一部分，CPU 与 GPU 都使用显式族参数表，不依赖枚举排列。
//! 详见 [`family`]。
//!
//! ## 64 位表面记录
//!
//! 条带与矩形共享一份 64 位记录布局（见 [`codec`]）：族 4 位 · 层 10 位 ·
//! row/start/width_minus_one/height_minus_one/key_id。逻辑类型 [`SurfaceRecord`]
//! 的编解码必须通过 `round-trip` 测试与编译期尺寸断言锁定。
//!
//! ## 确定性纪律
//!
//! `MergeKeyId` 只在一个规范构建批次内有意义，不是网络/材质永久 ID。
//! `KeyTable::canonicalize` 必须排序后去重再分配 ID——**禁止**用 `HashMap`
//! 的迭代顺序直接设 ID。模板排序固定为
//! `template_id -> position.z -> position.y -> position.x -> key`。
//!
//! ## 平面合并（Phase 3）
//!
//! [`merge`] 提供按编译期区域 profile（[`crate::RegionProfile`]，32³/64³/
//! 128³/256³）参数化的共享合并核心：`PlaneGrid<P>` 工作区、`RunMerge` 与
//! `CanonicalGreedy` 两种合并模式，输出可编码的
//! [`SurfaceRecord`]。扫描固定为 `row -> column`，区域边长由
//! [`RegionProfile`] 推导；来源占用位图用 `bitvec::BitVec<u64, Lsb0>`
//! 表达，不依赖 GPU。运行期 profile 选择用 [`crate::MergeProfile`]（PLAN
//! §4.1），`SurfaceRecord` 编解码按其区域域校验。

pub mod codec;
pub mod family;
pub mod merge;
pub mod region;
pub mod template;

pub use codec::{RecordError, RecordWords, SurfaceRecord};
pub use family::{PlaneCell, PlaneMapping, SurfaceFamily, SurfaceFamilyInfo, SURFACE_FAMILY_COUNT};
pub use merge::{merge_plane, CellConflict, MergeMode, PlaneCellError, PlaneGrid, REGION_VOXELS};
pub use region::{CpuFaceGeometry, CpuRegionFace, CpuRegionSurface};
pub use template::{complementary_can_upgrade, TemplateInstance};
