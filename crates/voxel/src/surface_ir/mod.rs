//! # 共享表面 IR（surface_ir）
//!
//! 表面分类、编码与几何描述的数据契约，不构建渲染网格。
//! GPU 编译器共享材料分类；渲染页自身的格式由 voxel_render 管理。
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

pub mod codec;
pub mod family;
pub mod region;
pub mod template;

pub use codec::{RecordError, RecordWords, SurfaceRecord};
pub use family::{PlaneCell, PlaneMapping, SURFACE_FAMILY_COUNT, SurfaceFamily, SurfaceFamilyInfo};
pub use region::{CpuFaceGeometry, CpuRegionFace, CpuRegionSurface};
pub use template::{TemplateInstance, complementary_can_upgrade};
