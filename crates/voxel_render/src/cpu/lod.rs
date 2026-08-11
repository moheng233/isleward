//! LOD 降采样与 LOD1 区域矩形生成（PLAN §Phase G 工作项 1）。
//!
//! # 定位
//!
//! LOD0 全分辨率矩形由 [`crate::cpu::oracle::build_region_surface`] 产生；
//! 本模块在其之前加一层**体素降采样**，让同一套全量矩形管线以更粗
//! profile 重跑一遍，产出 LOD1 区域面片：
//!
//! ```text
//! ModelVersion（LOD0，merge 区域）        ModelVersion（LOD1，同 merge 区域）
//!         │ downsample_model_2x                     │ build_region_surface
//!         ▼                                         ▼
//! 2×2×2 降采样 → 半分辨率模型（boxify）        CpuRegionSurface（LOD1 面片）
//! ```
//!
//! LOD1 模型与 LOD0 **同 merge 区域坐标域**（不偏移）：LOD0 区域原点
//! `merge_region * src_voxels` 的体素被 2×2×2 合并，落到 LOD1 区域
//! `merge_region * dst_voxels`（= 原点的 ½）——同一 merge 区域索引下，
//! LOD1 的区域内容恰为 LOD0 区域内容缩放 ½，无需坐标平移。
//!
//! # 降采样语义（策划定案，不得偏离）
//!
//! 1. **占据 = 膨胀**：目标体素对应源 2×2×2 邻域（基 = 区域原点 + t·2），
//!    ≥1 个非空气体素即占据。**禁止多数票**——1 体素厚的薄墙也必须保留，
//!    否则 LOD1 相对 LOD0 缺面产生裂缝。
//! 2. **材质**：取 2×2×2 中**首个非空气体素**的材质，遍历顺序固定
//!    （z 最慢、x 最快：`for dz { for dy { for dx } }`），保证确定性。
//! 3. **形状 boxify**：占据体素一律 `Symbol::new(1, material)`（Full）。
//!    全 Full 世界 ⇒ 模板候选自然为空（Full 对 Full = 隐藏、Full 对 Air =
//!    整格矩形，见 rect_builder 四态遮挡分流）。
//! 4. **目标 profile**：`src_profile` 半档（256→128、128→64、64→32）；
//!    **Profile32 不降级**（32 已是 1 区块，LOD1 = Profile32，半分辨率
//!    16³ 内容仍放同一区块），见 [`lod1_profile`]。
//!
//! # 依赖边界
//!
//! 只依赖 `voxel` 共享逻辑层与 `crate::cpu::oracle`（全量矩形管线），不引入
//! Cargo 依赖，不调用 wgpu（PLAN §3.2）。确定性由固定遍历顺序 +
//! oracle 的 `BTreeSet`/`canonicalize` 决定，无 `HashMap` 迭代顺序参与。

use std::sync::Arc;

use voxel::model::I3;
use voxel::surface_ir::merge::MergeMode;
use voxel::surface_ir::region::CpuRegionSurface;
use voxel::{Chunk, MergeProfile, ModelVersion, Symbol, VoxelModel};

use crate::cpu::oracle::{build_region_surface, OracleError};

/// LOD1 profile 映射：源 profile 的半档（`voxels_axis` 减半）。
///
/// `Profile32 → Profile32`（不降级：32 已是 1 区块，LOD1 仍用同一区块装
/// 半分辨率 16³ 内容；此时 `downsample_model_2x` 的目标域为
/// `[0, 16)³`，同一区块的 `[16, 32)` 部分保持空气）。
#[inline]
pub fn lod1_profile(src: MergeProfile) -> MergeProfile {
    match src {
        MergeProfile::Profile256 => MergeProfile::Profile128,
        MergeProfile::Profile128 => MergeProfile::Profile64,
        MergeProfile::Profile64 => MergeProfile::Profile32,
        MergeProfile::Profile32 => MergeProfile::Profile32,
    }
}

/// 2×2×2 降采样构建半分辨率 `VoxelModel`（PLAN §Phase G 工作项 1）。
///
/// 源域为 `merge_region` 区域局部 `[0, src_profile.voxels_axis())³`
/// （**模型全局坐标**：区域原点 + 区域局部）；目标域 `[0, V/2)³` 与源同
/// merge 区域索引（同坐标域，不偏移）。目标模型只覆盖源 merge 区域对应
/// 的区块范围（`dst_profile.blocks_axis()` 个区块/轴），全部内容一次事务
/// `publish`。
///
/// # 实现路径
///
/// - 目标模型逐 32³ 区块用 [`Chunk::from_fn`] 构造（闭包内按语义规则查源
///   快照 `symbol_at`），再 [`ModelEdit::set_block`] 整块写入——O(块) 批量
///   路径（voxel 推荐写法，见 `crates/voxel/src/model/mod.rs` 参考用法）；
/// - 全空气区块（`chunk.is_empty()`）**直接跳过** `set_block`：空槽天然
///   `Slot::Empty`，省内存且不产生无谓脏区块记录；
/// - 区块内符号种类超上限（32）由 `from_fn` 返回 `TableFull`——模型层硬
///   契约，直接 `expect` 上报（降采样后单区块理论上限 16³ 种材质，模型
///   层 32 符号约束不适用于此调用方，触发即缺陷）。
///
/// # 源读取边界
///
/// 目标体素 `t` 的邻域基 `region_origin + t·2` 恒落在源区域内（`t < V/2`，
/// `2t+1 < V`），故无需边界分支；闭包内 `symbol_at` 越界返回空气仅作防御
/// （Profile32 降档时目标区块 `[16, 32)` 部分超出目标域，显式返回空气，
/// 不采样区域域界外源体素）。
pub fn downsample_model_2x(
    snapshot: &Arc<ModelVersion>,
    src_profile: MergeProfile,
    merge_region: I3,
) -> VoxelModel {
    let src_voxels = src_profile.voxels_axis() as i32;
    let region_origin = merge_region * src_voxels;
    let dst_profile = lod1_profile(src_profile);
    let dst_voxels = src_voxels / 2;
    let dst_blocks_axis = dst_profile.blocks_axis() as i32;
    let block_size = voxel::BLOCK_SIZE as i32;

    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for bz in 0..dst_blocks_axis {
        for by in 0..dst_blocks_axis {
            for bx in 0..dst_blocks_axis {
                let block = I3::new(bx, by, bz);
                let block_origin = block * block_size;
                // 目标体素 t 的源邻域基 = 区域原点 + t·2；遍历顺序固定
                // （z 最慢、x 最快），首个非空气即目标材质。
                let chunk = Chunk::from_fn(|lx, ly, lz| {
                    let t = block_origin + I3::new(lx as i32, ly as i32, lz as i32);
                    // 目标域界外（仅 Profile32 降档时出现）：区域域界外源
                    // 体素不采样，恒空气。
                    if t.x >= dst_voxels || t.y >= dst_voxels || t.z >= dst_voxels {
                        return Symbol::AIR;
                    }
                    let base = region_origin + t * 2;
                    for dz in 0..2i32 {
                        for dy in 0..2i32 {
                            for dx in 0..2i32 {
                                let s = snapshot.symbol_at(base + I3::new(dx, dy, dz));
                                if !s.is_air() {
                                    // boxify：占据体素一律 Full 形状。
                                    return Symbol::new(1, s.material());
                                }
                            }
                        }
                    }
                    Symbol::AIR
                })
                .expect("LOD1 区块符号种类超过模型层上限（32）");
                if !chunk.is_empty() {
                    edit.set_block(block, chunk)
                        .expect("LOD1 降采样 set_block 失败（防御分支）");
                }
            }
        }
    }
    edit.publish();
    model
}

/// 由源快照直接产出 LOD1 区域表面（降采样 + 全量矩形化一步）。
///
/// 实现 = [`downsample_model_2x`] → 对降采样模型快照走
/// [`build_region_surface`]（`CanonicalGreedy`，`lod1_profile(src)`）。
///
/// # merge_region 语义
///
/// LOD1 模型与 LOD0 同坐标域（LOD0 的 `[0, V)` → LOD1 的 `[0, V/2)`），
/// 同一 merge 区域索引下 LOD1 区域原点 = `merge_region * lod1_voxels_axis`，
/// 恰为 LOD0 区域内容缩放 ½ 后的位置，**无需坐标平移**——直接透传
/// `merge_region`。
///
/// 空区域合法：返回该区域的空面片集合与空键表（oracle 语义）。
pub fn build_lod1_region_surface(
    snapshot: &Arc<ModelVersion>,
    src_profile: MergeProfile,
    merge_region: I3,
) -> Result<CpuRegionSurface, OracleError> {
    let lod1 = downsample_model_2x(snapshot, src_profile, merge_region);
    let lod1_snapshot = lod1.snapshot();
    build_region_surface(
        &lod1_snapshot,
        lod1_profile(src_profile),
        merge_region,
        MergeMode::CanonicalGreedy,
    )
}

#[cfg(test)]
mod tests;
