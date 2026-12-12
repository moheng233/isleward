//! CPU 区域平面 oracle（PLAN §8 / Phase 3 T2；v2 Phase A T3 迁移为 rect 链路）。
//!
//! 全量对照基准：从不可变快照全量构建 merge 区域面片，与
//! [`CpuRectCache`] 的增量 [`CpuRectCache::region_surface`] 逐矩形/逐字节
//! 对照（PLAN §Phase 3 验收语义：增量 == 全量 oracle）。
//!
//! # 迁移说明（v2 Phase A T3）
//!
//! v1 条带路径（`cpu/strips.rs`、`cpu/cache.rs`）已删除，本模块不再消费
//! `PlaneSource` 的条带段展开（`expand_plane`/provenance/conflicts 全部
//! 移除）。新职责：
//!
//! 1. [`ModelVersion::for_each_block`] 枚举 merge 区域全部非空区块；
//! 2. 14 族整块平面投影（与旧 `full_stripe_tasks` 的枚举方式同构，见
//!    [`crate::cpu::rect_builder::block_plane_layers`]）；
//! 3. 一次整区任务走 [`build_rects`]（rect 链路唯一合并语义 = `CanonicalGreedy`）；
//! 4. 收集矩形/模板 → [`CpuRegionSurface::canonicalize`]。
//!
//! `merge_plane(CanonicalGreedy)` 的真值对照（`PlaneGrid` 神谕）由
//! `rect_builder` 测试 `rects_match_canonical_greedy_oracle` 承担，本模块
//! 不重复实现合并；oracle 是「全量快照 → 区域面片」的对照基准，输出与
//! rect_cache 全量重建路径逐字节一致（测试锁定）。
//!
//! 依赖边界：只使用 `voxel` 共享逻辑层与 `cpu::{journal, rect_builder,
//! rect_cache}`，不引入任何 Cargo 依赖，不调用 wgpu。确定性由
//! `for_each_block` 迭代、`block_plane_layers` 枚举、`BTreeSet` 平面去重、
//! `build_rects` 平面级 `par_iter`（保持输入顺序）与 `canonicalize()` 决定；
//! 不使用 `HashMap`。

use std::sync::Arc;

use voxel::model::{Aabb, I3, RegionKey};
use voxel::surface_ir::codec::KeyTable;
use voxel::surface_ir::merge::MergeMode;
use voxel::surface_ir::region::{CpuFaceGeometry, CpuRegionFace, CpuRegionSurface};
use voxel::{MergeProfile, ModelVersion};

use crate::cpu::journal::{ALL_SURFACE_FAMILIES, BuildToken, PlaneKey};
use crate::cpu::rect_builder::{RectBuildError, RectBuildTask, block_plane_layers, build_rects};

/// oracle 构建错误（结构化；不静默忽略任何不一致）。
///
/// v1 的条带段/来源/冲突类变体随 `expand_plane` 删除全部移除；rect 链路
/// 的矩形生成错误由 [`OracleError::RectBuild`] 原样上报。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OracleError {
    /// 本阶段 oracle 恒定 `CanonicalGreedy` 对照（rect 链路的矩形生成语义）；
    /// 其余合并模式明确拒绝而非近似或静默降级。
    UnsupportedMergeMode(MergeMode),
    /// 矩形构建失败（[`RectBuildError`]；防御分支，正常数据不应触达）。
    RectBuild(RectBuildError),
}

/// 为 merge 区域构建全量区域面片（oracle；PLAN §5.5 / Phase 3 T2 迁移）。
///
/// - 内部用 [`ModelVersion::for_each_block`] 枚举 `merge_region` 内全部非空
///   区块（区块坐标按 `profile.region_shift()` 右移取区域；负区域 floor 正确）；
/// - 14 族整块平面投影去重 → 一次整区 [`build_rects`] 任务（代表区块 + 整块
///   AABB，键矩阵覆盖整个 merge 区域，与 `rect_cache::rebuild_full` 同构）；
/// - 收集每个平面的完整格矩形（`CpuFaceGeometry::FullRect`）与模板实例，
///   `key_table` 取批次规范表，最后 [`CpuRegionSurface::canonicalize`]；
/// - **空区域合法**：返回该区域的空面片集合与空键表（同 v1「空 source
///   列表合法」语义）。
///
/// `mode` 仅接受 [`MergeMode::CanonicalGreedy`]（rect 链路唯一合并语义；
/// 其余返回 [`OracleError::UnsupportedMergeMode`]）。
pub fn build_region_surface(
    snapshot: &Arc<ModelVersion>,
    profile: MergeProfile,
    merge_region: I3,
    mode: MergeMode,
) -> Result<CpuRegionSurface, OracleError> {
    if mode != MergeMode::CanonicalGreedy {
        return Err(OracleError::UnsupportedMergeMode(mode));
    }
    let token = BuildToken {
        source_id: 0,
        target_revision: snapshot.version(),
        dependency_revision: 0,
        build_epoch: 0,
    };
    // 1. 枚举 merge 区域全部非空区块（负区域 floor 正确：`>>` 为算术右移）。
    let region_shift = profile.region_shift() as i32;
    let mut blocks: Vec<I3> = Vec::new();
    snapshot.for_each_block(|b, _| {
        if b >> I3::splat(region_shift) == merge_region {
            blocks.push(b);
        }
    });
    // 空区域：合法（空面片 + 空键表）。
    if blocks.is_empty() {
        let mut surface = CpuRegionSurface {
            region: RegionKey::encode(merge_region),
            target_revision: snapshot.version(),
            key_table: KeyTable::default(),
            faces: Vec::new(),
            templates: Vec::new(),
        };
        surface.canonicalize(profile);
        return Ok(surface);
    }
    // 2. 该区域全部 14 族整块平面投影（去重排序；`BTreeSet` 迭代确定）。
    let mut plane_set: std::collections::BTreeSet<PlaneKey> = std::collections::BTreeSet::new();
    for b in &blocks {
        for family in ALL_SURFACE_FAMILIES {
            for layer in block_plane_layers(*b, family) {
                plane_set.insert(PlaneKey { family, layer });
            }
        }
    }
    // 3. 一次整区任务构建全部平面（代表区块 + 整块 AABB）。
    let task = RectBuildTask {
        snapshot: Arc::clone(snapshot),
        token,
        profile,
        block: blocks[0],
        local_aabb: whole_block_aabb(),
        affected_planes: plane_set.into_iter().collect(),
        covered: smallvec::smallvec![],
    };
    let batch = build_rects(task).map_err(OracleError::RectBuild)?;
    // 4. 收集矩形/模板（防御：只收本 merge 区域平面——`convert_plane` 以
    //    区块 merge 区域产出键，任务块在区域内，该过滤保证边界健壮）。
    let mut faces = Vec::new();
    let mut templates = Vec::new();
    for plane in &batch.planes {
        if plane.plane.merge_region != merge_region.to_array() {
            continue;
        }
        for rec in &plane.rects {
            faces.push(CpuRegionFace {
                region: RegionKey::encode(merge_region),
                family: rec.family,
                geometry: CpuFaceGeometry::FullRect(*rec),
                key: rec.key,
            });
        }
        templates.extend(plane.templates.iter().copied());
    }
    let mut surface = CpuRegionSurface {
        region: RegionKey::encode(merge_region),
        target_revision: snapshot.version(),
        key_table: batch.key_table,
        faces,
        templates,
    };
    surface.canonicalize(profile);
    Ok(surface)
}

/// 整块 AABB（全量任务逃逸阀；与 rect_cache 同构）。
fn whole_block_aabb() -> Aabb {
    Aabb {
        min: I3::ZERO,
        max: I3::splat(voxel::BLOCK_SIZE as i32 - 1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::cpu::journal::build_render_dirty_journal;
    use crate::cpu::rect_cache::CpuRectCache;
    use voxel::surface_ir::codec::{MergeKey, RenderClass, SurfaceRecord};
    use voxel::surface_ir::family::SurfaceFamily;
    use voxel::surface_ir::merge::{PlaneGrid, merge_plane};
    use voxel::{DefaultRegionProfile, Symbol, VoxelModel};

    fn sym(shape: u8, material: u8) -> Symbol {
        Symbol::new(shape, material)
    }

    /// 便捷封装：Profile256 全量 oracle。
    fn oracle(snapshot: &Arc<ModelVersion>, region: I3) -> CpuRegionSurface {
        build_region_surface(
            snapshot,
            MergeProfile::Profile256,
            region,
            MergeMode::CanonicalGreedy,
        )
        .expect("oracle 全量构建")
    }

    /// 便捷封装：指定 profile 全量 oracle。
    fn oracle_for(
        snapshot: &Arc<ModelVersion>,
        profile: MergeProfile,
        region: I3,
    ) -> CpuRegionSurface {
        build_region_surface(snapshot, profile, region, MergeMode::CanonicalGreedy)
            .expect("oracle 全量构建")
    }

    /// 提取指定 family/layer 的 FullRect 记录（按 face 声明族 + 内嵌记录层筛）。
    fn full_rects(
        surface: &CpuRegionSurface,
        family: SurfaceFamily,
        layer: i16,
    ) -> Vec<SurfaceRecord> {
        surface
            .faces
            .iter()
            .filter_map(|f| {
                if f.family != family {
                    return None;
                }
                match &f.geometry {
                    CpuFaceGeometry::FullRect(rec) if rec.layer == layer => Some(*rec),
                    _ => None,
                }
            })
            .collect()
    }

    /// 单材质 8×8 区块整面墙（Profile256）→ oracle 输出单个 256×256 矩形。
    #[test]
    fn one_material_wall_across_8x8_blocks_is_one_rect() {
        let mut model = VoxelModel::empty();
        {
            let mut e = model.begin_edit();
            // 1 体素高平顶墙：x∈[0,256)、z∈[0,256)、y=0 单层。
            e.fill(I3::new(0, 0, 0), I3::new(255, 0, 255), sym(1, 5))
                .unwrap();
            e.publish();
        }
        let snapshot = model.snapshot();
        let surface = oracle(&snapshot, I3::new(0, 0, 0));
        // PosY 顶面（y=0 层体素上缘，layer 1）必须唯一 256×256 矩形。
        let rects = full_rects(&surface, SurfaceFamily::PosY, 1);
        assert_eq!(rects.len(), 1, "同区域单材质墙必须合并为一个矩形");
        assert_eq!((rects[0].start, rects[0].row), (0, 0));
        assert_eq!((rects[0].width, rects[0].height), (256, 256));
    }

    /// 同区域 PosY 面跨 32-block 边界：输出单矩形（64×32），区块边界
    /// 不是矩形边界。
    #[test]
    fn block_boundary_is_not_a_rect_boundary() {
        let mut model = VoxelModel::empty();
        {
            let mut e = model.begin_edit();
            // 墙 x∈[0,64)、z∈[0,32)（跨 x=32 区块边界），y=0 单层。
            e.fill(I3::new(0, 0, 0), I3::new(63, 0, 31), sym(1, 5))
                .unwrap();
            e.publish();
        }
        let snapshot = model.snapshot();
        let surface = oracle(&snapshot, I3::new(0, 0, 0));
        let rects = full_rects(&surface, SurfaceFamily::PosY, 1);
        assert_eq!(rects.len(), 1, "跨区块边界不得切断矩形");
        assert_eq!((rects[0].width, rects[0].height), (64, 32));
    }

    /// 墙跨两个相邻渲染区域：各区域独立输出自己的 256×256 矩形，绝不跨
    /// region 合并。
    #[test]
    fn region_boundary_is_a_hard_boundary() {
        let mut model = VoxelModel::empty();
        {
            let mut e = model.begin_edit();
            // x∈[0,512)（区域 0 与区域 1 各 256），y=0 单层，z∈[0,256)。
            e.fill(I3::new(0, 0, 0), I3::new(511, 0, 255), sym(1, 5))
                .unwrap();
            e.publish();
        }
        let snapshot = model.snapshot();
        let surface0 = oracle(&snapshot, I3::new(0, 0, 0));
        let surface1 = oracle(&snapshot, I3::new(1, 0, 0));
        assert_eq!(surface0.region, RegionKey::encode(I3::new(0, 0, 0)));
        assert_eq!(surface1.region, RegionKey::encode(I3::new(1, 0, 0)));
        assert!(surface0.faces.iter().all(|f| f.region == surface0.region));
        assert!(surface1.faces.iter().all(|f| f.region == surface1.region));
        let rects0 = full_rects(&surface0, SurfaceFamily::PosY, 1);
        let rects1 = full_rects(&surface1, SurfaceFamily::PosY, 1);
        assert_eq!(rects0.len(), 1, "区域 0 顶面必须是一个矩形");
        assert_eq!(rects1.len(), 1, "区域 1 顶面必须是一个矩形");
        assert_eq!((rects0[0].width, rects0[0].height), (256, 256));
        assert_eq!((rects1[0].width, rects1[0].height), (256, 256));
    }

    /// 核心验收：`CpuRectCache` 增量 `region_surface` 与 oracle 全量
    /// `build_region_surface` 逐字节一致（PLAN §Phase 3 验收语义迁移）；
    /// Profile256 + Profile128 双档（Profile128 为 oracle 直接对照缺口补档）。
    #[test]
    fn incremental_region_surface_equals_full_rebuild() {
        for profile in [MergeProfile::Profile256, MergeProfile::Profile128] {
            let mut model = VoxelModel::empty();
            {
                let mut e = model.begin_edit();
                e.fill(I3::new(0, 0, 0), I3::new(127, 31, 31), sym(1, 5))
                    .unwrap();
                e.publish();
            }
            let v0 = model.snapshot();
            let journal0 = build_render_dirty_journal(&model, None, Arc::clone(&v0), 1);
            let mut cache = CpuRectCache::new(profile);
            cache.rebuild_journal(&journal0, &v0).expect("初始全量重建");

            // 编辑：把 x∈[64,128)（区块 2/3 边界）墙改为材质 6，覆盖跨区块
            // 边界的增量路径；编辑保持在区域 (0,0,0) 内（Profile128 下
            // x=128 恰为区域边界），保证增量键表与 oracle 键表一致。
            {
                let mut e = model.begin_edit();
                e.fill(I3::new(64, 0, 0), I3::new(127, 31, 31), sym(1, 6))
                    .unwrap();
                e.publish();
            }
            let v1 = model.snapshot();
            let journal1 = build_render_dirty_journal(&model, Some(&v0), Arc::clone(&v1), 1);
            cache.rebuild_journal(&journal1, &v1).expect("增量重建");
            assert_eq!(
                cache.target_revision,
                v1.version(),
                "增量缓存必须结算到目标版本"
            );

            let surface_inc = cache.region_surface(I3::new(0, 0, 0));
            let surface_full = oracle_for(&v1, profile, I3::new(0, 0, 0));
            assert_eq!(
                surface_inc, surface_full,
                "profile {profile:?}：CpuRectCache 增量 region_surface 必须与 oracle 全量逐字节一致"
            );
        }
    }

    /// 构造跨多 merge 区域模型（每档 profile 坐标域适配）：区域 (0,0,0)
    /// 双材质顶墙 + 斜坡模板（含模板形状）、区域 (1,0,0) 双材质墙、负区域
    /// (-1,-1,-1) 双材质区块（负坐标 floor 验证）。全部区域使用同一材质
    /// 集合 {5,6}，保证每区域 oracle 键表 == 缓存全局键表。
    fn build_multi_region_scene(model: &mut VoxelModel, profile: MergeProfile) {
        let blocks_axis = profile.blocks_axis() as i32;
        let voxels_axis = profile.voxels_axis() as i32;
        let block_size = voxel::BLOCK_SIZE as i32;
        let mut e = model.begin_edit();
        // 区域 (0,0,0)：y=0 单层墙左右分半双材质（多块）+ 斜坡模板 + 支撑。
        e.fill(
            I3::new(0, 0, 0),
            I3::new(voxels_axis / 2 - 1, 0, voxels_axis - 1),
            sym(1, 5),
        )
        .unwrap();
        e.fill(
            I3::new(voxels_axis / 2, 0, 0),
            I3::new(voxels_axis - 1, 0, voxels_axis - 1),
            sym(1, 6),
        )
        .unwrap();
        e.set(I3::new(2, 2, 2), sym(2, 5)).unwrap();
        e.set(I3::new(3, 2, 2), sym(1, 5)).unwrap();
        // 区域 (1,0,0)：双材质墙（块粒度分半）。
        let sx = blocks_axis * block_size;
        e.fill(
            I3::new(sx, 0, 0),
            I3::new(sx + voxels_axis / 2 - 1, 0, voxels_axis - 1),
            sym(1, 5),
        )
        .unwrap();
        e.fill(
            I3::new(sx + voxels_axis / 2, 0, 0),
            I3::new(sx + voxels_axis - 1, 0, voxels_axis - 1),
            sym(1, 6),
        )
        .unwrap();
        // 负区域 (-1,-1,-1)：区块 (-1,-1,-1) 双材质（region_shift 过滤与
        // 负区域 floor 验证）。
        e.fill(
            I3::new(-block_size, -block_size, -block_size),
            I3::new(-block_size / 2 - 1, -1, -1),
            sym(1, 5),
        )
        .unwrap();
        e.fill(
            I3::new(-block_size / 2, -block_size, -block_size),
            I3::new(-1, -1, -1),
            sym(1, 6),
        )
        .unwrap();
        e.publish();
    }

    /// oracle 全量路径与 `CpuRectCache` 全量重建（`rebuild_journal` 空日志
    /// 触发 full rebuild）输出逐字节一致（两路径同构的回归护栏）；四档
    /// profile（Profile256/128/64/32）全参数化，模型分布到正坐标与含负
    /// 坐标的多个 merge 区域（验证 `region_shift` 过滤与负区域 floor）。
    #[test]
    fn oracle_matches_rect_cache_full_rebuild() {
        for profile in [
            MergeProfile::Profile256,
            MergeProfile::Profile128,
            MergeProfile::Profile64,
            MergeProfile::Profile32,
        ] {
            let mut model = VoxelModel::empty();
            build_multi_region_scene(&mut model, profile);
            let snapshot = model.snapshot();
            let journal = build_render_dirty_journal(&model, None, Arc::clone(&snapshot), 1);
            let mut cache = CpuRectCache::new(profile);
            cache
                .rebuild_journal(&journal, &snapshot)
                .expect("全量重建");

            // 枚举全部非空 merge 区域（正坐标 + 含负坐标）逐字节对照。
            let shift = profile.region_shift() as i32;
            let mut regions: std::collections::BTreeSet<[i32; 3]> =
                std::collections::BTreeSet::new();
            snapshot.for_each_block(|b, _| {
                regions.insert((b >> I3::splat(shift)).to_array());
            });
            assert!(
                regions.iter().any(|r| r.iter().all(|&c| c >= 0)),
                "模型必须覆盖正坐标 merge 区域"
            );
            assert!(
                regions.iter().any(|r| r.iter().any(|&c| c < 0)),
                "模型必须覆盖含负坐标 merge 区域"
            );
            for region_arr in regions {
                let cache_surface = cache.region_surface(I3::from_array(region_arr));
                let oracle_surface = oracle_for(&snapshot, profile, I3::from_array(region_arr));
                assert_eq!(
                    cache_surface, oracle_surface,
                    "profile {profile:?} 区域 {region_arr:?}：oracle 全量与 rect_cache 全量必须逐字节一致"
                );
            }
        }
    }

    /// 模板与完整格矩形池分流：oracle 输出中模板只进 `templates`（斜坡
    /// 场景非空），faces 全部为 `FullRect`（模板几何不得进入 faces）。
    #[test]
    fn template_pool_and_full_rect_pool_partition_surface_set() {
        let mut model = VoxelModel::empty();
        {
            let mut e = model.begin_edit();
            // 完整格墙（full rect 来源）。
            e.fill(I3::new(0, 0, 0), I3::new(95, 31, 31), sym(1, 5))
                .unwrap();
            // 斜坡（shape 2）＋ 支撑方块：触发模板候选。
            e.set(I3::new(200, 10, 10), sym(2, 7)).unwrap();
            e.set(I3::new(201, 10, 10), sym(1, 7)).unwrap();
            e.publish();
        }
        let snapshot = model.snapshot();
        let surface = oracle(&snapshot, I3::new(0, 0, 0));

        assert!(!surface.templates.is_empty(), "斜坡场景必须产生模板");
        for t in &surface.templates {
            // 模板键必须在本区域键表内（key < key_table.len()）。
            assert!(
                (t.key.0 as usize) < surface.key_table.len(),
                "模板键越出区域键表"
            );
        }
        assert!(!surface.faces.is_empty(), "完整格墙必须产生 full rect");
        assert!(
            surface
                .faces
                .iter()
                .all(|f| matches!(f.geometry, CpuFaceGeometry::FullRect(_))),
            "faces 不得包含 Template 几何"
        );
    }

    /// 构造跨两个相邻 merge 区域、材质集**不相交**的模型（每档 profile
    /// 坐标域适配）：区域 (0,0,0) 只用材质 {1,2}（双材质墙 + 斜坡模板），
    /// 区域 (1,0,0) 只用材质 {5,7}（双材质墙 + 斜坡模板）。两区域键集
    /// 不相交 → 缓存全局键表 4 键，而各区域局部键表仅含自身材质（2 键）。
    fn build_disjoint_material_scene(model: &mut VoxelModel, profile: MergeProfile) {
        let blocks_axis = profile.blocks_axis() as i32;
        let voxels_axis = profile.voxels_axis() as i32;
        let block_size = voxel::BLOCK_SIZE as i32;
        let mut e = model.begin_edit();
        // 区域 (0,0,0)：材质 {1,2}（双材质墙 + 斜坡模板）。
        e.fill(
            I3::new(0, 0, 0),
            I3::new(voxels_axis / 2 - 1, 0, voxels_axis - 1),
            sym(1, 1),
        )
        .unwrap();
        e.fill(
            I3::new(voxels_axis / 2, 0, 0),
            I3::new(voxels_axis - 1, 0, voxels_axis - 1),
            sym(1, 2),
        )
        .unwrap();
        e.set(I3::new(4, 2, 4), sym(2, 1)).unwrap();
        e.set(I3::new(5, 2, 4), sym(1, 1)).unwrap();
        // 区域 (1,0,0)：材质 {5,7}（双材质墙 + 斜坡模板）。
        let sx = blocks_axis * block_size;
        e.fill(
            I3::new(sx, 0, 0),
            I3::new(sx + voxels_axis / 2 - 1, 0, voxels_axis - 1),
            sym(1, 5),
        )
        .unwrap();
        e.fill(
            I3::new(sx + voxels_axis / 2, 0, 0),
            I3::new(sx + voxels_axis - 1, 0, voxels_axis - 1),
            sym(1, 7),
        )
        .unwrap();
        e.set(I3::new(sx + 4, 2, 4), sym(2, 5)).unwrap();
        e.set(I3::new(sx + 5, 2, 4), sym(1, 5)).unwrap();
        e.publish();
    }

    /// `region_surface` 键表作用域回归（多区域 + 材质集不相交）：返回的
    /// `CpuRegionSurface.key_table` 必须是本区域 faces/templates 实际引用
    /// 键的 canonicalize 区域局部表，而非缓存全局键表原样克隆。
    ///
    /// 区域 (0,0,0) 只用材质 {1,2}、区域 (1,0,0) 只用材质 {5,7}（不相交）。
    /// 缓存全局键表含 4 键，但每个区域局部键表只含 2 键；逐区域与 oracle
    /// 全量（`build_region_surface`，批次局部键表语义）逐字节对照，并断言
    /// 局部键表互不相等、键数/材质集符合各自区域、faces/templates 的 key
    /// 引用全部重映射且在局部表内合法。空区域 (2,0,0) 与 oracle 一致返回
    /// 空键表。
    #[test]
    fn region_surface_uses_region_local_key_table() {
        for profile in [
            MergeProfile::Profile256,
            MergeProfile::Profile128,
            MergeProfile::Profile64,
        ] {
            let mut model = VoxelModel::empty();
            build_disjoint_material_scene(&mut model, profile);
            let snapshot = model.snapshot();
            let journal = build_render_dirty_journal(&model, None, Arc::clone(&snapshot), 1);
            let mut cache = CpuRectCache::new(profile);
            cache
                .rebuild_journal(&journal, &snapshot)
                .expect("全量重建");

            // 全局键表 = 4 键（{1,2,5,7}，两区域材质集不相交）。
            assert_eq!(
                cache.key_table.keys.len(),
                4,
                "profile {profile:?}：全局键表应含 4 个键"
            );

            // 逐区域：region_surface 必须与 oracle 全量逐字节一致（含键表）。
            let regions = [I3::new(0, 0, 0), I3::new(1, 0, 0)];
            let surfaces: Vec<CpuRegionSurface> = regions
                .iter()
                .map(|&r| {
                    let s = cache.region_surface(r);
                    let o = oracle_for(&snapshot, profile, r);
                    assert_eq!(
                        s, o,
                        "profile {profile:?} 区域 {r:?}：region_surface 必须与 oracle 全量逐字节一致（含区域局部键表）"
                    );
                    s
                })
                .collect();

            // 各区域局部键表互不相等，键数符合各自材质集。
            assert_ne!(
                surfaces[0].key_table, surfaces[1].key_table,
                "profile {profile:?}：不相交材质集的区域局部键表必须互不相同"
            );
            assert_eq!(
                surfaces[0].key_table.keys.len(),
                2,
                "profile {profile:?}：区域 A 材质集 {{1,2}} 局部键表应为 2 键"
            );
            assert_eq!(
                surfaces[1].key_table.keys.len(),
                2,
                "profile {profile:?}：区域 B 材质集 {{5,7}} 局部键表应为 2 键"
            );
            assert!(
                surfaces[0]
                    .key_table
                    .keys
                    .iter()
                    .all(|k| k.material == 1 || k.material == 2),
                "profile {profile:?}：区域 A 局部键表必须只含材质 {{1,2}}"
            );
            assert!(
                surfaces[1]
                    .key_table
                    .keys
                    .iter()
                    .all(|k| k.material == 5 || k.material == 7),
                "profile {profile:?}：区域 B 局部键表必须只含材质 {{5,7}}"
            );

            // faces/templates 的 key 引用必须重映射且在各自局部键表内合法，
            // 声明 key 与 FullRect 内嵌记录 key 保持相等。
            for s in &surfaces {
                for f in &s.faces {
                    assert!(
                        (f.key.0 as usize) < s.key_table.len(),
                        "面片键越出区域局部键表"
                    );
                    if let CpuFaceGeometry::FullRect(rec) = &f.geometry {
                        assert_eq!(f.key, rec.key, "面片声明 key 必须与内嵌记录 key 相等");
                    }
                }
                for t in &s.templates {
                    assert!(
                        (t.key.0 as usize) < s.key_table.len(),
                        "模板键越出区域局部键表"
                    );
                }
            }

            // 空区域 (2,0,0)：与 oracle 一致返回空面片 + 空键表。
            let empty = cache.region_surface(I3::new(2, 0, 0));
            let empty_oracle = oracle_for(&snapshot, profile, I3::new(2, 0, 0));
            assert_eq!(empty, empty_oracle, "空区域必须与 oracle 一致（空键表）");
            assert!(
                empty.key_table.keys.is_empty() && empty.faces.is_empty(),
                "空区域键表与面片必须为空"
            );
        }
    }

    /// 多区域不相交材质集 + 增量路径：单格编辑落在区域 (1,0,0) 内（材质 5
    /// → 6）→ rebuild_journal 增量 → 逐区域与 oracle 全量逐字节对照（含
    /// 区域局部键表）。编辑引入新键后区域 B 局部键表 {5,6,7}（3 键），
    /// 区域 A 不受影响仍为 {1,2}（2 键）。
    #[test]
    fn region_surface_local_key_table_after_incremental_edit() {
        for profile in [
            MergeProfile::Profile256,
            MergeProfile::Profile128,
            MergeProfile::Profile64,
        ] {
            let mut model = VoxelModel::empty();
            build_disjoint_material_scene(&mut model, profile);
            let v0 = model.snapshot();
            let journal0 = build_render_dirty_journal(&model, None, Arc::clone(&v0), 1);
            let mut cache = CpuRectCache::new(profile);
            cache.rebuild_journal(&journal0, &v0).expect("初始全量重建");

            // 单格编辑：区域 (1,0,0) 内把一格材质 5 改为材质 6。
            {
                let mut e = model.begin_edit();
                let sx = (profile.blocks_axis() as i32) * voxel::BLOCK_SIZE as i32;
                e.set(I3::new(sx + 10, 0, 10), sym(1, 6)).unwrap();
                e.publish();
            }
            let v1 = model.snapshot();
            let journal1 = build_render_dirty_journal(&model, Some(&v0), Arc::clone(&v1), 1);
            cache.rebuild_journal(&journal1, &v1).expect("增量重建");

            // 逐区域与 oracle 全量对照（增量路径键表重映射必须与全量一致）。
            for region_arr in [[0, 0, 0], [1, 0, 0]] {
                let r = I3::from_array(region_arr);
                let surface_inc = cache.region_surface(r);
                let surface_full = oracle_for(&v1, profile, r);
                assert_eq!(
                    surface_inc, surface_full,
                    "profile {profile:?} 区域 {region_arr:?}：增量后 region_surface 必须与 oracle 全量逐字节一致"
                );
            }

            // 编辑引入材质 6 → 区域 B 局部键表 = {5,6,7}（3 键）；区域 A 不变。
            let surface_a = cache.region_surface(I3::new(0, 0, 0));
            let surface_b = cache.region_surface(I3::new(1, 0, 0));
            assert_eq!(
                surface_a.key_table.keys.len(),
                2,
                "profile {profile:?}：区域 A 键表应保持 {{1,2}} 2 键"
            );
            assert_eq!(
                surface_b.key_table.keys.len(),
                3,
                "profile {profile:?}：区域 B 增量后键表应含 {{5,6,7}} 3 键"
            );
            assert!(
                surface_b
                    .key_table
                    .keys
                    .iter()
                    .all(|k| [5, 6, 7].contains(&k.material)),
                "profile {profile:?}：区域 B 键表必须只含材质 {{5,6,7}}"
            );
        }
    }

    /// 多材质平面与 `PlaneGrid::<DefaultRegionProfile>` +
    /// `merge_plane(CanonicalGreedy)` 神谕逐矩形一致（集合、顺序、宽高、key）。
    #[test]
    fn canonical_greedy_matches_cpu_oracle_rect_by_rect() {
        let mut model = VoxelModel::empty();
        {
            let mut e = model.begin_edit();
            // 两个材质：x∈[0,128) 材质 5、x∈[128,256) 材质 6。
            e.fill(I3::new(0, 0, 0), I3::new(127, 0, 31), sym(1, 5))
                .unwrap();
            e.fill(I3::new(128, 0, 0), I3::new(255, 0, 31), sym(1, 6))
                .unwrap();
            e.publish();
        }
        let snapshot = model.snapshot();
        let surface = oracle(&snapshot, I3::new(0, 0, 0));
        let got = full_rects(&surface, SurfaceFamily::PosY, 1);

        // Oracle：PlaneGrid + CanonicalGreedy。
        let mk5 = MergeKey {
            material: 5,
            render_class: RenderClass::Opaque,
            family_variant: 0,
            uv_mode: 0,
            uv_flags: 0,
            geometry_flags: 0,
            sample_flags: 0,
        };
        let mk6 = MergeKey {
            material: 6,
            render_class: RenderClass::Opaque,
            family_variant: 0,
            uv_mode: 0,
            uv_flags: 0,
            geometry_flags: 0,
            sample_flags: 0,
        };
        let key_table = KeyTable::canonicalize([mk5, mk6]);
        assert_eq!(
            surface.key_table.keys, key_table.keys,
            "oracle 键表必须与神谕键表一致"
        );
        let id5 = key_table.id(mk5).expect("材质 5 键");
        let id6 = key_table.id(mk6).expect("材质 6 键");
        let mut grid = PlaneGrid::<DefaultRegionProfile>::new(SurfaceFamily::PosY, 1);
        for column in 0..128u16 {
            for row in 0..32u16 {
                grid.set_cell(row, column, id5).expect("单元格写入");
            }
        }
        for column in 128..256u16 {
            for row in 0..32u16 {
                grid.set_cell(row, column, id6).expect("单元格写入");
            }
        }
        let expected = merge_plane::<DefaultRegionProfile>(&grid, MergeMode::CanonicalGreedy);

        assert_eq!(got.len(), expected.len(), "矩形数不一致");
        for (a, b) in got.iter().zip(&expected) {
            assert_eq!(
                (a.family, a.layer, a.row, a.start, a.width, a.height, a.key),
                (b.family, b.layer, b.row, b.start, b.width, b.height, b.key),
                "矩形与神谕不一致"
            );
        }
    }

    /// 负 merge 区域：oracle 正确构建（`for_each_block` 的算术右移 floor），
    /// 输出 `region` 键等于负区域键；IR 坐标为区域局部（层 ∈
    /// [0, REGION_VOXELS]），负区域不产生负层——只有区域键为负。
    #[test]
    fn negative_region_plane_expands_correctly() {
        let mut model = VoxelModel::empty();
        {
            let mut e = model.begin_edit();
            // 负区域 (-1,-1,-1) 内一个实心区块：世界体素 [-256, -225]³。
            e.fill(
                I3::new(-256, -256, -256),
                I3::new(-225, -225, -225),
                sym(1, 5),
            )
            .unwrap();
            e.publish();
        }
        let snapshot = model.snapshot();
        let region = I3::new(-1, -1, -1);
        let surface = build_region_surface(
            &snapshot,
            MergeProfile::Profile256,
            region,
            MergeMode::CanonicalGreedy,
        )
        .expect("负区域表面构建");
        assert_eq!(
            surface.region,
            RegionKey::encode(region),
            "输出区域键必须等于负区域键"
        );
        assert!(!surface.faces.is_empty(), "负区域必须产出面片");
        assert!(
            surface
                .faces
                .iter()
                .all(|f| f.region == RegionKey::encode(region)),
            "面片区域必须全部等于负区域键"
        );
        for face in &surface.faces {
            if let CpuFaceGeometry::FullRect(rec) = &face.geometry {
                assert!(
                    rec.layer >= 0 && rec.layer <= 256,
                    "负区域不得产生负层或越界层：layer {}",
                    rec.layer
                );
            }
        }
    }

    /// 空 merge 区域：oracle 合法返回空面片 + 空键表（同 v1「空 source
    /// 列表合法」语义）。
    #[test]
    fn empty_region_returns_empty_surface() {
        let model = VoxelModel::empty();
        let snapshot = model.snapshot();
        let surface = oracle(&snapshot, I3::new(0, 0, 0));
        assert_eq!(surface.region, RegionKey::encode(I3::new(0, 0, 0)));
        assert!(surface.faces.is_empty(), "空区域不得产生面片");
        assert!(surface.templates.is_empty(), "空区域不得产生模板");
        assert!(surface.key_table.keys.is_empty(), "空区域键表必须为空");
    }

    /// 非 CanonicalGreedy 合并模式明确拒绝（rect 链路恒定 CanonicalGreedy）。
    #[test]
    fn unsupported_merge_mode_is_rejected() {
        let model = VoxelModel::empty();
        let snapshot = model.snapshot();
        match build_region_surface(
            &snapshot,
            MergeProfile::Profile256,
            I3::new(0, 0, 0),
            MergeMode::RunMerge,
        ) {
            Err(OracleError::UnsupportedMergeMode(MergeMode::RunMerge)) => {}
            other => panic!("期望 UnsupportedMergeMode(RunMerge)，实际 {other:?}"),
        }
    }
}
