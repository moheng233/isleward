//! RenderDirtyJournal：把 [`voxel::ChangeJournal`] 变成渲染任务。
//!
//! 分层纪律（PLAN §6.1 铁律）：`voxel::ModelVersion` 只发布「体素粒度变更」
//! （[`voxel::BlockChange`]）；本模块派生「面粒度变更」——14 族平面
//! （[`PlaneKey`]）、光晕依赖与提交组。
//!
//! ## 推导规则（PLAN §6.2）
//!
//! 1. 编辑 AABB 先按正交方向扩张一格（覆盖邻居光晕读取）。
//! 2. 投影到 14 个族的层和扫描行；Phase 2 的条带构建器只消费 6 个轴向族，
//!    后 8 个斜面族保持在脏日志中并由模板池/后续 Phase 3 oracle 消费。
//! 3. 中心区块负责生成自身面；六个正交邻居只提供边界光晕遮挡数据。
//! 4. 同一个区域、族、层的多个变化合并为一个 plane task（Phase 3 消费）。
//! 5. 当只能取得脏区块（历史合并 / 淘汰回退）时，标记该区块可能贡献的
//!    全部族平面，不推断更小范围。
//! 6. 相邻区域依赖同一光晕快照时，归入同一个 [`CommitGroup`]（Phase 2 使用
//!    覆盖整个 journal 的保守组；Phase 6 再按连通性细化）。

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use voxel::model::{Aabb, I3, I3Ops, RegionKey};
use voxel::surface_ir::family::{SurfaceFamily, SurfaceFamilyInfo, SURFACE_FAMILY_COUNT};
use voxel::{BlockChange, DefaultRegionProfile, ModelVersion, RegionProfile, VoxelModel};

/// 当前区域 profile 的每轴体素数（层合法上界；IR 坐标为区域局部）。
pub const REGION_VOXELS: i32 = <DefaultRegionProfile as RegionProfile>::VOXELS_AXIS as i32;

/// 构建令牌：CPU job / GPU task / 提交结果的共同身份（PLAN §6.3）。
///
/// 提交前必须逐字段比对；任何一项不匹配都丢弃结果，不得部分提交。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BuildToken {
    /// 模型仓库实例标识（跨设备 epoch 递增）。
    pub source_id: u64,
    /// 目标版本号（本次构建的快照版本）。
    pub target_revision: u64,
    /// 依赖版本号（上次已构建版本；光晕来源的基准）。
    pub dependency_revision: u64,
    /// 构建纪元（连续编辑合并时递增；Phase 2 固定为 0）。
    pub build_epoch: u64,
}

/// 平面键：族 + 层（层为族相关有符号编码，PLAN §5.2）。
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct PlaneKey {
    /// 表面族（14 个族；条带阶段只消费轴向族，斜面族由模板池承载）。
    pub family: SurfaceFamily,
    /// 面层（轴向面：法线轴层，正方向面 = 体素层 + 1）。
    pub layer: i16,
}

/// 区块依赖：中心区块生成面时需要的光晕来源（正交邻居区块）。
///
/// `revision` = 目标快照版本（渲染侧总是读 target 快照的邻居边界一格，
/// 不持有邻居的独立版本）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BlockDependency {
    /// 邻居区块坐标。
    pub block: I3,
    /// 目标快照版本。
    pub revision: u64,
}

/// 提交组 ID（区域级原子切换的最小单位，Phase 6 消费）。
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct CommitGroupId(pub u32);

/// 提交组：同一组内区域原子切换（PLAN §11.2）。
#[derive(Clone, Debug)]
pub struct CommitGroup {
    /// 组 ID。
    pub id: CommitGroupId,
    /// 组内区域。
    pub regions: Vec<RegionKey>,
    /// 目标版本。
    pub target_revision: u64,
}

/// 渲染变更：中心区块 + 精确投影范围 + 受影响平面 + 光晕依赖。
///
/// `local_aabb` 是**扩张后**的块内局部 AABB（含边界，clamp 到 `[0, 31]`）；
/// 条带任务直接用它投影扫描行，无需再次扩张。
#[derive(Clone, Debug)]
pub struct RenderChange {
    /// 中心区块（只生成自身面）。
    pub block: I3,
    /// 扩张后的块内局部 AABB（含边界，clamp 到区块内）。
    pub local_aabb: Aabb,
    /// 受影响平面（族 + **区域局部**面层，排序去重）。
    pub affected_planes: Vec<PlaneKey>,
    /// 光晕依赖（6 个正交邻居区块）。
    pub halo_dependencies: Vec<BlockDependency>,
    /// 提交组。
    pub commit_group: CommitGroupId,
}

/// 渲染脏日志：把版本增量变成区块任务（PLAN §6.2）。
#[derive(Clone, Debug)]
pub struct RenderDirtyJournal {
    /// 构建令牌。
    pub token: BuildToken,
    /// 是否必须从空的 CPU 条带缓存做全量重建。
    ///
    /// `true` 表示当前 journal 不能安全地只更新局部缓存行：首次构建、版本
    /// 倒退与历史淘汰都可能让缓存保留一个已在目标快照中删除、因而没有
    /// `BlockChange` 可指向的旧区块。消费者必须先清除现有条带/模板，再以
    /// 本日志中的目标快照块重建。
    pub full_rebuild: bool,
    /// 变更任务（按区块坐标字典序）。
    pub changes: Vec<RenderChange>,
    /// 受影响区域（排序去重）。
    pub affected_regions: Vec<RegionKey>,
    /// 提交组（Phase 2：整个 journal 一个保守组）。
    pub commit_groups: Vec<CommitGroup>,
}

impl RenderDirtyJournal {
    /// 空日志（目标版本与已构建版本相同，无变化）。
    pub fn empty(token: BuildToken) -> Self {
        Self {
            token,
            full_rebuild: false,
            changes: Vec::new(),
            affected_regions: Vec::new(),
            commit_groups: Vec::new(),
        }
    }

    /// 是否无变化。
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.changes.is_empty() && !self.full_rebuild
    }
}

/// 轴向 6 族（Phase 2 条带只发射轴向完整格面；斜面面走模板，区块级重建）。
pub const AXIAL_FAMILIES: [SurfaceFamily; 6] = [
    SurfaceFamily::NegX,
    SurfaceFamily::PosX,
    SurfaceFamily::NegY,
    SurfaceFamily::PosY,
    SurfaceFamily::NegZ,
    SurfaceFamily::PosZ,
];

/// 全部 14 个表面族（RenderDirtyJournal 的面粒度脏集合）。
///
/// 条带构建器 Phase 2 只消费 [`AXIAL_FAMILIES`]；后 8 个斜面族仍必须进入
/// 脏日志，使模板池与后续 Phase 3 区域 oracle 能获得完整的面级依赖范围。
pub const ALL_SURFACE_FAMILIES: [SurfaceFamily; SURFACE_FAMILY_COUNT] = [
    SurfaceFamily::NegX,
    SurfaceFamily::PosX,
    SurfaceFamily::NegY,
    SurfaceFamily::PosY,
    SurfaceFamily::NegZ,
    SurfaceFamily::PosZ,
    SurfaceFamily::SlopeUpXPos,
    SurfaceFamily::SlopeUpXNeg,
    SurfaceFamily::SlopeUpYPos,
    SurfaceFamily::SlopeUpYNeg,
    SurfaceFamily::SlopeDownXPos,
    SurfaceFamily::SlopeDownXNeg,
    SurfaceFamily::SlopeDownYPos,
    SurfaceFamily::SlopeDownYNeg,
];

/// 是否为 Phase 2 可编码为完整格条带的轴向族。
#[inline]
pub(crate) const fn is_axial_family(family: SurfaceFamily) -> bool {
    matches!(
        family,
        SurfaceFamily::NegX
            | SurfaceFamily::PosX
            | SurfaceFamily::NegY
            | SurfaceFamily::PosY
            | SurfaceFamily::NegZ
            | SurfaceFamily::PosZ
    )
}

/// 正方向面（面层 = 体素层 + 1，面落在体素上缘）。
#[inline]
fn is_pos_face(family: SurfaceFamily) -> bool {
    matches!(
        family,
        SurfaceFamily::PosX | SurfaceFamily::PosY | SurfaceFamily::PosZ
    )
}

/// 由体素级变更构建渲染脏日志（PLAN §6.2 推荐接口）。
///
/// - `previous == None` 或 `previous.version() > target.version()`（倒退）→
///   全量：所有非空区块整块标脏。
/// - `previous.version() + 1 == target.version()`（直接前驱）→ 使用
///   `target.journal()` 的精确 `local_aabb`。
/// - 间隔多个版本 → 用 [`VoxelModel::dirty_blocks_between`] 合并脏区块集合，
///   按整块逃逸阀回退（只有区块坐标，无精确 AABB）。
/// - 历史淘汰（`dirty_blocks_between` 返回 `None`）→ 全量。
pub fn build_render_dirty_journal(
    model: &VoxelModel,
    previous: Option<&ModelVersion>,
    target: Arc<ModelVersion>,
    source_id: u64,
) -> RenderDirtyJournal {
    let target_revision = target.version();
    let dependency_revision = previous.map_or(0, |p| p.version());
    let token = BuildToken {
        source_id,
        target_revision,
        dependency_revision,
        build_epoch: 0,
    };
    if previous.is_some_and(|p| p.version() == target_revision) {
        return RenderDirtyJournal::empty(token);
    }
    // 确定体素级变更集合（PLAN §6.2 规则 5：只能取得脏区块时整块回退）。
    // `full_rebuild` 还承担缓存删除语义：历史中丢失的已删除区块不会出现在
    // target 的非空块遍历中，因此不能只靠任务列表删除它们的旧缓存行。
    let (block_changes, full_rebuild): (Vec<BlockChange>, bool) = match previous {
        None => (full_changes(&target, target_revision), true),
        Some(prev) if prev.version() > target_revision => (full_changes(&target, target_revision), true),
        Some(prev) if prev.version() + 1 == target_revision => (target.journal().changes.clone(), false),
        Some(prev) => match model.dirty_blocks_between(prev.version(), &target) {
            Some(blocks) => (
                blocks
                    .map(|b| BlockChange {
                        block: b,
                        local_aabb: whole_block_aabb(),
                        block_revision: target_revision,
                        cleared: true,
                        whole_block: true,
                    })
                    .collect(),
                true,
            ),
            // 历史淘汰：最旧版本已逐出，无法精确对比 → 全量。
            None => (full_changes(&target, target_revision), true),
        },
    };
    // 逐变更投影：中心区块 + 最多六个正交邻居（PLAN §6.2 规则 1/2/3）。
    // 同区块多个编辑合并 local_aabb（并集）与 affected_planes（去重）。
    //
    // Phase 2 使用单个保守提交组覆盖本 journal 的全部投影区域：跨区域边界
    // 的中心/光晕任务一定同时提交。Phase 6 可以在不改变原子性语义的前提下，
    // 把不连通区域拆为更细的提交组。
    let mut by_block: BTreeMap<[i32; 3], RenderChange> = BTreeMap::new();
    for c in &block_changes {
        for rc in project_change(c, CommitGroupId(0)) {
            match by_block.entry(rc.block.to_array()) {
                std::collections::btree_map::Entry::Vacant(v) => {
                    v.insert(rc);
                }
                std::collections::btree_map::Entry::Occupied(mut o) => {
                    let entry = o.get_mut();
                    entry.local_aabb = entry.local_aabb.union(rc.local_aabb);
                    entry.affected_planes.extend(rc.affected_planes);
                }
            }
        }
    }
    let mut render_changes: Vec<RenderChange> = by_block.into_values().collect();
    for rc in &mut render_changes {
        rc.affected_planes.sort_unstable();
        rc.affected_planes.dedup();
    }
    render_changes.sort_by_key(|c| (c.block.x, c.block.y, c.block.z));
    let affected_regions: Vec<RegionKey> = render_changes
        .iter()
        .map(|c| c.block.region().to_array())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(|region| RegionKey::encode(I3::from_array(region)))
        .collect();
    let commit_groups = if affected_regions.is_empty() {
        Vec::new()
    } else {
        vec![CommitGroup {
            id: CommitGroupId(0),
            regions: affected_regions.clone(),
            target_revision,
        }]
    };
    RenderDirtyJournal {
        token,
        full_rebuild,
        changes: render_changes,
        affected_regions,
        commit_groups,
    }
}

/// 全量变更：所有非空区块整块标脏。
fn full_changes(target: &ModelVersion, revision: u64) -> Vec<BlockChange> {
    let mut out = Vec::new();
    target.for_each_block(|b, _| {
        out.push(BlockChange {
            block: b,
            local_aabb: whole_block_aabb(),
            block_revision: revision,
            cleared: true,
            whole_block: true,
        });
    });
    out
}

/// 整块逃逸阀的块内 AABB（整块 32³）。
#[inline]
fn whole_block_aabb() -> Aabb {
    Aabb {
        min: I3::ZERO,
        max: I3::splat(voxel::BLOCK_SIZE as i32 - 1),
    }
}

/// 单个区块的体素级变更 → 渲染变更列表（PLAN §6.2 规则 1/2/3）。
///
/// 编辑范围在中心区块内向六个正交方向扩张一格。若原 AABB 接触某个区块
/// 边界，则把该方向的**一格边界 slab**投影给该方向邻居。这里刻意不用
/// 三维扩张盒的笛卡尔切分：角点编辑只能影响中心与 6 个正交邻居，绝不能
/// 派生出棱/对角邻居任务。
fn project_change(change: &BlockChange, commit_group: CommitGroupId) -> Vec<RenderChange> {
    let block_max = I3::splat(voxel::BLOCK_SIZE as i32 - 1);
    let expanded = Aabb {
        min: (change.local_aabb.min - I3::splat(1)).max(I3::ZERO),
        max: (change.local_aabb.max + I3::splat(1)).min(block_max),
    };
    let mut out = vec![render_change_for(
        change.block,
        expanded,
        change.block_revision,
        commit_group,
    )];

    for &direction in &ORTHOGONAL_NEIGHBORS {
        let axis = if direction.x != 0 {
            0
        } else if direction.y != 0 {
            1
        } else {
            2
        };
        let crosses_boundary = if direction[axis] < 0 {
            change.local_aabb.min[axis] == 0
        } else {
            change.local_aabb.max[axis] == block_max[axis]
        };
        if !crosses_boundary {
            continue;
        }
        let mut neighbor_local = expanded;
        if direction[axis] < 0 {
            neighbor_local.min[axis] = block_max[axis];
            neighbor_local.max[axis] = block_max[axis];
        } else {
            neighbor_local.min[axis] = 0;
            neighbor_local.max[axis] = 0;
        }
        out.push(render_change_for(
            change.block + direction,
            neighbor_local,
            change.block_revision,
            commit_group,
        ));
    }
    out
}

/// 在指定区块的局部 AABB 上投影出轴向平面任务（IR 层编码为区域局部）。
fn render_change_for(
    block: I3,
    local_aabb: Aabb,
    revision: u64,
    commit_group: CommitGroupId,
) -> RenderChange {
    let block_base = block * voxel::BLOCK_SIZE as i32;
    let region_origin = block.region() * REGION_VOXELS;
    let mut planes = Vec::new();
    for family in ALL_SURFACE_FAMILIES {
        let m = family.mapping();
        let n = m.normal_axis as usize;
        let offset = i32::from(is_pos_face(family));
        let block_axis_origin = [block_base.x, block_base.y, block_base.z][n];
        let region_axis_origin = [region_origin.x, region_origin.y, region_origin.z][n];
        let lo = block_axis_origin + local_aabb.min[n] + offset - region_axis_origin;
        let hi = block_axis_origin + local_aabb.max[n] + offset - region_axis_origin;
        for layer in lo..=hi {
            let layer = layer as i16;
            if family.valid_layer(layer) {
                planes.push(PlaneKey { family, layer });
            }
        }
    }
    planes.sort_unstable();
    planes.dedup();
    let halo_dependencies = ORTHOGONAL_NEIGHBORS
        .iter()
        .map(|&direction| BlockDependency {
            block: block + direction,
            revision,
        })
        .collect();
    RenderChange {
        block,
        local_aabb,
        affected_planes: planes,
        halo_dependencies,
        commit_group,
    }
}

/// 六个正交方向的单位增量。
const ORTHOGONAL_NEIGHBORS: [I3; 6] = [
    I3::new(1, 0, 0),
    I3::new(-1, 0, 0),
    I3::new(0, 1, 0),
    I3::new(0, -1, 0),
    I3::new(0, 0, 1),
    I3::new(0, 0, -1),
];

/// 断言轴向族数量（面层投影循环依赖该常量）。
const _: () = assert!(
    AXIAL_FAMILIES.len() == 6
        && ALL_SURFACE_FAMILIES.len() == SURFACE_FAMILY_COUNT
        && SURFACE_FAMILY_COUNT == 14
);

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use voxel::{Symbol, VoxelModel};

    fn sym(shape: u8, material: u8) -> Symbol {
        Symbol::new(shape, material)
    }

    /// 单点编辑（直接前驱增量）：只影响自身区块，光晕 = 6 正交邻居。
    #[test]
    fn single_edit_marks_orthogonal_halo() {
        let mut model = VoxelModel::empty();
        let v0 = model.snapshot();
        {
            let mut e = model.begin_edit();
            e.set(I3::new(10, 10, 10), sym(1, 5)).unwrap();
            e.publish();
        }
        let v1 = model.snapshot();
        let journal = build_render_dirty_journal(&model, Some(&v0), Arc::clone(&v1), 42);
        assert_eq!(journal.token.source_id, 42);
        assert_eq!(journal.token.dependency_revision, v0.version());
        assert_eq!(journal.token.target_revision, v1.version());
        assert!(!journal.full_rebuild, "直接前驱应走精确增量");
        // 单点编辑 → 1 个变更。
        assert_eq!(journal.changes.len(), 1);
        let c = &journal.changes[0];
        assert_eq!(c.block, I3::ZERO);
        // 扩张一格 → [9,11]^3（clamp 到区块内）。
        assert_eq!(c.local_aabb.min, I3::splat(9));
        assert_eq!(c.local_aabb.max, I3::splat(11));
        // 光晕依赖 = 6 个正交邻居。
        assert_eq!(c.halo_dependencies.len(), 6);
        let mut nbs: Vec<(i32, i32, i32)> = c
            .halo_dependencies
            .iter()
            .map(|d| (d.block.x, d.block.y, d.block.z))
            .collect();
        nbs.sort_unstable();
        assert_eq!(
            nbs,
            vec![(-1, 0, 0), (0, -1, 0), (0, 0, -1), (0, 0, 1), (0, 1, 0), (1, 0, 0)]
        );
        // 光晕依赖版本 = 目标版本。
        for d in &c.halo_dependencies {
            assert_eq!(d.revision, v1.version());
        }
        // affected_planes 覆盖全部 14 族；轴向族每族 3 层（扩张后 9..11）。
        let families: BTreeSet<SurfaceFamily> = c.affected_planes.iter().map(|p| p.family).collect();
        assert_eq!(families.len(), SURFACE_FAMILY_COUNT);
        for f in AXIAL_FAMILIES {
            let layers: Vec<i16> = c
                .affected_planes
                .iter()
                .filter(|p| p.family == f)
                .map(|p| p.layer)
                .collect();
            assert_eq!(layers.len(), 3, "{f:?} 应有 3 层");
            // 正方向面层 = 体素层 + 1。
            let expect_lo = 9 + i32::from(matches!(f, SurfaceFamily::PosX | SurfaceFamily::PosY | SurfaceFamily::PosZ)) as i16;
            assert_eq!(layers[0], expect_lo);
            assert_eq!(layers[2], expect_lo + 2);
        }
        for f in ALL_SURFACE_FAMILIES.into_iter().filter(|f| !is_axial_family(*f)) {
            let layers: Vec<i16> = c
                .affected_planes
                .iter()
                .filter(|p| p.family == f)
                .map(|p| p.layer)
                .collect();
            assert!(!layers.is_empty(), "{f:?} 应有保守脏层");
            assert!(layers.iter().all(|&layer| f.valid_layer(layer)), "{f:?} 层越界");
        }
        // 提交组：1 个区域。
        assert_eq!(journal.affected_regions.len(), 1);
        assert_eq!(journal.commit_groups.len(), 1);
    }

    /// 编辑只影响自身与正交邻居的保守集合（渲染任务只重建中心区块）。
    #[test]
    fn single_edit_does_not_touch_other_blocks() {
        let mut model = VoxelModel::empty();
        {
            let mut e = model.begin_edit();
            // 两个相距较远的点（不同区块）。
            e.set(I3::new(10, 10, 10), sym(1, 5)).unwrap();
            e.set(I3::new(10, 10, 200), sym(1, 5)).unwrap();
            e.publish();
        }
        let v0 = model.snapshot();
        {
            let mut e = model.begin_edit();
            e.set(I3::new(10, 10, 10), sym(1, 6)).unwrap();
            e.publish();
        }
        let v1 = model.snapshot();
        let journal = build_render_dirty_journal(&model, Some(&v0), v1, 1);
        // 只重建 (0,0,0) 区块（第二点区块 (0,0,6) 不动）。
        assert_eq!(journal.changes.len(), 1);
        assert_eq!(journal.changes[0].block, I3::ZERO);
        // 第二点的区块 (0,0,6) 不在受影响集合。
        assert!(journal.changes.iter().all(|c| c.block != I3::new(0, 0, 6)));
    }

    /// 落在区块角点的单点编辑只能影响中心与三个相关的正交邻居，不能因为
    /// 三维 AABB 笛卡尔切分生成棱/对角邻居任务。
    #[test]
    fn corner_edit_marks_only_orthogonal_neighbor_blocks() {
        let mut model = VoxelModel::empty();
        let v0 = model.snapshot();
        {
            let mut e = model.begin_edit();
            e.set(I3::ZERO, sym(1, 5)).unwrap();
            e.publish();
        }
        let v1 = model.snapshot();
        let journal = build_render_dirty_journal(&model, Some(&v0), v1, 1);
        let mut blocks: Vec<(i32, i32, i32)> = journal
            .changes
            .iter()
            .map(|c| (c.block.x, c.block.y, c.block.z))
            .collect();
        blocks.sort_unstable();
        assert_eq!(
            blocks,
            vec![(-1, 0, 0), (0, -1, 0), (0, 0, -1), (0, 0, 0)],
            "角点编辑只能产生中心和对应的三个正交邻居"
        );
        assert!(
            journal.changes.iter().all(|c| {
                let d = c.block - I3::ZERO;
                d.x.abs() + d.y.abs() + d.z.abs() <= 1
            }),
            "不得出现棱/对角邻居任务"
        );
    }

    /// 区域边界上的编辑将中心与光晕邻居纳入同一个保守提交组，避免 Phase 6
    /// 引入 active generation 切换时产生跨区域短暂裂缝。
    #[test]
    fn boundary_edit_commit_group_covers_both_regions() {
        let mut model = VoxelModel::empty();
        let v0 = model.snapshot();
        {
            let mut e = model.begin_edit();
            // 区块 (7,0,0) 的 x=255，即区域 (0,0,0) 的正边界。
            e.set(I3::new(255, 10, 10), sym(1, 5)).unwrap();
            e.publish();
        }
        let v1 = model.snapshot();
        let journal = build_render_dirty_journal(&model, Some(&v0), v1, 1);
        assert!(journal.changes.iter().any(|c| c.block == I3::new(7, 0, 0)));
        assert!(journal.changes.iter().any(|c| c.block == I3::new(8, 0, 0)));
        let r0 = RegionKey::encode(I3::new(0, 0, 0));
        let r1 = RegionKey::encode(I3::new(1, 0, 0));
        assert!(journal.affected_regions.contains(&r0));
        assert!(journal.affected_regions.contains(&r1));
        assert_eq!(journal.commit_groups.len(), 1);
        let group = &journal.commit_groups[0];
        assert_eq!(group.id, CommitGroupId(0));
        assert!(group.regions.contains(&r0));
        assert!(group.regions.contains(&r1));
        for c in &journal.changes {
            assert_eq!(c.commit_group, group.id);
        }
    }

    /// 历史淘汰（环形缓冲逐出最旧脏集合）→ 全量回退。
    #[test]
    fn history_eviction_falls_back_to_full() {
        let mut model = VoxelModel::with_history_capacity(2);
        let v0 = model.snapshot();
        // 版本 1：块 (0,0,0)。
        {
            let mut e = model.begin_edit();
            e.fill(I3::ZERO, I3::splat(31), sym(1, 3)).unwrap();
            e.publish();
        }
        // 版本 2：块 (1,0,0)。
        {
            let mut e = model.begin_edit();
            e.fill(I3::new(32, 0, 0), I3::new(63, 31, 31), sym(1, 3)).unwrap();
            e.publish();
        }
        // 版本 3：块 (2,0,0)。历史 [(2,·),(3,·)]，版本 1 的脏集合被逐出。
        {
            let mut e = model.begin_edit();
            e.fill(I3::new(64, 0, 0), I3::new(95, 31, 31), sym(1, 3)).unwrap();
            e.publish();
        }
        let v3 = model.snapshot();
        // 从版本 0 对比版本 3：容量为 2 的日志仅保留 {v2, v3}，v1 已淘汰。
        assert!(model.dirty_blocks_between(v0.version(), &v3).is_none());
        let journal = build_render_dirty_journal(&model, Some(&v0), Arc::clone(&v3), 1);
        assert!(journal.full_rebuild, "历史淘汰必须强制全量缓存重建");
        // 全量回退：3 个非空区块全部出现（整块逃逸阀 → 扩张切分到邻居）。
        let mut blocks: Vec<(i32, i32, i32)> = journal
            .changes
            .iter()
            .map(|c| (c.block.x, c.block.y, c.block.z))
            .collect();
        blocks.sort_unstable();
        blocks.dedup();
        for b in [(0, 0, 0), (1, 0, 0), (2, 0, 0)] {
            assert!(blocks.contains(&b), "全量回退应包含非空区块 {b:?}");
        }
        // 至少一个变更覆盖整块（中心区块）。
        assert!(
            journal.changes.iter().any(|c| {
                c.block == I3::ZERO && c.local_aabb.min == I3::ZERO && c.local_aabb.max == I3::splat(31)
            }),
            "中心区块应为整块重建"
        );
    }

    /// 间隔多个版本（历史未淘汰）→ 用脏区块集合回退（整块逃逸阀）。
    #[test]
    fn multi_version_gap_falls_back_to_whole_block() {
        let mut model = VoxelModel::empty();
        {
            let mut e = model.begin_edit();
            e.fill(I3::ZERO, I3::splat(31), sym(1, 3)).unwrap();
            e.publish();
        }
        let v1 = model.snapshot();
        {
            let mut e = model.begin_edit();
            e.fill(I3::new(32, 0, 0), I3::new(63, 31, 31), sym(1, 3)).unwrap();
            e.publish();
        }
        {
            let mut e = model.begin_edit();
            e.set(I3::new(5, 5, 5), sym(1, 4)).unwrap();
            e.publish();
        }
        let v3 = model.snapshot();
        let journal = build_render_dirty_journal(&model, Some(&v1), v3, 1);
        // 从 v1 到 v3 的脏区块 = {0,0,0} ∪ {1,0,0}（版本 2/3 的脏块并集）。
        let mut blocks: Vec<(i32, i32, i32)> = journal
            .changes
            .iter()
            .map(|c| (c.block.x, c.block.y, c.block.z))
            .collect();
        blocks.sort_unstable();
        blocks.dedup();
        assert!(blocks.contains(&(0, 0, 0)), "脏区块 (0,0,0) 应出现");
        assert!(blocks.contains(&(1, 0, 0)), "脏区块 (1,0,0) 应出现");
        // 间隔多版本无精确 AABB → 整块逃逸阀（中心区块 local_aabb = 整块）。
        assert!(
            journal.changes.iter().any(|c| {
                c.block == I3::ZERO && c.local_aabb.min == I3::ZERO && c.local_aabb.max == I3::splat(31)
            }),
            "间隔多版本回退应为整块"
        );
    }

    /// 负坐标区块：投影层/行必须是非负区域局部（无符号截断禁止）。
    #[test]
    fn negative_coordinates_round_trip() {
        let mut model = VoxelModel::empty();
        // 负区域区块 (-1,-1,-1)：实体局部 [-256, -225]^3。
        {
            let mut e = model.begin_edit();
            e.fill(
                I3::new(-256, -256, -256),
                I3::new(-225, -225, -225),
                sym(1, 3),
            )
            .unwrap();
            e.publish();
        }
        let v1 = model.snapshot();
        let journal = build_render_dirty_journal(&model, None, Arc::clone(&v1), 1);
        // 全量：非空区块 (-8,-8,-8) 出现（-256 / 32 = -8；其区域才是
        // (-1,-1,-1)）。整块扩张会切分到邻居，changes 数可 > 1。
        assert!(
            journal
                .changes
                .iter()
                .any(|c| c.block == I3::new(-8, -8, -8)),
            "全量应包含非空区块 (-8,-8,-8)"
        );
        // 全部面层 ∈ [0, 256]（区域绝对，不出现负层）。
        for c in &journal.changes {
            for p in &c.affected_planes {
                assert!(p.layer >= 0, "负区域的面层不得为负：{p:?}");
                assert!(p.layer <= 256, "面层越界：{p:?}");
                assert!(p.family.valid_layer(p.layer), "面层越出族范围：{p:?}");
            }
        }
        // 区域键 round-trip。
        let region = RegionKey::encode(I3::new(-1, -1, -1).region());
        assert!(journal.affected_regions.contains(&region));
    }
}
