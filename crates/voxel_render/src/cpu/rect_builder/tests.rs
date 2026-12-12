//! `rect_builder` 单元测试（T2 原始契约）。
//!
//! 覆盖：整面墙合并（Profile8/Profile32）、merge 区域硬边界、与
//! `PlaneGrid + merge_plane(CanonicalGreedy)` 神谕逐矩形一致、模板候选分流
//! （斜坡模板 / 同区块互补升整格 / 跨区块互补不升）、空平面跳过、同快照
//! 两次构建逐字节一致。

use super::*;

use crate::cpu::journal::ALL_SURFACE_FAMILIES;
use voxel::surface_ir::merge::{MergeMode, PlaneGrid, merge_plane};
use voxel::{Profile1, Profile2, Profile4, Profile8, RegionProfile, VoxelModel};

/// 构建令牌（目标版本 = 快照版本）。
fn token(snapshot: &Arc<ModelVersion>, source_id: u64) -> BuildToken {
    BuildToken {
        source_id,
        target_revision: snapshot.version(),
        dependency_revision: 0,
        build_epoch: 0,
    }
}

/// 整块 AABB（与 rect_cache 的逃逸阀同构）。
fn whole_block_aabb() -> Aabb {
    Aabb {
        min: I3::ZERO,
        max: I3::splat(voxel::BLOCK_SIZE as i32 - 1),
    }
}

/// 整块重建任务：受影响平面 = 全部 14 族 × 整块层投影。
fn full_block_task(
    snapshot: &Arc<ModelVersion>,
    profile: MergeProfile,
    block: I3,
    source_id: u64,
) -> RectBuildTask {
    let mut affected = Vec::new();
    for family in ALL_SURFACE_FAMILIES {
        for layer in block_plane_layers(block, family) {
            affected.push(PlaneKey { family, layer });
        }
    }
    RectBuildTask {
        snapshot: Arc::clone(snapshot),
        token: token(snapshot, source_id),
        profile,
        block,
        local_aabb: whole_block_aabb(),
        affected_planes: affected,
        covered: SmallVec::new(),
    }
}

/// 在批次中查找指定平面。
fn find_plane(batch: &RectBuildBatch, family: SurfaceFamily, layer: i16) -> &RectPlaneOutput {
    batch
        .planes
        .iter()
        .find(|p| p.plane.family == family && p.plane.layer == layer)
        .expect("平面应存在")
}

/// 8×8 区块（0..8 × 0..8 × z=0）单材质（材质 5）整面墙。
///
/// Profile256（256³ merge 区域 = 整面墙）→ 单矩形 256×256；
/// Profile32（每 32³ 区块一个 merge 区域）→ 每区块 32×32，共 64 个。
#[test]
fn wall_across_blocks_is_one_rect() {
    let mut model = VoxelModel::empty();
    {
        let mut e = model.begin_edit();
        for by in 0..8i32 {
            for bx in 0..8i32 {
                e.set_block_uniform(I3::new(bx, by, 0), Symbol::new(1, 5))
                    .unwrap();
            }
        }
        e.publish();
    }
    let snapshot = model.snapshot();

    // Profile256：-Z 面（层 0）合并为单个 256×256 矩形。
    let batch = build_rects(full_block_task(
        &snapshot,
        MergeProfile::Profile256,
        I3::ZERO,
        1,
    ))
    .expect("Profile256 墙构建");
    let wall = find_plane(&batch, SurfaceFamily::NegZ, 0);
    assert_eq!(wall.rects.len(), 1, "Profile8 整面墙应合并为单个矩形");
    let r = &wall.rects[0];
    assert_eq!(
        (r.row, r.start, r.width, r.height),
        (0, 0, 256, 256),
        "矩形应为 256×256 整面"
    );

    // Profile32：每区块一个 32×32 矩形，共 64 个（merge 区域硬分割）。
    let mut count = 0;
    for by in 0..8i32 {
        for bx in 0..8i32 {
            let batch = build_rects(full_block_task(
                &snapshot,
                MergeProfile::Profile32,
                I3::new(bx, by, 0),
                1,
            ))
            .expect("Profile32 墙构建");
            for p in &batch.planes {
                if p.plane.family == SurfaceFamily::NegZ && p.plane.layer == 0 {
                    assert_eq!(p.rects.len(), 1, "Profile32 单区块墙应为单矩形");
                    let r = &p.rects[0];
                    assert_eq!(
                        (r.row, r.start, r.width, r.height),
                        (0, 0, 32, 32),
                        "矩形应为 32×32"
                    );
                    count += 1;
                }
            }
        }
    }
    assert_eq!(count, 64, "8×8 区块墙在 Profile32 下应产生 64 个矩形");
}

/// 相邻 merge 区域（Profile32）同材质平面不跨并：同材质墙在 Profile256 内跨
/// 区块合并为 64×32，在 Profile32 下硬分割为两个 32×32。
#[test]
fn merge_region_boundary_is_hard() {
    let mut model = VoxelModel::empty();
    {
        let mut e = model.begin_edit();
        e.set_block_uniform(I3::new(0, 0, 0), Symbol::new(1, 5))
            .unwrap();
        e.set_block_uniform(I3::new(1, 0, 0), Symbol::new(1, 5))
            .unwrap();
        e.publish();
    }
    let snapshot = model.snapshot();

    // Profile256：同 merge 区域内两块墙跨区块合并为一个 64×32 矩形。
    let batch = build_rects(full_block_task(
        &snapshot,
        MergeProfile::Profile256,
        I3::ZERO,
        1,
    ))
    .expect("Profile256 墙构建");
    let wall = find_plane(&batch, SurfaceFamily::NegZ, 0);
    assert_eq!(wall.rects.len(), 1, "同 merge 区域应合并为单矩形");
    let r = &wall.rects[0];
    assert_eq!((r.width, r.height), (64, 32), "矩形应为 64×32");

    // Profile32：两区块分属不同 merge 区域，各 32×32，不跨并。
    let mut regions = Vec::new();
    for bx in 0..2i32 {
        let batch = build_rects(full_block_task(
            &snapshot,
            MergeProfile::Profile32,
            I3::new(bx, 0, 0),
            1,
        ))
        .expect("Profile32 墙构建");
        let wall = find_plane(&batch, SurfaceFamily::NegZ, 0);
        assert_eq!(wall.rects.len(), 1);
        let r = &wall.rects[0];
        assert_eq!((r.width, r.height), (32, 32));
        regions.push(wall.plane.merge_region);
    }
    assert_eq!(regions.len(), 2, "两块墙不得跨 merge 区域合并");
    assert_ne!(regions[0], regions[1], "两矩形必须属于不同 merge 区域");
}

/// 多材质平面（棋盘/条纹/大块混合）与 `PlaneGrid<P>` +
/// `merge_plane(CanonicalGreedy)` 神谕逐矩形一致（集合、顺序、宽高、key）；
/// 四档 profile（Profile256/128/64/32）全参数化。
#[test]
fn rects_match_canonical_greedy_oracle() {
    let mk5 = merge_key(Symbol::new(1, 5));
    let mk6 = merge_key(Symbol::new(1, 6));
    let key_table = KeyTable::canonicalize([mk5, mk6]);
    let id5 = key_table.id(mk5).expect("材质 5 键");
    let id6 = key_table.id(mk6).expect("材质 6 键");

    for profile in [
        MergeProfile::Profile256,
        MergeProfile::Profile128,
        MergeProfile::Profile64,
        MergeProfile::Profile32,
    ] {
        let mut model = VoxelModel::empty();
        build_plane_scene(&mut model, profile);
        let snapshot = model.snapshot();
        // 每档 profile 平面尺寸（32/64/128/256）不同，模型场景坐标域按
        // `blocks_axis` 适配；与 voxel 侧独立合并实现（`PlaneGrid` +
        // `merge_plane(CanonicalGreedy)`，与 rect_builder 的二维贪婪不共享
        // 代码）逐矩形对照。
        match profile {
            MergeProfile::Profile256 => {
                assert_plane_oracle_match::<Profile8>(&snapshot, profile, id5, id6)
            }
            MergeProfile::Profile128 => {
                assert_plane_oracle_match::<Profile4>(&snapshot, profile, id5, id6)
            }
            MergeProfile::Profile64 => {
                assert_plane_oracle_match::<Profile2>(&snapshot, profile, id5, id6)
            }
            MergeProfile::Profile32 => {
                assert_plane_oracle_match::<Profile1>(&snapshot, profile, id5, id6)
            }
        }
    }
}

/// 跨 profile 平面材质模式（按体素坐标；区块粒度）：
///
/// - `blocks_axis >= 2`：左半（bx < n/2）水平条纹（每 bz 行交替 5/6），
///   右半（bx >= n/2）棋盘格（(bx+bz) 奇偶）——与 Profile256 原
///   `pattern_material` 在 n=8 时逐块一致，小 profile 同规则缩放；
/// - `blocks_axis == 1`（Profile32 单区块）：退化为 16 体素 2×2 棋盘
///   （`(x<16)==(z<16)` → 材质 5，否则 6），保证单区块也能构造多材质平面。
fn voxel_pattern(profile: MergeProfile, x: i32, z: i32) -> u8 {
    let blocks_axis = profile.blocks_axis() as i32;
    let bx = x / BLOCK_SIZE as i32;
    let bz = z / BLOCK_SIZE as i32;
    if blocks_axis == 1 {
        if (x < 16) == (z < 16) { 5 } else { 6 }
    } else if bx * 2 < blocks_axis {
        if bz % 2 == 0 { 5 } else { 6 }
    } else if (bx + bz) % 2 == 0 {
        5
    } else {
        6
    }
}

/// 构造多材质平面场景：`y=0` 块行（by=0）xz 平面全部 `blocks_axis²` 区块
/// 实体化，材质按 `voxel_pattern`。块粒度 profile 用 `set_block_uniform`
/// （每区块同材质）；Profile32 单区块用 4 次象限 fill（16 体素 2×2 棋盘）。
fn build_plane_scene(model: &mut VoxelModel, profile: MergeProfile) {
    let blocks_axis = profile.blocks_axis() as i32;
    let mut e = model.begin_edit();
    if blocks_axis == 1 {
        e.fill(I3::new(0, 0, 0), I3::new(15, 31, 15), Symbol::new(1, 5))
            .unwrap();
        e.fill(I3::new(16, 0, 0), I3::new(31, 31, 15), Symbol::new(1, 6))
            .unwrap();
        e.fill(I3::new(0, 0, 16), I3::new(15, 31, 31), Symbol::new(1, 6))
            .unwrap();
        e.fill(I3::new(16, 0, 16), I3::new(31, 31, 31), Symbol::new(1, 5))
            .unwrap();
    } else {
        for bz in 0..blocks_axis {
            for bx in 0..blocks_axis {
                let material =
                    voxel_pattern(profile, bx * BLOCK_SIZE as i32, bz * BLOCK_SIZE as i32);
                e.set_block_uniform(I3::new(bx, 0, bz), Symbol::new(1, material))
                    .unwrap();
            }
        }
    }
    e.publish();
}

/// 把 `voxel_pattern` 逐格写入 `PlaneGrid<P>`（row = z、column = x，与
/// rect_builder 平面坐标系一致）。
fn fill_oracle_grid<P: RegionProfile>(
    grid: &mut PlaneGrid<P>,
    profile: MergeProfile,
    id5: MergeKeyId,
    id6: MergeKeyId,
) {
    let n = P::VOXELS_AXIS as i32;
    for z in 0..n {
        for x in 0..n {
            let id = if voxel_pattern(profile, x, z) == 5 {
                id5
            } else {
                id6
            };
            grid.set_cell(z as u16, x as u16, id).expect("单元格写入");
        }
    }
}

/// 单档 profile：rect_builder 的 PosY 顶层（层 32）平面与 `PlaneGrid<P>` +
/// `merge_plane(CanonicalGreedy)` 神谕逐矩形一致；批次键表与神谕键表
/// （同为 [mk5, mk6]）一致。
fn assert_plane_oracle_match<P: RegionProfile>(
    snapshot: &Arc<ModelVersion>,
    profile: MergeProfile,
    id5: MergeKeyId,
    id6: MergeKeyId,
) {
    // rect_builder：PosY 顶层（层 32）。
    let mut task = full_block_task(snapshot, profile, I3::ZERO, 1);
    task.affected_planes = vec![PlaneKey {
        family: SurfaceFamily::PosY,
        layer: 32,
    }];
    let batch = build_rects(task).expect("平面构建");
    // 批次键表与 oracle 键表必须一致（同为 [mk5, mk6]）。
    assert_eq!(
        batch.key_table.keys,
        [merge_key(Symbol::new(1, 5)), merge_key(Symbol::new(1, 6))],
        "profile {profile:?}：批次键表与 oracle 键表必须一致（同为 [mk5, mk6]）"
    );
    let plane = find_plane(&batch, SurfaceFamily::PosY, 32);
    let got = &plane.rects;

    // Oracle：PlaneGrid + CanonicalGreedy。
    let mut grid = PlaneGrid::<P>::new(SurfaceFamily::PosY, 32);
    fill_oracle_grid::<P>(&mut grid, profile, id5, id6);
    let expected = merge_plane::<P>(&grid, MergeMode::CanonicalGreedy);

    assert_eq!(
        got.len(),
        expected.len(),
        "profile {profile:?}：矩形数不一致"
    );
    for (a, b) in got.iter().zip(&expected) {
        assert_eq!(
            (a.family, a.layer, a.row, a.start, a.width, a.height, a.key),
            (b.family, b.layer, b.row, b.start, b.width, b.height, b.key),
            "profile {profile:?}：矩形与神谕不一致"
        );
    }
}

/// 模板候选分流：斜坡 shape 2..=9 写 [`TemplateInstance`]；互补半格同区块
/// 升整格（+axis 侧发射完整格面、模板不带轴半格位）；跨区块互补不升
/// （模板保留轴半格位）。
#[test]
fn ramps_emit_templates_and_complementary_upgrades() {
    // 4a：每个斜坡形状（2..=9）都应产生模板实例（非轴面 + 轴半格位）。
    let mut model = VoxelModel::empty();
    {
        let mut e = model.begin_edit();
        for shape in 2..=9u8 {
            e.set(I3::new(i32::from(shape) + 4, 10, 10), Symbol::new(shape, 7))
                .unwrap();
        }
        e.publish();
    }
    let snapshot = model.snapshot();
    let batch = build_rects(full_block_task(
        &snapshot,
        MergeProfile::Profile256,
        I3::ZERO,
        1,
    ))
    .expect("斜坡构建");
    let mut shapes = BTreeSet::new();
    for p in &batch.planes {
        for t in &p.templates {
            if (2..=9).contains(&t.shape) && t.visible_face_mask != 0 {
                shapes.insert(t.shape);
            }
        }
    }
    assert_eq!(shapes.len(), 8, "8 个斜坡形状都应产生模板实例");

    // 4b：同区块互补（RampUpXPos + RampDownXNeg，材质一致）→ 升整格。
    // 接触面为 +Y 面（轴位 = FACE_POS_Y = 1<<3）。方案 B：斜面簇归属其
    // 水平法线主轴平面（RampUpXPos → PosX，RampDownXNeg → NegX），不在
    // PosY 平面发射——升整格后 PosY 平面完全由 rect 承载，无残留模板。
    let mut model = VoxelModel::empty();
    {
        let mut e = model.begin_edit();
        e.set(I3::new(10, 10, 10), Symbol::new(2, 7)).unwrap(); // RampUpXPos
        e.set(I3::new(10, 11, 10), Symbol::new(7, 7)).unwrap(); // RampDownXNeg
        e.publish();
    }
    let snapshot = model.snapshot();
    let mut task = full_block_task(&snapshot, MergeProfile::Profile256, I3::ZERO, 1);
    task.affected_planes = vec![
        PlaneKey {
            family: SurfaceFamily::PosY,
            layer: 11,
        },
        PlaneKey {
            family: SurfaceFamily::PosX,
            layer: 11,
        },
    ];
    let batch = build_rects(task).expect("升整格构建");
    // 互补升整格不变式（PosY@11）：升整格面完全由 rect 承载。
    let plane_y = find_plane(&batch, SurfaceFamily::PosY, 11);
    let up = plane_y
        .rects
        .iter()
        .find(|r| r.row == 10 && r.start == 10)
        .expect("同区块互补应升整格为完整格面矩形");
    assert_eq!((up.width, up.height), (1, 1), "升整格矩形应为 1×1");
    assert!(
        !plane_y.templates.iter().any(|t| t.position == [10, 10, 10]),
        "升整格后 PosY 平面不应残留 RampUpXPos 模板（斜面簇归属水平法线主轴平面）"
    );
    // 斜面归属（PosX@11）：RampUpXPos 斜面簇在此平面发射。
    let plane_x = find_plane(&batch, SurfaceFamily::PosX, 11);
    let up_tpl = plane_x
        .templates
        .iter()
        .find(|t| t.position == [10, 10, 10])
        .expect("RampUpXPos 斜面簇应归属 PosX 平面");
    assert_ne!(
        up_tpl.visible_face_mask & (1u16 << 6),
        0,
        "RampUpXPos 非轴面簇位（1<<6）应在 PosX 平面模板中置位"
    );
    assert_eq!(
        up_tpl.visible_face_mask & (1u16 << 3),
        0,
        "升整格后轴面半格位不应出现在模板"
    );

    // 4c：跨区块互补（RampUpXPos@y=31 + RampDownXNeg@y=32）→ 不升整格。
    let mut model = VoxelModel::empty();
    {
        let mut e = model.begin_edit();
        e.set(I3::new(10, 31, 10), Symbol::new(2, 7)).unwrap();
        e.set(I3::new(10, 32, 10), Symbol::new(7, 7)).unwrap();
        e.publish();
    }
    let snapshot = model.snapshot();
    let mut task = full_block_task(&snapshot, MergeProfile::Profile256, I3::ZERO, 1);
    task.affected_planes = vec![PlaneKey {
        family: SurfaceFamily::PosY,
        layer: 32,
    }];
    let batch = build_rects(task).expect("跨区块互补构建");
    let plane = &batch.planes[0];
    assert!(
        !plane.rects.iter().any(|r| r.row == 10 && r.start == 10),
        "跨区块互补不得升整格"
    );
    let tpl = plane
        .templates
        .iter()
        .find(|t| t.position == [10, 31, 10])
        .expect("跨区块斜坡模板");
    assert_ne!(
        tpl.visible_face_mask & (1u16 << 3),
        0,
        "跨区块互补应保留轴面半格位"
    );
}

/// 空平面跳过：全空气区块不产生任何矩形或模板。
#[test]
fn empty_plane_skipped() {
    let model = VoxelModel::empty();
    let snapshot = model.snapshot();
    let batch = build_rects(full_block_task(
        &snapshot,
        MergeProfile::Profile256,
        I3::ZERO,
        1,
    ))
    .expect("空气模型构建");
    assert!(!batch.planes.is_empty(), "受影响平面仍应逐一产出（空产出）");
    for p in &batch.planes {
        assert!(p.rects.is_empty(), "空气平面不应产生矩形");
        assert!(p.templates.is_empty(), "空气平面不应产生模板");
    }
    assert!(batch.key_table.is_empty(), "空气模型不应有合并键");
}

/// 同一快照两次构建逐字节一致（输出顺序与键表确定）。
#[test]
fn same_snapshot_has_byte_identical_rects() {
    let mut model = VoxelModel::empty();
    {
        let mut e = model.begin_edit();
        // 混合内容：方块体 + 斜坡 + 内凹角（多材质，含模板与多键）。
        e.fill(I3::new(0, 0, 0), I3::new(63, 15, 15), Symbol::new(1, 5))
            .unwrap();
        e.set(I3::new(10, 16, 10), Symbol::new(2, 6)).unwrap();
        e.set(I3::new(30, 30, 30), Symbol::new(18, 7)).unwrap();
        e.publish();
    }
    let snapshot = model.snapshot();
    let task = full_block_task(&snapshot, MergeProfile::Profile256, I3::ZERO, 1);
    let a = build_rects(task.clone()).expect("第一次构建");
    let b = build_rects(task).expect("第二次构建");
    assert_batches_eq(&a, &b);
}

/// 两次构建的批次逐字段一致（`RectPlaneOutput` 未派生 `PartialEq`，逐字段比较）。
fn assert_batches_eq(a: &RectBuildBatch, b: &RectBuildBatch) {
    assert_eq!(a.token, b.token, "两次构建的令牌必须一致");
    assert_eq!(a.profile, b.profile, "两次构建的 profile 必须一致");
    assert_eq!(a.key_table, b.key_table, "两次构建的键表必须一致");
    assert_eq!(a.planes.len(), b.planes.len(), "平面数必须一致");
    for (pa, pb) in a.planes.iter().zip(&b.planes) {
        assert_eq!(pa.plane, pb.plane, "平面键不一致");
        assert_eq!(pa.rects, pb.rects, "矩形序列不一致");
        assert_eq!(pa.templates, pb.templates, "模板序列不一致");
    }
}
