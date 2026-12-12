//! `rect_cache` 单元测试（T2 原始契约）。
//!
//! 覆盖：单点编辑的受影响平面集合（Profile8 + Profile32 层换算）、随机多
//! 版本编辑后增量 == 清空全量重建逐字节一致（Profile8/64/32）、BuildToken
//! 不匹配拒绝提交且缓存不变、`region_surface` 规范排序
//! （family → layer → row → start → key）。

use super::*;

use crate::cpu::journal::{build_render_dirty_journal, is_axial_family};
use voxel::surface_ir::codec::{MergeKeyId, RenderClass};
use voxel::surface_ir::family::SurfaceFamily;
use voxel::{Symbol, VoxelModel};

/// 确定性 LCG（与 voxel / strips 测试同款）。
struct Lcg(u32);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }
}

fn sym(shape: u8, material: u8) -> Symbol {
    Symbol::new(shape, material)
}

/// 从当前模型全量重建缓存（对照神谕）。
fn full_cache(model: &VoxelModel, profile: MergeProfile, source_id: u64) -> CpuRectCache {
    let snapshot = model.snapshot();
    let journal = build_render_dirty_journal(model, None, Arc::clone(&snapshot), source_id);
    let mut cache = CpuRectCache::new(profile);
    cache
        .rebuild_journal(&journal, &snapshot)
        .expect("全量重建");
    cache
}

/// 非空平面（有矩形或有模板）的键→几何内容映射（增量与全量的可比形式）。
///
/// 比较项为 `(键, 矩形, 模板)`——剥离 `CachedRectPlane::source_revision`
/// 簿记元数据：增量重建保留未受影响平面的旧版本号，全量重建统一为当前
/// 版本，二者不一致但几何内容（PLAN §Phase A 退出条件的「逐字节一致」
/// 契约）必须相同；`key_table` 与 `target_revision` 由调用方单独断言。
fn nonempty_planes(
    cache: &CpuRectCache,
) -> Vec<(RectPlaneKey, Vec<SurfaceRecord>, Vec<TemplateInstance>)> {
    cache
        .planes
        .iter()
        .filter(|(_, p)| !p.rects.is_empty() || !p.templates.is_empty())
        .map(|(k, p)| (*k, p.rects.clone(), p.templates.clone()))
        .collect()
}

/// 单点编辑 → journal 受影响平面集合正确：
/// - Profile256：6 个轴面 × halo 扩张 3 层 = 18 个平面，其中 6 个面层有矩形；
/// - Profile32：块 (1,0,0) 内编辑验证 journal 存储层 256³ 层 → merge 区域层换算。
#[test]
fn single_edit_marks_orthogonal_halo() {
    // Profile256：块 (0,0,0) 局部 (10,5,20) 单方块。
    // `v0` 必须在编辑前取得：`publish` 已把版本推到 1，编辑后取 `v0` 会与
    // `v1` 同版本 → `build_render_dirty_journal` 判定无差异 → journal 为空。
    let mut model = VoxelModel::empty();
    let v0 = model.snapshot(); // 版本 0（空）
    {
        let mut e = model.begin_edit();
        e.set(I3::new(10, 5, 20), sym(1, 5)).unwrap();
        e.publish();
    }
    let v1 = model.snapshot(); // 版本 1（编辑后）
    let journal = build_render_dirty_journal(&model, Some(&v0), Arc::clone(&v1), 1);
    assert_eq!(journal.changes.len(), 1, "单点编辑应投影出单个中心区块任务");
    let center = &journal.changes[0];
    assert_eq!(center.block, I3::new(0, 0, 0));
    // halo 扩张后的轴向受影响平面（每族 3 层）。
    let mut families = BTreeSet::new();
    for pk in &center.affected_planes {
        if is_axial_family(pk.family) {
            families.insert((pk.family, pk.layer));
        }
    }
    let mut expected = BTreeSet::new();
    for (family, lo, hi) in [
        (SurfaceFamily::NegX, 9i16, 11i16),
        (SurfaceFamily::PosX, 10, 12),
        (SurfaceFamily::NegY, 4, 6),
        (SurfaceFamily::PosY, 5, 7),
        (SurfaceFamily::NegZ, 19, 21),
        (SurfaceFamily::PosZ, 20, 22),
    ] {
        for layer in lo..=hi {
            expected.insert((family, layer));
        }
    }
    assert_eq!(families, expected, "受影响平面集合（含 halo 扩张）错误");

    // 重建后：恰好 6 个非空平面（每个可见面 1×1 矩形）。
    let mut cache = CpuRectCache::new(MergeProfile::Profile256);
    cache
        .rebuild_journal(&journal, &v1)
        .expect("Profile256 重建");
    let nonempty: BTreeSet<RectPlaneKey> = cache
        .planes
        .iter()
        .filter(|(_, p)| !p.rects.is_empty())
        .map(|(k, _)| *k)
        .collect();
    assert_eq!(nonempty.len(), 6, "单方块应恰好影响 6 个轴面平面");
    for (family, layer) in [
        (SurfaceFamily::NegX, 10),
        (SurfaceFamily::PosX, 11),
        (SurfaceFamily::NegY, 5),
        (SurfaceFamily::PosY, 6),
        (SurfaceFamily::NegZ, 20),
        (SurfaceFamily::PosZ, 21),
    ] {
        let k = RectPlaneKey {
            merge_region: [0, 0, 0],
            family,
            layer,
        };
        let plane = cache.planes.get(&k).expect("面平面应存在");
        assert_eq!(
            plane.rects.len(),
            1,
            "面 {family:?} 层 {layer} 应有 1 个矩形"
        );
        let r = &plane.rects[0];
        assert_eq!((r.width, r.height), (1, 1), "单方块面应为 1×1 矩形");
    }

    // Profile32：块 (1,0,0) 局部 (5,10,20)（世界 (37,10,20)）单方块。
    // journal 层为存储区域局部（256³ 域），rebuild 必须换算到 merge 区域层。
    let mut model = VoxelModel::empty();
    let v0 = model.snapshot(); // 版本 0（空）——编辑前取得
    {
        let mut e = model.begin_edit();
        e.set(I3::new(37, 10, 20), sym(1, 5)).unwrap();
        e.publish();
    }
    let v1 = model.snapshot();
    let journal = build_render_dirty_journal(&model, Some(&v0), Arc::clone(&v1), 1);
    let mut cache = CpuRectCache::new(MergeProfile::Profile32);
    cache
        .rebuild_journal(&journal, &v1)
        .expect("Profile32 重建");
    let nonempty: BTreeSet<RectPlaneKey> = cache
        .planes
        .iter()
        .filter(|(_, p)| !p.rects.is_empty())
        .map(|(k, _)| *k)
        .collect();
    assert_eq!(nonempty.len(), 6, "Profile32 单方块应恰好影响 6 个轴面平面");
    for (family, layer) in [
        (SurfaceFamily::NegX, 5),
        (SurfaceFamily::PosX, 6),
        (SurfaceFamily::NegY, 10),
        (SurfaceFamily::PosY, 11),
        (SurfaceFamily::NegZ, 20),
        (SurfaceFamily::PosZ, 21),
    ] {
        let k = RectPlaneKey {
            merge_region: [1, 0, 0],
            family,
            layer,
        };
        assert!(
            nonempty.contains(&k),
            "Profile32 层换算错误：{family:?} 层 {layer}"
        );
    }
}

/// 随机多版本编辑序列后，增量缓存与清空全量重建逐字节一致
/// （Profile256/64/32 三档；Phase A 退出条件核心）。
#[test]
fn incremental_rects_equal_full_rects() {
    for profile in [
        MergeProfile::Profile256,
        MergeProfile::Profile64,
        MergeProfile::Profile32,
    ] {
        let mut model = VoxelModel::empty();
        // 初始内容（版本 1）：随机散布方块/斜坡/角（含模板与多键）。
        {
            let mut e = model.begin_edit();
            let mut lcg = Lcg(0x1234_5678);
            for _ in 0..60 {
                let v = I3::new(
                    (lcg.next() % 128) as i32,
                    (lcg.next() % 64) as i32,
                    (lcg.next() % 64) as i32,
                );
                let shape = [1u8, 1, 1, 2, 10, 18][(lcg.next() % 6) as usize];
                e.set(v, sym(shape, 5 + (lcg.next() % 3) as u8)).unwrap();
            }
            e.publish();
        }
        let v1 = model.snapshot();
        let journal = build_render_dirty_journal(&model, None, Arc::clone(&v1), 1);
        let mut cache = CpuRectCache::new(profile);
        cache.rebuild_journal(&journal, &v1).expect("初始全量重建");
        assert_cache_eq_full(&cache, &model, profile);

        // 多轮随机编辑：增量 vs 全量（覆盖添加/删除/材质变化）。
        let mut prev = model.snapshot();
        let mut lcg = Lcg(0xDEAD_BEEF);
        for _round in 0..5 {
            {
                let mut e = model.begin_edit();
                for _ in 0..8 {
                    let v = I3::new(
                        (lcg.next() % 128) as i32,
                        (lcg.next() % 64) as i32,
                        (lcg.next() % 64) as i32,
                    );
                    e.set(v, sym(1, 5 + (lcg.next() % 3) as u8)).unwrap();
                }
                for _ in 0..4 {
                    let v = I3::new(
                        (lcg.next() % 128) as i32,
                        (lcg.next() % 64) as i32,
                        (lcg.next() % 64) as i32,
                    );
                    e.set(v, Symbol::AIR).unwrap();
                }
                e.publish();
            }
            let vn = model.snapshot();
            let journal = build_render_dirty_journal(&model, Some(&prev), Arc::clone(&vn), 1);
            cache.rebuild_journal(&journal, &vn).expect("增量重建");
            assert_cache_eq_full(&cache, &model, profile);
            prev = vn;
        }
    }
}

/// 增量缓存与当前模型的全量重建逐字节一致（非空平面集合 + 键表 + 版本）。
fn assert_cache_eq_full(cache: &CpuRectCache, model: &VoxelModel, profile: MergeProfile) {
    let full = full_cache(model, profile, 1);
    assert_eq!(
        nonempty_planes(cache),
        nonempty_planes(&full),
        "增量平面与全量平面不一致"
    );
    assert_eq!(cache.key_table, full.key_table, "增量键表与全量键表不一致");
    assert_eq!(
        cache.target_revision, full.target_revision,
        "目标版本不一致"
    );
}

/// BuildToken 不匹配拒绝提交且缓存不变（source_id / dependency / epoch 三类）。
#[test]
fn token_mismatch_rejects_commit_and_keeps_cache() {
    let mut model = VoxelModel::empty();
    {
        let mut e = model.begin_edit();
        e.set(I3::new(10, 10, 10), sym(1, 5)).unwrap();
        e.publish();
    }
    let v1 = model.snapshot();
    let journal = build_render_dirty_journal(&model, None, Arc::clone(&v1), 1);
    let mut cache = CpuRectCache::new(MergeProfile::Profile256);
    cache.rebuild_journal(&journal, &v1).expect("首次提交");

    // source_id 不匹配 → 拒绝（缓存不变）。
    let mut bad = journal.clone();
    bad.token.source_id = 2;
    let before = cache.clone();
    match cache.rebuild_journal(&bad, &v1) {
        Err(RectBuildError::TokenMismatch {
            journal,
            cache_source_id,
            ..
        }) => {
            assert_eq!(
                journal.source_id, 2,
                "拒绝的 journal 令牌应携带错误 source_id"
            );
            assert_eq!(cache_source_id, Some(1), "缓存记录的 source_id 应为 1");
        }
        other => panic!("应拒绝错误 source_id，得到 {other:?}"),
    }
    assert_eq!(cache.planes, before.planes, "拒绝提交后平面缓存不得变化");
    assert_eq!(cache.key_table, before.key_table, "拒绝提交后键表不得变化");
    assert_eq!(cache.target_revision, before.target_revision);

    // dependency_revision 不匹配 → 拒绝。
    let mut bad = journal.clone();
    bad.token.dependency_revision = v1.version() + 1;
    let before = cache.clone();
    assert!(matches!(
        cache.rebuild_journal(&bad, &v1),
        Err(RectBuildError::TokenMismatch { .. })
    ));
    assert_eq!(cache.planes, before.planes, "拒绝后缓存不得变化");

    // build_epoch 不匹配 → 拒绝。
    let mut bad = journal.clone();
    bad.token.build_epoch = 1;
    let before = cache.clone();
    assert!(matches!(
        cache.rebuild_journal(&bad, &v1),
        Err(RectBuildError::TokenMismatch { .. })
    ));
    assert_eq!(cache.planes, before.planes, "拒绝后缓存不得变化");

    // 正确 token（依赖版本 = 当前目标）仍可提交。
    let mut ok = journal.clone();
    ok.token.dependency_revision = v1.version();
    cache.rebuild_journal(&ok, &v1).expect("正确 token 提交");
}

/// `region_surface` 规范排序：family → layer → row → start → key；
/// 不同 merge 区域的平面被过滤；region / target_revision 字段正确。
#[test]
fn region_surface_canonical_order() {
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
    let mut cache = CpuRectCache::new(MergeProfile::Profile256);
    cache.key_table = KeyTable::canonicalize([mk5, mk6]);
    cache.target_revision = 7;
    let rec = |family: SurfaceFamily, layer: i16, row: u16, start: u16, key: u16| SurfaceRecord {
        family,
        layer,
        row,
        start,
        width: 1,
        height: 1,
        key: MergeKeyId(key),
    };
    let plane = |family: SurfaceFamily, layer: i16, rects: Vec<SurfaceRecord>| {
        (
            RectPlaneKey {
                merge_region: [0, 0, 0],
                family,
                layer,
            },
            CachedRectPlane {
                rects,
                templates: vec![],
                source_revision: 7,
            },
        )
    };
    // 故意乱序插入（BTreeMap 按键排序，面片还需 canonicalize 重排）。
    cache.planes.insert(
        RectPlaneKey {
            merge_region: [0, 0, 0],
            family: SurfaceFamily::PosY,
            layer: 10,
        },
        CachedRectPlane {
            // 同 (family, layer, row, start) 不同 key → key 升序。
            rects: vec![
                rec(SurfaceFamily::PosY, 10, 5, 3, 1),
                rec(SurfaceFamily::PosY, 10, 5, 3, 0),
            ],
            templates: vec![],
            source_revision: 7,
        },
    );
    cache.planes.insert(
        RectPlaneKey {
            merge_region: [0, 0, 0],
            family: SurfaceFamily::NegX,
            layer: 3,
        },
        CachedRectPlane {
            rects: vec![
                rec(SurfaceFamily::NegX, 3, 2, 4, 0),
                rec(SurfaceFamily::NegX, 3, 2, 1, 1),
            ],
            templates: vec![],
            source_revision: 7,
        },
    );
    let (k, v) = plane(
        SurfaceFamily::NegX,
        1,
        vec![rec(SurfaceFamily::NegX, 1, 0, 0, 1)],
    );
    cache.planes.insert(k, v);
    // 不同 merge 区域的平面不得出现在本区域的 surface 中。
    cache.planes.insert(
        RectPlaneKey {
            merge_region: [1, 0, 0],
            family: SurfaceFamily::NegX,
            layer: 1,
        },
        CachedRectPlane {
            rects: vec![rec(SurfaceFamily::NegX, 1, 0, 0, 0)],
            templates: vec![],
            source_revision: 7,
        },
    );

    let surface = cache.region_surface(I3::ZERO);
    let order: Vec<(SurfaceFamily, i16, u16, u16, u16)> = surface
        .faces
        .iter()
        .map(|f| match &f.geometry {
            CpuFaceGeometry::FullRect(r) => (r.family, r.layer, r.row, r.start, r.key.0),
            CpuFaceGeometry::Template(_) => unreachable!("本测试只构造 FullRect"),
        })
        .collect();
    let expected = vec![
        (SurfaceFamily::NegX, 1, 0, 0, 1),
        (SurfaceFamily::NegX, 3, 2, 1, 1),
        (SurfaceFamily::NegX, 3, 2, 4, 0),
        (SurfaceFamily::PosY, 10, 5, 3, 0),
        (SurfaceFamily::PosY, 10, 5, 3, 1),
    ];
    assert_eq!(
        order, expected,
        "faces 必须按 family→layer→row→start→key 排序"
    );
    assert_eq!(surface.region, RegionKey::encode(I3::ZERO), "区域键错误");
    assert_eq!(surface.target_revision, 7, "目标版本错误");
    assert_eq!(surface.faces.len(), 5, "跨区域平面应被过滤");
    assert!(surface.templates.is_empty());
}
