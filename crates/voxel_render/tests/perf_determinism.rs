//! Phase A 确定性验收：rect 链路的全量/增量构建指纹必须确定一致。
//!
//! 指纹 = 每个 merge 区域的 [`CpuRegionSurface`] 输出几何内容：
//!
//! - faces：每条 `SurfaceRecord` 经 [`voxel::surface_ir::SurfaceRecord::encode`]
//!   得 `RecordWords{lo,hi}`，`(lo.to_le_bytes(), hi.to_le_bytes())` 顺序拼接；
//! - templates：`TemplateInstance` 全字段定序；
//! - key_table：`MergeKey` 全字段定序（规范键表即指纹的一部分）。
//!
//! 顺序拼接后做 `DefaultHasher` 哈希（进程内确定性；跨进程/跨版本比对需换
//! 稳定哈希）。
//!
//! `source_revision` 是簿记字段（增量重建保留未受影响平面的旧版本号、全量
//! 统一为当前版本），不进入指纹——增量与全量只比几何内容（键、矩形、模板、
//! 键表），与 `rect_cache/tests.rs::assert_cache_eq_full` 先例一致；且
//! `CachedRectPlane::source_revision` 不出现在 `region_surface` 输出中。
//!
//! 运行：
//!
//! ```text
//! cargo test -p voxel_render --test perf_determinism
//! ```

use std::collections::hash_map::DefaultHasher;
use std::hash::Hasher;
use std::sync::Arc;

use voxel::surface_ir::codec::MergeKey;
use voxel::surface_ir::{CpuFaceGeometry, CpuRegionSurface, TemplateInstance};
use voxel::{I3, MergeProfile, Symbol, VoxelModel};
use voxel_render::cpu::{build_render_dirty_journal, CpuRectCache, RectPlaneKey};

/// 确定性 LCG（与 rect_cache/tests.rs 同款）。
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

/// 模板实例 → 定序字节（template_id / shape / visible_face_mask / position /
/// key / flags，全部小端）。
fn template_bytes(t: &TemplateInstance, out: &mut Vec<u8>) {
    out.extend_from_slice(&t.template_id.to_le_bytes());
    out.push(t.shape);
    out.extend_from_slice(&t.visible_face_mask.to_le_bytes());
    for c in t.position {
        out.extend_from_slice(&c.to_le_bytes());
    }
    out.extend_from_slice(&t.key.0.to_le_bytes());
    out.extend_from_slice(&t.flags.to_le_bytes());
}

/// 合并键 → 定序字节（material / render_class / family_variant / uv_mode /
/// uv_flags / geometry_flags / sample_flags，全部小端）。
fn merge_key_bytes(mk: &MergeKey, out: &mut Vec<u8>) {
    out.push(mk.material);
    out.push(mk.render_class as u8);
    out.push(mk.family_variant);
    out.push(mk.uv_mode);
    out.extend_from_slice(&mk.uv_flags.to_le_bytes());
    out.extend_from_slice(&mk.geometry_flags.to_le_bytes());
    out.extend_from_slice(&mk.sample_flags.to_le_bytes());
}

/// 区域面片 → 几何内容字节（faces 编码 + 模板 + 键表；不含
/// `target_revision` 簿记字段）。
fn surface_bytes(surface: &CpuRegionSurface, profile: MergeProfile, out: &mut Vec<u8>) {
    for face in &surface.faces {
        match &face.geometry {
            CpuFaceGeometry::FullRect(rec) => {
                let w = rec.encode(profile).expect("指纹记录编码失败");
                out.extend_from_slice(&w.lo.to_le_bytes());
                out.extend_from_slice(&w.hi.to_le_bytes());
            }
            // 防御分支：区域面片当前只经 FullRect 面 + 独立模板表输出，
            // 保留 Template 面几何的定序序列化，保证指纹覆盖一切面形态。
            CpuFaceGeometry::Template(t) => {
                template_bytes(t, out);
                out.push(face.family.as_u8());
                out.extend_from_slice(&face.key.0.to_le_bytes());
            }
        }
    }
    for t in &surface.templates {
        template_bytes(t, out);
    }
    for mk in &surface.key_table.keys {
        merge_key_bytes(mk, out);
    }
}

/// 缓存内全部 merge 区域的面片几何内容指纹（区域坐标排序，消除迭代依赖）。
fn cache_fingerprint(cache: &CpuRectCache, profile: MergeProfile) -> u64 {
    // `[i32; 3]` 实现 `Ord`（glam `I3` 不实现）；区域坐标字典序确定。
    let mut regions: Vec<[i32; 3]> = cache.planes.keys().map(|k| k.merge_region).collect();
    regions.sort_unstable();
    regions.dedup();
    let mut bytes: Vec<u8> = Vec::new();
    for r in regions {
        surface_bytes(&cache.region_surface(I3::from_array(r)), profile, &mut bytes);
    }
    let mut hasher = DefaultHasher::new();
    hasher.write(&bytes);
    hasher.finish()
}

/// 从当前模型全量重建缓存（previous=None → full_rebuild）。
fn full_cache(model: &VoxelModel, profile: MergeProfile, source_id: u64) -> CpuRectCache {
    let snapshot = model.snapshot();
    let journal = build_render_dirty_journal(model, None, Arc::clone(&snapshot), source_id);
    let mut cache = CpuRectCache::new(profile);
    cache
        .rebuild_journal(&journal, &snapshot)
        .expect("全量重建失败");
    cache
}

/// 全量重建指纹（全新缓存）。
fn full_cache_fingerprint(model: &VoxelModel, profile: MergeProfile, source_id: u64) -> u64 {
    cache_fingerprint(&full_cache(model, profile, source_id), profile)
}

/// 负载 A 模型：8×8 区块区域（256³），多材质墙 + 斜坡模板。
fn build_full_model() -> VoxelModel {
    let mut model = VoxelModel::with_history_capacity(64);
    {
        let mut e = model.begin_edit();
        for layer in 0..4 {
            for band in 0..8 {
                let material = ((layer * 3 + band) % 8) as u8 + 1;
                let z0 = band * 32;
                e.fill(
                    I3::new(0, layer, z0),
                    I3::new(255, layer, z0 + 31),
                    Symbol::new(1, material),
                )
                .expect("fill 墙失败");
            }
        }
        for (x, z) in [(64, 64), (128, 128), (192, 192), (40, 224), (224, 40)] {
            e.set(I3::new(x, 4, z), Symbol::new(2, 12)).expect("set 斜坡失败");
            e.set(I3::new(x + 1, 4, z), Symbol::new(1, 12))
                .expect("set 支撑方块失败");
        }
        e.publish();
    }
    model
}

/// 同一快照经两个独立 `CpuRectCache` 全量重建，`region_surface` 的
/// faces（encode(profile) 字节序列）+ templates + key_table 逐字节一致
/// （Profile256 / Profile32 两档）。
#[test]
fn same_snapshot_full_rebuild_byte_identical() {
    for profile in [MergeProfile::Profile256, MergeProfile::Profile32] {
        let model = build_full_model();
        let fp1 = full_cache_fingerprint(&model, profile, 1);
        let fp2 = full_cache_fingerprint(&model, profile, 1);
        assert_eq!(
            fp1, fp2,
            "{profile:?} 两次独立全量重建的字节指纹必须一致"
        );
        println!("{profile:?} 字节指纹: {fp1:016x}");
    }
}

/// 多版本随机编辑序列后，增量缓存与全新全量缓存的区域面片几何内容指纹一致
/// （Profile256 / Profile32 两档；覆盖添加/删除/材质变化与多 merge 区域）。
///
/// `source_revision` 是簿记字段（增量保留旧平面旧版本、全量统一当前版），
/// 不在指纹内——与 `assert_cache_eq_full` 先例一致。
#[test]
fn incremental_equals_full_fingerprint() {
    for profile in [MergeProfile::Profile256, MergeProfile::Profile32] {
        let mut model = VoxelModel::with_history_capacity(64);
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
        cache
            .rebuild_journal(&journal, &v1)
            .expect("初始全量重建");

        // 多轮随机编辑：增量路径（覆盖添加/删除/材质变化）。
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
            cache
                .rebuild_journal(&journal, &vn)
                .expect("增量重建");
            prev = vn;
        }

        // 增量缓存 vs 全新全量缓存：几何内容指纹一致。
        let full = full_cache(&model, profile, 1);
        assert_eq!(
            cache_fingerprint(&cache, profile),
            cache_fingerprint(&full, profile),
            "{profile:?} 增量缓存与全量缓存的区域面片指纹不一致"
        );
        // 键表与目标版本（非簿记部分）也应一致——逐字段复核。
        assert_eq!(
            cache.key_table, full.key_table,
            "{profile:?} 增量键表与全量键表不一致"
        );
        assert_eq!(
            cache.target_revision, full.target_revision,
            "{profile:?} 目标版本不一致"
        );
    }
}

/// 同一全量重建重复 N 次指纹一致（rect 链路 `build_rects` 平面级
/// `par_iter` 保持输入顺序，跨线程调度不应影响输出）。
#[test]
fn deterministic_across_thread_scheduling() {
    const REPS: usize = 3;
    for profile in [MergeProfile::Profile256, MergeProfile::Profile32] {
        let model = build_full_model();
        let mut fps = [0u64; REPS];
        for fp in fps.iter_mut() {
            *fp = full_cache_fingerprint(&model, profile, 1);
        }
        assert!(
            fps.windows(2).all(|w| w[0] == w[1]),
            "{profile:?} 重复全量重建指纹必须一致：{fps:?}"
        );
        println!("{profile:?} 重复全量重建指纹: {fps:?}");
    }
}

/// 编译期触碰签名：`RectPlaneKey` 的 merge 区域字段为 `[i32; 3]`（供
/// `BTreeMap` 键用；glam `I3` 无 `Ord`）。该测试防回归 `cache_fingerprint`
/// 依赖的字段布局。
#[test]
fn plane_key_merge_region_is_ord_array() {
    let mut keys = [
        RectPlaneKey {
            merge_region: [1, 0, 0],
            family: voxel::surface_ir::SurfaceFamily::NegX,
            layer: 0,
        },
        RectPlaneKey {
            merge_region: [0, 0, 0],
            family: voxel::surface_ir::SurfaceFamily::PosY,
            layer: 1,
        },
    ];
    keys.sort_unstable();
    assert_eq!(keys[0].merge_region, [0, 0, 0]);
    assert_eq!(keys[1].merge_region, [1, 0, 0]);
}
