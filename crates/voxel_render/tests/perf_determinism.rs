//! Phase 0 确定性验收：两次独立全量构建的字节指纹必须一致。
//!
//! 指纹 = faces 中每条 `FullRect` 记录经 [`voxel::surface_ir::SurfaceRecord::encode`]
//! 得 `RecordWords{lo,hi}`，把 `(lo.to_le_bytes(), hi.to_le_bytes())` 顺序拼接后做
//! `DefaultHasher` 哈希。模板几何（`CpuFaceGeometry::Template`）无编码记录，不参与。
//!
//! 运行：
//!
//! ```text
//! cargo test -p voxel_render --test perf_determinism
//! ```

use std::collections::hash_map::DefaultHasher;
use std::hash::Hasher;
use std::sync::Arc;

use voxel::surface_ir::{CpuFaceGeometry, CpuRegionSurface, MergeMode, RecordWords};
use voxel::{I3, ModelVersion, RegionKey, Symbol, VoxelModel};
use voxel_render::cpu::{
    build_region_surface, full_stripe_tasks, BuildToken, CpuStripeCache, PlaneSource,
    StripeSourceArena,
};

/// 稳定字节指纹（进程内确定性；跨进程/跨版本比对需换稳定哈希）。
fn region_fingerprint(surface: &CpuRegionSurface) -> u64 {
    let mut bytes: Vec<u8> = Vec::new();
    for face in &surface.faces {
        if let CpuFaceGeometry::FullRect(rec) = &face.geometry {
            let words = rec.encode().expect("指纹记录编码失败");
            bytes.extend_from_slice(&words.lo.to_le_bytes());
            bytes.extend_from_slice(&words.hi.to_le_bytes());
        }
    }
    let mut hasher = DefaultHasher::new();
    hasher.write(&bytes);
    hasher.finish()
}

/// 负载 A 模型：8×8 区块区域（256³），多材质墙 + 斜坡模板。
fn build_full_model() -> Arc<ModelVersion> {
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
    model.snapshot()
}

/// 一次全量构建 → canonicalize → 指纹。
fn build_region_once(snapshot: &Arc<ModelVersion>) -> u64 {
    let region = RegionKey::encode(I3::new(0, 0, 0));
    let token = BuildToken {
        source_id: 1,
        target_revision: snapshot.version(),
        dependency_revision: 0,
        build_epoch: 0,
    };
    let tasks = full_stripe_tasks(Arc::clone(snapshot), token);
    let mut cache = CpuStripeCache::new();
    cache
        .rebuild_dirty_lines(tasks)
        .expect("全量条带缓存重建失败");
    let surfaces = cache.plane_surfaces(region);
    let revision = cache.baked_revision();
    let mut arena: StripeSourceArena<RecordWords> = StripeSourceArena::new();
    let sources: Vec<PlaneSource> = surfaces
        .iter()
        .map(|surface| arena.insert_plane_surface(surface, region, revision))
        .collect();
    let mut surface = build_region_surface(&cache, &arena, region, &sources, MergeMode::CanonicalGreedy)
        .expect("区域表面构建失败");
    surface.canonicalize();
    region_fingerprint(&surface)
}

/// 两次独立全量构建的字节指纹必须一致（确定性验收）。
#[test]
fn full_build_fingerprint_is_deterministic() {
    let snapshot = build_full_model();
    let fp1 = build_region_once(&snapshot);
    let fp2 = build_region_once(&snapshot);
    assert_eq!(
        fp1, fp2,
        "两次独立全量构建的字节指纹必须一致"
    );
    println!("字节指纹: {fp1:016x}");
}
