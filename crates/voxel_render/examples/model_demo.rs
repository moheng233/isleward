//! voxel_render 模型烘焙示例（纯 CPU，无渲染）。
//!
//! 演示完整链路：`VoxelModel` 编辑 → 快照 → `MeshCache` 全量/增量烘焙 →
//! 神谕自检（增量结果与同版本全量逐 quad 对比）+ 统计打印。
//!
//! 运行：`cargo run -p voxel_render --example model_demo`
//!
//! 验证点：
//! - `bake_tile` 直接消费 `ModelVersion`（无数组提取层）；
//! - 面可见判定复用 voxel 的 `SHAPES`/`ADJACENCY`（相邻方块共享面剔除）；
//! - 贪婪合并跨 32³ 区块边界（合并窗口 = 瓦片 256³）；
//! - `MeshCache` 记录烘焙版本号，脏区块按瓦片局部重合并（精细增量）；
//! - 删除内容 → 瓦片销槽；同版本 → Noop；历史淘汰 → 退化全量。

use std::collections::{HashMap, HashSet};

use voxel::{I3, ModelVersion, Symbol, VoxelModel};
use voxel_render::bake::{TILE_SIZE, bake_tile};
use voxel_render::cache::{BakeMode, BakeSummary, MeshCache};
use voxel_render::mesh_types::TileMesh;

/// 确定性 LCG（与 voxel 测试同款，免 rand 依赖）。
struct Rng(u32);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }
}

fn sym(shape: u8, material: u8) -> Symbol {
    Symbol::new(shape, material)
}

/// 全量神谕：把目标版本的全部非空瓦片烘焙为对照表。
fn oracle(version: &ModelVersion) -> HashMap<I3, TileMesh> {
    let mut map = HashMap::new();
    let mut tiles: HashSet<I3> = HashSet::new();
    version.for_each_block(|b, _| {
        tiles.insert(I3::new(b.x >> 3, b.y >> 3, b.z >> 3));
    });
    for t in tiles {
        if let Some(m) = bake_tile(version, t) {
            map.insert(t, m);
        }
    }
    map
}

/// 缓存与神谕逐 quad 对比（严格）。
fn assert_cache_matches(cache: &MeshCache, oracle: &HashMap<I3, TileMesh>) {
    assert_eq!(cache.tile_count(), oracle.len(), "瓦片数不一致");
    for (t, expected) in oracle {
        let got = cache.tile(*t).unwrap_or_else(|| panic!("缓存缺瓦片 {t:?}"));
        assert_eq!(got.quads, expected.quads, "瓦片 {t:?} quad 数不一致");
        assert_eq!(got.buckets, expected.buckets, "瓦片 {t:?} 顶点字不一致");
    }
}

fn report(label: &str, s: &BakeSummary) {
    println!(
        "{label:>28}  mode={:<11} rebaked={:<4} tiles={:<4} dirty={:<3} quads={}",
        format!("{:?}", s.mode),
        s.rebaked,
        s.total_tiles,
        s.dirty,
        s.quads,
    );
}

fn main() {
    let mut rng = Rng(0x5EED);
    let mut model = VoxelModel::empty();
    let mut cache = MeshCache::new();

    // ---- v1：铺一块地面 + 几棵树（确定性强随机） ----
    {
        let mut e = model.begin_edit();
        for x in -40..40 {
            for y in -40..40 {
                if x * x + y * y <= 40 * 40 {
                    e.set(I3::new(x, y, 0), sym(1, 1)).unwrap();
                    e.set(I3::new(x, y, 1), sym(1, 1)).unwrap();
                }
            }
        }
        for _ in 0..6 {
            let tx = (rng.next() % 60) as i32 - 30;
            let ty = (rng.next() % 60) as i32 - 30;
            for dz in 0..6 {
                e.set(I3::new(tx, ty, 2 + dz), sym(1, 5)).unwrap();
            }
            // 树冠：斜坡形状演示（面存在性来自 SHAPES.faces）。
            e.set(I3::new(tx, ty, 8), sym(5, 7)).unwrap(); // RampUpYNeg
            e.set(I3::new(tx + 1, ty, 8), sym(9, 7)).unwrap(); // RampDownYNeg
        }
        e.publish();
    }
    let v1 = model.snapshot();
    let s1 = cache.bake(&model, &v1);
    report("v1 全量", &s1);
    assert_eq!(s1.mode, BakeMode::Full);
    assert_cache_matches(&cache, &oracle(&v1));

    // ---- v2：删除一个方块 + 修改材质 + 加一个远距方块（跨区块） ----
    {
        let mut e = model.begin_edit();
        e.set(I3::new(0, 0, 0), Symbol::AIR).unwrap();
        e.set(I3::new(5, 5, 1), sym(1, 2)).unwrap();
        e.set(I3::new(500, 0, 0), sym(1, 3)).unwrap();
        e.publish();
    }
    let v2 = model.snapshot();
    let s2 = cache.bake(&model, &v2);
    report("v2 增量", &s2);
    assert_eq!(s2.mode, BakeMode::Incremental);
    assert!(s2.dirty > 0 && s2.rebaked >= 1);
    assert_cache_matches(&cache, &oracle(&v2));

    // ---- 同版本 → Noop ----
    let s3 = cache.bake(&model, &v2);
    report("v2 再烘焙", &s3);
    assert_eq!(s3.mode, BakeMode::Noop);

    // ---- 删光（销槽）→ 增量清空 ----
    {
        let mut e = model.begin_edit();
        e.clear_block(I3::new(15, 0, 0)).unwrap(); // 整块清空
        e.set(I3::new(500, 0, 0), Symbol::AIR).unwrap();
        e.publish();
    }
    let v4 = model.snapshot();
    let s4 = cache.bake(&model, &v4);
    report("v4 增量", &s4);
    assert_cache_matches(&cache, &oracle(&v4));

    println!(
        "自检通过：各轮烘焙均与同版本全量神谕逐 quad 一致；最终 {} 瓦片 / {} quad（合并窗口 = {}³）",
        cache.tile_count(),
        cache.quads(),
        TILE_SIZE,
    );
}
