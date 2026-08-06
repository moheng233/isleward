//! # 瓦片级版本化网格缓存（增量烘焙）
//!
//! [`MeshCache`] 是模型的**渲染侧网格缓存**：记录已烘焙版本号
//! （[`MeshCache::baked_version`]），持有每个非空瓦片（[`crate::bake::TILE_SIZE`]³）
//! 的 [`TileMesh`]。
//!
//! ## 增量烘焙语义
//!
//! [`MeshCache::bake`] 以 `(model, target)` 为目标：`target` 是内容源
//! （[`ModelVersion`] 快照），`model` 提供脏区块历史查询
//! （[`VoxelModel::dirty_blocks_between`]）。按版本关系分派：
//!
//! | 情况 | 处理 |
//! |---|---|
//! | `target.version() == baked_version` | 无操作（版本未变） |
//! | 缓存为空（首次烘焙） | **全量** |
//! | `target.version() > baked_version` 且历史覆盖 | **增量**：按瓦片局部重合并 |
//! | `target.version() > baked_version` 但历史淘汰 | **全量**（退化） |
//! | `target.version() < baked_version` | **全量**（版本倒退，无法增量） |
//!
//! ## 精细增量（受影响的瓦片层局部重合并）
//!
//! 编辑体素会改变它及其 ±1 邻居的面可见性，因此受影响区域 = 脏区块 ∪
//! 6 面邻居（区块级）。把这些区块映射到所属瓦片，按瓦片聚合成区域
//! （瓦片局部 AABB），对每个受影响瓦片调用
//! [`rebake_region`](crate::bake::rebake_region)——它只重扫受影响的面层、
//! 且每层只扫描「区域投影 ∪ 被删 quad 领地」，其余 quad 原样保留。
//! 相比瓦片级全量重烘焙，单格编辑只重做极小的局部。
//!
//! 瓦片 = 区块坐标 `>> TILE_SHIFT`（`TILE_SIZE / 32 = 2^TILE_SHIFT`，
//! 算术右移对负坐标向下取整，与体素坐标 `÷ TILE_SIZE` 一致）。
//!
//! ## 内容删除
//!
//! 重烘焙后无内容的瓦片（`quads == 0`）从缓存销槽，与 voxel 模型层
//! "空区块不以对象形态存在"的纪律一致。
//!
//! ## 渲染集成
//!
//! [`MeshCache::tiles`] 迭代各瓦片 mesh（顶点为瓦片局部坐标），渲染层按
//! `tile * TILE_SIZE` 平移绘制。

use std::collections::{HashMap, HashSet};

use rayon::prelude::*;
use voxel::{I3, ModelVersion, VoxelModel};

use crate::bake::{TILE_SHIFT, TILE_SIZE, bake_tile, rebake_region};
use crate::mesh_types::TileMesh;

/// 烘焙执行模式。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BakeMode {
    /// 目标版本与缓存版本相同，无操作。
    Noop,
    /// 增量：按瓦片局部重合并（脏区块 ∪ 6 面邻居）。
    Incremental,
    /// 全量：重建全部非空瓦片（历史淘汰 / 版本倒退 / 首次烘焙）。
    Full,
}

/// 一次 [`MeshCache::bake`] 的结果摘要。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BakeSummary {
    /// 执行模式。
    pub mode: BakeMode,
    /// 重烘焙（含新增与删除）的瓦片数。
    pub rebaked: usize,
    /// 缓存中的瓦片总数（烘焙后）。
    pub total_tiles: usize,
    /// 脏区块数（增量模式；其他模式为 0）。
    pub dirty: usize,
    /// 全部瓦片的 quad 总数（烘焙后）。
    pub quads: usize,
}

impl BakeSummary {
    fn new(mode: BakeMode, rebaked: usize, total_tiles: usize, dirty: usize, quads: usize) -> Self {
        Self {
            mode,
            rebaked,
            total_tiles,
            dirty,
            quads,
        }
    }
}

/// 瓦片级版本化网格缓存。
#[derive(Debug, Default)]
pub struct MeshCache {
    /// 已烘焙版本号（最近一次 `bake` 的目标版本；空缓存为 0）。
    version: u32,
    /// 非空瓦片 → 瓦片 mesh。
    tiles: HashMap<I3, TileMesh>,
}

impl MeshCache {
    /// 空缓存（版本 0，无内容）。
    pub fn new() -> Self {
        Self::default()
    }

    /// 已烘焙版本号（本缓存记录的目标版本；增量烘焙的起点）。
    #[inline]
    pub fn baked_version(&self) -> u32 {
        self.version
    }

    /// 缓存中的瓦片数。
    #[inline]
    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    /// 全部瓦片的 quad 总数。
    pub fn quads(&self) -> usize {
        self.tiles.values().map(|m| m.quads).sum()
    }

    /// 迭代全部瓦片 mesh（顺序不定；渲染层按瓦片坐标平移绘制）。
    pub fn tiles(&self) -> impl Iterator<Item = &TileMesh> {
        self.tiles.values()
    }

    /// 按瓦片坐标取 mesh（无内容瓦片为 `None`）。
    #[inline]
    pub fn tile(&self, t: I3) -> Option<&TileMesh> {
        self.tiles.get(&t)
    }

    /// 烘焙到目标版本：按[版本关系](self)分派增量/全量/无操作。
    ///
    /// `model` 与 `target` 必须同源：`target` 应是 `model.snapshot()` 得到的
    /// 快照（`dirty_blocks_between` 查询依赖 `model` 的版本历史日志）。
    pub fn bake(&mut self, model: &VoxelModel, target: &ModelVersion) -> BakeSummary {
        let target_v = target.version();
        if target_v == self.version {
            return BakeSummary::new(BakeMode::Noop, 0, self.tiles.len(), 0, self.quads());
        }
        // 空缓存（首次烘焙）或目标比缓存旧（版本倒退）→ 全量；
        // 否则仅当版本前进且历史覆盖时走增量。
        if self.tiles.is_empty() || target_v < self.version {
            return self.bake_full(target);
        }
        if let Some(dirty) = model.dirty_blocks_between(self.version, target) {
            self.bake_incremental(target, dirty.collect())
        } else {
            self.bake_full(target)
        }
    }

    /// 增量：脏区块 ∪ 6 面邻居 → 按瓦片聚合区域 → 局部重合并。
    fn bake_incremental(&mut self, target: &ModelVersion, dirty: Vec<I3>) -> BakeSummary {
        // 受影响区域（瓦片局部 AABB）按瓦片聚合。
        let mut by_tile: HashMap<I3, voxel::Aabb> = HashMap::new();
        for &b in &dirty {
            for ab in std::iter::once(b).chain(neighbors6(b)) {
                let tile = I3::new(ab.x >> TILE_SHIFT, ab.y >> TILE_SHIFT, ab.z >> TILE_SHIFT);
                let local = ab * 32 - tile * TILE_SIZE;
                by_tile
                    .entry(tile)
                    .and_modify(|a| {
                        a.min = a.min.min(local);
                        a.max = a.max.max(local + 31);
                    })
                    .or_insert(voxel::Aabb {
                        min: local,
                        max: local + 31,
                    });
            }
        }

        // 任务级并行：各受影响瓦片相互独立（共享只读 target、各自持有
        // 取出的 mesh），并行算出新 mesh；再按瓦片坐标升序串行写回——
        // 写回顺序固定，避免 HashMap 随机迭代序带来的非确定性。
        // 缓存已有 mesh → 局部重合并；无 mesh（脏区块邻居落在空瓦片，或
        // 新增内容进入新瓦片）→ 全量烘焙。
        let tasks: Vec<(I3, voxel::Aabb, Option<TileMesh>)> = by_tile
            .into_iter()
            .map(|(tile, region)| (tile, region, self.tiles.remove(&tile)))
            .collect();
        let mut results: Vec<(I3, Option<TileMesh>)> = tasks
            .into_par_iter()
            .map(|(tile, region, old)| {
                let mesh = match old {
                    Some(mut m) => {
                        rebake_region(target, &mut m, region);
                        if m.quads == 0 { None } else { Some(m) }
                    }
                    None => bake_tile(target, tile),
                };
                (tile, mesh)
            })
            .collect();
        results.sort_by_key(|(tile, _)| (tile.x, tile.y, tile.z));
        let rebaked = results.len();
        for (tile, mesh) in results {
            if let Some(m) = mesh {
                self.tiles.insert(tile, m);
            }
        }
        self.version = target.version();
        BakeSummary::new(
            BakeMode::Incremental,
            rebaked,
            self.tiles.len(),
            dirty.len(),
            self.quads(),
        )
    }

    /// 全量：重建目标版本的全部非空瓦片。
    ///
    /// 瓦片级并行：各 `bake_tile` 只读共享 `target`、输出独立 `TileMesh`，
    /// 无共享可变状态，直接 `par_iter` 吃满多核。
    fn bake_full(&mut self, target: &ModelVersion) -> BakeSummary {
        let mut tiles: HashSet<I3> = HashSet::new();
        target.for_each_block(|b, _| {
            tiles.insert(I3::new(b.x >> TILE_SHIFT, b.y >> TILE_SHIFT, b.z >> TILE_SHIFT));
        });
        let tiles: Vec<I3> = tiles.into_iter().collect();
        let mut baked: Vec<(I3, TileMesh)> = tiles
            .par_iter()
            .filter_map(|&t| bake_tile(target, t).map(|m| (t, m)))
            .collect();
        // 按瓦片坐标排序后建表：消除 par_iter 完成序与 HashSet 迭代序的
        // 随机性，保证缓存内容可复现（测试逐 quad 神谕、跨运行一致）。
        baked.sort_by_key(|(t, _)| (t.x, t.y, t.z));
        let rebaked = baked.len();
        self.tiles = baked.into_iter().collect();
        self.version = target.version();
        BakeSummary::new(BakeMode::Full, rebaked, self.tiles.len(), 0, self.quads())
    }
}

/// 区块的 6 面邻居（±X ±Y ±Z）。
#[inline]
fn neighbors6(b: I3) -> [I3; 6] {
    [
        b + I3::new(1, 0, 0),
        b + I3::new(-1, 0, 0),
        b + I3::new(0, 1, 0),
        b + I3::new(0, -1, 0),
        b + I3::new(0, 0, 1),
        b + I3::new(0, 0, -1),
    ]
}

// ---------------------------------------------------------------------------
// 单元测试（神谕：增量烘焙结果与同版本全量烘焙逐 quad 对比）
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::WORDS_PER_QUAD;
    use voxel::Symbol;

    /// 确定性 LCG（与 voxel 模型层测试同款）。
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

    /// 全量神谕：把目标版本的全部非空瓦片烘焙为对照表。
    fn oracle(version: &ModelVersion) -> HashMap<I3, TileMesh> {
        let mut map = HashMap::new();
        let mut tiles: HashSet<I3> = HashSet::new();
        version.for_each_block(|b, _| {
            tiles.insert(I3::new(b.x >> TILE_SHIFT, b.y >> TILE_SHIFT, b.z >> TILE_SHIFT));
        });
        for t in tiles {
            if let Some(m) = bake_tile(version, t) {
                map.insert(t, m);
            }
        }
        map
    }

    /// 缓存与神谕严格一致（瓦片集合、quad 数、逐 quad 顶点字 + 索引）。
    fn assert_cache_matches(cache: &MeshCache, oracle: &HashMap<I3, TileMesh>) {
        assert_eq!(cache.tile_count(), oracle.len(), "瓦片数不一致");
        for (t, expected) in oracle {
            let got = cache.tile(*t).unwrap_or_else(|| panic!("缓存缺瓦片 {t:?}"));
            assert_eq!(got.quads, expected.quads, "瓦片 {t:?} quad 数不一致");
            assert_eq!(got.buckets, expected.buckets, "瓦片 {t:?} 顶点字不一致");
            for d in 0..6 {
                assert_eq!(got.index[d], expected.index[d], "瓦片 {t:?} 方向 {d} 索引不一致");
            }
        }
    }

    /// 编辑模型 → 新版本快照。
    fn edit(model: &mut VoxelModel, ops: &[(I3, Symbol)]) -> u32 {
        let mut e = model.begin_edit();
        for &(v, s) in ops {
            e.set(v, s).unwrap();
        }
        e.publish();
        model.version()
    }

    /// 基础场景：添加/删除/修改后，增量烘焙 == 全量烘焙。
    #[test]
    fn incremental_matches_full_after_edits() {
        let mut model = VoxelModel::empty();
        edit(
            &mut model,
            &[
                (I3::new(0, 0, 0), sym(1, 1)),
                (I3::new(5, 5, 5), sym(1, 2)),
                (I3::new(40, 0, 0), sym(1, 3)),
            ],
        );
        let v1 = model.snapshot();
        let mut cache = MeshCache::new();
        let s1 = cache.bake(&model, &v1);
        assert_eq!(s1.mode, BakeMode::Full);
        assert_eq!(cache.baked_version(), v1.version());
        assert_cache_matches(&cache, &oracle(&v1));

        // v2：改两个体素、删一个、加一个跨瓦片的。
        edit(
            &mut model,
            &[
                (I3::new(5, 5, 5), Symbol::AIR), // 删
                (I3::new(0, 0, 0), sym(1, 9)),   // 改
                (I3::new(500, 0, 0), sym(1, 4)), // 加（瓦片 (1,0,0)）
            ],
        );
        let v2 = model.snapshot();
        let s2 = cache.bake(&model, &v2);
        assert_eq!(s2.mode, BakeMode::Incremental, "版本前进应增量");
        assert!(s2.dirty > 0);
        assert!(s2.rebaked >= 1);
        assert_eq!(cache.baked_version(), v2.version());
        assert_cache_matches(&cache, &oracle(&v2));
    }

    /// 瓦片边界编辑：脏区块的 6 面邻居落入相邻瓦片 → 两瓦片都重烘焙且一致。
    #[test]
    fn neighbor_tile_rebaked_with_dirty() {
        let mut model = VoxelModel::empty();
        // TILE_SIZE=64：瓦片 (3,0,0) 的 +X 边界（体素 255）与瓦片 (4,0,0) 的
        // -X 边界（体素 256）。
        edit(
            &mut model,
            &[
                (I3::new(255, 0, 0), sym(1, 1)),
                (I3::new(256, 0, 0), sym(1, 1)),
            ],
        );
        let v1 = model.snapshot();
        let mut cache = MeshCache::new();
        cache.bake(&model, &v1);
        let v1_t1 = cache.tile(I3::new(4, 0, 0)).unwrap().clone();

        // v2：删除 (255,0,0) → 瓦片 (4,0,0) 中 (256,0,0) 的 -X 面暴露。
        edit(&mut model, &[(I3::new(255, 0, 0), Symbol::AIR)]);
        let v2 = model.snapshot();
        cache.bake(&model, &v2);
        let v2_t1 = cache.tile(I3::new(4, 0, 0)).unwrap();
        assert_ne!(
            v2_t1.quads, v1_t1.quads,
            "相邻瓦片的 mesh 应因遮挡变化"
        );
        assert_cache_matches(&cache, &oracle(&v2));
    }

    /// 删除内容 → 瓦片销槽（缓存移除），且增量仍与全量一致。
    #[test]
    fn emptied_tile_removed_from_cache() {
        let mut model = VoxelModel::empty();
        edit(&mut model, &[(I3::new(0, 0, 0), sym(1, 1))]);
        let v1 = model.snapshot();
        let mut cache = MeshCache::new();
        cache.bake(&model, &v1);
        assert_eq!(cache.tile_count(), 1);

        edit(&mut model, &[(I3::new(0, 0, 0), Symbol::AIR)]);
        let v2 = model.snapshot();
        let s = cache.bake(&model, &v2);
        assert_eq!(s.mode, BakeMode::Incremental);
        assert_eq!(cache.tile_count(), 0, "内容清空后瓦片应销槽");
        assert!(cache.tile(I3::ZERO).is_none());
        assert_cache_matches(&cache, &oracle(&v2));
    }

    /// 空发布：版本不变 → Noop，缓存不动。
    #[test]
    fn same_version_is_noop() {
        let mut model = VoxelModel::empty();
        edit(&mut model, &[(I3::new(0, 0, 0), sym(1, 1))]);
        let v1 = model.snapshot();
        let mut cache = MeshCache::new();
        cache.bake(&model, &v1);
        let s = cache.bake(&model, &v1);
        assert_eq!(s.mode, BakeMode::Noop);
        assert_eq!(s.rebaked, 0);
        assert_eq!(cache.tile_count(), 1);
    }

    /// 无效果编辑（同符号重写）→ 空发布，版本不前进 → Noop。
    #[test]
    fn noop_publish_does_not_bump_version() {
        let mut model = VoxelModel::empty();
        edit(&mut model, &[(I3::new(0, 0, 0), sym(1, 1))]);
        let v1 = model.snapshot();
        let mut cache = MeshCache::new();
        cache.bake(&model, &v1);
        let v = model.version();
        edit(&mut model, &[(I3::new(0, 0, 0), sym(1, 1))]); // no-op 发布
        assert_eq!(model.version(), v, "no-op 发布不得推进版本");
        let cur = model.snapshot();
        let s = cache.bake(&model, &cur);
        assert_eq!(s.mode, BakeMode::Noop);
    }

    /// 版本倒退（目标比缓存旧）→ 全量重建。
    #[test]
    fn version_rewind_forces_full() {
        let mut model = VoxelModel::empty();
        edit(&mut model, &[(I3::new(0, 0, 0), sym(1, 1))]);
        let v2 = {
            edit(&mut model, &[(I3::new(40, 0, 0), sym(1, 2))]);
            model.snapshot()
        };
        let mut cache = MeshCache::new();
        cache.bake(&model, &v2);
        // 构造仅含 v1 内容的旧版本快照 → 版本倒退。
        let v1 = {
            let mut m2 = VoxelModel::empty();
            {
                let mut e = m2.begin_edit();
                e.set(I3::new(0, 0, 0), sym(1, 1)).unwrap();
                e.publish();
            }
            m2.snapshot()
        };
        let s = cache.bake(&model, &v1);
        assert_eq!(s.mode, BakeMode::Full, "版本倒退必须全量");
        assert_eq!(cache.baked_version(), v1.version());
        assert_eq!(cache.tile_count(), 1);
    }

    /// 历史淘汰（from 被环形缓冲淘汰）→ 退化全量。
    #[test]
    fn stale_history_forces_full() {
        let mut model = VoxelModel::with_history_capacity(2);
        let mut cache = MeshCache::new();
        for i in 0..3u8 {
            edit(&mut model, &[(I3::new(i as i32 * 40, 0, 0), sym(1, i + 1))]);
            let cur = model.snapshot();
            cache.bake(&model, &cur);
        }
        let cur = model.snapshot();
        assert_cache_matches(&cache, &oracle(&cur));
        assert_eq!(cache.baked_version(), cur.version());
    }

    /// fuzz：随机编辑多轮，每轮增量烘焙后都与全量神谕一致。
    #[test]
    fn incremental_fuzz_matches_full() {
        let mut rng = Lcg(0xF00D);
        let mut model = VoxelModel::empty();
        let mut cache = MeshCache::new();
        for _ in 0..8 {
            let mut ops = Vec::new();
            for _ in 0..20 {
                let v = I3::new(
                    (rng.next() as i32 % 160) - 80,
                    (rng.next() as i32 % 160) - 80,
                    (rng.next() as i32 % 160) - 80,
                );
                let s = match rng.next() % 4 {
                    0 => Symbol::AIR,
                    n => sym((n % 9) as u8 + 1, (rng.next() % 250 + 1) as u8),
                };
                ops.push((v, s));
            }
            edit(&mut model, &ops);
            let cur = model.snapshot();
            cache.bake(&model, &cur);
            assert_cache_matches(&cache, &oracle(&cur));
            assert_eq!(cache.baked_version(), cur.version());
        }
    }

    /// 瓦片级 quad 数据形状抽查：单方块瓦片的桶布局 + 贪婪合并索引。
    #[test]
    fn tile_mesh_bucket_layout() {
        let mut model = VoxelModel::empty();
        edit(&mut model, &[(I3::new(0, 0, 0), sym(1, 1))]);
        let v1 = model.snapshot();
        let mut cache = MeshCache::new();
        cache.bake(&model, &v1);
        let m = cache.tile(I3::ZERO).unwrap();
        assert_eq!(m.buckets[0].len(), 6 * WORDS_PER_QUAD);
        assert!(m.buckets[1].is_empty());
        assert_eq!(m.quads, 6);
        assert_eq!(m.index.iter().map(|i| i.len()).sum::<usize>(), 6);
    }
}

