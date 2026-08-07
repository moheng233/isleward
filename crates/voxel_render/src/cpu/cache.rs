//! CPU 条带缓存与平面来源（PLAN §7.3）。
//!
//! [`CpuStripeCache`] 以**区块和扫描线**为索引（[`LineKey`]），不以最终矩形
//! 为索引。更新规则（PLAN §7.3）：
//!
//! - 脏扫描线写入新的 `Arc<[RecordWords]>`，旧线保持不变；
//! - 模板实例按受影响体素重建；不通过 GPU 矩形反查删除；
//! - 同一版本内多次编辑先合并到最新目标 revision；尚未提交的中间 CPU 结果
//!   可以取消；
//! - 结算时按确定顺序生成区域平面的完整来源描述（[`PlaneSource`]）——
//!   **plane task 只能引用完整当前条带的段，不能只携带本次变化的段**。

use std::collections::BTreeMap;
use std::sync::Arc;

use voxel::model::{Aabb, I3, I3Ops, RegionKey};
use voxel::surface_ir::codec::{KeyTable, MergeKey, MergeKeyId, RecordWords, RenderClass, SurfaceRecord};
use voxel::surface_ir::family::{SurfaceFamily, SurfaceFamilyInfo};
use voxel::surface_ir::template::TemplateInstance;
use voxel::ModelVersion;

use crate::cpu::journal::{ALL_SURFACE_FAMILIES, BuildToken, REGION_VOXELS, RenderDirtyJournal};
use crate::cpu::source_arena::{SegmentId, StripeSourceArena};
use crate::cpu::strips::{self, CpuBuildError, StripeSource, StripeTask};

/// 扫描线键（区块 + 族 + 层 + 行；`I3` 无 `Ord`，用 `[i32; 3]` 排序）。
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct LineKey {
    /// 区块坐标。
    pub block: [i32; 3],
    /// 表面族。
    pub family: SurfaceFamily,
    /// 面层（区域局部）。
    pub layer: i16,
    /// 行坐标（区域局部 v 轴）。
    pub row: u16,
}

impl LineKey {
    /// 构造。
    pub fn new(block: I3, family: SurfaceFamily, layer: i16, row: u16) -> Self {
        Self {
            block: block.to_array(),
            family,
            layer,
            row,
        }
    }

    /// 区块坐标。
    #[inline]
    pub fn block(&self) -> I3 {
        I3::from_array(self.block)
    }
}

/// 缓存行：不可变记录 + 来源元数据。
#[derive(Clone, Debug)]
pub struct CachedLine {
    /// 来源。
    pub source: StripeSource,
    /// RLE 记录（编码后）。
    pub records: Arc<[RecordWords]>,
}

/// 模板缓存键（区块 + 区域局部位置）。
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct TemplateKey {
    /// 区块坐标。
    pub block: [i32; 3],
    /// 区域局部位置（与 [`TemplateInstance::position`] 一致）。
    pub position: [u16; 3],
}

/// 增量条带重建结果摘要。
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct StripeDelta {
    /// 重建（新增/更新）的扫描线数。
    pub rebuilt_lines: usize,
    /// 销行的扫描线数（重建后无面）。
    pub removed_lines: usize,
    /// 重建的模板实例数。
    pub rebuilt_templates: usize,
    /// 删除的模板实例数（scope 内旧实例）。
    pub removed_templates: usize,
    /// 缓存目标版本。
    pub target_revision: u64,
}

/// CPU 条带缓存：以区块和扫描线为索引，不以最终矩形为索引（PLAN §7.3）。
#[derive(Debug)]
pub struct CpuStripeCache {
    /// 扫描线（`LineKey -> 行记录`；空行销槽，不占位）。
    pub lines: BTreeMap<LineKey, CachedLine>,
    /// 模板实例（`区块 + 区域局部位置 -> 实例`）。
    pub templates: BTreeMap<TemplateKey, TemplateInstance>,
    /// 缓存目标版本（最近一次重建的快照版本）。
    pub target_revision: u64,
    /// Phase 2 固定规范键表：全部 256 个材质键，ID 恒等于材质号。
    ///
    /// `MergeKeyId` 只在一个键表内有意义（PLAN §5.1）。缓存若按"已见过
    /// 的键"累积表，插入一个排序更靠前的新键会改变既有 ID，旧行却仍保存
    /// 旧编码，因而破坏增量与全量的逐字节一致性。Phase 2 的
    /// [`strips::merge_key`] 固定为 `Opaque` 且其余字段均为零，因此预置全
    /// 部材质键可建立稳定、可复现的缓存键空间。未来引入可变渲染属性时，
    /// 必须改为带 `MergeKey` provenance 的行缓存并在批次提交时整体重编码，
    /// 不能恢复追加式键表。
    pub key_table: KeyTable,
}

impl Default for CpuStripeCache {
    fn default() -> Self {
        Self {
            lines: BTreeMap::new(),
            templates: BTreeMap::new(),
            target_revision: 0,
            key_table: phase2_key_table(),
        }
    }
}

/// Phase 2 固定键空间：`MergeKeyId(material)`，共 256 个 canonical key。
fn phase2_key_table() -> KeyTable {
    KeyTable::canonicalize((0..=u8::MAX).map(|material| MergeKey {
        material,
        render_class: RenderClass::Opaque,
        family_variant: 0,
        uv_mode: 0,
        uv_flags: 0,
        geometry_flags: 0,
        sample_flags: 0,
    }))
}

impl CpuStripeCache {
    /// 空缓存。
    pub fn new() -> Self {
        Self::default()
    }

    /// 缓存目标版本。
    #[inline]
    pub fn baked_revision(&self) -> u64 {
        self.target_revision
    }

    /// 扫描线数。
    #[inline]
    pub fn line_count(&self) -> usize {
        self.lines.len()
    }

    /// 模板实例数。
    #[inline]
    pub fn template_count(&self) -> usize {
        self.templates.len()
    }

    /// 依据 [`RenderDirtyJournal`] 重建缓存。
    ///
    /// 当 [`RenderDirtyJournal::full_rebuild`] 为真时先清除所有旧行/模板：
    /// 历史淘汰或版本倒退时，目标快照中已经删除的区块没有任务可用于局部
    /// 销行，保留缓存会让增量结果偏离同 revision 的全量扫描。
    pub fn rebuild_journal(
        &mut self,
        journal: &RenderDirtyJournal,
        snapshot: Arc<ModelVersion>,
    ) -> Result<StripeDelta, CpuBuildError> {
        if journal.full_rebuild {
            self.lines.clear();
            self.templates.clear();
            // Phase 2 固定键空间；显式重置使全量回退不携带无关状态。
            self.key_table = phase2_key_table();
            self.target_revision = 0;
            let result = self.rebuild_dirty_lines(full_stripe_tasks(Arc::clone(&snapshot), journal.token));
            // 空目标快照没有任何 task，但缓存仍必须结算到目标 revision。
            self.target_revision = journal.token.target_revision;
            return result;
        }
        self.rebuild_dirty_lines(journal_to_tasks(journal, snapshot))
    }

    /// 重建脏扫描线（PLAN Phase 2 推荐接口）。
    ///
    /// 每个任务重建其受影响扫描线（含空行销槽）与 scope 内模板；未受影响
    /// 行保持不变。多次编辑合并到最新目标 revision（调用方以最新 journal
    /// 驱动）。结果 = 与同 revision 全量扫描逐字节一致（增量正确性，退出
    /// 条件）。
    pub fn rebuild_dirty_lines(
        &mut self,
        tasks: impl IntoIterator<Item = StripeTask>,
    ) -> Result<StripeDelta, CpuBuildError> {
        let mut delta = StripeDelta::default();
        for task in tasks {
            let batch = strips::build_stripes(task)?;
            let block = batch.source.owner_block;
            // 记录重映射：任务批次 key_id → 固定 Phase 2 缓存 key_id。
            let remap = |rec_key: MergeKey| -> MergeKeyId {
                self.key_table
                    .id(rec_key)
                    .expect("Phase 2 条带只能生成固定材质键空间内的合并键")
            };
            // 行替换（含空行销槽）。
            for line in batch.lines {
                let key = LineKey::new(block, line.family, line.layer, line.row);
                // 每行记录重映射 key_id 到全局表（decode → 逻辑记录 → 全局 ID）。
                let remapped: Vec<RecordWords> = line
                    .records
                    .iter()
                    .map(|words| {
                        let rec = SurfaceRecord::decode(*words).expect("缓存行记录解码失败");
                        let mk = batch.key_table.keys[rec.key.0 as usize];
                        SurfaceRecord { key: remap(mk), ..rec }
                            .encode()
                            .expect("缓存行记录重映射失败")
                    })
                    .collect();
                if remapped.is_empty() {
                    if self.lines.remove(&key).is_some() {
                        delta.removed_lines += 1;
                    }
                } else {
                    self.lines.insert(
                        key,
                        CachedLine {
                            source: line.source,
                            records: Arc::from(remapped),
                        },
                    );
                    delta.rebuilt_lines += 1;
                }
            }
            // 模板替换：删除 scope 内旧实例 → 插入新实例（不反查 GPU 矩形）。
            // 模板键位置 = 区域局部（与 TemplateInstance.position 一致）。
            let base = block * voxel::BLOCK_SIZE as i32;
            let region_origin = block.region() * REGION_VOXELS;
            let scope_min = base + batch.template_scope.min - region_origin;
            let scope_max = base + batch.template_scope.max - region_origin;
            let before = self.templates.len();
            self.templates.retain(|k, _| {
                !(k.block == block.to_array()
                    && i32::from(k.position[0]) >= scope_min.x
                    && i32::from(k.position[0]) <= scope_max.x
                    && i32::from(k.position[1]) >= scope_min.y
                    && i32::from(k.position[1]) <= scope_max.y
                    && i32::from(k.position[2]) >= scope_min.z
                    && i32::from(k.position[2]) <= scope_max.z)
            });
            delta.removed_templates += before - self.templates.len();
            for mut t in batch.templates {
                // 模板 key_id 同样重映射到全局表。
                let mk = batch.key_table.keys[t.key.0 as usize];
                t.key = remap(mk);
                self.templates.insert(
                    TemplateKey {
                        block: block.to_array(),
                        position: [t.position[0], t.position[1], t.position[2]],
                    },
                    t,
                );
                delta.rebuilt_templates += 1;
            }
            self.target_revision = batch.source.block_revision;
        }
        delta.target_revision = self.target_revision;
        Ok(delta)
    }

    /// 区域平面表面：为区域内每个 (族, 层) 生成**完整**当前条带描述。
    ///
    /// 只含该区域（[`PlaneSource::region`] 固定）的行；行按区域局部行升序。
    /// 平面任务消费它时必须引用**完整**来源，不能只携带本次变化的段
    /// （PLAN Phase 2 工作 6）。
    pub fn plane_surfaces(&self, region: RegionKey) -> Vec<PlaneSurface> {
        let mut out: BTreeMap<(SurfaceFamily, i16), PlaneSurface> = BTreeMap::new();
        for (key, line) in &self.lines {
            if line.source.region != region {
                continue;
            }
            let entry = out.entry((key.family, key.layer)).or_insert_with(|| PlaneSurface {
                family: key.family,
                layer: key.layer,
                rows: Vec::new(),
                target_revision: self.target_revision,
            });
            entry.rows.push((key.row, line.records.to_vec()));
        }
        for entry in out.values_mut() {
            entry.rows.sort_unstable_by_key(|(row, _)| *row);
        }
        out.into_values().collect()
    }
}

/// 区域平面表面：一个 (族, 层) 平面的完整条带（Phase 3 展开输入）。
#[derive(Clone, Debug)]
pub struct PlaneSurface {
    /// 表面族。
    pub family: SurfaceFamily,
    /// 面层（区域局部）。
    pub layer: i16,
    /// 行表（区域局部行 v, 记录序列），按行升序；空行不出现。
    pub rows: Vec<(u16, Vec<RecordWords>)>,
    /// 目标版本。
    pub target_revision: u64,
}

/// 平面来源：引用完整平面当前条带的不可变段（PLAN §6.2 工作 6）。
#[derive(Clone, Debug)]
pub struct PlaneSource {
    /// 区域。
    pub region: RegionKey,
    /// 表面族。
    pub family: SurfaceFamily,
    /// 面层（区域局部）。
    pub layer: i16,
    /// 条带源段（完整平面，非本次增量）。
    pub stripe_segments: Vec<SegmentId>,
    /// 模板源段（Phase 2 模板走区块级重建，暂不打包到平面段）。
    pub template_segments: Vec<SegmentId>,
    /// 目标版本。
    pub target_revision: u64,
}

/// 把区域平面表面打包为不可变段（行表 + 记录池）并插入竞技场。
///
/// 段布局（Phase 4 GPU ABI 前定物理布局；Phase 3 展开用解包函数）：
///
/// ```text
/// [0]          header：行数 N（低 16 位）
/// [1..=N]      行表项：lo = 记录池偏移，hi = (row << 16) | count
/// [N+1..]      记录池（连续 RecordWords）
/// ```
impl StripeSourceArena<RecordWords> {
    /// 插入平面段（返回引用该段的 [`PlaneSource`]）。
    pub fn insert_plane_surface(
        &mut self,
        surface: &PlaneSurface,
        region: RegionKey,
        revision: u64,
    ) -> PlaneSource {
        let data = pack_plane_segment(surface);
        let id = self.insert(Arc::from(data), revision);
        PlaneSource {
            region,
            family: surface.family,
            layer: surface.layer,
            stripe_segments: vec![id],
            template_segments: Vec::new(),
            target_revision: revision,
        }
    }
}

/// 打包平面段（布局见 [`StripeSourceArena::insert_plane_surface`]）。
pub fn pack_plane_segment(surface: &PlaneSurface) -> Vec<RecordWords> {
    let mut out = Vec::new();
    let row_count = surface.rows.len();
    let mut offset = 1 + row_count as u32;
    out.push(RecordWords {
        lo: row_count as u32,
        hi: 0,
    });
    for (row, records) in &surface.rows {
        out.push(RecordWords {
            lo: offset,
            hi: ((*row as u32) << 16) | records.len() as u32,
        });
        offset += records.len() as u32;
    }
    for (_, records) in &surface.rows {
        out.extend_from_slice(records);
    }
    out
}

/// 解包平面段（Phase 3 平面展开 / 神谕对照使用）。
///
/// 返回 `(区域局部行 v, 记录切片)` 列表（按行升序）。布局非法（行表越界、
/// 计数和越界）返回 `None`。
pub fn unpack_plane_segment(data: &[RecordWords]) -> Option<Vec<(u16, &[RecordWords])>> {
    let row_count = data.first()?.lo as usize;
    // header + 行表。
    let table_end = 1 + row_count;
    if data.len() < table_end {
        return None;
    }
    let mut rows = Vec::with_capacity(row_count);
    for i in 0..row_count {
        let entry = data[1 + i];
        let row = (entry.hi >> 16) as u16;
        let count = (entry.hi & 0xFFFF) as usize;
        let offset = entry.lo as usize;
        let end = offset.checked_add(count)?;
        if end > data.len() {
            return None;
        }
        rows.push((row, &data[offset..end]));
    }
    Some(rows)
}

/// 把渲染脏日志变为条带任务（快照 + 令牌 + 变更集合）。
pub fn journal_to_tasks(journal: &RenderDirtyJournal, snapshot: Arc<ModelVersion>) -> Vec<StripeTask> {
    journal
        .changes
        .iter()
        .map(|c| StripeTask {
            snapshot: Arc::clone(&snapshot),
            token: journal.token,
            block: c.block,
            local_aabb: c.local_aabb,
            affected_planes: c.affected_planes.clone(),
        })
        .collect()
}

/// 全量条带任务：所有非空区块整块重建（历史淘汰 / 首次 / 版本倒退回退）。
pub fn full_stripe_tasks(snapshot: Arc<ModelVersion>, token: BuildToken) -> Vec<StripeTask> {
    let mut tasks = Vec::new();
    snapshot.for_each_block(|b, _| {
        let mut affected_planes = Vec::new();
        // 面层为**区域局部**（IR 契约）：区块区域局部体素层 + 偏移。
        let bin = b.in_region();
        for family in ALL_SURFACE_FAMILIES {
            let m = family.mapping();
            let n = m.normal_axis as usize;
            let bin_n = [bin.x, bin.y, bin.z][n] * voxel::BLOCK_SIZE as i32;
            let off = i32::from(crate::cpu::strips::is_pos_face(family));
            for layer in (bin_n + off)..=(bin_n + voxel::BLOCK_SIZE as i32 - 1 + off) {
                affected_planes.push(crate::cpu::journal::PlaneKey {
                    family,
                    layer: layer as i16,
                });
            }
        }
        tasks.push(StripeTask {
            snapshot: Arc::clone(&snapshot),
            token,
            block: b,
            local_aabb: Aabb {
                min: I3::ZERO,
                max: I3::splat(voxel::BLOCK_SIZE as i32 - 1),
            },
            affected_planes,
        });
    });
    tasks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::journal::build_render_dirty_journal;
    use voxel::{Symbol, VoxelModel};

    /// 确定性 LCG（与 voxel 测试同款）。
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

    /// 从快照全量构建缓存（对照神谕）。
    fn full_cache(snapshot: &Arc<ModelVersion>, source_id: u64) -> CpuStripeCache {
        let token = BuildToken {
            source_id,
            target_revision: snapshot.version(),
            dependency_revision: 0,
            build_epoch: 0,
        };
        let mut cache = CpuStripeCache::new();
        cache
            .rebuild_dirty_lines(full_stripe_tasks(Arc::clone(snapshot), token))
            .expect("全量条带构建");
        cache
    }

    /// 断言增量缓存与同 revision 全量缓存逐字节一致。
    fn assert_full_eq(cache: &CpuStripeCache, snapshot: &Arc<ModelVersion>, source_id: u64) {
        let full = full_cache(snapshot, source_id);
        assert_eq!(cache.lines.len(), full.lines.len(), "扫描线数不一致");
        for ((ka, la), (kb, lb)) in cache.lines.iter().zip(full.lines.iter()) {
            assert_eq!(ka, kb, "扫描线键不一致");
            assert_eq!(la.records, lb.records, "扫描线记录不一致");
        }
        assert_eq!(cache.templates, full.templates, "模板实例不一致");
        assert_eq!(cache.target_revision, full.target_revision, "目标版本不一致");
    }

    /// 随机编辑的增量条带缓存等于同 revision 全量条带扫描（退出条件）。
    #[test]
    fn incremental_stripes_equal_full_stripes() {
        let mut model = VoxelModel::empty();
        // 初始内容（版本 1）：随机散布方块（含斜坡/角）。
        {
            let mut e = model.begin_edit();
            let mut lcg = Lcg(0x1234_5678);
            for _ in 0..80 {
                let v = I3::new(
                    (lcg.next() % 128) as i32,
                    (lcg.next() % 64) as i32,
                    (lcg.next() % 64) as i32,
                );
                let shape = [1u8, 1, 1, 2, 10, 18][(lcg.next() % 6) as usize];
                e.set(v, sym(shape, 5)).unwrap();
            }
            e.publish();
        }
        let mut cache = full_cache(&model.snapshot(), 1);
        assert_full_eq(&cache, &model.snapshot(), 1);

        // 多轮随机编辑：增量 vs 全量（覆盖添加/删除/材质变化）。
        let mut prev = model.snapshot();
        let mut lcg = Lcg(0xDEAD_BEEF);
        for _round in 0..5 {
            {
                let mut e = model.begin_edit();
                for _ in 0..10 {
                    let v = I3::new(
                        (lcg.next() % 128) as i32,
                        (lcg.next() % 64) as i32,
                        (lcg.next() % 64) as i32,
                    );
                    e.set(v, sym(1, 5 + (lcg.next() % 3) as u8)).unwrap();
                }
                for _ in 0..5 {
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
            let tasks = journal_to_tasks(&journal, Arc::clone(&vn));
            cache
                .rebuild_dirty_lines(tasks)
                .expect("增量条带重建");
            assert_full_eq(&cache, &vn, 1);
            prev = vn;
        }
    }

    /// 整块清空（whole_block 逃逸阀）：增量重建后该区块行全部销空。
    #[test]
    fn clear_block_evicts_all_lines() {
        let mut model = VoxelModel::empty();
        {
            let mut e = model.begin_edit();
            e.fill(I3::new(0, 0, 0), I3::new(95, 31, 31), sym(1, 5)).unwrap();
            e.publish();
        }
        let prev = model.snapshot();
        let mut cache = full_cache(&prev, 1);
        assert!(!cache.lines.is_empty());
        // 整块清空 (0,0,0)。
        {
            let mut e = model.begin_edit();
            e.clear_block(I3::ZERO).unwrap();
            e.publish();
        }
        let vn = model.snapshot();
        let journal = build_render_dirty_journal(&model, Some(&prev), Arc::clone(&vn), 1);
        let tasks = journal_to_tasks(&journal, Arc::clone(&vn));
        cache
            .rebuild_dirty_lines(tasks)
            .expect("整块清空增量重建");
        assert_full_eq(&cache, &vn, 1);
        // 区块 (0,0,0) 的行应全部销空（增量与全量一致）。
        let block_key = I3::ZERO.to_array();
        assert!(
            cache.lines.iter().all(|(k, _)| k.block != block_key),
            "清空区块的行应全部删除"
        );
    }

    /// 当历史日志被淘汰时，目标快照中已删除的区块没有局部任务可销行；
    /// rebuild_journal 必须走 full_rebuild，先清空旧缓存再重建。
    #[test]
    fn history_eviction_full_rebuild_removes_deleted_block_lines() {
        let mut model = VoxelModel::with_history_capacity(1);
        // v1：两个相邻实心区块 + 一个不参与后续编辑的远端区块。
        {
            let mut e = model.begin_edit();
            e.fill(I3::ZERO, I3::new(63, 31, 31), sym(1, 5)).unwrap();
            e.set_block_uniform(I3::new(3, 0, 0), sym(1, 5)).unwrap();
            e.publish();
        }
        let v1 = model.snapshot();
        let mut cache = full_cache(&v1, 1);
        assert!(cache.lines.keys().any(|k| k.block == I3::new(1, 0, 0).to_array()));
        assert!(cache.lines.keys().any(|k| k.block == I3::new(3, 0, 0).to_array()));

        // v2：删除区块 (1,0,0)。
        {
            let mut e = model.begin_edit();
            e.clear_block(I3::new(1, 0, 0)).unwrap();
            e.publish();
        }
        // v3：修改剩余区块，使容量 1 的日志淘汰 v2。
        {
            let mut e = model.begin_edit();
            e.set(I3::new(1, 1, 1), sym(1, 6)).unwrap();
            e.publish();
        }
        let v3 = model.snapshot();
        let journal = build_render_dirty_journal(&model, Some(&v1), Arc::clone(&v3), 1);
        assert!(journal.full_rebuild, "历史淘汰必须强制全量缓存重建");
        cache
            .rebuild_journal(&journal, Arc::clone(&v3))
            .expect("历史淘汰全量重建");
        assert_full_eq(&cache, &v3, 1);
        assert!(
            cache.lines.keys().all(|k| k.block != I3::new(1, 0, 0).to_array()),
            "已删除区块的旧条带不得在历史淘汰后残留"
        );
        assert!(
            cache.lines.keys().any(|k| k.block == I3::new(3, 0, 0).to_array()),
            "全量回退必须重建目标快照中未变化的区块"
        );
    }

    /// 平面段打包/解包 round-trip（行表 + 记录池）。
    #[test]
    fn plane_segment_pack_unpack_roundtrip() {
        use voxel::surface_ir::codec::{MergeKeyId, SurfaceRecord};
        use voxel::surface_ir::family::SurfaceFamily;
        let rec = |row: u16, start: u16, width: u16| -> RecordWords {
            SurfaceRecord {
                family: SurfaceFamily::PosY,
                layer: 32,
                row,
                start,
                width,
                height: 1,
                key: MergeKeyId(0),
            }
            .encode()
            .unwrap()
        };
        let surface = PlaneSurface {
            family: SurfaceFamily::PosY,
            layer: 32,
            rows: vec![
                (0, vec![rec(0, 0, 16), rec(0, 16, 16)]),
                (7, vec![rec(7, 32, 32)]),
                (31, vec![]),
            ],
            target_revision: 3,
        };
        let data = pack_plane_segment(&surface);
        let rows = unpack_plane_segment(&data).expect("解包");
        assert_eq!(rows.len(), 3, "行数 round-trip");
        assert_eq!(rows[0].0, 0);
        assert_eq!(rows[0].1.len(), 2);
        assert_eq!(rows[1].0, 7);
        assert_eq!(rows[1].1.len(), 1);
        assert_eq!(rows[2].0, 31);
        assert_eq!(rows[2].1.len(), 0);
        // 记录内容逐字一致。
        assert_eq!(rows[0].1[0], rec(0, 0, 16));
        assert_eq!(rows[1].1[0], rec(7, 32, 32));
        // 非法布局拒绝。
        assert!(unpack_plane_segment(&[]).is_none());
        assert!(unpack_plane_segment(&[RecordWords { lo: 5, hi: 0 }]).is_none());
    }
}
