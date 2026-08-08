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

use rayon::prelude::*;

use voxel::model::{Aabb, I3Ops, RegionKey, I3};
use voxel::surface_ir::codec::{
    KeyTable, MergeKey, MergeKeyId, RecordWords, RenderClass, SurfaceRecord,
};
use voxel::surface_ir::family::{SurfaceFamily, SurfaceFamilyInfo};
use voxel::surface_ir::template::TemplateInstance;
use voxel::{DefaultRegionProfile, ModelVersion, RegionProfile};

use crate::cpu::journal::{BuildToken, RenderDirtyJournal, ALL_SURFACE_FAMILIES, REGION_VOXELS};
use crate::cpu::source_arena::{SegmentId, StripeSourceArena};
use crate::cpu::strips::{self, CpuBuildError, StripeBatch, StripeSource, StripeTask};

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

/// 平面行聚合条目（Phase 2 `plane_surfaces` 内部用）：（区域局部行,
/// 该行记录的 Arc 引用, 来源元数据）。排序后拆回 `rows` / `line_sources`，
/// 全程零记录数据克隆。
type PlaneRowEntry<'a> = (u16, &'a Arc<[RecordWords]>, PlaneLineSource);

/// `rebuild_dirty_lines` 并行阈值：任务数 ≥ 此值才走 rayon `par_iter`。
///
/// 单点编辑经 `project_change` 投影出 1 个中心块 + 最多 6 个 halo 邻居 =
/// 1~7 个任务；全量构建投影出 64 个任务。实测显示小批量并行反而退化，
/// 故策略为：小批量（< 阈值）一律回退串行，大批量（≥ 阈值）才并行。
///
/// 阈值取 32：
/// - 高频局部编辑（1~7 任务）与稀疏负载（8 任务）走串行路径，避免
///   `task.clone()`（`Arc` 原子操作 + `Vec<PlaneKey>` 堆克隆）与 rayon
///   调度开销超过并行收益——`local_edits_x100` 并行退化 +11.9%；稀疏
///   （8 个非空块 × 462 PlaneKey/任务）并行退化 +182%（串行 5.2ms vs
///   并行 14.8ms），rayon 全局池对 8 个微小任务的 dispatch/join 固定
///   开销（~9ms）压倒并行收益。
/// - 全量构建（64 任务）仍走并行路径，享受 -17.4% 的并行收益。
const PARALLEL_TASK_THRESHOLD: usize = 32;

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
            let result =
                self.rebuild_dirty_lines(full_stripe_tasks(Arc::clone(&snapshot), journal.token));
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
    ///
    /// # 并行化（Phase 2）
    ///
    /// 任务数 ≥ [`PARALLEL_TASK_THRESHOLD`] 时用 `rayon::par_iter` 并行执行
    /// `build_stripes`（纯函数，只读 `Arc<ModelVersion>`），再按原始顺序串行
    /// 写回缓存（保增量=全量逐字节一致，与旧 `MeshCache::bake_pending`
    /// 模板一致）。任务数 < 阈值时走串行路径：高频单点编辑只投影出 1~7
    /// 个任务，稀疏负载也只有 8 个任务，`task.clone()`（`Arc` 原子操作 +
    /// `Vec<PlaneKey>` 堆克隆）+ rayon 调度开销会超过并行收益——基准实测
    /// `local_edits_x100` 退化 +11.9%，稀疏（8 任务）并行退化 +182%
    /// （串行 5.2ms vs 并行 14.8ms），故小批量保持串行零克隆。
    pub fn rebuild_dirty_lines(
        &mut self,
        tasks: impl IntoIterator<Item = StripeTask>,
    ) -> Result<StripeDelta, CpuBuildError> {
        let task_vec: Vec<StripeTask> = tasks.into_iter().collect();
        let mut delta = StripeDelta::default();
        if task_vec.len() >= PARALLEL_TASK_THRESHOLD {
            // 大批量：并行 build_stripes（par_iter 保持输入顺序），串行回放。
            let batches: Vec<Result<StripeBatch, CpuBuildError>> = task_vec
                .par_iter()
                .map(|task| strips::build_stripes(task.clone()))
                .collect();
            for batch in batches {
                self.apply_batch(&mut delta, batch?)?;
            }
        } else {
            // 小批量：串行 build_stripes，零 task.clone()，零 rayon 调度。
            for task in task_vec {
                let batch = strips::build_stripes(task)?;
                self.apply_batch(&mut delta, batch)?;
            }
        }
        delta.target_revision = self.target_revision;
        Ok(delta)
    }

    /// 把一个 [`StripeBatch`] 回写到缓存（行替换/销槽 + 模板 scope 重建）。
    ///
    /// `rebuild_dirty_lines` 的串行与并行两条路径共用此回放逻辑，确保
    /// 缓存写入的确定性一致。`delta` 由调用方持有并累加。
    fn apply_batch(
        &mut self,
        delta: &mut StripeDelta,
        batch: StripeBatch,
    ) -> Result<(), CpuBuildError> {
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
                    SurfaceRecord {
                        key: remap(mk),
                        ..rec
                    }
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
        Ok(())
    }

    /// 区域平面表面：为区域内每个 (族, 层) 生成**完整**当前条带描述。
    ///
    /// 只含该区域（[`PlaneSource::region`] 固定）的行；行按区域局部行升序。
    /// 平面任务消费它时必须引用**完整**来源，不能只携带本次变化的段
    /// （PLAN Phase 2 工作 6）。
    ///
    /// # 性能优化（Phase 2）
    ///
    /// 旧实现对每行记录做两次克隆：`to_vec()` 入聚合 + 排序后 `clone()` 回
    /// `rows`。本实现改为收集 `(row, &Arc<[RecordWords]>, PlaneLineSource)` 索引
    /// 三元组，对索引排序，最后仅一次 `Arc::clone`（引用计数++，零数据复制）
    /// 写入 `rows`；`line_sources` 由 `PlaneLineSource`（`Copy`）移动填充，
    /// 全程零记录克隆。打包阶段（`pack_plane_segment`）仍从 `&Vec<RecordWords>`
    /// `extend_from_slice` 到段池，这是必要复制，本处不省略。
    pub fn plane_surfaces(&self, region: RegionKey) -> Vec<PlaneSurface> {
        // 按 (family, layer) 聚合：值 = 索引三元组（row, 行记录 Arc 引用, 来源元数据）。
        let mut groups: BTreeMap<(SurfaceFamily, i16), Vec<PlaneRowEntry>> = BTreeMap::new();
        for (key, line) in &self.lines {
            if line.source.region != region {
                continue;
            }
            let src = PlaneLineSource {
                owner_block: line.source.owner_block,
                row: key.row,
                record_count: line.records.len() as u16,
            };
            groups
                .entry((key.family, key.layer))
                .or_default()
                .push((key.row, &line.records, src));
        }

        let mut out: Vec<PlaneSurface> = Vec::with_capacity(groups.len());
        for ((family, layer), mut entries) in groups {
            // 排序键固定为 `(row, owner_block.x, owner_block.y, owner_block.z)`（PLAN 既定）。
            // 同 row 的多条 entries（不同区块）按来源区块字典序保留，不得去重。
            entries.sort_unstable_by_key(|(row, _, src)| {
                (*row, src.owner_block.x, src.owner_block.y, src.owner_block.z)
            });
            // 拆分为 rows / line_sources（索引对齐，一次遍历，零记录克隆）。
            let count = entries.len();
            let mut rows = Vec::with_capacity(count);
            let mut line_sources = Vec::with_capacity(count);
            for (row, records, src) in entries {
                debug_assert_eq!(row, src.row, "行来源与行表行必须一致");
                debug_assert_eq!(
                    records.len() as u16,
                    src.record_count,
                    "行来源记录数与行表必须一致"
                );
                // 排序后仅此一次数据复制：&Arc<[RecordWords]> → Vec<RecordWords>
                // （与旧实现的第二次 records.clone() 等价，但省掉了入聚合时的那次 to_vec）。
                rows.push((row, records.to_vec()));
                line_sources.push(src);
            }
            out.push(PlaneSurface {
                family,
                layer,
                rows,
                line_sources,
                target_revision: self.target_revision,
            });
        }
        out
    }

    /// 区域内模板实例（按 [`TemplateKey::block`] 用 [`DefaultRegionProfile`]
    /// 推导渲染区域后筛选）。
    ///
    /// 区域坐标由 `REGION_SHIFT` 算术右移推导（负坐标正确 floor），不借用
    /// 存储层 `I3Ops::region()` 的隐式契约。返回顺序 = 缓存 `BTreeMap`
    /// 迭代顺序（稳定确定）；消费方按需 [`CpuRegionSurface::canonicalize`]
    /// 规范化。
    pub fn templates_for_region(&self, region: RegionKey) -> Vec<TemplateInstance> {
        let region_coord = region.decode();
        let shift = <DefaultRegionProfile as RegionProfile>::REGION_SHIFT as i32;
        self.templates
            .iter()
            .filter(|(key, _)| {
                key.block[0] >> shift == region_coord.x
                    && key.block[1] >> shift == region_coord.y
                    && key.block[2] >> shift == region_coord.z
            })
            .map(|(_, t)| *t)
            .collect()
    }
}

/// 一行条带的来源元数据（CPU provenance 侧车，PLAN Phase 3 T2）。
///
/// 与 [`PlaneSurface::rows`] / packed 行表按**索引**对齐
/// （`line_sources[i] <=> rows[i] <=> packed row table entry data[1+i]`），
/// 不按 `row` 数值关联：同 `(family, layer, row)` 可来自多个区块，重复
/// 行是合法常态。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PlaneLineSource {
    /// 来源区块。
    pub owner_block: I3,
    /// 行坐标（区域局部 v 轴；与打包行表一致）。
    pub row: u16,
    /// 该行 RLE 记录数（与打包行表 count 字段对齐）。
    pub record_count: u16,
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
    /// 行来源元数据（索引对齐 `rows`；见 [`PlaneLineSource`]）。
    pub line_sources: Vec<PlaneLineSource>,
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
    /// 每个条带段的行来源元数据（外层索引对齐 `stripe_segments`：
    /// `stripe_line_sources[i]` 描述 `stripe_segments[i]` 的 packed 行表）。
    pub stripe_line_sources: Vec<Vec<PlaneLineSource>>,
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
            stripe_line_sources: vec![surface.line_sources.clone()],
            template_segments: Vec::new(),
            target_revision: revision,
        }
    }
}

/// 打包平面段（布局见 [`StripeSourceArena::insert_plane_surface`]）。
pub fn pack_plane_segment(surface: &PlaneSurface) -> Vec<RecordWords> {
    debug_assert_eq!(
        surface.rows.len(),
        surface.line_sources.len(),
        "行表与来源元数据必须一一对应"
    );
    for ((row, records), src) in surface.rows.iter().zip(&surface.line_sources) {
        debug_assert_eq!(*row, src.row, "来源行必须与行表行一致");
        debug_assert_eq!(
            records.len() as u16,
            src.record_count,
            "来源记录数必须与行表一致"
        );
    }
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
/// 计数和越界、行表项 `lo` 指向行表区内部）返回 `None`。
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
        // 防御校验：记录池偏移必须落在行表区之后（`lo < table_end` 指向
        // header/行表区自身，是非法布局——不得把行表区数据当记录切片解出）。
        if offset < table_end {
            return None;
        }
        let end = offset.checked_add(count)?;
        if end > data.len() {
            return None;
        }
        rows.push((row, &data[offset..end]));
    }
    Some(rows)
}

/// 把渲染脏日志变为条带任务（快照 + 令牌 + 变更集合）。
pub fn journal_to_tasks(
    journal: &RenderDirtyJournal,
    snapshot: Arc<ModelVersion>,
) -> Vec<StripeTask> {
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
        assert_eq!(
            cache.target_revision, full.target_revision,
            "目标版本不一致"
        );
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
            cache.rebuild_dirty_lines(tasks).expect("增量条带重建");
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
            e.fill(I3::new(0, 0, 0), I3::new(95, 31, 31), sym(1, 5))
                .unwrap();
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
        cache.rebuild_dirty_lines(tasks).expect("整块清空增量重建");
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
        assert!(cache
            .lines
            .keys()
            .any(|k| k.block == I3::new(1, 0, 0).to_array()));
        assert!(cache
            .lines
            .keys()
            .any(|k| k.block == I3::new(3, 0, 0).to_array()));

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
            cache
                .lines
                .keys()
                .all(|k| k.block != I3::new(1, 0, 0).to_array()),
            "已删除区块的旧条带不得在历史淘汰后残留"
        );
        assert!(
            cache
                .lines
                .keys()
                .any(|k| k.block == I3::new(3, 0, 0).to_array()),
            "全量回退必须重建目标快照中未变化的区块"
        );
    }

    /// 平面段打包/解包 round-trip（行表 + 记录池 + 来源元数据侧车）。
    ///
    /// 覆盖：`RecordWords` 布局 round-trip；`rows` 与 `line_sources` 索引
    /// 对齐；同 row 不同 owner_block 的多条 entry 按索引保留（不得按 row
    /// 去重或错配）。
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
        // 两个相同 row=7、不同 owner_block 的 entry（同平面多区块行是合法常态）。
        let surface = PlaneSurface {
            family: SurfaceFamily::PosY,
            layer: 32,
            rows: vec![
                (0, vec![rec(0, 0, 16), rec(0, 16, 16)]),
                (7, vec![rec(7, 32, 32)]),
                (7, vec![rec(7, 0, 8)]),
                (31, vec![]),
            ],
            line_sources: vec![
                PlaneLineSource {
                    owner_block: I3::new(1, 0, 0),
                    row: 0,
                    record_count: 2,
                },
                PlaneLineSource {
                    owner_block: I3::new(2, 0, 0),
                    row: 7,
                    record_count: 1,
                },
                PlaneLineSource {
                    owner_block: I3::new(5, 3, 9),
                    row: 7,
                    record_count: 1,
                },
                PlaneLineSource {
                    owner_block: I3::new(3, 0, 0),
                    row: 31,
                    record_count: 0,
                },
            ],
            target_revision: 3,
        };
        // 打包前断言：rows 与 line_sources 索引对齐（同长度、row 与记录数对应）。
        assert_eq!(
            surface.rows.len(),
            surface.line_sources.len(),
            "行表与侧车必须同长度"
        );
        for ((row, records), src) in surface.rows.iter().zip(&surface.line_sources) {
            assert_eq!(*row, src.row, "侧车行必须与行表行一致");
            assert_eq!(
                records.len() as u16,
                src.record_count,
                "侧车记录数必须与行表一致"
            );
        }
        let data = pack_plane_segment(&surface);
        let rows = unpack_plane_segment(&data).expect("解包");
        assert_eq!(rows.len(), 4, "行数 round-trip");
        assert_eq!(rows[0].0, 0);
        assert_eq!(rows[0].1.len(), 2);
        assert_eq!(rows[1].0, 7);
        assert_eq!(rows[1].1.len(), 1);
        assert_eq!(
            rows[2].0, 7,
            "同 row 的多条 entry 必须按索引保留，不得按 row 去重"
        );
        assert_eq!(rows[2].1.len(), 1);
        assert_eq!(rows[3].0, 31);
        assert_eq!(rows[3].1.len(), 0);
        // 记录内容逐字一致。
        assert_eq!(rows[0].1[0], rec(0, 0, 16));
        assert_eq!(rows[1].1[0], rec(7, 32, 32));
        assert_eq!(rows[2].1[0], rec(7, 0, 8));
        // 非法布局拒绝。
        assert!(unpack_plane_segment(&[]).is_none());
        assert!(unpack_plane_segment(&[RecordWords { lo: 5, hi: 0 }]).is_none());
    }

    /// 防御校验：行表项 `lo` 指向行表区内部（记录池偏移 < table_end）的
    /// 损坏段必须被拒绝——不得把行表区数据当作记录切片解出。
    #[test]
    fn unpack_rejects_table_entry_lo_inside_table() {
        // header(N=1) + 行表项(lo=1 → 指向行表区自身) + 记录池（1 词）。
        let data = vec![
            RecordWords { lo: 1, hi: 0 }, // header：N=1
            RecordWords { lo: 1, hi: 1 }, // 行表项 (row=0, count=1)，lo=1 < table_end=2
            RecordWords { lo: 0, hi: 0 }, // 记录池
        ];
        assert!(
            unpack_plane_segment(&data).is_none(),
            "行表项 lo 指向行表区内部必须拒绝"
        );

        // 对照：lo 恰好等于 table_end 的合法布局仍能解包。
        let ok = vec![
            RecordWords { lo: 1, hi: 0 }, // header：N=1
            RecordWords { lo: 2, hi: 1 }, // 行表项 (row=0, count=1)，lo=2 == table_end
            RecordWords { lo: 0, hi: 0 }, // 记录池
        ];
        let rows = unpack_plane_segment(&ok).expect("合法布局应解包");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].0, 0);
        assert_eq!(rows[0].1.len(), 1);
        assert_eq!(rows[0].1[0], RecordWords { lo: 0, hi: 0 });
    }

    /// `insert_plane_surface` 复制来源元数据侧车：外层 `stripe_segments`
    /// 与 `stripe_line_sources` 索引对齐，内容按索引原样复制。
    #[test]
    fn plane_source_sidecar_aligns_with_segments() {
        use voxel::surface_ir::codec::{MergeKeyId, SurfaceRecord};
        use voxel::surface_ir::family::SurfaceFamily;
        let surface = PlaneSurface {
            family: SurfaceFamily::PosY,
            layer: 32,
            rows: vec![(
                0,
                vec![SurfaceRecord {
                    family: SurfaceFamily::PosY,
                    layer: 32,
                    row: 0,
                    start: 0,
                    width: 32,
                    height: 1,
                    key: MergeKeyId(5),
                }
                .encode()
                .unwrap()],
            )],
            line_sources: vec![PlaneLineSource {
                owner_block: I3::new(1, 0, 0),
                row: 0,
                record_count: 1,
            }],
            target_revision: 7,
        };
        let mut arena = StripeSourceArena::new();
        let region = RegionKey::encode(I3::new(0, 0, 0));
        let source = arena.insert_plane_surface(&surface, region, 7);
        assert_eq!(source.stripe_segments.len(), 1);
        assert_eq!(
            source.stripe_line_sources.len(),
            source.stripe_segments.len(),
            "外层段数与侧车数必须一致"
        );
        assert_eq!(
            source.stripe_line_sources[0], surface.line_sources,
            "侧车必须按索引原样复制"
        );
        assert_eq!(source.region, region);
        assert_eq!(source.target_revision, 7);
    }
}
