//! 平面级增量矩形缓存（PLAN §7.3 契约）。
//!
//! [`CpuRectCache`] 按 `(merge_region, family, layer)` 缓存每个平面的完整
//! 矩形与模板，消费 [`crate::cpu::journal::RenderDirtyJournal`]：
//!
//! - **全量重建**（`full_rebuild` 或缓存为空）：清空后按
//!   [`voxel::ModelVersion::for_each_block`] 枚举全部非空区块 × 14 族平面
//!   投影，逐 `(merge_region, family, layer)` 平面完整构建；
//! - **增量重建**：journal `changes` → [`crate::cpu::rect_builder::build_rects`]
//!   按区块任务构建 → 按 [`RectPlaneKey`] 替换/销槽（空 rects 且无 templates
//!   的平面删除）。**受影响平面采用完整重建**（键矩阵覆盖整个 merge 区域），
//!   因此增量结果与全量结果逐平面一致（测试锁定）；
//! - **键表重映射**：重建收集阶段把批次局部键表
//!   （[`RectBuildBatch::key_table`]）还原为 [`MergeKey`] 累积成全局键集，
//!   统一 [`KeyTable::canonicalize`] 后把每个平面记录的 `key_id` 重编码为
//!   全局 ID 再入库（先还原、再重编码、后入库）——缓存内 `key_id` 始终处于
//!   `self.key_table` 索引空间（跨批次一致性；与 v1 固定 256 材质键空间的
//!   差异见 `rect_builder` 模块文档）；
//! - **提交原子性**：`BuildToken` 全字段匹配才提交（source_id / dependency
//!   revision / build_epoch），不匹配返回 [`RectBuildError::TokenMismatch`]，
//!   不部分提交。
//!
//! 结算输出 [`CpuRectCache::region_surface`] 按 `family → layer → row → start →
//! key` 排序（[`voxel::surface_ir::region::CpuRegionSurface::canonicalize`]），
//! 供与全量 oracle 逐字节对照。

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use voxel::model::{I3, RegionKey};
use voxel::surface_ir::codec::{KeyTable, MergeKey, SurfaceRecord};
use voxel::surface_ir::region::{CpuFaceGeometry, CpuRegionFace, CpuRegionSurface};
use voxel::surface_ir::template::TemplateInstance;
use voxel::{Aabb, MergeProfile, ModelVersion};

use crate::cpu::journal::{ALL_SURFACE_FAMILIES, PlaneKey, RenderDirtyJournal};
use crate::cpu::rect_builder::{
    RectBuildError, RectBuildTask, RectPlaneKey, block_plane_layers, build_rects,
};

/// 缓存平面：一个 `(merge_region, family, layer)` 平面的完整当前描述。
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CachedRectPlane {
    /// 完整格面矩形（`key` 为缓存 [`CpuRectCache::key_table`] 的 ID）。
    pub rects: Vec<SurfaceRecord>,
    /// 模板实例（`key` 同为缓存键表 ID）。
    pub templates: Vec<TemplateInstance>,
    /// 该平面最后一次变化对应的目标版本号。
    pub source_revision: u64,
}

/// 重建差异统计（诊断/调试；不影响结果语义）。
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct RectDelta {
    /// 本次重建/替换的平面数。
    pub rebuilt_planes: usize,
    /// 本次删除的平面数（重建后为空平面销槽）。
    pub removed_planes: usize,
    /// 本次产出的矩形总数。
    pub rect_count: usize,
    /// 本次产出的模板总数。
    pub template_count: usize,
}

/// 平面级矩形缓存。
#[derive(Clone, Debug)]
pub struct CpuRectCache {
    /// 平面缓存（`RectPlaneKey` 字典序；`BTreeMap` 迭代确定）。
    pub planes: BTreeMap<RectPlaneKey, CachedRectPlane>,
    /// 全量规范合并键表（`[MergeKeyId]` 的权威解释；每次提交后重映射）。
    pub key_table: KeyTable,
    /// 目标版本（本缓存呈现的模型版本）。
    pub target_revision: u64,
    /// 运行期合并 profile。
    pub profile: MergeProfile,
    /// 来源仓库 ID（首次提交建立；用于 BuildToken 匹配）。
    source_id: Option<u64>,
    /// 构建纪元（连续编辑合并时递增；Phase 2 固定 0）。
    last_epoch: u64,
}

impl CpuRectCache {
    /// 新建空缓存（未建立来源；首次提交接受任意 token）。
    pub fn new(profile: MergeProfile) -> Self {
        Self {
            planes: BTreeMap::new(),
            key_table: KeyTable::default(),
            target_revision: 0,
            profile,
            source_id: None,
            last_epoch: 0,
        }
    }

    /// 按 dirty journal 重建（PLAN §7.3 推荐接口）。
    ///
    /// 提交条件（全部满足才提交，否则返回
    /// [`RectBuildError::TokenMismatch`] 且**不修改任何缓存字段**）：
    /// - 缓存已建立来源时 `journal.token.source_id` 必须一致；
    /// - `journal.token.build_epoch` 必须一致；
    /// - `journal.token.dependency_revision` 必须 == 当前 `target_revision`。
    ///
    /// 空 journal（无变化）直接返回零差异（不重建）。
    pub fn rebuild_journal(
        &mut self,
        journal: &RenderDirtyJournal,
        snapshot: &Arc<ModelVersion>,
    ) -> Result<RectDelta, RectBuildError> {
        self.check_token(journal)?;
        if journal.is_empty() {
            return Ok(RectDelta::default());
        }
        let delta = if journal.full_rebuild || self.planes.is_empty() {
            self.rebuild_full(journal, snapshot)?
        } else {
            self.rebuild_incremental(journal, snapshot)?
        };
        // 提交（原子：前面的错误路径不触达这里）。重建路径已在入库前完成
        // 键表重编码（缓存内 `key_id` 始终处于 `self.key_table` 索引空间）。
        self.target_revision = journal.token.target_revision;
        self.source_id = Some(journal.token.source_id);
        self.last_epoch = journal.token.build_epoch;
        Ok(delta)
    }

    /// BuildToken 提交前检查（逐字段；不匹配拒绝提交）。
    fn check_token(&self, journal: &RenderDirtyJournal) -> Result<(), RectBuildError> {
        let journal_token = journal.token;
        let mismatch = |cache_source_id: Option<u64>, cache_target_revision: u64| {
            RectBuildError::TokenMismatch {
                journal: journal_token,
                cache_source_id,
                cache_target_revision,
            }
        };
        if let Some(sid) = self.source_id
            && journal_token.source_id != sid
        {
            return Err(mismatch(Some(sid), self.target_revision));
        }
        if self.last_epoch != journal_token.build_epoch {
            return Err(mismatch(self.source_id, self.target_revision));
        }
        if self.source_id.is_some() && journal_token.dependency_revision != self.target_revision {
            return Err(mismatch(self.source_id, self.target_revision));
        }
        Ok(())
    }

    /// 全量重建：清空现有平面，按非空区块 × 14 族投影逐 merge 区域构建。
    ///
    /// 同一 `(merge_region, family, layer)` 平面可能由该区域多个区块任务产出
    /// （内容相同——键矩阵覆盖整个 merge 区域），直接替换即可。
    ///
    /// **键表索引空间契约**：批次产出的 `key_id` 引用各自
    /// [`RectBuildBatch::key_table`]（批次局部 ID 空间），不能直接入库——本
    /// 函数在收集阶段用批次局部键表把每条记录还原为 [`MergeKey`] 累积成全局
    /// 键集，全部区域处理完后统一 [`KeyTable::canonicalize`]，再把每个平面
    /// 记录的 `key_id` 重编码为全局 ID 后插入缓存（先还原、再重编码、后
    /// 入库）。缓存内 `key_id` 因此始终处于 `self.key_table` 索引空间。
    fn rebuild_full(
        &mut self,
        journal: &RenderDirtyJournal,
        snapshot: &Arc<ModelVersion>,
    ) -> Result<RectDelta, RectBuildError> {
        // 按 merge 区域分组非空区块（键用 `[i32; 3]`：glam `I3` 不实现 `Ord`）。
        let mut regions: BTreeMap<[i32; 3], Vec<I3>> = BTreeMap::new();
        snapshot.for_each_block(|b, _| {
            let r = (b >> I3::splat(self.profile.region_shift() as i32)).to_array();
            regions.entry(r).or_default().push(b);
        });
        // 收集阶段：批次产出保持局部 `key_id`，同时用批次局部键表还原
        // MergeKey 累积到全局键集；入库前统一重编码（键索引空间对齐）。
        let mut pending: Vec<(RectPlaneKey, CachedRectPlane, KeyTable)> = Vec::new();
        let mut all_keys: Vec<MergeKey> = Vec::new();
        let mut delta = RectDelta::default();
        for (_, blocks) in regions {
            // 该区域全部平面（14 族整块投影，去重）。
            let mut plane_set: BTreeSet<PlaneKey> = BTreeSet::new();
            for b in &blocks {
                for family in ALL_SURFACE_FAMILIES {
                    for layer in block_plane_layers(*b, family) {
                        plane_set.insert(PlaneKey { family, layer });
                    }
                }
            }
            let representative = blocks[0];
            let task = RectBuildTask {
                snapshot: Arc::clone(snapshot),
                token: journal.token,
                profile: self.profile,
                block: representative,
                local_aabb: whole_block_aabb(),
                affected_planes: plane_set.into_iter().collect(),
                covered: smallvec::smallvec![],
            };
            let batch = build_rects(task)?;
            let batch_table = batch.key_table;
            for plane in batch.planes {
                for rec in &plane.rects {
                    all_keys.push(batch_table.keys[rec.key.0 as usize]);
                }
                for t in &plane.templates {
                    all_keys.push(batch_table.keys[t.key.0 as usize]);
                }
                pending.push((
                    plane.plane,
                    CachedRectPlane {
                        rects: plane.rects,
                        templates: plane.templates,
                        source_revision: journal.token.target_revision,
                    },
                    batch_table.clone(),
                ));
            }
        }
        // 统一规范键表 → 重编码 → 入库（「先还原、再重编码、后入库」）。
        let new_table = KeyTable::canonicalize(all_keys);
        let mut new_planes: BTreeMap<RectPlaneKey, CachedRectPlane> = BTreeMap::new();
        for (plane_key, mut cached, batch_table) in pending {
            reencode_records(
                &mut cached.rects,
                &mut cached.templates,
                &batch_table,
                &new_table,
            );
            new_planes.insert(plane_key, cached);
        }
        delta.rebuilt_planes = new_planes.len();
        delta.rect_count = new_planes.values().map(|p| p.rects.len()).sum();
        delta.template_count = new_planes.values().map(|p| p.templates.len()).sum();
        self.planes = new_planes;
        self.key_table = new_table;
        Ok(delta)
    }

    /// 增量重建：journal changes → 区块任务 → 按平面替换/销槽。
    ///
    /// 同一 `(merge_region, family, layer)` 平面可能由多个区块任务产出（各自
    /// 完整构建该平面，内容相同），后到覆盖。空平面（无 rects 无 templates）
    /// 删除缓存行。
    ///
    /// 键表索引空间契约与 [`Self::rebuild_full`] 相同：批次产出保持局部
    /// `key_id`，全局键集 = 保留旧平面键（经当前缓存键表还原）+ 本批次产出
    /// 键（经各自批次局部键表还原），统一 `canonicalize` 后重编码全部记录再
    /// 入库。
    fn rebuild_incremental(
        &mut self,
        journal: &RenderDirtyJournal,
        snapshot: &Arc<ModelVersion>,
    ) -> Result<RectDelta, RectBuildError> {
        let mut delta = RectDelta::default();
        // 收集阶段：批次产出保持局部 `key_id` + 各自批次局部键表；空平面销槽
        // 记录键（旧缓存行立即删除，键不进入全局键集）。
        let mut pending: Vec<(RectPlaneKey, CachedRectPlane, KeyTable)> = Vec::new();
        let mut removed: BTreeSet<RectPlaneKey> = BTreeSet::new();
        for change in &journal.changes {
            let task = RectBuildTask {
                snapshot: Arc::clone(snapshot),
                token: journal.token,
                profile: self.profile,
                block: change.block,
                local_aabb: change.local_aabb,
                affected_planes: change.affected_planes.clone(),
                covered: smallvec::smallvec![],
            };
            let batch = build_rects(task)?;
            let batch_table = batch.key_table;
            for plane in batch.planes {
                delta.rebuilt_planes += 1;
                if plane.rects.is_empty() && plane.templates.is_empty() {
                    removed.insert(plane.plane);
                    if self.planes.remove(&plane.plane).is_some() {
                        delta.removed_planes += 1;
                    }
                } else {
                    delta.rect_count += plane.rects.len();
                    delta.template_count += plane.templates.len();
                    pending.push((
                        plane.plane,
                        CachedRectPlane {
                            rects: plane.rects,
                            templates: plane.templates,
                            source_revision: journal.token.target_revision,
                        },
                        batch_table.clone(),
                    ));
                }
            }
        }
        // 全局键集：保留旧平面键 + 本批次产出键（先还原 MergeKey）。
        let pending_keys: BTreeSet<RectPlaneKey> = pending.iter().map(|(k, _, _)| *k).collect();
        let mut all_keys: Vec<MergeKey> = Vec::new();
        for (plane_key, plane) in &self.planes {
            if pending_keys.contains(plane_key) {
                continue;
            }
            for rec in &plane.rects {
                all_keys.push(self.key_table.keys[rec.key.0 as usize]);
            }
            for t in &plane.templates {
                all_keys.push(self.key_table.keys[t.key.0 as usize]);
            }
        }
        for (_, plane, batch_table) in &pending {
            for rec in &plane.rects {
                all_keys.push(batch_table.keys[rec.key.0 as usize]);
            }
            for t in &plane.templates {
                all_keys.push(batch_table.keys[t.key.0 as usize]);
            }
        }
        // 统一规范键表 → 重编码（先还原、再重编码、后入库）。
        let new_table = KeyTable::canonicalize(all_keys);
        for (_, plane, batch_table) in &mut pending {
            reencode_records(
                &mut plane.rects,
                &mut plane.templates,
                batch_table,
                &new_table,
            );
        }
        for (plane_key, plane) in self.planes.iter_mut() {
            if pending_keys.contains(plane_key) {
                continue;
            }
            // 保留旧平面用当前（旧）缓存键表还原后重编码。
            reencode_records(
                &mut plane.rects,
                &mut plane.templates,
                &self.key_table,
                &new_table,
            );
        }
        for (plane_key, cached, _) in pending {
            self.planes.insert(plane_key, cached);
        }
        self.key_table = new_table;
        Ok(delta)
    }

    /// 结算输出：merge 区域的完整面片集合（供全量 oracle 逐字节对照）。
    ///
    /// `faces` 按 `family → layer → row → start → key` 排序，`templates`
    /// 按 `template_id → z → y → x → key` 排序（[`CpuRegionSurface::canonicalize`]）。
    /// `region` 字段编码 `merge_region`（渲染合并区域坐标；`Profile256` 下与
    /// 存储层 `RegionKey` 一致）。
    ///
    /// **区域局部键表**：返回的 [`CpuRegionSurface::key_table`] 不是缓存全局
    /// 键表原样克隆，而是本区域 faces/templates **实际引用**的键经
    /// [`KeyTable::canonicalize`] 得到的区域局部规范键表（与
    /// [`crate::cpu::oracle::build_region_surface`] 的批次局部键表同源同构），
    /// faces/templates 中的 `key` 引用同步重映射到该局部索引空间
    /// （[`remap_surface_keys`]）。空区域（无 faces/templates）返回空键表，
    /// 与 oracle 对空区域的产出一致。
    pub fn region_surface(&self, merge_region: I3) -> CpuRegionSurface {
        let mut faces = Vec::new();
        let mut templates = Vec::new();
        for (key, plane) in &self.planes {
            if key.merge_region != merge_region.to_array() {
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
        // 收集本区域 faces/templates 引用的全部键（当前处于缓存全局键表
        // 空间；先还原为 MergeKey）。
        let mut region_keys: Vec<MergeKey> = Vec::with_capacity(faces.len() + templates.len());
        for face in &faces {
            region_keys.push(
                *self
                    .key_table
                    .keys
                    .get(face.key.0 as usize)
                    .expect("面片键必须处于全局键表空间"),
            );
        }
        for t in &templates {
            region_keys.push(
                *self
                    .key_table
                    .keys
                    .get(t.key.0 as usize)
                    .expect("模板键必须处于全局键表空间"),
            );
        }
        // 区域局部规范键表（排序去重按下标，ID 分配确定性与全局路径同源）。
        let local_table = KeyTable::canonicalize(region_keys);
        // 重映射 faces/templates 的 key 引用到区域局部索引空间。
        remap_surface_keys(&mut faces, &mut templates, &self.key_table, &local_table);
        let mut surface = CpuRegionSurface {
            region: RegionKey::encode(merge_region),
            target_revision: self.target_revision,
            key_table: local_table,
            faces,
            templates,
        };
        surface.canonicalize(self.profile);
        surface
    }
}

/// 把区域面片/模板的键从缓存全局键表空间重映射到区域局部键表空间。
///
/// 调用契约（先还原、再重编码，与 [`reencode_records`] 同构）：
/// `global.keys[id]` 还原为 [`MergeKey`]，再经 `local.id(mk)` 重编码为
/// 区域局部 ID。`CpuRegionFace.key` 与 `FullRect` 内嵌记录
/// [`SurfaceRecord::key`] 是两处冗余存储，必须同步重映射并保持相等
/// （[`CpuRegionFace`] 不变量：构造方维持声明字段与内嵌记录一致）。
fn remap_surface_keys(
    faces: &mut [CpuRegionFace],
    templates: &mut [TemplateInstance],
    global: &KeyTable,
    local: &KeyTable,
) {
    for f in faces {
        let mk = global.keys[f.key.0 as usize];
        f.key = local.id(mk).expect("键必在区域局部规范表内");
        if let CpuFaceGeometry::FullRect(rec) = &mut f.geometry {
            rec.key = f.key;
        }
    }
    for t in templates {
        let mk = global.keys[t.key.0 as usize];
        t.key = local.id(mk).expect("键必在区域局部规范表内");
    }
}

/// 重编码一批平面记录：`local` 为其记录 `key_id` 所在的局部键表（批次局部
/// 表或旧缓存表），`global` 为统一后的规范键表。
///
/// 调用契约（先还原、再重编码）：`local.keys[local_id]` 还原为
/// [`MergeKey`]，再经 `global.id(mk)` 重编码为全局 ID。批量归一在重建收集
/// 阶段完成，入库记录必然处于 `self.key_table` 索引空间。
fn reencode_records(
    rects: &mut [SurfaceRecord],
    templates: &mut [TemplateInstance],
    local: &KeyTable,
    global: &KeyTable,
) {
    for r in rects {
        let mk = local.keys[r.key.0 as usize];
        r.key = global.id(mk).expect("键必在规范表内");
    }
    for t in templates {
        let mk = local.keys[t.key.0 as usize];
        t.key = global.id(mk).expect("键必在规范表内");
    }
}

/// 整块 AABB（全量任务逃逸阀）。
fn whole_block_aabb() -> Aabb {
    Aabb {
        min: I3::ZERO,
        max: I3::splat(voxel::BLOCK_SIZE as i32 - 1),
    }
}

#[cfg(test)]
mod tests;
