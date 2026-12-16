//! 模型级修改事务：**跨区块批量编辑 + 单次发布**（区块级 COW 的上卷）。
//!
//! 事务流程（设计报告 §2/§3 的"编辑事务"在模型层的投影）：
//!
//! 1. **快照**：[`VoxelModel::begin_edit`] 克隆当前版本的 `Arc`（O(1)），
//!    事务从该快照出发——旧版本被所有在途读者自由持有。
//! 2. **修改**：[`ModelEdit::set`] 批量写入任意坐标的体素；首次触及某区块
//!    时复制其主体、元数据与宽槽位索引（**每块每事务至多一次**）；Uniform
//!    槽位升态、空槽建块、空块销槽全部在事务内记账，不重扫主体。
//! 3. **发布**：[`ModelEdit::publish`] 一次性结算——所有被编辑区块发布新
//!    版本、槽位原子替换、摘要与 AABB 重算，然后 `Arc` 替换当前版本。
//!    读者要么看到旧版本要么看到新版本，**不可能看到中间态**（原子性）。
//!    [`ModelEdit::discard`] 丢弃全部修改，不产生新版本。
//!
//! 写者是编译期强制单写者（`&mut self`）：无锁、无 COW 竞争；发布后的
//! 版本可跨线程共享（见 [`crate::model::VoxelModel::snapshot`]）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::model::coord::{Aabb, I3, I3Ops};
use crate::model::regions::RegionTable;
use crate::model::slab::{MAX_SLAB_LOG2, Slab};
use crate::model::slot::{Slot, chunk_aabb};
use crate::model::{
    BlockChange, ChangeJournal, DirtySet, ModelHeader, ModelVersion, Storage, VoxelModel,
};
use crate::symbol::{FullSymbol, Symbol};
use crate::{BLOCK_SIZE, Chunk, ChunkEdit, EditError};

fn uniform_chunk(u: Symbol) -> Chunk {
    Chunk::from_fn(|_, _, _| u).expect("均匀块的符号已验证")
}

/// 工作存储形态（惰性启动：空事务不产生任何工作副本）。
pub(crate) enum WorkStorage {
    /// 未启动：尚无任何写入。
    Unstarted,
    /// 小实体：slab 工作副本（首次写入即整表复制）。
    Slab(Slab),
    /// 大实体：区域表工作副本（按区域懒拷贝）。
    Regions(RegionTable),
}

/// 事务工作区：所有未提交修改的载体。
pub(crate) struct ModelWork {
    /// 工作存储（惰性启动）。
    storage: WorkStorage,
    /// 簿记（编辑副本 / AABB 增量 / 删除标记）。
    ledger: WorkLedger,
}

/// 事务簿记：与 `storage` 字段级拆分借用（热路径写入不整借 `work`）。
pub(crate) struct WorkLedger {
    /// 已复制的块级编辑（键为完整区块坐标；每块每事务至多复制一次）。
    pub(crate) edited: HashMap<I3, ChunkEdit>,
    /// 本事务实际写入的体素 AABB（扩张方向恒正确；删除方向见 `cleared`）。
    pub(crate) touched_aabb: Option<Aabb>,
    /// 是否发生过体素删除（潜在 AABB 收缩 → 触碰边界时发布须全量重算）。
    pub(crate) cleared: bool,
    /// 本事务实际修改过的区块（发布时成为新版本的脏区块集合）。
    ///
    /// 独立于 `edited`：块级操作（uniform 填充/整块清空）与 Empty/Uniform
    /// 升态路径直接改槽位、不进 `edited`，但同样产生脏区块。
    pub(crate) dirty: HashSet<I3>,
    /// 每块体素级变更簿记（发布时进入 [`crate::model::ChangeJournal`]；
    /// 与 `dirty` 一一对应，每脏区块必有一项）。
    pub(crate) changed: HashMap<I3, BlockJournal>,
}

/// 单区块的体素级变更簿记（发布时折叠为 [`crate::model::BlockChange`]）。
#[derive(Debug, Clone, Default)]
pub(crate) struct BlockJournal {
    /// 块内变化 AABB（局部坐标，含边界；`whole_block` 时未使用）。
    local: Option<(I3, I3)>,
    /// 本版本该块是否发生过体素删除。
    cleared: bool,
    /// 整块逃逸阀：整块清空 / `Uniform` 升降态 / 整块替换等无法用单 AABB
    /// 精确描述 → 置位，发布时 `whole_block = true`，不再使用 `local`。
    whole_block: bool,
}

impl BlockJournal {
    /// 并入块内变化范围（并集；单点或子范围写入）。
    #[inline]
    fn note_local(&mut self, lmin: I3, lmax: I3) {
        self.local = Some(match self.local {
            None => (lmin, lmax),
            Some((mn, mx)) => (mn.min(lmin), mx.max(lmax)),
        });
    }
}

impl ModelWork {
    pub(crate) fn new() -> Self {
        Self {
            storage: WorkStorage::Unstarted,
            ledger: WorkLedger {
                edited: HashMap::new(),
                touched_aabb: None,
                cleared: false,
                dirty: HashSet::new(),
                changed: HashMap::new(),
            },
        }
    }

    /// 惰性启动：从 base 版本克隆工作存储（slab 整表 / 区域表空表）。
    fn ensure_started(&mut self, base: &ModelVersion) {
        if matches!(self.storage, WorkStorage::Unstarted) {
            self.storage = match &base.storage {
                Storage::Slab(s) => WorkStorage::Slab(Slab::from_base(s)),
                Storage::RegionTable(_) => {
                    WorkStorage::Regions(RegionTable::from_storage(&base.storage))
                }
            };
        }
    }

    /// 以字段级借用访问槽位（只借 `storage`，闭包内不得触碰 work 其他字段；
    /// 避免"返回 `&mut Slot` 绑定整个 self"的借用冲突）。
    fn with_slot<F, T>(&mut self, base: &ModelVersion, b: I3, f: F) -> T
    where
        F: FnOnce(&mut Slot) -> T,
    {
        match &mut self.storage {
            WorkStorage::Slab(slab) => f(slab.slot_mut(b)),
            WorkStorage::Regions(rt) => {
                let region = rt.region_mut(b.region(), &base.storage);
                f(region.slot_mut(b.in_region()))
            }
            WorkStorage::Unstarted => unreachable!("槽位访问前工作必已启动"),
        }
    }

    /// 发布结算：`None` = 无实际写入（事务为空，不产生新版本）。
    fn finalize(mut self, base: &ModelVersion) -> Option<ModelVersion> {
        // 空事务判定：storage 未启动，或启动了但没有任何实际写入
        // （全部 no-op）——`touched_aabb` 仅在实际
        // 写入时被记账。
        if matches!(self.storage, WorkStorage::Unstarted) || self.ledger.touched_aabb.is_none() {
            return None;
        }
        // 1) 发布所有被编辑的区块（空块销槽：`is_empty` → `Slot::Empty`）。
        //    先收集（结束 `drain` 迭代器对 `ledger.edited` 的借用），再逐块替换槽位。
        let edited: Vec<_> = self.ledger.edited.drain().collect();
        for (b, edit) in edited {
            let new_chunk = edit.publish();
            self.with_slot(base, b, |slot| {
                *slot = if new_chunk.is_empty() {
                    Slot::Empty
                } else {
                    Slot::Chunk(Arc::new(new_chunk))
                };
            });
        }
        // 2) 摘要重算 + AABB 结算；脏区块集合（有序去重）随版本发布；
        //    体素级变更日志（ChangeJournal）随版本发布（PLAN §6.1）。
        let new_version = base
            .header
            .version
            .checked_add(1)
            .expect("模型版本号已耗尽");
        let dirty = DirtySet::from_blocks(self.ledger.dirty.drain());
        let journal = ChangeJournal {
            source_revision: base.header.version,
            changes: dirty
                .iter()
                .map(|b| {
                    let entry = self.ledger.changed.get(&b).expect("脏区块必有体素级簿记");
                    BlockChange {
                        block: b,
                        local_aabb: if entry.whole_block {
                            Aabb {
                                min: I3::ZERO,
                                max: I3::splat(BLOCK_SIZE as i32 - 1),
                            }
                        } else {
                            let (mn, mx) = entry.local.expect("非整块脏区块必有局部变化 AABB");
                            Aabb { min: mn, max: mx }
                        },
                        block_revision: new_version,
                        cleared: entry.cleared,
                        whole_block: entry.whole_block,
                    }
                })
                .collect(),
        };
        let (storage, occupied_blocks, aabb) = match self.storage {
            WorkStorage::Slab(mut slab) => {
                slab.rebuild_summary();
                let storage = Storage::Slab(slab);
                let aabb = compute_aabb(
                    &storage,
                    self.ledger.touched_aabb,
                    self.ledger.cleared,
                    base.header.aabb,
                );
                let occupied_blocks = storage.occupied_blocks();
                (storage, occupied_blocks, aabb)
            }
            WorkStorage::Regions(mut rt) => {
                // 并入 base 中本事务未 touch 的区域（Arc 共享，内容零拷贝），
                // 保证新版本是完整表；随后重扫 touched、折叠空区域、求总数。
                rt.merge_base(&base.storage);
                rt.consolidate();
                let storage = Storage::RegionTable(rt);
                let aabb = compute_aabb(
                    &storage,
                    self.ledger.touched_aabb,
                    self.ledger.cleared,
                    base.header.aabb,
                );
                let occupied_blocks = storage.occupied_blocks();
                (storage, occupied_blocks, aabb)
            }
            WorkStorage::Unstarted => unreachable!("已排除"),
        };
        Some(ModelVersion {
            predecessor: std::sync::Weak::new(),
            storage,
            header: ModelHeader {
                version: new_version,
                occupied_blocks,
                aabb,
            },
            dirty,
            journal,
        })
    }

    /// 扩档或迁移：`b` 在 slab 覆盖范围外时调用。
    ///
    /// 档位取覆盖内容的最小 2 幂（居中放置）；任轴超过 [`MAX_SLAB_LOG2`]
    /// （16 区块 = 64 m）即整体迁移区域表（装箱，数据零变换）。
    fn grow_or_migrate(&mut self, b: I3, base: &ModelVersion) {
        let WorkStorage::Slab(slab) = &self.storage else {
            return;
        };
        // 内容边界：slab 非空槽 ∪ 新块。
        let (cmin, cmax) = match slab.content_bounds() {
            Some((mn, mx)) => (mn.min(b), mx.max(b)),
            None => (b, b),
        };
        let span = cmax - cmin + I3::splat(1);
        let mut new_log2 = [0u8; 3];
        for (axis, &s) in [span.x, span.y, span.z].iter().enumerate() {
            let e = (s as u32).next_power_of_two();
            new_log2[axis] = e.trailing_zeros() as u8;
        }
        if new_log2.iter().any(|&l| l > MAX_SLAB_LOG2) {
            self.migrate_to_regions(base);
            return;
        }
        // 居中放置：origin = cmin - ((盒 - 内容跨度) / 2)。
        let ext = [
            1usize << new_log2[0],
            1usize << new_log2[1],
            1usize << new_log2[2],
        ];
        let new_origin = cmin
            - I3::new(
                ((ext[0] as i32 - span.x) / 2).max(0),
                ((ext[1] as i32 - span.y) / 2).max(0),
                ((ext[2] as i32 - span.z) / 2).max(0),
            );
        let old = std::mem::replace(&mut self.storage, WorkStorage::Unstarted);
        if let WorkStorage::Slab(old_slab) = old {
            self.storage = WorkStorage::Slab(old_slab.grow(new_origin, new_log2));
        }
    }

    /// 迁移：slab 内容装箱进区域表（设计报告 §2.1 升级路径）。
    fn migrate_to_regions(&mut self, base: &ModelVersion) {
        let old = std::mem::replace(&mut self.storage, WorkStorage::Unstarted);
        let WorkStorage::Slab(slab) = old else {
            unreachable!("迁移仅发生在 slab 路径");
        };
        let mut rt = RegionTable::from_storage(&base.storage);
        for (i, slot) in slab.slots().iter().enumerate() {
            if !slot.is_empty() {
                let b = slab.block_at(i);
                let region = rt.region_mut(b.region(), &base.storage);
                *region.slot_mut(b.in_region()) = slot.clone();
            }
        }
        self.storage = WorkStorage::Regions(rt);
    }
}

/// 体素级记账：写入点并入 touched AABB；删除置 `cleared`；逐区块簿记。
fn note(ledger: &mut WorkLedger, v: I3, removed: bool) {
    let p = Aabb::point(v);
    ledger.touched_aabb = Some(match ledger.touched_aabb {
        None => p,
        Some(a) => a.union(p),
    });
    if removed {
        ledger.cleared = true;
    }
    // 逐区块体素级簿记（ChangeJournal 输入，PLAN §6.1）。
    let l = v.in_block();
    let entry = ledger.changed.entry(v.block()).or_default();
    entry.note_local(l, l);
    entry.cleared |= removed;
}

/// 块级记账：整块并入 touched AABB；删除置 `cleared`；置整块逃逸阀。
fn note_block(ledger: &mut WorkLedger, b: I3, removed: bool) {
    let min = b * BLOCK_SIZE as i32;
    let ba = Aabb {
        min,
        max: min + I3::splat(BLOCK_SIZE as i32 - 1),
    };
    ledger.touched_aabb = Some(match ledger.touched_aabb {
        None => ba,
        Some(a) => a.union(ba),
    });
    if removed {
        ledger.cleared = true;
    }
    // 整块级操作（uniform/清空/整块替换）无法用单 AABB 精确描述 → 逃逸阀。
    mark_whole_block(ledger, b, removed);
}

/// 标记区块为结构性整块变化，但不改变模型内容 AABB 簿记。
///
/// `set_block` 的新内容可以是一个很小的局部区块；若直接调用 [`note_block`]
/// 会错误把模型内容 AABB 扩到整个 32³。这个辅助只升级 ChangeJournal 的
/// 渲染回退粒度，体素内容 AABB 仍由调用方已有的 `note`/`note_range` 精确
/// 计算。
fn mark_whole_block(ledger: &mut WorkLedger, b: I3, removed: bool) {
    let entry = ledger.changed.entry(b).or_default();
    entry.local = None;
    entry.cleared |= removed;
    entry.whole_block = true;
}

/// 槽位级写入分派（三态槽位的编辑路径）。
///
/// `slot`（借 `storage`）与 `ledger` 来自 `ModelWork` 的不同字段，
/// 字段级拆分借用使热路径写入无需整借 `work`。
#[allow(clippy::too_many_arguments)]
fn write_slot(
    slot: &mut Slot,
    ledger: &mut WorkLedger,
    b: I3,
    l: I3,
    v: I3,
    sym: Symbol,
    removed: bool,
) {
    // Uniform -> Chunk 会改变槽位表示，即使实际改的是单个体素，也必须让
    // renderer 走整块回退（PLAN §6.1 whole_block 逃逸阀）。
    let was_uniform = matches!(slot, Slot::Uniform(_));
    match slot {
        Slot::Empty => {
            // 空气已被 set 开头的同符号短路排除。
            let mut edit = Chunk::empty().begin_edit();
            edit.set_valid(l.x as usize, l.y as usize, l.z as usize, sym);
            *slot = Slot::Chunk(Arc::new(edit.publish()));
        }
        Slot::Uniform(u) => {
            // 升态：物化为均匀块后编辑（Uniform → Chunk 与事务同结算）。
            let mut edit = uniform_chunk(u.symbol()).begin_edit();
            edit.set_valid(l.x as usize, l.y as usize, l.z as usize, sym);
            let new = edit.publish();
            *slot = if new.is_empty() {
                Slot::Empty
            } else {
                Slot::Chunk(Arc::new(new))
            };
        }
        Slot::Chunk(arc) => {
            if let Some(edit) = ledger.edited.get_mut(&b) {
                // 本事务已复制过该块。
                debug_assert!(edit.symbol(l.x as usize, l.y as usize, l.z as usize) != sym);
                edit.set_valid(l.x as usize, l.y as usize, l.z as usize, sym);
            } else {
                let mut edit = arc.begin_edit();
                edit.set_valid(l.x as usize, l.y as usize, l.z as usize, sym);
                ledger.edited.insert(b, edit);
            }
        }
    }
    ledger.dirty.insert(b);
    note(ledger, v, removed);
    if was_uniform {
        mark_whole_block(ledger, b, removed);
    }
}

/// 槽位级批量填充（三态槽位的部分覆盖路径，见 [`ModelEdit::fill`]）。
///
/// 语义与 [`write_slot`] 一致：`slot`（借 `storage`）与 `ledger` 来自
/// `ModelWork` 的不同字段；本事务已编辑过的块直接续写（不重复 COW）。
/// 无实际变化时（重叠内全部已是目标符号）不产生任何修改与记账。
fn fill_slot(slot: &mut Slot, ledger: &mut WorkLedger, b: I3, lmin: I3, lmax: I3, sym: Symbol) {
    // 本事务已编辑过该块：直接续写（每块每事务至多一次 COW 复制）。
    if let Some(edit) = ledger.edited.get_mut(&b) {
        if let Some((mn, mx)) = write_range(edit, lmin, lmax, sym) {
            ledger.dirty.insert(b);
            note_range(ledger, b, mn, mx, sym.is_air());
        }
        return;
    }
    match slot {
        Slot::Empty => {
            let mut edit = Chunk::empty().begin_edit();
            if let Some((mn, mx)) = write_range(&mut edit, lmin, lmax, sym) {
                let new = edit.publish();
                *slot = if new.is_empty() {
                    Slot::Empty
                } else {
                    Slot::Chunk(Arc::new(new))
                };
                ledger.dirty.insert(b);
                note_range(ledger, b, mn, mx, sym.is_air());
            }
        }
        // 重叠部分本来就是同符号 → 无操作。
        Slot::Uniform(u) if u.symbol() == sym => {}
        Slot::Uniform(u) => {
            // 升态：物化为均匀块后编辑（Uniform → Chunk 与事务同结算）。
            let mut edit = uniform_chunk(u.symbol()).begin_edit();
            if let Some((mn, mx)) = write_range(&mut edit, lmin, lmax, sym) {
                let new = edit.publish();
                *slot = if new.is_empty() {
                    Slot::Empty
                } else {
                    Slot::Chunk(Arc::new(new))
                };
                ledger.dirty.insert(b);
                note_range(ledger, b, mn, mx, sym.is_air());
                mark_whole_block(ledger, b, sym.is_air());
            }
        }
        Slot::Chunk(arc) => {
            let mut edit = arc.begin_edit();
            if let Some((mn, mx)) = write_range(&mut edit, lmin, lmax, sym) {
                ledger.edited.insert(b, edit);
                ledger.dirty.insert(b);
                note_range(ledger, b, mn, mx, sym.is_air());
            }
        }
    }
}

/// 块内子区域批量写：`[lmin, lmax]`（含边界，块内坐标）全部设为 `sym`。
///
/// 已有同符号体素跳过（与 [`ChunkEdit::set`] 的 no-op 语义一致）；
/// 返回**实际变化体素**的块内边界（`None` = 无变化），供精确 AABB 记账。
fn write_range(edit: &mut ChunkEdit, lmin: I3, lmax: I3, sym: Symbol) -> Option<(I3, I3)> {
    let mut changed_min = I3::splat(i32::MAX);
    let mut changed_max = I3::splat(i32::MIN);
    let full_non_air_row = lmin.x == 0 && lmax.x == BLOCK_SIZE as i32 - 1 && !sym.is_air();
    for z in lmin.z..=lmax.z {
        for y in lmin.y..=lmax.y {
            if full_non_air_row && edit.try_fill_empty_row(y as usize, z as usize, sym) {
                changed_min = changed_min.min(I3::new(lmin.x, y, z));
                changed_max = changed_max.max(I3::new(lmax.x, y, z));
                continue;
            }
            for x in lmin.x..=lmax.x {
                if edit.set_valid(x as usize, y as usize, z as usize, sym) {
                    let p = I3::new(x, y, z);
                    changed_min = changed_min.min(p);
                    changed_max = changed_max.max(p);
                }
            }
        }
    }
    (changed_min.x <= changed_max.x).then_some((changed_min, changed_max))
}

/// 块内子区域记账：实际变化的体素边界并入 touched AABB；删除置 `cleared`；
/// 逐区块簿记（ChangeJournal 输入）。
fn note_range(ledger: &mut WorkLedger, b: I3, lmin: I3, lmax: I3, removed: bool) {
    let base = b * BLOCK_SIZE as i32;
    let ra = Aabb {
        min: base + lmin,
        max: base + lmax,
    };
    ledger.touched_aabb = Some(match ledger.touched_aabb {
        None => ra,
        Some(a) => a.union(ra),
    });
    if removed {
        ledger.cleared = true;
    }
    let entry = ledger.changed.entry(b).or_default();
    entry.note_local(lmin, lmax);
    entry.cleared |= removed;
}

/// 事务内的 AABB 结算（`compute` 见模块文档与设计报告 §6 不变量表）。
///
/// - 无写入 → 沿用 base AABB；
/// - 未删除 → `base ∪ touched`（扩张方向恒正确）；
/// - 删除但未触碰 base 边界 → `base ∪ touched`（touched 全在内部，等于 base）；
/// - 删除且触碰边界 → 全量重算（遍历所有非空块，罕见路径）；
/// - base 为空但本事务移除过内容 → 全量重算（touched 是事务内全部触碰点的
///   并集，可能含被整体覆盖编辑的残留体素，仅合并会过度扩张）。
fn compute_aabb(
    storage: &Storage,
    touched: Option<Aabb>,
    cleared: bool,
    base_aabb: Option<Aabb>,
) -> Option<Aabb> {
    let touched = touched?;
    let merged = match base_aabb {
        None => touched,
        Some(ba) => ba.union(touched),
    };
    if cleared
        && match base_aabb {
            None => true,
            Some(ba) => touched.touches_boundary(ba),
        }
    {
        return scan_aabb(storage);
    }
    Some(merged)
}

/// 全量重算内容 AABB（遍历所有非空块，块级 AABB 来自掩码层，不扫主体）。
fn scan_aabb(storage: &Storage) -> Option<Aabb> {
    let mut acc: Option<Aabb> = None;
    storage.for_each_block(|b, slot| {
        let ba = slot.block_aabb(b);
        acc = Some(match acc {
            None => ba,
            Some(a) => a.union(ba),
        });
    });
    acc
}

/// 事务内读（work 未启动时直接读 base）。
fn read_base(base: &ModelVersion, b: I3, l: I3) -> Symbol {
    match &base.storage {
        Storage::Slab(slab) => {
            if !slab.contains(b) {
                Symbol::AIR
            } else {
                slab.slot(b).read(l)
            }
        }
        Storage::RegionTable(rt) => match rt.region(b.region()) {
            Some(r) => r.slot(b.in_region()).read(l),
            None => Symbol::AIR,
        },
    }
}

/// 槽位读（Chunk 槽优先查本事务的编辑副本）。
fn read_slot(slot: &Slot, b: I3, l: I3, edited: &HashMap<I3, ChunkEdit>) -> Symbol {
    match slot {
        Slot::Chunk(arc) => match edited.get(&b) {
            Some(e) => e.symbol(l.x as usize, l.y as usize, l.z as usize),
            None => arc.symbol(l.x as usize, l.y as usize, l.z as usize),
        },
        other => other.read(l),
    }
}

/// 模型级修改事务（见模块文档）。
pub struct ModelEdit<'m> {
    pub(crate) model: &'m mut VoxelModel,
    /// 事务起点版本（Arc 克隆，publish 时原子替换 `model.current`）。
    pub(crate) base: Arc<ModelVersion>,
    /// 未提交修改。
    pub(crate) work: ModelWork,
}

/// A detached, immutable successor. Preparing it neither changes the current
/// snapshot nor appends history. Dropping it cancels the speculative work.
#[must_use]
pub struct PreparedEdit {
    base: Arc<ModelVersion>,
    next: Arc<ModelVersion>,
    history: DirtySet,
}

impl PreparedEdit {
    fn freeze(base: Arc<ModelVersion>, mut next: ModelVersion) -> Self {
        next.predecessor = Arc::downgrade(&base);
        Self {
            base,
            history: next.dirty.clone(),
            next: Arc::new(next),
        }
    }

    pub fn base(&self) -> &Arc<ModelVersion> {
        &self.base
    }

    pub fn candidate(&self) -> &Arc<ModelVersion> {
        &self.next
    }

    /// Call only after the authority validates deadline, identity and gameplay
    /// constraints. A different snapshot, even at the same revision, is stale.
    pub fn try_publish(self, model: &mut VoxelModel) -> bool {
        if !Arc::ptr_eq(&model.current, &self.base) {
            return false;
        }
        self.install(model);
        true
    }

    fn install(self, model: &mut VoxelModel) {
        model.log.push(self.next.version(), self.history);
        model.current = self.next;
    }
}

impl<'m> ModelEdit<'m> {
    /// 写入单个体素：任意实体局部坐标；同符号写入为无操作。
    ///
    /// 非法符号不会启动或修改事务。
    pub fn set(&mut self, v: I3, sym: Symbol) -> Result<(), EditError> {
        EditError::validate(sym)?;
        // 同符号短路（不启动事务；"空槽写空气"走这里）。
        if self.get(v) == sym {
            return Ok(());
        }
        self.work.ensure_started(&self.base);
        let b = v.block();
        let l = v.in_block();
        self.ensure_contains(b);
        let removed = sym.is_air();
        // 槽位（借 `work.storage`）与簿记（借 `work.ledger`）：字段级拆分。
        match &mut self.work.storage {
            WorkStorage::Unstarted => unreachable!(),
            WorkStorage::Slab(slab) => write_slot(
                slab.slot_mut(b),
                &mut self.work.ledger,
                b,
                l,
                v,
                sym,
                removed,
            ),
            WorkStorage::Regions(rt) => {
                let region = rt.region_mut(b.region(), &self.base.storage);
                write_slot(
                    region.slot_mut(b.in_region()),
                    &mut self.work.ledger,
                    b,
                    l,
                    v,
                    sym,
                    removed,
                )
            }
        };
        Ok(())
    }

    /// 用同一符号覆盖全部 32768 格。仅完整方块折叠为 `Uniform`；
    /// 斜面等非完整形状保留实际符号，并物化为 `Chunk`。
    ///
    /// 这是 Uniform 槽位的产生路径（商超地基、同材质舱壁等大平面的快速
    /// 构造）；空气符号即整块清空（等价 [`ModelEdit::clear_block`]）。
    pub fn set_block_uniform(&mut self, b: I3, sym: Symbol) -> Result<(), EditError> {
        EditError::validate(sym)?;
        if sym.is_air() {
            return self.clear_block(b);
        }
        let Some(full) = FullSymbol::new(sym) else {
            // 重填相同状态和材质不换版。
            if !self.work.ledger.edited.contains_key(&b)
                && self.slot_visible(b).is_some_and(|s| matches!(s, Slot::Chunk(c)
                    if c.slot_of(sym).is_some_and(|i| usize::from(c.slots().count_of(i)) == crate::VOXELS)))
            {
                return Ok(());
            }
            return self.set_block(b, uniform_chunk(sym));
        };
        // 已是目标均匀槽且本事务未编辑过该块 → 无操作。
        if !self.work.ledger.edited.contains_key(&b)
            && self
                .slot_visible(b)
                .is_some_and(|s| matches!(s, Slot::Uniform(u) if *u == full))
        {
            return Ok(());
        }
        self.work.ensure_started(&self.base);
        // 本事务已编辑过该块：其修改被整块覆盖，丢弃簿记（脏区块记录保留）。
        self.work.ledger.edited.remove(&b);
        self.work.ledger.dirty.insert(b);
        self.ensure_contains(b);
        self.work.with_slot(&self.base, b, |slot| {
            *slot = Slot::Uniform(full);
        });
        note_block(&mut self.work.ledger, b, false);
        Ok(())
    }

    /// 整块清空：槽位 → `Empty`（空块不以对象形态存在）。
    pub fn clear_block(&mut self, b: I3) -> Result<(), EditError> {
        // 已是空槽且本事务未编辑过该块 → 无操作。
        if !self.work.ledger.edited.contains_key(&b)
            && self.slot_visible(b).is_none_or(|s| s.is_empty())
        {
            return Ok(());
        }
        self.work.ensure_started(&self.base);
        self.work.ledger.edited.remove(&b);
        self.work.ledger.dirty.insert(b);
        self.ensure_contains(b);
        self.work.with_slot(&self.base, b, |slot| {
            *slot = Slot::Empty;
        });
        note_block(&mut self.work.ledger, b, true);
        Ok(())
    }

    /// 用生成的区块**整体替换**指定区块的槽位（区块生成器的批量构造入口）。
    ///
    /// `chunk` 接受 [`Chunk`] 或 `Arc<Chunk>`（如 [`Chunk::from_fn`] 生成的
    /// 区块）；空块（`chunk.is_empty()`）等价于 [`ModelEdit::clear_block`]。
    /// 这是 [`ModelEdit::set_block_uniform`] 的**一般形式**——uniform 是
    /// 「整块同符号」特例，本方法支持任意内容分布（地表、山丘、舱壁剖面等），
    /// 且模型层簿记从逐体素降为 **O(块)**。
    ///
    /// 语义：
    /// - 本事务对该块的既有体素编辑被**整体覆盖**（脏区块记录保留，与
    ///   [`ModelEdit::set_block_uniform`] 一致）；
    /// - AABB 按「旧内容 ∪ 新内容」精确记账：新内容来自区块掩码层
    ///   [`chunk_aabb`]（O(块) 微秒级），移除过内容则置 `cleared`——触碰
    ///   模型边界或 base 为空时发布走全量重算，保持最小包围盒不变量；
    /// - 传入与当前槽位**同一区块对象**（`Arc` 指针相同）→ 无操作，
    ///   不启动事务。
    pub fn set_block(&mut self, b: I3, chunk: impl Into<Arc<Chunk>>) -> Result<(), EditError> {
        let chunk = chunk.into();
        if chunk.is_empty() {
            return self.clear_block(b);
        }
        let cur = self.slot_visible(b);
        // 已是同一区块对象（Arc 指针相同）→ 无操作（不启动事务）。
        if !self.work.ledger.edited.contains_key(&b)
            && cur.is_some_and(|s| matches!(s, Slot::Chunk(c) if Arc::ptr_eq(c, &chunk)))
        {
            return Ok(());
        }
        // 旧内容（块内局部 AABB）：Empty → None / Uniform → 整块 / Chunk → 掩码层。
        let old_aabb = cur.and_then(|s| match s {
            Slot::Empty => None,
            Slot::Uniform(_) => Some(Aabb {
                min: I3::ZERO,
                max: I3::splat(31),
            }),
            Slot::Chunk(c) => chunk_aabb(c),
        });
        self.work.ensure_started(&self.base);
        // 本事务已编辑过该块：其修改被整体覆盖，丢弃簿记（脏区块记录保留）。
        let discarded = self.work.ledger.edited.remove(&b);
        self.work.ledger.dirty.insert(b);
        self.ensure_contains(b);
        // 新块内容 AABB（非空块必有内容）。
        let new_aabb = chunk_aabb(&chunk).expect("非空块必有内容 AABB");
        self.work.with_slot(&self.base, b, |slot| {
            *slot = Slot::Chunk(chunk);
        });
        // AABB 记账：旧内容（移除，可能收缩）+ 新内容（扩张）。旧槽为空但
        // 丢弃了非空编辑时，编辑体素已由先前 `set` 的 note 计入 touched，
        // 仅需置 cleared（触碰边界 / base 为空时发布全量重算，见 compute_aabb）。
        let removed = old_aabb.is_some() || discarded.is_some_and(|e| e.occupied() > 0);
        if let Some(old) = old_aabb {
            note_range(&mut self.work.ledger, b, old.min, old.max, removed);
        } else if removed {
            self.work.ledger.cleared = true;
        }
        note_range(&mut self.work.ledger, b, new_aabb.min, new_aabb.max, false);
        // 任意 set_block 都是槽位整体替换：渲染侧不能从一个局部 AABB 推断
        // 条带来源/Uniform 状态变化，必须触发整块回退。
        mark_whole_block(&mut self.work.ledger, b, removed);
        Ok(())
    }

    /// 填充：把 `[min, max]`（含边界，体素坐标）范围内所有体素设为 `sym`。
    ///
    /// 这是批量构造工具（地基、舱壁、实心盒等大平面的快速成型）：
    ///
    /// - **整块覆盖**（重叠 = 整个 32³）→ 完整方块用 `Uniform` 快路径，
    ///   其他非空气符号物化为 `Chunk`（见 [`ModelEdit::set_block_uniform`]）；
    /// - **部分覆盖** → 物化槽位后按块批量编辑（每块每事务至多一次 COW
    ///   复制，与 `set` 相同簿记）；已有同符号体素跳过；
    /// - `sym` 为空气等价于**清除该范围**；
    /// - AABB 按**实际变化的体素**精确记账，不破坏最小包围盒不变量。
    ///
    /// 非法符号不会启动或修改事务。
    pub fn fill(&mut self, min: I3, max: I3, sym: Symbol) -> Result<(), EditError> {
        EditError::validate(sym)?;
        debug_assert!(
            min.x <= max.x && min.y <= max.y && min.z <= max.z,
            "填充范围无效：min 必须逐轴 ≤ max"
        );
        let bmin = min.block();
        let bmax = max.block();
        for bz in bmin.z..=bmax.z {
            for by in bmin.y..=bmax.y {
                for bx in bmin.x..=bmax.x {
                    let b = I3::new(bx, by, bz);
                    // 本块与范围的重叠（块内坐标，含边界）。
                    let lmin = I3::new(
                        if bx == bmin.x { min.in_block().x } else { 0 },
                        if by == bmin.y { min.in_block().y } else { 0 },
                        if bz == bmin.z { min.in_block().z } else { 0 },
                    );
                    let lmax = I3::new(
                        if bx == bmax.x { max.in_block().x } else { 31 },
                        if by == bmax.y { max.in_block().y } else { 31 },
                        if bz == bmax.z { max.in_block().z } else { 31 },
                    );
                    self.fill_block(b, lmin, lmax, sym)?;
                }
            }
        }
        Ok(())
    }

    /// 单块填充分派：整块覆盖走 `set_block_uniform` 快路径；否则物化批量编辑。
    fn fill_block(&mut self, b: I3, lmin: I3, lmax: I3, sym: Symbol) -> Result<(), EditError> {
        // 整块覆盖：Uniform 快路径（no-op 判定与整块记账由 set_block_uniform 负责）。
        if lmin == I3::ZERO && lmax == I3::splat(31) {
            return self.set_block_uniform(b, sym);
        }
        self.work.ensure_started(&self.base);
        self.ensure_contains(b);
        // 槽位（借 `work.storage`）与簿记（借 `work.ledger`）：字段级拆分。
        match &mut self.work.storage {
            WorkStorage::Unstarted => unreachable!(),
            WorkStorage::Slab(slab) => {
                fill_slot(slab.slot_mut(b), &mut self.work.ledger, b, lmin, lmax, sym)
            }
            WorkStorage::Regions(rt) => {
                let region = rt.region_mut(b.region(), &self.base.storage);
                fill_slot(
                    region.slot_mut(b.in_region()),
                    &mut self.work.ledger,
                    b,
                    lmin,
                    lmax,
                    sym,
                )
            }
        };
        Ok(())
    }

    /// 槽位定位（必要时先扩档/迁移）。
    fn ensure_contains(&mut self, b: I3) {
        let needs = match &self.work.storage {
            WorkStorage::Slab(slab) => !slab.contains(b),
            _ => false,
        };
        if needs {
            self.work.grow_or_migrate(b, &self.base);
        }
    }

    /// 当前可见槽位（工作未启动时读 base；范围外 `None`）。
    ///
    /// 区域表工作副本是**懒拷贝**：work 中未 touch 的区域须回退 base。
    fn slot_visible(&self, b: I3) -> Option<&Slot> {
        match &self.work.storage {
            WorkStorage::Unstarted => Self::base_slot_ref(&self.base, b),
            WorkStorage::Slab(slab) => slab.contains(b).then(|| slab.slot(b)),
            WorkStorage::Regions(rt) => rt
                .region(b.region())
                .map(|r| r.slot(b.in_region()))
                .or_else(|| Self::base_slot_ref(&self.base, b)),
        }
    }

    /// base 版本中的槽位引用（范围外 `None`）。
    fn base_slot_ref(base: &ModelVersion, b: I3) -> Option<&Slot> {
        match &base.storage {
            Storage::Slab(slab) => slab.contains(b).then(|| slab.slot(b)),
            Storage::RegionTable(rt) => rt.region(b.region()).map(|r| r.slot(b.in_region())),
        }
    }

    /// 事务内读（含未提交修改；范围外返回空气）。
    pub fn get(&self, v: I3) -> Symbol {
        let b = v.block();
        let l = v.in_block();
        match &self.work.storage {
            WorkStorage::Unstarted => read_base(&self.base, b, l),
            WorkStorage::Slab(slab) => {
                if !slab.contains(b) {
                    Symbol::AIR
                } else {
                    read_slot(slab.slot(b), b, l, &self.work.ledger.edited)
                }
            }
            WorkStorage::Regions(rt) => match rt.region(b.region()) {
                Some(region) => {
                    read_slot(region.slot(b.in_region()), b, l, &self.work.ledger.edited)
                }
                None => read_base(&self.base, b, l),
            },
        }
    }

    /// 事务起点版本号（发布后 +1）。
    pub fn version(&self) -> u64 {
        self.base.header.version
    }

    /// 当前预估非空区块数（含未提交修改；发布后以模型为准）。
    pub fn occupied_blocks(&self) -> u32 {
        let mut delta: i64 = 0;
        for (&b, edit) in &self.work.ledger.edited {
            let was_nonempty = self.base_slot_nonempty(b);
            let is_nonempty = edit.occupied() > 0;
            delta += i64::from(is_nonempty) - i64::from(was_nonempty);
        }
        (i64::from(self.base.header.occupied_blocks) + delta) as u32
    }

    /// base 版本中区块槽位是否非空。
    fn base_slot_nonempty(&self, b: I3) -> bool {
        match &self.base.storage {
            Storage::Slab(slab) => slab.contains(b) && !slab.slot(b).is_empty(),
            Storage::RegionTable(rt) => match rt.region(b.region()) {
                Some(r) => !r.slot(b.in_region()).is_empty(),
                None => false,
            },
        }
    }

    /// Freeze the result outside the authoritative model, ending the writer
    /// borrow. An empty transaction has no successor to schedule.
    pub fn prepare(self) -> Option<PreparedEdit> {
        let next = self.work.finalize(&self.base)?;
        Some(PreparedEdit::freeze(self.base, next))
    }

    /// 发布：单次原子结算（Arc 替换当前版本）。
    ///
    /// 空事务（无实际写入）不产生新版本、版本号不递增。
    pub fn publish(self) {
        let Self { model, base, work } = self;
        if let Some(version) = work.finalize(&base) {
            PreparedEdit::freeze(base, version).install(model);
        }
    }

    /// 放弃编辑：不发布，base 版本原样保留。
    pub fn discard(self) {}
}

#[cfg(test)]
mod fill_tests {
    use super::*;
    use crate::{MaterialId, STATE_COUNT, StateId};

    #[test]
    fn write_range_matches_scalar_edits_and_exact_changed_bounds() {
        let base = Chunk::empty();
        let mut batch = base.begin_edit();
        let mut scalar = base.begin_edit();
        let layers = (1..STATE_COUNT as u8)
            .flat_map(|id| [0, 255].map(|material| (id, material)))
            .enumerate()
            .map(|(row, (id, material))| {
                let y = (row % BLOCK_SIZE) as i32;
                let z = (row / BLOCK_SIZE) as i32;
                let sym = Symbol::new(StateId::from_u8(id).unwrap(), MaterialId(material));
                (I3::new(0, y, z), I3::new(31, y, z), sym)
            });
        let edge = I3::new(0, 30, 31);
        let after_layers = [
            (edge + I3::X, edge + I3::X * 30, Symbol::cube(42)),
            (edge, edge + I3::new(31, 1, 0), Symbol::cube(42)),
            (edge, edge + I3::new(31, 1, 0), Symbol::cube(42)),
            (I3::ZERO, I3::new(31, 0, 0), Symbol::AIR),
            (edge + I3::X, edge + I3::X * 30, Symbol::AIR),
        ];
        for (min, max, sym) in layers.chain(after_layers) {
            let mut expected: Option<(I3, I3)> = None;
            for z in min.z..=max.z {
                for y in min.y..=max.y {
                    for x in min.x..=max.x {
                        if scalar.set_valid(x as usize, y as usize, z as usize, sym) {
                            let p = I3::new(x, y, z);
                            expected =
                                Some(expected.map_or((p, p), |(lo, hi)| (lo.min(p), hi.max(p))));
                        }
                    }
                }
            }
            assert_eq!(write_range(&mut batch, min, max, sym), expected);
            assert_eq!(batch.occupied(), scalar.occupied());
        }
        assert_eq!(batch.publish(), scalar.publish());
    }
}

#[cfg(test)]
mod prepared_tests {
    use super::*;

    fn place(model: &mut VoxelModel, p: I3) -> PreparedEdit {
        let mut edit = model.begin_edit();
        edit.set(p, Symbol::from_geometry(1, 1)).unwrap();
        edit.prepare().unwrap()
    }

    #[test]
    fn preparation_is_invisible_and_commit_preserves_exact_identity_and_history() {
        let mut m = VoxelModel::empty();
        let base = m.snapshot();
        assert!(m.begin_edit().prepare().is_none());
        drop(place(&mut m, I3::X));
        let p = place(&mut m, I3::ZERO);
        let next = p.candidate().clone();
        assert!(Arc::ptr_eq(&base, &m.snapshot()));
        assert_eq!(m.occupied_voxels(), 0);
        assert!(m.symbol_at(I3::ZERO).is_air());
        assert!(!next.symbol_at(I3::ZERO).is_air());
        assert!(p.try_publish(&mut m));
        assert!(Arc::ptr_eq(&next, &m.snapshot()));
        assert_eq!(
            m.dirty_blocks_between(0, &next)
                .unwrap()
                .collect::<Vec<_>>(),
            [I3::ZERO]
        );
        let future = place(&mut m, I3::Y);
        assert!(m.dirty_blocks_between(1, future.candidate()).is_none());
        assert_eq!(m.any_dirty_between(1, future.candidate(), |_| true), None);
        assert!(base.symbol_at(I3::ZERO).is_air());
    }

    #[test]
    fn same_revision_foreign_base_and_intervening_edits_reject_stale_candidates() {
        let mut m = VoxelModel::empty();
        let mut other = VoxelModel::empty();
        assert!(!place(&mut m, I3::X).try_publish(&mut other));
        let stale = place(&mut m, I3::X);
        assert!(place(&mut m, I3::Y).try_publish(&mut m));
        let current = m.snapshot();
        assert!(!stale.try_publish(&mut m));
        assert!(Arc::ptr_eq(&current, &m.snapshot()));
        assert!(m.symbol_at(I3::X).is_air());
    }
}
