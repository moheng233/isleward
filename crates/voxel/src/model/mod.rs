//! # VoxelModel（多区块容器）
//!
//! 模型层回答"**位置 → 区块**"的映射问题：给定实体局部坐标，以最低代价
//! 找到对应区块（或确认空气）。同时承担设计报告的四项附属职责：
//!
//! - **空区折叠**：空槽（空气）与空区域（512 槽全空）不以对象形态存在；
//! - **两级结构**：小实体用 2 的幂平铺 slab，大实体用区域哈希表 + 512 槽
//!   平铺瓦片，实体长大时单向迁移（slab → 区域表，装箱零变换）；
//! - **三态槽位**：`Empty | Uniform | Chunk`（[`Slot`]），大面积同材质
//!   折叠为 16 字节条目，编辑时按需升态；
//! - **模型级修改事务**（[`ModelEdit`]）：跨区块批量编辑 + 单次原子发布，
//!   读者要么看到旧版本要么看到新版本，不可能看到中间态。
//!
//! ## 并发发布（版本快照语义）
//!
//! [`VoxelModel`] 是**单写者仓库**（`begin_edit` 需 `&mut self`，编译期
//! 强制），持有当前版本的 `Arc` 指针；[`VoxelModel::snapshot`] 以 O(1)
//! 克隆该指针，读者跨线程共享**不可变版本**（[`ModelVersion`]）——版本内
//! 全部内容（槽位、`Arc<Chunk>`）发布后不再变动。发布 = `Arc` 原子替换，
//! 无锁、无 COW 竞争（设计报告 §2"整体 Arc 快照"）。
//!
//! ## 两级存储形态（设计报告 §2 / §3）
//!
//! ```text
//! Storage
//! ├─ Slab（小实体，≤16 区块/轴）  一维平铺槽位数组，移位寻址，无哈希
//! └─ RegionTable（大实体）        区域哈希表（完整区域坐标 → 512 槽瓦片）
//! ```
//!
//! 起始形态为最小档位 slab；编辑越界时按内容 AABB 扩档（居中放置），
//! 任轴超过 16 区块即整体迁移区域表。迁移是单向的：slab → 区域表，
//! 数据结构始终在"平铺数组家族"内演进（设计报告 §7 总结）。
//!
//! ## 坐标
//!
//! 全部为**实体局部坐标**（带符号 `i32`，见 [`I3`]）；体素 → 区块 =
//! 算术右移 5，区块 → 区域 = 算术右移 3。负坐标由补码位运算正确处理。
//!
//! ## 模块布局
//!
//! ```text
//! model/
//! ├── mod.rs      # VoxelModel / ModelVersion / Storage / 公共 API
//! ├── coord.rs    # I3 · Aabb · RegionKey（兼容编码）· 乘法混合哈希
//! ├── slot.rs     # Slot 三态 · 块级 AABB（掩码层计算）
//! ├── slab.rs     # Slab：2 的幂平铺（小实体）
//! ├── regions.rs  # Region / RegionTable：区域哈希表（大实体）
//! └── edit.rs     # ModelEdit：模型级修改事务（上卷区块级 COW）
//! ```

pub(crate) mod coord;
mod edit;
mod regions;
mod slab;
mod slot;

pub use coord::{Aabb, I3, I3Ops, RegionKey};
pub use edit::{ModelEdit, PreparedEdit};
pub use slot::Slot;

use std::collections::VecDeque;
use std::sync::Arc;

use crate::symbol::Symbol;
use edit::ModelWork;
use regions::RegionTable;
use slab::Slab;

/// 版本脏区块集合：本版本相对**前一版本**被修改过的完整区块坐标（字典序去重）。
///
/// 每个版本发布时记录（见 [`ModelVersion::dirty_blocks`]）；跨版本对比由
/// [`VoxelModel::dirty_blocks_between`] 合并多个版本并去重。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DirtySet(Vec<I3>);

/// 单个区块的变更记录（渲染增量的**体素粒度**输入，PLAN §6.1）。
///
/// 三个字段并存是有意为之，不是过渡设计：
///
/// - [`Self::block`] 是**分层键**：对齐存储区域布局，供条带缓存
///   的区块索引基、六面邻居光晕来源定位、历史淘汰时的整块回退单位使用。
/// - [`Self::local_aabb`] 给出块内局部变更范围（含边界）：单点编辑产生
///   `1×1×1`，多点编辑的包围盒可能也覆盖未修改的格。
/// - [`Self::whole_block`] 是**逃逸阀**：整块清空、`Uniform` 升降态、整块
///   替换等无法用单 AABB 精确描述的修改置 `true`，消费者必须考虑整个区块。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BlockChange {
    /// 区块坐标（分层键，不是性能妥协）。
    pub block: I3,
    /// 块内局部变化 AABB（含边界；`whole_block` 时语义为整块）。
    pub local_aabb: Aabb,
    /// 该区块最后一次变化对应的模型版本号（单调递增）。
    pub block_revision: u64,
    /// 本版本该区块是否发生过体素删除（潜在 AABB 收缩）。
    pub cleared: bool,
    /// 无法用局部 AABB 表达时按整块处理。
    pub whole_block: bool,
}

/// 不可变版本随带的**体素级变更日志**：`source_revision -> target` 之间每个
/// 脏区块的精确变化范围。
///
/// 日志只描述体素变化，不依赖渲染几何。渲染侧自行派生受影响的编译块与面邻。
/// `source_revision` 是本日志起点版本号，`changes` 按区块坐标字典序排列。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChangeJournal {
    /// 本日志起点版本号（`changes` 相对它的增量；首个版本为 0）。
    pub source_revision: u64,
    /// 脏区块变更（按区块坐标字典序，每区块至多一项）。
    pub changes: Vec<BlockChange>,
}

impl DirtySet {
    /// 从完整区块坐标构建（按 x、y、z 字典序排序去重）。
    pub(crate) fn from_blocks(blocks: impl IntoIterator<Item = I3>) -> Self {
        let mut v: Vec<I3> = blocks.into_iter().collect();
        v.sort_unstable_by_key(|b| b.to_array());
        v.dedup();
        Self(v)
    }

    /// 迭代完整区块坐标。
    pub(crate) fn iter(&self) -> impl Iterator<Item = I3> + '_ {
        self.0.iter().copied()
    }
}

/// 版本区间脏区块迭代器（去重后的区块坐标，按 x、y、z 字典序）。
///
/// 由 [`VoxelModel::dirty_blocks_between`] 返回；`Item = I3`（区块坐标）。
pub struct DirtyBlocks {
    inner: std::vec::IntoIter<I3>,
}

impl Iterator for DirtyBlocks {
    type Item = I3;
    #[inline]
    fn next(&mut self) -> Option<I3> {
        self.inner.next()
    }
}

/// 版本脏区块历史：**只存 (版本号, 脏区块集合)**，不持有版本本体。
///
/// 环形缓冲（最旧条目自动淘汰）——版本本体可被读者自由持有（Arc），
/// 但模型的对比查询只依赖这个轻量日志。
#[derive(Debug, Clone)]
pub(crate) struct VersionLog {
    entries: VecDeque<(u64, DirtySet)>,
    capacity: usize,
}

impl VersionLog {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            entries: VecDeque::with_capacity(capacity),
            capacity,
        }
    }

    /// 追加一个版本；超过容量时淘汰最旧条目。
    pub(crate) fn push(&mut self, version: u64, dirty: DirtySet) {
        if self.entries.len() == self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back((version, dirty));
    }

    /// 历史中最旧的版本号（无历史为 `None`）。
    pub(crate) fn oldest(&self) -> Option<u64> {
        self.entries.front().map(|(v, _)| *v)
    }

    /// 迭代 `(from, to]` 区间内各版本的脏区块（未去重，供合并）。
    fn between(&self, from: u64, to: u64, acc: &mut Vec<I3>) {
        for (v, dirty) in &self.entries {
            if *v > from && *v <= to {
                acc.extend_from_slice(&dirty.0);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 存储形态
// ---------------------------------------------------------------------------

/// 存储形态：两级递进（slab → 区域表，单向迁移）。
#[derive(Debug, Clone)]
pub(crate) enum Storage {
    /// 小实体：2 的幂填充平铺（≤16 区块/轴）。
    Slab(Slab),
    /// 大实体：区域哈希表 + 512 槽平铺瓦片。
    RegionTable(RegionTable),
}

impl Storage {
    /// 空存储（最小档位 slab）。
    pub(crate) fn empty() -> Self {
        Storage::Slab(Slab::empty())
    }

    /// 非空区块数。
    pub(crate) fn occupied_blocks(&self) -> u32 {
        match self {
            Storage::Slab(s) => s.occupied(),
            Storage::RegionTable(rt) => rt.occupied_blocks(),
        }
    }

    /// 全量遍历非空槽（结算点/读者使用）。
    pub(crate) fn for_each_block(&self, f: impl FnMut(I3, &Slot)) {
        match self {
            Storage::Slab(s) => s.for_each_block(f),
            Storage::RegionTable(rt) => rt.for_each_block(f),
        }
    }
}

/// 存储形态标识（调试/统计/测试）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StorageKind {
    /// 2 的幂平铺 slab。
    Slab,
    /// 区域哈希表。
    RegionTable,
}

// ---------------------------------------------------------------------------
// 模型头与不可变版本
// ---------------------------------------------------------------------------

/// 模型头：版本戳 · 非空区块计数 · 内容 AABB（设计报告 §2.1 块头）。
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct ModelHeader {
    /// 版本戳：每次发布 +1（空发布不递增）。
    pub(crate) version: u64,
    /// 非空区块计数。
    pub(crate) occupied_blocks: u32,
    /// 内容 AABB（体素坐标，含边界；空模型为 `None`）。
    pub(crate) aabb: Option<Aabb>,
}

/// 一个**不可变模型版本**：发布后全部内容不再变动，可跨线程共享。
///
/// 由 [`VoxelModel::snapshot`] 获得（O(1) Arc 克隆）；消费方（网格化 /
/// 物理 / 射线 / 保存）以它为准，无需任何锁。
#[derive(Debug, Clone)]
pub struct ModelVersion {
    predecessor: std::sync::Weak<ModelVersion>,
    pub(crate) storage: Storage,
    pub(crate) header: ModelHeader,
    /// 本版本相对前一版本的脏区块（有序去重）。
    dirty: DirtySet,
    /// 本版本相对前一版本的体素级变更日志（渲染增量输入）。
    journal: ChangeJournal,
}

impl ModelVersion {
    /// Exact one-step lineage for incremental consumers. Does not pin past storage.
    pub fn follows(&self, base: &Arc<Self>) -> bool {
        self.predecessor.as_ptr() == Arc::as_ptr(base)
    }

    /// 空版本（内部构造）。
    pub(crate) fn empty() -> Self {
        Self {
            storage: Storage::empty(),
            predecessor: std::sync::Weak::new(),
            header: ModelHeader::default(),
            dirty: DirtySet::default(),
            journal: ChangeJournal::default(),
        }
    }

    /// 版本戳。
    #[inline]
    pub fn version(&self) -> u64 {
        self.header.version
    }

    /// 非空区块数。
    #[inline]
    pub fn occupied_blocks(&self) -> u32 {
        self.header.occupied_blocks
    }

    /// 占据体素总数（遍历非空块求和；调试/统计用）。
    pub fn occupied_voxels(&self) -> u64 {
        let mut total = 0u64;
        self.for_each_block(|_, slot| total += u64::from(slot.occupied_voxels()));
        total
    }

    /// 内容 AABB（含边界；空模型为 `None`）。
    #[inline]
    pub fn aabb(&self) -> Option<Aabb> {
        self.header.aabb
    }

    /// 存储形态。
    #[inline]
    pub fn storage_kind(&self) -> StorageKind {
        match self.storage {
            Storage::Slab(_) => StorageKind::Slab,
            Storage::RegionTable(_) => StorageKind::RegionTable,
        }
    }

    /// 本版本相对**前一版本**的脏区块（区块坐标，按 x、y、z 字典序去重）。
    ///
    /// 用途：增量消费（网格重发、物理重烘焙、网络同步）——发布时只有
    /// 这些区块发生了变化；跨多个版本的合并见 [`VoxelModel::dirty_blocks_between`]。
    pub fn dirty_blocks(&self) -> impl Iterator<Item = I3> + '_ {
        self.dirty.iter()
    }

    /// 本版本脏区块数。
    #[inline]
    pub fn dirty_count(&self) -> usize {
        self.dirty.0.len()
    }

    /// 本版本相对前一版本的**体素级变更日志**（渲染增量输入，PLAN §6.1）。
    ///
    /// 首个版本（版本 0，空模型）的日志为空；每个发布版本记录
    /// `source_revision`（上一版本号）与脏区块的精确变化范围。消费方按
    /// 「上一版本 + 本日志」做增量重建；日志不可得时退化为
    /// [`Self::dirty_blocks`] / 全量（见 [`VoxelModel::dirty_blocks_between`]）。
    #[inline]
    pub fn journal(&self) -> &ChangeJournal {
        &self.journal
    }

    /// 读单个体素（范围外为空气）。
    pub fn symbol_at(&self, v: I3) -> Symbol {
        let b = v.block();
        let l = v.in_block();
        match &self.storage {
            Storage::Slab(slab) => {
                if slab.contains(b) {
                    slab.slot(b).read(l)
                } else {
                    Symbol::AIR
                }
            }
            Storage::RegionTable(rt) => match rt.region(b.region()) {
                Some(r) => r.slot(b.in_region()).read(l),
                None => Symbol::AIR,
            },
        }
    }

    /// 取区块坐标的槽位（区块不在存储中 → `None`，即全空气）。
    ///
    /// 网格化 / 物理等消费方按区块取槽后，可借 [`Slot::Chunk`] 的掩码层
    /// （[`crate::Chunk::plane_summary`] / [`crate::Chunk::row_mask_xy`]）
    /// 做稀疏扫描，避免逐体素查询；跨区块邻居仍走 [`Self::symbol_at`]。
    ///
    /// 语义与 [`Self::symbol_at`] 一致：`None` = 空气（slab 越界 / 区域
    /// 不存在）；`Some(Slot::Empty)` 理论上可能出现在区域表内，同样视为空气。
    pub fn block_slot(&self, b: I3) -> Option<&Slot> {
        match &self.storage {
            Storage::Slab(slab) => {
                if slab.contains(b) {
                    Some(slab.slot(b))
                } else {
                    None
                }
            }
            Storage::RegionTable(rt) => rt.region(b.region()).map(|r| r.slot(b.in_region())),
        }
    }

    /// 全量遍历非空槽（`(区块坐标, &Slot)`；slab 顺序扫、区域表逐区域扫，
    /// 不保证全局坐标字典序）。
    pub fn for_each_block(&self, f: impl FnMut(I3, &Slot)) {
        self.storage.for_each_block(f);
    }
}

// ---------------------------------------------------------------------------
// 模型仓库（单写者 + 版本发布）
// ---------------------------------------------------------------------------

/// 单写者模型仓库：持有当前版本的 `Arc`，负责发布新版本。
///
/// - **读者**：`snapshot()` 克隆当前版本指针（O(1)），跨线程自由读；
/// - **写者**：`begin_edit()` 需 `&mut self`（编译期强制唯一事务），
///   `publish` 时 `Arc` 原子替换——旧版本被在途读者自然持有；
/// - **脏区块历史**：每次发布记录 (版本号, 脏区块集合)，供跨版本对比
///   （[`Self::dirty_blocks_between`]），环形缓冲自动淘汰最旧条目。
#[derive(Debug, Clone)]
pub struct VoxelModel {
    current: Arc<ModelVersion>,
    log: VersionLog,
}

/// 版本脏区块历史默认容量（最近 64 个版本的脏集合；更旧的对比返回 `None`，
/// 调用方须退化为全量同步）。
pub const DEFAULT_HISTORY_CAPACITY: usize = 64;

impl Default for VoxelModel {
    fn default() -> Self {
        Self::empty()
    }
}

impl VoxelModel {
    /// 空模型（版本 0，无内容，历史容量 [`DEFAULT_HISTORY_CAPACITY`]）。
    pub fn empty() -> Self {
        Self::with_history_capacity(DEFAULT_HISTORY_CAPACITY)
    }

    /// 空模型，指定版本脏区块历史的容量（环形缓冲，最旧自动淘汰）。
    pub fn with_history_capacity(capacity: usize) -> Self {
        Self {
            current: Arc::new(ModelVersion::empty()),
            log: VersionLog::new(capacity),
        }
    }

    /// 当前版本快照（O(1) Arc 克隆；发布后仍可继续持有旧版本）。
    #[inline]
    pub fn snapshot(&self) -> Arc<ModelVersion> {
        Arc::clone(&self.current)
    }

    pub fn fork(&self) -> Self {
        Self {
            current: self.snapshot(),
            log: VersionLog::new(self.log.capacity),
        }
    }

    /// 开始**模型级修改事务**：跨区块批量编辑 + 单次发布。
    pub fn begin_edit(&mut self) -> ModelEdit<'_> {
        // 先克隆当前版本（不可变借用结束于语句），再移交 `&mut self`。
        let base = Arc::clone(&self.current);
        ModelEdit {
            model: self,
            base,
            work: ModelWork::new(),
        }
    }

    /// 版本戳。
    #[inline]
    pub fn version(&self) -> u64 {
        self.current.version()
    }

    /// 非空区块数。
    #[inline]
    pub fn occupied_blocks(&self) -> u32 {
        self.current.occupied_blocks()
    }

    /// 占据体素总数。
    #[inline]
    pub fn occupied_voxels(&self) -> u64 {
        self.current.occupied_voxels()
    }

    /// 内容 AABB。
    #[inline]
    pub fn aabb(&self) -> Option<Aabb> {
        self.current.aabb()
    }

    /// 读单个体素。
    #[inline]
    pub fn symbol_at(&self, v: I3) -> Symbol {
        self.current.symbol_at(v)
    }

    /// 全量遍历非空槽。
    #[inline]
    pub fn for_each_block(&self, f: impl FnMut(I3, &Slot)) {
        self.current.for_each_block(f);
    }

    /// 迭代从版本 `from`（**不含**）到版本 `to`（含）之间所有版本的脏区块
    /// **并集**（区块坐标，按 x、y、z 字典序去重）。
    ///
    /// 典型用途：增量同步/增量烘焙——客户端上次同步到 `from`，现在以 `to`
    /// （当前版本快照）对比，返回的每个区块都需要重处理。
    ///
    /// - `from >= to.version()` → 空区间，返回空迭代器；
    /// - `from` 早于版本历史起点（该版本的脏集合已被环形缓冲淘汰）→
    ///   `None`，调用方须退化为**全量**处理。
    pub fn dirty_blocks_between(&self, from: u64, to: &ModelVersion) -> Option<DirtyBlocks> {
        let to_v = to.version();
        // Detached candidates have a journal, not an entry in this history.
        if to_v > self.version() {
            return None;
        }
        if from >= to_v {
            return Some(DirtyBlocks {
                inner: Vec::new().into_iter(),
            });
        }
        // 历史最旧条目 = from+1 时恰好全覆盖；更旧则部分丢失 → 需全量。
        let oldest = self.log.oldest()?;
        if from.saturating_add(1) < oldest {
            return None;
        }
        let mut acc = Vec::new();
        self.log.between(from, to_v, &mut acc);
        acc.sort_unstable_by_key(|b| b.to_array());
        acc.dedup();
        Some(DirtyBlocks {
            inner: acc.into_iter(),
        })
    }

    pub fn any_dirty_between(
        &self,
        from: u64,
        to: &ModelVersion,
        mut predicate: impl FnMut(I3) -> bool,
    ) -> Option<bool> {
        if to.version() > self.version() {
            return None;
        }
        if from >= to.version() {
            return Some(false);
        }
        if from.saturating_add(1) < self.log.oldest()? {
            return None;
        }
        Some(
            self.log
                .entries
                .iter()
                .filter(|(revision, _)| *revision > from && *revision <= to.version())
                .any(|(_, dirty)| dirty.iter().any(&mut predicate)),
        )
    }
}

// ---------------------------------------------------------------------------
// 单元测试
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Chunk;
    use crate::EditError;
    use crate::consts::MAX_SYMBOLS;
    use std::collections::{HashMap, HashSet};

    #[test]
    fn dirty_predicate_streams_history_and_reports_missing_range() {
        let mut model = VoxelModel::with_history_capacity(1);
        let mut edit = model.begin_edit();
        edit.set(I3::ZERO, Symbol::from_geometry(1, 1)).unwrap();
        edit.publish();
        let first = model.version();
        let mut edit = model.begin_edit();
        edit.set(I3::new(64, 0, 0), Symbol::from_geometry(1, 1))
            .unwrap();
        edit.publish();
        let snapshot = model.snapshot();
        assert_eq!(
            model.any_dirty_between(first, &snapshot, |cell| cell == I3::new(2, 0, 0)),
            Some(true)
        );
        assert_eq!(
            model.any_dirty_between(first, &snapshot, |cell| cell == I3::ZERO),
            Some(false)
        );
        assert_eq!(model.any_dirty_between(0, &snapshot, |_| false), None);
        assert_eq!(
            model.any_dirty_between(snapshot.version(), &snapshot, |_| true),
            Some(false)
        );
    }

    /// 确定性 LCG（与 dense 层测试同款）。
    struct Lcg(u32);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            self.0
        }
    }

    fn sym(shape: u8, material: u8) -> Symbol {
        Symbol::from_geometry(shape, material)
    }

    /// IVec3 无 `Ord`（glam 仅实现 PartialEq），测试排序按 `(x, y, z)` 元组。
    fn sort_i3(v: &mut [I3]) {
        v.sort_by_key(|a| (a.x, a.y, a.z));
    }

    /// 从模型构建体素级神谕（`(x,y,z) → Symbol`，仅非空气）。
    fn truth_of(model: &VoxelModel) -> HashMap<(i32, i32, i32), Symbol> {
        let mut truth = HashMap::new();
        model.for_each_block(|b, slot| {
            let bx = b.x * 32;
            let by = b.y * 32;
            let bz = b.z * 32;
            match slot {
                Slot::Empty => panic!("遍历不应含空槽"),
                Slot::Uniform(u) => {
                    for z in 0..32 {
                        for y in 0..32 {
                            for x in 0..32 {
                                truth.insert((bx + x, by + y, bz + z), u.symbol());
                            }
                        }
                    }
                }
                Slot::Chunk(c) => {
                    for row in c.nonempty_rows().iter() {
                        let z = row / 32;
                        let y = row % 32;
                        let mask = c.row_mask(row);
                        for x in 0..32 {
                            if (mask >> x) & 1 == 1 {
                                truth.insert(
                                    (bx + x as i32, by + y as i32, bz + z as i32),
                                    c.symbol(x, y, z),
                                );
                            }
                        }
                    }
                }
            }
        });
        truth
    }

    /// 严格校验：模型与神谕逐体素一致（AABB / 遍历覆盖 / 计数）。
    fn assert_model_matches_truth(model: &VoxelModel, truth: &HashMap<(i32, i32, i32), Symbol>) {
        // AABB。
        let expect_aabb = if truth.is_empty() {
            None
        } else {
            let mut min = (i32::MAX, i32::MAX, i32::MAX);
            let mut max = (i32::MIN, i32::MIN, i32::MIN);
            for &(x, y, z) in truth.keys() {
                min.0 = min.0.min(x);
                min.1 = min.1.min(y);
                min.2 = min.2.min(z);
                max.0 = max.0.max(x);
                max.1 = max.1.max(y);
                max.2 = max.2.max(z);
            }
            Some(Aabb {
                min: I3::new(min.0, min.1, min.2),
                max: I3::new(max.0, max.1, max.2),
            })
        };
        assert_eq!(model.aabb(), expect_aabb, "AABB 与神谕不一致");

        // 遍历覆盖 + 逐体素。
        let mut seen: HashSet<(i32, i32, i32)> = HashSet::new();
        model.for_each_block(|b, slot| {
            let bx = b.x * 32;
            let by = b.y * 32;
            let bz = b.z * 32;
            match slot {
                Slot::Empty => panic!("遍历不应含空槽"),
                Slot::Uniform(u) => {
                    for z in 0..32 {
                        for y in 0..32 {
                            for x in 0..32 {
                                let p = (bx + x, by + y, bz + z);
                                assert_eq!(
                                    truth.get(&p).copied(),
                                    Some(u.symbol()),
                                    "uniform 体素 {p:?} 与神谕不一致"
                                );
                                seen.insert(p);
                            }
                        }
                    }
                }
                Slot::Chunk(c) => {
                    for row in c.nonempty_rows().iter() {
                        let z = row / 32;
                        let y = row % 32;
                        let mask = c.row_mask(row);
                        for x in 0..32 {
                            if (mask >> x) & 1 == 1 {
                                let p = (bx + x as i32, by + y as i32, bz + z as i32);
                                let s = c.symbol(x, y, z);
                                assert!(!s.is_air());
                                assert_eq!(
                                    truth.get(&p).copied(),
                                    Some(s),
                                    "体素 {p:?} 与神谕不一致"
                                );
                                seen.insert(p);
                            }
                        }
                    }
                }
            }
        });
        for p in truth.keys() {
            assert!(seen.contains(p), "神谕点 {p:?} 未被模型遍历覆盖");
        }

        // 计数。
        let mut blocks = HashSet::new();
        for &(x, y, z) in truth.keys() {
            blocks.insert((x >> 5, y >> 5, z >> 5));
        }
        assert_eq!(
            model.occupied_blocks(),
            blocks.len() as u32,
            "非空区块数与神谕不一致"
        );
    }

    #[test]
    fn empty_model_is_truly_empty() {
        let m = VoxelModel::empty();
        assert_eq!(m.version(), 0);
        assert_eq!(m.occupied_blocks(), 0);
        assert_eq!(m.occupied_voxels(), 0);
        assert_eq!(m.aabb(), None);
        assert_eq!(m.symbol_at(I3::new(0, 0, 0)), Symbol::AIR);
        assert_eq!(m.symbol_at(I3::new(-999, 999, 0)), Symbol::AIR);
        assert_model_matches_truth(&m, &HashMap::new());
    }

    #[test]
    fn set_and_read_roundtrip() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set(I3::new(3, 4, 5), sym(1, 2)).unwrap();
            // 事务内可见。
            assert_eq!(e.get(I3::new(3, 4, 5)), sym(1, 2));
            e.publish();
        }
        assert_eq!(m.symbol_at(I3::new(3, 4, 5)), sym(1, 2));
        assert_eq!(m.symbol_at(I3::new(4, 4, 5)), Symbol::AIR);
        assert_eq!(m.occupied_blocks(), 1);
        assert_eq!(m.occupied_voxels(), 1);
        assert_eq!(m.aabb(), Some(Aabb::point(I3::new(3, 4, 5))));
        assert_eq!(m.version(), 1);
    }

    #[test]
    fn cross_chunk_and_negative_coords() {
        let mut m = VoxelModel::empty();
        let mut e = m.begin_edit();
        // 三个象限的体素（跨块、含负坐标）。
        e.set(I3::new(-1, 0, 0), sym(1, 1)).unwrap();
        e.set(I3::new(32, 0, 0), sym(2, 2)).unwrap();
        e.set(I3::new(0, -32, 64), sym(3, 3)).unwrap();
        e.publish();
        assert_eq!(m.symbol_at(I3::new(-1, 0, 0)), sym(1, 1));
        assert_eq!(m.symbol_at(I3::new(0, 0, 0)), Symbol::AIR);
        assert_eq!(m.symbol_at(I3::new(32, 0, 0)), sym(2, 2));
        assert_eq!(m.symbol_at(I3::new(0, -32, 64)), sym(3, 3));
        assert_eq!(m.occupied_blocks(), 3);
        assert_eq!(
            m.aabb(),
            Some(Aabb {
                min: I3::new(-1, -32, 0),
                max: I3::new(32, 0, 64),
            })
        );
    }

    #[test]
    fn transaction_discard_drops_edits() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set(I3::new(0, 0, 0), sym(1, 1)).unwrap();
            e.discard();
        }
        assert_eq!(m.occupied_blocks(), 0);
        assert_eq!(m.version(), 0, "放弃编辑不得推进版本");
        assert_eq!(m.symbol_at(I3::new(0, 0, 0)), Symbol::AIR);
    }

    #[test]
    fn snapshot_is_cow_against_later_edits() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set(I3::new(0, 0, 0), sym(1, 1)).unwrap();
            e.publish();
        }
        let snap = m.snapshot();
        {
            let mut e = m.begin_edit();
            e.set(I3::new(1, 0, 0), sym(2, 2)).unwrap();
            e.set(I3::new(0, 0, 0), sym(9, 9)).unwrap();
            e.publish();
        }
        // 旧快照不受后续编辑影响（模型级 COW）。
        assert_eq!(snap.symbol_at(I3::new(0, 0, 0)), sym(1, 1));
        assert_eq!(snap.symbol_at(I3::new(1, 0, 0)), Symbol::AIR);
        assert_eq!(snap.version(), 1);
        // 新版本独立。
        assert_eq!(m.symbol_at(I3::new(0, 0, 0)), sym(9, 9));
        assert_eq!(m.version(), 2);
    }

    #[test]
    fn grow_slab_expands_automatically() {
        let mut m = VoxelModel::empty();
        let mut e = m.begin_edit();
        // 远距写入触发扩档（居中放置，内容保持）。
        e.set(I3::new(0, 0, 0), sym(1, 1)).unwrap();
        e.set(I3::new(300, 0, 0), sym(2, 2)).unwrap();
        e.set(I3::new(0, -250, 0), sym(3, 3)).unwrap();
        e.publish();
        assert!(matches!(m.snapshot().storage_kind(), StorageKind::Slab));
        assert_eq!(m.symbol_at(I3::new(0, 0, 0)), sym(1, 1));
        assert_eq!(m.symbol_at(I3::new(300, 0, 0)), sym(2, 2));
        assert_eq!(m.symbol_at(I3::new(0, -250, 0)), sym(3, 3));
        assert_eq!(m.occupied_blocks(), 3);
    }

    #[test]
    fn migrate_to_region_table_when_span_exceeds_sixteen_blocks() {
        let mut m = VoxelModel::empty();
        let mut e = m.begin_edit();
        // 跨度 > 512 体素（>16 区块）→ 迁移区域表。
        e.set(I3::new(0, 0, 0), sym(1, 1)).unwrap();
        e.set(I3::new(600, 0, 0), sym(2, 2)).unwrap();
        e.publish();
        assert_eq!(
            m.snapshot().storage_kind(),
            StorageKind::RegionTable,
            "超 16 区块必须迁移"
        );
        assert_eq!(m.symbol_at(I3::new(0, 0, 0)), sym(1, 1));
        assert_eq!(m.symbol_at(I3::new(600, 0, 0)), sym(2, 2));
        assert_eq!(m.occupied_blocks(), 2);
        assert_eq!(
            m.aabb(),
            Some(Aabb {
                min: I3::ZERO,
                max: I3::new(600, 0, 0)
            })
        );

        // 迁移后继续编辑（含负坐标）。
        let mut e = m.begin_edit();
        e.set(I3::new(-100, 50, -80), sym(3, 3)).unwrap();
        e.publish();
        assert_eq!(m.symbol_at(I3::new(-100, 50, -80)), sym(3, 3));
        assert_eq!(m.occupied_blocks(), 3);
    }

    #[test]
    fn migrate_preserves_existing_blocks() {
        let mut m = VoxelModel::empty();
        // 先在 slab 形态写满一片，再触发迁移，验证内容零丢失。
        let mut truth = HashMap::new();
        {
            let mut e = m.begin_edit();
            for i in 0..8 {
                for j in 0..8 {
                    let v = I3::new(i * 4, j * 4, 0);
                    e.set(v, sym(1, (i + j) as u8 + 1)).unwrap();
                    truth.insert((v.x, v.y, v.z), sym(1, (i + j) as u8 + 1));
                }
            }
            e.set(I3::new(600, 0, 0), sym(9, 9)).unwrap();
            e.publish();
        }
        truth.insert((600, 0, 0), sym(9, 9));
        assert_model_matches_truth(&m, &truth);
    }

    #[test]
    fn uniform_slot_materializes_on_edit() {
        let mut m = VoxelModel::empty();
        // 整块均匀填充（Uniform 产生路径）。
        {
            let mut e = m.begin_edit();
            e.set_block_uniform(I3::new(0, 0, 0), sym(1, 7)).unwrap();
            e.publish();
        }
        assert_eq!(m.occupied_blocks(), 1);
        assert_eq!(m.occupied_voxels(), 32 * 32 * 32);
        assert_eq!(m.symbol_at(I3::new(31, 31, 31)), sym(1, 7));
        assert!(matches!(
            m.snapshot().block_slot(I3::ZERO),
            Some(Slot::Uniform(_))
        ));

        // 升态：编辑均匀块中的一个体素 → 物化为 Chunk，其余保持。
        {
            let mut e = m.begin_edit();
            e.set(I3::new(5, 5, 5), sym(1, 1)).unwrap();
            e.publish();
        }
        assert_eq!(m.symbol_at(I3::new(5, 5, 5)), sym(1, 1));
        assert_eq!(m.symbol_at(I3::new(6, 5, 5)), sym(1, 7));
        assert_eq!(m.symbol_at(I3::new(31, 31, 31)), sym(1, 7));
        assert_eq!(m.occupied_blocks(), 1);
        assert_eq!(m.occupied_voxels(), 32 * 32 * 32);

        // 均匀块内删除：升态 + 删一个体素。
        {
            let mut e = m.begin_edit();
            e.set(I3::new(5, 5, 5), Symbol::AIR).unwrap();
            e.publish();
        }
        assert_eq!(m.symbol_at(I3::new(5, 5, 5)), Symbol::AIR);
        assert_eq!(m.symbol_at(I3::new(6, 5, 5)), sym(1, 7));
        assert_eq!(m.occupied_voxels(), 32 * 32 * 32 - 1);

        // 整块清空（uniform 槽 → Empty 销槽）。
        {
            let mut e = m.begin_edit();
            e.clear_block(I3::new(0, 0, 0)).unwrap();
            e.publish();
        }
        assert_eq!(m.occupied_blocks(), 0);
        assert_eq!(m.aabb(), None);
        assert_eq!(m.symbol_at(I3::new(6, 5, 5)), Symbol::AIR);
    }

    #[test]
    fn delete_shrinks_aabb() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set(I3::new(0, 0, 0), sym(1, 1)).unwrap();
            e.set(I3::new(10, 20, 30), sym(2, 2)).unwrap();
            e.set(I3::new(5, 5, 5), sym(3, 3)).unwrap();
            e.publish();
        }
        assert_eq!(
            m.aabb(),
            Some(Aabb {
                min: I3::ZERO,
                max: I3::new(10, 20, 30)
            })
        );

        // 删除非边界点 → AABB 不变。
        {
            let mut e = m.begin_edit();
            e.set(I3::new(5, 5, 5), Symbol::AIR).unwrap();
            e.publish();
        }
        assert_eq!(
            m.aabb(),
            Some(Aabb {
                min: I3::ZERO,
                max: I3::new(10, 20, 30)
            })
        );

        // 删除边界点（max 角）→ AABB 收缩。
        {
            let mut e = m.begin_edit();
            e.set(I3::new(10, 20, 30), Symbol::AIR).unwrap();
            e.publish();
        }
        assert_eq!(
            m.aabb(),
            Some(Aabb {
                min: I3::ZERO,
                max: I3::new(0, 0, 0)
            })
        );

        // 删除最后一个点 → 空。
        {
            let mut e = m.begin_edit();
            e.set(I3::new(0, 0, 0), Symbol::AIR).unwrap();
            e.publish();
        }
        assert_eq!(m.aabb(), None);
        assert_eq!(m.occupied_blocks(), 0);
    }

    #[test]
    fn block_slot_lookup_matches_symbol_at() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set_block_uniform(I3::new(0, 0, 0), sym(1, 1)).unwrap();
            e.set(I3::new(100, 0, 0), sym(2, 2)).unwrap();
            e.publish();
        }
        // 区块 (0,0,0) → Uniform 槽。
        let s = m.snapshot();
        assert!(matches!(s.block_slot(I3::ZERO), Some(Slot::Uniform(_))));
        // 区块 (3,0,0) → Chunk 槽（体素 (100,0,0) = 块 (3,0,0) 内 (4,0,0)）。
        assert!(matches!(
            s.block_slot(I3::new(3, 0, 0)),
            Some(Slot::Chunk(_))
        ));
        // 空区块（slab 越界 / 区域不存在）→ None。
        assert!(s.block_slot(I3::new(1000, 1000, 1000)).is_none());
        // block_slot 与 symbol_at 语义一致：slot 读 == 点读。
        for b in [I3::ZERO, I3::new(3, 0, 0), I3::new(-5, 2, 7)] {
            for l in [I3::ZERO, I3::new(31, 31, 31), I3::new(7, 0, 0)] {
                let want = s.symbol_at(b * 32 + l);
                let got = s
                    .block_slot(b)
                    .map(|slot| slot.read(l))
                    .unwrap_or(Symbol::AIR);
                assert_eq!(got, want, "区块 {b:?} 局部 {l:?} 读取不一致");
            }
        }
    }

    #[test]
    fn empty_publish_is_noop_and_version_stays() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set(I3::new(0, 0, 0), sym(1, 1)).unwrap();
            e.publish();
        }
        let v = m.version();
        // 同符号写入、空槽写空气 → 空发布，版本不递增。
        {
            let mut e = m.begin_edit();
            e.set(I3::new(0, 0, 0), sym(1, 1)).unwrap();
            e.set(I3::new(100, 100, 100), Symbol::AIR).unwrap();
            e.publish();
        }
        assert_eq!(m.version(), v);
        assert_eq!(m.occupied_blocks(), 1);
    }

    #[test]
    fn version_bumps_on_each_publish() {
        let mut m = VoxelModel::empty();
        for i in 0..3 {
            let mut e = m.begin_edit();
            e.set(I3::new(i, 0, 0), sym(1, 1)).unwrap();
            e.publish();
            assert_eq!(m.version(), (i + 1) as u64);
        }
    }

    #[test]
    fn clear_block_destroys_slot() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set(I3::new(1, 2, 3), sym(1, 1)).unwrap();
            e.publish();
        }
        assert_eq!(m.occupied_blocks(), 1);
        {
            let mut e = m.begin_edit();
            e.clear_block(I3::new(0, 0, 0)).unwrap();
            e.publish();
        }
        assert_eq!(m.occupied_blocks(), 0);
        assert_eq!(m.aabb(), None);
        // 再清一次空块 → 无操作（版本不递增）。
        let v = m.version();
        {
            let mut e = m.begin_edit();
            e.clear_block(I3::new(0, 0, 0)).unwrap();
            e.publish();
        }
        assert_eq!(m.version(), v);
    }

    #[test]
    fn thirty_third_symbol_publishes_without_touching_old_snapshot() {
        let mut m = VoxelModel::empty();
        // 填满 32 种符号。
        {
            let mut e = m.begin_edit();
            for i in 0..MAX_SYMBOLS as u16 {
                e.set(I3::new(i as i32, 0, 0), sym(1, i as u8)).unwrap();
            }
            e.publish();
        }
        let mut truth = truth_of(&m);
        let old = m.snapshot();
        let v = m.version();
        let added = sym(61, 200);
        let p = I3::new(5, 5, 5);
        {
            let mut e = m.begin_edit();
            e.set(p, added).unwrap();
            assert_eq!(e.get(p), added);
            e.publish();
        }
        assert_eq!(m.version(), v + 1);
        assert_eq!(old.symbol_at(p), Symbol::AIR);
        assert_eq!(old.version(), v);
        truth.insert((p.x, p.y, p.z), added);
        assert_model_matches_truth(&m, &truth);
        let Some(Slot::Chunk(wide)) = m.current.block_slot(I3::ZERO) else {
            panic!("符号多样的槽位必须保留直存块");
        };
        assert_eq!(wide.slots().len(), MAX_SYMBOLS + 1);
        assert!(wide.emission_table().is_none());
    }

    #[test]
    fn wide_block_batch_replacement_fill_and_uniform_keep_old_leases() {
        let mut m = VoxelModel::empty();
        let symbol = |idx: usize| sym(1 + (idx / 256) as u8, idx as u8);
        let wide = Arc::new(
            Chunk::from_fn(|x, y, z| {
                if z == 0 && y < 20 {
                    symbol(x + 32 * y)
                } else {
                    Symbol::AIR
                }
            })
            .unwrap(),
        );
        let mut e = m.begin_edit();
        e.set_block(I3::ZERO, Arc::clone(&wide)).unwrap();
        e.publish();
        let old = m.snapshot();
        let old_slot = old.block_slot(I3::ZERO).unwrap();
        let wide_lease = wide.requested_owned_bytes() + 2 * size_of::<usize>();
        assert_eq!(old_slot.retained_chunk_bytes(), wide_lease);
        assert_eq!(wide.slots().len(), 640);

        let fill = symbol(639);
        let mut e = m.begin_edit();
        e.fill(I3::ZERO, I3::new(31, 19, 0), fill).unwrap();
        e.publish();
        let filled = m.snapshot();
        let Some(Slot::Chunk(small)) = filled.block_slot(I3::ZERO) else {
            panic!("部分覆盖后仍必须保留直存块");
        };
        assert_eq!(small.occupied(), 640);
        assert_eq!(small.slots().len(), 1);
        assert_eq!(small.slots().count_of(0), 640);
        assert!(small.emission_table().is_some());
        assert_eq!(
            small.requested_owned_bytes(),
            Chunk::BASE_REQUESTED_OWNED_BYTES
        );
        assert_eq!(old_slot.retained_chunk_bytes(), wide_lease);
        assert_eq!(old.symbol_at(I3::ZERO), symbol(0));
        assert_eq!(filled.symbol_at(I3::ZERO), fill);

        let mut e = m.begin_edit();
        e.set_block_uniform(I3::ZERO, sym(1, 255)).unwrap();
        e.publish();
        let uniform = m.snapshot();
        assert!(matches!(
            uniform.block_slot(I3::ZERO),
            Some(Slot::Uniform(_))
        ));
        assert_eq!(uniform.symbol_at(I3::splat(31)), sym(1, 255));
        assert_eq!(filled.symbol_at(I3::splat(31)), Symbol::AIR);
        assert_eq!(old.symbol_at(I3::new(31, 19, 0)), symbol(639));
    }

    #[test]
    fn invalid_symbols_leave_model_unchanged_for_all_write_paths() {
        let mut m = VoxelModel::empty();
        let mut e = m.begin_edit();
        e.set(I3::ZERO, sym(61, 255)).unwrap();
        e.publish();
        let old = m.snapshot();
        let truth = truth_of(&m);
        let invalid = Symbol(u16::MAX);
        let err = Err(EditError::InvalidSymbol(invalid));
        {
            let mut e = m.begin_edit();
            assert_eq!(e.set(I3::ZERO, invalid), err);
            assert_eq!(e.fill(I3::splat(-65), I3::splat(65), invalid), err);
            assert_eq!(e.set_block_uniform(I3::ZERO, invalid), err);
            assert_eq!(e.get(I3::ZERO), sym(61, 255));
            e.publish();
        }
        assert!(Arc::ptr_eq(&m.snapshot(), &old));
        assert_model_matches_truth(&m, &truth);
    }

    #[test]
    fn region_fold_when_region_emptied() {
        // 迁移到区域表后清空整个区域 → 区域对象移除。
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set(I3::new(0, 0, 0), sym(1, 1)).unwrap();
            e.set(I3::new(600, 0, 0), sym(2, 2)).unwrap();
            e.publish();
        }
        assert_eq!(m.snapshot().storage_kind(), StorageKind::RegionTable);
        // 清空两个区块 → 区域全部折叠。
        {
            let mut e = m.begin_edit();
            e.clear_block(I3::new(0, 0, 0)).unwrap();
            e.clear_block(I3::new(18, 0, 0)).unwrap();
            e.publish();
        }
        assert_eq!(m.occupied_blocks(), 0);
        assert_eq!(m.aabb(), None);
        // 区域表应无区域残留（empty storage 仍为区域表形态但内容为空）。
        let snap = m.snapshot();
        if let Storage::RegionTable(rt) = &snap.storage {
            assert_eq!(rt.region_count(), 0, "全空区域必须折叠移除");
        } else {
            panic!("迁移后不应回到 slab");
        }
    }

    #[test]
    fn block_uniform_roundtrip_and_rewrite() {
        let mut m = VoxelModel::empty();
        // 两个均匀块 + 覆盖重写。
        {
            let mut e = m.begin_edit();
            e.set_block_uniform(I3::new(0, 0, 0), sym(1, 1)).unwrap();
            e.set_block_uniform(I3::new(1, 0, 0), sym(2, 2)).unwrap();
            e.publish();
        }
        assert_eq!(m.occupied_blocks(), 2);
        let v = m.version();
        {
            let mut e = m.begin_edit();
            // 同值重写 → 无操作。
            e.set_block_uniform(I3::new(0, 0, 0), sym(1, 1)).unwrap();
            e.publish();
        }
        assert_eq!(m.version(), v);
        {
            // 换值重写 + 覆盖同事务体素编辑。
            let mut e = m.begin_edit();
            e.set(I3::new(40, 0, 0), sym(9, 9)).unwrap();
            e.set_block_uniform(I3::new(1, 0, 0), sym(3, 3)).unwrap();
            e.publish();
        }
        assert_eq!(
            m.symbol_at(I3::new(40, 0, 0)),
            sym(3, 3),
            "块级覆盖应丢弃同事务体素编辑"
        );
        assert_eq!(m.symbol_at(I3::new(63, 31, 31)), sym(3, 3));
        assert_eq!(m.symbol_at(I3::new(10, 10, 10)), sym(1, 1));
    }

    #[test]
    fn random_fuzz_matches_truth() {
        let mut rng = Lcg(0xDEAD_BEEF);
        let mut m = VoxelModel::empty();
        let mut truth: HashMap<(i32, i32, i32), Symbol> = HashMap::new();
        // 跨度覆盖 ±300 体素：既触发扩档也触发迁移（>16 区块）。
        for step in 0..3000 {
            let v = I3::new(
                (rng.next() as i32 % 600) - 300,
                (rng.next() as i32 % 600) - 300,
                (rng.next() as i32 % 600) - 300,
            );
            // 符号池：空气 + 5 种。
            let s = match rng.next() % 6 {
                0 => Symbol::AIR,
                n => sym(1, n as u8),
            };
            let mut e = m.begin_edit();
            // 事务内读与神谕一致。
            assert_eq!(
                e.get(v),
                truth.get(&(v.x, v.y, v.z)).copied().unwrap_or(Symbol::AIR),
                "事务内读与神谕不一致（step={step}）"
            );
            e.set(v, s).unwrap();
            e.publish();
            if s.is_air() {
                truth.remove(&(v.x, v.y, v.z));
            } else {
                truth.insert((v.x, v.y, v.z), s);
            }
            if step % 100 == 0 {
                assert_model_matches_truth(&m, &truth);
            }
        }
        assert_model_matches_truth(&m, &truth);
        // 确保 fuzz 中确实发生过迁移。
        assert_eq!(m.snapshot().storage_kind(), StorageKind::RegionTable);
        // 并且非空。
        assert!(m.occupied_blocks() > 0);
    }

    #[test]
    fn traversal_covers_all_nonempty_blocks() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set_block_uniform(I3::new(-2, 0, 3), sym(1, 1)).unwrap();
            e.set(I3::new(100, 200, -300), sym(2, 2)).unwrap();
            e.publish();
        }
        let mut blocks = Vec::new();
        m.for_each_block(|b, slot| blocks.push((b, slot.occupied_voxels())));
        assert_eq!(blocks.len(), 2);
        assert!(blocks.contains(&(I3::new(-2, 0, 3), 32_768)));
        assert!(blocks.contains(&(I3::new(3, 6, -10), 1)));
    }

    #[test]
    fn multiple_edits_same_block_copy_once_semantics_hold() {
        // 同一事务内多次编辑同一区块：结果正确（复制次数由簿记保证，此处验证语义）。
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            for i in 0..100 {
                e.set(I3::new(i, 0, 0), sym(1, (i % 5) as u8 + 1)).unwrap();
            }
            // 清掉一半。
            for i in 0..50 {
                e.set(I3::new(i * 2, 0, 0), Symbol::AIR).unwrap();
            }
            e.publish();
        }
        assert_eq!(m.occupied_voxels(), 50);
        assert_eq!(m.symbol_at(I3::new(99, 0, 0)), sym(1, 5));
        assert_eq!(m.symbol_at(I3::new(98, 0, 0)), Symbol::AIR);
    }

    #[test]
    fn fill_full_blocks_uses_uniform_slots() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            // 2×1×1 块区域：两块整块 → Uniform 槽。
            e.fill(I3::new(0, 0, 0), I3::new(63, 31, 31), sym(1, 1))
                .unwrap();
            e.publish();
        }
        assert_eq!(m.occupied_blocks(), 2);
        assert_eq!(m.occupied_voxels(), 2 * 32 * 32 * 32);
        assert_eq!(m.symbol_at(I3::new(0, 0, 0)), sym(1, 1));
        assert_eq!(m.symbol_at(I3::new(63, 31, 31)), sym(1, 1));
        assert_eq!(m.symbol_at(I3::new(64, 0, 0)), Symbol::AIR);
        assert_eq!(
            m.aabb(),
            Some(Aabb {
                min: I3::ZERO,
                max: I3::new(63, 31, 31)
            })
        );

        // 同符号重填 → 空发布。
        let v = m.version();
        {
            let mut e = m.begin_edit();
            e.fill(I3::new(0, 0, 0), I3::new(63, 31, 31), sym(1, 1))
                .unwrap();
            e.publish();
        }
        assert_eq!(m.version(), v);
    }

    #[test]
    fn fill_whole_ramp_stays_allocated_and_preserves_shape() {
        let mut m = VoxelModel::empty();
        let s = sym(3, 7);
        let mut e = m.begin_edit();
        e.fill(I3::ZERO, I3::splat(31), s).unwrap();
        e.publish();
        let before = m.snapshot();
        assert!(matches!(before.block_slot(I3::ZERO), Some(Slot::Chunk(_))));
        assert_eq!(before.occupied_voxels(), 32 * 32 * 32);
        assert_eq!(before.symbol_at(I3::splat(31)), s);
        let mut e = m.begin_edit();
        e.fill(I3::ZERO, I3::splat(31), s).unwrap();
        e.publish();
        assert_eq!(before.version(), m.version());
        let mut e = m.begin_edit();
        e.set(I3::ZERO, Symbol::AIR).unwrap();
        e.publish();
        assert_eq!(before.symbol_at(I3::ZERO), s);
        assert_eq!(m.symbol_at(I3::ZERO), Symbol::AIR);
    }

    #[test]
    fn fill_partial_block_materializes() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            // 跨两块的部分覆盖（(0,0,0) 与 (1,0,0)）。
            e.fill(I3::new(1, 2, 3), I3::new(60, 20, 10), sym(2, 2))
                .unwrap();
            e.publish();
        }
        assert_eq!(m.occupied_blocks(), 2);
        assert_eq!(m.symbol_at(I3::new(1, 2, 3)), sym(2, 2));
        assert_eq!(m.symbol_at(I3::new(60, 20, 10)), sym(2, 2));
        assert_eq!(m.symbol_at(I3::new(0, 2, 3)), Symbol::AIR);
        assert_eq!(m.symbol_at(I3::new(61, 20, 10)), Symbol::AIR);
        assert_eq!(m.symbol_at(I3::new(31, 2, 3)), sym(2, 2));
        assert_eq!(m.symbol_at(I3::new(32, 2, 3)), sym(2, 2));
        assert_eq!(
            m.aabb(),
            Some(Aabb {
                min: I3::new(1, 2, 3),
                max: I3::new(60, 20, 10)
            })
        );
    }

    #[test]
    fn fill_air_clears_range() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.fill(I3::new(0, 0, 0), I3::new(63, 31, 31), sym(1, 1))
                .unwrap();
            e.publish();
        }
        assert_eq!(m.occupied_voxels(), 2 * 32 * 32 * 32);
        {
            let mut e = m.begin_edit();
            e.fill(I3::new(0, 0, 0), I3::new(63, 31, 31), Symbol::AIR)
                .unwrap();
            e.publish();
        }
        assert_eq!(m.occupied_blocks(), 0);
        assert_eq!(m.occupied_voxels(), 0);
        assert_eq!(m.aabb(), None);
    }

    #[test]
    fn fill_negative_and_cross_region() {
        // 负坐标 + 跨区域（>16 区块触发迁移后 fill 依然正确）。
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.fill(I3::new(-100, -50, 0), I3::new(700, 50, 0), sym(3, 3))
                .unwrap();
            e.publish();
        }
        assert_eq!(m.snapshot().storage_kind(), StorageKind::RegionTable);
        assert_eq!(m.symbol_at(I3::new(-100, -50, 0)), sym(3, 3));
        assert_eq!(m.symbol_at(I3::new(700, 50, 0)), sym(3, 3));
        assert_eq!(m.symbol_at(I3::new(-101, 0, 0)), Symbol::AIR);
        // 区域内任意点抽查。
        assert_eq!(m.symbol_at(I3::new(300, 20, 0)), sym(3, 3));
    }

    #[test]
    fn fill_aabb_is_exact_against_existing_content() {
        // 部分覆盖 + 范围内已有内容：AABB 精确（不夸大、不缩小）。
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set(I3::new(10, 10, 10), sym(1, 1)).unwrap();
            e.publish();
        }
        {
            let mut e = m.begin_edit();
            e.fill(I3::new(5, 5, 2), I3::new(40, 15, 8), sym(2, 2))
                .unwrap();
            e.publish();
        }
        // (10,10,10) 的原有体素在 fill 范围外保留 → AABB 上限为 (40,15,10)。
        assert_eq!(
            m.aabb(),
            Some(Aabb {
                min: I3::new(5, 5, 2),
                max: I3::new(40, 15, 10)
            })
        );

        // 清空后 AABB 收缩到空（清除范围须覆盖原有 (10,10,10) 点）。
        {
            let mut e = m.begin_edit();
            e.fill(I3::new(5, 5, 2), I3::new(40, 15, 10), Symbol::AIR)
                .unwrap();
            e.publish();
        }
        assert_eq!(m.aabb(), None);
        assert_eq!(m.occupied_blocks(), 0);
    }

    #[test]
    fn fill_fuzz_matches_truth() {
        let mut rng = Lcg(0xF11_F11);
        let mut m = VoxelModel::empty();
        let mut truth: HashMap<(i32, i32, i32), Symbol> = HashMap::new();
        // 有限轮次 + 有限范围，控制神谕体积（fill 是稠密填充）。
        for _ in 0..10 {
            let (x0, x1) = (rng.next() as i32 % 100 - 50, rng.next() as i32 % 100 - 50);
            let (y0, y1) = (rng.next() as i32 % 100 - 50, rng.next() as i32 % 100 - 50);
            let (z0, z1) = (rng.next() as i32 % 100 - 50, rng.next() as i32 % 100 - 50);
            let min = I3::new(x0.min(x1), y0.min(y1), z0.min(z1));
            let max = I3::new(x0.max(x1), y0.max(y1), z0.max(z1));
            let s = match rng.next() % 5 {
                0 => Symbol::AIR,
                n => sym(1, n as u8),
            };
            {
                let mut e = m.begin_edit();
                e.fill(min, max, s).unwrap();
                e.publish();
            }
            // 神谕更新（稠密填充）。
            for z in min.z..=max.z {
                for y in min.y..=max.y {
                    for x in min.x..=max.x {
                        if s.is_air() {
                            truth.remove(&(x, y, z));
                        } else {
                            truth.insert((x, y, z), s);
                        }
                    }
                }
            }
            assert_model_matches_truth(&m, &truth);
        }
        assert!(m.occupied_blocks() > 0);
    }

    #[test]
    fn fill_then_set_same_transaction_and_later() {
        // fill 与 set 混用：同一事务内续写 + 跨事务覆盖。
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.fill(I3::new(0, 0, 0), I3::new(31, 31, 31), sym(1, 1))
                .unwrap();
            // 同事务内覆盖一个体素（命中已编辑块 → 续写不重复 COW）。
            e.set(I3::new(5, 5, 5), sym(2, 2)).unwrap();
            e.publish();
        }
        assert_eq!(m.symbol_at(I3::new(0, 0, 0)), sym(1, 1));
        assert_eq!(m.symbol_at(I3::new(5, 5, 5)), sym(2, 2));
        assert_eq!(m.occupied_voxels(), 32 * 32 * 32);
        // 跨事务：fill 覆盖同事务 set 的痕迹。
        {
            let mut e = m.begin_edit();
            e.set(I3::new(10, 10, 10), sym(3, 3)).unwrap();
            e.fill(I3::new(0, 0, 0), I3::new(31, 31, 31), sym(1, 1))
                .unwrap();
            e.publish();
        }
        assert_eq!(
            m.symbol_at(I3::new(10, 10, 10)),
            sym(1, 1),
            "整块覆盖应丢弃同事务体素编辑"
        );
        assert_eq!(m.symbol_at(I3::new(5, 5, 5)), sym(1, 1));
    }

    #[test]
    fn version_records_dirty_blocks() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set(I3::new(3, 4, 5), sym(1, 1)).unwrap();
            e.set(I3::new(40, 0, 0), sym(2, 2)).unwrap();
            e.publish();
        }
        let snap = m.snapshot();
        let mut dirty: Vec<I3> = snap.dirty_blocks().collect();
        sort_i3(&mut dirty);
        assert_eq!(dirty, vec![I3::ZERO, I3::new(1, 0, 0)]);
        assert_eq!(snap.dirty_count(), 2);
        // 空版本无脏区块。
        let empty = VoxelModel::empty().snapshot();
        assert_eq!(empty.dirty_count(), 0);
    }

    /// ChangeJournal 发布精确的块内局部 AABB：每个脏区块恰一项、按区块
    /// 坐标排序，且版本字段绑定发布后的不可变版本。
    #[test]
    fn change_journal_tracks_exact_local_aabbs() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            // 同一区块两点：局部 AABB 应取精确并集。
            e.set(I3::new(3, 4, 5), sym(1, 1)).unwrap();
            e.set(I3::new(10, 11, 12), sym(1, 1)).unwrap();
            // 第二块：全局 x=40 -> 块 (1,0,0) 内 x=8。
            e.set(I3::new(40, 6, 7), sym(2, 2)).unwrap();
            e.publish();
        }
        let snap = m.snapshot();
        let journal = snap.journal();
        assert_eq!(journal.source_revision, 0);
        assert_eq!(journal.changes.len(), 2);
        let first = journal.changes[0];
        assert_eq!(first.block, I3::ZERO);
        assert_eq!(
            first.local_aabb,
            Aabb {
                min: I3::new(3, 4, 5),
                max: I3::new(10, 11, 12),
            }
        );
        assert_eq!(first.block_revision, snap.version());
        assert!(!first.cleared);
        assert!(!first.whole_block);
        let second = journal.changes[1];
        assert_eq!(second.block, I3::new(1, 0, 0));
        assert_eq!(second.local_aabb, Aabb::point(I3::new(8, 6, 7)));
        assert_eq!(second.block_revision, snap.version());
        assert!(!second.cleared);
        assert!(!second.whole_block);
    }

    /// Uniform/clear 等块级状态变化使用 whole_block 逃逸阀，不能假装成一个
    /// 精确体素 AABB；删除标记随 clear_block 发布。
    #[test]
    fn change_journal_marks_whole_block_operations() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set_block_uniform(I3::new(1, -2, 3), sym(1, 1)).unwrap();
            e.publish();
        }
        let first = m.snapshot();
        let change = first.journal().changes.as_slice();
        assert_eq!(change.len(), 1);
        assert_eq!(change[0].block, I3::new(1, -2, 3));
        assert_eq!(
            change[0].local_aabb,
            Aabb {
                min: I3::ZERO,
                max: I3::splat(31),
            }
        );
        assert!(change[0].whole_block);
        assert!(!change[0].cleared);

        {
            let mut e = m.begin_edit();
            e.clear_block(I3::new(1, -2, 3)).unwrap();
            e.publish();
        }
        let second = m.snapshot();
        let change = second.journal().changes.as_slice();
        assert_eq!(second.journal().source_revision, first.version());
        assert_eq!(change.len(), 1);
        assert_eq!(change[0].block, I3::new(1, -2, 3));
        assert!(change[0].whole_block);
        assert!(change[0].cleared);
    }

    #[test]
    fn dirty_blocks_between_accumulates_and_dedups() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set(I3::new(0, 0, 0), sym(1, 1)).unwrap(); // 块 (0,0,0)
            e.publish();
        }
        let v1 = m.snapshot();
        {
            let mut e = m.begin_edit();
            e.set(I3::new(32, 0, 0), sym(2, 2)).unwrap(); // 块 (1,0,0)
            e.publish();
        }
        {
            let mut e = m.begin_edit();
            e.set(I3::new(1, 0, 0), sym(3, 3)).unwrap(); // 块 (0,0,0) 再次脏
            e.publish();
        }
        let cur = m.snapshot();
        // 从 0 → 当前：v1,v2,v3 全量 → {(0,0,0),(1,0,0)}（v3 重复的 (0,0,0) 去重）。
        let mut between: Vec<I3> = m.dirty_blocks_between(0, &cur).unwrap().collect();
        sort_i3(&mut between);
        assert_eq!(between, vec![I3::ZERO, I3::new(1, 0, 0)]);
        // 从 v1（版本 1）→ 当前：区间 (1,3] = v2,v3 → 同样两块。
        let mut from_v1: Vec<I3> = m
            .dirty_blocks_between(v1.version(), &cur)
            .unwrap()
            .collect();
        sort_i3(&mut from_v1);
        assert_eq!(from_v1, vec![I3::ZERO, I3::new(1, 0, 0)]);
    }

    #[test]
    fn full_voxel_range_mixed_block_publishes_in_extreme_single_slot_slabs() {
        for x in [i32::MIN, i32::MAX - 1] {
            let mut model = VoxelModel::empty();
            let p = I3::new(x, 3, 2);
            let q = p + I3::X;
            let mut edit = model.begin_edit();
            edit.set(p, Symbol::from_geometry(2, 255)).unwrap();
            edit.set(q, Symbol::from_geometry(1, 17)).unwrap();
            edit.publish();

            let snap = model.snapshot();
            assert!(matches!(&snap.storage, Storage::Slab(s) if s.extent() == I3::ONE));
            assert_eq!(snap.occupied_blocks(), 1);
            assert_eq!(snap.occupied_voxels(), 2);
            assert_eq!(snap.symbol_at(p), Symbol::from_geometry(2, 255));
            assert_eq!(snap.symbol_at(q), Symbol::from_geometry(1, 17));
            assert_eq!(snap.symbol_at(I3::new(0, 3, 2)), Symbol::AIR);
            assert_eq!(snap.aabb(), Some(Aabb { min: p, max: q }));
            assert_eq!(snap.dirty_blocks().collect::<Vec<_>>(), [p.block()]);
            assert_eq!(
                snap.journal().changes,
                [BlockChange {
                    block: p.block(),
                    local_aabb: Aabb {
                        min: p.in_block(),
                        max: q.in_block(),
                    },
                    block_revision: 1,
                    cleared: false,
                    whole_block: false,
                }]
            );
        }
    }

    #[test]
    fn full_voxel_range_separates_legacy_key_periods_and_history() {
        let mut model = VoxelModel::empty();
        let near = I3::new(0, 3, 2);
        // 两个周期分别让区块簿记键、稀疏区域键与 near 冲突。
        let block_period = (1 << 21) * crate::BLOCK_SIZE as i32;
        let region_period = block_period * crate::STORAGE_REGION_BLOCKS_AXIS as i32;
        let far_block = near + I3::Z * block_period;
        let far_region = near + I3::X * region_period;
        let low = I3::new(i32::MIN, 3, 2);
        let high = I3::new(i32::MAX, 3, 2);
        let negative = I3::new(-1, 3, 2); // 与 high 同旧键、同块内偏移。
        let positions = [near, far_block, far_region, low, high, negative];

        let mut edit = model.begin_edit();
        for (i, p) in positions.into_iter().enumerate() {
            edit.set(p, sym(2, i as u8 + 1)).unwrap();
            edit.set(p + I3::Y, sym(1, i as u8 + 1)).unwrap();
        }
        for (i, p) in positions.into_iter().enumerate() {
            assert_eq!(edit.get(p), sym(2, i as u8 + 1), "事务中 {p:?}");
            assert_eq!(edit.get(p + I3::Y), sym(1, i as u8 + 1), "事务中 {p:?}");
        }
        edit.publish();

        let first = model.snapshot();
        assert_eq!(first.storage_kind(), StorageKind::RegionTable);
        assert_eq!(first.occupied_blocks(), positions.len() as u32);
        let mut blocks = positions.map(|p| p.block());
        sort_i3(&mut blocks);
        assert_eq!(first.dirty_blocks().collect::<Vec<_>>(), blocks);
        let mut changes = positions.map(|p| BlockChange {
            block: p.block(),
            local_aabb: Aabb {
                min: p.in_block(),
                max: (p + I3::Y).in_block(),
            },
            block_revision: first.version(),
            cleared: false,
            whole_block: false,
        });
        changes.sort_unstable_by_key(|change| change.block.to_array());
        assert_eq!(first.journal().changes, changes);
        let mut traversal = Vec::new();
        first.for_each_block(|b, slot| {
            assert_eq!(slot.occupied_voxels(), 2);
            traversal.push(b);
        });
        let mut visited = traversal.clone();
        sort_i3(&mut visited);
        assert_eq!(visited, blocks);

        // 后继版只清远处的一个区域，与它同旧键的 near 继续共享 base 内容。
        let mut edit = model.begin_edit();
        edit.clear_block(far_region.block()).unwrap();
        edit.publish();
        let second = model.snapshot();
        assert_eq!(second.occupied_blocks(), positions.len() as u32 - 1);
        assert_eq!(
            second.dirty_blocks().collect::<Vec<_>>(),
            [far_region.block()]
        );
        assert_eq!(second.journal().source_revision, first.version());
        assert_eq!(second.journal().changes.len(), 1);
        let change = second.journal().changes[0];
        assert_eq!(change.block, far_region.block());
        assert_eq!(change.block_revision, second.version());
        assert!(change.cleared && change.whole_block);
        assert!(second.block_slot(far_region.block()).is_none());
        assert_eq!(second.symbol_at(near), first.symbol_at(near));

        // 再逐体素清空 MIN 区域，强制 AABB 收缩并通过完整坐标遍历重算。
        let mut edit = model.begin_edit();
        edit.set(low, Symbol::AIR).unwrap();
        edit.fill(low, low + I3::Y, Symbol::AIR).unwrap();
        edit.publish();
        let third = model.snapshot();
        assert_eq!(third.occupied_blocks(), positions.len() as u32 - 2);
        assert_eq!(third.dirty_blocks().collect::<Vec<_>>(), [low.block()]);
        assert_eq!(third.journal().source_revision, second.version());
        assert_eq!(third.journal().changes.len(), 1);
        let change = third.journal().changes[0];
        assert_eq!(change.block, low.block());
        assert_eq!(change.block_revision, third.version());
        assert!(change.cleared && !change.whole_block);
        assert!(third.block_slot(low.block()).is_none());
        assert_eq!(
            third.aabb(),
            Some(Aabb {
                min: negative,
                max: I3::new(i32::MAX, 4, far_block.z),
            })
        );

        let removed = [low.block(), far_region.block()];
        for (i, p) in positions.into_iter().enumerate() {
            for (point, symbol) in [(p, sym(2, i as u8 + 1)), (p + I3::Y, sym(1, i as u8 + 1))] {
                assert_eq!(first.symbol_at(point), symbol, "旧快照 {point:?}");
                let expected = if removed.contains(&point.block()) {
                    Symbol::AIR
                } else {
                    symbol
                };
                assert_eq!(third.symbol_at(point), expected, "新快照 {point:?}");
            }
        }
        let mut old_traversal = Vec::new();
        first.for_each_block(|b, _| old_traversal.push(b));
        assert_eq!(old_traversal, traversal);
        assert_eq!(
            model
                .dirty_blocks_between(0, &third)
                .unwrap()
                .collect::<Vec<_>>(),
            blocks
        );
        assert_eq!(
            model
                .dirty_blocks_between(first.version(), &third)
                .unwrap()
                .collect::<Vec<_>>(),
            removed
        );
        assert_eq!(
            model.any_dirty_between(first.version(), &third, |b| b == low.block()),
            Some(true)
        );
        assert_eq!(
            model.any_dirty_between(first.version(), &third, |b| b == near.block()),
            Some(false)
        );
    }

    #[test]
    fn dirty_between_empty_interval_is_empty() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set(I3::new(0, 0, 0), sym(1, 1)).unwrap();
            e.publish();
        }
        let cur = m.snapshot();
        let v = cur.version();
        // from == to / from > to → 空迭代器。
        assert_eq!(m.dirty_blocks_between(v, &cur).unwrap().count(), 0);
        assert_eq!(m.dirty_blocks_between(v + 100, &cur).unwrap().count(), 0);
    }

    #[test]
    fn block_level_ops_mark_dirty() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set_block_uniform(I3::new(0, 0, 0), sym(1, 1)).unwrap();
            e.publish();
        }
        assert_eq!(m.snapshot().dirty_count(), 1);
        {
            let mut e = m.begin_edit();
            e.clear_block(I3::new(0, 0, 0)).unwrap();
            e.publish();
        }
        assert_eq!(m.snapshot().dirty_count(), 1);
        // fill 跨两块 → 两个脏区块。
        {
            let mut e = m.begin_edit();
            e.fill(I3::new(0, 0, 0), I3::new(63, 31, 31), sym(2, 2))
                .unwrap();
            e.publish();
        }
        let mut dirty: Vec<I3> = m.snapshot().dirty_blocks().collect();
        sort_i3(&mut dirty);
        assert_eq!(dirty, vec![I3::ZERO, I3::new(1, 0, 0)]);
    }

    #[test]
    fn history_overflow_detects_stale_from() {
        let mut m = VoxelModel::with_history_capacity(2);
        for i in 0..3 {
            let mut e = m.begin_edit();
            e.set(I3::new(i * 40, 0, 0), sym(1, 1)).unwrap();
            e.publish();
        }
        let cur = m.snapshot();
        assert_eq!(cur.version(), 3);
        // 容量 2：历史保留 v2,v3；v1 被淘汰 → from=0 无法对比。
        assert!(
            m.dirty_blocks_between(0, &cur).is_none(),
            "被淘汰的版本应返回 None（全量）"
        );
        // from=1 → 区间 (1,3] = v2,v3，恰在历史内。
        let mut d: Vec<I3> = m.dirty_blocks_between(1, &cur).unwrap().collect();
        sort_i3(&mut d);
        assert_eq!(d, vec![I3::new(1, 0, 0), I3::new(2, 0, 0)]);
    }

    #[test]
    fn empty_publish_does_not_advance_dirty_history() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set(I3::new(0, 0, 0), sym(1, 1)).unwrap();
            e.publish();
        }
        let v = m.version();
        {
            let mut e = m.begin_edit();
            e.set(I3::new(0, 0, 0), sym(1, 1)).unwrap(); // no-op
            e.publish();
        }
        assert_eq!(m.version(), v, "no-op 发布不得推进版本");
        // 从 0 对比：只有 v1 的脏块，no-op 未产生新条目。
        let mut d: Vec<I3> = m.dirty_blocks_between(0, &m.snapshot()).unwrap().collect();
        sort_i3(&mut d);
        assert_eq!(d, vec![I3::ZERO]);
    }

    // -----------------------------------------------------------------------
    // set_block：用生成的区块整体替换指定区块的槽位
    // -----------------------------------------------------------------------

    /// 内容 AABB 恰为单点 `(lx, ly, lz)`（块内坐标）的区块。
    fn point_chunk(l: I3) -> Chunk {
        Chunk::from_fn(move |x, y, z| {
            if (x, y, z) == (l.x as usize, l.y as usize, l.z as usize) {
                sym(1, 1)
            } else {
                Symbol::AIR
            }
        })
        .unwrap()
    }

    /// 空槽 + 部分内容区块 → 体素可见、AABB 精确到内容（非整块）、脏区块记录。
    #[test]
    fn set_block_replaces_empty_slot_with_exact_aabb() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set_block(I3::new(1, -2, 3), point_chunk(I3::new(5, 6, 7)))
                .unwrap();
            e.publish();
        }
        // 区块 (1,-2,3) 基址 (32,-64,96) + 块内 (5,6,7) → 全局 (37,-58,103)。
        let truth: HashMap<(i32, i32, i32), Symbol> = HashMap::from([((37, -58, 103), sym(1, 1))]);
        assert_model_matches_truth(&m, &truth);
        assert_eq!(m.occupied_blocks(), 1);
        assert_eq!(m.occupied_voxels(), 1);
        // 脏区块。
        let snap = m.snapshot();
        let mut dirty: Vec<I3> = snap.dirty_blocks().collect();
        sort_i3(&mut dirty);
        assert_eq!(dirty, vec![I3::new(1, -2, 3)]);
    }

    /// 替换既有内容（uniform 整块 → 部分内容区块）：旧内容全部消失，AABB 收缩。
    #[test]
    fn set_block_replaces_existing_content() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set_block_uniform(I3::ZERO, sym(1, 1)).unwrap();
            e.publish();
        }
        assert_eq!(m.occupied_voxels(), 32 * 32 * 32);
        {
            let mut e = m.begin_edit();
            e.set_block(I3::ZERO, point_chunk(I3::new(0, 0, 0)))
                .unwrap();
            e.publish();
        }
        let truth: HashMap<(i32, i32, i32), Symbol> = HashMap::from([((0, 0, 0), sym(1, 1))]);
        assert_model_matches_truth(&m, &truth);
        assert_eq!(m.occupied_voxels(), 1);
    }

    /// 空区块替换 → 等价 clear_block（销槽）。
    #[test]
    fn set_block_empty_chunk_clears() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set_block(I3::ZERO, Chunk::from_fn(|_, _, _| sym(1, 1)).unwrap())
                .unwrap();
            e.publish();
        }
        assert_eq!(m.occupied_blocks(), 1);
        {
            let mut e = m.begin_edit();
            e.set_block(I3::ZERO, Chunk::empty()).unwrap();
            e.publish();
        }
        assert_eq!(m.occupied_blocks(), 0);
        assert_eq!(m.occupied_voxels(), 0);
        assert_eq!(m.aabb(), None);
        assert_eq!(m.symbol_at(I3::new(0, 0, 0)), Symbol::AIR);
    }

    /// 同事务先 set 后 set_block：set 痕迹被整体覆盖，AABB 结算精确
    /// （base 为空 + 移除内容 → 发布全量重算，见 compute_aabb）。
    #[test]
    fn set_block_after_set_same_transaction_overrides() {
        let mut m = VoxelModel::empty();
        {
            let mut e = m.begin_edit();
            e.set(I3::new(3, 3, 3), sym(1, 1)).unwrap();
            e.set_block(I3::ZERO, point_chunk(I3::new(9, 9, 9)))
                .unwrap();
            e.publish();
        }
        let truth: HashMap<(i32, i32, i32), Symbol> = HashMap::from([((9, 9, 9), sym(1, 1))]);
        assert_model_matches_truth(&m, &truth);
    }

    /// 传入与当前槽位同一 `Arc<Chunk>` → 无操作（版本不递增）。
    #[test]
    fn set_block_same_arc_is_noop() {
        let mut m = VoxelModel::empty();
        let chunk = std::sync::Arc::new(point_chunk(I3::new(0, 0, 0)));
        {
            let mut e = m.begin_edit();
            e.set_block(I3::ZERO, chunk.clone()).unwrap();
            e.publish();
        }
        let v1 = m.version();
        {
            let mut e = m.begin_edit();
            e.set_block(I3::ZERO, chunk).unwrap();
            e.publish();
        }
        assert_eq!(m.version(), v1, "同一区块对象替换应为无操作");
        assert_eq!(m.occupied_voxels(), 1);
    }

    /// fuzz：随机 set_block / set / clear_block 混合，神谕逐体素校验。
    #[test]
    fn set_block_fuzz_matches_truth() {
        let mut rng = Lcg(0xB10C);
        let mut m = VoxelModel::empty();
        let mut truth: HashMap<(i32, i32, i32), Symbol> = HashMap::new();
        for _ in 0..30 {
            let b = I3::new(
                rng.next() as i32 % 5 - 2,
                rng.next() as i32 % 5 - 2,
                rng.next() as i32 % 3 - 1,
            );
            match rng.next() % 4 {
                // 随机稀疏区块：先按 (z,y,x) 序预生成模式缓冲（from_fn 闭包
                // 是 `Fn`，不能捕获可变 rng），再从缓冲构建区块与神谕。
                0 => {
                    let mut buf = Vec::with_capacity(32 * 32 * 32);
                    for _ in 0..32 * 32 * 32 {
                        buf.push(if rng.next().is_multiple_of(10) {
                            sym(1, (rng.next() % 20 + 1) as u8)
                        } else {
                            Symbol::AIR
                        });
                    }
                    let chunk = Chunk::from_fn(|x, y, z| buf[z * 1024 + y * 32 + x]).unwrap();
                    let base = b * 32;
                    truth.retain(|&(x, y, z), _| {
                        !((base.x..base.x + 32).contains(&x)
                            && (base.y..base.y + 32).contains(&y)
                            && (base.z..base.z + 32).contains(&z))
                    });
                    let mut e = m.begin_edit();
                    e.set_block(b, chunk).unwrap();
                    e.publish();
                    for z in 0..32 {
                        for y in 0..32 {
                            for x in 0..32 {
                                let s = buf[z * 1024 + y * 32 + x];
                                if !s.is_air() {
                                    truth.insert(
                                        (base.x + x as i32, base.y + y as i32, base.z + z as i32),
                                        s,
                                    );
                                }
                            }
                        }
                    }
                }
                // 单点 set。
                1 => {
                    let v = I3::new(
                        rng.next() as i32 % 40 - 20,
                        rng.next() as i32 % 40 - 20,
                        rng.next() as i32 % 40 - 20,
                    );
                    let s = if rng.next().is_multiple_of(3) {
                        Symbol::AIR
                    } else {
                        sym(1, (rng.next() % 20 + 1) as u8)
                    };
                    let mut e = m.begin_edit();
                    e.set(v, s).unwrap();
                    e.publish();
                    if s.is_air() {
                        truth.remove(&(v.x, v.y, v.z));
                    } else {
                        truth.insert((v.x, v.y, v.z), s);
                    }
                }
                // 整块清空。
                2 => {
                    let mut e = m.begin_edit();
                    e.clear_block(b).unwrap();
                    e.publish();
                    let base = b * 32;
                    truth.retain(|&(x, y, z), _| {
                        !((base.x..base.x + 32).contains(&x)
                            && (base.y..base.y + 32).contains(&y)
                            && (base.z..base.z + 32).contains(&z))
                    });
                }
                // 同事务 set + set_block（覆盖路径）。
                _ => {
                    let mut e = m.begin_edit();
                    e.set(
                        I3::new(b.x * 32 + (rng.next() % 32) as i32, b.y * 32, b.z * 32),
                        sym(1, 1),
                    )
                    .unwrap();
                    e.set_block(b, point_chunk(I3::new(3, 3, 3))).unwrap();
                    e.publish();
                    let base = b * 32;
                    truth.retain(|&(x, y, z), _| {
                        !((base.x..base.x + 32).contains(&x)
                            && (base.y..base.y + 32).contains(&y)
                            && (base.z..base.z + 32).contains(&z))
                    });
                    truth.insert((base.x + 3, base.y + 3, base.z + 3), sym(1, 1));
                }
            }
            assert_model_matches_truth(&m, &truth);
        }
        assert!(m.occupied_blocks() > 0);
    }
}
