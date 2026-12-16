//! 区块主体与元数据组：小表块只需两次分配，宽表另有派生索引。
//!
//! 一个区块对象由两部分组成——元数据组与主体（64 KiB，
//! 基址 64 字节对齐），二者通过引用关联，刻意不放在同一段内存里：
//!
//! ```text
//! ┌─ 元数据组（约 10 KiB，一次小对象分配）────────────┐
//! │  ① 块头：版本戳 · 占据体素计数 · 标志位             │
//! │  ② 符号槽位表（内联 32 项，或宽槽位）               │
//! │  ③ 配对发射表（≤3 KiB）                           │
//! │  ④ 行掩码层（4 KiB）+ 平面汇总 + 非空行列表        │
//! └──────────────────────────────────────────────────┘
//!         ↕ 引用关系（非内存相邻）
//! ┌─ 主体（64 KiB，64 B 对齐）────────────────────────┐
//! │  符号数组：32 平面 × 32 行 × 32 体素，u16/体素     │
//! │  行主序 x 最快，offset = x + 32·(y + 32·z)         │
//! └──────────────────────────────────────────────────┘
//! ```
//!
//! ## 生命周期（本 crate 之外由区域表与对象池编排）
//!
//! - **诞生**：本 crate 提供对齐分配（[`BodyStorage`] 的 `#[repr(align(64))]`）；
//!   池回收不清零——新主人会完整写入所有字节，安全性由版本戳与掩码记账保证。
//! - **编辑**：复制—修改—发布（见 [`super::edit::ChunkEdit`]），每块每事务至多
//!   复制一次；发布时版本戳 +1，新快照由区域表原子交换进槽位。
//! - **空转短路**：占据计数归零 → 槽位可销毁（空块不以对象形态存在）。
//! - **回收**：引用计数归零 → 两级分配各自归还对应池。
//!
//! 区块**无坐标、无锁**——位置由区域表的槽位键给出（不变量的类型级保证）。

use core::fmt;

use super::body::BodyStorage;
use super::edit::EditError;
use super::emission::{EmissionTable, emission_mask};
use super::header::ChunkHeader;
use super::mask::{NonEmptyRows, RowMaskLayer};
use super::slots::SymbolTable;
use crate::consts::*;
use crate::shape::ADJACENCY;
use crate::symbol::Symbol;

/// 元数据组（一次小对象分配）：块头 + 槽位表 + 发射表 + 行掩码层。
#[derive(Clone, PartialEq)]
struct ChunkMeta {
    header: ChunkHeader,
    slots: SymbolTable,
    emission: Option<EmissionTable>,
    mask: RowMaskLayer,
}

/// 一个 32³ 区块：**内容是唯一身份，位置由区域表槽位键给出**。
///
/// 区块以**不可变对象**的身份被发布：一旦某个版本被放进区域槽位，它就
/// 再也不会被修改。所有读方（mesh 化、物理、射线、渲染上传）拿到的是它的
/// 引用计数快照；所有写方（编辑事务）通过"复制—修改—换版本—原子交换"
/// 产生新版本——这是并发安全的根基。本类型是值语义的纯数据容器，
/// 引用计数（`Arc`）与槽位交换由区域表负责。
#[derive(Clone, PartialEq)]
pub struct Chunk {
    meta: Box<ChunkMeta>,
    body: Box<BodyStorage>,
}

impl Chunk {
    /// 不含 Arc 计数器、分配器开销的固定布局（小表块的全部自有存储）。
    pub const BASE_REQUESTED_OWNED_BYTES: usize = core::mem::size_of::<Self>()
        + core::mem::size_of::<ChunkMeta>()
        + core::mem::size_of::<BodyStorage>();
    pub const MAX_REQUESTED_OWNED_BYTES: usize =
        Self::BASE_REQUESTED_OWNED_BYTES + SymbolTable::MAX_EXTRA_BYTES;

    pub fn requested_owned_bytes(&self) -> usize {
        Self::BASE_REQUESTED_OWNED_BYTES + self.meta.slots.extra_requested_bytes()
    }

    /// 全空气区块（版本 0、占用 0、索引全空）。
    pub fn empty() -> Self {
        let slots = SymbolTable::new();
        let emission = EmissionTable::build(&slots, &ADJACENCY);
        Self {
            meta: Box::new(ChunkMeta {
                header: ChunkHeader::default(),
                slots,
                emission,
                mask: RowMaskLayer::default(),
            }),
            body: Box::new(BodyStorage::empty()),
        }
    }

    /// 由坐标函数批量构建（一次扫描重建全部索引，微秒级）。
    ///
    /// 槽位表按符号首次出现顺序填充；非法符号返回错误，不发布部分结果。
    pub fn from_fn<F>(f: F) -> Result<Self, EditError>
    where
        F: Fn(usize, usize, usize) -> Symbol,
    {
        // 阶段 1：写主体 + 统计符号频率（槽位表即首次出现顺序）。
        let mut body = BodyStorage::empty();
        let mut freq = SymbolTable::new();
        for z in 0..SIZE {
            for y in 0..SIZE {
                for x in 0..SIZE {
                    let sym = f(x, y, z);
                    EditError::validate(sym)?;
                    body.set_voxel(voxel_offset(x, y, z), sym);
                    if !sym.is_air() {
                        freq.inc_valid(sym);
                    }
                }
            }
        }

        // 阶段 2：重建行掩码层 + 占据计数（标量逐体素）。
        //
        // 曾用 SIMD（BodyStorage::row_mask_simd）替代，但实测 from_fn 整体
        // 反而更慢（0.29×）：阶段 2 在阶段 1（32768 次闭包调用 + 散列式
        // 频率统计）面前占比太小，且 u16x32 的数组拷贝扰动了内联/寄存器
        // 分配。row_mask_simd 本身是 3.17× 快的独立内核，保留给批量消费方
        // 按行使用（见 body.rs）。
        let mut mask = RowMaskLayer::default();
        let mut occupied = 0u32;
        for z in 0..SIZE {
            for y in 0..SIZE {
                let row = row_index(y, z);
                let mut m = 0u32;
                for x in 0..SIZE {
                    if !body.symbol_xyz(x, y, z).is_air() {
                        m |= 1u32 << x;
                        occupied += 1;
                    }
                }
                if m != 0 {
                    mask.mark_row_nonempty(row, m);
                }
            }
        }

        // 阶段 3：发射表。
        let emission = EmissionTable::build(&freq, &ADJACENCY);
        Ok(Self {
            meta: Box::new(ChunkMeta {
                header: ChunkHeader {
                    version: 0,
                    occupied,
                    flags: 0,
                },
                slots: freq,
                emission,
                mask,
            }),
            body: Box::new(body),
        })
    }

    // -----------------------------------------------------------------------
    // 只读面（各消费者：mesh 化 / 物理 / 射线 / 渲染上传）
    // -----------------------------------------------------------------------

    /// 版本戳。
    #[inline]
    pub fn version(&self) -> u32 {
        self.meta.header.version
    }

    /// 占据体素计数（0 = 空块）。
    #[inline]
    pub fn occupied(&self) -> u32 {
        self.meta.header.occupied
    }

    /// 标志位（保留）。
    #[inline]
    pub fn flags(&self) -> u32 {
        self.meta.header.flags
    }

    /// 是否空块（占据计数为零）。
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.meta.header.occupied == 0
    }

    /// 坐标读体素。
    #[inline]
    pub fn symbol(&self, x: usize, y: usize, z: usize) -> Symbol {
        self.body.symbol_xyz(x, y, z)
    }

    /// 线性偏移读体素。
    #[inline]
    pub fn symbol_at(&self, offset: usize) -> Symbol {
        self.body.symbol_at(offset)
    }

    /// 主体引用。
    #[inline]
    pub fn body(&self) -> &BodyStorage {
        &self.body
    }

    /// 行切片（64 B，缓存线对齐）。
    #[inline]
    pub fn row(&self, row: usize) -> &[u16; ROW_LEN] {
        self.body.row(row)
    }

    /// 行掩码（行号 `row = y + 32·z`）。
    #[inline]
    pub fn row_mask(&self, row: usize) -> u32 {
        self.meta.mask.row_mask(row)
    }

    /// 行掩码（按坐标）。
    #[inline]
    pub fn row_mask_xy(&self, y: usize, z: usize) -> u32 {
        self.meta.mask.row_mask_xy(y, z)
    }

    /// 平面汇总（位 z = 平面 z 存在非空行）。
    #[inline]
    pub fn plane_summary(&self) -> u32 {
        self.meta.mask.plane_summary()
    }

    /// 平面 z 是否非空。
    #[inline]
    pub fn plane_nonempty(&self, z: usize) -> bool {
        self.meta.mask.plane_nonempty(z)
    }

    /// 非空行列表。
    #[inline]
    pub fn nonempty_rows(&self) -> &NonEmptyRows {
        self.meta.mask.nonempty_rows()
    }

    /// 符号槽位表。
    #[inline]
    pub fn slots(&self) -> &SymbolTable {
        &self.meta.slots
    }

    /// 符号 → 槽位编号。
    #[inline]
    pub fn slot_of(&self, sym: Symbol) -> Option<u16> {
        self.meta.slots.slot_of(sym)
    }

    /// 槽位 → 符号。
    #[inline]
    pub fn symbol_of_slot(&self, slot: u16) -> Option<Symbol> {
        self.meta.slots.symbol_of(slot)
    }

    /// 配对发射表查询（槽位 A 沿 axis 紧邻槽位 B、B 在 A 的 +axis 侧时
    /// A 的剩余发射面掩码）。方向约定见 [`EmissionTable`]。
    #[inline]
    pub fn emission(&self, a: u16, b: u16, axis: usize) -> u8 {
        if let Some(table) = &self.meta.emission {
            return table.get(a, b, axis);
        }
        let (Some(a), Some(b)) = (self.symbol_of_slot(a), self.symbol_of_slot(b)) else {
            return 0;
        };
        emission_mask(a.shape(), b.shape(), axis, &ADJACENCY)
    }

    /// 小表的配对发射缓存；宽表通过 [`Self::emission`] 查询。
    #[inline]
    pub fn emission_table(&self) -> Option<&EmissionTable> {
        self.meta.emission.as_ref()
    }

    // -----------------------------------------------------------------------
    // 编辑事务的内部通道（由 super::edit::ChunkEdit 调用）
    // -----------------------------------------------------------------------

    /// 写入单个体素并增量记账（主体 → 行掩码层 → 占据计数 → 槽位表）。
    ///
    /// 与行掩码在**同一个事务内**维护：改主体 → 置位/清除行掩码 → 行
    /// "空↔非空"转变则更新非空行列表与平面汇总 → 修正占据计数。槽位表
    /// 扩容按摊销 O(1) 计；不重扫主体。
    ///
    /// 返回：**符号组成是否发生变化**（槽位增/删）→ 发布时须重建发射表。
    pub(crate) fn apply_write(&mut self, offset: usize, old: Symbol, sym: Symbol) -> bool {
        debug_assert!(old != sym, "apply_write 要求实际变更");

        let meta = &mut self.meta;
        let body = &mut self.body;

        // 1) 主体。
        body.set_voxel(offset, sym);

        // 2) 行掩码层（含非空行列表与平面汇总的 O(1) 记账）。
        let x = offset % ROW_LEN;
        let row = offset / ROW_LEN;
        meta.mask.write_bit(row, x, !sym.is_air());

        // 3) 占据计数。
        match (old.is_air(), sym.is_air()) {
            (true, false) => meta.header.occupied += 1,
            (false, true) => meta.header.occupied -= 1,
            _ => {}
        }

        // 4) 槽位表（符号组成变化 → 发射表失效标记）。
        let mut changed = false;
        if !old.is_air() && meta.slots.dec_valid(old) {
            changed = true;
        }
        if !sym.is_air() {
            let (_, inserted) = meta.slots.inc_valid(sym);
            changed |= inserted;
        }
        changed
    }

    #[inline]
    pub(crate) fn try_fill_empty_row(&mut self, row: usize, sym: Symbol) -> Option<bool> {
        debug_assert!(!sym.is_air());
        let meta = &mut self.meta;
        if meta.mask.row_mask(row) != 0 {
            return None;
        }
        self.body.fill_row(row, sym);
        meta.mask.mark_row_nonempty(row, u32::MAX);
        meta.header.occupied += ROW_LEN as u32;
        Some(meta.slots.add_valid(sym, ROW_LEN as u16).1)
    }

    /// 发布结算：版本戳 +1；必要时重建发射表（符号组成变化才重建，微秒级）。
    pub(crate) fn finalize(&mut self, rebuild_emission: bool) {
        self.meta.header.version = self.meta.header.version.wrapping_add(1);
        if rebuild_emission {
            self.meta.slots.compact();
            self.meta.emission = EmissionTable::build(&self.meta.slots, &ADJACENCY);
        }
    }
}

impl fmt::Debug for Chunk {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Chunk")
            .field("version", &self.version())
            .field("occupied", &self.occupied())
            .field("flags", &self.flags())
            .field("slots", &self.meta.slots)
            .field("nonempty_rows", &self.nonempty_rows().len())
            .field("body_base", &(self.body.as_ptr() as usize))
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MaterialId, STATE_COUNT, StateId};

    /// 独立重扫描主体，返回 (行掩码, 平面汇总, 占据计数, 非空行集合)。
    /// 测试专用的朴素"神谕"，用于校验增量记账与索引结构逐位一致。
    fn scan_truth(body: &BodyStorage) -> ([u32; ROWS], u32, u32, Vec<usize>) {
        let mut rows = [0u32; ROWS];
        let mut occupied = 0u32;
        let mut nonempty = Vec::new();
        for z in 0..SIZE {
            for y in 0..SIZE {
                let row = row_index(y, z);
                let mut m = 0u32;
                for x in 0..SIZE {
                    if !body.symbol_xyz(x, y, z).is_air() {
                        m |= 1u32 << x;
                        occupied += 1;
                    }
                }
                rows[row] = m;
                if m != 0 {
                    nonempty.push(row);
                }
            }
        }
        let mut summary = 0u32;
        for z in 0..SIZE {
            if (0..SIZE).any(|y| rows[row_index(y, z)] != 0) {
                summary |= 1u32 << z;
            }
        }
        (rows, summary, occupied, nonempty)
    }

    #[test]
    fn body_layout_is_64b_aligned_64kib() {
        let c = Chunk::empty();
        let base = c.body().as_ptr() as usize;
        assert_eq!(base % 64, 0, "主体基址必须 64 字节对齐");
        assert_eq!(core::mem::size_of::<BodyStorage>(), 64 * 1024);
        assert_eq!(core::mem::align_of::<BodyStorage>(), 64);
        // 每一行恰好一条缓存线：行切片的字节地址差恒为 64。
        let r0 = c.row(0).as_ptr() as usize;
        let r1 = c.row(1).as_ptr() as usize;
        assert_eq!(r1 - r0, 64);
    }

    #[test]
    fn empty_chunk_is_fully_air() {
        let c = Chunk::empty();
        assert!(c.is_empty());
        assert_eq!(c.occupied(), 0);
        assert_eq!(c.version(), 0);
        assert!(c.slots().is_empty());
        assert_eq!(c.plane_summary(), 0);
        assert!(c.nonempty_rows().is_empty());
        for offset in 0..VOXELS {
            assert_eq!(c.symbol_at(offset), Symbol::AIR);
        }
    }

    #[test]
    fn index_formula_matches_row_layout() {
        // 行掩码第 x 位 ↔ 主体行切片第 x 项 ↔ 坐标 (x, y, z)。
        let c = Chunk::from_fn(|x, y, z| {
            if (x + y + z) % 3 == 0 {
                Symbol::from_geometry(1, 7)
            } else {
                Symbol::AIR
            }
        })
        .unwrap();
        for z in 0..SIZE {
            for y in 0..SIZE {
                let row = row_index(y, z);
                let mask = c.row_mask(row);
                let slice = c.row(row);
                for (x, &sx) in slice.iter().enumerate() {
                    let expected = !c.symbol(x, y, z).is_air();
                    assert_eq!(sx != 0, expected, "行切片与主体不一致");
                    assert_eq!((mask >> x) & 1 == 1, expected, "行掩码与主体不一致");
                }
            }
        }
    }

    #[test]
    fn from_fn_builds_indexes() {
        // 一半填充、一半空气的棋盘。
        let c = Chunk::from_fn(|x, y, z| {
            if (x ^ y ^ z) & 1 == 0 {
                Symbol::from_geometry(1, 3)
            } else {
                Symbol::AIR
            }
        })
        .unwrap();
        let (rows, summary, occupied, nonempty) = scan_truth(c.body());
        assert_eq!(c.occupied(), occupied);
        assert_eq!(c.plane_summary(), summary);
        for (row, &truth) in rows.iter().enumerate() {
            assert_eq!(c.row_mask(row), truth, "行掩码与重扫描不一致（row={row}）");
        }
        assert_eq!(c.nonempty_rows().len(), nonempty.len());
        for row in nonempty {
            assert!(c.nonempty_rows().contains(row));
        }
        // 槽位表与符号组成一致。
        assert_eq!(c.slot_of(Symbol::from_geometry(1, 3)), Some(0));
        assert_eq!(c.slots().len(), 1);
        assert_eq!(c.slots().count_of(0), occupied as u16);
    }

    #[test]
    fn from_fn_uses_wide_slots_for_thirty_three_symbols() {
        let c = Chunk::from_fn(|x, y, z| {
            let idx = voxel_offset(x, y, z);
            if idx < MAX_SYMBOLS + 1 {
                Symbol::from_geometry(1, idx as u8)
            } else {
                Symbol::AIR
            }
        })
        .unwrap();
        assert_eq!(c.occupied(), MAX_SYMBOLS as u32 + 1);
        assert_eq!(c.slots().len(), MAX_SYMBOLS + 1);
        assert_eq!(c.slot_of(Symbol::from_geometry(1, 32)), Some(32));
        assert_eq!(c.slots().count_of(32), 1);
        assert!(c.emission_table().is_none());
        assert!(c.requested_owned_bytes() > Chunk::BASE_REQUESTED_OWNED_BYTES);
        assert!(c.requested_owned_bytes() <= Chunk::MAX_REQUESTED_OWNED_BYTES);
    }

    #[test]
    fn from_fn_preserves_all_state_material_combinations_at_full_occupancy() {
        let combinations = (STATE_COUNT - 1) * 256;
        let symbol = |idx: usize| {
            let n = idx % combinations;
            Symbol::new(
                StateId::from_u8(1 + (n / 256) as u8).unwrap(),
                MaterialId(n as u8),
            )
        };
        let c = Chunk::from_fn(|x, y, z| symbol(voxel_offset(x, y, z))).unwrap();
        assert_eq!(c.occupied(), VOXELS as u32);
        assert_eq!(c.slots().len(), combinations);
        assert_eq!(c.nonempty_rows().len(), ROWS);
        for offset in 0..VOXELS {
            assert_eq!(c.symbol_at(offset), symbol(offset));
        }
        for idx in 0..combinations {
            let slot = idx as u16;
            assert_eq!(c.slot_of(symbol(idx)), Some(slot));
            assert_eq!(c.symbol_of_slot(slot), Some(symbol(idx)));
            let count = VOXELS / combinations + usize::from(idx < VOXELS % combinations);
            assert_eq!(usize::from(c.slots().count_of(slot)), count);
        }
        assert!(c.emission_table().is_none());
        assert!(c.requested_owned_bytes() <= Chunk::MAX_REQUESTED_OWNED_BYTES);

        let target = symbol(combinations - 1);
        let mut edit = c.begin_edit();
        for z in 0..SIZE {
            for y in 0..SIZE {
                for x in 0..SIZE {
                    edit.set(x, y, z, target).unwrap();
                }
            }
        }
        let compact = edit.publish();
        assert_eq!(compact.version(), c.version() + 1);
        assert_eq!(compact.occupied(), VOXELS as u32);
        assert_eq!(compact.slots().len(), 1);
        assert_eq!(compact.symbol_of_slot(0), Some(target));
        assert_eq!(usize::from(compact.slots().count_of(0)), VOXELS);
        assert_eq!(
            compact.requested_owned_bytes(),
            Chunk::BASE_REQUESTED_OWNED_BYTES
        );
        assert!(compact.emission_table().is_some());
        assert_eq!(c.slots().len(), combinations);
        assert_eq!(c.slot_of(target), Some((combinations - 1) as u16));
        assert_eq!(c.symbol(0, 0, 0), symbol(0));
    }

    #[test]
    fn from_fn_rejects_invalid_raw_symbol_after_valid_prefix() {
        let invalid = Symbol(u16::MAX);
        assert!(!invalid.is_valid());
        let result = Chunk::from_fn(|x, _, _| {
            if x == 31 {
                invalid
            } else {
                Symbol::from_geometry(61, 255)
            }
        });
        assert_eq!(result, Err(EditError::InvalidSymbol(invalid)));
    }

    /// 基准报告：mean/min/加速比（SIMD 相对标量，基于 benchmark crate 采样）。
    fn report(name: &str, simd: &[benchmark::Duration], scalar: &[benchmark::Duration]) {
        let mean = |v: &[benchmark::Duration]| -> f64 {
            v.iter().map(|d| d.as_nanos() as f64).sum::<f64>() / v.len() as f64
        };
        let min = |v: &[benchmark::Duration]| -> u128 {
            v.iter().map(|d| d.as_nanos()).min().unwrap_or_default()
        };
        let ma = mean(simd);
        let mb = mean(scalar);
        println!(
            "{name}: SIMD mean={ma:.0}ns min={}ns | 标量 mean={mb:.0}ns min={}ns | 加速 {:.2}×",
            min(simd),
            min(scalar),
            mb / ma.max(1e-12)
        );
    }

    /// `row_mask_simd` 独立内核的微基准（`from_fn` 已用标量；本基准证明该
    /// 内核本身对批量消费方按行使用时仍有收益）：
    /// `cargo test --release -p voxel -- --ignored --nocapture`
    #[test]
    #[ignore = "性能基准（release 手动运行）"]
    fn bench_row_mask_simd_vs_scalar() {
        use benchmark::benchmark_block;
        let c = Chunk::from_fn(|x, y, z| {
            if (x + y + z) % 3 == 0 {
                Symbol::AIR
            } else {
                Symbol::from_geometry(1, 1)
            }
        })
        .unwrap();
        let body = c.body();
        let rounds = 20_000usize;
        let simd = benchmark_block!(rounds, {
            for row in 0..ROWS {
                std::hint::black_box(body.row_mask_simd(row));
            }
        });
        let scalar = benchmark_block!(rounds, {
            for row in 0..ROWS {
                let mut m = 0u32;
                let r = body.row(row);
                for (x, &s) in r.iter().enumerate() {
                    if s != 0 {
                        m |= 1u32 << x;
                    }
                }
                std::hint::black_box(m);
            }
        });
        report("row_mask 1024 行", &simd, &scalar);
    }
}
