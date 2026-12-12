//! 编辑事务：**复制—修改—发布**（COW）。
//!
//! 事务流程（§6 生命周期 · 编辑）：
//!
//! 1. **复制**：事务首次触及某区块时，[`Chunk::begin_edit`] 复制其主体与
//!    元数据（约 74 KiB 的顺序 memcpy，微秒级量级）。**每块每事务至多复制
//!    一次**——由区域表事务簿记保证（本类型的调用纪律）。
//! 2. **修改**：事务内该块的后续所有写入都落在副本上（[`ChunkEdit::set`]），
//!    同事务增量记账（主体 → 行掩码 → 非空行列表 → 平面汇总 → 占据计数 →
//!    槽位表），全部 O(1)，从不扫描。
//! 3. **发布**：事务结束时版本戳 +1；符号组成变化才重建发射表（微秒级）。
//!    新快照由区域表在短写锁下原子交换进槽位。旧快照被所有在途读者自然
//!    持有，最后一个持有者释放时自动回收——缓冲生命周期问题被引用计数
//!    免费解决，没有任何显式的"等待渲染完成"逻辑。
//!
//! 区块本身无锁、无坐标：并发控制与位置住在区域表（区块的"上级"）。

use super::chunk::Chunk;
use super::slots::TableFull;
use crate::consts::*;
use crate::symbol::Symbol;

/// 编辑错误。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EditError {
    /// 新符号超出槽位表容量（32 种上限，受调色板逻辑约束）。
    TableFull(TableFull),
}

impl From<TableFull> for EditError {
    fn from(e: TableFull) -> Self {
        EditError::TableFull(e)
    }
}

/// 区块的可变工作副本（编辑事务载体）。
///
/// 从 [`Chunk::begin_edit`] 获得；原块不受任何影响（不可变快照语义）。
/// 以 [`ChunkEdit::publish`] 结束事务（版本戳 +1），或直接丢弃（放弃编辑）。
#[derive(Clone)]
pub struct ChunkEdit {
    chunk: Chunk,
    /// 符号组成是否变化（槽位集合增删）→ 发布时重建发射表（不变量 #5）。
    slots_dirty: bool,
}

impl Chunk {
    /// 复制—修改—发布 的"**复制**"步：生成可变工作副本（约 74 KiB 顺序
    /// memcpy）。原块保持不变，可继续被所有在途读者共享。
    ///
    /// 事务簿记纪律：**每块每事务至多调用一次**（区域表保证），
    /// 使"每块每事务至多一次复制"成为事实。
    pub fn begin_edit(&self) -> ChunkEdit {
        ChunkEdit {
            chunk: self.clone(),
            slots_dirty: false,
        }
    }
}

impl ChunkEdit {
    /// 只读查询当前编辑副本。
    #[inline]
    pub fn symbol(&self, x: usize, y: usize, z: usize) -> Symbol {
        self.chunk.symbol(x, y, z)
    }

    /// 当前编辑副本的版本戳（发布前的继承版本）。
    #[inline]
    pub fn version(&self) -> u32 {
        self.chunk.version()
    }

    /// 当前编辑副本的占据计数。
    #[inline]
    pub fn occupied(&self) -> u32 {
        self.chunk.occupied()
    }

    /// 写入单个体素：同事务内增量维护全部索引（见模块文档）。
    ///
    /// 错误（槽位表满）时**无副作用**：状态不变，可继续后续编辑。
    pub fn set(&mut self, x: usize, y: usize, z: usize, sym: Symbol) -> Result<(), EditError> {
        debug_assert!(x < SIZE && y < SIZE && z < SIZE, "体素坐标越界");
        let offset = voxel_offset(x, y, z);
        let old = self.chunk.symbol_at(offset);
        if old == sym {
            return Ok(());
        }
        // 预检：无副作用失败（can_insert 语义见 chunk.rs）。
        if !self.chunk.can_insert(old, sym) {
            return Err(EditError::TableFull(TableFull(sym)));
        }
        if self.chunk.apply_write(offset, sym) {
            self.slots_dirty = true;
        }
        Ok(())
    }

    /// 复制—修改—发布 的"**发布**"步：版本戳 +1；若符号组成变化则重建
    /// 发射表。返回新的**不可变快照**——由区域表以引用计数指针原子交换进
    /// 槽位（本类型不持有该职责）。
    pub fn publish(mut self) -> Chunk {
        self.chunk.finalize(self.slots_dirty);
        self.chunk
    }

    /// 放弃编辑（不发布）：副本随本类型销毁，原块不受影响。
    pub fn discard(self) {}
}

impl core::fmt::Debug for ChunkEdit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ChunkEdit")
            .field("slots_dirty", &self.slots_dirty)
            .field("chunk", &self.chunk)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::super::BodyStorage;
    use super::*;
    use crate::shape::ADJACENCY;

    /// 独立重扫描主体，返回 (行掩码数组, 平面汇总, 占据计数, 非空行集合, 符号→计数)。
    /// 测试专用的朴素"神谕"。
    fn scan_truth(
        body: &BodyStorage,
    ) -> (
        [u32; ROWS],
        u32,
        u32,
        Vec<usize>,
        std::collections::HashMap<u16, u16>,
    ) {
        let mut rows = [0u32; ROWS];
        let mut occupied = 0u32;
        let mut nonempty = Vec::new();
        let mut freq: std::collections::HashMap<u16, u16> = std::collections::HashMap::new();
        for z in 0..SIZE {
            for y in 0..SIZE {
                let row = row_index(y, z);
                let mut m = 0u32;
                for x in 0..SIZE {
                    let sym = body.symbol_xyz(x, y, z);
                    if !sym.is_air() {
                        m |= 1u32 << x;
                        occupied += 1;
                        *freq.entry(sym.0).or_insert(0) += 1;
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
        (rows, summary, occupied, nonempty, freq)
    }

    /// 校验区块的全部索引与主体逐位一致（不变量 #1、#2 的可执行形态）。
    fn assert_invariants(chunk: &Chunk) {
        let (rows, summary, occupied, nonempty, freq) = scan_truth(chunk.body());
        assert_eq!(chunk.occupied(), occupied, "占据计数与重扫描不一致");
        assert_eq!(chunk.plane_summary(), summary, "平面汇总与重扫描不一致");
        for (row, &truth) in rows.iter().enumerate() {
            assert_eq!(
                chunk.row_mask(row),
                truth,
                "行掩码与重扫描不一致（row={row}）"
            );
            let slice = chunk.row(row);
            for (x, &sx) in slice.iter().enumerate() {
                assert_eq!(
                    sx != 0,
                    (truth >> x) & 1 == 1,
                    "主体行切片与行掩码不一致（row={row}, x={x}）"
                );
            }
        }
        // 非空行列表 = 非空行集合（无序）。
        assert_eq!(
            chunk.nonempty_rows().len(),
            nonempty.len(),
            "非空行列表长度不一致"
        );
        for row in nonempty.iter() {
            assert!(
                chunk.nonempty_rows().contains(*row),
                "非空行 {row} 不在列表中"
            );
        }
        for row in chunk.nonempty_rows().iter() {
            assert!(nonempty.contains(&row), "列表包含非非空行 {row}");
        }
        // 槽位表与符号组成一致（派生缓存语义：可从主体重推导）。
        assert_eq!(
            chunk.slots().len(),
            freq.len(),
            "槽位表长度与符号种类不一致"
        );
        for (sym, count) in &freq {
            let slot = chunk.slot_of(Symbol(*sym)).expect("符号应在槽位表中");
            assert_eq!(chunk.slots().count_of(slot), *count, "槽位计数不一致");
        }
        for slot in 0..chunk.slots().len() as u8 {
            let sym = chunk.symbol_of_slot(slot).unwrap();
            assert!(freq.contains_key(&sym.0), "槽位表含主体中不存在的符号");
        }
        // 发射表：符号组成有效（与槽位表同源重建结果一致）。
        let rebuilt =
            crate::block::dense::emission::EmissionTable::build(chunk.slots(), &ADJACENCY);
        assert_eq!(
            chunk.emission_table(),
            &rebuilt,
            "发射表未随符号组成更新（不变量 #5）"
        );
    }

    // 确定性 LCG（固定种子）。
    struct Lcg(u32);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
            self.0
        }
    }

    #[test]
    fn cow_edit_keeps_original_untouched() {
        let base = Chunk::from_fn(|x, _y, _z| {
            if x % 2 == 0 {
                Symbol::new(1, 1)
            } else {
                Symbol::AIR
            }
        })
        .unwrap();
        let snapshot = base.clone();
        let mut edit = base.begin_edit();
        edit.set(0, 0, 0, Symbol::new(2, 9)).unwrap();
        edit.set(1, 1, 1, Symbol::AIR).unwrap();
        // 原块不受影响。
        assert_eq!(base, snapshot, "编辑不得触碰原块");
        assert_eq!(base.symbol(0, 0, 0), Symbol::new(1, 1));
        assert_eq!(base.occupied(), snapshot.occupied());
        let next = edit.publish();
        // 新版本：变更已应用，版本戳 +1。
        assert_eq!(next.symbol(0, 0, 0), Symbol::new(2, 9));
        assert_eq!(next.symbol(1, 1, 1), Symbol::AIR);
        assert_eq!(next.version(), base.version() + 1);
        // 原块仍然不变。
        assert_eq!(base, snapshot);
    }

    #[test]
    fn publish_bumps_version_every_time() {
        let c0 = Chunk::empty();
        let c1 = c0.begin_edit().publish();
        let c2 = c1.begin_edit().publish();
        assert_eq!(c0.version(), 0);
        assert_eq!(c1.version(), 1);
        assert_eq!(c2.version(), 2);
    }

    #[test]
    fn discard_drops_edits() {
        let base = Chunk::empty();
        let mut edit = base.begin_edit();
        edit.set(0, 0, 0, Symbol::new(1, 1)).unwrap();
        edit.discard();
        assert_eq!(base.occupied(), 0);
    }

    #[test]
    fn set_keeps_indexes_consistent_after_random_edits() {
        // 覆盖多种场景：插入/删除/换材质/行空转变/平面空转变。
        let mut rng = Lcg(0xC0FFEE);
        let mut chunk = Chunk::empty();
        for _ in 0..4000 {
            let x = (rng.next() % SIZE as u32) as usize;
            let y = (rng.next() % SIZE as u32) as usize;
            let z = (rng.next() % SIZE as u32) as usize;
            // 符号池：3 种形状 × 3 种材质 = 9 种 + 空气。
            let sym = match rng.next() % 10 {
                0 => Symbol::AIR,
                n => {
                    let shape = 1 + (n % 3) as u8;
                    let material = 1 + ((n / 3) % 3) as u8;
                    Symbol::new(shape, material)
                }
            };
            let mut edit = chunk.begin_edit();
            edit.set(x, y, z, sym).unwrap();
            chunk = edit.publish();
            assert_invariants(&chunk);
        }
        // 至少产生过一些非空气内容。
        assert!(chunk.occupied() > 0);
    }

    #[test]
    fn fill_and_clear_entire_chunk() {
        let mut chunk = Chunk::empty();
        // 填满。
        let mut edit = chunk.begin_edit();
        for z in 0..SIZE {
            for y in 0..SIZE {
                for x in 0..SIZE {
                    edit.set(x, y, z, Symbol::new(1, 1)).unwrap();
                }
            }
        }
        chunk = edit.publish();
        assert_eq!(chunk.occupied(), VOXELS as u32);
        assert_eq!(chunk.plane_summary(), 0xFFFF_FFFF);
        assert_eq!(chunk.nonempty_rows().len(), ROWS);
        assert_invariants(&chunk);

        // 清空。
        let mut edit = chunk.begin_edit();
        for z in 0..SIZE {
            for y in 0..SIZE {
                for x in 0..SIZE {
                    edit.set(x, y, z, Symbol::AIR).unwrap();
                }
            }
        }
        chunk = edit.publish();
        assert!(chunk.is_empty());
        assert_eq!(chunk.plane_summary(), 0);
        assert!(chunk.nonempty_rows().is_empty());
        assert!(chunk.slots().is_empty());
        assert_invariants(&chunk);
    }

    #[test]
    fn table_full_is_side_effect_free() {
        let mut chunk = Chunk::empty();
        // 先填入 32 种不同符号。
        let mut edit = chunk.begin_edit();
        for i in 0..MAX_SYMBOLS as u16 {
            let (x, y, z) = (i as usize % SIZE, (i as usize / SIZE) % SIZE, 0);
            edit.set(x, y, z, Symbol::new(1, i as u8)).unwrap();
        }
        chunk = edit.publish();
        assert_eq!(chunk.slots().len(), MAX_SYMBOLS);

        // 第 33 种符号 → TableFull，且状态不变。
        let mut edit = chunk.begin_edit();
        let err = edit.set(5, 5, 5, Symbol::new(1, 200)).unwrap_err();
        assert!(matches!(err, EditError::TableFull(_)));
        // 无副作用：编辑副本与发布前完全一致。
        assert_eq!(edit.occupied(), chunk.occupied());
        assert_eq!(edit.symbol(5, 5, 5), chunk.symbol(5, 5, 5));
        let after = edit.publish();
        assert_eq!(after.occupied(), chunk.occupied());
        assert_eq!(after.emission_table(), chunk.emission_table());
        assert_invariants(&after);
    }

    #[test]
    fn emission_rebuilds_only_when_symbol_composition_changes() {
        // 初始两个符号。
        let mut chunk = Chunk::empty();
        {
            let mut edit = chunk.begin_edit();
            edit.set(0, 0, 0, Symbol::new(1, 1)).unwrap();
            edit.set(1, 0, 0, Symbol::new(1, 2)).unwrap();
            chunk = edit.publish();
        }
        let _ = (
            chunk.slot_of(Symbol::new(1, 1)).unwrap(),
            chunk.slot_of(Symbol::new(1, 2)).unwrap(),
        );
        // 纯计数变化（材质不换、仅同符号增减）：发射表保持有效。
        let mut edit = chunk.begin_edit();
        edit.set(2, 0, 0, Symbol::new(1, 1)).unwrap(); // 只增加 a 的计数
        let next = edit.publish();
        assert_eq!(
            next.emission_table(),
            chunk.emission_table(),
            "计数变化不应重建发射表"
        );
        // 换材质（a → c）：符号组成变化 → 发射表重建。
        let mut edit = next.begin_edit();
        edit.set(0, 0, 0, Symbol::new(1, 3)).unwrap();
        let next2 = edit.publish();
        assert_ne!(
            next2.emission_table(),
            next.emission_table(),
            "符号组成变化必须重建发射表"
        );
        assert_invariants(&next2);
        // 立方体语义：b 在 a 的 +X 侧时 a 的 +X 面被挡。
        let (sc, sd) = (
            next2.slot_of(Symbol::new(1, 3)).unwrap(),
            next2.slot_of(Symbol::new(1, 2)).unwrap(),
        );
        assert_eq!(next2.emission(sc, sd, AXIS_X) & FACE_POS_X, 0);
    }

    #[test]
    fn set_same_symbol_is_noop() {
        let chunk = Chunk::empty();
        let mut edit = chunk.begin_edit();
        edit.set(0, 0, 0, Symbol::new(1, 1)).unwrap();
        let before = edit.occupied();
        edit.set(0, 0, 0, Symbol::new(1, 1)).unwrap(); // 相同写入
        assert_eq!(edit.occupied(), before);
        let next = edit.publish();
        assert_eq!(next.occupied(), 1);
        assert_eq!(next.version(), 1);
    }

    #[test]
    fn edit_snapshot_is_debug_printable() {
        let chunk = Chunk::empty();
        let edit = chunk.begin_edit();
        let s = format!("{edit:?}");
        assert!(s.contains("ChunkEdit"));
    }
}
