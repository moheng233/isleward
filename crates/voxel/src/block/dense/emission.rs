//! 配对发射表：槽位 × 槽位 × 轴 → 6 位面掩码。
//!
//! 这是形状系统的运行时化身：对每对槽位 (A, B) 与每个轴，预先算好一个
//! 6 位掩码，回答"**A 体素沿该轴紧邻 B 体素时，A 还剩哪些面需要发射**"。
//! 尺寸上限 32×32×3 字节 = 3 KiB，小到可以整表常驻 L1。
//!
//! 小槽位表在**编辑事务结算时**构建（符号组成变化才重建），由两张
//! 全局静态表——形状注册表与形状对邻接表——推导而来。此后 mesh 化的
//! 热循环只需一次字节级表加载。宽槽位表直接查询全局邻接，无槽位平方空间开销。
//!
//! ## 方向约定（重要）
//!
//! 表项 `get(a, b, axis)` 固定以 **b 在 a 的 +axis 侧**构造，返回 a 的
//! **+axis 面**的剩余发射面（接触面判定）：其 `pos_face(axis)` 位为 0
//! ⇔ a 的 +axis 面被 b 完全遮挡。
//!
//! 查询 **a 的 -axis 面**（邻居 c 在 -axis 侧）不走本表，走邻接表的
//! [`ShapeAdjacency::occludes_neg`]（接触面为 a 的 -axis 面 = c 的 +axis 面，
//! 即 (c, a, axis) 项的 `b ⊆ a` 判定位）——本表只回答"b 在 a 的 +axis 侧"
//! 一个方向，-axis 面由对称的包含判定回答，避免互补可见性的方向歧义。
//!
//! 空气符号不在槽位表中：邻居为空气时 mesh 化直接发射（无需查表）。

use super::slots::SymbolTable;
use crate::consts::*;
use crate::shape::{SHAPES, ShapeAdjacency};

/// 配对发射表（32×32×3 = 3 KiB，整表常驻 L1）。
#[derive(Clone, PartialEq, Eq)]
pub struct EmissionTable {
    data: [u8; MAX_SYMBOLS * MAX_SYMBOLS * 3],
}

/// 编译期布局断言（发射表尺寸契约）。
const _: () = {
    assert!(
        core::mem::size_of::<EmissionTable>() == MAX_SYMBOLS * MAX_SYMBOLS * 3,
        "发射表必须恰为 3 KiB"
    );
};

impl Default for EmissionTable {
    fn default() -> Self {
        Self {
            data: [0; MAX_SYMBOLS * MAX_SYMBOLS * 3],
        }
    }
}

impl EmissionTable {
    /// 小槽位表构建配对缓存，宽槽位表无配对缓存。
    pub fn build(slots: &SymbolTable, adj: &ShapeAdjacency) -> Option<Self> {
        if slots.len() > MAX_SYMBOLS {
            return None;
        }
        let mut t = Self::default();
        t.rebuild(slots, adj);
        Some(t)
    }

    /// 由当前槽位表的符号组成重建。编辑结算、符号组成变化时调用（微秒级）。
    ///
    /// 对每对槽位 (A, B) 与每轴：`emit = SHAPES[shape_a].faces & !ADJACENCY[a][b][axis]`。
    /// 表项按"b 在 a 的 +axis 侧"约定（见模块文档）。
    ///
    /// 先整表清零再填充：槽位集合收缩（符号被移除）时，旧表项必须被清除，
    /// 否则残留上一版符号组成的发射掩码（不变量 #5）。3 KiB 清零为纳秒级。
    fn rebuild(&mut self, slots: &SymbolTable, adj: &ShapeAdjacency) {
        self.data.fill(0);
        for sa in 0..slots.len() as u16 {
            let sha = slots.symbol_of(sa).unwrap().shape();
            for sb in 0..slots.len() as u16 {
                let shb = slots.symbol_of(sb).unwrap().shape();
                for axis in [AXIS_X, AXIS_Y, AXIS_Z] {
                    self.set(sa, sb, axis, emission_mask(sha, shb, axis, adj));
                }
            }
        }
    }

    /// 查询：槽位 A 沿 axis 紧邻槽位 B（B 在 A 的 +axis 侧）时，A 的剩余发射面掩码。
    #[inline]
    pub fn get(&self, a: u16, b: u16, axis: usize) -> u8 {
        let (a, b) = (usize::from(a), usize::from(b));
        if a >= MAX_SYMBOLS || b >= MAX_SYMBOLS {
            return 0;
        }
        self.data[(a * MAX_SYMBOLS + b) * 3 + axis]
    }

    /// 写入表项（构建用）。
    #[inline]
    fn set(&mut self, a: u16, b: u16, axis: usize, v: u8) {
        self.data[(usize::from(a) * MAX_SYMBOLS + usize::from(b)) * 3 + axis] = v;
    }
}

#[inline]
pub(super) fn emission_mask(a: u8, b: u8, axis: usize, adj: &ShapeAdjacency) -> u8 {
    SHAPES[usize::from(a)].faces & !adj.occlusion(a, b, axis)
}

impl core::fmt::Debug for EmissionTable {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "EmissionTable(3KiB)")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::ADJACENCY;
    use crate::symbol::Symbol;

    #[test]
    fn empty_table_is_all_zero() {
        let slots = SymbolTable::new();
        let t = EmissionTable::build(&slots, &ADJACENCY).unwrap();
        assert_eq!(t.data, [0u8; MAX_SYMBOLS * MAX_SYMBOLS * 3]);
    }

    #[test]
    fn cube_pair_occludes_contact_face() {
        // 两个符号 a（形状 1 = 立方体）与 b（形状 1）。
        let mut slots = SymbolTable::new();
        let sa = slots.insert(Symbol::from_geometry(1, 1)).unwrap();
        let sb = slots.insert(Symbol::from_geometry(1, 2)).unwrap();
        let t = EmissionTable::build(&slots, &ADJACENCY).unwrap();

        // a 的 +X 面被 b（在 +X 侧）遮挡 → 该位清除；其余面保留。
        let m = t.get(sa, sb, AXIS_X);
        assert_eq!(m & FACE_POS_X, 0, "+X 接触面应被遮挡");
        assert_ne!(m & FACE_NEG_X, 0, "-X 面应保留");
        assert_eq!(
            m & (FACE_NEG_Y | FACE_POS_Y | FACE_NEG_Z | FACE_POS_Z),
            0x3C
        );

        // 对称：b 的 -X 面被 a 遮挡（b 在 a 的 +X 侧 ⇔ a 在 b 的 -X 侧）。
        // 用 get(b, a, AXIS_X) 的 +X 位回答"b 的 -X 面是否被 a 挡"——同一接触面。
        let mb = t.get(sb, sa, AXIS_X);
        assert_eq!(mb & FACE_POS_X, 0, "对称查询：接触面应被遮挡");
    }

    #[test]
    fn rebuild_clears_stale_entries_when_slots_shrink() {
        // 回归：槽位集合收缩（符号移除）后，旧表项必须被清除（不变量 #5）。
        let mut slots = SymbolTable::new();
        slots.insert(Symbol::from_geometry(1, 1)).unwrap();
        let mut t = EmissionTable::build(&slots, &ADJACENCY).unwrap();
        // 1 个槽位时表项非零。
        assert_ne!(t.get(0, 0, AXIS_X), 0);

        // 槽位清空 → rebuild：整表必须归零（残留即 bug）。
        let empty = SymbolTable::new();
        t.rebuild(&empty, &ADJACENCY);
        for a in 0..MAX_SYMBOLS as u16 {
            for b in 0..MAX_SYMBOLS as u16 {
                for axis in [AXIS_X, AXIS_Y, AXIS_Z] {
                    assert_eq!(t.get(a, b, axis), 0, "槽位清空后发射表必须全零");
                }
            }
        }
    }
}
