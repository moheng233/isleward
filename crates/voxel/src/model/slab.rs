//! 小实体容器：**2 的幂填充平铺 slab**（设计报告 §2.1）。
//!
//! ```text
//! Slab
//! ├─ 尺寸三元组（log2 形式）: [lx, ly, lz]   ← 每轴区块数为 2 的幂（1..=16）
//! ├─ 原点（区块网格整数坐标，内容居中放置）
//! ├─ 槽位数组: Box<[Slot]>（一维平铺，行主序 x 最快）
//! ├─ 每轴占用摘要（3 个 u16 计数向量，剪枝用）
//! └─ 非空区块计数（occupied）
//! ```
//!
//! 寻址：局部区块坐标 → 槽位下标 = `x + 2^lx·(y + 2^ly·z)`，三次移位两次
//! 加法，无哈希、无比较、无分支。全量遍历 = 顺序扫槽位数组（缓存完美）。
//!
//! 档位制（§2.1"尺寸分档预分配"）：不按精确尺寸开槽，而是覆盖内容的最小
//! 2 幂档位（每轴 ≤16 区块）；增长越档时整体搬移（居中放置，小实体成本
//! 可忽略）；超过 16 区块/轴时由编辑路径整体迁移到区域表（见 `edit.rs`）。

use crate::model::coord::{I3, I3Ops};
use crate::model::slot::Slot;

/// 每轴最大档位指数（16 区块 = 64 m 实体边界，超过则迁移区域表）。
pub(crate) const MAX_SLAB_LOG2: u8 = 4;

/// 2 的幂填充平铺 slab（见模块文档）。
#[derive(Clone, Debug)]
pub(crate) struct Slab {
    /// 区块网格原点（全局区块坐标，内容居中的负向端点）。
    origin: I3,
    /// 每轴档位指数（区块数 = `1 << log2`）。
    log2: [u8; 3],
    /// 一维平铺槽位数组（行主序 x 最快）。
    slots: Box<[Slot]>,
    /// 每轴切片非空槽计数（剪枝摘要；`axis_occ[a][i]` = 轴 a 第 i 个切片）。
    axis_occ: [Vec<u16>; 3],
    /// 非空槽计数。
    occupied: u32,
}

impl Slab {
    /// 最小档位空 slab（1×1×1 单槽）。
    pub(crate) fn empty() -> Self {
        Self {
            origin: I3::ZERO,
            log2: [0, 0, 0],
            slots: vec![Slot::Empty].into_boxed_slice(),
            axis_occ: [vec![0], vec![0], vec![0]],
            occupied: 0,
        }
    }

    /// 工作副本（事务初始化：整表复制，O(槽位数) 微秒级）。
    pub(crate) fn from_base(base: &Self) -> Self {
        base.clone()
    }

    /// 每轴区块数。
    #[inline]
    pub(crate) fn extent(&self) -> I3 {
        I3::new(1 << self.log2[0], 1 << self.log2[1], 1 << self.log2[2])
    }

    /// 区块坐标是否在槽位覆盖范围内。
    #[inline]
    pub(crate) fn contains(&self, b: I3) -> bool {
        let ext = self.extent();
        b.cmpge(self.origin).all() && b.lt_axis(self.origin + ext)
    }

    /// 槽位下标（行主序 x 最快）；调用方保证 `contains(b)`。
    #[inline]
    pub(crate) fn index(&self, b: I3) -> usize {
        let l = b - self.origin;
        debug_assert!(l.x >= 0 && l.y >= 0 && l.z >= 0, "区块坐标在覆盖范围外");
        let sx = 1usize << self.log2[0];
        let sy = 1usize << self.log2[1];
        l.x as usize + sx * (l.y as usize + sy * (l.z as usize))
    }

    /// 槽位引用。
    #[inline]
    pub(crate) fn slot(&self, b: I3) -> &Slot {
        &self.slots[self.index(b)]
    }

    /// 槽位数组整体（供迁移装箱/调试）。
    #[inline]
    pub(crate) fn slots(&self) -> &[Slot] {
        &self.slots
    }

    /// 槽位可变引用。
    #[inline]
    pub(crate) fn slot_mut(&mut self, b: I3) -> &mut Slot {
        let i = self.index(b);
        &mut self.slots[i]
    }

    /// 槽位下标 → 全局区块坐标。
    #[inline]
    pub(crate) fn block_at(&self, i: usize) -> I3 {
        let sx = 1usize << self.log2[0];
        let sy = 1usize << self.log2[1];
        let l = I3::new(
            (i & (sx - 1)) as i32,
            ((i >> self.log2[0]) & (sy - 1)) as i32,
            (i >> (self.log2[0] + self.log2[1])) as i32,
        );
        l + self.origin
    }

    /// 非空槽计数。
    #[inline]
    pub(crate) fn occupied(&self) -> u32 {
        self.occupied
    }

    /// 剪枝摘要（轴 a 的切片数 = `1 << log2[a]`；当前供诊断/测试）。
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn axis_occ(&self, axis: usize) -> &[u16] {
        &self.axis_occ[axis]
    }

    /// 重扫槽位数组，重建每轴占用摘要与非空槽计数（发布结算点调用）。
    pub(crate) fn rebuild_summary(&mut self) {
        let sx = 1usize << self.log2[0];
        let sy = 1usize << self.log2[1];
        self.axis_occ = [
            vec![0u16; sx],
            vec![0u16; sy],
            vec![0u16; 1usize << self.log2[2]],
        ];
        let mut occupied = 0u32;
        for (i, slot) in self.slots.iter().enumerate() {
            if slot.is_empty() {
                continue;
            }
            occupied += 1;
            let (x, y, z) = (
                i & (sx - 1),
                (i >> self.log2[0]) & (sy - 1),
                i >> (self.log2[0] + self.log2[1]),
            );
            self.axis_occ[0][x] += 1;
            self.axis_occ[1][y] += 1;
            self.axis_occ[2][z] += 1;
        }
        self.occupied = occupied;
    }

    /// 非空槽的块级内容边界 `(min, max)`（含）；全空返回 `None`。
    pub(crate) fn content_bounds(&self) -> Option<(I3, I3)> {
        let mut min: Option<I3> = None;
        let mut max: Option<I3> = None;
        for (i, slot) in self.slots.iter().enumerate() {
            if !slot.is_empty() {
                let b = self.block_at(i);
                min = Some(match min {
                    None => b,
                    Some(m) => m.min(b),
                });
                max = Some(match max {
                    None => b,
                    Some(m) => m.max(b),
                });
            }
        }
        min.zip(max)
    }

    /// 扩档搬移：内容居中放置到新盒（`new_log2` 每轴 ≤ [`MAX_SLAB_LOG2`]）。
    ///
    /// 成本 O(槽位数)（小实体档位 ≤ 16³ = 4096 槽，微秒级，见设计报告 §2.1
    /// "小实体迁移成本可忽略"）。
    pub(crate) fn grow(&self, new_origin: I3, new_log2: [u8; 3]) -> Self {
        debug_assert!(new_log2.iter().all(|&l| l <= MAX_SLAB_LOG2));
        let new_len = 1usize << (new_log2[0] + new_log2[1] + new_log2[2]);
        let mut grown = Slab {
            origin: new_origin,
            log2: new_log2,
            slots: vec![Slot::Empty; new_len].into_boxed_slice(),
            axis_occ: [Vec::new(), Vec::new(), Vec::new()],
            occupied: 0,
        };
        for (i, slot) in self.slots.iter().enumerate() {
            if !slot.is_empty() {
                let b = self.block_at(i);
                let ni = grown.index(b);
                grown.slots[ni] = slot.clone();
            }
        }
        grown.rebuild_summary();
        grown
    }

    /// 顺序遍历非空槽（回调 `(全局区块坐标, &Slot)`；缓存完美扫描）。
    pub(crate) fn for_each_block(&self, mut f: impl FnMut(I3, &Slot)) {
        for (i, slot) in self.slots.iter().enumerate() {
            if !slot.is_empty() {
                let b = self.block_at(i);
                f(b, slot);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 单元测试
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbol::FullSymbol;

    #[test]
    fn empty_slab_layout() {
        let s = Slab::empty();
        assert_eq!(s.extent(), I3::new(1, 1, 1));
        assert_eq!(s.occupied(), 0);
        assert!(s.contains(I3::ZERO));
        assert!(!s.contains(I3::new(1, 0, 0)));
        assert!(s.content_bounds().is_none());
    }

    #[test]
    fn index_is_row_major_x_fastest() {
        // 2×2×2：下标 = x + 2·(y + 2·z)。
        let s = Slab {
            origin: I3::ZERO,
            log2: [1, 1, 1],
            slots: vec![Slot::Empty; 8].into_boxed_slice(),
            axis_occ: [vec![0; 2], vec![0; 2], vec![0; 2]],
            occupied: 0,
        };
        assert_eq!(s.index(I3::new(0, 0, 0)), 0);
        assert_eq!(s.index(I3::new(1, 0, 0)), 1);
        assert_eq!(s.index(I3::new(0, 1, 0)), 2);
        assert_eq!(s.index(I3::new(1, 1, 0)), 3);
        assert_eq!(s.index(I3::new(0, 0, 1)), 4);
        assert_eq!(s.index(I3::new(1, 1, 1)), 7);
        // block_at 反解。
        for i in 0..8 {
            assert_eq!(s.index(s.block_at(i)), i, "反解回环失败");
        }
    }

    #[test]
    fn negative_origin_indexing() {
        // origin 可为负：(-2..0) × (0..2) × (-1..1)。
        let s = Slab {
            origin: I3::new(-2, 0, -1),
            log2: [1, 1, 1],
            slots: vec![Slot::Empty; 8].into_boxed_slice(),
            axis_occ: [vec![0; 2], vec![0; 2], vec![0; 2]],
            occupied: 0,
        };
        assert_eq!(s.index(I3::new(-2, 0, -1)), 0);
        assert_eq!(s.index(I3::new(-1, 1, 0)), 7);
        assert!(s.contains(I3::new(-2, 0, -1)));
        assert!(!s.contains(I3::new(-3, 0, -1)));
    }

    #[test]
    fn rebuild_and_grow_preserve_content() {
        let mut s = Slab::empty();
        *s.slot_mut(I3::ZERO) = Slot::Uniform(FullSymbol::with_material(1));
        // 扩档到 2×2×2 后再写第二块（空 slab 只有 1 个槽）。
        s = s.grow(I3::ZERO, [1, 1, 1]);
        *s.slot_mut(I3::new(1, 0, 0)) = Slot::Uniform(FullSymbol::with_material(2));
        s.rebuild_summary();
        assert_eq!(s.occupied(), 2);
        assert_eq!(s.axis_occ(0), &[1, 1]);
        assert_eq!(s.axis_occ(1), &[2, 0]);
        assert_eq!(s.axis_occ(2), &[2, 0]);
        assert_eq!(s.content_bounds(), Some((I3::ZERO, I3::new(1, 0, 0))));

        // 扩档到 2×2×2，内容居中（span x=2 → 居中后 origin 不变）。
        let g = s.grow(I3::ZERO, [1, 1, 1]);
        assert_eq!(g.occupied(), 2);
        assert!(matches!(g.slot(I3::ZERO), Slot::Uniform(_)));
        assert!(matches!(g.slot(I3::new(1, 0, 0)), Slot::Uniform(_)));
        assert!(matches!(g.slot(I3::new(0, 1, 0)), Slot::Empty));

        // 扩档到 4×2×2，origin 平移使内容居中。
        let g2 = s.grow(I3::new(-1, 0, 0), [2, 1, 1]);
        assert_eq!(g2.origin, I3::new(-1, 0, 0));
        assert!(matches!(g2.slot(I3::new(0, 0, 0)), Slot::Uniform(_)));
        assert!(matches!(g2.slot(I3::new(1, 0, 0)), Slot::Uniform(_)));
        assert!(matches!(g2.slot(I3::new(-1, 0, 0)), Slot::Empty));
        assert_eq!(g2.index(I3::new(0, 0, 0)), 1);
    }

    #[test]
    fn traversal_visits_all_nonempty() {
        // 4×4×1 slab（覆盖 (2,0,0) 与 (0,3,0)）。
        let mut s = Slab::empty();
        s = s.grow(I3::ZERO, [2, 2, 0]);
        *s.slot_mut(I3::new(2, 0, 0)) = Slot::Uniform(FullSymbol::with_material(1));
        *s.slot_mut(I3::new(0, 3, 0)) = Slot::Uniform(FullSymbol::with_material(2));
        s.rebuild_summary();
        let mut found = Vec::new();
        s.for_each_block(|b, slot| found.push((b, slot.occupied_voxels())));
        assert_eq!(found.len(), 2);
        assert!(found.contains(&(I3::new(2, 0, 0), 32_768)));
        assert!(found.contains(&(I3::new(0, 3, 0), 32_768)));
    }
}
