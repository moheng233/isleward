//! 槽位三态：**空**（空气，不实例化区块）· **均匀**（整个 32³ 为同一完整方块符号，
//! 只存 16 位符号）· **区块引用**（`Arc<Chunk>` 不可变快照）。
//!
//! 设计报告 §3.1 的内存纪律：Uniform 标签把"大面积同材质舱壁、山体腹地"
//! 折叠成 16 字节条目；编辑时按需**升态**为真实区块（事务内完成，版本号
//! 一并递增）。降态（Chunk → Uniform）当前不实现——保持简单，注释标注
//! 为未来优化。

use std::sync::Arc;

use crate::Chunk;
use crate::consts::{SIZE, VOXELS, row_index};
use crate::model::coord::{Aabb, I3};
use crate::symbol::{FullSymbol, Symbol};

/// 槽位三态。
///
/// 不变量：`Uniform(s)` ⇒ 完整方块且所有符号位相同；同一斜面填满仍是 `Chunk`。
/// `Chunk(c)` ⇒ `!c.is_empty()`（空块不以对象形态存在，销槽在发布时完成）。
#[derive(Clone)]
pub enum Slot {
    /// 空气：不实例化区块，只占槽位本身。
    Empty,
    /// 整个 32³ 是同一完整方块符号（16 字节条目）。
    Uniform(FullSymbol),
    /// 已发布的不可变区块快照。
    Chunk(Arc<Chunk>),
}

impl Slot {
    /// Conservative requested bytes pinned by this slot's shared Chunk lease.
    /// Includes Arc counters, the Chunk value, and its complete internal heap.
    /// Empty/Uniform have no heap. Shared Chunks may be charged repeatedly; callers
    /// may deduplicate leases by `chunk_lease_identity`. This is not allocator RSS.
    pub fn retained_chunk_bytes(&self) -> usize {
        match self {
            Self::Chunk(chunk) => chunk.requested_owned_bytes() + 2 * core::mem::size_of::<usize>(),
            _ => 0,
        }
    }

    pub fn chunk_lease_identity(&self) -> Option<usize> {
        match self {
            Self::Chunk(chunk) => Some(Arc::as_ptr(chunk) as usize),
            _ => None,
        }
    }

    /// 是否空槽（空气）。
    #[inline]
    pub fn is_empty(&self) -> bool {
        matches!(self, Slot::Empty)
    }

    /// 占据体素数（`Empty`=0、`Uniform`=32768、`Chunk`=块内计数）。
    #[inline]
    pub fn occupied_voxels(&self) -> u32 {
        match self {
            Slot::Empty => 0,
            Slot::Uniform(_) => VOXELS as u32,
            Slot::Chunk(c) => c.occupied(),
        }
    }

    /// 块内读（`Empty` 返回空气）。
    #[inline]
    pub fn read(&self, l: I3) -> Symbol {
        match self {
            Slot::Empty => Symbol::AIR,
            Slot::Uniform(u) => u.symbol(),
            Slot::Chunk(c) => c.symbol(l.x as usize, l.y as usize, l.z as usize),
        }
    }

    /// 非空槽的块级体素 AABB（`b` 为区块坐标；含边界）。
    ///
    /// `Empty` 槽调用为非法（调用方保证只对非空槽调用）。
    pub fn block_aabb(&self, b: I3) -> Aabb {
        let base = b * SIZE as i32;
        match self {
            Slot::Empty => panic!("空槽没有 AABB"),
            Slot::Uniform(_) => Aabb {
                min: base,
                max: base + I3::splat(SIZE as i32 - 1),
            },
            Slot::Chunk(c) => {
                let ca = chunk_aabb(c).expect("非空块必有内容 AABB");
                Aabb {
                    min: base + ca.min,
                    max: base + ca.max,
                }
            }
        }
    }
}

/// 由行掩码层计算区块内容 AABB（含边界），**不扫描主体**。
///
/// 路径：`plane_summary` 位扫描定 z 边界 → 非空平面逐行查 `row_mask` 定
/// y 边界与行内 x 边界。全块最坏 ~1024 次 32 位掩码读取（4 KiB），
/// 微秒级；仅在"删除触碰 AABB 边界"的罕见发布路径上调用。
pub(crate) fn chunk_aabb(c: &Chunk) -> Option<Aabb> {
    let summary = c.plane_summary();
    if summary == 0 {
        return None;
    }
    let z_min = summary.trailing_zeros() as i32;
    let z_max = 31 - summary.leading_zeros() as i32;
    let mut x_min = SIZE as i32;
    let mut x_max = -1i32;
    let mut y_min = SIZE as i32;
    let mut y_max = -1i32;
    for z in z_min..=z_max {
        for y in 0..SIZE as i32 {
            let m = c.row_mask(row_index(y as usize, z as usize));
            if m != 0 {
                y_min = y_min.min(y);
                y_max = y_max.max(y);
                let x0 = m.trailing_zeros() as i32;
                let x1 = 31 - m.leading_zeros() as i32;
                x_min = x_min.min(x0);
                x_max = x_max.max(x1);
            }
        }
    }
    Some(Aabb {
        min: I3::new(x_min, y_min, z_min),
        max: I3::new(x_max, y_max, z_max),
    })
}

impl core::fmt::Debug for Slot {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Slot::Empty => write!(f, "Empty"),
            Slot::Uniform(u) => write!(f, "Uniform({u:?})"),
            Slot::Chunk(c) => write!(f, "Chunk(v{}, occ={})", c.version(), c.occupied()),
        }
    }
}

// ---------------------------------------------------------------------------
// 单元测试
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Chunk;

    #[test]
    fn chunk_lease_counts_all_owned_allocations_and_shares_identity() {
        let chunk = Arc::new(Chunk::empty());
        let expected = chunk.requested_owned_bytes() + 2 * core::mem::size_of::<usize>();
        assert!(expected > crate::consts::BODY_BYTES);
        let first = Slot::Chunk(Arc::clone(&chunk));
        let second = first.clone();
        assert_eq!(first.retained_chunk_bytes(), expected);
        assert_eq!(second.retained_chunk_bytes(), expected);
        assert_eq!(first.chunk_lease_identity(), second.chunk_lease_identity());
        assert_eq!(Slot::Empty.retained_chunk_bytes(), 0);
        assert_eq!(
            Slot::Uniform(FullSymbol::with_material(1)).retained_chunk_bytes(),
            0
        );
        assert!(Slot::Empty.chunk_lease_identity().is_none());
    }

    #[test]
    fn empty_slot_reads_air() {
        let s = Slot::Empty;
        assert!(s.is_empty());
        assert_eq!(s.occupied_voxels(), 0);
        assert_eq!(s.read(I3::new(0, 0, 0)), Symbol::AIR);
    }

    #[test]
    fn uniform_slot_reads_constant() {
        let s = Slot::Uniform(FullSymbol::with_material(7));
        assert!(!s.is_empty());
        assert_eq!(s.occupied_voxels(), VOXELS as u32);
        for l in [I3::new(0, 0, 0), I3::new(31, 31, 31), I3::new(17, 3, 9)] {
            assert_eq!(s.read(l), Symbol::from_geometry(1, 7));
        }
        // 整块 AABB。
        assert_eq!(
            s.block_aabb(I3::new(1, -2, 3)),
            Aabb {
                min: I3::new(32, -64, 96),
                max: I3::new(63, -33, 127),
            }
        );
    }

    #[test]
    fn chunk_slot_aabb_from_mask_layer() {
        // 只填一个体素 → 块级 AABB 恰为该点。
        let c = Chunk::from_fn(|x, y, z| {
            if (x, y, z) == (5, 6, 7) {
                Symbol::from_geometry(1, 1)
            } else {
                Symbol::AIR
            }
        })
        .unwrap();
        let s = Slot::Chunk(Arc::new(c));
        let b = I3::new(0, 0, 0);
        assert_eq!(s.block_aabb(b), Aabb::point(I3::new(5, 6, 7)));
        // 负区块坐标同样正确（base = b*32）。
        let s2 = Slot::Chunk(Arc::new(
            Chunk::from_fn(|x, y, z| {
                if x == 0 && y == 0 && z == 0 {
                    Symbol::from_geometry(1, 1)
                } else {
                    Symbol::AIR
                }
            })
            .unwrap(),
        ));
        assert_eq!(
            s2.block_aabb(I3::new(-1, -1, -1)),
            Aabb::point(I3::new(-32, -32, -32))
        );
    }
}
