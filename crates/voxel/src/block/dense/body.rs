//! 主体：32 平面 × 32 行 × 32 体素的 16 位符号数组（64 KiB）。
//!
//! - 行主序 x 最快：`offset = x + 32·(y + 32·z)`。
//! - 基址 64 字节对齐（`#[repr(align(64))]`）+ 每行恰好 64 字节 ⇒
//!   **每一行自动落在缓存线边界上**，任何沿行方向的 SIMD 加载都是对齐的、
//!   单缓存线的、无撕裂的。
//!
//! 该对齐由分配纪律一次性锁死（`Box<BodyStorage>` 经由全局分配器保证
//! `align 64`），不靠运行时检查维持。
//!
//! 主体是**纯流式布局**：行掩码等索引结构刻意不与其混排（访问模式不同，
//! 见 [`super::mask`]）。

use core::fmt;

use crate::consts::*;
use crate::symbol::Symbol;

/// 主体：32 平面 × 32 行 × 32 体素的 16 位符号数组（64 KiB）。
#[repr(align(64))]
#[derive(Clone, PartialEq, Eq)]
pub struct BodyStorage {
    voxels: [u16; VOXELS],
}

/// 编译期布局断言（分配纪律的契约面）。
const _: () = {
    assert!(
        core::mem::size_of::<BodyStorage>() == BODY_BYTES,
        "主体必须恰为 64 KiB"
    );
    assert!(
        core::mem::align_of::<BodyStorage>() == 64,
        "主体必须 64 B 对齐"
    );
    assert!(core::mem::size_of::<u16>() == 2);
};

impl BodyStorage {
    /// 全空气主体（零号符号恒为空气，整段字节全零）。
    pub const fn empty() -> Self {
        Self {
            voxels: [SYMBOL_AIR; VOXELS],
        }
    }

    /// 线性偏移读（偏移 = `voxel_offset(x, y, z)`）。
    #[inline]
    pub fn symbol_at(&self, offset: usize) -> Symbol {
        Symbol(self.voxels[offset])
    }

    /// 坐标读。
    #[inline]
    pub fn symbol_xyz(&self, x: usize, y: usize, z: usize) -> Symbol {
        self.symbol_at(voxel_offset(x, y, z))
    }

    /// 行切片（64 字节，缓存线边界对齐）。行号 = `row_index(y, z)`。
    #[inline]
    pub fn row(&self, row: usize) -> &[u16; ROW_LEN] {
        let base = row * ROW_LEN;
        (&self.voxels[base..base + ROW_LEN])
            .try_into()
            .expect("行切片长度恒为 32")
    }

    /// SIMD 行掩码：一次 64 字节宽加载，得出行内非空气体素的位掩码
    /// （位 `x` = 第 `x` 个体素非空，与逐位约定 `1u32 << x` 一致）。
    ///
    /// 行基址 64 B 对齐（分配纪律）+ 行恰好 64 B ⇒ 该宽加载是**对齐**的、
    /// 单缓存线的。AVX2 目标下为 2×256 位比较 + movemask + popcnt，
    /// 替代 32 次标量移位/分支。
    #[inline]
    pub fn row_mask_simd(&self, row: usize) -> u32 {
        use simba::simd::{SimdBool, SimdPartialOrd, SimdValue, u16x32};
        let v = u16x32::from(*self.row(row));
        v.simd_ne(u16x32::splat(0)).bitmask() as u32
    }

    /// 底层符号流（供消费方批量遍历/SIMD）。
    #[inline]
    pub fn as_slice(&self) -> &[u16; VOXELS] {
        &self.voxels
    }

    /// 基址（64 字节对齐，供 SIMD 消费方做宽加载）。
    #[inline]
    pub fn as_ptr(&self) -> *const u16 {
        self.voxels.as_ptr()
    }

    /// 线性偏移写（编辑路径用，与行掩码层同事务记账，见 [`super::chunk::Chunk::apply_write`]）。
    #[inline]
    pub(crate) fn set_voxel(&mut self, offset: usize, sym: Symbol) {
        self.voxels[offset] = sym.0;
    }

    #[inline]
    pub(crate) fn fill_row(&mut self, row: usize, sym: Symbol) {
        let base = row * ROW_LEN;
        self.voxels[base..base + ROW_LEN].fill(sym.0);
    }
}

impl fmt::Debug for BodyStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BodyStorage(64KiB, base={:#x})", self.as_ptr() as usize)
    }
}
