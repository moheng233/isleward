//! 体素符号：形状（5 位）× 材质（8 位）的组合编码，打包进一个 16 位值。
//!
//! 材质不与形状打包进同一个编码位段之外——没有第二份数据流，一次读取同时
//! 得到物理查询和渲染查询所需的全部信息。

use crate::consts::SYMBOL_AIR;
use crate::shape::Shape;

/// 一个体素的完整身份。**零号符号恒为空气**（[`Symbol::AIR`]），
/// 这让"整行/整平面是否为空"退化为"该段字节是否全零"，可用单条宽比较完成。
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
#[repr(transparent)]
pub struct Symbol(pub u16);

/// 可作为均质实心区域值的符号。保留完整 `u16` 身份，不查询材质的光学属性。
/// 私有字段防止安全调用方把空气、斜面或保留形状塞进均质槽。
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(transparent)]
pub struct FullSymbol(Symbol);

impl FullSymbol {
    pub const fn new(symbol: Symbol) -> Option<Self> {
        if symbol.shape() == Shape::Full.as_u8() {
            Some(Self(symbol))
        } else {
            None
        }
    }

    pub const fn with_material(material: u8) -> Self {
        Self(Symbol::new(Shape::Full.as_u8(), material))
    }

    #[inline]
    pub const fn symbol(self) -> Symbol {
        self.0
    }
}

impl Symbol {
    /// 空气符号（恒等于 0）。
    pub const AIR: Symbol = Symbol(SYMBOL_AIR);
    /// 形状位段掩码（低 5 位，上限 31 种形状）。
    pub const SHAPE_MASK: u16 = 0x1F;
    /// 材质位段掩码（bit5..=12，上限 256 种材质）。
    pub const MATERIAL_MASK: u16 = 0xFF << 5;
    /// 位 13..=15 保留。
    ///
    /// 组合形状与材质。
    ///
    /// 注意：形状 0 是空气形状（体积与面覆盖均为 0，见 [`crate::shape`]），
    /// 正常情况下不应构造 `shape = 0 且 material ≠ 0` 的符号——它会被计入
    /// 占据体素（符号非零），但网格化不发射任何面。
    #[inline]
    pub const fn new(shape: u8, material: u8) -> Symbol {
        Symbol(((material as u16) << 5) | ((shape as u16) & Self::SHAPE_MASK))
    }

    /// 形状号（0..32）。
    #[inline]
    pub const fn shape(self) -> u8 {
        (self.0 & Self::SHAPE_MASK) as u8
    }

    /// 材质号（0..256）。
    #[inline]
    pub const fn material(self) -> u8 {
        ((self.0 >> 5) & 0xFF) as u8
    }

    /// 是否空气（恒等于符号 0）。
    #[inline]
    pub const fn is_air(self) -> bool {
        self.0 == SYMBOL_AIR
    }
}

impl core::fmt::Debug for Symbol {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.is_air() {
            write!(f, "Symbol(AIR)")
        } else {
            write!(
                f,
                "Symbol(shape={}, material={})",
                self.shape(),
                self.material()
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn air_is_zero() {
        assert_eq!(Symbol::AIR, Symbol(0));
        assert!(Symbol::AIR.is_air());
        assert_eq!(Symbol::default(), Symbol::AIR);
    }

    #[test]
    fn full_symbol_checks_shape_and_preserves_all_symbol_bits() {
        for bits in 0..=u16::MAX {
            let s = Symbol(bits);
            assert_eq!(
                FullSymbol::new(s).map(FullSymbol::symbol),
                (s.shape() == Shape::Full.as_u8()).then_some(s)
            );
        }
    }

    #[test]
    fn shape_material_roundtrip() {
        for shape in [0u8, 1, 7, 31] {
            for material in [0u8, 1, 100, 255] {
                let s = Symbol::new(shape, material);
                assert_eq!(s.shape(), shape, "形状位段回环失败");
                assert_eq!(s.material(), material, "材质位段回环失败");
            }
        }
    }

    #[test]
    fn material_shift_is_within_bits() {
        // 材质 255 的最高位不越过 bit12（保留位 13..=15 不被动）。
        let s = Symbol::new(31, 255);
        assert_eq!(s.0 & !(Symbol::SHAPE_MASK | Symbol::MATERIAL_MASK), 0);
    }
}
