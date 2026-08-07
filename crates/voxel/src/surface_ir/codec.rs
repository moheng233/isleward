//! 64 位表面记录编解码与合并键。
//!
//! 条带与矩形共享一份 64 位记录布局（PLAN §5.2）：见 [`SurfaceRecord`]。
//!
//! | 位段 | 宽度 | 含义 |
//! |---|---:|---:|
//! | `family` | 4 | `0..14` |
//! | `layer_code` | 10 | 族相关偏置后的层常数 |
//! | `row` | 8 | 平面内行坐标 |
//! | `start` | 8 | 平面内起点 |
//! | `width_minus_one` | 8 | 宽度减一，支持 1..256 |
//! | `height_minus_one` | 8 | 高度减一；条带固定为 0 |
//! | `key_id` | 16 | 当前批次的合并键 ID |
//! | 保留 | 2 | 必须为 0 |
//!
//! 物理布局属于 ABI，必须通过 round-trip 测试与编译期尺寸断言锁定。
//!
//! ## 合并键
//!
//! [`MergeKey`] 决定两条面能否并入同一矩形（材质 + 渲染类 + 纹理/采样/
//! 几何标志）。批次内先收集、再按字段字典序排序去重、再分配
//! [`MergeKeyId`]——见 [`KeyTable::canonicalize`]。**禁止**用 `HashMap`
//! 迭代顺序直接设 ID（PLAN §5.1 不可妥协点）。

use crate::surface_ir::family::{SurfaceFamily, SurfaceFamilyInfo, SURFACE_FAMILY_COUNT};

/// 渲染批次：决定绘制队列与透明排序走向（PLAN §5.1）。
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum RenderClass {
    /// 不透明。
    Opaque = 0,
    /// mask 测试（1bit alpha）。
    Masked = 1,
    /// 混合透明。
    Blend = 2,
}

/// 合并键：决定两条面能否并入同一矩形。
///
/// 任意影响几何、法线、纹理连续性或渲染队列的字段都必须进入本类型——
/// 否则贪婪合并会把本应分拆的面错误合入。`key_id` 不在此结构里——分配
/// ID 由 [`KeyTable`] 在批内完成。
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct MergeKey {
    /// 材质号（0..=255）。
    pub material: u8,
    /// 渲染类（决定批次分段）。
    pub render_class: RenderClass,
    /// 族内变体（族共有几何时区分变体，例：斜面 Up/Down 同族不同变体）。
    pub family_variant: u8,
    /// 纹理映射模式。
    pub uv_mode: u8,
    /// 纹理上下文标志（旋转/镜像等）。
    pub uv_flags: u16,
    /// 几何标志（互补半格合并需要等价）。
    pub geometry_flags: u16,
    /// 采样标志（AO / 半格升整格等）。
    pub sample_flags: u16,
}

/// 批内合并键 ID（`0..65536`，详见 [`KeyTable`]）。
///
/// **不是**网络 ID，**不是**材质永久 ID——只在一个规范构建批次内有意义。
/// GPU 上传时同时上传规范排序后的 key 表。
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct MergeKeyId(pub u16);

impl MergeKeyId {
    /// 空键标记（网格未占据单元用）。
    pub const EMPTY: MergeKeyId = MergeKeyId(u16::MAX);
}

impl MergeKey {
    /// 互补半格升整格的两侧键兼容性（PLAN §7.2 第 5 步）。
    ///
    /// 升整格把两个半格合并为一个完整矩形，因此所有影响几何/纹理/采样/
    /// 渲染队列的字段必须一致；`family_variant` 是两侧半格的固有差异
    /// （不同族/变体互补），不参与兼容比较。
    #[inline]
    pub fn complementary_compatible(self, other: MergeKey) -> bool {
        self.material == other.material
            && self.render_class == other.render_class
            && self.uv_mode == other.uv_mode
            && self.uv_flags == other.uv_flags
            && self.sample_flags == other.sample_flags
            && self.geometry_flags == other.geometry_flags
    }
}

/// 规范合并键表：批次内按字典序排序去重后的 [`MergeKey`] 序列。
///
/// ID 分配顺序固定（PLAN §5.1）：先收集、再 `sort_unstable`、再 `dedup`、
/// 再按下标分配 [`MergeKeyId`]。任何依赖 `HashMap` 迭代顺序的写法都被
/// 禁止。
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct KeyTable {
    /// 规范排序后的键序列（按下标 = [`MergeKeyId`]）。
    pub keys: Vec<MergeKey>,
}

impl KeyTable {
    /// 从任意迭代器规范构建键表（排序 → 去重 → 按下标分配 ID）。
    pub fn canonicalize(input: impl IntoIterator<Item = MergeKey>) -> Self {
        let mut keys: Vec<MergeKey> = input.into_iter().collect();
        keys.sort_unstable();
        keys.dedup();
        // 上限 65536（key_id 16 位），第二批内极少触达。
        assert!(keys.len() <= u16::MAX as usize, "合并键超过 16 位上限");
        Self { keys }
    }

    /// 查找键的批内 ID（不存在返回 `None`，调用方按 `None` 处理冲突或丢弃）。
    pub fn id(&self, key: MergeKey) -> Option<MergeKeyId> {
        self.keys
            .binary_search(&key)
            .ok()
            .map(|i| MergeKeyId(i as u16))
    }

    /// 键数。
    #[inline]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// 是否空。
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
}

/// 64 位记录的物理两个字布局（CPU↔GPU 通用 POD）。
///
/// 不派生 `bytemuck::Pod`/`Zeroable`——`voxel` crate 保持**零渲染依赖**
/// （PLAN §3.1 surface_ir 不依赖 wgpu/rayon/serde/网络）。
/// `voxel_render` 侧如需 `bytemuck::Pod` 可用
/// `bytemuck::Pod::zeroed()` + `copy_from_slice` 包一层，或在该 crate 内
/// 定义薄包装 `GpuRecordWords { lo: u32, hi: u32 }` 并派生 derive——本类型
/// 只保证 `#[repr(C)]` + 字段顺序，使 `from_bytes`/`to_bytes` 字节一致。
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct RecordWords {
    /// 低 32 位。
    pub lo: u32,
    /// 高 32 位。
    pub hi: u32,
}

/// 逻辑表面记录（族相关层 + 矩形 + 合并键 ID）。
///
/// 编解码字段：见模块级位段表。`width`/`height` 必须满足 `1..=256`
///（条带 `height` 固定为 1）。半开区间约束：`start + width <= REGION_VOXELS`、
/// `row + height <= REGION_VOXELS`（半开区间，PLAN §5.2 末尾）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SurfaceRecord {
    /// 表面族。
    pub family: SurfaceFamily,
    /// 族相关有符号层（映射到 `layer_code` 由 [`SurfaceRecord::encode`]）。
    pub layer: i16,
    /// 平面内行坐标。
    pub row: u16,
    /// 矩形起点（平面内 `u` 轴）。
    pub start: u16,
    /// 矩形宽度（半开：`start + width <= REGION_VOXELS`）。
    pub width: u16,
    /// 矩形高度（半开：`row + height <= REGION_VOXELS`；条带固定 = 1）。
    pub height: u16,
    /// 批内合并键 ID。
    pub key: MergeKeyId,
}

/// 记录编解码错误。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RecordError {
    /// 宽或高为零。
    ZeroExtent,
    /// 宽或高超过 256。
    ExtentOverflow,
    /// 行列或起点超过 255。
    CoordinateOverflow,
    /// 半开区间越界（`start + width` 或 `row + height` 超出区域范围）。
    HalfOpenOverflow,
    /// 族编号非法。
    FamilyOutOfRange,
    /// 层越出族范围。
    LayerOutOfRange,
    /// 保留位被污染（必须为 0）。
    ReservedBitsNonZero,
}

/// 当前区域 profile 的体素轴长度（记录半开区间上界）。
///
/// 编码只做边界检查不重新换算——区域范围由调用方传入（PLAN §5.2 末尾：
/// `start + width <= REGION_VOXELS`）。当前固定为 [`crate::BLOCK_SIZE`] 的
/// 8 倍，即 256（[`crate::consts::DefaultRegionProfile`]）。
const REGION_VOXELS: u16 = (crate::BLOCK_SIZE * 8) as u16;

// 位段定义（按模块级位段表）。
const FAMILY_BITS: u32 = 4;
const LAYER_BITS: u32 = 10;
const ROW_BITS: u32 = 8;
const START_BITS: u32 = 8;
const WIDTH_BITS: u32 = 8;
const HEIGHT_BITS: u32 = 8;
const KEY_BITS: u32 = 16;
const RESERVED_BITS: u32 = 2;

const _: () = assert!(
    FAMILY_BITS + LAYER_BITS + ROW_BITS + START_BITS + WIDTH_BITS + HEIGHT_BITS + KEY_BITS + RESERVED_BITS
        == 64,
    "位段总和必须 == 64"
);

const FAMILY_MASK: u64 = (1 << FAMILY_BITS) - 1;
const LAYER_MASK: u64 = (1 << LAYER_BITS) - 1;
const ROW_MASK: u64 = (1 << ROW_BITS) - 1;
const START_MASK: u64 = (1 << START_BITS) - 1;
const WIDTH_MASK: u64 = (1 << WIDTH_BITS) - 1;
const HEIGHT_MASK: u64 = (1 << HEIGHT_BITS) - 1;
const KEY_MASK: u64 = (1 << KEY_BITS) - 1;
const RESERVED_MASK: u64 = (1 << RESERVED_BITS) - 1;

const FAMILY_SHIFT: u32 = 0;
const LAYER_SHIFT: u32 = FAMILY_SHIFT + FAMILY_BITS;
const ROW_SHIFT: u32 = LAYER_SHIFT + LAYER_BITS;
const START_SHIFT: u32 = ROW_SHIFT + ROW_BITS;
const WIDTH_SHIFT: u32 = START_SHIFT + START_BITS;
const HEIGHT_SHIFT: u32 = WIDTH_SHIFT + WIDTH_BITS;
const KEY_SHIFT: u32 = HEIGHT_SHIFT + HEIGHT_BITS;
const RESERVED_SHIFT: u32 = KEY_SHIFT + KEY_BITS;

/// 把有符号层映射为非负 `layer_code`（10 位，族相关偏置）。
///
/// 当前轴向面偏置 0（层已是 [0, 256] 非负）；斜面族 Phase 1 续期由模板
/// 几何决定精确偏置。返回 `Err` 表示层超出 `[0, LAYER_MASK]` 范围。
fn encode_layer(family: SurfaceFamily, layer: i16) -> Result<u64, RecordError> {
    let mapping = family.mapping();
    let biased = layer.checked_sub(mapping.layer_bias).ok_or(RecordError::LayerOutOfRange)?;
    if biased < 0 || biased > LAYER_MASK as i16 {
        return Err(RecordError::LayerOutOfRange);
    }
    Ok(biased as u64 & LAYER_MASK)
}

/// 把非负 `layer_code` 还原为族相关有符号层。
fn decode_layer(family: SurfaceFamily, layer_code: u64) -> Result<i16, RecordError> {
    if layer_code > LAYER_MASK {
        return Err(RecordError::LayerOutOfRange);
    }
    let mapping = family.mapping();
    let layer = (layer_code as i16).checked_add(mapping.layer_bias).ok_or(RecordError::LayerOutOfRange)?;
    Ok(layer)
}

impl SurfaceRecord {
    /// 编码为两个字（64 位）。
    ///
    /// 校验：宽高 1..=256、起止与行列半开 ≤ [`REGION_VOXELS`]、族合法、
    /// 层在族范围内。任一失败返回 [`RecordError`]，**不**静默截断。
    pub fn encode(self) -> Result<RecordWords, RecordError> {
        if self.width == 0 || self.height == 0 {
            return Err(RecordError::ZeroExtent);
        }
        if self.width > 256 || self.height > 256 {
            return Err(RecordError::ExtentOverflow);
        }
        if self.row > 255 || self.start > 255 {
            return Err(RecordError::CoordinateOverflow);
        }
        if (self.family as u8) as usize >= SURFACE_FAMILY_COUNT {
            return Err(RecordError::FamilyOutOfRange);
        }
        if !self.family.valid_layer(self.layer) {
            return Err(RecordError::LayerOutOfRange);
        }
        let start_end = self.start.checked_add(self.width).ok_or(RecordError::HalfOpenOverflow)?;
        if start_end > REGION_VOXELS {
            return Err(RecordError::HalfOpenOverflow);
        }
        let row_end = self.row.checked_add(self.height).ok_or(RecordError::HalfOpenOverflow)?;
        if row_end > REGION_VOXELS {
            return Err(RecordError::HalfOpenOverflow);
        }
        let layer_code = encode_layer(self.family, self.layer)?;
        let bits = ((self.family.as_u8() as u64 & FAMILY_MASK) << FAMILY_SHIFT)
            | (layer_code << LAYER_SHIFT)
            | ((self.row as u64 & ROW_MASK) << ROW_SHIFT)
            | ((self.start as u64 & START_MASK) << START_SHIFT)
            | (((self.width - 1) as u64 & WIDTH_MASK) << WIDTH_SHIFT)
            | (((self.height - 1) as u64 & HEIGHT_MASK) << HEIGHT_SHIFT)
            | ((self.key.0 as u64 & KEY_MASK) << KEY_SHIFT);
        Ok(RecordWords {
            lo: bits as u32,
            hi: (bits >> 32) as u32,
        })
    }

    /// 从两个字解码（64 位）。失败返回 [`RecordError`]。
    pub fn decode(words: RecordWords) -> Result<Self, RecordError> {
        let bits = (words.lo as u64) | ((words.hi as u64) << 32);
        // 保留位必须为 0。
        if (bits >> RESERVED_SHIFT) & RESERVED_MASK != 0 {
            return Err(RecordError::ReservedBitsNonZero);
        }
        let family_u8 = ((bits >> FAMILY_SHIFT) & FAMILY_MASK) as u8;
        let family = SurfaceFamily::from_u8(family_u8).ok_or(RecordError::FamilyOutOfRange)?;
        let layer_code = (bits >> LAYER_SHIFT) & LAYER_MASK;
        let layer = decode_layer(family, layer_code)?;
        let row = ((bits >> ROW_SHIFT) & ROW_MASK) as u16;
        let start = ((bits >> START_SHIFT) & START_MASK) as u16;
        let width = ((bits >> WIDTH_SHIFT) & WIDTH_MASK) as u16 + 1;
        let height = ((bits >> HEIGHT_SHIFT) & HEIGHT_MASK) as u16 + 1;
        let key_id = ((bits >> KEY_SHIFT) & KEY_MASK) as u16;
        let record = Self {
            family,
            layer,
            row,
            start,
            width,
            height,
            key: MergeKeyId(key_id),
        };
        // 复用 encode 的边界校验，保证 decode 不产出越界记录。
        // 层范围：decode_layer 已产出族相关有符号层，这里再校验避免位段越界。
        if !record.family.valid_layer(record.layer) {
            return Err(RecordError::LayerOutOfRange);
        }
        record.validate_bounds()?;
        Ok(record)
    }

    /// 内部边界校验（decode 路径复用 encode 的约束）。
    fn validate_bounds(&self) -> Result<(), RecordError> {
        if self.width == 0 || self.height == 0 {
            return Err(RecordError::ZeroExtent);
        }
        if self.width > 256 || self.height > 256 {
            return Err(RecordError::ExtentOverflow);
        }
        if self.row > 255 || self.start > 255 {
            return Err(RecordError::CoordinateOverflow);
        }
        let start_end = self
            .start
            .checked_add(self.width)
            .ok_or(RecordError::HalfOpenOverflow)?;
        if start_end > REGION_VOXELS {
            return Err(RecordError::HalfOpenOverflow);
        }
        let row_end = self
            .row
            .checked_add(self.height)
            .ok_or(RecordError::HalfOpenOverflow)?;
        if row_end > REGION_VOXELS {
            return Err(RecordError::HalfOpenOverflow);
        }
        Ok(())
    }
}

// RecordWords 的尺寸是 ABI，编译期锁定。
const _: () = assert!(std::mem::size_of::<RecordWords>() == 8);
const _: () = assert!(std::mem::align_of::<RecordWords>() == std::mem::align_of::<u32>());

impl RecordWords {
    /// 零记录（用于初始化或填充）。
    pub const ZERO: RecordWords = RecordWords { lo: 0, hi: 0 };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_key() -> MergeKey {
        MergeKey {
            material: 7,
            render_class: RenderClass::Opaque,
            family_variant: 0,
            uv_mode: 0,
            uv_flags: 0,
            geometry_flags: 0,
            sample_flags: 0,
        }
    }

    #[test]
    fn key_table_is_canonical_and_deterministic() {
        let keys = [
            MergeKey {
                material: 2,
                ..sample_key()
            },
            MergeKey {
                material: 1,
                ..sample_key()
            },
            MergeKey {
                material: 1,
                ..sample_key()
            },
        ];
        let table = KeyTable::canonicalize(keys);
        // 去重后 2 项，按 material asc 排序。
        assert_eq!(table.len(), 2);
        assert_eq!(table.keys[0].material, 1);
        assert_eq!(table.keys[1].material, 2);
        // 稳定：相同输入再建一次相同。
        let table2 = KeyTable::canonicalize(keys);
        assert_eq!(table.keys, table2.keys);
        // ID 分配：material=1 → ID 0，material=2 → ID 1。
        assert_eq!(table.id(table.keys[0]), Some(MergeKeyId(0)));
        assert_eq!(table.id(table.keys[1]), Some(MergeKeyId(1)));
        // 不在表内的键返回 None。
        assert_eq!(
            table.id(MergeKey {
                material: 99,
                ..sample_key()
            }),
            None
        );
    }

    #[test]
    fn record_words_size_is_eight_bytes() {
        assert_eq!(std::mem::size_of::<RecordWords>(), 8);
        assert_eq!(std::mem::size_of::<[RecordWords; 4]>(), 32);
    }

    #[test]
    fn surface_record_roundtrip_all_boundaries() {
        let cases = [
            // 起点边界 + 宽高边界。
            SurfaceRecord {
                family: SurfaceFamily::NegX,
                layer: 0,
                row: 0,
                start: 0,
                width: 1,
                height: 1,
                key: MergeKeyId(0),
            },
            // 行列边界。
            SurfaceRecord {
                family: SurfaceFamily::NegX,
                layer: 0,
                row: 255,
                start: 255,
                width: 1,
                height: 1,
                key: MergeKeyId(0),
            },
            // 长 256（start=0、width=256，恰好触及区域范围）。
            SurfaceRecord {
                family: SurfaceFamily::NegX,
                layer: 0,
                row: 0,
                start: 0,
                width: 256,
                height: 1,
                key: MergeKeyId(0),
            },
            // 高 256。
            SurfaceRecord {
                family: SurfaceFamily::NegX,
                layer: 0,
                row: 0,
                start: 0,
                width: 1,
                height: 1,
                key: MergeKeyId(0),
            }
            .with_height(256),
            // 正向面层 256 (体素层 255)。
            SurfaceRecord {
                family: SurfaceFamily::PosZ,
                layer: 256,
                row: 0,
                start: 0,
                width: 1,
                height: 1,
                key: MergeKeyId(0),
            },
            // 全字段非零。
            SurfaceRecord {
                family: SurfaceFamily::PosZ,
                layer: 5,
                row: 30,
                start: 25,
                width: 100,
                height: 1,
                key: MergeKeyId(12345),
            },
        ];
        for r in cases {
            let words = r.encode().expect("encode 失败");
            let back = SurfaceRecord::decode(words).expect("decode 失败");
            assert_eq!(back, r, "roundtrip 失败：{r:?}");
        }
    }

    #[test]
    fn record_rejects_zero_extent() {
        // 宽=0。
        let r = SurfaceRecord {
            family: SurfaceFamily::NegX,
            layer: 0,
            row: 0,
            start: 0,
            width: 0,
            height: 1,
            key: MergeKeyId(0),
        };
        assert_eq!(r.encode().unwrap_err(), RecordError::ZeroExtent);
        // 高=0。
        let r = SurfaceRecord {
            family: SurfaceFamily::NegX,
            layer: 0,
            row: 0,
            start: 0,
            width: 1,
            height: 0,
            key: MergeKeyId(0),
        };
        assert_eq!(r.encode().unwrap_err(), RecordError::ZeroExtent);
    }

    #[test]
    fn record_rejects_extent_overflow() {
        // 宽=257。
        let r = SurfaceRecord {
            family: SurfaceFamily::NegX,
            layer: 0,
            row: 0,
            start: 0,
            width: 257,
            height: 1,
            key: MergeKeyId(0),
        };
        assert_eq!(r.encode().unwrap_err(), RecordError::ExtentOverflow);
    }

    #[test]
    fn record_rejects_half_open_overflow() {
        // start=255、width=2 → start+width=257 > REGION_VOXELS=256。
        let r = SurfaceRecord {
            family: SurfaceFamily::NegX,
            layer: 0,
            row: 0,
            start: 255,
            width: 2,
            height: 1,
            key: MergeKeyId(0),
        };
        assert_eq!(r.encode().unwrap_err(), RecordError::HalfOpenOverflow);
        // 高侧同样。
        let r = SurfaceRecord {
            family: SurfaceFamily::NegX,
            layer: 0,
            row: 255,
            start: 0,
            width: 1,
            height: 2,
            key: MergeKeyId(0),
        };
        assert_eq!(r.encode().unwrap_err(), RecordError::HalfOpenOverflow);
    }

    #[test]
    fn record_rejects_layer_out_of_range() {
        // 负层。
        let r = SurfaceRecord {
            family: SurfaceFamily::NegX,
            layer: -1,
            row: 0,
            start: 0,
            width: 1,
            height: 1,
            key: MergeKeyId(0),
        };
        assert_eq!(r.encode().unwrap_err(), RecordError::LayerOutOfRange);
        // 正向面层超出 BLOCK_SIZE。
        let r = SurfaceRecord {
            family: SurfaceFamily::PosZ,
            layer: 257,
            row: 0,
            start: 0,
            width: 1,
            height: 1,
            key: MergeKeyId(0),
        };
        assert_eq!(r.encode().unwrap_err(), RecordError::LayerOutOfRange);
    }

    #[test]
    fn record_rejects_reserved_bits_nonzero() {
        // 手工构造保留位非零（高位）。
        let words = RecordWords {
            lo: 0,
            hi: 1u32 << (RESERVED_SHIFT - 32),
        };
        assert_eq!(
            SurfaceRecord::decode(words).unwrap_err(),
            RecordError::ReservedBitsNonZero
        );
    }

    #[test]
    fn surface_family_layer_bias_roundtrip() {
        // 每个族在其合法层闭区间内逐层 roundtrip：层码经过偏置后必须还原。
        for f in 0..SURFACE_FAMILY_COUNT as u8 {
            let family = SurfaceFamily::from_u8(f).unwrap();
            let m = family.mapping();
            for layer in m.layer_min..=m.layer_max {
                let code = encode_layer(family, layer).expect("合法层编码失败");
                assert!(code <= LAYER_MASK, "{family:?} 层码超 10 位");
                let back = decode_layer(family, code).expect("层码解码失败");
                assert_eq!(back, layer, "{family:?} 层 {layer} roundtrip 失败");
            }
        }
    }

    #[test]
    fn negative_slope_layer_is_not_unsigned_region_coord() {
        // 层是族相关的有符号量：负层必须被拒绝，不得被当作无符号区域坐标
        // 截断（PLAN 14.1 测试；斜面层偏置当前为 0，未来加偏置后该机制不变）。
        for f in 0..SURFACE_FAMILY_COUNT as u8 {
            let family = SurfaceFamily::from_u8(f).unwrap();
            assert!(
                encode_layer(family, -1).is_err(),
                "{family:?} 负层应拒绝"
            );
        }
        // 记录编码同样拒绝负层与超上界层。
        let neg = SurfaceRecord {
            family: SurfaceFamily::SlopeUpXPos,
            layer: -1,
            row: 0,
            start: 0,
            width: 1,
            height: 1,
            key: MergeKeyId(0),
        };
        assert_eq!(neg.encode().unwrap_err(), RecordError::LayerOutOfRange);
        let over = SurfaceRecord {
            family: SurfaceFamily::SlopeUpXPos,
            layer: 257,
            row: 0,
            start: 0,
            width: 1,
            height: 1,
            key: MergeKeyId(0),
        };
        assert_eq!(over.encode().unwrap_err(), RecordError::LayerOutOfRange);
    }

    // 测试专用辅助。
    impl SurfaceRecord {
        fn with_height(mut self, height: u16) -> Self {
            self.height = height;
            self
        }
    }
}
