//! 64 位表面记录编解码与合并键。
//!
//! 条带与矩形共享一份 64 位记录布局（PLAN §5.2）：见 [`SurfaceRecord`]。
//!
//! | 位段 | 宽度 | 含义 |
//! |---|---:|---:|
//! | `family[3:0]` | 4 | 族编号低四位 |
//! | `layer_code` | 10 | 族相关偏置后的层常数 |
//! | `row` | 8 | 平面内行坐标 |
//! | `start` | 8 | 平面内起点 |
//! | `width_minus_one` | 8 | 宽度减一，支持 1..256 |
//! | `height_minus_one` | 8 | 高度减一；条带固定为 0 |
//! | `key_id` | 16 | 当前批次的合并键 ID |
//! | `family[4]` | 1 | 族编号最高位（bit 62） |
//! | 保留 | 1 | 必须为 0 |
//!
//! 物理布局属于 ABI，必须通过 round-trip 测试与编译期尺寸断言锁定。
//!
//! ## 合并键
//!
//! [`MergeKey`] 决定两条面能否并入同一矩形（材质 + 渲染类 + 纹理/采样/
//! 几何标志）。批次内先收集、再按字段字典序排序去重、再分配
//! [`MergeKeyId`]——见 [`KeyTable::canonicalize`]。**禁止**用 `HashMap`
//! 迭代顺序直接设 ID（PLAN §5.1 不可妥协点）。

use crate::consts::MergeProfile;
use crate::surface_ir::family::{
    PlaneMapping, SURFACE_FAMILY_COUNT, SurfaceFamily, SurfaceFamilyInfo,
};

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

/// 64 位记录的物理两个字布局（CPU↔GPU 共享 POD）。
///
/// 直接派生 `bytemuck::Pod`/`Zeroable`：`RecordWords` 是 CPU↔GPU 共享的
/// POD，上传/读回直接用 `bytemuck::cast_slice`/`bytes_of`，无需渲染侧
/// 薄包装或转换拷贝。bytemuck 是零成本序列化依赖（非渲染依赖，与
/// wgpu/rayon 不同类），voxel 保持**零渲染依赖**纪律不变（PLAN §3.1
/// surface_ir 不依赖 wgpu/rayon/serde/网络）。
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RecordWords {
    /// 低 32 位。
    pub lo: u32,
    /// 高 32 位。
    pub hi: u32,
}

/// 逻辑表面记录（族相关层 + 矩形 + 合并键 ID）。
///
/// 编解码字段：见模块级位段表。`width`/`height` 必须满足
/// `1..=profile.voxels_axis()`（条带 `height` 固定为 1）。半开区间约束：
/// `start + width <= profile.voxels_axis()`、
/// `row + height <= profile.voxels_axis()`（半开区间，PLAN §5.2 末尾，
/// `profile` 为编解码时传入的 [`MergeProfile`]）。值在 64 位位段域（256³）
/// 内但超出 profile 区域域时返回 [`RecordError::ProfileMismatch`]。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SurfaceRecord {
    /// 表面族。
    pub family: SurfaceFamily,
    /// 族相关有符号层（映射到 `layer_code` 由 [`SurfaceRecord::encode`]）。
    pub layer: i16,
    /// 平面内行坐标。
    pub row: u16,
    /// 矩形起点（平面内 `v` 轴）。
    pub start: u16,
    /// 矩形宽度（半开：`start + width <= profile.voxels_axis()`）。
    pub width: u16,
    /// 矩形高度（半开：`row + height <= profile.voxels_axis()`；条带固定 = 1）。
    pub height: u16,
    /// 批内合并键 ID。
    pub key: MergeKeyId,
}

/// 记录编解码错误。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RecordError {
    /// 宽或高为零。
    ZeroExtent,
    /// 宽或高超过 256（超出 64 位位段域）。
    ExtentOverflow,
    /// 行列或起点超过 255（超出 64 位位段域）。
    CoordinateOverflow,
    /// 半开区间越界（`start + width` 或 `row + height` 超出 64 位位段域 256）。
    HalfOpenOverflow,
    /// 族编号非法。
    FamilyOutOfRange,
    /// 层越出族在最大域（256³）下的范围。
    LayerOutOfRange,
    /// 保留位被污染（必须为 0）。
    ReservedBitsNonZero,
    /// 坐标/层在 64 位位段域（256³）内，但超出所给 profile 的区域域——
    /// 记录是为更大 profile（或不同 profile）生成的。区别于
    /// [`RecordError::CoordinateOverflow`]/[`RecordError::ExtentOverflow`]/[
    /// `RecordError::LayerOutOfRange`]：后者表示值连位段域都装不下。
    ProfileMismatch,
}

/// 位段 ABI 上界：`width`/`height` 各 8 位（存 `n-1`），最大 256。
///
/// 这是 64 位记录位段的硬上限，与 profile 无关；任何 [`MergeProfile`] 的
/// 区域域 ≤ 256（编译期断言见 [`crate::consts`]）。
const MAX_EXTENT: u16 = 1 << WIDTH_BITS;
/// 位段 ABI 上界：`row`/`start` 各 8 位，最大坐标 255。
const MAX_COORD: u16 = (1 << ROW_BITS) - 1;

// 位段定义（按模块级位段表）。
const FAMILY_LOW_BITS: u32 = 4;
const FAMILY_HIGH_BITS: u32 = 1;
const LAYER_BITS: u32 = 10;
const ROW_BITS: u32 = 8;
const START_BITS: u32 = 8;
const WIDTH_BITS: u32 = 8;
const HEIGHT_BITS: u32 = 8;
const KEY_BITS: u32 = 16;
const RESERVED_BITS: u32 = 1;

const _: () = assert!(
    FAMILY_LOW_BITS
        + FAMILY_HIGH_BITS
        + LAYER_BITS
        + ROW_BITS
        + START_BITS
        + WIDTH_BITS
        + HEIGHT_BITS
        + KEY_BITS
        + RESERVED_BITS
        == 64,
    "位段总和必须 == 64"
);

const _: () = assert!(SURFACE_FAMILY_COUNT <= 1 << (FAMILY_LOW_BITS + FAMILY_HIGH_BITS));
const FAMILY_LOW_MASK: u64 = (1 << FAMILY_LOW_BITS) - 1;
const FAMILY_HIGH_MASK: u64 = (1 << FAMILY_HIGH_BITS) - 1;
const LAYER_MASK: u64 = (1 << LAYER_BITS) - 1;
const ROW_MASK: u64 = (1 << ROW_BITS) - 1;
const START_MASK: u64 = (1 << START_BITS) - 1;
const WIDTH_MASK: u64 = (1 << WIDTH_BITS) - 1;
const HEIGHT_MASK: u64 = (1 << HEIGHT_BITS) - 1;
const KEY_MASK: u64 = (1 << KEY_BITS) - 1;
const RESERVED_MASK: u64 = (1 << RESERVED_BITS) - 1;

const FAMILY_SHIFT: u32 = 0;
const LAYER_SHIFT: u32 = FAMILY_SHIFT + FAMILY_LOW_BITS;
const ROW_SHIFT: u32 = LAYER_SHIFT + LAYER_BITS;
const START_SHIFT: u32 = ROW_SHIFT + ROW_BITS;
const WIDTH_SHIFT: u32 = START_SHIFT + START_BITS;
const HEIGHT_SHIFT: u32 = WIDTH_SHIFT + WIDTH_BITS;
const KEY_SHIFT: u32 = HEIGHT_SHIFT + HEIGHT_BITS;
const FAMILY_HIGH_SHIFT: u32 = KEY_SHIFT + KEY_BITS;
const RESERVED_SHIFT: u32 = FAMILY_HIGH_SHIFT + FAMILY_HIGH_BITS;

/// 层域检查：层在给定 profile 区域域下是否合法（区分位段域溢出与 profile
/// 域收窄）。
///
/// 层超出族的 `[layer_min, layer_max]`（位段域，最大 256 域）→
/// [`RecordError::LayerOutOfRange`]；在位段域内但超出 `voxels_axis` 收窄域
/// → [`RecordError::ProfileMismatch`]（记录属于更大 profile）。
fn check_layer_domain(
    mapping: PlaneMapping,
    layer: i16,
    voxels_axis: i16,
) -> Result<(), RecordError> {
    if layer < mapping.layer_min || layer > mapping.layer_max {
        return Err(RecordError::LayerOutOfRange);
    }
    if !mapping.valid_layer_in(layer, voxels_axis) {
        return Err(RecordError::ProfileMismatch);
    }
    Ok(())
}

/// 把有符号层映射为非负 `layer_code`（10 位，族相关偏置）。
///
/// 层偏置由族决定，不随 profile 变化。
fn encode_layer(
    family: SurfaceFamily,
    layer: i16,
    profile: MergeProfile,
) -> Result<u64, RecordError> {
    let mapping = family.mapping();
    check_layer_domain(mapping, layer, profile.voxels_axis() as i16)?;
    let biased = layer
        .checked_sub(mapping.layer_bias)
        .ok_or(RecordError::LayerOutOfRange)?;
    if biased < 0 || biased > LAYER_MASK as i16 {
        return Err(RecordError::LayerOutOfRange);
    }
    Ok(biased as u64 & LAYER_MASK)
}

/// 把非负 `layer_code` 还原为族相关有符号层，并按 `profile` 校验层域。
fn decode_layer(
    family: SurfaceFamily,
    layer_code: u64,
    profile: MergeProfile,
) -> Result<i16, RecordError> {
    if layer_code > LAYER_MASK {
        return Err(RecordError::LayerOutOfRange);
    }
    let mapping = family.mapping();
    let layer = (layer_code as i16)
        .checked_add(mapping.layer_bias)
        .ok_or(RecordError::LayerOutOfRange)?;
    check_layer_domain(mapping, layer, profile.voxels_axis() as i16)?;
    Ok(layer)
}

impl SurfaceRecord {
    /// 编码为两个字（64 位）。
    ///
    /// 校验（顺序即错误优先级）：宽高零 → 宽高/坐标/半开区间超出 64 位位段
    /// 域（256³）→ 层在族与该 profile 的合法域内。值在 256 域内但
    /// 超出 `profile` 区域域时返回 [`RecordError::ProfileMismatch`]。任一失败
    /// 返回 [`RecordError`]，**不**静默截断。
    pub fn encode(self, profile: MergeProfile) -> Result<RecordWords, RecordError> {
        self.validate_bounds(profile)?;
        let layer_code = encode_layer(self.family, self.layer, profile)?;
        let family = u64::from(self.family.as_u8());
        let bits = ((family & FAMILY_LOW_MASK) << FAMILY_SHIFT)
            | ((family >> FAMILY_LOW_BITS) << FAMILY_HIGH_SHIFT)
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
    ///
    /// 位段值按 `profile` 的区域域校验：层/坐标在 256 位段域内但超出
    /// profile 域时返回 [`RecordError::ProfileMismatch`]。
    pub fn decode(words: RecordWords, profile: MergeProfile) -> Result<Self, RecordError> {
        let bits = (words.lo as u64) | ((words.hi as u64) << 32);
        // 保留位必须为 0。
        if (bits >> RESERVED_SHIFT) & RESERVED_MASK != 0 {
            return Err(RecordError::ReservedBitsNonZero);
        }
        let family_low = (bits >> FAMILY_SHIFT) & FAMILY_LOW_MASK;
        let family_high = (bits >> FAMILY_HIGH_SHIFT) & FAMILY_HIGH_MASK;
        let family_u8 = (family_low | (family_high << FAMILY_LOW_BITS)) as u8;
        let family = SurfaceFamily::from_u8(family_u8).ok_or(RecordError::FamilyOutOfRange)?;
        let layer_code = (bits >> LAYER_SHIFT) & LAYER_MASK;
        // decode_layer 已还原族相关有符号层并按 profile 校验层域。
        let layer = decode_layer(family, layer_code, profile)?;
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
        record.validate_bounds(profile)?;
        Ok(record)
    }

    /// 内部边界校验（encode 与 decode 共用）。
    ///
    /// 先按 64 位位段域（256³）判溢出（[`RecordError::ExtentOverflow`]/[
    /// `RecordError::CoordinateOverflow`]/[`RecordError::HalfOpenOverflow`]），
    /// 再按 `profile` 区域域判收窄——值在位段域内但超出 profile 域时返回
    /// [`RecordError::ProfileMismatch`]（记录属于更大 profile）。
    fn validate_bounds(&self, profile: MergeProfile) -> Result<(), RecordError> {
        let axis = profile.voxels_axis();
        if self.width == 0 || self.height == 0 {
            return Err(RecordError::ZeroExtent);
        }
        if self.width > MAX_EXTENT || self.height > MAX_EXTENT {
            return Err(RecordError::ExtentOverflow);
        }
        if self.row > MAX_COORD || self.start > MAX_COORD {
            return Err(RecordError::CoordinateOverflow);
        }
        let start_end = self
            .start
            .checked_add(self.width)
            .ok_or(RecordError::HalfOpenOverflow)?;
        let row_end = self
            .row
            .checked_add(self.height)
            .ok_or(RecordError::HalfOpenOverflow)?;
        if start_end > MAX_EXTENT || row_end > MAX_EXTENT {
            return Err(RecordError::HalfOpenOverflow);
        }
        // 以下：位段域（256³）内合法，但超出该 profile 的区域域。
        if self.width > axis || self.height > axis {
            return Err(RecordError::ProfileMismatch);
        }
        if self.row >= axis || self.start >= axis {
            return Err(RecordError::ProfileMismatch);
        }
        if start_end > axis || row_end > axis {
            return Err(RecordError::ProfileMismatch);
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
    use bytemuck::Zeroable;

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

    /// `bytemuck::Pod` 字节级往返：`bytes_of` → `from_bytes` 无损，且
    /// 字节序假设（小端）与 `Zeroable::zeroed()` 一并锁定。
    #[test]
    fn record_words_bytemuck_bytes_roundtrip() {
        let words = RecordWords {
            lo: 0xDEAD_BEEF,
            hi: 0x0123_4567,
        };
        let bytes = bytemuck::bytes_of(&words);
        assert_eq!(bytes, [0xEF, 0xBE, 0xAD, 0xDE, 0x67, 0x45, 0x23, 0x01]);
        let back: RecordWords = *bytemuck::from_bytes(bytes);
        assert_eq!(back, words);
        assert_eq!(RecordWords::zeroed(), RecordWords { lo: 0, hi: 0 });
    }

    /// Profile256（默认路径）的 256 边界 roundtrip：起点/行列/宽高/层边界。
    #[test]
    fn surface_record_roundtrip_profile8_boundaries() {
        let profile = MergeProfile::Profile256;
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
            let words = r.encode(profile).expect("encode 失败");
            let back = SurfaceRecord::decode(words, profile).expect("decode 失败");
            assert_eq!(back, r, "roundtrip 失败：{r:?}");
        }
    }

    /// 4 个 profile 参数化 roundtrip：族 × 层 × 行 × 起点 × 宽高边界，profile
    /// 域内 encode→decode 恒等（半开区间约束由坐标组合保证不越界）。
    #[test]
    fn surface_record_roundtrip_all_boundaries() {
        let profiles = [
            MergeProfile::Profile32,
            MergeProfile::Profile64,
            MergeProfile::Profile128,
            MergeProfile::Profile256,
        ];
        for profile in profiles {
            let axis = profile.voxels_axis();
            for family_u8 in 0..SURFACE_FAMILY_COUNT as u8 {
                let family = SurfaceFamily::from_u8(family_u8).unwrap();
                let m = family.mapping();
                let min = m.layer_min_in(axis as i16);
                let max = m.layer_max_in(axis as i16);
                let layers = [min, max - 1, max];
                // (坐标, 延伸) 组合须满足半开不越界：
                // (0, 1)、(0, axis)、(axis-1, 1)。
                let extents = [(0u16, 1u16), (0, axis), (axis - 1, 1)];
                for &layer in &layers {
                    for &(row, height) in &extents {
                        for &(start, width) in &extents {
                            let r = SurfaceRecord {
                                family,
                                layer,
                                row,
                                start,
                                width,
                                height,
                                key: MergeKeyId(7),
                            };
                            let words = r.encode(profile).expect("域内记录编码失败");
                            let back =
                                SurfaceRecord::decode(words, profile).expect("域内记录解码失败");
                            assert_eq!(back, r, "{profile:?} {family:?} roundtrip 失败：{r:?}");
                        }
                    }
                }
            }
        }
    }

    /// Profile 收窄：值在 64 位位段域（256³）内但超出 profile 区域域 →
    /// [`RecordError::ProfileMismatch`]；Profile256 下同值合法；位段域溢出仍
    /// 走旧错误。
    #[test]
    fn record_rejects_out_of_profile_domain() {
        let p = MergeProfile::Profile32;
        // 行越 profile 域（100 ≤ 255 但 ≥ 32）。
        let r = SurfaceRecord {
            family: SurfaceFamily::NegX,
            layer: 0,
            row: 100,
            start: 0,
            width: 1,
            height: 1,
            key: MergeKeyId(0),
        };
        assert_eq!(r.encode(p).unwrap_err(), RecordError::ProfileMismatch);
        // 宽度越 profile 域（100 ≤ 256 但 > 32）。
        let r = SurfaceRecord {
            family: SurfaceFamily::NegX,
            layer: 0,
            row: 0,
            start: 0,
            width: 100,
            height: 1,
            key: MergeKeyId(0),
        };
        assert_eq!(r.encode(p).unwrap_err(), RecordError::ProfileMismatch);
        // 半开越 profile 域：start=31、width=2 → start+width=33 > 32。
        let r = SurfaceRecord {
            family: SurfaceFamily::NegX,
            layer: 0,
            row: 0,
            start: 31,
            width: 2,
            height: 1,
            key: MergeKeyId(0),
        };
        assert_eq!(r.encode(p).unwrap_err(), RecordError::ProfileMismatch);
        // 层越 profile 域（100 在 [0,256] 内但 > 32）。
        let r = SurfaceRecord {
            family: SurfaceFamily::PosZ,
            layer: 100,
            row: 0,
            start: 0,
            width: 1,
            height: 1,
            key: MergeKeyId(0),
        };
        assert_eq!(r.encode(p).unwrap_err(), RecordError::ProfileMismatch);
        // Profile256 下这些值都在域内（可编码）。
        for r in [
            SurfaceRecord {
                family: SurfaceFamily::NegX,
                layer: 0,
                row: 100,
                start: 0,
                width: 1,
                height: 1,
                key: MergeKeyId(0),
            },
            SurfaceRecord {
                family: SurfaceFamily::NegX,
                layer: 0,
                row: 0,
                start: 0,
                width: 100,
                height: 1,
                key: MergeKeyId(0),
            },
            SurfaceRecord {
                family: SurfaceFamily::PosZ,
                layer: 100,
                row: 0,
                start: 0,
                width: 1,
                height: 1,
                key: MergeKeyId(0),
            },
        ] {
            r.encode(MergeProfile::Profile256)
                .expect("Profile256 下应合法");
        }
        // 位段域溢出仍走旧错误：row=300 → CoordinateOverflow；width=300 →
        // ExtentOverflow。
        let r = SurfaceRecord {
            family: SurfaceFamily::NegX,
            layer: 0,
            row: 300,
            start: 0,
            width: 1,
            height: 1,
            key: MergeKeyId(0),
        };
        assert_eq!(r.encode(p).unwrap_err(), RecordError::CoordinateOverflow);
        let r = SurfaceRecord {
            family: SurfaceFamily::NegX,
            layer: 0,
            row: 0,
            start: 0,
            width: 300,
            height: 1,
            key: MergeKeyId(0),
        };
        assert_eq!(r.encode(p).unwrap_err(), RecordError::ExtentOverflow);
    }

    /// decode 同样按 profile 收窄：用 Profile256 编码的记录在 Profile32 下
    /// 解码 → [`RecordError::ProfileMismatch`]（坐标或层越域）。
    #[test]
    fn decode_rejects_out_of_profile_domain() {
        // 坐标越 profile 域。
        let words = SurfaceRecord {
            family: SurfaceFamily::NegX,
            layer: 0,
            row: 100,
            start: 0,
            width: 1,
            height: 1,
            key: MergeKeyId(0),
        }
        .encode(MergeProfile::Profile256)
        .expect("Profile256 编码应成功");
        assert_eq!(
            SurfaceRecord::decode(words, MergeProfile::Profile32).unwrap_err(),
            RecordError::ProfileMismatch
        );
        // 层越 profile 域。
        let words = SurfaceRecord {
            family: SurfaceFamily::PosZ,
            layer: 100,
            row: 0,
            start: 0,
            width: 1,
            height: 1,
            key: MergeKeyId(0),
        }
        .encode(MergeProfile::Profile256)
        .expect("Profile256 编码应成功");
        assert_eq!(
            SurfaceRecord::decode(words, MergeProfile::Profile32).unwrap_err(),
            RecordError::ProfileMismatch
        );
        // 同 profile 解码成功。
        let words = SurfaceRecord {
            family: SurfaceFamily::NegX,
            layer: 0,
            row: 100,
            start: 0,
            width: 1,
            height: 1,
            key: MergeKeyId(0),
        }
        .encode(MergeProfile::Profile256)
        .expect("Profile256 编码应成功");
        let back =
            SurfaceRecord::decode(words, MergeProfile::Profile256).expect("Profile256 解码应成功");
        assert_eq!(back.row, 100);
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
        assert_eq!(
            r.encode(MergeProfile::Profile256).unwrap_err(),
            RecordError::ZeroExtent
        );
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
        assert_eq!(
            r.encode(MergeProfile::Profile256).unwrap_err(),
            RecordError::ZeroExtent
        );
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
        assert_eq!(
            r.encode(MergeProfile::Profile256).unwrap_err(),
            RecordError::ExtentOverflow
        );
    }

    #[test]
    fn record_rejects_half_open_overflow() {
        // start=255、width=2 → start+width=257 > 位段域 256。
        let r = SurfaceRecord {
            family: SurfaceFamily::NegX,
            layer: 0,
            row: 0,
            start: 255,
            width: 2,
            height: 1,
            key: MergeKeyId(0),
        };
        assert_eq!(
            r.encode(MergeProfile::Profile256).unwrap_err(),
            RecordError::HalfOpenOverflow
        );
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
        assert_eq!(
            r.encode(MergeProfile::Profile256).unwrap_err(),
            RecordError::HalfOpenOverflow
        );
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
        assert_eq!(
            r.encode(MergeProfile::Profile256).unwrap_err(),
            RecordError::LayerOutOfRange
        );
        // 正向面层超出 256 域。
        let r = SurfaceRecord {
            family: SurfaceFamily::PosZ,
            layer: 257,
            row: 0,
            start: 0,
            width: 1,
            height: 1,
            key: MergeKeyId(0),
        };
        assert_eq!(
            r.encode(MergeProfile::Profile256).unwrap_err(),
            RecordError::LayerOutOfRange
        );
    }

    #[test]
    fn record_rejects_reserved_bits_nonzero() {
        // 手工构造保留位非零（高位）。
        let words = RecordWords {
            lo: 0,
            hi: 0x8000_0000,
        };
        assert_eq!(
            SurfaceRecord::decode(words, MergeProfile::Profile256).unwrap_err(),
            RecordError::ReservedBitsNonZero
        );
    }

    #[test]
    fn family_fifth_bit_uses_former_reserved_bit_without_shifting_fields() {
        let profile = MergeProfile::Profile256;
        let template = SurfaceRecord {
            family: SurfaceFamily::NegX,
            layer: 0,
            row: 1,
            start: 2,
            width: 2,
            height: 3,
            key: MergeKeyId(0x5a5a),
        };
        let other_fields = (1u64 << 14) | (2 << 22) | (1 << 30) | (2 << 38) | (0x5a5a << 46);
        for (family, family_bits) in [
            (SurfaceFamily::NegX, 0),
            (SurfaceFamily::SlopeXYPosNeg, 1 << 62),
        ] {
            let r = SurfaceRecord {
                family,
                layer: family.mapping().layer_bias,
                ..template
            };
            let bits = other_fields | family_bits;
            let words = RecordWords {
                lo: bits as u32,
                hi: (bits >> 32) as u32,
            };
            assert_eq!(r.encode(profile), Ok(words));
            assert_eq!(SurfaceRecord::decode(words, profile), Ok(r));
        }

        for low in 2..16 {
            let words = RecordWords {
                lo: low,
                hi: 0x4000_0000,
            };
            assert_eq!(
                SurfaceRecord::decode(words, profile),
                Err(RecordError::FamilyOutOfRange)
            );
        }
    }

    #[test]
    fn surface_family_layer_bias_roundtrip() {
        // 每个族在其合法层闭区间内逐层 roundtrip：层码经过偏置后必须还原
        //（按最大域 Profile256 判定）。
        let profile = MergeProfile::Profile256;
        for f in 0..SURFACE_FAMILY_COUNT as u8 {
            let family = SurfaceFamily::from_u8(f).unwrap();
            let m = family.mapping();
            for layer in m.layer_min..=m.layer_max {
                let code = encode_layer(family, layer, profile).expect("合法层编码失败");
                assert!(code <= LAYER_MASK, "{family:?} 层码超 10 位");
                let back = decode_layer(family, code, profile).expect("层码解码失败");
                assert_eq!(back, layer, "{family:?} 层 {layer} roundtrip 失败");
            }
        }
    }

    #[test]
    fn negative_slope_layer_is_not_unsigned_region_coord() {
        let small = MergeProfile::Profile32;
        let large = MergeProfile::Profile256;
        let sample = SurfaceRecord {
            family: SurfaceFamily::SlopeXYNegNeg,
            layer: -63,
            row: 0,
            start: 0,
            width: 1,
            height: 1,
            key: MergeKeyId(0),
        };
        assert_eq!(sample.encode(small), sample.encode(large));
        assert_eq!(
            SurfaceRecord::decode(sample.encode(small).unwrap(), small),
            Ok(sample)
        );
        for family in SurfaceFamily::ALL {
            let m = family.mapping();
            for layer in [m.layer_min - 1, m.layer_max + 1] {
                let record = SurfaceRecord {
                    family,
                    layer,
                    ..sample
                };
                assert_eq!(record.encode(large), Err(RecordError::LayerOutOfRange));
            }
            for layer in [m.layer_min_in(32) - 1, m.layer_max_in(32) + 1] {
                if family.valid_layer(layer) {
                    let record = SurfaceRecord {
                        family,
                        layer,
                        ..sample
                    };
                    let words = record.encode(large).unwrap();
                    assert_eq!(record.encode(small), Err(RecordError::ProfileMismatch));
                    assert_eq!(
                        SurfaceRecord::decode(words, small),
                        Err(RecordError::ProfileMismatch)
                    );
                }
            }
        }
    }

    // 测试专用辅助。
    impl SurfaceRecord {
        fn with_height(mut self, height: u16) -> Self {
            self.height = height;
            self
        }
    }
}
