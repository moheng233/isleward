//! 区块尺寸与位布局常量。
//!
//! 尺寸组合的三个"恰好"是整个布局的性能支点：
//!
//! | 层级 | 尺寸 | 恰好等于 |
//! |---|---|---|
//! | 行 | 32 × 2 B = 64 B | 一条缓存线 = 一个 512 位 SIMD 寄存器 |
//! | 平面 | 32 行 = 2 KB | L1 可舒适容纳两三个相邻平面 |
//! | 块 | 32 平面 = 64 KiB | L2 舒适容纳 |
//!
//! 因为块基址保证 64 字节对齐（见 [`crate::block::dense::BodyStorage`]）、每行恰好
//! 64 字节，**每一行自动落在缓存线边界上**——任何沿行方向的 SIMD 加载都是
//! 对齐的、单缓存线的、无撕裂的。这个性质由分配纪律一次性锁死，不靠运行时检查。

use crate::model::{Aabb, I3, StorageKind};

/// 存储区块每轴体素数（区块边长）。
///
/// 所有跨 crate 的区块坐标换算都应使用该常量，而不是散落的 `32`。
pub const BLOCK_SIZE: usize = 32;
/// 每轴区块尺寸的二进制移位量。
pub const BLOCK_SHIFT: u32 = BLOCK_SIZE.trailing_zeros();
/// 存储层每轴固定的 RegionKey 区块数。
///
/// 这是 `voxel::RegionKey` 的存储组织契约，不随渲染 profile 改变。
pub const STORAGE_REGION_BLOCKS_AXIS: usize = 8;
/// 存储层区块坐标到 RegionKey 坐标的算术右移量。
pub const STORAGE_REGION_SHIFT: u32 = STORAGE_REGION_BLOCKS_AXIS.trailing_zeros();
/// 每轴体素数的兼容别名。
///
/// 新代码应使用 [`BLOCK_SIZE`]；此别名保留给现有存储层，待其内部完成迁移后删除。
pub const SIZE: usize = BLOCK_SIZE;

/// 编译期固定的渲染区域 profile。
///
/// 区域不是存储层的动态配置：它定义条带和矩形 IR 的最大局部坐标范围。
/// `voxel` 只提供 profile 契约，不依赖任何渲染或 GPU 类型。
///
/// 四个固定 profile 对应四种区域尺寸（32³/64³/128³/256³，PLAN §4.1）：
///
/// | profile | 每轴区块 | 每轴体素 | REGION_SHIFT |
/// |---|---|---|---|
/// | [`Profile1`] | 1 | 32 | 0 |
/// | [`Profile2`] | 2 | 64 | 1 |
/// | [`Profile4`] | 4 | 128 | 2 |
/// | [`Profile8`] | 8 | 256 | 3 |
///
/// 仅 [`Profile8`]（默认）与存储层 [`RegionKey`](crate::model::RegionKey) 的
/// 区域尺寸恒等（[`STORAGE_REGION_BLOCKS_AXIS`]）。
pub trait RegionProfile {
    /// 每轴包含的 32^3 存储区块数。
    const BLOCKS_AXIS: usize;
    /// 每轴区域局部体素数。
    const VOXELS_AXIS: usize;
    /// 体素坐标到区块坐标的算术右移量（恒为 [`BLOCK_SHIFT`]，与 profile 无关）。
    const BLOCK_SHIFT: u32;
    /// 区块坐标到区域坐标的算术右移量。
    const REGION_SHIFT: u32;
}

/// 32³ 区域 profile：每轴 1 个存储区块。
#[derive(Clone, Copy, Debug)]
pub enum Profile1 {}

impl RegionProfile for Profile1 {
    const BLOCKS_AXIS: usize = 1;
    const VOXELS_AXIS: usize = BLOCK_SIZE * Self::BLOCKS_AXIS;
    const BLOCK_SHIFT: u32 = BLOCK_SHIFT;
    const REGION_SHIFT: u32 = Self::BLOCKS_AXIS.trailing_zeros();
}

/// 64³ 区域 profile：每轴 2 个存储区块。
#[derive(Clone, Copy, Debug)]
pub enum Profile2 {}

impl RegionProfile for Profile2 {
    const BLOCKS_AXIS: usize = 2;
    const VOXELS_AXIS: usize = BLOCK_SIZE * Self::BLOCKS_AXIS;
    const BLOCK_SHIFT: u32 = BLOCK_SHIFT;
    const REGION_SHIFT: u32 = Self::BLOCKS_AXIS.trailing_zeros();
}

/// 128³ 区域 profile：每轴 4 个存储区块。
#[derive(Clone, Copy, Debug)]
pub enum Profile4 {}

impl RegionProfile for Profile4 {
    const BLOCKS_AXIS: usize = 4;
    const VOXELS_AXIS: usize = BLOCK_SIZE * Self::BLOCKS_AXIS;
    const BLOCK_SHIFT: u32 = BLOCK_SHIFT;
    const REGION_SHIFT: u32 = Self::BLOCKS_AXIS.trailing_zeros();
}

/// 最大固定区域 profile：每轴 8 个区块，即 256³ 体素。
#[derive(Clone, Copy, Debug)]
pub enum Profile8 {}

impl RegionProfile for Profile8 {
    const BLOCKS_AXIS: usize = STORAGE_REGION_BLOCKS_AXIS;
    const VOXELS_AXIS: usize = BLOCK_SIZE * Self::BLOCKS_AXIS;
    const BLOCK_SHIFT: u32 = BLOCK_SHIFT;
    const REGION_SHIFT: u32 = Self::BLOCKS_AXIS.trailing_zeros();
}

/// 当前默认渲染区域 profile。
pub type DefaultRegionProfile = Profile8;

// 每个 profile 的编译期不变量：区域域 ≤ 编码位段上界 256、区块边长 2 的幂、
// 区域域 = 区块边长 × 存储区块尺寸。
const _: () = assert!(<Profile1 as RegionProfile>::VOXELS_AXIS == BLOCK_SIZE * <Profile1 as RegionProfile>::BLOCKS_AXIS);
const _: () = assert!(<Profile1 as RegionProfile>::BLOCKS_AXIS.is_power_of_two());
const _: () = assert!(<Profile1 as RegionProfile>::VOXELS_AXIS <= 256);
const _: () = assert!(<Profile2 as RegionProfile>::VOXELS_AXIS == BLOCK_SIZE * <Profile2 as RegionProfile>::BLOCKS_AXIS);
const _: () = assert!(<Profile2 as RegionProfile>::BLOCKS_AXIS.is_power_of_two());
const _: () = assert!(<Profile2 as RegionProfile>::VOXELS_AXIS <= 256);
const _: () = assert!(<Profile4 as RegionProfile>::VOXELS_AXIS == BLOCK_SIZE * <Profile4 as RegionProfile>::BLOCKS_AXIS);
const _: () = assert!(<Profile4 as RegionProfile>::BLOCKS_AXIS.is_power_of_two());
const _: () = assert!(<Profile4 as RegionProfile>::VOXELS_AXIS <= 256);
const _: () = assert!(<Profile8 as RegionProfile>::VOXELS_AXIS == BLOCK_SIZE * <Profile8 as RegionProfile>::BLOCKS_AXIS);
const _: () = assert!(<Profile8 as RegionProfile>::BLOCKS_AXIS.is_power_of_two());
const _: () = assert!(<Profile8 as RegionProfile>::VOXELS_AXIS <= 256);
// 存储层契约：仅默认 profile（= 存储层 RegionKey 区域尺寸）与
// STORAGE_REGION_BLOCKS_AXIS 恒等；Profile1/2/4 的 BLOCKS_AXIS 为 1/2/4。
const _: () = assert!(<Profile8 as RegionProfile>::BLOCKS_AXIS == STORAGE_REGION_BLOCKS_AXIS);

/// 运行期区域 profile：按空间实体大小选择的合并区域尺寸（PLAN §4.1）。
///
/// 存储区块固定为 32³；渲染合并区域通过本枚举选择 32³/64³/128³/256³。
/// 与编译期 [`RegionProfile`] 的对应关系：`Profile32 ↔ Profile1`、
/// `Profile64 ↔ Profile2`、`Profile128 ↔ Profile4`、`Profile256 ↔ Profile8`
/// （见 [`MergeProfile::profile_of_region`]）。
///
/// [`MergeProfile::from_aabb`]（按实体 AABB 选择 profile）在本 crate 提供
/// 规则语义；渲染侧 `voxel_render::gpu::merge_profile` 为调用入口。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MergeProfile {
    /// 32³ 合并区域（每轴 1 个存储区块）。
    Profile32,
    /// 64³ 合并区域（每轴 2 个存储区块）。
    Profile64,
    /// 128³ 合并区域（每轴 4 个存储区块）。
    Profile128,
    /// 256³ 合并区域（每轴 8 个存储区块；默认，与存储层 RegionKey 对齐）。
    Profile256,
}

/// 运行期 profile 对应的编译期 [`RegionProfile`] 关联常量集合。
///
/// [`MergeProfile`] 是运行期枚举；Rust 不允许函数返回异构的 profile
/// **类型**，因此 [`MergeProfile::profile_of_region`] 以 `match` 把运行期
/// 变体映射为对应编译期 profile 的关联常量值（等价于在各分支内读取
/// `<ProfileN as RegionProfile>::VOXELS_AXIS` 等常量）。需要真正的编译期
/// 类型分派（`P` 静态已知）时，请对 [`MergeProfile`] 做 `match` 并在分支
/// 内直接使用对应 profile 的关联常量。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RegionProfileConsts {
    /// 每轴包含的 32³ 存储区块数。
    pub blocks_axis: usize,
    /// 每轴区域局部体素数。
    pub voxels_axis: usize,
    /// 体素坐标到区块坐标的算术右移量。
    pub block_shift: u32,
    /// 区块坐标到区域坐标的算术右移量。
    pub region_shift: u32,
}

impl RegionProfileConsts {
    /// 从编译期 [`RegionProfile`] 类型读取关联常量。
    #[inline]
    pub const fn of<P: RegionProfile>() -> Self {
        Self {
            blocks_axis: P::BLOCKS_AXIS,
            voxels_axis: P::VOXELS_AXIS,
            block_shift: P::BLOCK_SHIFT,
            region_shift: P::REGION_SHIFT,
        }
    }
}

impl MergeProfile {
    /// 运行期 profile 对应的区域边长（每轴体素数）。
    #[inline]
    pub const fn voxels_axis(self) -> u16 {
        self.profile_of_region().voxels_axis as u16
    }

    /// 运行期 profile 对应的每轴存储区块数。
    #[inline]
    pub const fn blocks_axis(self) -> u16 {
        self.profile_of_region().blocks_axis as u16
    }

    /// 区块坐标到区域坐标的算术右移量（`log2(blocks_axis)`）。
    #[inline]
    pub const fn region_shift(self) -> u32 {
        self.profile_of_region().region_shift
    }

    /// 运行期 profile → 对应编译期 [`RegionProfile`] 类型常量（match 分派）。
    ///
    /// 直接以 `match` 返回对应 profile 的关联常量集合（PLAN §4.1：
    /// "match 返回对应 RegionProfile 类型常量"）；各分支等价于
    /// `RegionProfileConsts::of::<ProfileN>()`。
    #[inline]
    pub const fn profile_of_region(self) -> RegionProfileConsts {
        match self {
            MergeProfile::Profile32 => RegionProfileConsts::of::<Profile1>(),
            MergeProfile::Profile64 => RegionProfileConsts::of::<Profile2>(),
            MergeProfile::Profile128 => RegionProfileConsts::of::<Profile4>(),
            MergeProfile::Profile256 => RegionProfileConsts::of::<Profile8>(),
        }
    }

    /// 按实体内容 AABB 选择合并区域 profile（PLAN §1.2 决策 4 / §4.1）。
    ///
    /// 实体级、**内容无关**：不看密度/材质，只取最大轴跨度（边界含，即
    /// `aabb.span() + 1`），选能容纳它的最小 profile：
    ///
    /// | 最大轴体素数 | profile |
    /// |---|---|
    /// | ≤ 32 | [`MergeProfile::Profile32`] |
    /// | ≤ 64 | [`MergeProfile::Profile64`] |
    /// | ≤ 128 | [`MergeProfile::Profile128`] |
    /// | > 128 | [`MergeProfile::Profile256`] |
    ///
    /// `storage_kind` 参与决策但当前不降级：`Slab`（稀疏/小体积存储）与
    /// `RegionTable` 走同一 span 规则；跨度超过 256 仍返回
    /// [`MergeProfile::Profile256`]，多区域拆分由渲染侧
    /// `voxel_render::gpu::merge_regions_for_aabb` 负责。
    #[inline]
    pub fn from_aabb(aabb: Aabb, storage_kind: StorageKind) -> Self {
        // Phase C 第一切片：Slab/RegionTable 同规则（Slab 的稀疏降级留给后续
        // 切片）；显式消费参数以把决策点固定在签名上。
        let _ = storage_kind;
        let max_extent = (aabb.span() + I3::ONE).max_element();
        match max_extent {
            0..=32 => Self::Profile32,
            33..=64 => Self::Profile64,
            65..=128 => Self::Profile128,
            _ => Self::Profile256,
        }
    }
}
/// 每行体素数（也是每平面行数）。
pub const ROW_LEN: usize = SIZE;
/// 每平面行数。
pub const ROWS_PER_PLANE: usize = SIZE;
/// 平面数。
pub const PLANES: usize = SIZE;
/// 总行数（1024）。
pub const ROWS: usize = ROWS_PER_PLANE * PLANES;
/// 总体素数（32768）。
pub const VOXELS: usize = SIZE * SIZE * SIZE;
/// 主体字节数（64 KiB）。
pub const BODY_BYTES: usize = VOXELS * 2;
/// 单行字节数（一条缓存线）。
pub const ROW_BYTES: usize = ROW_LEN * 2;
/// 符号槽位表上限（受调色板逻辑约束）。
pub const MAX_SYMBOLS: usize = 32;
/// 形状种类上限（形状位段 5 位，形状号 0..=31；形状 0 恒为空气形状）。
pub const MAX_SHAPES: usize = 32;
/// 空气符号值（恒为 0）。
pub const SYMBOL_AIR: u16 = 0;

// ---------------------------------------------------------------------------
// 面位约定（6 位掩码，低 6 位有效）
// ---------------------------------------------------------------------------

/// -X 面。
pub const FACE_NEG_X: u8 = 1 << 0;
/// +X 面。
pub const FACE_POS_X: u8 = 1 << 1;
/// -Y 面。
pub const FACE_NEG_Y: u8 = 1 << 2;
/// +Y 面。
pub const FACE_POS_Y: u8 = 1 << 3;
/// -Z 面。
pub const FACE_NEG_Z: u8 = 1 << 4;
/// +Z 面。
pub const FACE_POS_Z: u8 = 1 << 5;
/// 全部 6 面。
pub const FACE_ALL: u8 = FACE_NEG_X | FACE_POS_X | FACE_NEG_Y | FACE_POS_Y | FACE_NEG_Z | FACE_POS_Z;

// ---------------------------------------------------------------------------
// 轴常量（发射表第三维）
// ---------------------------------------------------------------------------

/// X 轴（行内方向）。
pub const AXIS_X: usize = 0;
/// Y 轴（平面内行方向）。
pub const AXIS_Y: usize = 1;
/// Z 轴（平面方向）。
pub const AXIS_Z: usize = 2;

/// 轴 → 正方向面位。
#[inline]
pub const fn pos_face(axis: usize) -> u8 {
    match axis {
        AXIS_X => FACE_POS_X,
        AXIS_Y => FACE_POS_Y,
        _ => FACE_POS_Z,
    }
}

/// 轴 → 负方向面位。
#[inline]
pub const fn neg_face(axis: usize) -> u8 {
    match axis {
        AXIS_X => FACE_NEG_X,
        AXIS_Y => FACE_NEG_Y,
        _ => FACE_NEG_Z,
    }
}

// ---------------------------------------------------------------------------
// 寻址公式
// ---------------------------------------------------------------------------

/// 行主序偏移：`offset = x + 32·(y + 32·z)`，x 最快。
#[inline]
pub const fn voxel_offset(x: usize, y: usize, z: usize) -> usize {
    x + SIZE * (y + SIZE * z)
}

/// 行号（0..1024）：`row = y + 32·z`。y 是平面内行号，z 是平面号。
#[inline]
pub const fn row_index(y: usize, z: usize) -> usize {
    y + ROWS_PER_PLANE * z
}

/// 行号 → 平面号（z）。
#[inline]
pub const fn row_plane(row: usize) -> usize {
    row / ROWS_PER_PLANE
}

/// 行号 → 平面内行号（y）。
#[inline]
pub const fn row_in_plane(row: usize) -> usize {
    row % ROWS_PER_PLANE
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`MergeProfile`] 各变体的运行期常量与编译期 profile 关联常量一致。
    #[test]
    fn merge_profile_constants_match_region_profiles() {
        assert_eq!(MergeProfile::Profile32.voxels_axis(), 32);
        assert_eq!(MergeProfile::Profile32.blocks_axis(), 1);
        assert_eq!(MergeProfile::Profile32.region_shift(), 0);
        assert_eq!(MergeProfile::Profile64.voxels_axis(), 64);
        assert_eq!(MergeProfile::Profile64.blocks_axis(), 2);
        assert_eq!(MergeProfile::Profile64.region_shift(), 1);
        assert_eq!(MergeProfile::Profile128.voxels_axis(), 128);
        assert_eq!(MergeProfile::Profile128.blocks_axis(), 4);
        assert_eq!(MergeProfile::Profile128.region_shift(), 2);
        assert_eq!(MergeProfile::Profile256.voxels_axis(), 256);
        assert_eq!(MergeProfile::Profile256.blocks_axis(), 8);
        assert_eq!(MergeProfile::Profile256.region_shift(), 3);

        // 运行期分派返回对应编译期 profile 的关联常量。
        assert_eq!(
            MergeProfile::Profile32.profile_of_region(),
            RegionProfileConsts::of::<Profile1>()
        );
        assert_eq!(
            MergeProfile::Profile64.profile_of_region(),
            RegionProfileConsts::of::<Profile2>()
        );
        assert_eq!(
            MergeProfile::Profile128.profile_of_region(),
            RegionProfileConsts::of::<Profile4>()
        );
        assert_eq!(
            MergeProfile::Profile256.profile_of_region(),
            RegionProfileConsts::of::<Profile8>()
        );

        // 编译期常量与存储层约定。
        assert_eq!(<Profile8 as RegionProfile>::VOXELS_AXIS, 256);
        assert_eq!(<Profile8 as RegionProfile>::BLOCKS_AXIS, STORAGE_REGION_BLOCKS_AXIS);
        assert_eq!(<Profile8 as RegionProfile>::REGION_SHIFT, STORAGE_REGION_SHIFT);
    }

    /// 四个 profile 的编译期常量组合（区块边长 × 存储区块尺寸 = 区域边长）。
    #[test]
    fn all_profiles_have_power_of_two_axis_counts() {
        for (blocks, voxels, region_shift) in [
            (1usize, 32usize, 0u32),
            (2, 64, 1),
            (4, 128, 2),
            (8, 256, 3),
        ] {
            assert!(blocks.is_power_of_two());
            assert_eq!(blocks * BLOCK_SIZE, voxels);
            assert!(voxels <= 256, "区域域不得超过编码位段上界 256");
            assert_eq!(blocks.trailing_zeros(), region_shift);
        }
    }

    /// [`MergeProfile::from_aabb`] 按最大轴跨度（边界含）选能容纳的最小
    /// profile：32/64/128 为临界值，>128 全部归 Profile256（含超 256 的
    /// 巨型实体，多区域拆分由渲染侧负责）。Slab/RegionTable 同规则。
    #[test]
    fn from_aabb_selects_minimal_profile_by_extent() {
        let cases = [
            // (轴跨度 = max - min + 1, 期望 profile)
            (1, MergeProfile::Profile32),
            (32, MergeProfile::Profile32),
            (33, MergeProfile::Profile64),
            (64, MergeProfile::Profile64),
            (65, MergeProfile::Profile128),
            (128, MergeProfile::Profile128),
            (129, MergeProfile::Profile256),
            (256, MergeProfile::Profile256),
            (257, MergeProfile::Profile256),
        ];
        for &(extent, expected) in &cases {
            let aabb = Aabb {
                min: I3::ZERO,
                max: I3::new(extent - 1, 0, 0),
            };
            assert_eq!(
                MergeProfile::from_aabb(aabb, StorageKind::Slab),
                expected,
                "Slab extent {extent}"
            );
            assert_eq!(
                MergeProfile::from_aabb(aabb, StorageKind::RegionTable),
                expected,
                "RegionTable extent {extent}"
            );
        }
    }

    /// 负坐标 Aabb 不改变选择规则：span 只依赖 `max - min`，选择对平移不变。
    #[test]
    fn from_aabb_is_translation_invariant() {
        let origin = Aabb {
            min: I3::ZERO,
            max: I3::new(63, 7, 3),
        };
        let shifted = Aabb {
            min: I3::new(-1000, 3, -50),
            max: I3::new(-937, 10, -47),
        };
        // 两盒跨度均为 (64, 8, 4) → Profile64。
        assert_eq!(
            MergeProfile::from_aabb(origin, StorageKind::RegionTable),
            MergeProfile::Profile64
        );
        assert_eq!(
            MergeProfile::from_aabb(shifted, StorageKind::RegionTable),
            MergeProfile::Profile64
        );
    }

    /// 选出的 profile 能容纳实体（voxels_axis ≥ 各轴跨度 ≤ 256 时）；跨度
    /// 超 256 属巨型实体，仍返回 Profile256（多区域拆分由渲染侧
    /// `merge_regions_for_aabb` 负责，不要求单个区域容纳）。空盒不 panic
    /// （空盒 span + 1 = (0,0,0) → Profile32）。
    #[test]
    fn from_aabb_picks_containing_profile_for_arbitrary_aabb() {
        for &(min, max) in &[
            (I3::new(-100, 5, -300), I3::new(80, 90, 400)),
            (I3::new(-512, -512, -512), I3::new(-1, -1, -1)),
            (I3::new(1, 1, 1), I3::new(1, 1, 1)),
        ] {
            let aabb = Aabb { min, max };
            let profile = MergeProfile::from_aabb(aabb, StorageKind::Slab);
            let extent = aabb.span() + I3::ONE;
            let max_extent = extent.x.max(extent.y).max(extent.z);
            if max_extent <= 256 {
                assert!(
                    profile.voxels_axis() as i32 >= max_extent,
                    "profile {profile:?} voxels_axis {} < 跨度 {max_extent}",
                    profile.voxels_axis()
                );
            } else {
                assert_eq!(profile, MergeProfile::Profile256, "超 256 仍 Profile256");
            }
        }
        assert_eq!(
            MergeProfile::from_aabb(Aabb::EMPTY, StorageKind::Slab),
            MergeProfile::Profile32
        );
    }
}
