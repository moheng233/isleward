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
pub trait RegionProfile {
    /// 每轴包含的 32^3 存储区块数。
    const BLOCKS_AXIS: usize;
    /// 每轴区域局部体素数。
    const VOXELS_AXIS: usize;
    /// 体素坐标到区块坐标的算术右移量。
    const BLOCK_SHIFT: u32;
    /// 区块坐标到区域坐标的算术右移量。
    const REGION_SHIFT: u32;
}

/// 首个固定区域 profile：每轴 8 个区块，即 256^3 体素。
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

const _: () = assert!(<Profile8 as RegionProfile>::VOXELS_AXIS <= 256);
const _: () = assert!(<Profile8 as RegionProfile>::BLOCKS_AXIS.is_power_of_two());
const _: () = assert!(<Profile8 as RegionProfile>::BLOCKS_AXIS == STORAGE_REGION_BLOCKS_AXIS);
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
