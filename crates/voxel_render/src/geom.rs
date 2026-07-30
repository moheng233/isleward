//! 几何类型与面方向的枚举定义。
//!
//! 数值与 stb_voxel_render.h 的 `STBVOX_GEOM_*` / `STBVOX_FACE_*` 完全对应，
//! 保证输入字节可以直接转换。

/// 体素几何类型。对应 C 的 `enum { STBVOX_GEOM_empty, ... }`。
///
/// 支持 solid/transp/slope/crossed_pair/force/knockout；Slab 已删除
/// （编号 4/5 保留占位，输入按 Empty 处理）；`as_wall` 变体（C 中也未实现）
/// 与 vheight（12..15）保留编号但不支持。
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(u8)]
pub enum Geom {
    /// 空（不生成任何面）
    Empty = 0,
    /// 在网格中打洞
    Knockout = 1,
    /// 实心立方体
    Solid = 2,
    /// 实心几何但内容透明；同 blocktype 的邻居正常剔除，不同类型不剔除
    Transp = 3,
    // 4, 5 = SlabUpper/SlabLower：已删除，输入按 Empty 处理
    /// 地板斜坡（北侧为高边）
    FloorSlopeNorthIsTop = 6,
    /// 天花板斜坡（北侧为低边）
    CeilSlopeNorthIsBottom = 7,
    /// X 形交叉面片（花草类植物）
    CrossedPair = 10,
    /// 类似 Transp 但即使邻居同类型也强制生成面（如 Minecraft 精致树叶）
    Force = 11,
    // 8, 9 = as_wall 变体（C 未实现）；12..15 = vheight，v0.1 不支持，保留编号
}

impl Geom {
    /// C 中 `STBVOX_GEOM_count` 的值（16）。
    pub const COUNT: usize = 16;
}

/// 立方体的 6 个面方向。对应 C 的 `enum { STBVOX_FACE_east, ... }`。
///
/// 数值同时是 texgen 低 3 位的编码，顺序不可变。
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(u8)]
pub enum Face {
    East = 0,
    North = 1,
    West = 2,
    South = 3,
    Up = 4,
    Down = 5,
}

impl Face {
    /// 面数量（6）。
    pub const COUNT: usize = 6;

    /// 按索引取面，等价于 C 的强制转换。仅接受 0..6。
    #[inline]
    pub const fn from_u8(v: u8) -> Face {
        match v {
            0 => Face::East,
            1 => Face::North,
            2 => Face::West,
            3 => Face::South,
            4 => Face::Up,
            _ => Face::Down,
        }
    }
}

/// 面类型分类，用于面可见性查表。对应 C 的 `enum { STBVOX_FT_none, ... }`。
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(u8)]
pub enum FaceType {
    None = 0,
    Upper = 1,
    Lower = 2,
    Solid = 3,
    Diag012 = 4,
    Diag023 = 5,
    Diag013 = 6,
    Diag123 = 7,
    /// 无法被覆盖，用于内部面；也不会遮挡任何面
    Force = 8,
    /// 只会被 solid 覆盖，也永远不会覆盖其他面
    Partial = 9,
}

impl FaceType {
    /// C 中 `STBVOX_FT_count` 的值（10）。
    pub const COUNT: usize = 10;
}
