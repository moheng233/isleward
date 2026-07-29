//! 网格化输入描述，对应 C 的 `stbvox_input_description` 的裁剪重构版。
//!
//! ## 坐标与存储约定
//!
//! - 坐标系：X 右、Y 前、Z 上；3D 数组中 **Z 连续存储**。
//! - 所有 3D 索引数组都按 `x * x_stride + y * y_stride + z` 寻址。
//! - 网格化会读取输入范围外 1 个体素的边界（用于邻接面剔除），
//!   调用方必须保证切片长度覆盖 `range + 1` 的 halo 区域。
//!
//! ## 裁剪说明（与 stb 的差异）
//!
//! 本版本仅保留 v0.1 特性所需字段，以下 stb 字段被裁掉：
//! `overlay*`、`extended_color`/`ecolor*`、`color2`/`color3`、`rgb`（untextured 模式）、
//! `tex2_replace`/`tex2_facemask`、`texlerp_vert3`、`texlerp_face3`、`packed_compact`、
//! `rotate`（per-voxel 旋转）、`tex2_for_tex1`。
//!
//! ## 两类属性的寻址方式
//!
//! - **per-voxel**：3D 坐标索引（如 [`lighting`](VoxelInput::lighting)）
//! - **per-blocktype 调色板**：按 blocktype 值索引（如 [`block_geometry`](VoxelInput::block_geometry)）。
//!   stb 推荐优先使用调色板以获得更好的缓存局部性。

/// 网格化输入描述。所有字段可选（`None` 表示该属性不存在）。
///
/// 生命周期 `'a` 绑定调用方拥有的体素数据切片；本结构只做只读引用。
#[derive(Clone, Debug, Default)]
pub struct VoxelInput<'a> {
    // --- 主数据 ---
    /// blocktype 数组（3D 索引）。**必需**。0 = empty，作为各 `block_*` 调色板的索引。
    pub blocktype: Option<&'a [u8]>,

    // --- 几何 ---
    /// per-voxel 几何（3D 索引）：低 4 bit 为 [`Geom`](crate::geom::Geom)，
    /// 高 2 bit 为旋转。设置后优先于 [`block_geometry`](Self::block_geometry)。
    pub geometry: Option<&'a [u8]>,
    /// per-blocktype 几何调色板：每项为 [`Geom`](crate::geom::Geom) + 2 bit 简单旋转（<<4）。
    pub block_geometry: Option<&'a [u8]>,

    // --- 光照 / AO ---
    /// per-voxel 8-bit 光照或 AO 值（3D 索引）。缺省时 AO 恒为 63（全亮）。
    pub lighting: Option<&'a [u8]>,
    /// true = lighting 定义在顶点处直接读取；false = 定义在块中心，每顶点 4 邻域采集平均。
    pub lighting_at_vertices: bool,

    // --- 纹理 #1 ---
    /// per-blocktype 所有面统一的 tex1 id 调色板。
    pub block_tex1: Option<&'a [u8]>,
    /// per-blocktype × 6 面的 tex1 id 调色板（`[bt][face]`）。与 `block_tex1` 二选一。
    pub block_tex1_face: Option<&'a [[u8; 6]]>,

    // --- 纹理 #2 ---
    /// per-voxel tex2 id（3D 索引）。
    pub tex2: Option<&'a [u8]>,
    /// per-blocktype 所有面统一的 tex2 id 调色板。
    pub block_tex2: Option<&'a [u8]>,
    /// per-blocktype × 6 面的 tex2 id 调色板（`[bt][face]`）。
    pub block_tex2_face: Option<&'a [[u8; 6]]>,

    // --- 颜色 ---
    /// per-voxel 颜色（3D 索引）：低 6 bit 调色板索引 + bit6 tex1 使能 + bit7 tex2 使能。
    /// 用 `make_color` 编码。
    pub color: Option<&'a [u8]>,
    /// per-blocktype 颜色调色板（非 0 才覆盖）。
    pub block_color: Option<&'a [u8]>,
    /// per-blocktype × 6 面颜色调色板（非 0 才覆盖）。
    pub block_color_face: Option<&'a [[u8; 6]]>,

    // --- texlerp（纹理 #2 alpha 权重） ---
    /// per-voxel texlerp（3D 索引）：2 bit/方向，编码见 stb 文档。
    pub texlerp: Option<&'a [u8]>,
    /// per-blocktype 所有面统一的 3-bit texlerp。
    pub block_texlerp: Option<&'a [u8]>,
    /// per-blocktype × 6 面的 3-bit texlerp。
    pub block_texlerp_face: Option<&'a [[u8; 6]]>,

    // --- 面纹理旋转 ---
    /// per-voxel 侧面（E/N/W/S）2-bit 纹理旋转（3D 索引），`make_side_texrot` 编码。
    pub side_texrot: Option<&'a [u8]>,
    /// per-blocktype 侧面纹理旋转调色板。
    pub block_side_texrot: Option<&'a [u8]>,

    // --- 输出分流 ---
    /// per-voxel 输出 mesh 选择（3D 索引），用于 opaque/transparent 分流。
    pub selector: Option<&'a [u8]>,
    /// per-blocktype 输出 mesh 选择调色板。
    pub block_selector: Option<&'a [u8]>,
}

/// 对应 C 宏 `STBVOX_MAKE_COLOR(color_number, tex1_enable, tex2_enable)`。
#[inline]
pub const fn make_color(color: u8, tex1_enable: bool, tex2_enable: bool) -> u8 {
    color + ((tex1_enable as u8) << 6) + ((tex2_enable as u8) << 7)
}

/// 对应 C 宏 `STBVOX_MAKE_GEOMETRY(geom, rot, vheight)`（vheight 位 v0.1 不使用，传 0）。
#[inline]
pub const fn make_geometry(geom: u8, rot: u8, vheight: u8) -> u8 {
    geom + (rot << 4) + (vheight << 6)
}

/// 对应 C 宏 `STBVOX_MAKE_SIDE_TEXROT(rot_e, rot_n, rot_w, rot_s)`。
#[inline]
pub const fn make_side_texrot(e: u8, n: u8, w: u8, s: u8) -> u8 {
    e + (n << 2) + (w << 4) + (s << 6)
}

/// 对应 C 宏 `STBVOX_MAKE_VHEIGHT(sw, se, nw, ne)`。v0.1 保留以完整对应输入编码。
#[inline]
pub const fn make_vheight(sw: u8, se: u8, nw: u8, ne: u8) -> u8 {
    sw + (se << 2) + (nw << 4) + (ne << 6)
}

/// 对应 C 宏 `STBVOX_MAKE_TEXLERP(ns, ew, ud, vert)`。
#[inline]
pub const fn make_texlerp(ns: u8, ew: u8, ud: u8, vert: u8) -> u8 {
    ew + (ns << 2) + (ud << 4) + (vert << 6)
}
