//! 网格化输入描述，对应 C 的 `stbvox_input_description` 的裁剪重构版。
//!
//! ## 坐标与存储约定
//!
//! - 坐标系：X 右、Y 前、Z 上；3D 数组中 **Z 连续存储**。
//! - 所有 3D 索引数组都按 `x * x_stride + y * y_stride + z` 寻址。
//! - 网格化会读取输入范围外 1 个体素的边界（用于邻接面剔除），
//!   调用方必须保证切片长度覆盖 `range + 1` 的 halo 区域。
//!
//! ## 输入模型
//!
//! v0.2 起改为“**数据载荷 + 类型级配置**”双层：
//!
//! - [`VoxelInput`] 持有运行时数据切片；每个属性是一类互斥来源的 ADT。
//! - [`InputConfig`] 是 ZST 配置，控制哪些属性路径参与单态化代码生成。
//! - 同一份 [`VoxelInput`] 数据可被不同 `MeshMaker<C>` 配置复用。
//!
//! ## 裁剪说明（与 stb 的差异）
//!
//! 本版本仅保留 v0.1 特性所需字段，以下 stb 字段被裁掉：
//! `overlay*`、`extended_color`/`ecolor*`、`color2`/`color3`、`rgb`（untextured 模式）、
//! `tex2_replace`/`tex2_facemask`、`texlerp_vert3`、`texlerp_face3`、`packed_compact`、
//! `rotate`（per-voxel 旋转）、`tex2_for_tex1`。

use crate::geom::Face;

/// 通用纹理来源。
#[derive(Clone, Copy, Debug, Default)]
pub enum TexSource<'a> {
    /// 使用调用方/上层定义的默认值。
    #[default]
    Absent,
    /// per-voxel 3D 数组。
    PerVoxel(&'a [u8]),
    /// per-blocktype 统一调色板。
    PerBlock(&'a [u8]),
    /// per-blocktype × 6 面调色板。
    PerBlockFace(&'a [[u8; 6]]),
}

impl<'a> TexSource<'a> {
    #[inline]
    pub fn resolve(self, v_off: usize, bt: u8, face: Face, default: u32) -> u32 {
        match self {
            TexSource::Absent => default,
            TexSource::PerVoxel(data) => data[v_off] as u32,
            TexSource::PerBlock(data) => data[bt as usize] as u32,
            TexSource::PerBlockFace(data) => data[bt as usize][face as usize] as u32,
        }
    }
}

/// 几何来源。
#[derive(Clone, Copy, Debug, Default)]
pub enum GeoSource<'a> {
    /// 无额外几何数据；非 0 blocktype 视为 solid。
    #[default]
    Absent,
    /// per-voxel 几何（低 4 bit geom，高 2 bit rot）。
    PerVoxel(&'a [u8]),
    /// per-blocktype 几何调色板（低 4 bit geom，高 2 bit rot）。
    PerBlock(&'a [u8]),
}

impl<'a> GeoSource<'a> {
    #[inline]
    pub fn resolve(self, v_off: usize, bt: u8) -> u8 {
        match self {
            GeoSource::Absent => 0,
            GeoSource::PerVoxel(data) => data[v_off],
            GeoSource::PerBlock(data) => data[bt as usize],
        }
    }
}

/// 颜色来源。
#[derive(Clone, Copy, Debug, Default)]
pub enum ColorSource<'a> {
    /// 默认 0（不染色，不启用 tex1/tex2 染色位）。
    #[default]
    Absent,
    /// per-voxel 颜色。
    PerVoxel(&'a [u8]),
    /// per-blocktype 颜色调色板。
    PerBlock(&'a [u8]),
    /// per-blocktype × 6 面颜色调色板。
    PerBlockFace(&'a [[u8; 6]]),
}

impl<'a> ColorSource<'a> {
    #[inline]
    pub fn resolve(self, v_off: usize, bt: u8, face: Face, default: u32) -> u32 {
        match self {
            ColorSource::Absent => default,
            ColorSource::PerVoxel(data) => data[v_off] as u32,
            ColorSource::PerBlock(data) => data[bt as usize] as u32,
            ColorSource::PerBlockFace(data) => data[bt as usize][face as usize] as u32,
        }
    }
}

/// texlerp 来源。
#[derive(Clone, Copy, Debug, Default)]
pub enum TexlerpSource<'a> {
    /// 默认 7（完全不混合 tex2）。
    #[default]
    Absent,
    /// per-voxel texlerp（3D 索引）。
    PerVoxel(&'a [u8]),
    /// per-blocktype 统一 texlerp。
    PerBlock(&'a [u8]),
    /// per-blocktype × 6 面 texlerp。
    PerBlockFace(&'a [[u8; 6]]),
}

/// 侧面旋转来源。
#[derive(Clone, Copy, Debug, Default)]
pub enum SideTexrotSource<'a> {
    /// 默认 0。
    #[default]
    Absent,
    /// per-voxel 侧面旋转。
    PerVoxel(&'a [u8]),
    /// 保真沿用旧实现/C 语义：按 `v_off` 取值，再按面解 2bit。
    PerBlock(&'a [u8]),
}

/// 输出 mesh 选择来源。
#[derive(Clone, Copy, Debug, Default)]
pub enum SelectorSource<'a> {
    /// 使用 `MeshMaker::set_default_mesh` / 默认 mesh 0。
    #[default]
    Absent,
    /// per-voxel selector。
    PerVoxel(&'a [u8]),
    /// per-blocktype selector。
    PerBlock(&'a [u8]),
}

impl<'a> SelectorSource<'a> {
    #[inline]
    pub fn resolve(self, v_off: usize, bt: u8, default: usize) -> usize {
        match self {
            SelectorSource::Absent => default,
            SelectorSource::PerVoxel(data) => (data[v_off] & 15) as usize,
            SelectorSource::PerBlock(data) => (data[bt as usize] & 15) as usize,
        }
    }
}

/// 光照来源。
#[derive(Clone, Copy, Debug, Default)]
pub enum LightingSource<'a> {
    /// 默认 AO=63（全亮）。
    #[default]
    Absent,
    /// lighting 定义在顶点位置，直接读取。
    PerVertex(&'a [u8]),
    /// lighting 定义在体素中心，按每顶点 4 邻域采集平均。
    PerVoxel(&'a [u8]),
}

/// 输入数据载荷。blocktype 必需，其余属性以互斥 ADT 表达来源。
#[derive(Clone, Copy, Debug)]
pub struct VoxelInput<'a> {
    /// blocktype 数组（3D 索引）。0 = empty。
    pub blocktype: &'a [u8],
    /// 几何来源。
    pub geometry: GeoSource<'a>,
    /// 光照来源。
    pub lighting: LightingSource<'a>,
    /// 纹理 #1 来源。
    pub tex1: TexSource<'a>,
    /// 纹理 #2 来源。
    pub tex2: TexSource<'a>,
    /// 颜色来源。
    pub color: ColorSource<'a>,
    /// texlerp 来源。
    pub texlerp: TexlerpSource<'a>,
    /// 侧面纹理旋转来源。
    pub side_texrot: SideTexrotSource<'a>,
    /// 输出 mesh 选择来源。
    pub selector: SelectorSource<'a>,
}

impl<'a> VoxelInput<'a> {
    #[inline]
    pub fn new(blocktype: &'a [u8]) -> Self {
        Self {
            blocktype,
            ..Self::default()
        }
    }
}

impl<'a> Default for VoxelInput<'a> {
    fn default() -> Self {
        Self {
            blocktype: &[],
            geometry: GeoSource::Absent,
            lighting: LightingSource::Absent,
            tex1: TexSource::Absent,
            tex2: TexSource::Absent,
            color: ColorSource::Absent,
            texlerp: TexlerpSource::Absent,
            side_texrot: SideTexrotSource::Absent,
            selector: SelectorSource::Absent,
        }
    }
}

/// `MeshMaker<C>` 的类型级配置。
pub trait InputConfig {
    /// 是否启用几何特化路径。
    const USE_GEOMETRY: bool = false;
    /// 是否启用 lighting/AO 读取。
    const USE_LIGHTING: bool = false;
    /// 是否读取 tex1 源（否则退回 blocktype 作为 tex1）。
    const USE_TEX1: bool = false;
    /// 是否读取 tex2 源。
    const USE_TEX2: bool = false;
    /// 是否读取 color 源。
    const USE_COLOR: bool = false;
    /// 是否读取 texlerp 源。
    const USE_TEXLERP: bool = false;
    /// 是否读取 side_texrot 源。
    const USE_SIDE_TEXROT: bool = false;
    /// 是否读取 selector 源。
    const USE_SELECTOR: bool = false;
}

/// 默认配置：仅 blocktype，所有可选属性都视为缺省。
#[derive(Clone, Copy, Debug, Default)]
pub struct DefaultConfig;

impl InputConfig for DefaultConfig {}

/// 常用“全功能”配置：保留所有属性解析路径，由运行时源枚举决定具体来源。
#[derive(Clone, Copy, Debug, Default)]
pub struct AllConfig;

impl InputConfig for AllConfig {
    const USE_GEOMETRY: bool = true;
    const USE_LIGHTING: bool = true;
    const USE_TEX1: bool = true;
    const USE_TEX2: bool = true;
    const USE_COLOR: bool = true;
    const USE_TEXLERP: bool = true;
    const USE_SIDE_TEXROT: bool = true;
    const USE_SELECTOR: bool = true;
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
