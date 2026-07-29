//! 网格化输入：来源枚举（数据载荷）+ 类型级配置（ZST 特化标记）。
//!
//! ## 坐标与存储约定
//!
//! - 坐标系：X 右、Y 前、Z 上；3D 数组中 **Z 连续存储**。
//! - 所有 3D 索引数组都按 `x * x_stride + y * y_stride + z` 寻址。
//! - 网格化会读取输入范围外 1 个体素的边界（用于邻接面剔除与 AO 采集），
//!   调用方必须保证切片长度覆盖 `range + 1` 的 halo 区域。
//!
//! ## 架构（Phase 1.5 #1/#2）
//!
//! 原 `VoxelInput` 的 22 个 `Option<&[u8]>` 字段重构为：
//!
//! - **每属性一个来源枚举**（[`GeoSource`]/[`Tex1Source`]/[`Tex2Source`]/[`ColorSource`]/
//!   [`TexlerpSource`]/[`SideTexrotSource`]/[`SelectorSource`]/[`LightingSource`]），
//!   数据载荷 `&[u8]` 直接放在枚举里。原字段间的互斥关系
//!   （geometry vs block_geometry 等 7 对）合并为单个枚举/类型参数，
//!   **类型层互斥，编译期禁止非法组合**。
//! - **粒度标记 ZST**：[`V`]（per-voxel）/ [`B`]（per-blocktype 统一）/
//!   [`F`]（per-blocktype × 6 面）/ [`N`]（缺省），加上 [`VB`]/[`VF`]/[`BF`]/[`VBF`]
//!   组合标记表达"该属性允许哪几种粒度叠加"。
//! - **[`InputConfig`] trait** 聚合为类型级配置：每个属性一个关联类型，
//!   满足对应 `*Kind` 约束的组合才合法。`MeshMaker<C: InputConfig>` 单态化，
//!   未启用属性的分支在编译期消失。
//! - **数据与配置分离**：[`Input`] 持数据枚举、生命周期独立于泛型参数；
//!   `C` 只是 ZST 标记。同一份数据可配不同特化（如先按 `DefaultConfig`
//!   跑、再按无光照特化跑）。
//!
//! ## 优先级链
//!
//! 各属性的 `resolve_*` 内联方法封装 stb 的优先级：
//! per-voxel > per-blocktype 统一 > per-blocktype×6面 > 默认。
//! `MeshMaker` 侧只剩单次调用，if/else 串随单态化消失。

use std::marker::PhantomData;

use crate::geom::Face;

// ---------------------------------------------------------------------------
// 粒度标记（ZST）
// ---------------------------------------------------------------------------

/// per-voxel 粒度（3D 索引）。
pub enum V {}
/// per-blocktype 统一粒度（按 blocktype 索引调色板）。
pub enum B {}
/// per-blocktype × 6 面粒度（`[bt][face]`）。
pub enum F {}
/// 缺省：该属性不存在。
pub enum N {}

// ---------------------------------------------------------------------------
// 属性种类约束
// ---------------------------------------------------------------------------

/// 几何属性配置种类。互斥对：geometry vs block_geometry。
pub trait GeoKind {
    /// 是否存在任何几何来源（`false` 时走无几何快筛路径）。
    const ANY: bool;
    /// 是否为 per-voxel 粒度（`true` = geometry，`false` = block_geometry）。
    const PER_VOXEL: bool = false;
}
impl GeoKind for V {
    const ANY: bool = true;
    const PER_VOXEL: bool = true;
}
impl GeoKind for B {
    const ANY: bool = true;
}
impl GeoKind for N {
    const ANY: bool = false;
}

/// 组合标记：per-voxel + per-blocktype 统一。
pub enum VB {}
/// 组合标记：per-voxel + per-blocktype×6面。
pub enum VF {}
/// 组合标记：per-blocktype 统一 + per-blocktype×6面。
pub enum BF {}
/// 组合标记：三种粒度全部启用。
pub enum VBF {}

/// 粒度叠加组合位标志（bit0 = per-voxel，bit1 = per-blocktype 统一，bit2 = per-blocktype×6面）。
const FLAGS_V: u8 = 0b001;
const FLAGS_B: u8 = 0b010;
const FLAGS_F: u8 = 0b100;

/// tex1 配置种类（无 per-voxel；B 与 F 二选一，缺省回退 blocktype 自身）。
pub trait Tex1Kind {
    /// `true` = per-blocktype×6面；`false` = per-blocktype 统一或缺省。
    const FACE: bool;
}
impl Tex1Kind for B {
    const FACE: bool = false;
}
impl Tex1Kind for F {
    const FACE: bool = true;
}
impl Tex1Kind for N {
    const FACE: bool = false;
}

/// tex2 配置种类。互斥对：block_tex2 vs block_tex2_face；tex2 (V) 可与之叠加（V 优先）。
pub trait Tex2Kind {
    /// 启用的粒度叠加组合位标志。
    const FLAGS: u8;
}
impl Tex2Kind for N {
    const FLAGS: u8 = 0;
}
impl Tex2Kind for B {
    const FLAGS: u8 = FLAGS_B;
}
impl Tex2Kind for F {
    const FLAGS: u8 = FLAGS_F;
}
impl Tex2Kind for VB {
    const FLAGS: u8 = FLAGS_V | FLAGS_B;
}
impl Tex2Kind for VF {
    const FLAGS: u8 = FLAGS_V | FLAGS_F;
}

/// color 配置种类。互斥对：block_color vs block_color_face；三者可叠加（调色板非 0 才覆盖）。
pub trait ColorKind {
    /// 启用的粒度叠加组合位标志。
    const FLAGS: u8;
}
impl ColorKind for N {
    const FLAGS: u8 = 0;
}
impl ColorKind for V {
    const FLAGS: u8 = FLAGS_V;
}
impl ColorKind for B {
    const FLAGS: u8 = FLAGS_B;
}
impl ColorKind for F {
    const FLAGS: u8 = FLAGS_F;
}
impl ColorKind for VB {
    const FLAGS: u8 = FLAGS_V | FLAGS_B;
}
impl ColorKind for VF {
    const FLAGS: u8 = FLAGS_V | FLAGS_F;
}
impl ColorKind for BF {
    const FLAGS: u8 = FLAGS_B | FLAGS_F;
}
impl ColorKind for VBF {
    const FLAGS: u8 = FLAGS_V | FLAGS_B | FLAGS_F;
}

/// texlerp 配置种类。互斥对：block_texlerp vs block_texlerp_face；三者可叠加（B/F 优先于 V）。
pub trait TexlerpKind {
    /// 启用的粒度叠加组合位标志。
    const FLAGS: u8;
}
impl TexlerpKind for N {
    const FLAGS: u8 = 0;
}
impl TexlerpKind for V {
    const FLAGS: u8 = FLAGS_V;
}
impl TexlerpKind for B {
    const FLAGS: u8 = FLAGS_B;
}
impl TexlerpKind for F {
    const FLAGS: u8 = FLAGS_F;
}
impl TexlerpKind for VB {
    const FLAGS: u8 = FLAGS_V | FLAGS_B;
}
impl TexlerpKind for VF {
    const FLAGS: u8 = FLAGS_V | FLAGS_F;
}
impl TexlerpKind for BF {
    const FLAGS: u8 = FLAGS_B | FLAGS_F;
}
impl TexlerpKind for VBF {
    const FLAGS: u8 = FLAGS_V | FLAGS_B | FLAGS_F;
}

/// side_texrot 配置种类。互斥对：side_texrot vs block_side_texrot。
pub trait SideTexrotKind {
    /// 是否启用（`false` 时 facerot 仅由几何旋转决定）。
    const ANY: bool;
    /// `true` = per-voxel；`false` = per-blocktype 或缺省。
    const PER_VOXEL: bool;
}
impl SideTexrotKind for V {
    const ANY: bool = true;
    const PER_VOXEL: bool = true;
}
impl SideTexrotKind for B {
    const ANY: bool = true;
    const PER_VOXEL: bool = false;
}
impl SideTexrotKind for N {
    const ANY: bool = false;
    const PER_VOXEL: bool = false;
}

/// selector 配置种类。互斥对：selector vs block_selector。
pub trait SelectorKind {
    /// 是否启用（`false` 时全部进 default mesh）。
    const ANY: bool;
    /// `true` = per-voxel；`false` = per-blocktype 或缺省。
    const PER_VOXEL: bool;
}
impl SelectorKind for V {
    const ANY: bool = true;
    const PER_VOXEL: bool = true;
}
impl SelectorKind for B {
    const ANY: bool = true;
    const PER_VOXEL: bool = false;
}
impl SelectorKind for N {
    const ANY: bool = false;
    const PER_VOXEL: bool = false;
}

/// 光照配置种类。
pub trait LightingKind {
    /// 是否启用光照/AO 采集（`false` 时 AO 恒 63）。
    const ON: bool;
}
impl LightingKind for V {
    const ON: bool = true;
}
impl LightingKind for N {
    const ON: bool = false;
}

// ---------------------------------------------------------------------------
// InputConfig：类型级输入配置
// ---------------------------------------------------------------------------

/// 类型级输入配置。每个关联类型描述一个属性"启用哪些粒度"，
/// 非法组合不满足对应 `*Kind` impl，直接编译期拒绝。
///
/// 预定义组合见 [`DefaultConfig`]；自定义时用元组组装，例如：
///
/// ```ignore
/// type Cfg = (
///     N,          // Geo：无几何，全实心
///     F,          // Tex1：per-blocktype×6面
///     N, N, N, N, // tex2/color/texlerp/side_texrot 缺省
///     V,          // Selector：per-voxel
///     N,          // 无光照
/// );
/// // MeshMaker::<Cfg>::new(...)
/// ```
pub trait InputConfig {
    /// 几何：`V` / `B` / `N`。
    type Geo: GeoKind;
    /// tex1：`B` / `F` / `N`。
    type Tex1: Tex1Kind;
    /// tex2：`N` / `B` / `F` / `VB` / `VF`。
    type Tex2: Tex2Kind;
    /// color：`N` / `V` / `B` / `F` / `VB` / `VF` / `BF` / `VBF`。
    type Color: ColorKind;
    /// texlerp：粒度组合同 color。
    type Texlerp: TexlerpKind;
    /// side_texrot：`V` / `B` / `N`。
    type SideTexrot: SideTexrotKind;
    /// selector：`V` / `B` / `N`。
    type Selector: SelectorKind;
    /// lighting：`V` / `N`。
    type Lighting: LightingKind;
}

impl<G, T1, T2, CL, TL, S, SEL, L> InputConfig for (G, T1, T2, CL, TL, S, SEL, L)
where
    G: GeoKind,
    T1: Tex1Kind,
    T2: Tex2Kind,
    CL: ColorKind,
    TL: TexlerpKind,
    S: SideTexrotKind,
    SEL: SelectorKind,
    L: LightingKind,
{
    type Geo = G;
    type Tex1 = T1;
    type Tex2 = T2;
    type Color = CL;
    type Texlerp = TL;
    type SideTexrot = S;
    type Selector = SEL;
    type Lighting = L;
}

/// 常用配置：全部属性启用最细粒度（per-voxel 优先、per-blocktype 调色板兜底）。
///
/// 即 stb v0.1 特性全集：`(V, F, VF, VBF, VBF, V, V, V)`。
/// 数据侧缺省的属性填对应来源的缺省值即可，运行时行为不变。
pub type DefaultConfig = (V, F, VF, VBF, VBF, V, V, V);

// ---------------------------------------------------------------------------
// 来源类型（数据载荷）
// ---------------------------------------------------------------------------

/// 几何来源。`Voxel` = per-voxel（低 4 bit [`Geom`](crate::geom::Geom) + 高 2 bit 旋转）；
/// `BlockPalette` = per-blocktype 调色板（`Geom` + 2 bit 简单旋转 <<4）。
#[derive(Clone, Copy, Debug)]
pub enum GeoSource<'a> {
    /// per-voxel 几何（3D 索引）。
    Voxel(&'a [u8]),
    /// per-blocktype 几何调色板。
    BlockPalette(&'a [u8]),
    /// 无几何来源：全部按实心块快筛。
    Absent,
}

/// tex1 来源。`Absent` 时 tex1 回退为 blocktype 值本身。
#[derive(Clone, Copy, Debug)]
pub enum Tex1Source<'a> {
    /// per-blocktype 统一 tex1 id 调色板。
    Block(&'a [u8]),
    /// per-blocktype × 6 面 tex1 id 调色板（`[bt][face]`）。
    BlockFace(&'a [[u8; 6]]),
    /// 无调色板：tex1 = blocktype。
    Absent,
}

/// tex2 来源。`voxel` 优先于调色板；`block` 与 `block_face` 二选一；缺省 tex2 = 0。
#[derive(Clone, Copy, Debug, Default)]
pub struct Tex2Source<'a> {
    /// per-voxel tex2 id（3D 索引），优先。
    pub voxel: Option<&'a [u8]>,
    /// per-blocktype 统一 tex2 id 调色板。
    pub block: Option<&'a [u8]>,
    /// per-blocktype × 6 面 tex2 id 调色板（`[bt][face]`）。
    pub block_face: Option<&'a [[u8; 6]]>,
}

/// 颜色来源（`make_color` 编码：低 6 bit 调色板索引 + bit6/7 纹理使能）。
///
/// 叠加规则：per-voxel 为基值，调色板值非 0 才覆盖；`block` 与 `block_face` 二选一。
#[derive(Clone, Copy, Debug, Default)]
pub struct ColorSource<'a> {
    /// per-voxel 颜色（3D 索引）。
    pub voxel: Option<&'a [u8]>,
    /// per-blocktype 颜色调色板（非 0 才覆盖）。
    pub block: Option<&'a [u8]>,
    /// per-blocktype × 6 面颜色调色板（非 0 才覆盖）。
    pub block_face: Option<&'a [[u8; 6]]>,
}

/// texlerp（纹理 #2 alpha 权重）来源。`block`/`block_face` 优先于 `voxel`（与 stb 一致）；
/// `block` 与 `block_face` 二选一。
#[derive(Clone, Copy, Debug, Default)]
pub struct TexlerpSource<'a> {
    /// per-voxel texlerp（3D 索引）：2 bit/方向，`make_texlerp` 编码。
    pub voxel: Option<&'a [u8]>,
    /// per-blocktype 统一 3-bit texlerp。
    pub block: Option<&'a [u8]>,
    /// per-blocktype × 6 面 3-bit texlerp。
    pub block_face: Option<&'a [[u8; 6]]>,
}

/// 侧面（E/N/W/S）2-bit 纹理旋转来源，`make_side_texrot` 编码。
#[derive(Clone, Copy, Debug)]
pub enum SideTexrotSource<'a> {
    /// per-voxel（3D 索引）。
    Voxel(&'a [u8]),
    /// per-blocktype 调色板。
    BlockPalette(&'a [u8]),
    /// 无旋转（facerot 由几何旋转决定）。
    Absent,
}

/// 输出 mesh 分流来源。
#[derive(Clone, Copy, Debug)]
pub enum SelectorSource<'a> {
    /// per-voxel（3D 索引），`& 15`。
    Voxel(&'a [u8]),
    /// per-blocktype 调色板，`& 15`。
    BlockPalette(&'a [u8]),
    /// 不分流：全部进 default mesh。
    Absent,
}

/// 光照/AO 来源。
#[derive(Clone, Copy, Debug)]
pub struct LightingSource<'a> {
    /// per-voxel 8-bit 光照或 AO 值（3D 索引）。
    pub voxel: &'a [u8],
    /// true = 定义在顶点处直接读取；false = 块中心 4 邻域采集平均（`(total+2)>>4`）。
    pub at_vertices: bool,
}

// ---------------------------------------------------------------------------
// Input：数据聚合 + resolve 优先级链
// ---------------------------------------------------------------------------

/// 网格化输入数据。`C` 为类型级配置（ZST），数据生命周期独立于 `C`。
///
/// `blocktype` 必需（0 = empty，同时是各调色板索引）；
/// 其余属性按 `C` 启用情况填对应来源。
#[derive(Clone, Copy, Debug)]
pub struct Input<'a, C: InputConfig = DefaultConfig> {
    /// blocktype 数组（3D 索引）。**必需**。
    pub blocktype: &'a [u8],
    /// 几何来源。
    pub geo: GeoSource<'a>,
    /// tex1 来源。
    pub tex1: Tex1Source<'a>,
    /// tex2 来源。
    pub tex2: Tex2Source<'a>,
    /// 颜色来源。
    pub color: ColorSource<'a>,
    /// texlerp 来源。
    pub texlerp: TexlerpSource<'a>,
    /// side_texrot 来源。
    pub side_texrot: SideTexrotSource<'a>,
    /// selector 来源。
    pub selector: SelectorSource<'a>,
    /// lighting 来源（`None` = AO 恒 63）。
    pub lighting: Option<LightingSource<'a>>,
    /// 配置标记（零大小）。
    pub config: PhantomData<C>,
}

impl<'a> Input<'a, DefaultConfig> {
    /// 仅 blocktype 的构造器（`DefaultConfig`），其余属性全缺省。
    pub fn new(blocktype: &'a [u8]) -> Self {
        Input::with_config(blocktype)
    }
}

impl<'a, C: InputConfig> Input<'a, C> {
    /// 仅 blocktype 的构造器，其余属性全缺省。
    pub fn with_config(blocktype: &'a [u8]) -> Self {
        Input {
            blocktype,
            geo: GeoSource::Absent,
            tex1: Tex1Source::Absent,
            tex2: Tex2Source::default(),
            color: ColorSource::default(),
            texlerp: TexlerpSource::default(),
            side_texrot: SideTexrotSource::Absent,
            selector: SelectorSource::Absent,
            lighting: None,
            config: PhantomData,
        }
    }
}

impl<'a, C: InputConfig> Input<'a, C> {
    // --- 列扫描快筛 ---

    /// per-voxel 几何数组（`C::Geo = V` 时才有意义）。
    #[inline]
    pub fn geo_voxel(&self) -> Option<&'a [u8]> {
        match self.geo {
            GeoSource::Voxel(g) => Some(g),
            _ => None,
        }
    }

    /// per-blocktype 几何调色板（`C::Geo = B` 时才有意义）。
    #[inline]
    pub fn geo_block_palette(&self) -> Option<&'a [u8]> {
        match self.geo {
            GeoSource::BlockPalette(g) => Some(g),
            _ => None,
        }
    }

    // --- 面属性解析（优先级链内联，单态化后分支消失） ---

    /// 颜色：per-voxel 为基值，调色板非 0 覆盖。
    #[inline]
    pub fn resolve_color(&self, v_off: usize, cur_bt: u8, bt_face: u8) -> u32 {
        let mut color: u32 = match self.color.voxel {
            Some(c) => c[v_off] as u32,
            None => 0,
        };
        if let Some(t) = self.color.block {
            let mcol = t[cur_bt as usize];
            if mcol != 0 {
                color = mcol as u32;
            }
        } else if let Some(t) = self.color.block_face {
            let mcol = t[cur_bt as usize][bt_face as usize];
            if mcol != 0 {
                color = mcol as u32;
            }
        }
        color
    }

    /// tex1：B > F > 回退 blocktype。
    ///
    /// 调色板值经 `& 127` 截断（对齐着色器 `texscale[tex1_id & 127]` 的查表口径；
    /// 面字仍保留完整 8bit 供 texture array 层索引）。迭代器 map 表达配合消边界检查。
    #[inline]
    pub fn resolve_tex1(&self, cur_bt: u8, bt_face: u8) -> u32 {
        match self.tex1 {
            Tex1Source::Block(t) => t
                .iter()
                .copied()
                .nth(cur_bt as usize)
                .map_or(cur_bt as u32, |v| (v & 127) as u32),
            Tex1Source::BlockFace(t) => t
                .iter()
                .flat_map(|row| row.iter().copied())
                .nth(cur_bt as usize * 6 + bt_face as usize)
                .map_or(cur_bt as u32, |v| (v & 127) as u32),
            Tex1Source::Absent => cur_bt as u32,
        }
    }

    /// tex2：V > B > F > 0。调色板值经 `& 127` 截断（对齐着色器查表口径）。
    #[inline]
    pub fn resolve_tex2(&self, v_off: usize, cur_bt: u8, bt_face: u8) -> u32 {
        let mut tex2: u32 = if let Some(t) = self.tex2.block {
            t.iter()
                .copied()
                .nth(cur_bt as usize)
                .map_or(0, |v| (v & 127) as u32)
        } else if let Some(t) = self.tex2.block_face {
            t.iter()
                .flat_map(|row| row.iter().copied())
                .nth(cur_bt as usize * 6 + bt_face as usize)
                .map_or(0, |v| (v & 127) as u32)
        } else {
            0
        };
        if let Some(t) = self.tex2.voxel {
            tex2 = t[v_off] as u32;
        }
        tex2
    }

    /// side_texrot（仅侧面 E/N/W/S）：V（按 face 取位）> B（按 bt_face 取位）> 原 facerot。
    #[inline]
    pub fn resolve_facerot(&self, face: Face, v_off: usize, bt_face: u8, base: u32) -> u32 {
        match self.side_texrot {
            SideTexrotSource::Voxel(t) => (t[v_off] >> (2 * face as u8)) as u32 & 3,
            SideTexrotSource::BlockPalette(t) => (t[v_off] >> (2 * bt_face)) as u32 & 3,
            SideTexrotSource::Absent => base,
        }
    }

    /// selector：V > B > default。
    #[inline]
    pub fn resolve_selector(&self, v_off: usize, bt: u8, default: usize) -> usize {
        match self.selector {
            SelectorSource::Voxel(s) => (s[v_off] & 15) as usize,
            SelectorSource::BlockPalette(s) => (s[bt as usize] & 15) as usize,
            SelectorSource::Absent => default,
        }
    }
}

// ---------------------------------------------------------------------------
// 编码宏（对应 C 的 STBVOX_MAKE_*）
// ---------------------------------------------------------------------------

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
