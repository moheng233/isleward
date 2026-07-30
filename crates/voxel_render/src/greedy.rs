//! 统一网格化器：greedy 合并为唯一通道，处理全部几何类型。
//!
//! - **合并面**：`Geom::Solid`、`Geom::Transp`、`Geom::Force`（按 Solid
//!   对待，恒可见强制生面）、`Geom::FloorSlopeNorthIsTop`、
//!   `Geom::CeilSlopeNorthIsBottom`。
//!   轴对齐面做切片扫描 + 2D 贪心矩形合并；斜坡斜面做"逐条带合并"
//!   （所有 rot=0 斜坡的斜面顶点模式全等，同 rot 同属性可沿东西向合并）。
//! - **逐块面**：`Geom::CrossedPair`（X 形植物，4 片对角 quad 不合并）。
//! - **Knockout**：打洞体素，自身不生面，但会遮挡邻居面（可见性查表
//!   天然处理）。
//!
//! 可见性判定统一走本模块的 [`face_visible`]（表驱动，对齐 stb 的
//! FACE_VISIBLE 查表），与历史上的逐面 `MeshMaker` 口径一致。
//!
//! ## 算法（0fps 切片扫描适配）
//!
//! 主扫描为 6 个方向（±X、±Y、±Z）各一次切片扫描，每方向含两类面：
//!
//! 1. **合并面**（solid/transp/force 6 面 + 斜坡实面 + 斜坡底/顶 Force 面）：
//!    逐层构建 2D mask，mask 值为面属性键（[`FaceKey`]）+ 全等旋转，
//!    然后 2D 贪心矩形合并。
//! 2. **斜坡斜面**：逐层构建"是否本 rot=0 斜坡"位图，
//!    沿 u 方向（东西向跨块）贪心合并成条带 quad。
//!
//! 全部 6 方向扫描完成后，再对 `CrossedPair` 做一次逐块扫描（4 片
//! 对角 quad 直接产出，不参与合并）。
//!
//! 斜坡约定：**仅支持 rot=0（基准朝北）**；非 0 旋转的斜坡按"全可见实心块"
//! 近似（6 面全生成），不产出斜面。
//!
//! ## 位宽与坐标
//!
//! 合并 quad 角点坐标仍在现有位宽内：x/y ≤ 127（7 bit）、z ≤ 511（9 bit
//! 半格）。顶点编码复用 [`VertexWord::encode`]，面字编码复用
//! [`FaceWord::encode`]，输出类型复用 [`Quad`]。
//!
//! ## 纹理平铺
//!
//! shader 的 texgen 投影用世界坐标 dot 积 + `fract`，合并大 quad 的角点
//! UV 自然跨多个纹理周期 → 纹理重复而非拉伸，shader 零修改。

use std::collections::VecDeque;

use crate::encode::{FaceWord, VertexWord, WORDS_PER_QUAD};
use crate::geom::{Face, Geom};
use crate::input::{
    ColorKind, GeoKind, Input, InputConfig, LightingKind, SelectorKind, SideTexrotKind, Tex2Kind,
    TexlerpKind,
};
use crate::mesh_types::{Aabb, MeshError, Quad};
use crate::tables::{self, FaceNormal};

// ---------------------------------------------------------------------------
// 几何分类（融合网格化器视角）
// ---------------------------------------------------------------------------

/// 体素的几何分类。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GeoClass {
    /// 空 / 不支持几何（as_wall/vheight 未实现）：视为空。
    Empty,
    /// Knockout：打洞体素，自身不生面，但遮挡邻居面。
    Knockout,
    /// 实心块。
    Solid,
    /// Transp：同 blocktype 互遮、异类型不遮。
    Transp(u8),
    /// Force：精致树叶，按 Solid 参与合并，但所有面恒可见（同类型邻居不剔除）。
    Force,
    /// 斜坡：floor=朝北高边，ceil=朝北低边；rot!=0 按全可见实心块近似。
    Slope { floor: bool, rot: u8 },
    /// CrossedPair：X 形植物，逐块产出 4 片对角 quad，不参与合并。
    CrossedPair,
}

/// 取体素的原始几何与旋转（per-voxel > per-blocktype > 无几何实心）。
fn geo_rot<C: InputConfig>(input: &Input<'_, C>, v_off: i32, bt: u8) -> (u8, u8) {
    if C::Geo::PER_VOXEL
        && let Some(g) = input.geo_voxel()
    {
        let b = g[v_off as usize];
        return (b & 15, (b >> 4) & 3);
    }
    if C::Geo::ANY
        && let Some(p) = input.geo_block_palette()
    {
        let b = p[bt as usize];
        return (b & 15, (b >> 4) & 3);
    }
    (Geom::Solid as u8, 0)
}

/// 从体素取几何分类。
fn classify_geo<C: InputConfig>(input: &Input<'_, C>, v_off: i32, bt: u8) -> GeoClass {
    let (geo, rot) = geo_rot(input, v_off, bt);
    match geo {
        g if g == Geom::Solid as u8 => GeoClass::Solid,
        g if g == Geom::Transp as u8 => GeoClass::Transp(bt),
        g if g == Geom::Force as u8 => GeoClass::Force,
        g if g == Geom::FloorSlopeNorthIsTop as u8 => GeoClass::Slope { floor: true, rot },
        g if g == Geom::CeilSlopeNorthIsBottom as u8 => GeoClass::Slope { floor: false, rot },
        g if g == Geom::CrossedPair as u8 => GeoClass::CrossedPair,
        g if g == Geom::Knockout as u8 => GeoClass::Knockout,
        _ => GeoClass::Empty,
    }
}

/// 面可见性判定（对齐 MeshMaker 的 FACE_VISIBLE 查表，侧面带旋转）。
pub fn face_visible(
    my_geo: u8,
    my_rot: u8,
    face: usize,
    n_geo: u8,
    n_rot: u8,
    n_face: usize,
) -> bool {
    let ftype = tables::FACE_TYPE[my_geo as usize][(face + my_rot as usize) & 3];
    let ntype = tables::FACE_TYPE[n_geo as usize][(n_face + n_rot as usize) & 3];
    (tables::FACE_VISIBLE[ftype as usize] >> (ntype as u8 + 5 - face as u8)) & (1 << face as u8)
        != 0
}

/// Up/Down 面无旋转，单独判定（对齐 MeshMaker 的 up/down 分支）。
fn face_visible_ud(my_geo: u8, face: usize, n_geo: u8) -> bool {
    let n_face = if face == Face::Up as usize {
        Face::Down as usize
    } else {
        Face::Up as usize
    };
    let ftype = tables::FACE_TYPE[my_geo as usize][face];
    let ntype = tables::FACE_TYPE[n_geo as usize][n_face];
    (tables::FACE_VISIBLE[ftype as usize] >> (ntype as u8 + 5 - face as u8)) & (1 << face as u8)
        != 0
}

// ---------------------------------------------------------------------------
// FaceKey：可合并面的属性键
// ---------------------------------------------------------------------------

/// 可合并面的属性键：同键面才可合并。
///
/// 包含面字全部字段 + mesh 索引 + 4 角点 AO + 4 角点 texlerp +
/// 几何旋转（不同 rot 不合并）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct FaceKey {
    tex1: u8,
    tex2: u8,
    color: u8,
    normal: u8,
    /// side_texrot 贡献（侧面）；emit 时按 stb 规则合成最终 facerot。
    facerot: u8,
    mesh: u8,
    ao: [u8; 4],
    texlerp: [u8; 4],
    /// 几何旋转（斜坡/斜坡近似全可见实心块才非 0）。
    rot: u8,
}

// ---------------------------------------------------------------------------
// 轴与方向常量
// ---------------------------------------------------------------------------

/// 扫描轴：X/Y/Z。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Axis {
    X = 0,
    Y = 1,
    Z = 2,
}

/// 扫描方向（正/负）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Side {
    /// 负方向面（West/South/Down）。
    Neg = 0,
    /// 正方向面（East/North/Up）。
    Pos = 1,
}

/// (axis, side) → 对应的 [`Face`] 枚举值。
const fn face_for(axis: Axis, side: Side) -> Face {
    match (axis, side) {
        (Axis::X, Side::Pos) => Face::East,
        (Axis::X, Side::Neg) => Face::West,
        (Axis::Y, Side::Pos) => Face::North,
        (Axis::Y, Side::Neg) => Face::South,
        (Axis::Z, Side::Pos) => Face::Up,
        (Axis::Z, Side::Neg) => Face::Down,
    }
}

/// (axis, side) → 对应的 [`FaceNormal`] 枚举值（轴对齐面法线 = 面方向）。
const fn normal_for(axis: Axis, side: Side) -> FaceNormal {
    match (axis, side) {
        (Axis::X, Side::Pos) => FaceNormal::E,
        (Axis::X, Side::Neg) => FaceNormal::W,
        (Axis::Y, Side::Pos) => FaceNormal::N,
        (Axis::Y, Side::Neg) => FaceNormal::S,
        (Axis::Z, Side::Pos) => FaceNormal::U,
        (Axis::Z, Side::Neg) => FaceNormal::D,
    }
}

// ---------------------------------------------------------------------------
// GreedyMesher（融合网格化器）
// ---------------------------------------------------------------------------

/// 统一网格化器：greedy 合并唯一通道。
///
/// 处理 `Geom::Solid` / `Geom::Transp` / `Geom::Force` /
/// `Geom::FloorSlopeNorthIsTop` / `Geom::CeilSlopeNorthIsBottom` 的全部可见面
/// （合并）；`Geom::CrossedPair` 逐块产出（不合并）；`Geom::Knockout`
/// 自身不生面但参与邻居遮挡判定。
pub struct GreedyMesher<'a, C: InputConfig> {
    input: Input<'a, C>,

    // 输入范围（低闭高开）
    x0: i32,
    y0: i32,
    z0: i32,
    x1: i32,
    y1: i32,
    z1: i32,

    // 数组步长
    x_stride: i32,
    y_stride: i32,

    // 全局坐标偏移
    pos_x: i32,
    pos_y: i32,
    pos_z: i32,

    default_mesh: usize,

    // ---- 拉取式状态机 ----
    cur_axis: u8, // 0=X, 1=Y, 2=Z
    cur_side: u8, // 0=Neg, 1=Pos
    cur_layer: i32,

    done: bool,

    // CrossedPair 逐块扫描游标（主扫描完成后进行）
    cp_x: i32,
    cp_y: i32,
    cp_z: i32,

    pending: VecDeque<Quad>,

    generated_bounds: Option<Aabb>,

    // mask 缓冲（复用避免逐层分配）
    mask: Vec<Option<FaceKey>>,
    // 斜坡斜面缓冲：(floor?, FaceKey)，仅 rot=0 斜坡
    slope_mask: Vec<Option<(bool, FaceKey)>>,
    mask_dims: (usize, usize),
}

impl<'a, C: InputConfig> GreedyMesher<'a, C> {
    /// 创建统一网格化器。`range` 低闭高开；x/y ≤ 127，z ≤ 255。
    pub fn new(
        input: Input<'a, C>,
        range: (i32, i32, i32, i32, i32, i32),
        x_stride: i32,
        y_stride: i32,
    ) -> Result<Self, MeshError> {
        let (x0, y0, z0, x1, y1, z1) = range;
        if x1 > 127 || y1 > 127 {
            return Err(MeshError::XyRangeExceeded);
        }
        if z1 > 255 {
            return Err(MeshError::ZRangeExceeded);
        }

        Ok(GreedyMesher {
            input,
            x0,
            y0,
            z0,
            x1,
            y1,
            z1,
            x_stride,
            y_stride,
            pos_x: 0,
            pos_y: 0,
            pos_z: 0,
            cp_x: x0,
            cp_y: y0,
            cp_z: z0,
            default_mesh: 0,
            cur_axis: 0,
            cur_side: 0,
            cur_layer: 0,
            done: false,
            pending: VecDeque::new(),
            generated_bounds: None,
            mask: Vec::new(),
            slope_mask: Vec::new(),
            mask_dims: (0, 0),
        })
    }

    /// 设置全局坐标（对应 C 的 `stbvox_set_mesh_coordinates`）。
    pub fn set_mesh_coordinates(&mut self, x: i32, y: i32, z: i32) {
        self.pos_x = x;
        self.pos_y = y;
        self.pos_z = z;
    }

    /// 设置默认输出 mesh（对应 C 的 `stbvox_set_default_mesh`）。
    pub fn set_default_mesh(&mut self, mesh: usize) {
        self.default_mesh = mesh;
    }

    /// transform 数据（对应 C 的 `stbvox_get_transform`）。
    pub fn transform(&self) -> [[f32; 3]; 3] {
        [
            [1.0, 1.0, 0.5],
            [self.pos_x as f32, self.pos_y as f32, self.pos_z as f32],
            [
                (self.pos_x & 255) as f32,
                (self.pos_y & 255) as f32,
                (self.pos_z & 255) as f32,
            ],
        ]
    }

    /// 已生成内容的真实全局包围盒（随 yield 累积）。
    pub fn bounds(&self) -> Option<Aabb> {
        self.generated_bounds
    }

    // -----------------------------------------------------------------------
    // 拉取式主入口
    // -----------------------------------------------------------------------

    /// 拉取下一个 quad。产出按 6 方向 × 逐层扫描顺序，随后 CrossedPair
    /// 逐块扫描；全部产完后返回 `None`。
    pub fn next_quad(&mut self) -> Option<Quad> {
        loop {
            if let Some(q) = self.pending.pop_front() {
                self.accumulate_bounds(&q);
                return Some(q);
            }
            if !self.advance_layer() && !self.advance_crossed_pair() {
                return None;
            }
        }
    }

    /// 一次性遍历所有产出 quad。
    pub fn for_each_quad(&mut self, mut f: impl FnMut(Quad)) {
        while let Some(q) = self.next_quad() {
            f(q);
        }
    }

    // -----------------------------------------------------------------------
    // 状态机：推进到下一层
    // -----------------------------------------------------------------------

    fn advance_layer(&mut self) -> bool {
        if self.done {
            return false;
        }

        loop {
            let axis = match self.cur_axis {
                0 => Axis::X,
                1 => Axis::Y,
                _ => Axis::Z,
            };
            let side = if self.cur_side == 0 {
                Side::Neg
            } else {
                Side::Pos
            };

            let (lo, hi) = self.axis_range(axis);

            if self.cur_layer < lo {
                self.cur_layer = lo;
            }

            if self.cur_layer < hi {
                let layer = self.cur_layer;
                self.cur_layer += 1;
                self.process_layer(axis, side, layer);
                if !self.pending.is_empty() {
                    return true;
                }
                continue;
            }

            self.cur_layer = 0;
            self.cur_side += 1;
            if self.cur_side > 1 {
                self.cur_side = 0;
                self.cur_axis += 1;
                if self.cur_axis > 2 {
                    self.done = true;
                    return false;
                }
            }
        }
    }

    fn axis_range(&self, axis: Axis) -> (i32, i32) {
        match axis {
            Axis::X => (self.x0, self.x1),
            Axis::Y => (self.y0, self.y1),
            Axis::Z => (self.z0, self.z1),
        }
    }

    // -----------------------------------------------------------------------
    // 层处理：build_mask + greedy_merge + 斜坡斜面合并
    // -----------------------------------------------------------------------

    fn process_layer(&mut self, axis: Axis, side: Side, layer: i32) {
        let (udim, vdim) = self.slice_dims(axis);
        let total = udim * vdim;

        self.mask.clear();
        self.mask.resize(total, None);
        self.slope_mask.clear();
        self.slope_mask.resize(total, None);
        self.mask_dims = (udim, vdim);

        self.build_mask(axis, side, layer);
        self.greedy_merge(axis, side, layer);
        self.merge_slope_diag(axis, side, layer);
    }

    fn slice_dims(&self, axis: Axis) -> (usize, usize) {
        match axis {
            Axis::X => ((self.y1 - self.y0) as usize, (self.z1 - self.z0) as usize),
            Axis::Y => ((self.x1 - self.x0) as usize, (self.z1 - self.z0) as usize),
            Axis::Z => ((self.x1 - self.x0) as usize, (self.y1 - self.y0) as usize),
        }
    }

    fn slice_to_world(&self, axis: Axis, layer: i32, u: i32, v: i32) -> (i32, i32, i32) {
        match axis {
            Axis::X => (layer, self.y0 + u, self.z0 + v),
            Axis::Y => (self.x0 + u, layer, self.z0 + v),
            Axis::Z => (self.x0 + u, self.y0 + v, layer),
        }
    }

    fn neighbor_offset(&self, v_off: i32, face: Face) -> i32 {
        match face {
            Face::East => v_off + self.x_stride,
            Face::West => v_off - self.x_stride,
            Face::North => v_off + self.y_stride,
            Face::South => v_off - self.y_stride,
            Face::Up => v_off + 1,
            Face::Down => v_off - 1,
        }
    }

    /// 邻居几何（供可见性查表；Transp 按 stb 规则转换）。
    ///
    /// `cur_transp` = 当前体素是 Transp：此时**任何**非空邻居都不遮挡它
    /// （异类型不遮；同类型邻居已在下方视为 Solid 互遮——但当前 Transp 查表
    /// 时 geo 已转 Solid，同 bt 邻居转 Solid 才会剔除）。
    fn neighbor_geo(&self, n_off: i32, cur_bt: u8, cur_transp: bool) -> (u8, u8) {
        let n_bt = self.input.blocktype[n_off as usize];
        if n_bt == 0 {
            return (Geom::Empty as u8, 0);
        }
        let (mut n_geo, n_rot) = geo_rot(&self.input, n_off, n_bt);
        if n_geo == Geom::Force as u8 {
            // Force 邻居是实体树叶：遮挡当前面，按 Solid 查表。
            n_geo = Geom::Solid as u8;
        } else if n_geo == Geom::Transp as u8 {
            n_geo = if n_bt == cur_bt {
                Geom::Solid as u8
            } else {
                Geom::Empty as u8
            };
        } else if cur_transp && n_bt != cur_bt {
            // 当前是 Transp：异类型实心邻居不遮挡（玻璃贴石头，石头面照画）
            n_geo = Geom::Empty as u8;
        }
        (n_geo, n_rot)
    }

    /// 构建当前层 mask（合并面 + 斜坡斜面）。
    fn build_mask(&mut self, axis: Axis, side: Side, layer: i32) {
        let (udim, vdim) = self.mask_dims;
        let face = face_for(axis, side) as usize;
        let normal = normal_for(axis, side) as u8;

        for v in 0..vdim {
            for u in 0..udim {
                let (x, y, z) = self.slice_to_world(axis, layer, u as i32, v as i32);
                let v_off = x * self.x_stride + y * self.y_stride + z;
                let cur_bt = self.input.blocktype[v_off as usize];
                if cur_bt == 0 {
                    continue;
                }
                let cls = classify_geo(&self.input, v_off, cur_bt);
                let n_off = self.neighbor_offset(v_off, Face::from_u8(face as u8));
                // 邻居在朝向本面一侧的面索引：E↔W N↔S U↔D
                let n_face = if face < 4 { (face + 2) & 3 } else { 9 - face };
                let cur_transp = matches!(cls, GeoClass::Transp(_));
                let (n_geo, n_rot) = self.neighbor_geo(n_off, cur_bt, cur_transp);

                match cls {
                    GeoClass::Solid | GeoClass::Transp(_) | GeoClass::Force => {
                        // stb 口径：Transp/Force 查表时按 Solid 对待——
                        // Transp 剔除靠"同 bt 邻居转 Solid"（neighbor_geo 已转换）；
                        // Force 的 FACE_TYPE 全 Force（恒可见），转 Solid 后得
                        // "全 Solid vs 邻居"查表，同样恒可见；两者邻居遮挡语义一致。
                        let (mut geo, rot) = geo_rot(&self.input, v_off, cur_bt);
                        if geo == Geom::Transp as u8 || geo == Geom::Force as u8 {
                            geo = Geom::Solid as u8;
                        }
                        let visible = if face < 4 {
                            face_visible(geo, rot, face, n_geo, n_rot, n_face)
                        } else {
                            face_visible_ud(geo, face, n_geo)
                        };
                        if visible {
                            let key = self.compute_face_key(
                                Face::from_u8(face as u8),
                                normal,
                                v_off,
                                cur_bt,
                                0,
                            );
                            self.mask[v * udim + u] = Some(key);
                        }
                    }
                    GeoClass::Slope { floor, rot } => {
                        if rot != 0 {
                            // 非 0 旋转：按全可见实心块近似
                            let n_bt = self.input.blocktype[n_off as usize];
                            let (n_g, _) = geo_rot(&self.input, n_off, n_bt);
                            let occluded = n_bt != 0
                                && (n_g == Geom::Solid as u8
                                    || (n_g == Geom::Transp as u8 && n_bt == cur_bt));
                            if !occluded {
                                let key = self.compute_face_key(
                                    Face::from_u8(face as u8),
                                    normal,
                                    v_off,
                                    cur_bt,
                                    rot,
                                );
                                self.mask[v * udim + u] = Some(key);
                            }
                            continue;
                        }
                        let geo = if floor {
                            Geom::FloorSlopeNorthIsTop as u8
                        } else {
                            Geom::CeilSlopeNorthIsBottom as u8
                        };
                        let ftype = tables::FACE_TYPE[geo as usize][face];
                        // 斜坡三类面分别处理：
                        //  - FaceType::Force = 斜面（floor 在 Up(4)、ceil 在 Down(5)），
                        //    进 slope_mask 沿 u 条带合并；
                        //  - FaceType::Diag* = E/W 三角侧面，**不是**整格正方形，
                        //    逐块产出退化三角叶片（不可合并）；
                        //  - FaceType::Solid/None = N 直立面、底/顶实面，进 mask 贪心合并。
                        let is_slope_diag = ftype == crate::geom::FaceType::Force;
                        let is_side_diag = matches!(
                            ftype,
                            crate::geom::FaceType::Diag012
                                | crate::geom::FaceType::Diag023
                                | crate::geom::FaceType::Diag013
                                | crate::geom::FaceType::Diag123
                        );
                        let visible = if face < 4 {
                            face_visible(geo, 0, face, n_geo, n_rot, n_face)
                        } else {
                            face_visible_ud(geo, face, n_geo)
                        };
                        if !visible {
                            continue;
                        }
                        if is_slope_diag {
                            // 斜面只在规范方向产出，避免跨扫描方向重复生成：
                            // floor(Force 在 face=4=Up)→ axis=Z/Pos；
                            // ceil(Force 在 face=5=Down)→ axis=Z/Neg。
                            let canonical = if floor {
                                axis == Axis::Z && side == Side::Pos
                            } else {
                                axis == Axis::Z && side == Side::Neg
                            };
                            if canonical {
                                let key = self.compute_face_key(
                                    Face::from_u8(face as u8),
                                    normal,
                                    v_off,
                                    cur_bt,
                                    0,
                                );
                                self.slope_mask[v * udim + u] = Some((floor, key));
                            }
                            // 非规范方向的 Force 面：跳过（不产面），等规范方向处理。
                            continue;
                        }
                        if is_side_diag {
                            // E/W 三角侧面：逐块产出退化三角叶片（不是整格正方形，
                            // 不参与合并）。
                            let key = self.compute_face_key(
                                Face::from_u8(face as u8),
                                normal,
                                v_off,
                                cur_bt,
                                0,
                            );
                            self.emit_slope_side(axis, side, layer, u as i32, v as i32, floor, &key);
                            continue;
                        }
                        let key = self.compute_face_key(
                            Face::from_u8(face as u8),
                            normal,
                            v_off,
                            cur_bt,
                            0,
                        );
                        self.mask[v * udim + u] = Some(key);
                    }
                    _ => {} // Empty / Knockout / CrossedPair：主扫描不生面
                }
            }
        }
    }

    /// 计算面属性键。
    fn compute_face_key(
        &self,
        face: Face,
        normal: u8,
        v_off: i32,
        cur_bt: u8,
        rot: u8,
    ) -> FaceKey {
        let cur = v_off as usize;
        let bt_face = tables::ROTATE_FACE[face as usize][rot as usize];

        let tex1 = self.input.resolve_tex1(cur_bt, bt_face) as u8;

        let tex2 = if C::Tex2::FLAGS == 0 {
            0
        } else {
            self.input.resolve_tex2(cur, cur_bt, bt_face) as u8
        };

        let color = if C::Color::FLAGS == 0 {
            0
        } else {
            self.input.resolve_color(cur, cur_bt, bt_face) as u8
        };

        let facerot = if C::SideTexrot::ANY && (face as u8) <= Face::South as u8 {
            self.input.resolve_facerot(face, cur, bt_face, 0) as u8
        } else {
            0
        };

        let mesh = if C::Selector::ANY {
            self.input.resolve_selector(cur, cur_bt, self.default_mesh) as u8
        } else {
            self.default_mesh as u8
        };

        let ao = self.compute_ao(face, v_off);
        let texlerp = self.compute_texlerp(face, rot, v_off);

        FaceKey {
            tex1,
            tex2,
            color,
            normal,
            facerot,
            mesh,
            ao,
            texlerp,
            rot,
        }
    }

    /// 计算面 4 角点的 texlerp 值（3 bit each）。
    ///
    /// 对应 stb 的 texlerp 解析链（裁剪后）：block_texlerp / block_texlerp_face /
    /// texlerp(per-voxel) / 默认 7。优先级 B > F > V > 默认。
    fn compute_texlerp(&self, face: Face, rot: u8, v_off: i32) -> [u8; 4] {
        if C::Texlerp::FLAGS != 0 {
            let cur = v_off as usize;
            let cur_bt = self.input.blocktype[cur];
            if let Some(t) = self.input.texlerp.block {
                return [t[cur_bt as usize]; 4];
            }
            if let Some(t) = self.input.texlerp.block_face {
                let bt_face = tables::ROTATE_FACE[face as usize][rot as usize];
                return [t[cur_bt as usize][bt_face as usize]; 4];
            }
            if let Some(t) = self.input.texlerp.voxel {
                let facelerp = (t[cur] >> tables::FACE_LERP[face as usize]) & 3;
                if facelerp == 3 {
                    // use_vert：v0.1 无 texlerp_vert3，走 vert_lerp_for_simple 分支
                    let mut out = [0u8; 4];
                    for (i, slot) in out.iter_mut().enumerate() {
                        let off = self.cube_vertex_offset(face as usize, i);
                        *slot =
                            tables::VERT_LERP_FOR_SIMPLE[(t[(v_off + off) as usize] >> 6) as usize];
                    }
                    return out;
                }
                return [tables::VERT_LERP_FOR_FACE_LERP[facelerp as usize]; 4];
            }
        }
        // 默认：完全不混合 tex2
        [7u8; 4]
    }

    /// 计算面 4 角点的 AO 值（6 bit each）。
    fn compute_ao(&self, face: Face, v_off: i32) -> [u8; 4] {
        if let (true, Some(lighting)) = (C::Lighting::ON, self.input.lighting) {
            let fi = face as usize;
            if lighting.at_vertices {
                let mut a = [0u8; 4];
                for (i, slot) in a.iter_mut().enumerate() {
                    let off = self.cube_vertex_offset(fi, i);
                    *slot = lighting.voxel[(v_off + off) as usize] & 63;
                }
                a
            } else {
                let mut a = [0u8; 4];
                for (i, slot) in a.iter_mut().enumerate() {
                    let vamb_base = v_off as usize + self.cube_vertex_offset(fi, i) as usize;
                    let total: u32 = self
                        .vertex_gather_offsets(fi)
                        .iter()
                        .map(|&o| lighting.voxel[(vamb_base as i32 + o) as usize] as u32)
                        .sum();
                    *slot = ((total + 2) >> 4) as u8;
                }
                a
            }
        } else {
            [63u8; 4]
        }
    }

    fn cube_vertex_offset(&self, face: usize, vert: usize) -> i32 {
        let vec = tables::VERTEX_VECTOR[face][vert];
        vec[0] as i32 * self.x_stride + vec[1] as i32 * self.y_stride + vec[2] as i32
    }

    fn vertex_gather_offsets(&self, face: usize) -> [i32; 4] {
        let mut out = [0i32; 4];
        for (i, slot) in out.iter_mut().enumerate() {
            let vec = tables::VERTEX_VECTOR[face][i];
            *slot = (vec[0] as i32 - 1) * self.x_stride
                + (vec[1] as i32 - 1) * self.y_stride
                + (vec[2] as i32 - 1);
        }
        out
    }

    // -----------------------------------------------------------------------
    // 2D 贪心合并（轴对齐面）
    // -----------------------------------------------------------------------

    fn greedy_merge(&mut self, axis: Axis, side: Side, layer: i32) {
        let (udim, vdim) = self.mask_dims;

        for v in 0..vdim {
            for u in 0..udim {
                let idx = v * udim + u;
                if self.mask[idx].is_none() {
                    continue;
                }
                let key = self.mask[idx].unwrap();

                let mut w = 1usize;
                while u + w < udim && self.mask[v * udim + u + w] == Some(key) {
                    w += 1;
                }

                let mut h = 1usize;
                'outer: while v + h < vdim {
                    for du in 0..w {
                        if self.mask[(v + h) * udim + u + du] != Some(key) {
                            break 'outer;
                        }
                    }
                    h += 1;
                }

                for dv in 0..h {
                    for du in 0..w {
                        self.mask[(v + dv) * udim + u + du] = None;
                    }
                }

                self.emit_merged_quad(axis, side, layer, u as i32, v as i32, w, h, &key);
            }
        }
    }

    // -----------------------------------------------------------------------
    // 斜坡斜面合并（沿 u 方向条带合并）
    // -----------------------------------------------------------------------

    fn merge_slope_diag(&mut self, axis: Axis, side: Side, layer: i32) {
        let (udim, vdim) = self.mask_dims;

        for v in 0..vdim {
            let mut u = 0usize;
            while u < udim {
                let idx = v * udim + u;
                if self.slope_mask[idx].is_none() {
                    u += 1;
                    continue;
                }
                let (floor, key) = self.slope_mask[idx].unwrap();
                let mut w = 1usize;
                while u + w < udim {
                    match self.slope_mask[v * udim + u + w] {
                        Some((f2, k2)) if f2 == floor && k2 == key => w += 1,
                        _ => break,
                    }
                }
                for du in 0..w {
                    self.slope_mask[v * udim + u + du] = None;
                }
                self.emit_slope_diag(axis, side, layer, u as i32, v as i32, w, floor, &key);
                u += w;
            }
        }
    }

    // -----------------------------------------------------------------------
    // 轴对齐合并 quad 编码
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn emit_merged_quad(
        &mut self,
        axis: Axis,
        side: Side,
        layer: i32,
        u: i32,
        v: i32,
        w: usize,
        h: usize,
        key: &FaceKey,
    ) {
        let (w_i32, h_i32) = (w as i32, h as i32);
        let face = face_for(axis, side);

        #[rustfmt::skip]
        let corners: [(i32, i32); 4] = match face {
            Face::East => [(u, v + h_i32), (u + w_i32, v + h_i32), (u + w_i32, v), (u, v)],
            Face::North => [(u + w_i32, v + h_i32), (u, v + h_i32), (u, v), (u + w_i32, v)],
            Face::West => [(u + w_i32, v + h_i32), (u, v + h_i32), (u, v), (u + w_i32, v)],
            Face::South => [(u, v + h_i32), (u + w_i32, v + h_i32), (u + w_i32, v), (u, v)],
            Face::Up => [(u, v + h_i32), (u + w_i32, v + h_i32), (u + w_i32, v), (u, v)],
            Face::Down => [(u, v), (u + w_i32, v), (u + w_i32, v + h_i32), (u, v + h_i32)],
        };

        // stb 几何路径 facerot：up 面 = rot，down 面 = (-rot)&3，侧面 = side_texrot。
        let facerot = match face {
            Face::Up => key.rot as u32,
            Face::Down => ((4u8.wrapping_sub(key.rot)) & 3) as u32,
            _ => key.facerot as u32,
        };

        let face_data = FaceWord::encode(
            key.tex1 as u32,
            key.tex2 as u32,
            key.color as u32,
            key.normal as u32,
            facerot,
        );

        let mut words = [face_data.0; WORDS_PER_QUAD];
        for (i, &(cu, cv)) in corners.iter().enumerate() {
            let (wx, wy, wz) = self.quad_corner_world(axis, side, layer, cu, cv);
            let ao = key.ao[i] as u32;
            let vw = VertexWord::encode(wx as u32, wy as u32, (wz as u32) << 1, ao, key.texlerp[i] as u32);
            words[i * 2] = vw.0;
        }

        let quad = Quad {
            mesh: key.mesh,
            words,
        };
        self.pending.push_back(quad);
    }

    fn quad_corner_world(
        &self,
        axis: Axis,
        side: Side,
        layer: i32,
        cu: i32,
        cv: i32,
    ) -> (i32, i32, i32) {
        let (x, y, z) = self.slice_to_world(axis, layer, cu, cv);
        match (axis, side) {
            (Axis::X, Side::Pos) => (x + 1, y, z),
            (Axis::X, Side::Neg) => (x, y, z),
            (Axis::Y, Side::Pos) => (x, y + 1, z),
            (Axis::Y, Side::Neg) => (x, y, z),
            (Axis::Z, Side::Pos) => (x, y, z + 1),
            (Axis::Z, Side::Neg) => (x, y, z),
        }
    }

    // -----------------------------------------------------------------------
    // 斜坡斜面 quad 编码（rot=0，沿 u=东西向合并 w 格）
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn emit_slope_diag(
        &mut self,
        axis: Axis,
        _side: Side,
        layer: i32,
        u: i32,
        v: i32,
        w: usize,
        floor: bool,
        key: &FaceKey,
    ) {
        let (x, y, z) = self.slice_to_world(axis, layer, u, v);

        // 斜面 4 角点（rot=0，u=东西向扩展 w 格）：
        // floor: 北高南低 (x,y+1,z+1)(x+w,y+1,z+1)(x+w,y,z)(x,y,z)
        // ceil:  北低南高 (x+w,y+1,z)(x,y+1,z)(x,y,z+1)(x+w,y,z+1)
        let xw = x + w as i32;
        let corners: [(u32, u32, u32); 4] = if floor {
            [
                (x as u32, (y + 1) as u32, (z + 1) as u32),
                (xw as u32, (y + 1) as u32, (z + 1) as u32),
                (xw as u32, y as u32, z as u32),
                (x as u32, y as u32, z as u32),
            ]
        } else {
            [
                (xw as u32, (y + 1) as u32, z as u32),
                (x as u32, (y + 1) as u32, z as u32),
                (x as u32, y as u32, (z + 1) as u32),
                (xw as u32, y as u32, (z + 1) as u32),
            ]
        };

        // 斜面法线：stb FLOOR_SLOPE_FOR_ROT[0]=Su（南+上），CEIL_SLOPE_FOR_ROT[0]=Sd（南+下）。
        let normal = if floor {
            FaceNormal::Su as u32
        } else {
            FaceNormal::Sd as u32
        };
        // 斜面 facerot：floor up 路径 = rot(=0)；ceil down 路径 = (-rot)&3(=0)
        let face_data = FaceWord::encode(
            key.tex1 as u32,
            key.tex2 as u32,
            key.color as u32,
            normal,
            0,
        );

        let mut words = [face_data.0; WORDS_PER_QUAD];
        for (i, &(cx, cy, cz)) in corners.iter().enumerate() {
            let ao = key.ao[i] as u32;
            let vw = VertexWord::encode(cx, cy, cz << 1, ao, key.texlerp[i] as u32);
            words[i * 2] = vw.0;
        }

        let quad = Quad {
            mesh: key.mesh,
            words,
        };
        self.pending.push_back(quad);
    }

    // -----------------------------------------------------------------------
    // 斜坡 E/W 三角侧面（Diag*，rot=0，逐块产出退化三角叶片）
    // -----------------------------------------------------------------------

    /// 产出斜坡的 E/W 三角侧面：把整格正方形的两个角点塌缩成同一顶点，
    /// 形成一个三角形叶片（两三角共一斜边，其一退化为点）。顺序与
    /// [`emit_merged_quad`] 的 E/W 面一致，仅按斜坡方向塌缩对应角点。
    ///
    /// 斜坡约定（rot=0，朝北为高边）：
    /// - floor：E 面塌缩南边缘（南低北高），W 面塌缩南边缘；
    /// - ceil ：E 面塌缩北边缘（北低南高），W 面塌缩北边缘。
    #[allow(clippy::too_many_arguments)]
    fn emit_slope_side(
        &mut self,
        axis: Axis,
        side: Side,
        layer: i32,
        u: i32,
        v: i32,
        floor: bool,
        key: &FaceKey,
    ) {
        let face = face_for(axis, side);
        let (x0, y0, z0) = self.slice_to_world(axis, layer, u, v);
        let east = matches!(face, Face::East);
        let xf = if east { x0 + 1 } else { x0 };

        // 4 个候选角点（世界坐标）：
        let n_up = (xf, y0 + 1, z0 + 1); // 北上
        let n_dn = (xf, y0 + 1, z0);     // 北下
        let s_up = (xf, y0, z0 + 1);     // 南上
        let s_dn = (xf, y0, z0);         // 南下

        // 斜坡 E/W 三角侧面（rot=0 朝北为高边）。把"低边"两角塌缩成一点，
        // 侧面退化为三角叶片：floor 南低 → 塌南（两南角取 s_dn）；ceil 北低 → 塌北（两北角取 n_dn）。
        // 绕序对齐实心方块同法线面的"屏幕正面"（cull-Front 口径：E 叉积 -x、W 叉积 +x），
        // 否则面片反向被剔除。四分支顺序经脚本穷举叉积验证（build/cross_check）。
        let corners: [(i32, i32, i32); 4] = match (east, floor) {
            (true, true) => [s_dn, n_up, n_dn, s_dn],  // E floor：塌南，v0==v3
            (true, false) => [s_up, n_dn, n_dn, s_dn], // E ceil ：塌北，v1==v2
            (false, true) => [n_dn, n_up, s_dn, s_dn], // W floor：塌南，v2==v3
            (false, false) => [n_dn, s_up, s_dn, n_dn],// W ceil ：塌北，v0==v3
        };
        // 转 u32（z 在编码时按半格精度 <<1）。
        let corners = corners.map(|(cx, cy, cz)| (cx as u32, cy as u32, cz as u32));

        let face_data = FaceWord::encode(
            key.tex1 as u32,
            key.tex2 as u32,
            key.color as u32,
            key.normal as u32,
            key.facerot as u32,
        );

        let mut words = [face_data.0; WORDS_PER_QUAD];
        for (i, &(cx, cy, cz)) in corners.iter().enumerate() {
            let ao = key.ao[i] as u32;
            let vw = VertexWord::encode(cx, cy, cz << 1, ao, key.texlerp[i] as u32);
            words[i * 2] = vw.0;
        }

        let quad = Quad {
            mesh: key.mesh,
            words,
        };
        self.pending.push_back(quad);
    }

    // -----------------------------------------------------------------------
    // CrossedPair 逐块产出（主扫描完成后进行，不参与合并）
    // -----------------------------------------------------------------------

    /// 推进 CrossedPair 扫描游标，产出下一个 CrossedPair 体素的 4 片 quad。
    /// 全部扫完返回 `false`。
    fn advance_crossed_pair(&mut self) -> bool {
        while self.cp_x < self.x1 {
            while self.cp_y < self.y1 {
                while self.cp_z < self.z1 {
                    let (x, y, z) = (self.cp_x, self.cp_y, self.cp_z);
                    self.cp_z += 1;
                    let v_off = x * self.x_stride + y * self.y_stride + z;
                    let bt = self.input.blocktype[v_off as usize];
                    if bt != 0
                        && matches!(classify_geo(&self.input, v_off, bt), GeoClass::CrossedPair)
                    {
                        self.emit_crossed_pair(x, y, z, v_off, bt);
                        return true;
                    }
                }
                self.cp_z = self.z0;
                self.cp_y += 1;
            }
            self.cp_y = self.y0;
            self.cp_x += 1;
        }
        false
    }

    /// 产出单个 CrossedPair 体素的 4 片对角 quad（对齐 stb 法线顺序 N/S/E/W）。
    fn emit_crossed_pair(&mut self, x: i32, y: i32, z: i32, v_off: i32, bt: u8) {
        let mesh = if C::Selector::ANY {
            self.input
                .resolve_selector(v_off as usize, bt, self.default_mesh) as u8
        } else {
            self.default_mesh as u8
        };
        let basevert = VertexWord::encode(x as u32, y as u32, (z as u32) << 1, 0, 0);

        const SPEC: [(Face, FaceNormal); 4] = [
            (Face::North, FaceNormal::NeUCross),
            (Face::South, FaceNormal::SwUCross),
            (Face::East, FaceNormal::SeUCross),
            (Face::West, FaceNormal::NwUCross),
        ];
        for (face, normal) in SPEC {
            let key = self.compute_face_key(face, normal as u8, v_off, bt, 0);
            let face_data = FaceWord::encode(
                key.tex1 as u32,
                key.tex2 as u32,
                key.color as u32,
                normal as u32,
                key.facerot as u32,
            );
            let mut words = [face_data.0; WORDS_PER_QUAD];
            for i in 0..4 {
                let v = basevert
                    .add(tables::VMESH_CROSSED_PAIR[face as usize][i])
                    .0 + ((key.ao[i] as u32) << 23)
                    + ((key.texlerp[i] as u32) << 29);
                words[i * 2] = v;
            }
            self.pending.push_back(Quad { mesh, words });
        }
    }

    // -----------------------------------------------------------------------
    // Bounds 累积
    // -----------------------------------------------------------------------

    fn accumulate_bounds(&mut self, q: &Quad) {
        let off = [self.pos_x as f32, self.pos_y as f32, self.pos_z as f32];
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for i in 0..4 {
            let w = VertexWord(q.words[i * 2]);
            let p = [w.x() as f32, w.y() as f32, (w.z() >> 1) as f32];
            for k in 0..3 {
                lo[k] = lo[k].min(p[k] + off[k]);
                hi[k] = hi[k].max(p[k] + off[k]);
            }
        }
        match &mut self.generated_bounds {
            Some(b) => {
                for k in 0..3 {
                    b.min[k] = b.min[k].min(lo[k]);
                    b.max[k] = b.max[k].max(hi[k]);
                }
            }
            g => *g = Some(Aabb { min: lo, max: hi }),
        }
    }
}

// ---------------------------------------------------------------------------
// 测试
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::FaceWord;
    use crate::geom::Geom;
    use crate::input::{GeoSource, Input};

    /// 构造含 halo 的测试世界：全 Solid 立方体。
    fn solid_world(
        x0: i32,
        y0: i32,
        z0: i32,
        x1: i32,
        y1: i32,
        z1: i32,
        bt: u8,
    ) -> (Vec<u8>, Vec<u8>, i32, i32) {
        let xs = (z1 - z0) + 2;
        let ys = ((z1 - z0) + 2) * ((x1 - x0) + 2);
        let len = (xs * ys * ((y1 - y0) + 2)) as usize;
        let mut bt_arr = vec![0u8; len];
        let mut geo_arr = vec![0u8; len];
        for x in x0..x1 {
            for y in y0..y1 {
                for z in z0..z1 {
                    let i = (x * xs + y * ys + z) as usize;
                    bt_arr[i] = bt;
                    geo_arr[i] = Geom::Solid as u8;
                }
            }
        }
        (bt_arr, geo_arr, xs, ys)
    }

    fn collect_quads(gm: &mut GreedyMesher<'_, impl InputConfig>) -> Vec<Quad> {
        let mut out = Vec::new();
        gm.for_each_quad(|q| out.push(q));
        out
    }

    fn quad_face(q: &Quad) -> FaceWord {
        FaceWord(q.words[7])
    }

    #[test]
    fn single_cube_produces_6_quads() {
        let (bt, geo, xs, ys) = solid_world(1, 1, 1, 2, 2, 2, 1);
        let input = Input {
            blocktype: &bt,
            geo: GeoSource::Voxel(&geo),
            ..Input::new(&bt)
        };
        let mut gm = GreedyMesher::new(input, (1, 1, 1, 2, 2, 2), xs, ys).unwrap();
        assert_eq!(collect_quads(&mut gm).len(), 6);
    }

    #[test]
    fn cube_3x3x3_merges_to_6_quads() {
        let (bt, geo, xs, ys) = solid_world(1, 1, 1, 4, 4, 4, 1);
        let input = Input {
            blocktype: &bt,
            geo: GeoSource::Voxel(&geo),
            ..Input::new(&bt)
        };
        let mut gm = GreedyMesher::new(input, (1, 1, 1, 4, 4, 4), xs, ys).unwrap();
        assert_eq!(collect_quads(&mut gm).len(), 6);
    }

    #[test]
    fn transp_same_type_merges() {
        let (bt, mut geo, xs, ys) = solid_world(1, 1, 1, 3, 2, 2, 5);
        for v in geo.iter_mut() {
            if *v == Geom::Solid as u8 {
                *v = Geom::Transp as u8;
            }
        }
        let input = Input {
            blocktype: &bt,
            geo: GeoSource::Voxel(&geo),
            ..Input::new(&bt)
        };
        let mut gm = GreedyMesher::new(input, (1, 1, 1, 3, 2, 2), xs, ys).unwrap();
        // 2×1×1 同类型 Transp：共享面剔除 → 6 面各 1 quad
        assert_eq!(collect_quads(&mut gm).len(), 6);
    }

    #[test]
    fn transp_diff_type_not_culled() {
        let xs = 4i32;
        let ys = 4 * 4;
        let len = (xs * ys * 4) as usize;
        let mut bt = vec![0u8; len];
        let mut geo = vec![0u8; len];
        let i1 = (xs + ys + 1) as usize;
        bt[i1] = 5;
        geo[i1] = Geom::Transp as u8;
        let i2 = (2 * xs + ys + 1) as usize;
        bt[i2] = 1;
        geo[i2] = Geom::Solid as u8;
        let input = Input {
            blocktype: &bt,
            geo: GeoSource::Voxel(&geo),
            ..Input::new(&bt)
        };
        let mut gm = GreedyMesher::new(input, (1, 1, 1, 3, 2, 2), xs, ys).unwrap();
        // Transp 6 面 + Solid 6 面（共享面不剔除）
        assert_eq!(collect_quads(&mut gm).len(), 12);
    }

    #[test]
    fn floor_slope_diag_merges_along_x() {
        let xs = 4i32;
        let ys = 4 * 5;
        let len = (xs * ys * 5) as usize;
        let mut bt = vec![0u8; len];
        let mut geo = vec![0u8; len];
        for x in 1..=3 {
            let i = (x * xs + ys + 1) as usize;
            bt[i] = 1;
            geo[i] = Geom::FloorSlopeNorthIsTop as u8;
        }
        let input = Input {
            blocktype: &bt,
            geo: GeoSource::Voxel(&geo),
            ..Input::new(&bt)
        };
        let mut gm = GreedyMesher::new(input, (1, 1, 1, 4, 2, 2), xs, ys).unwrap();
        let quads = collect_quads(&mut gm);
        let diag = quads
            .iter()
            .filter(|q| quad_face(q).normal() == FaceNormal::Su as u32)
            .count();
        assert_eq!(diag, 1, "3 个并排斜坡的斜面应合并为 1");
        // 斜面 1 + Up 1 + Down 1 + W 1 + E 1 = 5
        assert_eq!(quads.len(), 5);
    }

    #[test]
    fn floor_slope_side_faces_are_degenerate_triangles() {
        // 单个 rot=0 地板斜坡：E/W 侧面必须是塌缩的三角叶片，而非整格正方形。
        let xs = 4i32;
        let ys = 4 * 4;
        let len = (xs * ys * 4) as usize;
        let mut bt = vec![0u8; len];
        let mut geo = vec![0u8; len];
        let i = (2 * xs + 2 * ys + 1) as usize; // 体素 (2,2,1)，四周留空
        bt[i] = 1;
        geo[i] = Geom::FloorSlopeNorthIsTop as u8;
        let input = Input {
            blocktype: &bt,
            geo: GeoSource::Voxel(&geo),
            ..Input::new(&bt)
        };
        // 含 halo 扫描：range 比体素大 1 圈，避免空气邻居剔除边缘面。
        let mut gm = GreedyMesher::new(input, (1, 1, 0, 4, 4, 3), xs, ys).unwrap();
        let quads = collect_quads(&mut gm);

        let vert = |q: &Quad, k: usize| {
            let w = crate::encode::VertexWord(q.words[k * 2]);
            (w.x() as i32, w.y() as i32, w.z() as i32)
        };
        // 叉积法线（v1-v0)×(v2-v0)，退化时回退 (v2-v0)×(v3-v0)。
        let cross = |q: &Quad| {
            let v: Vec<_> = (0..4).map(|k| vert(q, k)).collect();
            let sub = |a: (i32, i32, i32), b: (i32, i32, i32)| [a.0 - b.0, a.1 - b.1, a.2 - b.2];
            let cr = |u: [i32; 3], w: [i32; 3]| {
                [
                    u[1] * w[2] - u[2] * w[1],
                    u[2] * w[0] - u[0] * w[2],
                    u[0] * w[1] - u[1] * w[0],
                ]
            };
            let mut n = cr(sub(v[1], v[0]), sub(v[2], v[0]));
            if n == [0, 0, 0] {
                n = cr(sub(v[2], v[0]), sub(v[3], v[0]));
            }
            (v, n)
        };

        // floor 斜坡：北高南低。East/West 侧面南边缘塌缩成三角叶片。绕序须与
        // 实心方块同法线面的"屏幕正面"一致（cull-Front：E 叉积 -x、W +x），
        // 否则面片反向被剔除（用户报告"E/W 两个面都反了"）。
        for &(want_normal, want_sign) in
            &[(FaceNormal::E as u32, -1i32), (FaceNormal::W as u32, 1i32)]
        {
            let q = quads
                .iter()
                .find(|q| quad_face(q).normal() == want_normal)
                .unwrap_or_else(|| panic!("应有法线 {want_normal} 的斜坡侧面"));
            let (v, n) = cross(q);
            // 侧面 4 顶点 x 恒定（E/W 面）。
            assert!(v.iter().all(|p| p.0 == v[0].0), "E/W 侧面 x 应恒定");
            // 塌缩后只剩 3 个不同顶点 = 三角形。
            let mut uniq = v.clone();
            uniq.sort();
            uniq.dedup();
            assert_eq!(uniq.len(), 3, "斜坡侧面应为 3 顶点三角，实际 {v:?}");
            // 叉积须与实心方块同法线面同向（E=-x / W=+x），否则面片反向被剔除。
            assert_eq!(
                n[0].signum(),
                want_sign,
                "法线 {want_normal} 的斜坡侧面绕序方向错误（cross={n:?}）"
            );
        }
    }

    #[test]
    fn ceil_slope_single() {
        let xs = 4i32;
        let ys = 4 * 4;
        let len = (xs * ys * 4) as usize;
        let mut bt = vec![0u8; len];
        let mut geo = vec![0u8; len];
        let i = (xs + ys + 1) as usize;
        bt[i] = 1;
        geo[i] = Geom::CeilSlopeNorthIsBottom as u8;
        let input = Input {
            blocktype: &bt,
            geo: GeoSource::Voxel(&geo),
            ..Input::new(&bt)
        };
        let mut gm = GreedyMesher::new(input, (1, 1, 1, 2, 2, 2), xs, ys).unwrap();
        let quads = collect_quads(&mut gm);
        assert!(quads
            .iter()
            .any(|q| quad_face(q).normal() == FaceNormal::Sd as u32));
        // Sd 斜面 + E + W + Up + Down = 5
        assert_eq!(quads.len(), 5);
    }

    #[test]
    fn empty_world_produces_0_quads() {
        let bt = vec![0u8; 64];
        let geo = vec![0u8; 64];
        let input = Input {
            blocktype: &bt,
            geo: GeoSource::Voxel(&geo),
            ..Input::new(&bt)
        };
        let mut gm = GreedyMesher::new(input, (1, 1, 1, 2, 2, 2), 4, 16).unwrap();
        assert_eq!(collect_quads(&mut gm).len(), 0);
    }

    #[test]
    fn bounds_accumulate_correctly() {
        let (bt, geo, xs, ys) = solid_world(1, 1, 1, 3, 3, 3, 1);
        let input = Input {
            blocktype: &bt,
            geo: GeoSource::Voxel(&geo),
            ..Input::new(&bt)
        };
        let mut gm = GreedyMesher::new(input, (1, 1, 1, 3, 3, 3), xs, ys).unwrap();
        let _ = collect_quads(&mut gm);
        let b = gm.bounds().unwrap();
        assert_eq!(b.min, [1.0, 1.0, 1.0]);
        assert_eq!(b.max, [3.0, 3.0, 3.0]);
    }
}
