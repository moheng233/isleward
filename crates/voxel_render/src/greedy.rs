//! 贪婪网格合并器：对 `Geom::Solid` 面做切片扫描 + 2D 贪心矩形合并。
//!
//! 独立于逐面 `MeshMaker`，两者并存。仅处理 `Geom::Solid`；
//! Transp/Force/slab/slope/crossed_pair/knockout 全部跳过（视为空），
//! 由调用方用 `MeshMaker` 单独处理。
//!
//! ## 算法（0fps 切片扫描适配）
//!
//! 6 个方向（±X、±Y、±Z）各做一次切片扫描。每个方向逐层构建 2D 可见面
//! mask，mask 值为面属性键（[`FaceKey`]）：tex1/tex2/color/normal/facerot/
//! mesh/AO 全等才可合并。然后在 mask 上做 2D 贪心矩形合并——找未处理格、
//! 沿 u 扩展宽度、沿 v 扩展高度、产出合并 quad。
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
//!
//! ## 拉取式状态机
//!
//! 与 `MeshMaker` 对齐的 `next_quad`/`for_each_quad` 接口。以**层**为粒度
//! 推进：`next_quad` 先从 `pending` 弹出，空则推进到下一层做
//! build_mask + greedy_merge 填充 `pending`。"拉到一半停下再继续"产出
//! 序列逐字一致。

use std::collections::VecDeque;

use crate::encode::{FaceWord, VertexWord, WORDS_PER_QUAD};
use crate::geom::{Face, Geom};
use crate::input::{
    ColorKind, GeoKind, Input, InputConfig, LightingKind, SelectorKind, SideTexrotKind, Tex2Kind,
};
use crate::mesher::{Aabb, MeshError, Quad};
use crate::tables::{self, FaceNormal};

// ---------------------------------------------------------------------------
// FaceKey：可合并面的属性键
// ---------------------------------------------------------------------------

/// 可合并面的属性键：同键面才可合并。
///
/// 包含面字全部字段 + mesh 索引 + 4 角点 AO。逐字段比较（`PartialEq`），
/// 不打包为整数（编译期单态化后比较开销可忽略）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct FaceKey {
    /// 纹理 #1 id（texture array layer）。
    tex1: u8,
    /// 纹理 #2 id。
    tex2: u8,
    /// 调色板索引 + 染色使能。
    color: u8,
    /// 法线索引（[`FaceNormal`]）。
    normal: u8,
    /// 面纹理旋转（2 bit）。
    facerot: u8,
    /// 输出 mesh 索引（opaque=0 / transparent=1）。
    mesh: u8,
    /// 4 角点 AO（6 bit each）。无光照时恒 [63; 4]，不阻碍合并。
    ao: [u8; 4],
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

/// (axis, side) → 对应的 [`FaceNormal`] 枚举值（Solid 面法线 = 面方向）。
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
// GreedyMesher
// ---------------------------------------------------------------------------

/// 贪婪网格合并器。对 `Geom::Solid` 面做切片扫描 + 2D 贪心矩形合并。
///
/// 创建时通过 [`GreedyMesher::new`] 绑定输入与范围；反复调用
/// [`next_quad`](GreedyMesher::next_quad) 拉取产出，或用
/// [`for_each_quad`](GreedyMesher::for_each_quad) 一次性遍历。
///
/// 泛型参数 `C` 为类型级输入配置（[`InputConfig`]），单态化后未启用属性的
/// 分支在编译期消失。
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
    // 当前扫描位置：(axis, side, layer)
    cur_axis: u8, // 0=X, 1=Y, 2=Z
    cur_side: u8, // 0=Neg, 1=Pos
    cur_layer: i32,

    // 已完成全部扫描
    done: bool,

    // 当前层产出的 quad 缓冲
    pending: VecDeque<Quad>,

    // 已生成内容的真实包围盒（随 yield 累积）
    generated_bounds: Option<Aabb>,

    // mask 缓冲（复用避免逐层分配）
    // 最大 128×128（x/y 范围 ≤ 127 + 1 格余量）
    mask: Vec<Option<FaceKey>>,
    mask_dims: (usize, usize),
}

impl<'a, C: InputConfig> GreedyMesher<'a, C> {
    /// 创建贪婪网格合并器。
    ///
    /// 参数语义与 [`MeshMaker::new`](crate::mesher::MeshMaker::new) 一致。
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
            default_mesh: 0,
            cur_axis: 0,
            cur_side: 0,
            cur_layer: 0,
            done: false,
            pending: VecDeque::new(),
            generated_bounds: None,
            mask: Vec::new(),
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

    /// transform 数据（与 `MeshMaker::transform` 一致）。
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

    /// 拉取下一个 quad。产出按 6 方向 × 逐层扫描顺序，全部产完后返回 `None`。
    pub fn next_quad(&mut self) -> Option<Quad> {
        loop {
            if let Some(q) = self.pending.pop_front() {
                self.accumulate_bounds(&q);
                return Some(q);
            }
            if !self.advance_layer() {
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

    /// 推进状态机到下一层，对该层做 build_mask + greedy_merge 填充 pending。
    /// 全部扫描完返回 `false`。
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

            // 当前轴的层范围
            let (lo, hi) = self.axis_range(axis);

            // 初始化层号（首次进入该方向时）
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
                // 该层无产出，继续推进
                continue;
            }

            // 当前 (axis, side) 扫完，推进到下一 side / axis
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

    /// 当前轴的扫描范围 [lo, hi)。
    fn axis_range(&self, axis: Axis) -> (i32, i32) {
        match axis {
            Axis::X => (self.x0, self.x1),
            Axis::Y => (self.y0, self.y1),
            Axis::Z => (self.z0, self.z1),
        }
    }

    // -----------------------------------------------------------------------
    // 层处理：build_mask + greedy_merge
    // -----------------------------------------------------------------------

    /// 处理一层：构建 mask 并做贪心合并，产出填充 pending。
    fn process_layer(&mut self, axis: Axis, side: Side, layer: i32) {
        let (udim, vdim) = self.slice_dims(axis);
        let total = udim * vdim;

        // 复用 mask 缓冲
        self.mask.clear();
        self.mask.resize(total, None);
        self.mask_dims = (udim, vdim);

        self.build_mask(axis, side, layer);
        self.greedy_merge(axis, side, layer);
    }

    /// 切片的 (u, v) 维度。
    fn slice_dims(&self, axis: Axis) -> (usize, usize) {
        match axis {
            // X 轴切片：u=Y, v=Z
            Axis::X => ((self.y1 - self.y0) as usize, (self.z1 - self.z0) as usize),
            // Y 轴切片：u=X, v=Z
            Axis::Y => ((self.x1 - self.x0) as usize, (self.z1 - self.z0) as usize),
            // Z 轴切片：u=X, v=Y
            Axis::Z => ((self.x1 - self.x0) as usize, (self.y1 - self.y0) as usize),
        }
    }

    /// 构建当前层的可见面 mask。
    ///
    /// 对切片上每个 (u,v) 位置：查当前体素 + 法线方向邻居体素。
    /// 当前体素是 `Geom::Solid` 且邻居可见（空/非 Solid）→ 标记可见面。
    fn build_mask(&mut self, axis: Axis, side: Side, layer: i32) {
        let (udim, vdim) = self.mask_dims;
        let face = face_for(axis, side);
        let normal = normal_for(axis, side);

        for v in 0..vdim {
            for u in 0..udim {
                let (x, y, z) = self.slice_to_world(axis, layer, u as i32, v as i32);
                let v_off = x * self.x_stride + y * self.y_stride + z;

                // 当前体素必须是 Solid
                if !self.is_solid(v_off) {
                    continue;
                }

                // 法线方向邻居必须可见（空/非 Solid）
                let n_off = self.neighbor_offset(v_off, face);
                if self.is_solid(n_off) {
                    continue;
                }

                // 计算面属性键
                let key = self.compute_face_key(face, normal, v_off);
                self.mask[v * udim + u] = Some(key);
            }
        }
    }

    /// 切片坐标 (u,v) + 层号 → 世界坐标 (x,y,z)。
    fn slice_to_world(&self, axis: Axis, layer: i32, u: i32, v: i32) -> (i32, i32, i32) {
        match axis {
            Axis::X => (layer, self.y0 + u, self.z0 + v),
            Axis::Y => (self.x0 + u, layer, self.z0 + v),
            Axis::Z => (self.x0 + u, self.y0 + v, layer),
        }
    }

    /// 判断体素是否为 `Geom::Solid`（含 Transp/Force 的转换规则）。
    fn is_solid(&self, v_off: i32) -> bool {
        let bt = self.input.blocktype[v_off as usize];
        if bt == 0 {
            return false;
        }
        if C::Geo::PER_VOXEL
            && let Some(geo_arr) = self.input.geo_voxel()
        {
            let g = geo_arr[v_off as usize] & 15;
            return g == Geom::Solid as u8;
        }
        if C::Geo::ANY
            && let Some(block_geo) = self.input.geo_block_palette()
        {
            let g = block_geo[bt as usize] & 15;
            return g == Geom::Solid as u8;
        }
        // 无几何来源：bt != 0 即实心
        true
    }

    /// 计算法线方向邻居的 v_off。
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

    /// 计算面属性键（tex1/tex2/color/normal/facerot/mesh/AO）。
    fn compute_face_key(&self, face: Face, normal: FaceNormal, v_off: i32) -> FaceKey {
        let cur = v_off as usize;
        let cur_bt = self.input.blocktype[cur];
        let bt_face = face as u8; // Solid 无旋转，bt_face = face

        // tex1：B > F > 回退 blocktype
        let tex1 = self.input.resolve_tex1(cur_bt, bt_face) as u8;

        // tex2：V > B > F > 0
        let tex2 = if C::Tex2::FLAGS == 0 {
            0
        } else {
            self.input.resolve_tex2(cur, cur_bt, bt_face) as u8
        };

        // color：V > B > F > 0
        let color = if C::Color::FLAGS == 0 {
            0
        } else {
            self.input.resolve_color(cur, cur_bt, bt_face) as u8
        };

        // facerot：Solid 无旋转，base=0；side_texrot 仅侧面
        let facerot = if C::SideTexrot::ANY && (face as u8) <= Face::South as u8 {
            self.input.resolve_facerot(face, cur, bt_face, 0) as u8
        } else {
            0
        };

        // mesh 索引
        let mesh = if C::Selector::ANY {
            self.input.resolve_selector(cur, cur_bt, self.default_mesh) as u8
        } else {
            self.default_mesh as u8
        };

        // AO：无光照恒 [63; 4]；有光照时取 4 角点
        let ao = self.compute_ao(face, v_off);

        FaceKey {
            tex1,
            tex2,
            color,
            normal: normal as u8,
            facerot,
            mesh,
            ao,
        }
    }

    /// 计算面 4 角点的 AO 值（6 bit each）。
    ///
    /// 复用 `MeshMaker::make_mesh_for_face` 的 AO 采集逻辑。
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

    /// 顶点偏移（与 MeshMaker 的 cube_vertex_offset 一致）。
    fn cube_vertex_offset(&self, face: usize, vert: usize) -> i32 {
        let vec = tables::VERTEX_VECTOR[face][vert];
        vec[0] as i32 * self.x_stride + vec[1] as i32 * self.y_stride + vec[2] as i32
    }

    /// AO 采集偏移（与 MeshMaker 的 vertex_gather_offset 一致）。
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
    // 2D 贪心合并
    // -----------------------------------------------------------------------

    /// 在 mask 上做 2D 贪心矩形合并，产出 quad 填入 pending。
    fn greedy_merge(&mut self, axis: Axis, side: Side, layer: i32) {
        let (udim, vdim) = self.mask_dims;

        for v in 0..vdim {
            for u in 0..udim {
                let idx = v * udim + u;
                if self.mask[idx].is_none() {
                    continue;
                }
                let key = self.mask[idx].unwrap();

                // 1. 沿 u 方向扩展宽度
                let mut w = 1usize;
                while u + w < udim && self.mask[v * udim + u + w] == Some(key) {
                    w += 1;
                }

                // 2. 沿 v 方向扩展高度（整行同键）
                let mut h = 1usize;
                'outer: while v + h < vdim {
                    for du in 0..w {
                        if self.mask[(v + h) * udim + u + du] != Some(key) {
                            break 'outer;
                        }
                    }
                    h += 1;
                }

                // 3. 清除已合并区域
                for dv in 0..h {
                    for du in 0..w {
                        self.mask[(v + dv) * udim + u + du] = None;
                    }
                }

                // 4. 产出合并 quad
                self.emit_merged_quad(axis, side, layer, u as i32, v as i32, w, h, &key);
            }
        }
    }

    // -----------------------------------------------------------------------
    // 合并 quad 编码
    // -----------------------------------------------------------------------

    /// 编码并产出合并 quad。
    ///
    /// (u, v, w, h) 是切片坐标系中的矩形。角点排列必须与
    /// `tables::VMESH_DELTA_HALF_Z` 的对应面方向一致（缠绕方向决定正反面剔除）。
    ///
    /// VMESH 各面角点模式（增量）：
    ///   E(0):  (1,0,1) (1,1,1) (1,1,0) (1,0,0) — 从 +X 看：左下→左上→右上→右下
    ///   N(1):  (1,1,1) (0,1,1) (0,1,0) (1,1,0) — 从 +Y 看：右下→左下→左上→右上
    ///   W(2):  (0,1,1) (0,0,1) (0,0,0) (0,1,0) — 从 -X 看：右下→左下→左上→右上
    ///   S(3):  (0,0,1) (1,0,1) (1,0,0) (0,0,0) — 从 -Y 看：左下→右下→右上→左上
    ///   U(4):  (0,1,1) (1,1,1) (1,0,1) (0,0,1) — 从 +Z 看：左上→右上→右下→左下
    ///   D(5):  (0,0,0) (1,0,0) (1,1,0) (0,1,0) — 从 -Z 看：左下→右下→右上→左上
    ///
    /// 对合并 quad，将 1 体素增量扩展为 (w, h) 尺寸。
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

        // 按 VMESH 缠绕方向生成 4 角点（切片坐标系 (u,v) + 尺寸 (w,h)）。
        // 每个面方向的角点顺序必须与 VMESH_DELTA_HALF_Z 一致，
        // 否则三角化 [0,1,2],[0,2,3] 后缠绕方向反转 → 正面被背面剔除。
        #[rustfmt::skip]
        let corners: [(i32, i32); 4] = match face {
            // E: u=Y, v=Z; VMESH (y,z): (0,1) (1,1) (1,0) (0,0) → (v+h) (u+w,v+h) (u+w,v) (u,v)
            Face::East => [(u, v + h_i32), (u + w_i32, v + h_i32), (u + w_i32, v), (u, v)],
            // N: u=X, v=Z; VMESH (x,z): (1,1) (0,1) (0,0) (1,0) → (u+w,v+h) (u,v+h) (u,v) (u+w,v)
            Face::North => [(u + w_i32, v + h_i32), (u, v + h_i32), (u, v), (u + w_i32, v)],
            // W: u=Y, v=Z; VMESH (y,z): (1,1) (0,1) (0,0) (1,0) → (u+w,v+h) (u,v+h) (u,v) (u+w,v)
            Face::West => [(u + w_i32, v + h_i32), (u, v + h_i32), (u, v), (u + w_i32, v)],
            // S: u=X, v=Z; VMESH (x,z): (0,1) (1,1) (1,0) (0,0) → (u,v+h) (u+w,v+h) (u+w,v) (u,v)
            Face::South => [(u, v + h_i32), (u + w_i32, v + h_i32), (u + w_i32, v), (u, v)],
            // U: u=X, v=Y; VMESH (x,y): (0,1) (1,1) (1,0) (0,0) → (u,v+h) (u+w,v+h) (u+w,v) (u,v)
            Face::Up => [(u, v + h_i32), (u + w_i32, v + h_i32), (u + w_i32, v), (u, v)],
            // D: u=X, v=Y; VMESH (x,y): (0,0) (1,0) (1,1) (0,1) → (u,v) (u+w,v) (u+w,v+h) (u,v+h)
            Face::Down => [(u, v), (u + w_i32, v), (u + w_i32, v + h_i32), (u, v + h_i32)],
        };

        // 面字编码
        let face_data = FaceWord::encode(
            key.tex1 as u32,
            key.tex2 as u32,
            key.color as u32,
            key.normal as u32,
            key.facerot as u32,
        );

        // 顶点编码：4 角点 → 世界坐标 → VertexWord
        let mut words = [face_data.0; WORDS_PER_QUAD];
        let mut verts = [0u32; 4];

        for (i, &(cu, cv)) in corners.iter().enumerate() {
            let (wx, wy, wz) = self.quad_corner_world(axis, side, layer, cu, cv);
            let ao = key.ao[i] as u32;
            let vw = VertexWord::encode(wx as u32, wy as u32, (wz as u32) << 1, ao, 0);
            verts[i] = vw.0;
            words[i * 2] = vw.0;
        }

        let quad = Quad {
            mesh: key.mesh,
            words,
        };
        self.pending.push_back(quad);
    }

    /// 合并 quad 角点 → 世界坐标。
    ///
    /// 切片坐标 (cu, cv) 在合并 quad 上；转换为世界坐标时，
    /// 根据轴方向把 (cu, cv) 映射回 (x, y, z)。
    /// 正方向面（East/North/Up）在 layer+1 处，负方向面在 layer 处。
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
            // +X 面（East）：在 layer+1 平面上
            (Axis::X, Side::Pos) => (x + 1, y, z),
            // -X 面（West）：在 layer 平面上
            (Axis::X, Side::Neg) => (x, y, z),
            // +Y 面（North）：在 layer+1 平面上
            (Axis::Y, Side::Pos) => (x, y + 1, z),
            // -Y 面（South）：在 layer 平面上
            (Axis::Y, Side::Neg) => (x, y, z),
            // +Z 面（Up）：在 layer+1 平面上
            (Axis::Z, Side::Pos) => (x, y, z + 1),
            // -Z 面（Down）：在 layer 平面上
            (Axis::Z, Side::Neg) => (x, y, z),
        }
    }

    // -----------------------------------------------------------------------
    // Bounds 累积
    // -----------------------------------------------------------------------

    /// 从 Quad 的顶点字解码坐标，累积 bounds。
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
    use crate::input::{GeoSource, Input, Tex1Source};

    /// 构造含 halo 的测试世界：全 Solid 立方体，范围 (x0..x1, y0..y1, z0..z1)。
    /// 返回 (bt, geo, x_stride, y_stride)。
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

    /// 收集 GreedyMesher 产出的全部 quad。
    fn collect_quads(gm: &mut GreedyMesher<'_, impl InputConfig>) -> Vec<Quad> {
        let mut out = Vec::new();
        gm.for_each_quad(|q| out.push(q));
        out
    }

    /// 从 quad 解码 4 角点坐标（x, y, z 整格）。
    fn quad_corners(q: &Quad) -> [(u32, u32, u32); 4] {
        let mut out = [(0, 0, 0); 4];
        for (i, slot) in out.iter_mut().enumerate() {
            let w = VertexWord(q.words[i * 2]);
            *slot = (w.x(), w.y(), w.z() >> 1);
        }
        out
    }

    /// 从 quad 解码面字。
    fn quad_face(q: &Quad) -> FaceWord {
        FaceWord(q.words[7])
    }

    // ---------------------------------------------------------------
    // 基础：1×1×1 立方体 → 6 面各 1 quad
    // ---------------------------------------------------------------

    #[test]
    fn single_cube_produces_6_quads() {
        let (bt, geo, xs, ys) = solid_world(1, 1, 1, 2, 2, 2, 1);
        let input = Input {
            blocktype: &bt,
            geo: GeoSource::Voxel(&geo),
            ..Input::new(&bt)
        };
        let range = (1, 1, 1, 2, 2, 2);
        let mut gm = GreedyMesher::new(input, range, xs, ys).unwrap();
        let quads = collect_quads(&mut gm);
        assert_eq!(quads.len(), 6);
    }

    // ---------------------------------------------------------------
    // 合并：3×3×3 实心立方体 → 6 面各 1 quad（9→1 合并）
    // ---------------------------------------------------------------

    #[test]
    fn cube_3x3x3_merges_to_6_quads() {
        let (bt, geo, xs, ys) = solid_world(1, 1, 1, 4, 4, 4, 1);
        let input = Input {
            blocktype: &bt,
            geo: GeoSource::Voxel(&geo),
            ..Input::new(&bt)
        };
        let range = (1, 1, 1, 4, 4, 4);
        let mut gm = GreedyMesher::new(input, range, xs, ys).unwrap();
        let quads = collect_quads(&mut gm);
        assert_eq!(quads.len(), 6);

        // 检查每个面方向的 quad 覆盖整个 3×3 面
        for q in &quads {
            let fw = quad_face(q);
            let corners = quad_corners(q);
            let (min, max) = corners.iter().fold(
                ([u32::MAX; 3], [0u32; 3]),
                |(mut lo, mut hi), &(x, y, z)| {
                    lo[0] = lo[0].min(x);
                    lo[1] = lo[1].min(y);
                    lo[2] = lo[2].min(z);
                    hi[0] = hi[0].max(x);
                    hi[1] = hi[1].max(y);
                    hi[2] = hi[2].max(z);
                    (lo, hi)
                },
            );
            // 每个面方向的覆盖面积应为 3×3=9（合并成一个大 quad）
            let normal_idx = fw.normal() as usize;
            match normal_idx {
                0 | 2 => {
                    // East/West 面：y-z 平面，跨 3×3
                    assert_eq!(max[1] - min[1], 3);
                    assert_eq!(max[2] - min[2], 3);
                }
                1 | 3 => {
                    // North/South 面：x-z 平面
                    assert_eq!(max[0] - min[0], 3);
                    assert_eq!(max[2] - min[2], 3);
                }
                4 | 5 => {
                    // Up/Down 面：x-y 平面
                    assert_eq!(max[0] - min[0], 3);
                    assert_eq!(max[1] - min[1], 3);
                }
                _ => panic!("unexpected normal {normal_idx}"),
            }
        }
    }

    // ---------------------------------------------------------------
    // 合并：2×1×1 长方体 → 上下前后 4 面各 1 合并 quad，左右 2 面各 1
    // ---------------------------------------------------------------

    #[test]
    fn box_2x1x1_merges_correctly() {
        let (bt, geo, xs, ys) = solid_world(1, 1, 1, 3, 2, 2, 1);
        let input = Input {
            blocktype: &bt,
            geo: GeoSource::Voxel(&geo),
            ..Input::new(&bt)
        };
        let range = (1, 1, 1, 3, 2, 2);
        let mut gm = GreedyMesher::new(input, range, xs, ys).unwrap();
        let quads = collect_quads(&mut gm);
        // 6 面各 1 quad（每个面方向只产出一个合并 quad）
        assert_eq!(quads.len(), 6);
    }

    // ---------------------------------------------------------------
    // 不同 blocktype 不合并
    // ---------------------------------------------------------------

    #[test]
    fn different_blocktypes_not_merged() {
        // 2×1×1，两个不同 bt
        let (mut bt, mut geo, xs, ys) = solid_world(1, 1, 1, 3, 2, 2, 1);
        // 第二个块改为 bt=2
        let idx2 = (2 * xs + ys + 1) as usize;
        bt[idx2] = 2;
        geo[idx2] = Geom::Solid as u8;

        let input = Input {
            blocktype: &bt,
            geo: GeoSource::Voxel(&geo),
            ..Input::new(&bt)
        };
        let range = (1, 1, 1, 3, 2, 2);
        let mut gm = GreedyMesher::new(input, range, xs, ys).unwrap();
        let quads = collect_quads(&mut gm);
        // 顶面：bt1 和 bt2 的 tex1 不同（回退 blocktype），不合并 → 2 quads
        // 底面：同理 → 2 quads
        // 前面：同理 → 2 quads
        // 后面：同理 → 2 quads
        // 左面（bt1 的 West）：1 quad
        // 右面（bt2 的 East）：1 quad
        // 共 10 quads
        assert_eq!(quads.len(), 10);
    }

    // ---------------------------------------------------------------
    // L 形拆分：非矩形区域正确拆分为多个矩形
    // ---------------------------------------------------------------

    #[test]
    fn l_shape_splits_correctly() {
        // L 形：2×2 去掉右上角
        // (1,1) (2,1)
        // (1,2)
        let xs = 4i32; // z+2
        let ys = 4 * 5; // (z+2)*(x+2)
        let len = (xs * ys * 5) as usize;
        let mut bt = vec![0u8; len];
        let mut geo = vec![0u8; len];
        // z=1 层
        for (x, y) in [(1, 1), (2, 1), (1, 2)] {
            let i = (x * xs + y * ys + 1) as usize;
            bt[i] = 1;
            geo[i] = Geom::Solid as u8;
        }

        let input = Input {
            blocktype: &bt,
            geo: GeoSource::Voxel(&geo),
            ..Input::new(&bt)
        };
        let range = (1, 1, 1, 3, 3, 2);
        let mut gm = GreedyMesher::new(input, range, xs, ys).unwrap();
        let quads = collect_quads(&mut gm);

        // 顶面（Up）：L 形 → 2 quads（贪心拆分）
        let up_quads: Vec<_> = quads
            .iter()
            .filter(|q| quad_face(q).normal() == FaceNormal::U as u32)
            .collect();
        assert_eq!(up_quads.len(), 2);
    }

    // ---------------------------------------------------------------
    // 空世界 → 0 quads
    // ---------------------------------------------------------------

    #[test]
    fn empty_world_produces_0_quads() {
        let bt = vec![0u8; 64];
        let geo = vec![0u8; 64];
        let input = Input {
            blocktype: &bt,
            geo: GeoSource::Voxel(&geo),
            ..Input::new(&bt)
        };
        let range = (1, 1, 1, 2, 2, 2);
        let mut gm = GreedyMesher::new(input, range, 4, 16).unwrap();
        let quads = collect_quads(&mut gm);
        assert_eq!(quads.len(), 0);
    }

    // ---------------------------------------------------------------
    // 非 Solid 几何被跳过
    // ---------------------------------------------------------------

    #[test]
    fn non_solid_geometry_skipped() {
        // 1 个 Solid + 1 个 Transp 相邻
        let xs = 4i32;
        let ys = 4 * 5;
        let len = (xs * ys * 5) as usize;
        let mut bt = vec![0u8; len];
        let mut geo = vec![0u8; len];
        // Solid at (1,1,1)
        let i1 = (xs + ys + 1) as usize;
        bt[i1] = 1;
        geo[i1] = Geom::Solid as u8;
        // Transp at (2,1,1)
        let i2 = (2 * xs + ys + 1) as usize;
        bt[i2] = 2;
        geo[i2] = Geom::Transp as u8;

        let input = Input {
            blocktype: &bt,
            geo: GeoSource::Voxel(&geo),
            ..Input::new(&bt)
        };
        let range = (1, 1, 1, 3, 2, 2);
        let mut gm = GreedyMesher::new(input, range, xs, ys).unwrap();
        let quads = collect_quads(&mut gm);
        // 只有 Solid 的 6 面（Transp 被跳过，其邻居面视为可见）
        // Solid 的 East 面邻居是 Transp → 非 Solid → 可见
        assert_eq!(quads.len(), 6);
    }

    // ---------------------------------------------------------------
    // bounds 正确累积
    // ---------------------------------------------------------------

    #[test]
    fn bounds_accumulate_correctly() {
        let (bt, geo, xs, ys) = solid_world(1, 1, 1, 3, 3, 3, 1);
        let input = Input {
            blocktype: &bt,
            geo: GeoSource::Voxel(&geo),
            ..Input::new(&bt)
        };
        let range = (1, 1, 1, 3, 3, 3);
        let mut gm = GreedyMesher::new(input, range, xs, ys).unwrap();
        let _ = collect_quads(&mut gm);
        let b = gm.bounds().unwrap();
        assert_eq!(b.min, [1.0, 1.0, 1.0]);
        assert_eq!(b.max, [3.0, 3.0, 3.0]);
    }

    // ---------------------------------------------------------------
    // 拉取式一致性：分次拉取 == 一次拉完
    // ---------------------------------------------------------------

    #[test]
    fn incremental_pull_matches_full_collect() {
        let (bt, geo, xs, ys) = solid_world(1, 1, 1, 4, 4, 4, 1);
        let input1 = Input {
            blocktype: &bt,
            geo: GeoSource::Voxel(&geo),
            ..Input::new(&bt)
        };
        let input2 = Input {
            blocktype: &bt,
            geo: GeoSource::Voxel(&geo),
            ..Input::new(&bt)
        };
        let range = (1, 1, 1, 4, 4, 4);

        // 一次拉完
        let mut gm1 = GreedyMesher::new(input1, range, xs, ys).unwrap();
        let full = collect_quads(&mut gm1);

        // 逐次拉取
        let mut gm2 = GreedyMesher::new(input2, range, xs, ys).unwrap();
        let mut incremental = Vec::new();
        while let Some(q) = gm2.next_quad() {
            incremental.push(q);
        }

        assert_eq!(full.len(), incremental.len());
        for (a, b) in full.iter().zip(incremental.iter()) {
            assert_eq!(a, b);
        }
    }

    // ---------------------------------------------------------------
    // tex1 分面：不同面方向 tex1 不同时不合并
    // ---------------------------------------------------------------

    #[test]
    fn tex1_per_face_prevents_cross_face_merge() {
        // 1×1×2 柱，顶面和底面 tex1 不同
        let (bt, geo, xs, ys) = solid_world(1, 1, 1, 2, 2, 3, 1);
        // tex1 分面表：Up=5, Down=6, 其余=1
        const TEX1_FACE: &[[u8; 6]] = &[
            [0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 5, 6], // bt=1: E/N/W/S=1, Up=5, Down=6
        ];
        let input = Input {
            blocktype: &bt,
            geo: GeoSource::Voxel(&geo),
            tex1: Tex1Source::BlockFace(TEX1_FACE),
            ..Input::new(&bt)
        };
        let range = (1, 1, 1, 2, 2, 3);
        let mut gm = GreedyMesher::new(input, range, xs, ys).unwrap();
        let quads = collect_quads(&mut gm);
        // 侧面 4 面各 2→1 合并 = 4 quads
        // 顶面 1 quad（tex1=5）
        // 底面 1 quad（tex1=6）
        assert_eq!(quads.len(), 6);

        // 验证顶面 tex1=5，底面 tex1=6
        for q in &quads {
            let fw = quad_face(q);
            match fw.normal() {
                n if n == FaceNormal::U as u32 => assert_eq!(fw.tex1(), 5),
                n if n == FaceNormal::D as u32 => assert_eq!(fw.tex1(), 6),
                _ => {}
            }
        }
    }

    // ---------------------------------------------------------------
    // 缠绕方向验证：1×1×1 立方体的每个面 quad 角点与 VMESH_DELTA_HALF_Z 一致
    // ---------------------------------------------------------------

    #[test]
    fn winding_matches_vmesh_delta() {
        let (bt, geo, xs, ys) = solid_world(1, 1, 1, 2, 2, 2, 1);
        let input = Input {
            blocktype: &bt,
            geo: GeoSource::Voxel(&geo),
            ..Input::new(&bt)
        };
        let range = (1, 1, 1, 2, 2, 2);
        let mut gm = GreedyMesher::new(input, range, xs, ys).unwrap();
        let quads = collect_quads(&mut gm);
        assert_eq!(quads.len(), 6);

        // 对面字 normal 排序，确保 E/N/W/S/U/D 各 1 个
        let mut by_normal: Vec<_> = quads
            .iter()
            .map(|q| (quad_face(q).normal(), quad_corners(q)))
            .collect();
        by_normal.sort_by_key(|(n, _)| *n);

        // VMESH_DELTA_HALF_Z 各面角点（z 半格 → 整格：z>>1）
        // 体素在 (1,1,1)，basevert = (1,1,1<<1)，各角点 = basevert + delta
        let vmesh = &tables::VMESH_DELTA_HALF_Z;
        for (normal_idx, corners) in &by_normal {
            let face_idx = *normal_idx as usize;
            assert!(face_idx < 6, "unexpected normal {face_idx}");
            for (i, &(cx, cy, cz)) in corners.iter().enumerate() {
                let delta = vmesh[face_idx][i];
                let (dx, dy, dz) = (delta.x(), delta.y(), delta.z() >> 1);
                assert_eq!(
                    (cx, cy, cz),
                    (1 + dx, 1 + dy, 1 + dz),
                    "face {face_idx} vertex {i} mismatch"
                );
            }
        }
    }
}
