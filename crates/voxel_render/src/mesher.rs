//! 核心网格化器，对应 C 的 `stbvox_mesh_maker` 与 `stbvox_make_mesh` 系列函数。
//!
//! 逐函数对照移植：
//!
//! | C 函数 | Rust 方法 |
//! |---|---|
//! | `stbvox_make_mesh` | [`MeshMaker::for_each_quad`] / [`MeshMaker::next_quad`] |
//! | `stbvox_make_mesh_for_column` | [`MeshMaker::make_mesh_for_column`] |
//! | `stbvox_make_mesh_for_block` | [`MeshMaker::make_mesh_for_block`] |
//! | `stbvox_make_mesh_for_block_with_geo` | [`MeshMaker::make_mesh_for_block_with_geo`] |
//! | `stbvox_make_mesh_for_face` | [`MeshMaker::make_mesh_for_face`] |
//! | `stbvox_compute_mesh_face_value` | [`MeshMaker::compute_mesh_face_value`] |
//! | `stbvox_get_quad_vertex_pointer` | [`MeshMaker::emit_quad`]（内部） |
//! | `stbvox_get_transform` / `stbvox_get_bounds` | [`MeshMaker::transform`] / [`MeshMaker::bounds`] |
//!
//! ## 拉取式输出模型（Phase 1.5 #3）
//!
//! 推式缓冲（`set_buffer`/`make_mesh`/BufferFull 续传）已废弃。`MeshMaker`
//! 是一个状态机：每次调用 [`next_quad`](MeshMaker::next_quad) 产出一个
//! [`Quad`]（值类型，附 mesh 索引），直到返回 `None`。
//!
//! - **续传天然成立**：状态机驱动（列游标 + 块内待生成面小队列），
//!   "拉到一半停下再继续"产出序列逐字一致，无需 BufferFull 断点协议。
//! - **multi-mesh**：`Quad::mesh` 即 selector 链结果，调用方按此分桶；
//!   不再需要预绑定多个缓冲。
//! - **bounds 累积（#7 修复）**：[`bounds`](MeshMaker::bounds) 返回**已生成**
//!   内容的真实 AABB（随 yield 增长），而非 stb"只记最后 range"。

use crate::encode::{FaceWord, VertexWord, WORDS_PER_QUAD};
use crate::geom::{Face, Geom};
use crate::input::{
    ColorKind, DefaultConfig, GeoKind, Input, InputConfig, LightingKind, SelectorKind,
    SideTexrotKind, Tex2Kind, TexlerpKind,
};
use crate::tables::{self, FaceNormal};

/// 网格化错误。
#[derive(thiserror::Error, Clone, Copy, PartialEq, Eq, Debug)]
pub enum MeshError {
    /// x/y 范围超过 127（7 bit 坐标限制）。
    #[error("x/y 范围超过 127（7 bit 坐标限制）")]
    XyRangeExceeded,
    /// z 范围超过 255。
    #[error("z 范围超过 255")]
    ZRangeExceeded,
}

/// 输出 mesh 槽位（opaque=0 / transparent=1，对应 C 的 STBVOX_MAX_MESHES=2）。
pub const MAX_MESHES: usize = 2;

/// 单个 quad 的产出单元（32B 顶点/面字交错 + mesh 索引）。
///
/// `words` 布局与 stb mode 0 一致：`[v0, f, v1, f, v2, f, v3, f]`。
/// 值类型产出，消费方零拷贝解包写入顶点缓冲。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Quad {
    /// 输出 mesh 索引（selector 链结果，0..MAX_MESHES）。
    pub mesh: u8,
    /// 8 个 u32：4 顶点字与 4 面字交错。
    pub words: [u32; WORDS_PER_QUAD],
}

/// 轴对齐包围盒（已生成 mesh 内容，随 yield 累积）。
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Aabb {
    /// 最小角（全局坐标）。
    pub min: [f32; 3],
    /// 最大角（全局坐标）。
    pub max: [f32; 3],
}

/// C 中 `stbvox_rotate` 的等价物：4 组 2-bit 旋转。
#[derive(Clone, Copy, Default)]
struct Rot {
    block: u8,
    overlay: u8,
    facerot: u8,
    ecolor: u8,
}

/// 网格化器。对应 C 的 `stbvox_mesh_maker`。
///
/// 创建时通过 [`MeshMaker::new`] 绑定输入与范围；反复调用
/// [`next_quad`](MeshMaker::next_quad) 拉取产出，或用
/// [`for_each_quad`](MeshMaker::for_each_quad) 一次性遍历。
///
/// 泛型参数 `C` 为类型级输入配置（[`InputConfig`]），单态化后未启用属性的
/// 分支在编译期消失。
pub struct MeshMaker<'a, C: InputConfig = DefaultConfig> {
    input: Input<'a, C>,

    // 输入范围（含范围语义与 C 一致：低闭高开，读取 1 体素 halo）
    // 注：x0 仅参与 cur_x 初始化，扫描下界由 cur_x 承载，故不单独留存。
    y0: i32,
    z0: i32,
    x1: i32,
    y1: i32,
    z1: i32,

    // 数组步长（元素单位，对应 C 的 *_stride_in_bytes，因 u8 元素语义相同）
    x_stride: i32,
    y_stride: i32,

    // 预计算偏移（对应 C 的 cube_vertex_offset / vertex_gather_offset）
    cube_vertex_offset: [[i32; 4]; 6],
    vertex_gather_offset: [[i32; 4]; 6],

    // 全局坐标偏移（对应 C 的 pos_x/pos_y/pos_z）
    pos_x: i32,
    pos_y: i32,
    pos_z: i32,

    // 列游标：下一个待扫描列；cur_z 为列内续扫位置（逐块产出后记住断点）
    cur_x: i32,
    cur_y: i32,
    cur_z: i32,

    default_mesh: usize,

    // 块内待生成面小队列（一个块最多 6 quad；crossed_pair 4 + 潜在 6 也 ≤ 10）
    pending: [Quad; 10],
    pending_len: usize,
    pending_pos: usize,

    // 已生成内容的真实包围盒（#7 修复：随 yield 累积）
    generated_bounds: Option<Aabb>,
}

impl<'a, C: InputConfig> MeshMaker<'a, C> {
    /// 创建网格化器。
    ///
    /// - `range` = (x0, y0, z0, x1, y1, z1)，低闭高开；x/y ≤ 127，z ≤ 255。
    /// - `x_stride`/`y_stride`：3D 数组步长（元素），z 恒为 1。
    pub fn new(
        input: Input<'a, C>,
        range: (i32, i32, i32, i32, i32, i32),
        x_stride: i32,
        y_stride: i32,
    ) -> Result<MeshMaker<'a, C>, MeshError> {
        let (x0, y0, z0, x1, y1, z1) = range;
        if x1 > 127 || y1 > 127 {
            return Err(MeshError::XyRangeExceeded);
        }
        if z1 > 255 {
            return Err(MeshError::ZRangeExceeded);
        }

        let mut cube_vertex_offset = [[0; 4]; 6];
        let mut vertex_gather_offset = [[0; 4]; 6];
        for f in 0..6 {
            for v in 0..4 {
                let vec = tables::VERTEX_VECTOR[f][v];
                cube_vertex_offset[f][v] =
                    vec[0] as i32 * x_stride + vec[1] as i32 * y_stride + vec[2] as i32;
                vertex_gather_offset[f][v] = (vec[0] as i32 - 1) * x_stride
                    + (vec[1] as i32 - 1) * y_stride
                    + (vec[2] as i32 - 1);
            }
        }

        Ok(MeshMaker {
            input,
            y0,
            z0,
            x1,
            y1,
            z1,
            x_stride,
            y_stride,
            cube_vertex_offset,
            vertex_gather_offset,
            pos_x: 0,
            pos_y: 0,
            pos_z: 0,
            cur_x: x0,
            cur_y: y0,
            cur_z: z0,
            default_mesh: 0,
            pending: [Quad {
                mesh: 0,
                words: [0; WORDS_PER_QUAD],
            }; 10],
            pending_len: 0,
            pending_pos: 0,
            generated_bounds: None,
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
    ///
    /// 返回 [scale, translate, texcoord_translate]，shader 中按此解码。
    pub fn transform(&self) -> [[f32; 3]; 3] {
        [
            [1.0, 1.0, 0.5], // PRECISION_Z=1 → z 半格
            [self.pos_x as f32, self.pos_y as f32, self.pos_z as f32],
            [
                (self.pos_x & 255) as f32,
                (self.pos_y & 255) as f32,
                (self.pos_z & 255) as f32,
            ],
        ]
    }

    /// 已生成内容的真实全局包围盒（#7 修复：随 yield 累积），用于视锥剔除。
    ///
    /// 尚未产出任何 quad 时返回 `None`；否则返回覆盖所有已产出 quad 的 AABB。
    pub fn bounds(&self) -> Option<Aabb> {
        self.generated_bounds
    }

    // -----------------------------------------------------------------------
    // 拉取式主入口（对应 C 的 stbvox_make_mesh 状态机化）
    // -----------------------------------------------------------------------

    /// 拉取下一个 quad。产出按列扫描顺序，全部产完后返回 `None`。
    ///
    /// 状态机驱动：先清空块内 `pending` 队列，再推进列游标扫描下一列，
    /// 列内各块的面经 [`make_mesh_for_face`](MeshMaker::make_mesh_for_face)
    /// 填入 `pending`。"拉到一半停下再继续"产出序列逐字一致。
    pub fn next_quad(&mut self) -> Option<Quad> {
        loop {
            if self.pending_pos < self.pending_len {
                let q = self.pending[self.pending_pos];
                self.pending_pos += 1;
                if self.pending_pos == self.pending_len {
                    // 队列清空，游标复位，为下一列/块做准备
                    self.pending_len = 0;
                    self.pending_pos = 0;
                }
                return Some(q);
            }
            // 队列已空：推进列状态机，直到某列产出面或全部扫完
            if !self.advance_columns() {
                return None;
            }
        }
    }

    /// 一次性遍历所有产出 quad（拉取式的便捷收集形式）。
    pub fn for_each_quad(&mut self, mut f: impl FnMut(Quad)) {
        while let Some(q) = self.next_quad() {
            f(q);
        }
    }

    /// 推进列游标，生成下一块的面填入 `pending`；全部扫完返回 `false`。
    ///
    /// 不变量：`(cur_x, cur_y, cur_z)` 恒为"下一个待扫描块"；`cur_z == z0`
    /// 表示处于列首（需切片重取），否则为列内续扫断点。逐块产出保证
    /// `pending` 单块队列（≤10）不溢出——拉到一半停下再继续产出序列逐字一致。
    fn advance_columns(&mut self) -> bool {
        while self.cur_x < self.x1 {
            while self.cur_y < self.y1 {
                let (x, y) = (self.cur_x, self.cur_y);
                if self.make_mesh_for_column(x, y) {
                    // 产出一块的面；游标由 make_mesh_for_column 推进
                    return true;
                }
                // 整列无产出（或已扫完）：换下一列，cur_z 复位
                self.cur_y += 1;
                self.cur_z = self.z0;
            }
            self.cur_y = self.y0;
            self.cur_x += 1;
        }
        false
    }

    // -----------------------------------------------------------------------
    // 列扫描（对应 C 的 stbvox_make_mesh_for_column）
    // -----------------------------------------------------------------------

    /// 从 `cur_z` 起扫描当前列，产出第一个有可见面的块后返回 `true`；
    /// 扫到列尾仍无产出返回 `false`（调用方据此换列）。
    ///
    /// 逐块产出：每调用一次至多向 `pending` 填一个块的面（≤10），
    /// 避免一次性扫整列撑爆单块小队列（16×16 地形单列顶+侧面可超 10 面）。
    /// 扫描下界取自 `self.cur_z`（列首为 `z0`，续扫为上一块之后）。
    fn make_mesh_for_column(&mut self, x: i32, y: i32) -> bool {
        let z0 = self.cur_z;
        let v_off = x * self.x_stride + y * self.y_stride;
        let ns_off = self.y_stride;
        let ew_off = self.x_stride;
        let bt = self.input.blocktype;

        let idx = |o: i32| (v_off + o) as usize;

        // z 连续存储：列内 6 邻居检测可用 3 元素窗口批量表达，一次边界检查
        // 覆盖三个元素（中心 + z±1 halo）。切片须从列首 z0（self.z0）起取
        // 以含下 halo；中心与邻居窗口逐一对齐；中心非空检测保持独立迭代器
        // 以保真 C 的短路求值语义。续扫（cur_z > z0）时窗口跳过已产出块，
        // 邻居 halo 仍按绝对 z 取，不受影响。（消边界检查 #12）
        let col = &bt[idx(self.z0 - 1)..idx(self.z1 + 1)];
        // 续扫起点相对列首的偏移
        let skip = (self.cur_z - self.z0) as usize;
        let neigh = col.windows(3).skip(skip);
        let center = col[1..col.len() - 1].iter().skip(skip);

        if C::Geo::PER_VOXEL && self.input.geo_voxel().is_some() {
            let geo_arr = self.input.geo_voxel().unwrap();
            let gcol = &geo_arr[idx(self.z0 - 1)..idx(self.z1 + 1)];
            let mut gz = gcol.windows(3).skip(skip).zip(neigh.clone());
            // 快筛修正（对 C v0.89 已知缺陷的修复，C 注释自承 TODO check up and down）：
            // C 原版判据是「邻居 bt==0 || geo==0 才生面」，会把"邻居是 CrossedPair/
            // Transp/Slab 等非实心非空几何"误判为被包围而跳过，导致下方实心块的顶面
            // 被植物、玻璃等穿透型邻居错误剔除。这里与 block_palette 路径对齐：
            // 邻居几何不是实心（Solid）即视为可穿透，当前块需进面生成。
            let solid = Geom::Solid as u8;
            for ((z, c), (gw, nw)) in (z0..self.z1).zip(center).zip(&mut gz) {
                if *c != 0
                    && (nw[0] == 0
                        || gw[0] & 15 != solid
                        || bt[idx(z - ns_off)] == 0
                        || geo_arr[idx(z - ns_off)] & 15 != solid
                        || bt[idx(z + ew_off)] == 0
                        || geo_arr[idx(z + ew_off)] & 15 != solid
                        || bt[idx(z - ew_off)] == 0
                        || geo_arr[idx(z - ew_off)] & 15 != solid
                        || nw[1] == 0
                        || nw[2] == 0
                        || gw[2] & 15 != solid)
                {
                    self.make_mesh_for_block_with_geo(x, y, z, v_off + z);
                    // 逐块产出：该块若有面（pending 非空）即停，游标指向块后
                    if self.pending_len > 0 {
                        self.cur_z = z + 1;
                        return true;
                    }
                }
            }
        } else if C::Geo::ANY && self.input.geo_block_palette().is_some() {
            let block_geo = self.input.geo_block_palette().unwrap();
            for ((z, c), nw) in (z0..self.z1).zip(center).zip(neigh) {
                if *c != 0
                    && (block_geo[bt[idx(z + ns_off)] as usize] != Geom::Solid as u8
                        || block_geo[bt[idx(z - ns_off)] as usize] != Geom::Solid as u8
                        || block_geo[bt[idx(z + ew_off)] as usize] != Geom::Solid as u8
                        || block_geo[bt[idx(z - ew_off)] as usize] != Geom::Solid as u8
                        || block_geo[nw[0] as usize] != Geom::Solid as u8
                        || block_geo[nw[2] as usize] != Geom::Solid as u8)
                {
                    self.make_mesh_for_block_with_geo(x, y, z, v_off + z);
                    if self.pending_len > 0 {
                        self.cur_z = z + 1;
                        return true;
                    }
                }
            }
        } else {
            for ((z, c), nw) in (z0..self.z1).zip(center).zip(neigh) {
                // 实心且至少一个邻居非实心
                if *c != 0
                    && (bt[idx(z + ns_off)] == 0
                        || bt[idx(z - ns_off)] == 0
                        || bt[idx(z + ew_off)] == 0
                        || bt[idx(z - ew_off)] == 0
                        || nw[0] == 0
                        || nw[2] == 0)
                {
                    self.make_mesh_for_block(x, y, z, v_off + z);
                    if self.pending_len > 0 {
                        self.cur_z = z + 1;
                        return true;
                    }
                }
            }
        }
        // 整列扫完仍无产出
        false
    }

    // -----------------------------------------------------------------------
    // 简单块路径（对应 C 的 stbvox_make_mesh_for_block）
    // -----------------------------------------------------------------------

    fn make_mesh_for_block(&mut self, x: i32, y: i32, z: i32, v_off: i32) {
        let ns_off = self.y_stride;
        let ew_off = self.x_stride;
        let bt = self.input.blocktype;
        let base = (v_off) as usize;

        let basevert = VertexWord::encode(x as u32, y as u32, (z as u32) << 1, 0, 0);
        let mut rot = Rot::default();

        let mesh = self.select_mesh(v_off, bt[base]);

        // 可见面判定（对应 C 的 6 个邻居空检测）
        let vis = [
            bt[(v_off + 1) as usize] == 0,      // Up
            bt[(v_off - 1) as usize] == 0,      // Down
            bt[(v_off + ns_off) as usize] == 0, // North
            bt[(v_off - ns_off) as usize] == 0, // South
            bt[(v_off + ew_off) as usize] == 0, // East
            bt[(v_off - ew_off) as usize] == 0, // West
        ];

        let vmesh = &tables::VMESH_DELTA_HALF_Z;

        if vis[0] {
            rot.facerot = 0;
            self.make_mesh_for_face(
                rot,
                Face::Up,
                v_off,
                basevert,
                &vmesh[Face::Up as usize],
                mesh,
                FaceNormal::U,
            );
        }
        if vis[1] {
            rot.facerot = 0;
            self.make_mesh_for_face(
                rot,
                Face::Down,
                v_off,
                basevert,
                &vmesh[Face::Down as usize],
                mesh,
                FaceNormal::D,
            );
        }
        if vis[2] {
            self.make_mesh_for_face(
                rot,
                Face::North,
                v_off,
                basevert,
                &vmesh[Face::North as usize],
                mesh,
                FaceNormal::N,
            );
        }
        if vis[3] {
            self.make_mesh_for_face(
                rot,
                Face::South,
                v_off,
                basevert,
                &vmesh[Face::South as usize],
                mesh,
                FaceNormal::S,
            );
        }
        if vis[4] {
            self.make_mesh_for_face(
                rot,
                Face::East,
                v_off,
                basevert,
                &vmesh[Face::East as usize],
                mesh,
                FaceNormal::E,
            );
        }
        if vis[5] {
            self.make_mesh_for_face(
                rot,
                Face::West,
                v_off,
                basevert,
                &vmesh[Face::West as usize],
                mesh,
                FaceNormal::W,
            );
        }
    }

    // -----------------------------------------------------------------------
    // 几何块路径（对应 C 的 stbvox_make_mesh_for_block_with_geo）
    // -----------------------------------------------------------------------

    fn make_mesh_for_block_with_geo(&mut self, x: i32, y: i32, z: i32, v_off: i32) {
        let ns_off = self.y_stride;
        let ew_off = self.x_stride;
        let bt = self.input.blocktype;

        let idx = |o: i32| (v_off + o) as usize;
        let cur = idx(0); // v_off 本身

        let cur_bt = bt[cur];
        // 6 邻居块类型：E/N/W/S/Up/Down（消边界检查：zip 迭代器替代循环内索引）
        let n_off = [ew_off, ns_off, -ew_off, -ns_off, 1, -1];
        let mut nbt = [0u8; 6];
        for (slot, &o) in nbt.iter_mut().zip(&n_off) {
            *slot = bt[idx(o)];
        }

        // 采集几何与旋转
        let mut geo: u8;
        let rot: u8;
        let mut ngeo = [0u8; 6];
        let mut nrot = [0u8; 6];

        if C::Geo::PER_VOXEL && self.input.geo_voxel().is_some() {
            let geo_arr = self.input.geo_voxel().unwrap();
            geo = geo_arr[cur];
            for (slot, &o) in ngeo.iter_mut().zip(&n_off) {
                *slot = geo_arr[idx(o)];
            }
            rot = (geo >> 4) & 3;
            geo &= 15;
            for (g, r) in ngeo.iter_mut().zip(nrot.iter_mut()) {
                *r = (*g >> 4) & 3;
                *g &= 15;
            }
        } else {
            let block_geo = self.input.geo_block_palette().unwrap();
            geo = block_geo[cur_bt as usize];
            for (g, &t) in ngeo.iter_mut().zip(&nbt) {
                *g = block_geo[t as usize];
            }
            // 无 per-voxel 旋转源时，从 block_geometry 高 2 bit 取简单旋转
            rot = (geo >> 4) & 3;
            geo &= 15;
            for (g, r) in ngeo.iter_mut().zip(nrot.iter_mut()) {
                *r = (*g >> 4) & 3;
                *g &= 15;
            }
        }

        // transp 特殊规则：同 blocktype 邻居视为 solid（互遮），异类型视为 empty（不遮）
        if geo == Geom::Transp as u8 {
            for i in 0..6 {
                if nbt[i] != cur_bt {
                    nbt[i] = 0;
                    ngeo[i] = Geom::Empty as u8;
                } else {
                    ngeo[i] = Geom::Solid as u8;
                }
            }
            geo = Geom::Solid as u8;
        }

        // 面可见性判定（表驱动，对应 C 中 6 个 if 块）
        let visible_base = tables::HAS_FACE[geo as usize][rot as usize];
        let mut visible_faces: u8 = 0;

        let check =
            |face: usize, my_geo: u8, my_rot: u8, n_geo: u8, n_rot: u8, n_face: usize| -> u8 {
                let ftype = tables::FACE_TYPE[my_geo as usize][(face + my_rot as usize) & 3];
                let ntype = tables::FACE_TYPE[n_geo as usize][(n_face + n_rot as usize) & 3];
                ((tables::FACE_VISIBLE[ftype as usize] >> (ntype as u8 + 5 - face as u8))
                    & (1 << face as u8)) as u8
            };

        if visible_base & (1 << Face::East as u8) != 0 {
            visible_faces |= check(0, geo, rot, ngeo[0], nrot[0], 2);
        }
        if visible_base & (1 << Face::North as u8) != 0 {
            visible_faces |= check(1, geo, rot, ngeo[1], nrot[1], 3);
        }
        if visible_base & (1 << Face::West as u8) != 0 {
            visible_faces |= check(2, geo, rot, ngeo[2], nrot[2], 0);
        }
        if visible_base & (1 << Face::South as u8) != 0 {
            visible_faces |= check(3, geo, rot, ngeo[3], nrot[3], 1);
        }
        if visible_base & (1 << Face::Up as u8) != 0 {
            // up/down 面无旋转，直接用面索引
            let ftype = tables::FACE_TYPE[geo as usize][Face::Up as usize];
            let ntype = tables::FACE_TYPE[ngeo[4] as usize][Face::Down as usize];
            visible_faces |=
                ((tables::FACE_VISIBLE[ftype as usize] >> (ntype as u8 + 5 - 4)) & (1 << 4)) as u8;
        }
        if visible_base & (1 << Face::Down as u8) != 0 {
            let ftype = tables::FACE_TYPE[geo as usize][Face::Down as usize];
            let ntype = tables::FACE_TYPE[ngeo[5] as usize][Face::Up as usize];
            visible_faces |=
                ((tables::FACE_VISIBLE[ftype as usize] >> (ntype as u8 + 5 - 5)) & (1 << 5)) as u8;
        }

        if geo == Geom::Force as u8 {
            geo = Geom::Solid as u8;
        }

        if visible_faces == 0 {
            return;
        }

        let mesh = self.select_mesh(v_off, cur_bt);

        // ---- geo <= CeilSlopeNorthIsBottom：slab/slope 通用路径 ----
        if geo <= Geom::CeilSlopeNorthIsBottom as u8 {
            let mut vmesh = [[VertexWord::default(); 4]; 6];
            let simple_rot = rot;
            // C 用 ((u8*)VERTEX_SELECTOR)[i] 扁平化 [[_;4];6] 数组；Rust 以
            // 二维迭代器等价表达（消边界检查：zip 迭代器，索引关系编译期可知）。
            let sel_iter = tables::VERTEX_SELECTOR.iter().flat_map(|row| row.iter());
            let vm_iter = tables::VMESH_PRE_VHEIGHT.iter().flat_map(|row| row.iter());
            for (dst, (&sel, &vpre)) in vmesh
                .iter_mut()
                .flat_map(|row| row.iter_mut())
                .zip(sel_iter.zip(vm_iter))
            {
                let rvert = tables::ROTATE_VERTEX[sel as usize][rot as usize] as usize;
                *dst = vpre.add(tables::GEOMETRY_VHEIGHT[geo as usize][rvert]);
            }

            let basevert = VertexWord::encode(x as u32, y as u32, (z as u32) << 1, 0, 0);
            let mut rotate = Rot::default();

            if geo >= Geom::FloorSlopeNorthIsTop as u8 {
                // 斜坡：up/down 面使用坡面法线
                if visible_faces & (1 << Face::Up as u8) != 0 {
                    let normal = if geo == Geom::FloorSlopeNorthIsTop as u8 {
                        tables::FLOOR_SLOPE_FOR_ROT[simple_rot as usize]
                    } else {
                        FaceNormal::U
                    };
                    rotate.facerot = simple_rot;
                    self.make_mesh_for_face(
                        rotate,
                        Face::Up,
                        v_off,
                        basevert,
                        &vmesh[Face::Up as usize],
                        mesh,
                        normal,
                    );
                }
                if visible_faces & (1 << Face::Down as u8) != 0 {
                    let normal = if geo == Geom::CeilSlopeNorthIsBottom as u8 {
                        tables::CEIL_SLOPE_FOR_ROT[simple_rot as usize]
                    } else {
                        FaceNormal::D
                    };
                    rotate.facerot = (4u8.wrapping_sub(simple_rot)) & 3; // (-simple_rot) & 3
                    self.make_mesh_for_face(
                        rotate,
                        Face::Down,
                        v_off,
                        basevert,
                        &vmesh[Face::Down as usize],
                        mesh,
                        normal,
                    );
                }
            } else {
                if visible_faces & (1 << Face::Up as u8) != 0 {
                    rotate.facerot = simple_rot;
                    self.make_mesh_for_face(
                        rotate,
                        Face::Up,
                        v_off,
                        basevert,
                        &vmesh[Face::Up as usize],
                        mesh,
                        FaceNormal::U,
                    );
                }
                if visible_faces & (1 << Face::Down as u8) != 0 {
                    rotate.facerot = (4u8.wrapping_sub(simple_rot)) & 3;
                    self.make_mesh_for_face(
                        rotate,
                        Face::Down,
                        v_off,
                        basevert,
                        &vmesh[Face::Down as usize],
                        mesh,
                        FaceNormal::D,
                    );
                }
            }

            rotate.block = simple_rot;
            rotate.overlay = simple_rot;
            rotate.ecolor = simple_rot;
            rotate.facerot = 0;

            if visible_faces & (1 << Face::North as u8) != 0 {
                self.make_mesh_for_face(
                    rotate,
                    Face::North,
                    v_off,
                    basevert,
                    &vmesh[Face::North as usize],
                    mesh,
                    FaceNormal::N,
                );
            }
            if visible_faces & (1 << Face::South as u8) != 0 {
                self.make_mesh_for_face(
                    rotate,
                    Face::South,
                    v_off,
                    basevert,
                    &vmesh[Face::South as usize],
                    mesh,
                    FaceNormal::S,
                );
            }
            if visible_faces & (1 << Face::East as u8) != 0 {
                self.make_mesh_for_face(
                    rotate,
                    Face::East,
                    v_off,
                    basevert,
                    &vmesh[Face::East as usize],
                    mesh,
                    FaceNormal::E,
                );
            }
            if visible_faces & (1 << Face::West as u8) != 0 {
                self.make_mesh_for_face(
                    rotate,
                    Face::West,
                    v_off,
                    basevert,
                    &vmesh[Face::West as usize],
                    mesh,
                    FaceNormal::W,
                );
            }
        }

        // ---- crossed_pair ----
        if geo == Geom::CrossedPair as u8 {
            let basevert = VertexWord::encode(x as u32, y as u32, (z as u32) << 1, 0, 0);
            let rotate = Rot {
                block: rot,
                overlay: rot,
                ecolor: rot,
                ..Rot::default()
            };

            self.make_mesh_for_face(
                rotate,
                Face::North,
                v_off,
                basevert,
                &tables::VMESH_CROSSED_PAIR[Face::North as usize],
                mesh,
                FaceNormal::NeUCross,
            );
            self.make_mesh_for_face(
                rotate,
                Face::South,
                v_off,
                basevert,
                &tables::VMESH_CROSSED_PAIR[Face::South as usize],
                mesh,
                FaceNormal::SwUCross,
            );
            self.make_mesh_for_face(
                rotate,
                Face::East,
                v_off,
                basevert,
                &tables::VMESH_CROSSED_PAIR[Face::East as usize],
                mesh,
                FaceNormal::SeUCross,
            );
            self.make_mesh_for_face(
                rotate,
                Face::West,
                v_off,
                basevert,
                &tables::VMESH_CROSSED_PAIR[Face::West as usize],
                mesh,
                FaceNormal::NwUCross,
            );
        }
    }

    // -----------------------------------------------------------------------
    // 面属性计算（对应 C 的 stbvox_compute_mesh_face_value）
    // -----------------------------------------------------------------------

    fn compute_mesh_face_value(
        &self,
        rot: Rot,
        face: Face,
        v_off: i32,
        normal: FaceNormal,
    ) -> FaceWord {
        let cur = v_off as usize;
        let cur_bt = self.input.blocktype[cur];
        let bt_face = tables::ROTATE_FACE[face as usize][rot.block as usize];

        let mut facerot: u32 = rot.facerot as u32;

        // 颜色：V 基值 + 调色板非 0 覆盖（C::Color 决定存在哪些粒度）
        let color: u32 = if C::Color::FLAGS == 0 {
            0
        } else {
            self.input.resolve_color(cur, cur_bt, bt_face)
        };

        // tex1：B/F 调色板，缺省回退 blocktype
        let tex1: u32 = self.input.resolve_tex1(cur_bt, bt_face);

        // tex2：V > B > F > 0
        let tex2: u32 = if C::Tex2::FLAGS == 0 {
            0
        } else {
            self.input.resolve_tex2(cur, cur_bt, bt_face)
        };

        // side_texrot 仅作用于侧面（E/N/W/S）
        if C::SideTexrot::ANY && (face as u8) <= Face::South as u8 {
            facerot = self.input.resolve_facerot(face, cur, bt_face, facerot);
        }

        FaceWord::encode(tex1, tex2, color, normal as u32, facerot)
    }

    // -----------------------------------------------------------------------
    // 面生成（对应 C 的 stbvox_make_mesh_for_face）
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn make_mesh_for_face(
        &mut self,
        rot: Rot,
        face: Face,
        v_off: i32,
        vertbase: VertexWord,
        face_coord: &[VertexWord; 4],
        mesh: usize,
        normal: FaceNormal,
    ) {
        let face_data = self.compute_mesh_face_value(rot, face, v_off, normal);

        // 计算每顶点 texlerp（对应 C 中 p1[4] 的 7 条路径，v0.1 保留 4 条）
        let p1: [VertexWord; 4] = self.compute_texlerp(rot, face, v_off);

        // 预计算 AO 值（每顶点 6bit）
        let cur = v_off as usize;
        let ao: [u32; 4] = if let (true, Some(lighting)) = (C::Lighting::ON, self.input.lighting) {
            if lighting.at_vertices {
                let mut a = [0u32; 4];
                for (i, slot) in a.iter_mut().enumerate() {
                    *slot = (lighting.voxel
                        [(v_off + self.cube_vertex_offset[face as usize][i]) as usize]
                        & 63) as u32;
                }
                a
            } else {
                let mut a = [0u32; 4];
                for (i, slot) in a.iter_mut().enumerate() {
                    let vamb_base = cur + self.cube_vertex_offset[face as usize][i] as usize;
                    // (total + 2) >> 4：>>2 平均 4 采样，>>2 把 8bit 量化到 6bit
                    //（消边界检查：迭代器 sum 替代 4 次逐元素索引）
                    let total: u32 = self.vertex_gather_offset[face as usize]
                        .iter()
                        .map(|&o| lighting.voxel[(vamb_base as i32 + o) as usize] as u32)
                        .sum();
                    *slot = (total + 2) >> 4;
                }
                a
            }
        } else {
            [63u32; 4]
        };

        // 组装 quad（对应 C 的 stbvox_get_quad_vertex_pointer + FACE_ATTRIBUTE 交错写入）
        let mut words = [face_data.0; WORDS_PER_QUAD];
        let mut verts = [0u32; 4];
        for i in 0..4 {
            let v = vertbase
                .add(face_coord[i])
                .add(VertexWord::encode(0, 0, 0, ao[i], 0))
                .add(p1[i])
                .0;
            verts[i] = v;
            words[i * 2] = v;
        }
        self.emit_quad(mesh as u8, words, verts);
    }

    /// 把组装好的 quad 填入 `pending` 队列并累积 bounds（对应 C 的
    /// stbvox_get_quad_vertex_pointer 写入 + stbvox 的 bounds 记录，#7 修复为跨 yield 累积）。
    fn emit_quad(&mut self, mesh: u8, words: [u32; WORDS_PER_QUAD], verts: [u32; 4]) {
        debug_assert!(self.pending_len < self.pending.len(), "pending 队列溢出");
        self.pending[self.pending_len] = Quad { mesh, words };
        self.pending_len += 1;

        // bounds 累积：按 4 个顶点字的打包坐标扩张（顶点坐标即块内位置，
        // 无需额外几何信息；z 半格精度，>>1 还原），加全局坐标偏移。
        let off = [self.pos_x as f32, self.pos_y as f32, self.pos_z as f32];
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for &v in &verts {
            let w = VertexWord(v);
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

    /// 对应 C 中 texlerp 解析链（裁剪后保留：block_texlerp / block_texlerp_face / texlerp / 默认 7）。
    /// 优先级 B > F > V > 默认；`C::Texlerp::FLAGS` 决定存在哪些粒度。
    fn compute_texlerp(&self, rot: Rot, face: Face, v_off: i32) -> [VertexWord; 4] {
        let cur = v_off as usize;
        let cur_bt = self.input.blocktype[cur];

        if C::Texlerp::FLAGS != 0 {
            if let Some(t) = self.input.texlerp.block {
                let val = t[cur_bt as usize] as u32;
                return [VertexWord::encode(0, 0, 0, 0, val); 4];
            }
            if let Some(t) = self.input.texlerp.block_face {
                let bt_face = tables::ROTATE_FACE[face as usize][rot.block as usize];
                let val = t[cur_bt as usize][bt_face as usize] as u32;
                return [VertexWord::encode(0, 0, 0, 0, val); 4];
            }
            if let Some(t) = self.input.texlerp.voxel {
                let facelerp = (t[cur] >> tables::FACE_LERP[face as usize]) & 3;
                if facelerp == 3 {
                    // use_vert：v0.1 无 texlerp_vert3，走 vert_lerp_for_simple 分支
                    let mut out = [VertexWord::default(); 4];
                    for (i, slot) in out.iter_mut().enumerate() {
                        let off = self.cube_vertex_offset[face as usize][i];
                        let v = tables::VERT_LERP_FOR_SIMPLE
                            [(t[(v_off + off) as usize] >> 6) as usize]
                            as u32;
                        *slot = VertexWord::encode(0, 0, 0, 0, v);
                    }
                    return out;
                } else {
                    let v = tables::VERT_LERP_FOR_FACE_LERP[facelerp as usize] as u32;
                    return [VertexWord::encode(0, 0, 0, 0, v); 4];
                }
            }
        }
        // 默认：完全不混合 tex2
        [VertexWord::encode(0, 0, 0, 0, 7); 4]
    }

    // -----------------------------------------------------------------------
    // 输出缓冲管理
    // -----------------------------------------------------------------------

    /// 选择输出 mesh（对应 C 中 selector / block_selector / default_mesh 链）。
    fn select_mesh(&self, v_off: i32, bt: u8) -> usize {
        if C::Selector::ANY {
            self.input
                .resolve_selector(v_off as usize, bt, self.default_mesh)
        } else {
            self.default_mesh
        }
    }
}
