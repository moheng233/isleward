//! 核心网格化器，对应 C 的 `stbvox_mesh_maker` 与 `stbvox_make_mesh` 系列函数。
//!
//! v0.2 起改为拉取式输出：[`MeshMaker::next_quad`] 逐个返回 quad，调用方自行分桶/上传。

use core::marker::PhantomData;

use crate::encode::{FaceWord, VertexWord, WORDS_PER_QUAD};
use crate::geom::{Face, Geom};
use crate::input::{GeoSource, InputConfig, LightingSource, SelectorSource, SideTexrotSource, TexlerpSource, VoxelInput};
use crate::tables::{self, FaceNormal};

/// 网格化错误。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MeshError {
    /// 输入无效（如缺少 blocktype、范围越界）。
    InvalidInput(&'static str),
}

/// 输出 mesh 槽位（opaque=0 / transparent=1，对应 C 的 STBVOX_MAX_MESHES=2）。
pub const MAX_MESHES: usize = 2;

/// 单个 quad 的拉取式输出。
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Quad {
    /// 输出 mesh 索引。
    pub mesh: usize,
    /// 交错布局：`[v0, f, v1, f, v2, f, v3, f]`。
    pub words: [u32; WORDS_PER_QUAD],
}

/// C 中 `stbvox_rotate` 的等价物：4 组 2-bit 旋转。
#[derive(Clone, Copy, Default)]
struct Rot {
    block: u8,
    overlay: u8,
    facerot: u8,
    ecolor: u8,
}

/// 网格化器。`C` 为类型级输入配置。
pub struct MeshMaker<'a, C: InputConfig> {
    input: VoxelInput<'a>,

    // 输入范围（低闭高开，读取 1 体素 halo）
    x0: i32,
    y0: i32,
    z0: i32,
    x1: i32,
    y1: i32,
    z1: i32,

    // 数组步长
    x_stride: i32,
    y_stride: i32,

    // 预计算偏移
    cube_vertex_offset: [[i32; 4]; 6],
    vertex_gather_offset: [[i32; 4]; 6],

    // 全局坐标偏移
    pos_x: i32,
    pos_y: i32,
    pos_z: i32,

    // 迭代状态
    cur_x: i32,
    cur_y: i32,
    cur_z: i32,

    default_mesh: usize,

    pending_quads: [Quad; 6],
    pending_start: usize,
    pending_end: usize,

    _config: PhantomData<C>,
}

impl<'a, C: InputConfig> MeshMaker<'a, C> {
    /// 创建网格化器。
    pub fn new(
        input: VoxelInput<'a>,
        range: (i32, i32, i32, i32, i32, i32),
        x_stride: i32,
        y_stride: i32,
    ) -> Result<MeshMaker<'a, C>, MeshError> {
        if input.blocktype.is_empty() {
            return Err(MeshError::InvalidInput("blocktype 数组必需"));
        }
        let (x0, y0, z0, x1, y1, z1) = range;
        if x1 > 127 || y1 > 127 {
            return Err(MeshError::InvalidInput(
                "x/y 范围超过 127（7 bit 坐标限制）",
            ));
        }
        if z1 > 255 {
            return Err(MeshError::InvalidInput("z 范围超过 255"));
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
            x0,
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
            pending_quads: [Quad::default(); 6],
            pending_start: 0,
            pending_end: 0,
            _config: PhantomData,
        })
    }

    /// 设置全局坐标（对应 C 的 `stbvox_set_mesh_coordinates`）。
    pub fn set_mesh_coordinates(&mut self, x: i32, y: i32, z: i32) {
        self.pos_x = x;
        self.pos_y = y;
        self.pos_z = z;
    }

    /// 设置默认输出 mesh。
    pub fn set_default_mesh(&mut self, mesh: usize) {
        self.default_mesh = mesh.min(MAX_MESHES - 1);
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

    /// 当前请求范围的包围盒。
    pub fn bounds(&self) -> [[f32; 3]; 2] {
        [
            [
                (self.pos_x + self.x0) as f32,
                (self.pos_y + self.y0) as f32,
                (self.pos_z + self.z0) as f32,
            ],
            [
                (self.pos_x + self.x1) as f32,
                (self.pos_y + self.y1) as f32,
                (self.pos_z + self.z1) as f32,
            ],
        ]
    }

    /// 拉取下一个 quad；遍历完成后返回 `None`。
    pub fn next_quad(&mut self) -> Option<Quad> {
        if let Some(quad) = self.pop_pending() {
            return Some(quad);
        }

        while self.cur_x < self.x1 {
            while self.cur_y < self.y1 {
                while self.cur_z < self.z1 {
                    let x = self.cur_x;
                    let y = self.cur_y;
                    let z = self.cur_z;
                    self.cur_z += 1;
                    let v_off = x * self.x_stride + y * self.y_stride + z;
                    self.prepare_block_at(x, y, z, v_off);
                    if let Some(quad) = self.pop_pending() {
                        return Some(quad);
                    }
                }
                self.cur_z = self.z0;
                self.cur_y += 1;
            }
            self.cur_y = self.y0;
            self.cur_x += 1;
        }
        None
    }

    /// 遍历剩余全部 quad。
    pub fn for_each_quad(&mut self, mut f: impl FnMut(Quad)) {
        while let Some(quad) = self.next_quad() {
            f(quad);
        }
    }

    fn pop_pending(&mut self) -> Option<Quad> {
        if self.pending_start >= self.pending_end {
            self.pending_start = 0;
            self.pending_end = 0;
            return None;
        }
        let quad = self.pending_quads[self.pending_start];
        self.pending_start += 1;
        if self.pending_start >= self.pending_end {
            self.pending_start = 0;
            self.pending_end = 0;
        }
        Some(quad)
    }

    fn push_pending(&mut self, quad: Quad) {
        self.pending_quads[self.pending_end] = quad;
        self.pending_end += 1;
    }

    fn prepare_block_at(&mut self, x: i32, y: i32, z: i32, v_off: i32) {
        let bt = self.input.blocktype;
        let cur = v_off as usize;
        if bt[cur] == 0 {
            return;
        }

        let ns_off = self.y_stride;
        let ew_off = self.x_stride;
        let idx = |o: i32| (v_off + o) as usize;

        if C::USE_GEOMETRY {
            match self.input.geometry {
                GeoSource::PerVoxel(geo_arr) => {
                    if bt[idx(ns_off)] == 0
                        || geo_arr[idx(ns_off)] & 15 == 0
                        || bt[idx(-ns_off)] == 0
                        || geo_arr[idx(-ns_off)] & 15 == 0
                        || bt[idx(ew_off)] == 0
                        || geo_arr[idx(ew_off)] & 15 == 0
                        || bt[idx(-ew_off)] == 0
                        || geo_arr[idx(-ew_off)] & 15 == 0
                        || bt[idx(-1)] == 0
                        || geo_arr[idx(-1)] & 15 == 0
                        || bt[idx(1)] == 0
                        || geo_arr[idx(1)] & 15 == 0
                    {
                        self.make_mesh_for_block_with_geo(x, y, z, v_off);
                    }
                    return;
                }
                GeoSource::PerBlock(block_geo) => {
                    if block_geo[bt[idx(ns_off)] as usize] != Geom::Solid as u8
                        || block_geo[bt[idx(-ns_off)] as usize] != Geom::Solid as u8
                        || block_geo[bt[idx(ew_off)] as usize] != Geom::Solid as u8
                        || block_geo[bt[idx(-ew_off)] as usize] != Geom::Solid as u8
                        || block_geo[bt[idx(-1)] as usize] != Geom::Solid as u8
                        || block_geo[bt[idx(1)] as usize] != Geom::Solid as u8
                    {
                        self.make_mesh_for_block_with_geo(x, y, z, v_off);
                    }
                    return;
                }
                GeoSource::Absent => {}
            }
        }

        if bt[idx(ns_off)] == 0
            || bt[idx(-ns_off)] == 0
            || bt[idx(ew_off)] == 0
            || bt[idx(-ew_off)] == 0
            || bt[idx(-1)] == 0
            || bt[idx(1)] == 0
        {
            self.make_mesh_for_block(x, y, z, v_off);
        }
    }

    fn make_mesh_for_block(&mut self, x: i32, y: i32, z: i32, v_off: i32) {
        let ns_off = self.y_stride;
        let ew_off = self.x_stride;
        let bt = self.input.blocktype;
        let base = v_off as usize;

        let basevert = VertexWord::encode(x as u32, y as u32, (z as u32) << 1, 0, 0);
        let mut rot = Rot::default();
        let mesh = self.select_mesh(v_off, bt[base]);

        let vis = [
            bt[(v_off + 1) as usize] == 0,
            bt[(v_off - 1) as usize] == 0,
            bt[(v_off + ns_off) as usize] == 0,
            bt[(v_off - ns_off) as usize] == 0,
            bt[(v_off + ew_off) as usize] == 0,
            bt[(v_off - ew_off) as usize] == 0,
        ];

        let vmesh = &tables::VMESH_DELTA_HALF_Z;

        if vis[0] {
            rot.facerot = 0;
            self.push_face(rot, Face::Up, v_off, basevert, &vmesh[Face::Up as usize], mesh, FaceNormal::U);
        }
        if vis[1] {
            rot.facerot = 0;
            self.push_face(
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
            self.push_face(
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
            self.push_face(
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
            self.push_face(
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
            self.push_face(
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

    fn make_mesh_for_block_with_geo(&mut self, x: i32, y: i32, z: i32, v_off: i32) {
        let ns_off = self.y_stride;
        let ew_off = self.x_stride;
        let bt = self.input.blocktype;

        let idx = |o: i32| (v_off + o) as usize;
        let cur = idx(0);
        let cur_bt = bt[cur];
        let mut nbt = [
            bt[idx(ew_off)],
            bt[idx(ns_off)],
            bt[idx(-ew_off)],
            bt[idx(-ns_off)],
            bt[idx(1)],
            bt[idx(-1)],
        ];

        let mut geo: u8;
        let rot: u8;
        let mut ngeo = [0u8; 6];
        let mut nrot = [0u8; 6];

        match self.input.geometry {
            GeoSource::PerVoxel(geo_arr) => {
                geo = geo_arr[cur];
                for i in 0..6 {
                    ngeo[i] = geo_arr[idx([ew_off, ns_off, -ew_off, -ns_off, 1, -1][i])];
                }
                rot = (geo >> 4) & 3;
                geo &= 15;
                for i in 0..6 {
                    nrot[i] = (ngeo[i] >> 4) & 3;
                    ngeo[i] &= 15;
                }
            }
            GeoSource::PerBlock(block_geo) => {
                geo = block_geo[cur_bt as usize];
                for i in 0..6 {
                    ngeo[i] = block_geo[nbt[i] as usize];
                }
                rot = (geo >> 4) & 3;
                geo &= 15;
                for i in 0..6 {
                    nrot[i] = (ngeo[i] >> 4) & 3;
                    ngeo[i] &= 15;
                }
            }
            GeoSource::Absent => unreachable!("几何路径不应以 Absent 进入"),
        }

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

        if geo <= Geom::CeilSlopeNorthIsBottom as u8 {
            let mut vmesh = [[VertexWord::default(); 4]; 6];
            let simple_rot = rot;
            for i in 0..24 {
                let face = i / 4;
                let vert = i % 4;
                let sel = tables::VERTEX_SELECTOR[face][vert] as usize;
                let rvert = tables::ROTATE_VERTEX[sel][rot as usize] as usize;
                vmesh[face][vert] = tables::VMESH_PRE_VHEIGHT[face][vert]
                    .add(tables::GEOMETRY_VHEIGHT[geo as usize][rvert]);
            }

            let basevert = VertexWord::encode(x as u32, y as u32, (z as u32) << 1, 0, 0);
            let mut rotate = Rot::default();

            if geo >= Geom::FloorSlopeNorthIsTop as u8 {
                if visible_faces & (1 << Face::Up as u8) != 0 {
                    let normal = if geo == Geom::FloorSlopeNorthIsTop as u8 {
                        tables::FLOOR_SLOPE_FOR_ROT[simple_rot as usize]
                    } else {
                        FaceNormal::U
                    };
                    rotate.facerot = simple_rot;
                    self.push_face(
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
                    rotate.facerot = (4u8.wrapping_sub(simple_rot)) & 3;
                    self.push_face(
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
                    self.push_face(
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
                    self.push_face(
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
                self.push_face(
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
                self.push_face(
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
                self.push_face(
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
                self.push_face(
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

        if geo == Geom::CrossedPair as u8 {
            let basevert = VertexWord::encode(x as u32, y as u32, (z as u32) << 1, 0, 0);
            let rotate = Rot {
                block: rot,
                overlay: rot,
                ecolor: rot,
                ..Rot::default()
            };

            self.push_face(
                rotate,
                Face::North,
                v_off,
                basevert,
                &tables::VMESH_CROSSED_PAIR[Face::North as usize],
                mesh,
                FaceNormal::NeUCross,
            );
            self.push_face(
                rotate,
                Face::South,
                v_off,
                basevert,
                &tables::VMESH_CROSSED_PAIR[Face::South as usize],
                mesh,
                FaceNormal::SwUCross,
            );
            self.push_face(
                rotate,
                Face::East,
                v_off,
                basevert,
                &tables::VMESH_CROSSED_PAIR[Face::East as usize],
                mesh,
                FaceNormal::SeUCross,
            );
            self.push_face(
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

    fn compute_mesh_face_value(&self, rot: Rot, face: Face, v_off: i32, normal: FaceNormal) -> FaceWord {
        let bt = self.input.blocktype;
        let cur = v_off as usize;
        let cur_bt = bt[cur];
        let bt_face = tables::ROTATE_FACE[face as usize][rot.block as usize];
        let mut facerot = rot.facerot as u32;

        let color = if C::USE_COLOR {
            self.input.color.resolve(cur, cur_bt, bt_face, 0)
        } else {
            0
        };

        let tex1 = if C::USE_TEX1 {
            self.input.tex1.resolve(cur, cur_bt, bt_face, cur_bt as u32)
        } else {
            cur_bt as u32
        };

        let tex2 = if C::USE_TEX2 {
            self.input.tex2.resolve(cur, cur_bt, bt_face, 0)
        } else {
            0
        };

        if C::USE_SIDE_TEXROT && (face as u8) <= Face::South as u8 {
            match self.input.side_texrot {
                SideTexrotSource::Absent => {}
                SideTexrotSource::PerVoxel(data) => {
                    facerot = ((data[cur] >> (2 * face as u8)) & 3) as u32;
                }
                SideTexrotSource::PerBlock(data) => {
                    facerot = ((data[cur] >> (2 * bt_face)) & 3) as u32;
                }
            }
        }

        FaceWord::encode(tex1, tex2, color, normal as u32, facerot)
    }

    fn push_face(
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
        let p1 = self.compute_texlerp(rot, face, v_off);
        let ao = self.compute_ao(face, v_off);

        let mut words = [0u32; WORDS_PER_QUAD];
        for i in 0..4 {
            words[i * 2] = vertbase
                .add(face_coord[i])
                .add(VertexWord::encode(0, 0, 0, ao[i], 0))
                .add(p1[i])
                .0;
            words[i * 2 + 1] = face_data.0;
        }
        self.push_pending(Quad { mesh, words });
    }

    fn compute_ao(&self, face: Face, v_off: i32) -> [u32; 4] {
        if !C::USE_LIGHTING {
            return [63u32; 4];
        }
        match self.input.lighting {
            LightingSource::Absent => [63u32; 4],
            LightingSource::PerVertex(lighting) => {
                let mut a = [0u32; 4];
                for (i, slot) in a.iter_mut().enumerate() {
                    *slot =
                        (lighting[(v_off + self.cube_vertex_offset[face as usize][i]) as usize] & 63) as u32;
                }
                a
            }
            LightingSource::PerVoxel(lighting) => {
                let cur = v_off as usize;
                let mut a = [0u32; 4];
                for (i, slot) in a.iter_mut().enumerate() {
                    let vamb_base = cur + self.cube_vertex_offset[face as usize][i] as usize;
                    let mut total: u32 = 0;
                    for j in 0..4 {
                        total += lighting[(vamb_base as i32 + self.vertex_gather_offset[face as usize][j])
                            as usize] as u32;
                    }
                    *slot = (total + 2) >> 4;
                }
                a
            }
        }
    }

    fn compute_texlerp(&self, rot: Rot, face: Face, v_off: i32) -> [VertexWord; 4] {
        if !C::USE_TEXLERP {
            return [VertexWord::encode(0, 0, 0, 0, 7); 4];
        }

        let bt = self.input.blocktype;
        let cur = v_off as usize;
        let cur_bt = bt[cur];

        match self.input.texlerp {
            TexlerpSource::Absent => [VertexWord::encode(0, 0, 0, 0, 7); 4],
            TexlerpSource::PerBlock(data) => {
                let val = data[cur_bt as usize] as u32;
                [VertexWord::encode(0, 0, 0, 0, val); 4]
            }
            TexlerpSource::PerBlockFace(data) => {
                let bt_face = tables::ROTATE_FACE[face as usize][rot.block as usize];
                let val = data[cur_bt as usize][bt_face as usize] as u32;
                [VertexWord::encode(0, 0, 0, 0, val); 4]
            }
            TexlerpSource::PerVoxel(data) => {
                let facelerp = (data[cur] >> tables::FACE_LERP[face as usize]) & 3;
                if facelerp == 3 {
                    let mut out = [VertexWord::default(); 4];
                    for (i, slot) in out.iter_mut().enumerate() {
                        let off = self.cube_vertex_offset[face as usize][i];
                        let v = tables::VERT_LERP_FOR_SIMPLE[(data[(v_off + off) as usize] >> 6) as usize]
                            as u32;
                        *slot = VertexWord::encode(0, 0, 0, 0, v);
                    }
                    out
                } else {
                    let v = tables::VERT_LERP_FOR_FACE_LERP[facelerp as usize] as u32;
                    [VertexWord::encode(0, 0, 0, 0, v); 4]
                }
            }
        }
    }

    fn select_mesh(&self, v_off: i32, bt: u8) -> usize {
        if !C::USE_SELECTOR {
            return self.default_mesh;
        }
        match self.input.selector {
            SelectorSource::Absent => self.default_mesh,
            selector => selector.resolve(v_off as usize, bt, self.default_mesh),
        }
    }
}
