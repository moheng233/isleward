//! 核心网格化器，对应 C 的 `stbvox_mesh_maker` 与 `stbvox_make_mesh` 系列函数。
//!
//! 逐函数对照移植：
//!
//! | C 函数 | Rust 方法 |
//! |---|---|
//! | `stbvox_make_mesh` | [`MeshMaker::make_mesh`] |
//! | `stbvox_make_mesh_for_column` | [`MeshMaker::make_mesh_for_column`] |
//! | `stbvox_make_mesh_for_block` | [`MeshMaker::make_mesh_for_block`] |
//! | `stbvox_make_mesh_for_block_with_geo` | [`MeshMaker::make_mesh_for_block_with_geo`] |
//! | `stbvox_make_mesh_for_face` | [`MeshMaker::make_mesh_for_face`] |
//! | `stbvox_compute_mesh_face_value` | [`MeshMaker::compute_mesh_face_value`] |
//! | `stbvox_get_quad_vertex_pointer` | [`MeshMaker::alloc_quad`] |
//! | `stbvox_get_transform` / `stbvox_get_bounds` | [`MeshMaker::transform`] / [`MeshMaker::bounds`] |
//!
//! ## 输出缓冲模型
//!
//! stb 直接把顶点写入调用方提供的原始内存；Rust 版写 `&mut [u32]`，
//! 每 mesh 一个缓冲，quad 按 8 个 u32（4 顶点 + 4 面字交错）排布。
//! 缓冲写满时返回 [`MeshError::BufferFull`]，内部游标 `cur_*` 保持断点，
//! 调用方更换缓冲后再次调用 [`make_mesh`](MeshMaker::make_mesh) 即可续传。

use crate::encode::{FaceWord, VertexWord, WORDS_PER_QUAD};
use crate::geom::{Face, Geom};
use crate::input::VoxelInput;
use crate::tables::{self, FaceNormal};

/// 网格化错误。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MeshError {
    /// 输出缓冲已满。保存断点后可换缓冲续传。
    BufferFull,
    /// 输入无效（如缺少 blocktype、范围越界）。
    InvalidInput(&'static str),
}

/// 输出 mesh 槽位（opaque=0 / transparent=1，对应 C 的 STBVOX_MAX_MESHES=2）。
pub const MAX_MESHES: usize = 2;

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
/// 创建时通过 [`MeshMaker::new`] 绑定输入与范围，输出缓冲通过
/// [`set_buffer`](MeshMaker::set_buffer) 绑定；调用 [`make_mesh`](MeshMaker::make_mesh)
/// 执行网格化。
pub struct MeshMaker<'a> {
    input: VoxelInput<'a>,

    // 输入范围（含范围语义与 C 一致：低闭高开，读取 1 体素 halo）
    x0: i32,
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

    // 续传游标（对应 C 的 cur_x/cur_y/cur_z）
    cur_x: i32,
    cur_y: i32,
    cur_z: i32,

    default_mesh: usize,

    // 输出缓冲：每 mesh 一个 u32 切片 + 写入游标（u32 单位）
    buffers: [Option<&'a mut [u32]>; MAX_MESHES],
    cursors: [usize; MAX_MESHES],
}

impl<'a> MeshMaker<'a> {
    /// 创建网格化器。
    ///
    /// - `range` = (x0, y0, z0, x1, y1, z1)，低闭高开；x/y ≤ 127，z ≤ 255。
    /// - `x_stride`/`y_stride`：3D 数组步长（元素），z 恒为 1。
    pub fn new(
        input: VoxelInput<'a>,
        range: (i32, i32, i32, i32, i32, i32),
        x_stride: i32,
        y_stride: i32,
    ) -> Result<MeshMaker<'a>, MeshError> {
        if input.blocktype.is_none() {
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
            buffers: [None, None],
            cursors: [0; MAX_MESHES],
        })
    }

    /// 设置全局坐标（对应 C 的 `stbvox_set_mesh_coordinates`）。
    pub fn set_mesh_coordinates(&mut self, x: i32, y: i32, z: i32) {
        self.pos_x = x;
        self.pos_y = y;
        self.pos_z = z;
    }

    /// 绑定输出缓冲（对应 C 的 `stbvox_set_buffer`）。
    ///
    /// `mesh` 取值 0（opaque）或 1（transparent）。缓冲长度应为
    /// [`WORDS_PER_QUAD`] 的整数倍；多余尾部不会被写入。
    pub fn set_buffer(&mut self, mesh: usize, buffer: &'a mut [u32]) -> Result<(), MeshError> {
        if mesh >= MAX_MESHES {
            return Err(MeshError::InvalidInput("mesh 槽位越界"));
        }
        self.cursors[mesh] = 0;
        self.buffers[mesh] = Some(buffer);
        Ok(())
    }

    /// 设置默认输出 mesh（对应 C 的 `stbvox_set_default_mesh`）。
    pub fn set_default_mesh(&mut self, mesh: usize) {
        self.default_mesh = mesh;
    }

    /// 已写入的 quad 数（对应 C 的 `stbvox_get_quad_count`）。
    pub fn quad_count(&self, mesh: usize) -> usize {
        self.cursors[mesh] / WORDS_PER_QUAD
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

    /// mesh 全局包围盒（对应 C 的 `stbvox_get_bounds`），用于视锥剔除。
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

    // -----------------------------------------------------------------------
    // 主入口（对应 C 的 stbvox_make_mesh）
    // -----------------------------------------------------------------------

    /// 执行网格化。返回各 mesh 本次新写入的 quad 数。
    ///
    /// 若某 mesh 缓冲写满，返回 [`MeshError::BufferFull`]；此时内部断点保留，
    /// 更换该 mesh 缓冲后再次调用即可从断点续传。
    pub fn make_mesh(&mut self) -> Result<[usize; MAX_MESHES], MeshError> {
        let start = self.cursors;

        // 续传路径：从断点列继续（对应 C 中 cur_x>y0||cur_y>y0||cur_z>z0 的分支）
        if self.cur_x > self.x0 || self.cur_y > self.y0 || self.cur_z > self.z0 {
            self.make_mesh_for_column(self.cur_x, self.cur_y, self.cur_z)?;
            self.cur_y += 1;
            while self.cur_y < self.y1 {
                self.make_mesh_for_column(self.cur_x, self.cur_y, self.z0)?;
                self.cur_y += 1;
            }
            self.cur_x += 1;
        }

        let mut x = self.cur_x;
        while x < self.x1 {
            let mut y = self.y0;
            while y < self.y1 {
                match self.make_mesh_for_column(x, y, self.z0) {
                    Ok(()) => {}
                    Err(e @ MeshError::BufferFull) => {
                        self.cur_x = x;
                        self.cur_y = y;
                        return Err(e);
                    }
                    Err(e) => return Err(e),
                }
                y += 1;
            }
            self.cur_y = self.y0;
            x += 1;
        }
        self.cur_x = x;

        // 返回本次新写入的 quad 数（游标是 u32 单位，需除以 WORDS_PER_QUAD）
        Ok([
            (self.cursors[0] - start[0]) / WORDS_PER_QUAD,
            (self.cursors[1] - start[1]) / WORDS_PER_QUAD,
        ])
    }

    // -----------------------------------------------------------------------
    // 列扫描（对应 C 的 stbvox_make_mesh_for_column）
    // -----------------------------------------------------------------------

    fn make_mesh_for_column(&mut self, x: i32, y: i32, z0: i32) -> Result<(), MeshError> {
        let v_off = x * self.x_stride + y * self.y_stride;
        let ns_off = self.y_stride;
        let ew_off = self.x_stride;
        let bt = self
            .input
            .blocktype
            .ok_or(MeshError::InvalidInput("blocktype 缺失"))?;

        let idx = |o: i32| (v_off + o) as usize;

        if let Some(geo_arr) = self.input.geometry {
            for z in z0..self.z1 {
                let zc = idx(z);
                if bt[zc] != 0
                    && (bt[idx(z + ns_off)] == 0
                        || geo_arr[idx(z + ns_off)] & 15 == 0
                        || bt[idx(z - ns_off)] == 0
                        || geo_arr[idx(z - ns_off)] & 15 == 0
                        || bt[idx(z + ew_off)] == 0
                        || geo_arr[idx(z + ew_off)] & 15 == 0
                        || bt[idx(z - ew_off)] == 0
                        || geo_arr[idx(z - ew_off)] & 15 == 0
                        || bt[idx(z - 1)] == 0
                        || geo_arr[idx(z - 1)] & 15 == 0
                        || bt[idx(z + 1)] == 0
                        || geo_arr[idx(z + 1)] & 15 == 0)
                {
                    self.make_mesh_for_block_with_geo(x, y, z, v_off + z)?;
                }
            }
        } else if let Some(block_geo) = self.input.block_geometry {
            for z in z0..self.z1 {
                let zc = idx(z);
                if bt[zc] != 0
                    && (block_geo[bt[idx(z + ns_off)] as usize] != Geom::Solid as u8
                        || block_geo[bt[idx(z - ns_off)] as usize] != Geom::Solid as u8
                        || block_geo[bt[idx(z + ew_off)] as usize] != Geom::Solid as u8
                        || block_geo[bt[idx(z - ew_off)] as usize] != Geom::Solid as u8
                        || block_geo[bt[idx(z - 1)] as usize] != Geom::Solid as u8
                        || block_geo[bt[idx(z + 1)] as usize] != Geom::Solid as u8)
                {
                    self.make_mesh_for_block_with_geo(x, y, z, v_off + z)?;
                }
            }
        } else {
            for z in z0..self.z1 {
                let zc = idx(z);
                // 实心且至少一个邻居非实心
                if bt[zc] != 0
                    && (bt[idx(z + ns_off)] == 0
                        || bt[idx(z - ns_off)] == 0
                        || bt[idx(z + ew_off)] == 0
                        || bt[idx(z - ew_off)] == 0
                        || bt[idx(z - 1)] == 0
                        || bt[idx(z + 1)] == 0)
                {
                    self.make_mesh_for_block(x, y, z, v_off + z)?;
                }
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // 简单块路径（对应 C 的 stbvox_make_mesh_for_block）
    // -----------------------------------------------------------------------

    fn make_mesh_for_block(&mut self, x: i32, y: i32, z: i32, v_off: i32) -> Result<(), MeshError> {
        let ns_off = self.y_stride;
        let ew_off = self.x_stride;
        let bt = self.input.blocktype.unwrap();
        let base = (v_off) as usize;

        let basevert = VertexWord::encode(x as u32, y as u32, (z as u32) << 1, 0, 0);
        let mut rot = Rot::default();

        let mesh = self.select_mesh(v_off, bt[base]);

        // 先统计可见面数，再按实际面数预检容量（精确预检，缓冲利用最大化）。
        // 缓冲不足时整块不写入，游标保持在列断点，换缓冲后整列重来，
        // 保证"分段生成 == 一次生成"。
        let vis = [
            bt[(v_off + 1) as usize] == 0,      // Up
            bt[(v_off - 1) as usize] == 0,      // Down
            bt[(v_off + ns_off) as usize] == 0, // North
            bt[(v_off - ns_off) as usize] == 0, // South
            bt[(v_off + ew_off) as usize] == 0, // East
            bt[(v_off - ew_off) as usize] == 0, // West
        ];
        let cnt = vis.iter().filter(|&&v| v).count();
        self.ensure_quad_capacity(mesh, cnt)?;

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
            )?;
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
            )?;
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
            )?;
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
            )?;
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
            )?;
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
            )?;
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // 几何块路径（对应 C 的 stbvox_make_mesh_for_block_with_geo）
    // -----------------------------------------------------------------------

    fn make_mesh_for_block_with_geo(
        &mut self,
        x: i32,
        y: i32,
        z: i32,
        v_off: i32,
    ) -> Result<(), MeshError> {
        let ns_off = self.y_stride;
        let ew_off = self.x_stride;
        let bt = self.input.blocktype.unwrap();

        let idx = |o: i32| (v_off + o) as usize;
        let cur = idx(0); // v_off 本身

        let cur_bt = bt[cur];
        let mut nbt = [
            bt[idx(ew_off)],
            bt[idx(ns_off)],
            bt[idx(-ew_off)],
            bt[idx(-ns_off)],
            bt[idx(1)],
            bt[idx(-1)],
        ];

        // 采集几何与旋转
        let mut geo: u8;
        let rot: u8;
        let mut ngeo = [0u8; 6];
        let mut nrot = [0u8; 6];

        if let Some(geo_arr) = self.input.geometry {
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
        } else {
            let block_geo = self.input.block_geometry.unwrap();
            geo = block_geo[cur_bt as usize];
            for i in 0..6 {
                ngeo[i] = block_geo[nbt[i] as usize];
            }
            // 无 per-voxel 旋转源时，从 block_geometry 高 2 bit 取简单旋转
            rot = (geo >> 4) & 3;
            geo &= 15;
            for i in 0..6 {
                nrot[i] = (ngeo[i] >> 4) & 3;
                ngeo[i] &= 15;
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
            return Ok(());
        }

        let mesh = self.select_mesh(v_off, cur_bt);

        // ---- geo <= CeilSlopeNorthIsBottom：slab/slope 通用路径 ----
        if geo <= Geom::CeilSlopeNorthIsBottom as u8 {
            let mut vmesh = [[VertexWord::default(); 4]; 6];
            let simple_rot = rot;
            for i in 0..24 {
                let face = i / 4;
                let vert = i % 4;
                // C 用 ((u8*)VERTEX_SELECTOR)[i] 扁平化 [[_;4];6] 数组；
                // Rust 用 [face][vert] 二维索引等价（face=i/4, vert=i%4）。
                let sel = tables::VERTEX_SELECTOR[face][vert] as usize;
                let rvert = tables::ROTATE_VERTEX[sel][rot as usize] as usize;
                vmesh[face][vert] = tables::VMESH_PRE_VHEIGHT[face][vert]
                    .add(tables::GEOMETRY_VHEIGHT[geo as usize][rvert]);
            }

            let basevert = VertexWord::encode(x as u32, y as u32, (z as u32) << 1, 0, 0);
            // 精确预检：slab/slope 每可见面生成 1 个 quad
            self.ensure_quad_capacity(mesh, visible_faces.count_ones() as usize)?;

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
                    )?;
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
                    )?;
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
                    )?;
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
                    )?;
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
                )?;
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
                )?;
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
                )?;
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
                )?;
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

            self.ensure_quad_capacity(mesh, 4)?;

            self.make_mesh_for_face(
                rotate,
                Face::North,
                v_off,
                basevert,
                &tables::VMESH_CROSSED_PAIR[Face::North as usize],
                mesh,
                FaceNormal::NeUCross,
            )?;
            self.make_mesh_for_face(
                rotate,
                Face::South,
                v_off,
                basevert,
                &tables::VMESH_CROSSED_PAIR[Face::South as usize],
                mesh,
                FaceNormal::SwUCross,
            )?;
            self.make_mesh_for_face(
                rotate,
                Face::East,
                v_off,
                basevert,
                &tables::VMESH_CROSSED_PAIR[Face::East as usize],
                mesh,
                FaceNormal::SeUCross,
            )?;
            self.make_mesh_for_face(
                rotate,
                Face::West,
                v_off,
                basevert,
                &tables::VMESH_CROSSED_PAIR[Face::West as usize],
                mesh,
                FaceNormal::NwUCross,
            )?;
        }

        Ok(())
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
        let bt = self.input.blocktype.unwrap();
        let cur = v_off as usize;
        let cur_bt = bt[cur];
        let bt_face = tables::ROTATE_FACE[face as usize][rot.block as usize];

        let mut facerot: u32 = rot.facerot as u32;

        let mut color: u32 = match self.input.color {
            Some(c) => c[cur] as u32,
            None => 0,
        };

        let tex1: u32 = if let Some(t) = self.input.block_tex1 {
            t[cur_bt as usize] as u32
        } else if let Some(t) = self.input.block_tex1_face {
            t[cur_bt as usize][bt_face as usize] as u32
        } else {
            cur_bt as u32
        };

        let mut tex2: u32 = if let Some(t) = self.input.block_tex2 {
            t[cur_bt as usize] as u32
        } else if let Some(t) = self.input.block_tex2_face {
            t[cur_bt as usize][bt_face as usize] as u32
        } else {
            0
        };

        if let Some(t) = self.input.block_color {
            let mcol = t[cur_bt as usize];
            if mcol != 0 {
                color = mcol as u32;
            }
        } else if let Some(t) = self.input.block_color_face {
            let mcol = t[cur_bt as usize][bt_face as usize];
            if mcol != 0 {
                color = mcol as u32;
            }
        }

        if (face as u8) <= Face::South as u8 {
            if let Some(t) = self.input.side_texrot {
                facerot = (t[cur] >> (2 * face as u8)) as u32 & 3;
            } else if let Some(t) = self.input.block_side_texrot {
                facerot = (t[cur] >> (2 * bt_face)) as u32 & 3;
            }
        }

        if let Some(t) = self.input.tex2 {
            tex2 = t[cur] as u32;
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
    ) -> Result<(), MeshError> {
        let face_data = self.compute_mesh_face_value(rot, face, v_off, normal);

        // 计算每顶点 texlerp（对应 C 中 p1[4] 的 7 条路径，v0.1 保留 4 条）
        let p1: [VertexWord; 4] = self.compute_texlerp(rot, face, v_off);

        // 预计算 AO 值（每顶点 6bit）。必须在 alloc_quad 之前完成，
        // 因为 alloc 借用了 self.buffers，之后无法再访问 self 其它字段。
        let cur = v_off as usize;
        let ao: [u32; 4] = if let Some(lighting) = self.input.lighting {
            if self.input.lighting_at_vertices {
                let mut a = [0u32; 4];
                for (i, slot) in a.iter_mut().enumerate() {
                    *slot = (lighting[(v_off + self.cube_vertex_offset[face as usize][i]) as usize]
                        & 63) as u32;
                }
                a
            } else {
                let mut a = [0u32; 4];
                for (i, slot) in a.iter_mut().enumerate() {
                    let vamb_base = cur + self.cube_vertex_offset[face as usize][i] as usize;
                    let mut total: u32 = 0;
                    for j in 0..4 {
                        total += lighting[(vamb_base as i32
                            + self.vertex_gather_offset[face as usize][j])
                            as usize] as u32;
                    }
                    // (total + 2) >> 4：>>2 平均 4 采样，>>2 把 8bit 量化到 6bit
                    *slot = (total + 2) >> 4;
                }
                a
            }
        } else {
            [63u32; 4]
        };

        // 分配 quad，取得 4 个顶点槽位（对应 C 的 stbvox_get_quad_vertex_pointer）
        let mut mv = self.alloc_quad(mesh, face_data)?;
        for (i, slot) in mv.iter_mut().enumerate() {
            **slot = vertbase
                .add(face_coord[i])
                .add(VertexWord::encode(0, 0, 0, ao[i], 0))
                .add(p1[i])
                .0;
        }
        Ok(())
    }

    /// 对应 C 中 texlerp 解析链（裁剪后保留：block_texlerp / block_texlerp_face / texlerp / 默认 7）。
    fn compute_texlerp(&self, rot: Rot, face: Face, v_off: i32) -> [VertexWord; 4] {
        let bt = self.input.blocktype.unwrap();
        let cur = v_off as usize;
        let cur_bt = bt[cur];

        if let Some(t) = self.input.block_texlerp {
            let val = t[cur_bt as usize] as u32;
            return [VertexWord::encode(0, 0, 0, 0, val); 4];
        }
        if let Some(t) = self.input.block_texlerp_face {
            let bt_face = tables::ROTATE_FACE[face as usize][rot.block as usize];
            let val = t[cur_bt as usize][bt_face as usize] as u32;
            return [VertexWord::encode(0, 0, 0, 0, val); 4];
        }
        if let Some(t) = self.input.texlerp {
            let facelerp = (t[cur] >> tables::FACE_LERP[face as usize]) & 3;
            if facelerp == 3 {
                // use_vert：v0.1 无 texlerp_vert3，走 vert_lerp_for_simple 分支
                let mut out = [VertexWord::default(); 4];
                for (i, slot) in out.iter_mut().enumerate() {
                    let off = self.cube_vertex_offset[face as usize][i];
                    let v = tables::VERT_LERP_FOR_SIMPLE[(t[(v_off + off) as usize] >> 6) as usize]
                        as u32;
                    *slot = VertexWord::encode(0, 0, 0, 0, v);
                }
                return out;
            } else {
                let v = tables::VERT_LERP_FOR_FACE_LERP[facelerp as usize] as u32;
                return [VertexWord::encode(0, 0, 0, 0, v); 4];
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
        if let Some(s) = self.input.selector {
            (s[v_off as usize] & 15) as usize
        } else if let Some(s) = self.input.block_selector {
            (s[bt as usize] & 15) as usize
        } else {
            self.default_mesh
        }
    }

    /// 容量预检（对应 C 中 output_cur + size*N > output_end 的检查）。
    fn ensure_quad_capacity(&self, mesh: usize, quads: usize) -> Result<(), MeshError> {
        let buf = self.buffers[mesh]
            .as_ref()
            .ok_or(MeshError::InvalidInput("输出缓冲未绑定"))?;
        if self.cursors[mesh] + quads * WORDS_PER_QUAD > buf.len() {
            return Err(MeshError::BufferFull);
        }
        Ok(())
    }

    /// 分配一个 quad 并写入 4 份面字（对应 C 的 stbvox_get_quad_vertex_pointer +
    /// FACE_ATTRIBUTE 模式：face 作为第 2 顶点属性交错写入）。
    ///
    /// 返回 4 个顶点槽位（偶数索引 0/2/4/6）的可变引用。
    fn alloc_quad(&mut self, mesh: usize, face: FaceWord) -> Result<[&mut u32; 4], MeshError> {
        self.ensure_quad_capacity(mesh, 1)?;
        let buf = self.buffers[mesh].as_mut().unwrap();
        let start = self.cursors[mesh];
        let quad = &mut buf[start..start + WORDS_PER_QUAD];
        // 交错布局：[v0, f, v1, f, v2, f, v3, f]
        quad[1] = face.0;
        quad[3] = face.0;
        quad[5] = face.0;
        quad[7] = face.0;
        self.cursors[mesh] += WORDS_PER_QUAD;
        let [v0, _, v1, _, v2, _, v3, _] = quad else {
            unreachable!("WORDS_PER_QUAD 恒为 8");
        };
        Ok([v0, v1, v2, v3])
    }
}
