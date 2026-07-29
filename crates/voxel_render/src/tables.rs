//! 静态查询表，逐表移植自 stb_voxel_render.h v0.89。
//!
//! 每张表都标注了对应的 C 变量名以便对照。保留原作者注释。
//!
//! 位打包顶点值（[`crate::encode::VertexWord`]）的表项在编译期由
//! `encode` 常量函数生成，保证与 C 版 `stbvox_vertex_encode` 位布局完全一致。

use crate::encode::VertexWord;
use crate::geom::{FaceType, Geom};

// ---------------------------------------------------------------------------
// 法线/面标识（对应 C 的 STBVF_* 枚举）
// ---------------------------------------------------------------------------

/// 法线表索引 + 纹理投影模式标识。
///
/// 低 3 位必须是 `e, n, w, s, u, d, u, d`（用于 texgen 选择），
/// 全部 5 位用于从 [`NORMALS`] 表取法线。
/// 对应 C 的 `enum { STBVF_e, ... }`。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum FaceNormal {
    E = 0,
    N = 1,
    W = 2,
    S = 3,
    U = 4,
    D = 5,
    Eu = 6,
    Ed = 7,

    EuWall = 8,
    NuWall = 9,
    WuWall = 10,
    SuWall = 11,
    NeU = 12,
    NeD = 13,
    Nu = 14,
    Nd = 15,

    EdWall = 16,
    NdWall = 17,
    WdWall = 18,
    SdWall = 19,
    NwU = 20,
    NwD = 21,
    Wu = 22,
    Wd = 23,

    NeUCross = 24,
    NwUCross = 25,
    SwUCross = 26,
    SeUCross = 27,
    SwU = 28,
    SwD = 29,
    Su = 30,
    Sd = 31,
}

impl FaceNormal {
    /// 对应 C 中 `STBVF_se_u = STBVF_su` 的别名（编码位数不足，投影正确但法线共用）。
    pub const SE_U: FaceNormal = FaceNormal::Su;
    /// 对应 C 中 `STBVF_se_d = STBVF_sd` 的别名。
    pub const SE_D: FaceNormal = FaceNormal::Sd;
}

// ---------------------------------------------------------------------------
// 纹理投影（对应 C 的 stbvox_default_texgen[2][32][3]）
// ---------------------------------------------------------------------------

/// 纹理坐标投影向量表。`TEXGEN_S[i]` 与 `TEXGEN_T[i]` 是一对，
/// 由 face_info 低 3 位索引（e/n/w/s/u/d 及旋转组合）。
/// 对应 C 的 `stbvox_default_texgen[2][32][3]`。
pub const TEXGEN_S: [[f32; 3]; 32] = [
    [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0],
    [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0],
    [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0],
    [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0],

    [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0],
    [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0],
    [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
];

/// 见 [`TEXGEN_S`]。对应 C 的 `stbvox_default_texgen[1]`。
pub const TEXGEN_T: [[f32; 3]; 32] = [
    [0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0],
    [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0],
    [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0],

    [0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0],
];

// ---------------------------------------------------------------------------
// 法线表（对应 C 的 stbvox_default_normals[32][3]）
// ---------------------------------------------------------------------------

const RSQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
const RSQRT3: f32 = 0.577_350_26;

/// 32 项法线表，按 [`FaceNormal`] 索引。对应 C 的 `stbvox_default_normals`。
pub const NORMALS: [[f32; 3]; 32] = [
    [1.0, 0.0, 0.0],  // east
    [0.0, 1.0, 0.0],  // north
    [-1.0, 0.0, 0.0], // west
    [0.0, -1.0, 0.0], // south
    [0.0, 0.0, 1.0],  // up
    [0.0, 0.0, -1.0], // down
    [RSQRT2, 0.0, RSQRT2],  // east & up
    [RSQRT2, 0.0, -RSQRT2], // east & down

    [RSQRT2, 0.0, RSQRT2],   // east & up
    [0.0, RSQRT2, RSQRT2],   // north & up
    [-RSQRT2, 0.0, RSQRT2],  // west & up
    [0.0, -RSQRT2, RSQRT2],  // south & up
    [RSQRT3, RSQRT3, RSQRT3],   // ne & up
    [RSQRT3, RSQRT3, -RSQRT3],  // ne & down
    [0.0, RSQRT2, RSQRT2],      // north & up
    [0.0, RSQRT2, -RSQRT2],     // north & down

    [RSQRT2, 0.0, -RSQRT2],   // east & down
    [0.0, RSQRT2, -RSQRT2],   // north & down
    [-RSQRT2, 0.0, -RSQRT2],  // west & down
    [0.0, -RSQRT2, -RSQRT2],  // south & down
    [-RSQRT3, RSQRT3, RSQRT3],   // NW & up
    [-RSQRT3, RSQRT3, -RSQRT3],  // NW & down
    [-RSQRT2, 0.0, RSQRT2],      // west & up
    [-RSQRT2, 0.0, -RSQRT2],     // west & down

    [RSQRT3, RSQRT3, RSQRT3],    // NE & up crossed
    [-RSQRT3, RSQRT3, RSQRT3],   // NW & up crossed
    [-RSQRT3, -RSQRT3, RSQRT3],  // SW & up crossed
    [RSQRT3, -RSQRT3, RSQRT3],   // SE & up crossed
    [-RSQRT3, -RSQRT3, RSQRT3],  // SW & up
    [-RSQRT3, -RSQRT3, -RSQRT3], // SW & down
    [0.0, -RSQRT2, RSQRT2],      // south & up
    [0.0, -RSQRT2, -RSQRT2],     // south & down
];

// ---------------------------------------------------------------------------
// 默认纹理缩放（对应 C 的 stbvox_default_texscale[128][4]）
// ---------------------------------------------------------------------------

/// 默认纹理缩放表，128 项全部 `{1,1,0,0}`。
/// x: tex1 缩放；y: tex2 缩放；z: tex2 混合模式（0=alpha 合成，1=multiply）。
/// 对应 C 的 `stbvox_default_texscale`。
pub const DEFAULT_TEXSCALE: [[f32; 4]; 128] = [[1.0, 1.0, 0.0, 0.0]; 128];

// ---------------------------------------------------------------------------
// 默认调色板（对应 C 的 stbvox_default_palette_compact[64][3]）
// ---------------------------------------------------------------------------

/// 64 色默认调色板（紧凑 u8 RGB）。对应 C 的 `stbvox_default_palette_compact`。
pub const DEFAULT_PALETTE_COMPACT: [[u8; 3]; 64] = [
    [255, 255, 255], [238, 238, 238], [221, 221, 221], [204, 204, 204],
    [187, 187, 187], [170, 170, 170], [153, 153, 153], [136, 136, 136],
    [119, 119, 119], [102, 102, 102], [85, 85, 85],    [68, 68, 68],
    [51, 51, 51],    [34, 34, 34],    [17, 17, 17],    [0, 0, 0],
    [255, 240, 240], [255, 220, 220], [255, 160, 160], [255, 32, 32],
    [200, 120, 160], [200, 60, 150],  [220, 100, 130], [255, 0, 128],
    [240, 240, 255], [220, 220, 255], [160, 160, 255], [32, 32, 255],
    [120, 160, 200], [60, 150, 200],  [100, 130, 220], [0, 128, 255],
    [240, 255, 240], [220, 255, 220], [160, 255, 160], [32, 255, 32],
    [160, 200, 120], [150, 200, 60],  [130, 220, 100], [128, 255, 0],
    [255, 255, 240], [255, 255, 220], [220, 220, 180], [255, 255, 32],
    [200, 160, 120], [200, 150, 60],  [220, 130, 100], [255, 128, 0],
    [255, 240, 255], [255, 220, 255], [220, 180, 220], [255, 32, 255],
    [160, 120, 200], [150, 60, 200],  [130, 100, 220], [128, 0, 255],
    [240, 255, 255], [220, 255, 255], [180, 220, 220], [32, 255, 255],
    [120, 200, 160], [60, 200, 150],  [100, 220, 130], [0, 255, 128],
];

/// 展开为 f32 RGBA（A=1.0）。对应 C 运行期 `stbvox_build_default_palette` 的结果。
pub const DEFAULT_PALETTE: [[f32; 4]; 64] = {
    let mut out = [[0.0f32; 4]; 64];
    let mut i = 0;
    while i < 64 {
        out[i][0] = DEFAULT_PALETTE_COMPACT[i][0] as f32 / 255.0;
        out[i][1] = DEFAULT_PALETTE_COMPACT[i][1] as f32 / 255.0;
        out[i][2] = DEFAULT_PALETTE_COMPACT[i][2] as f32 / 255.0;
        out[i][3] = 1.0;
        i += 1;
    }
    out
};

// ---------------------------------------------------------------------------
// 默认环境光/雾（对应 C 的 stbvox_default_ambient[4][4]）
// ---------------------------------------------------------------------------

/// 默认环境光与雾参数。
/// [0]: 平行光方向（取反）；[1]: 平行光颜色；[2]: 恒定环境色；[3]: 雾色 + 雾距离平方倒数。
/// 对应 C 的 `stbvox_default_ambient`。
pub const DEFAULT_AMBIENT: [[f32; 4]; 4] = [
    [0.0, 0.0, 1.0, 0.0],                    // reversed lighting direction
    [0.5, 0.5, 0.5, 0.0],                    // directional color
    [0.5, 0.5, 0.5, 0.0],                    // constant color
    [0.5, 0.5, 0.5, 1.0 / 1000.0 / 1000.0],  // fog data for simple_fog
];

// ---------------------------------------------------------------------------
// 面旋转（对应 C 的 stbvox_rotate_face[6][4]）
// ---------------------------------------------------------------------------

/// `ROTATE_FACE[face][rot]`：面按 2-bit 旋转后的面索引。
/// 对侧面等价于 `(face + rot) & 3`；up/down 面旋转不变。
/// 对应 C 的 `stbvox_rotate_face` / `STBVOX_ROTATE` 宏。
pub const ROTATE_FACE: [[u8; 4]; 6] = [
    [0, 1, 2, 3],
    [1, 2, 3, 0],
    [2, 3, 0, 1],
    [3, 0, 1, 2],
    [4, 4, 4, 4],
    [5, 5, 5, 5],
];

// ---------------------------------------------------------------------------
// 顶点向量与选择器（对应 C 的 stbvox_vertex_vector / stbvox_vertex_selector）
// ---------------------------------------------------------------------------

/// 每个面 4 个顶点的体素内偏移（x, y, z），z 以整格为单位。
/// 对应 C 的 `stbvox_vertex_vector[6][4][3]`。
pub const VERTEX_VECTOR: [[[u8; 3]; 4]; 6] = [
    [[1, 0, 1], [1, 1, 1], [1, 1, 0], [1, 0, 0]], // east
    [[1, 1, 1], [0, 1, 1], [0, 1, 0], [1, 1, 0]], // north
    [[0, 1, 1], [0, 0, 1], [0, 0, 0], [0, 1, 0]], // west
    [[0, 0, 1], [1, 0, 1], [1, 0, 0], [0, 0, 0]], // south
    [[0, 1, 1], [1, 1, 1], [1, 0, 1], [0, 0, 1]], // up
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], // down
];

/// 与 [`VERTEX_VECTOR`] 相同数据，但坐标按 zyx 二进制数读取（立方体 8 顶点索引）。
/// 对应 C 的 `stbvox_vertex_selector[6][4]`。
pub const VERTEX_SELECTOR: [[u8; 4]; 6] = [
    [5, 7, 3, 1],
    [7, 6, 2, 3],
    [6, 4, 0, 2],
    [4, 5, 1, 0],
    [6, 7, 5, 4],
    [0, 1, 3, 2],
];

// ---------------------------------------------------------------------------
// 网格增量表（对应 C 的 stbvox_vmesh_delta_* / stbvox_vmesh_pre_vheight）
//
// 全部是编译期由 VertexWord::encode 生成的打包值，与 C 的
// stbvox_vertex_encode(x,y,z,0,0) 完全一致。z 以半格为单位（PRECISION_Z=1）。
// ---------------------------------------------------------------------------

const fn vw(x: u32, y: u32, z: u32) -> VertexWord {
    VertexWord::encode(x, y, z, 0, 0)
}

/// 普通立方体每面 4 顶点增量（z 以半格为单位，顶面 z=2）。
/// 对应 C 的 `stbvox_vmesh_delta_normal[6][4]`（在 PRECISION_Z=1 时实际使用
/// 的是 `stbvox_vmesh_delta_half_z`，见下）。
pub const VMESH_DELTA_NORMAL: [[VertexWord; 4]; 6] = [
    [vw(1, 0, 1), vw(1, 1, 1), vw(1, 1, 0), vw(1, 0, 0)],
    [vw(1, 1, 1), vw(0, 1, 1), vw(0, 1, 0), vw(1, 1, 0)],
    [vw(0, 1, 1), vw(0, 0, 1), vw(0, 0, 0), vw(0, 1, 0)],
    [vw(0, 0, 1), vw(1, 0, 1), vw(1, 0, 0), vw(0, 0, 0)],
    [vw(0, 1, 1), vw(1, 1, 1), vw(1, 0, 1), vw(0, 0, 1)],
    [vw(0, 0, 0), vw(1, 0, 0), vw(1, 1, 0), vw(0, 1, 0)],
];

/// 半格 z 精度的立方体每面 4 顶点增量（顶面 z=2，即 1 整格）。
/// 对应 C 的 `stbvox_vmesh_delta_half_z[6][4]`，PRECISION_Z=1 时简单路径使用。
pub const VMESH_DELTA_HALF_Z: [[VertexWord; 4]; 6] = [
    [vw(1, 0, 2), vw(1, 1, 2), vw(1, 1, 0), vw(1, 0, 0)],
    [vw(1, 1, 2), vw(0, 1, 2), vw(0, 1, 0), vw(1, 1, 0)],
    [vw(0, 1, 2), vw(0, 0, 2), vw(0, 0, 0), vw(0, 1, 0)],
    [vw(0, 0, 2), vw(1, 0, 2), vw(1, 0, 0), vw(0, 0, 0)],
    [vw(0, 1, 2), vw(1, 1, 2), vw(1, 0, 2), vw(0, 0, 2)],
    [vw(0, 0, 0), vw(1, 0, 0), vw(1, 1, 0), vw(0, 1, 0)],
];

/// 几何路径（slab/slope）基础增量，z 全为 0，高度由 [`GEOMETRY_VHEIGHT`] 叠加。
/// 对应 C 的 `stbvox_vmesh_pre_vheight[6][4]`。
pub const VMESH_PRE_VHEIGHT: [[VertexWord; 4]; 6] = [
    [vw(1, 0, 0), vw(1, 1, 0), vw(1, 1, 0), vw(1, 0, 0)],
    [vw(1, 1, 0), vw(0, 1, 0), vw(0, 1, 0), vw(1, 1, 0)],
    [vw(0, 1, 0), vw(0, 0, 0), vw(0, 0, 0), vw(0, 1, 0)],
    [vw(0, 0, 0), vw(1, 0, 0), vw(1, 0, 0), vw(0, 0, 0)],
    [vw(0, 1, 0), vw(1, 1, 0), vw(1, 0, 0), vw(0, 0, 0)],
    [vw(0, 0, 0), vw(1, 0, 0), vw(1, 1, 0), vw(0, 1, 0)],
];

/// crossed_pair（X 形植物）专用 4 面对角增量。第 5/6 项不使用（保留非退化值防误生成）。
/// 对应 C 的 `stbvox_vmesh_crossed_pair[6][4]`。
pub const VMESH_CROSSED_PAIR: [[VertexWord; 4]; 6] = [
    [vw(1, 0, 2), vw(0, 1, 2), vw(0, 1, 0), vw(1, 0, 0)],
    [vw(1, 1, 2), vw(0, 0, 2), vw(0, 0, 0), vw(1, 1, 0)],
    [vw(0, 1, 2), vw(1, 0, 2), vw(1, 0, 0), vw(0, 1, 0)],
    [vw(0, 0, 2), vw(1, 1, 2), vw(1, 1, 0), vw(0, 0, 0)],
    // 未使用，保留非退化以确防止意外生成
    [vw(0, 1, 2), vw(1, 1, 2), vw(1, 0, 2), vw(0, 0, 2)],
    [vw(0, 0, 0), vw(1, 0, 0), vw(1, 1, 0), vw(0, 1, 0)],
];

// ---------------------------------------------------------------------------
// 几何形状 → 是否有面 / 面类型（对应 C 的 stbvox_hasface / stbvox_facetype）
// ---------------------------------------------------------------------------

pub const MAX_GEOM: usize = 16;
pub const NUM_ROTATION: usize = 4;

/// `HAS_FACE[geom][rot]`：该几何体在指定旋转下哪些面可能存在的位掩码。
/// 对应 C 的 `stbvox_hasface[STBVOX_MAX_GEOM][STBVOX_NUM_ROTATION]`。
pub const HAS_FACE: [[u8; NUM_ROTATION]; MAX_GEOM] = [
    [0, 0, 0, 0],       // empty
    [0, 0, 0, 0],       // knockout
    [63, 63, 63, 63],   // solid
    [63, 63, 63, 63],   // transp
    [63, 63, 63, 63],   // slab
    [63, 63, 63, 63],   // slab
    [1 | 2 | 4 | 48, 8 | 1 | 2 | 48, 4 | 8 | 1 | 48, 2 | 4 | 8 | 48], // floor slopes
    [1 | 2 | 4 | 48, 8 | 1 | 2 | 48, 4 | 8 | 1 | 48, 2 | 4 | 8 | 48], // ceil slopes
    [47, 47, 47, 47],   // wall-projected diagonal with down face
    [31, 31, 31, 31],   // wall-projected diagonal with up face
    [63, 63, 63, 63],   // crossed-pair 特殊处理，但避免提前退出
    [63, 63, 63, 63],   // force
    [63, 63, 63, 63],   // vheight
    [63, 63, 63, 63],   // vheight
    [63, 63, 63, 63],   // vheight
    [63, 63, 63, 63],   // vheight
];

/// `FACE_TYPE[geom][face]`：该几何体每个面归属的面类型。
/// 对应 C 的 `stbvox_facetype[STBVOX_GEOM_count][6]`。
#[rustfmt::skip]
pub const FACE_TYPE: [[FaceType; 6]; MAX_GEOM] = {
    use FaceType as FT;
    [
        [FT::None,  FT::None,  FT::None,  FT::None,  FT::None,  FT::None],  // empty
        [FT::Solid, FT::Solid, FT::Solid, FT::Solid, FT::Solid, FT::Solid], // knockout
        [FT::Solid, FT::Solid, FT::Solid, FT::Solid, FT::Solid, FT::Solid], // solid
        [FT::Force, FT::Force, FT::Force, FT::Force, FT::Force, FT::Force], // transp

        [FT::Upper, FT::Upper, FT::Upper, FT::Upper, FT::Solid, FT::Force], // slab_upper
        [FT::Lower, FT::Lower, FT::Lower, FT::Lower, FT::Force, FT::Solid], // slab_lower
        [FT::Diag123, FT::Solid, FT::Diag023, FT::None, FT::Force, FT::Solid], // floor slope
        [FT::Diag012, FT::Solid, FT::Diag013, FT::None, FT::Solid, FT::Force], // ceil slope

        [FT::Diag123, FT::Solid, FT::Diag023, FT::Force, FT::None, FT::Solid], // floor slope as wall
        [FT::Diag012, FT::Solid, FT::Diag013, FT::Force, FT::Solid, FT::None], // ceil slope as wall
        [FT::Force, FT::Force, FT::Force, FT::Force, FT::None, FT::None],      // crossed pair
        [FT::Force, FT::Force, FT::Force, FT::Force, FT::Force, FT::Force],    // force

        [FT::Partial, FT::Partial, FT::Partial, FT::Partial, FT::Force, FT::Solid], // floor vheight
        [FT::Partial, FT::Partial, FT::Partial, FT::Partial, FT::Force, FT::Solid], // floor vheight
        [FT::Partial, FT::Partial, FT::Partial, FT::Partial, FT::Solid, FT::Force], // ceil vheight
        [FT::Partial, FT::Partial, FT::Partial, FT::Partial, FT::Solid, FT::Force], // ceil vheight
    ]
};

// ---------------------------------------------------------------------------
// 斜坡法线选择（对应 C 的 stbvox_floor_slope_for_rot / stbvox_ceil_slope_for_rot）
// ---------------------------------------------------------------------------

/// floor slope 的 up 面法线，按简单旋转索引。对应 C 的 `stbvox_floor_slope_for_rot[4]`。
pub const FLOOR_SLOPE_FOR_ROT: [FaceNormal; 4] = [
    FaceNormal::Su,
    FaceNormal::Wu, // @TODO: C 原作者注：这里与预期相反，但保持保真
    FaceNormal::Nu,
    FaceNormal::Eu,
];

/// ceil slope 的 down 面法线，按简单旋转索引。对应 C 的 `stbvox_ceil_slope_for_rot[4]`。
pub const CEIL_SLOPE_FOR_ROT: [FaceNormal; 4] = [
    FaceNormal::Sd,
    FaceNormal::Ed,
    FaceNormal::Nd,
    FaceNormal::Wd,
];

// ---------------------------------------------------------------------------
// 面可见性（对应 C 的 stbvox_face_visible[STBVOX_FT_count]）
// ---------------------------------------------------------------------------

/// `FACE_VISIBLE[t]`：面类型 `t` 被哪些邻接面类型遮挡的位掩码（预左移 5 位）。
///
/// 判定：`((FACE_VISIBLE[my_type]) >> (neighbor_type + 5 - face)) & (1 << face)`。
/// 对应 C 的 `stbvox_face_visible`。编码方式是"列出造成遮挡的情形再按位取反"。
#[rustfmt::skip]
pub const FACE_VISIBLE: [u16; FaceType::COUNT] = {
    use FaceType as FT;
    [
        ((!0x07ffu16) << 5),                                            // none 被一切遮挡
        ((!((1u16 << FT::Solid as u8) | (1 << FT::Upper as u8))) << 5), // upper
        ((!((1u16 << FT::Solid as u8) | (1 << FT::Lower as u8))) << 5), // lower
        ((!(1u16 << FT::Solid as u8)) << 5),                          // solid 只被 solid 遮挡
        ((!((1u16 << FT::Solid as u8) | (1 << FT::Diag013 as u8))) << 5), // diag012 ↔ diag013
        ((!((1u16 << FT::Solid as u8) | (1 << FT::Diag123 as u8))) << 5), // diag023 ↔ diag123
        ((!((1u16 << FT::Solid as u8) | (1 << FT::Diag012 as u8))) << 5), // diag013 ↔ diag012
        ((!((1u16 << FT::Solid as u8) | (1 << FT::Diag023 as u8))) << 5), // diag123 ↔ diag023
        ((!0u16) << 5),                                                   // force 恒渲染，也强制邻接
        ((!(1u16 << FT::Solid as u8)) << 5),                            // partial 只被 solid 遮挡
    ]
};

// ---------------------------------------------------------------------------
// vheight 高度表（对应 C 的 stbvox_geometry_vheight[8][8]）
// ---------------------------------------------------------------------------

/// 几何体 8 顶点（zyx 顺序）的 z 高度增量（半格单位）。
/// 索引：geom ∈ 0..8（solid/slabs/slopes 用），值为 8 个顶点的 z 偏移。
/// 对应 C 的 `stbvox_geometry_vheight`。
pub const GEOMETRY_VHEIGHT: [[VertexWord; 8]; 8] = [
    [vw(0, 0, 0), vw(0, 0, 0), vw(0, 0, 0), vw(0, 0, 0), vw(0, 0, 2), vw(0, 0, 2), vw(0, 0, 2), vw(0, 0, 2)],
    [vw(0, 0, 0), vw(0, 0, 0), vw(0, 0, 0), vw(0, 0, 0), vw(0, 0, 2), vw(0, 0, 2), vw(0, 0, 2), vw(0, 0, 2)],
    [vw(0, 0, 0), vw(0, 0, 0), vw(0, 0, 0), vw(0, 0, 0), vw(0, 0, 2), vw(0, 0, 2), vw(0, 0, 2), vw(0, 0, 2)],
    [vw(0, 0, 0), vw(0, 0, 0), vw(0, 0, 0), vw(0, 0, 0), vw(0, 0, 2), vw(0, 0, 2), vw(0, 0, 2), vw(0, 0, 2)],
    [vw(0, 0, 1), vw(0, 0, 1), vw(0, 0, 1), vw(0, 0, 1), vw(0, 0, 2), vw(0, 0, 2), vw(0, 0, 2), vw(0, 0, 2)],
    [vw(0, 0, 0), vw(0, 0, 0), vw(0, 0, 0), vw(0, 0, 0), vw(0, 0, 1), vw(0, 0, 1), vw(0, 0, 1), vw(0, 0, 1)],
    [vw(0, 0, 0), vw(0, 0, 0), vw(0, 0, 0), vw(0, 0, 0), vw(0, 0, 0), vw(0, 0, 0), vw(0, 0, 2), vw(0, 0, 2)],
    [vw(0, 0, 2), vw(0, 0, 2), vw(0, 0, 0), vw(0, 0, 0), vw(0, 0, 2), vw(0, 0, 2), vw(0, 0, 2), vw(0, 0, 2)],
];

// ---------------------------------------------------------------------------
// 顶点旋转（对应 C 的 stbvox_rotate_vertex[8][4]）
// ---------------------------------------------------------------------------

/// `ROTATE_VERTEX[v][rot]`：立方体顶点（zyx 索引）按 2-bit 旋转后的新索引。
/// 对应 C 的 `stbvox_rotate_vertex`。
pub const ROTATE_VERTEX: [[u8; 4]; 8] = [
    [0, 1, 3, 2], // zyx=000
    [1, 3, 2, 0], // zyx=001
    [2, 0, 1, 3], // zyx=010
    [3, 2, 0, 1], // zyx=011
    [4, 5, 7, 6], // zyx=100
    [5, 7, 6, 4], // zyx=101
    [6, 4, 5, 7], // zyx=110
    [7, 6, 4, 5], // zyx=111
];

// ---------------------------------------------------------------------------
// texlerp 解析辅助表（对应 C 的 stbvox_face_lerp 等 6 张小表）
// ---------------------------------------------------------------------------

/// 对应 C 的 `stbvox_face_lerp[6]`。
pub const FACE_LERP: [u8; 6] = [0, 2, 0, 2, 4, 4];
/// 对应 C 的 `stbvox_vert_lerp_for_face_lerp[4]`。
pub const VERT_LERP_FOR_FACE_LERP: [u8; 4] = [0, 4, 7, 7];
/// 对应 C 的 `stbvox_face3_lerp[6]`。
pub const FACE3_LERP: [u8; 6] = [0, 3, 6, 9, 12, 14];
/// 对应 C 的 `stbvox_vert_lerp_for_simple[4]`。
pub const VERT_LERP_FOR_SIMPLE: [u8; 4] = [0, 2, 5, 7];
/// 对应 C 的 `stbvox_face3_updown[8]`（忽略最高位）。
pub const FACE3_UPDOWN: [u8; 8] = [0, 2, 5, 7, 0, 2, 5, 7];

// ---------------------------------------------------------------------------
// 反向面（对应 C 的 stbvox_reverse_face[STBVF_count]）
// ---------------------------------------------------------------------------

/// up-facing 数据映射到 down-facing 的反向法线表。对应 C 的 `stbvox_reverse_face`。
/// 仅 vheight 使用，v0.1 保留以完整移植。
#[rustfmt::skip]
pub const REVERSE_FACE: [FaceNormal; 32] = {
    use FaceNormal as F;
    [
        F::W, F::S, F::E, F::N, F::D, F::U, F::Wd, F::Wu,
        F::E, F::E, F::E, F::E, F::SwD, F::SwU, F::Sd, F::Su,
        F::E, F::E, F::E, F::E, F::SE_D, F::SE_U, F::Ed, F::Eu,
        F::E, F::E, F::E, F::E, F::NeD, F::NeD, F::Nd, F::Nu,
    ]
};

// ---------------------------------------------------------------------------
// Geom 索引便捷函数
// ---------------------------------------------------------------------------

/// 从 u8 安全转换为 [`Geom`]，越界值返回 `None`。
/// 对应 C 中 `STBVOX_GET_GEO(x) ((x) & 15)` 后直接索引表的语义，
/// 但 Rust 中用枚举保证类型安全。
#[inline]
pub const fn geom_from_u8(v: u8) -> Option<Geom> {
    match v {
        0 => Some(Geom::Empty),
        1 => Some(Geom::Knockout),
        2 => Some(Geom::Solid),
        3 => Some(Geom::Transp),
        4 => Some(Geom::SlabUpper),
        5 => Some(Geom::SlabLower),
        6 => Some(Geom::FloorSlopeNorthIsTop),
        7 => Some(Geom::CeilSlopeNorthIsBottom),
        10 => Some(Geom::CrossedPair),
        11 => Some(Geom::Force),
        _ => None, // 8,9 (as_wall 未实现) 与 12..15 (vheight) v0.1 不支持
    }
}
