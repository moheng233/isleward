//! 顶点/面数据的 32-bit 位打包，与 stb_voxel_render.h mode 0/20 完全一致的位布局。
//!
//! ## 顶点字（`VertexWord`）
//!
//! 对应 C 的 `stbvox_vertex_encode(x,y,z,ao,texlerp)`：
//!
//! ```text
//!   位  0..6   x      7 bit  chunk 局部坐标（0..127）
//!   位  7..13  y      7 bit  chunk 局部坐标（0..127）
//!   位 14..22  z      9 bit  半格单位（0..511 → 0..255.5 格）
//!   位 23..28  ao     6 bit  环境光遮蔽 / 烘焙光照（0..63）
//!   位 29..31  texlerp 3 bit 纹理 #2 交叉淡化权重（0..7）
//! ```
//!
//! ## 面字（`FaceWord`）
//!
//! 对应 C 的 `stbvox_mesh_face { tex1, tex2, color, face_info }`：
//!
//! ```text
//!   位  0..7   tex1      纹理 #1 id（texture array layer）
//!   位  8..15  tex2      纹理 #2 id
//!   位 16..23  color     6 bit 调色板索引 + bit6=tex1 染色使能 + bit7=tex2 染色使能
//!   位 24..28  normal    5 bit 法线索引（见 [`crate::tables::NORMALS`]）
//!   位 29..30  facerot   2 bit 面纹理旋转
//!   位 31      未使用
//! ```
//!
//! 两个类型都是 `u32` 的 newtype，输出缓冲为 `&mut [u32]`，
//! 顶点与面字交错排布（每 quad 8 个 u32 = 32 字节，与 stb mode 0 一致）。

/// 打包顶点字。对应 C 的 `stbvox_mesh_vertex`（`STBVOX_ICONFIG_VERTEX_32`）。
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(transparent)]
pub struct VertexWord(pub u32);

impl VertexWord {
    /// 对应 C 宏 `stbvox_vertex_encode(x,y,z,ao,texlerp)`。
    ///
    /// 与 C 完全一致：直接移位拼接，不做范围检查（调用方保证各字段在位宽内）。
    #[inline]
    pub const fn encode(x: u32, y: u32, z: u32, ao: u32, texlerp: u32) -> VertexWord {
        VertexWord(x + (y << 7) + (z << 14) + (ao << 23) + (texlerp << 29))
    }

    /// 解码 x 字段（位 0..6）。
    #[inline]
    pub const fn x(self) -> u32 {
        self.0 & 127
    }

    /// 解码 y 字段（位 7..13）。
    #[inline]
    pub const fn y(self) -> u32 {
        (self.0 >> 7) & 127
    }

    /// 解码 z 字段（位 14..22），半格单位。
    #[inline]
    pub const fn z(self) -> u32 {
        (self.0 >> 14) & 511
    }

    /// 解码 ao 字段（位 23..28）。
    #[inline]
    pub const fn ao(self) -> u32 {
        (self.0 >> 23) & 63
    }

    /// 解码 texlerp 字段（位 29..31）。
    #[inline]
    pub const fn texlerp(self) -> u32 {
        self.0 >> 29
    }

    /// 字段加法（对应 C 中直接对打包值做 `+` 的惯用法）。
    ///
    /// C 版通过 `vertbase + face_coord[i] + stbvox_vertex_encode(0,0,0,ao,0) + p1[i]`
    /// 把各字段的增量直接加在打包整数上；由于各字段位段互不重叠且输入保证
    /// 不产生进位溢出，这与逐字段相加等价。本函数复刻该语义。
    #[inline]
    pub const fn add(self, other: VertexWord) -> VertexWord {
        VertexWord(self.0.wrapping_add(other.0))
    }
}

impl From<VertexWord> for u32 {
    #[inline]
    fn from(v: VertexWord) -> u32 {
        v.0
    }
}

/// 打包面字。对应 C 的 `stbvox_mesh_face`。
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(transparent)]
pub struct FaceWord(pub u32);

impl FaceWord {
    /// 按 C 结构体字段逐字节打包：`{ tex1, tex2, color, face_info }`。
    ///
    /// `face_info = (normal << 2) + facerot`，normal 取 [`crate::tables::FaceNormal`] 的 u8 值。
    #[inline]
    pub const fn encode(tex1: u32, tex2: u32, color: u32, normal: u32, facerot: u32) -> FaceWord {
        let face_info = (normal << 2) + facerot;
        FaceWord(tex1 + (tex2 << 8) + (color << 16) + (face_info << 24))
    }

    /// 解码 tex1（位 0..7）。
    #[inline]
    pub const fn tex1(self) -> u32 {
        self.0 & 0xff
    }

    /// 解码 tex2（位 8..15）。
    #[inline]
    pub const fn tex2(self) -> u32 {
        (self.0 >> 8) & 0xff
    }

    /// 解码 color（位 16..23）。
    #[inline]
    pub const fn color(self) -> u32 {
        (self.0 >> 16) & 0xff
    }

    /// 解码 face_info（位 24..31）= normal<<2 | facerot。
    #[inline]
    pub const fn face_info(self) -> u32 {
        (self.0 >> 24) & 0xff
    }

    /// 法线索引（face_info 高 5 位）。
    #[inline]
    pub const fn normal(self) -> u32 {
        (self.face_info()) >> 2 & 31
    }

    /// 面纹理旋转（face_info 低 2 位）。
    #[inline]
    pub const fn facerot(self) -> u32 {
        self.face_info() & 3
    }
}

impl From<FaceWord> for u32 {
    #[inline]
    fn from(f: FaceWord) -> u32 {
        f.0
    }
}

/// 每 quad 占用的 u32 字数（4 顶点 + 4 交错面字 = 8）。
pub const WORDS_PER_QUAD: usize = 8;

/// 每 quad 字节数（stb mode 0 的 32 字节）。
pub const BYTES_PER_QUAD: usize = 32;

/// 为 `quad_count` 个 quad 生成 wgpu 三角形列表索引（每 quad 6 索引）。
///
/// wgpu 无 `GL_QUADS` 图元，每 quad 拆成两个三角形 `[0,1,2, 0,2,3]`。
/// 这是纯计算辅助函数，供上层渲染层使用。
pub fn quad_index_buffer(quad_count: usize) -> Vec<u32> {
    let mut idx = Vec::with_capacity(quad_count * 6);
    for q in 0..quad_count as u32 {
        let b = q * 4;
        idx.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertex_encode_matches_c_layout() {
        // 手工对照 C 宏：x=1, y=2, z=3, ao=4, texlerp=5
        let v = VertexWord::encode(1, 2, 3, 4, 5);
        assert_eq!(v.0, 1 + (2 << 7) + (3 << 14) + (4 << 23) + (5 << 29));
        assert_eq!(v.x(), 1);
        assert_eq!(v.y(), 2);
        assert_eq!(v.z(), 3);
        assert_eq!(v.ao(), 4);
        assert_eq!(v.texlerp(), 5);
    }

    #[test]
    fn face_encode_matches_c_layout() {
        let f = FaceWord::encode(10, 20, 30, 4, 2);
        let face_info = (4u32 << 2) + 2;
        assert_eq!(f.0, 10 + (20 << 8) + (30 << 16) + (face_info << 24));
        assert_eq!(f.tex1(), 10);
        assert_eq!(f.tex2(), 20);
        assert_eq!(f.color(), 30);
        assert_eq!(f.normal(), 4);
        assert_eq!(f.facerot(), 2);
    }

    #[test]
    fn quad_index_buffer_pattern() {
        let idx = quad_index_buffer(2);
        assert_eq!(idx, vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]);
    }
}
