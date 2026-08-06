//! 顶点/面数据的 32-bit 位打包，与 stb_voxel_render.h mode 0/20 完全一致的位布局。
//!
//! ## 顶点字（`VertexWord`）
//!
//! 位布局支持**瓦片局部坐标**（[`crate::bake::TILE_SIZE`] 默认 256，即 1/8 m 尺度下
//! 32 m 的贪婪合并窗口；角点坐标 0..=256 安全落在 9 bit 内）：
//!
//! ```text
//!   位  0..8   x      9 bit  瓦片局部坐标（0..511）
//!   位  9..17  y      9 bit  瓦片局部坐标（0..511）
//!   位 18..27  z      10 bit 半格单位（0..1023 → 0..511.5 格）
//!   位 28..31  ao     4 bit  环境光遮蔽 / 烘焙光照（0..15）
//! ```
//!
//! `texlerp`（纹理 #2 交叉淡化）在 v0 无实际语义（恒 7）已删除，位权让给坐标。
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

/// 打包顶点字。位布局见[模块文档](self)。
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(transparent)]
pub struct VertexWord(pub u32);

impl VertexWord {
    /// 编码顶点：`x`（9 bit）+ `y`（9 bit）+ `z`（10 bit 半格）+ `ao`（4 bit）。
    ///
    /// 直接移位拼接，不做范围检查（调用方保证各字段在位宽内）。`z` 为半格单位
    /// （体素格坐标 `<<1`），瓦片局部角点 `0..=TILE_SIZE` 恒在 9/10 bit 内。
    #[inline]
    pub const fn encode(x: u32, y: u32, z: u32, ao: u32) -> VertexWord {
        VertexWord(x + (y << 9) + (z << 18) + (ao << 28))
    }

    /// 解码 x 字段（位 0..8）。
    #[inline]
    pub const fn x(self) -> u32 {
        self.0 & 511
    }

    /// 解码 y 字段（位 9..17）。
    #[inline]
    pub const fn y(self) -> u32 {
        (self.0 >> 9) & 511
    }

    /// 解码 z 字段（位 18..27），半格单位。
    #[inline]
    pub const fn z(self) -> u32 {
        (self.0 >> 18) & 1023
    }

    /// 解码 ao 字段（位 28..31）。
    #[inline]
    pub const fn ao(self) -> u32 {
        (self.0 >> 28) & 15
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
    fn vertex_encode_layout() {
        // 手工对照位布局：x=1, y=2, z=3, ao=4
        let v = VertexWord::encode(1, 2, 3, 4);
        assert_eq!(v.0, 1 + (2 << 9) + (3 << 18) + (4 << 28));
        assert_eq!(v.x(), 1);
        assert_eq!(v.y(), 2);
        assert_eq!(v.z(), 3);
        assert_eq!(v.ao(), 4);
    }

    #[test]
    fn vertex_coords_support_256_tile() {
        // 256³ 瓦片角点坐标（x/y = 256，z 半格 = 512）必须在位宽内且往返一致。
        let v = VertexWord::encode(256, 256, 512, 15);
        assert_eq!(v.x(), 256);
        assert_eq!(v.y(), 256);
        assert_eq!(v.z(), 512);
        assert_eq!(v.ao(), 15);
        // 位 28..31 为 ao：ao=15 时高 4 位全 1，坐标字段不受污染。
        assert_eq!(v.0 >> 28, 15);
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
