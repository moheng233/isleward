//! 网格化输出类型：[`Quad`] / [`Aabb`] / [`MeshError`]。
//!
//! 独立于具体网格化器实现（历史上曾属于 `mesher.rs` 的 `MeshMaker`，
//! 现由 [`GreedyMesher`](crate::greedy::GreedyMesher) 统一产出）。

use crate::encode::WORDS_PER_QUAD;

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
