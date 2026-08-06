//! 网格化输出类型：[`TileMesh`] / [`Aabb`] / [`FaceRect`]。
//!
//! 由 [`crate::bake::bake_tile`] 产出、[`crate::cache::MeshCache`] 缓存，
//! 消费方（渲染层）按瓦片坐标平移绘制。
//!
//! ## 瓦片（Tile）与合并窗口
//!
//! 网格化单元是**瓦片**（[`crate::bake::TILE_SIZE`]³ 体素，默认 256 = 1/8 m 尺度
//! 下 32 m），内部做跨区块贪婪合并——合并 quad 不受 32³ 存储区块边界限制，
//! 只有瓦片边界是合并窗口边界。顶点为**瓦片局部坐标**，渲染按 `tile * TILE_SIZE`
//! 平移。增量烘焙以瓦片内的 quad 反查索引（[`FaceRect`]）精确定位受影响面。

use voxel::I3;

/// 输出 mesh 槽位（opaque=0 / transparent=1；烘焙全部进 opaque，透明由渲染层拆桶）。
pub const MAX_MESHES: usize = 2;

/// 单个 quad 的面矩形描述（增量烘焙的**反查索引**项）。
///
/// 坐标是**瓦片局部**体素面坐标：`u`/`v` 为面的两个切向轴（由方向 `d` 决定
/// 轴映射），`layer` 为法线轴层。矩形 `[u0, u1) × [v0, v1)` 覆盖的面沿法线轴
/// 落在 `[layer, layer + 1]`（含面两侧体素，便于与编辑影响体素区域做 AABB 相交）。
///
/// 每方向一个 `Vec<FaceRect>`（[`TileMesh::index`]），同方向矩形互不重叠
/// （贪婪合并结果），编辑时线性反查"覆盖受影响区域的 quad"。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FaceRect {
    /// 切向轴 u 起始（含）。
    pub u0: u32,
    /// 切向轴 u 结束（不含）。
    pub u1: u32,
    /// 切向轴 v 起始（含）。
    pub v0: u32,
    /// 切向轴 v 结束（不含）。
    pub v1: u32,
    /// 法线轴层（体素坐标）。
    pub layer: u32,
    /// 面材质（`FaceWord.tex1` 直通）。
    pub material: u8,
    /// 法线索引（[`crate::tables::FaceNormal`] 的 u8 值）。
    pub normal: u8,
}

/// 单个瓦片的烘焙产物：按 mesh 索引分桶的顶点字流 + 瓦片坐标 + 增量索引。
///
/// - **顶点坐标为瓦片局部坐标**（范围 `[0, TILE_SIZE]`，面角点含 `TILE_SIZE`），
///   渲染时须按 `tile * TILE_SIZE` 平移——顶点字坐标（9 bit x/y、10 bit z 半格）
///   恒在局部范围内，模型尺寸不受限；
/// - **纹理平铺与顶点坐标解耦**：WGSL 的 texgen 以世界坐标投影
///   （transform.t[2] = 瓦片平移），瓦片局部编码不影响贴图周期；
/// - `buckets[m]` 是 `mesh` 索引为 `m` 的全部 quad 顶点字（交错布局：
///   `[v0, f, v1, f, v2, f, v3, f]`，每 quad 8 字），渲染层按桶建顶点缓冲；
///   透明桶（mesh 1）当前恒空（v0 只做不透明面）；
/// - `index` 与 `buckets` 始终一致（全量烘焙与增量局部重合并后都由
///   [`crate::bake::rebuild_buckets`] 从 index 重建）。
#[derive(Clone, PartialEq, Debug)]
pub struct TileMesh {
    /// 瓦片坐标（体素坐标 ÷ TILE_SIZE）。
    pub tile: I3,
    /// 按 mesh 索引分桶的顶点字（`[mesh_idx][words]`，交错 8 字/quad）。
    pub buckets: [Vec<u32>; MAX_MESHES],
    /// quad 总数（各桶之和）。
    pub quads: usize,
    /// 已生成 mesh 内容的局部 AABB（quad 角点范围，`None` 表示空）。
    pub aabb: Option<Aabb>,
    /// 每方向的 quad 矩形索引（增量反查；`FACES` 顺序，见 [`crate::bake`]）。
    pub index: [Vec<FaceRect>; 6],
}

/// 轴对齐包围盒（已生成 mesh 内容，瓦片局部坐标）。
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Aabb {
    /// 最小角（瓦片局部坐标）。
    pub min: [f32; 3],
    /// 最大角（瓦片局部坐标）。
    pub max: [f32; 3],
}

