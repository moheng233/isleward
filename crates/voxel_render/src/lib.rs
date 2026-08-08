//! # voxel_render
//!
//! 体素网格化引擎：直接消费 [`voxel::VoxelModel`] 的不可变快照
//! （[`voxel::ModelVersion`]），产出**区块级 mesh 并支持脏区块增量烘焙**。
//! 纯 Rust、零渲染/ECS/异步依赖的数据-in-数据-out 库。
//!
//! ## 架构（两层：区块烘焙 + 版本化缓存）
//!
//! ```text
//!   VoxelModel（模型仓库）── snapshot() ──▶ ModelVersion（不可变版本）
//!       │                                          │  bake::bake_block
//!       │ dirty_blocks_between(from, to)           │   取槽 → 掩码稀疏扫描
//!       ▼                                          ▼   面可见判定（voxel 形状系统）
//!   MeshCache（版本化缓存）◀── bake(model, target) ──┘
//!       │  记录 baked_version；增量 = 脏区块 ∪ 6 面邻居；历史淘汰/版本倒退 → 全量
//!       ▼  blocks: HashMap<I3, BlockMesh>
//!   BlockMesh（区块局部坐标 + mesh 分桶顶点字）
//!       │
//!       ▼  （上层 wgpu 渲染层：每区块按 block*32 平移绘制，texgen 世界坐标投影）
//!   shader::WGSL_SRC（单文件 WGSL，编译时 include_str! 嵌入，本 crate 不编译）
//! ```
//!
//! - **[`bake`]**：单区块烘焙 [`bake_block`]。面可见判定完全复用 voxel 的
//!   形状系统——面存在性查 `SHAPES[shape].faces`、邻居遮挡查 `ADJACENCY`
//!   （[`voxel::ShapeAdjacency`]）；`Chunk` 槽用行掩码层
//!   （`plane_summary` / `row_mask_xy`）稀疏扫描，工作量正比于内容而非 32³。
//! - **[`cache`]**：版本化增量缓存 [`MeshCache`]。mesh 记录烘焙版本号
//!   （[`MeshCache::baked_version`]）；下次烘焙以 `dirty_blocks_between`
//!   取脏区块集，只重烘焙脏区块及其 6 面邻居，增量结果与全量逐 quad 一致
//!   （神谕测试锁定）。
//!
//! ## 顶点/面字编码（stb mode 0 兼容）
//!
//! - 顶点布局：`@location(0) attr_vertex: u32`（[`VertexWord`]，7bit x / 7bit y /
//!   9bit z 半格 + AO + texlerp）+ `@location(1) attr_face: u32`（[`FaceWord`]），
//!   步长 8B；图元 triangle list，配合 [`encode::quad_index_buffer`]。
//! - 顶点坐标为**区块局部坐标**（[`BlockMesh`]），渲染层按 `block * 32`
//!   平移；纹理平铺由 WGSL texgen 以世界坐标投影（transform.t[2]）。
//!
//! ## 与 stb 移植层的差异（2026-08 重构）
//!
//! 历史版本移植 stb_voxel_render.h 的输入层（`Input`/来源枚举/`GreedyMesher`
//! 贪婪合并）已整体删除，改为直接消费模型快照：
//!
//! - **无几何映射层**：形状号直接入 `SHAPES`/`ADJACENCY` 查表（v0 只产
//!   轴对齐面，斜坡/角形状的斜面近似为整格平面，见 [`bake`] 模块文档）；
//! - **无 34³ 提取**：逐区块取槽 + 掩码层稀疏扫描，跨块邻居走模型点读；
//! - **无贪婪合并**：逐体素产面（`Uniform` 槽只扫壳层），合并留待渲染层
//!   或未来优化；
//! - 保留渲染数据表（[`tables`]：法线/texgen/默认调色板）与 [`shader`]
//!   WGSL、[`uniforms`] 绑定布局。
//!
//! ## 坐标系
//!
//! 与 voxel 一致：X 右、Y 前、Z 上；瓦片局部坐标 `[0, TILE_SIZE]`，z 半格精度
//! （顶点字 z 内部 <<1）。

pub mod bake;
pub mod cache;
pub mod cpu;
pub mod encode;
pub mod gpu;
pub mod mesh_types;
pub mod shader;
pub mod tables;
pub mod uniforms;

pub use bake::{TILE_SIZE, bake_tile, rebake_region, rebuild_buckets};
pub use cache::{BakeMode, BakeSummary, MeshCache};
pub use encode::{BYTES_PER_QUAD, FaceWord, VertexWord, WORDS_PER_QUAD, quad_index_buffer};
pub use mesh_types::{Aabb, FaceRect, MAX_MESHES, TileMesh};

#[cfg(test)]
mod tests {
    use super::*;

    // -----------------------------------------------------------------------
    // WGSL 着色器语法与语义校验（naga）
    // -----------------------------------------------------------------------

    /// 三个着色器入口（顶点 + textured 片元 + alpha-only 片元）都必须能通过
    /// naga 的完整 WGSL 校验（语法 + 类型 + 能力集）。
    #[test]
    fn wgsl_shaders_parse_and_validate() {
        let src = shader::WGSL_SRC;
        let module = naga::front::wgsl::parse_str(src).expect("WGSL 语法错误");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator.validate(&module).expect("WGSL 语义校验失败");
    }

    /// Phase 4 计算着色器模块必须全部通过 naga 的 WGSL 校验。
    /// 每个文件独立 parse + validate（naga 30 前端不支持跨文件组合）。
    #[test]
    fn wgsl_compute_modules_validate() {
        let modules: &[(&str, &str)] = &[
            ("expand", include_str!("shaders/expand.wgsl")),
            ("stats", include_str!("shaders/stats.wgsl")),
            ("merge_count", include_str!("shaders/merge_count.wgsl")),
            ("merge_emit", include_str!("shaders/merge_emit.wgsl")),
            ("compact", include_str!("shaders/compact.wgsl")),
        ];
        for (name, src) in modules {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("WGSL 语法错误（{name}）: {e:?}"));
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("WGSL 语义校验失败（{name}）: {e:?}"));
        }
    }
}
