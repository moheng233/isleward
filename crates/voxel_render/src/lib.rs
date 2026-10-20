//! # voxel_render
//!
//! D1 运行入口为 [`scene`] 和 [`gpu::scene`]：独立 Cell 身份、不可变内容需求、
//! 米制局部几何、实体/Cell CPU 剔除及句柄引用式 GPU 几何缓存。
//! 游戏层通过显式提取与手动构建驱动；位姿更新不重建内容。
//! D2.1 的 [`scene::CellInputBatch`] 从模型日志投影有限失效 Cell，
//! [`scene::CellBuildInput`] 固定中心/六面 halo 的同版本不可变快照及配置依赖。
//! D2.2 的 [`scene::MeshArtifact`] 提供不可变完整 Cell 产物、稳定属性键、
//! 材质分组和簇；[`scene::VoxelScene::publish_cells`] 保留未失效 Cell，空产物删除旧几何。
//! D2.3 的 [`scene::CellMesher`] 以独占 scratch 构建可见面位图、Cell 内矩形和
//! 精确接触平面差集；[`scene::KernelStats`] / [`scene::ScratchMemory`] 提供工作量和容量口径。
//! D2.4 的 [`scene::MeshScheduler`] 按 generation/Cell/LOD 合并需求，准入固定局部输入、
//! scratch 和结果请求布局，支持可取消真实 worker 与结果租约；不宣称 RSS 上界。
//! 宿主显式 tick，接收端按预算接管结果。绝对超限需求可停放回宿主，不能独占调度槽。
//! D2.5 的 [`scene::CellCommitGroup`] 冻结一致输入，按边界输出兼容性协调原子提交，
//! 接收与发布时重验 generation、配置和版本水位；超时仅提权，不拆组。
//! [`scene::VoxelScene::cell_input_page`] 按有界页面推进，跨页扩展必要边界依赖，
//! 整轮完成才推进实体基线；游戏宿主区分本帧阻塞就绪与软预算跨帧推进。
//! 内存布局硬准入与帧工作量软预算分离；GPU 上传/驻留的预算闭环仍属于 D3。
//! 以下旧烘焙接口说明仅作迁移参考，当前契约见仓库根 DESIGN / STATUS。
//!
//! 体素网格化引擎：直接消费 [`voxel::VoxelModel`] 的不可变快照
//! （[`voxel::ModelVersion`]），产出**区块级 mesh 并支持脏区块增量烘焙**。
//! CPU 构建不持有 Device/Queue 或可变游戏状态；GPU 适配单独位于 [`gpu`]。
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
pub mod scene;
pub mod shader;
pub mod tables;
pub mod uniforms;

pub use bake::{TILE_SIZE, bake_tile, rebake_region, rebuild_buckets};
pub use cache::{BakeMode, BakeSummary, MeshCache};
pub use encode::{BYTES_PER_QUAD, FaceWord, VertexWord, WORDS_PER_QUAD, quad_index_buffer};
pub use mesh_types::{Aabb, FaceRect, MAX_MESHES, TileMesh};

// 注：WGSL 的 naga 校验测试在 `shader` 模块（[`shader::tests`]）内，
// 遍历 [`shader::WGSL_MODULES`] 覆盖全部着色器源。
