//! GPU 侧模块：实体级 ABI、缓冲管理与渲染管线（v2 Phase C 起挂载）。
//!
//! 当前提供 Merge 区域 profile 选择与区域划分（[`merge_profile`]）、
//! CPU/WGSL 共享 POD ABI（[`abi`]）与每实体 GPU buffer 管理
//! （[`entity_buffers`]：矩形/模板 VBO/IBO/key 表四缓冲 + active/building
//! 双缓冲 + [`BuildToken`] 交换）；Phase D 已加入延迟渲染 GBuffer
//! （[`gbuffer`]，PLAN §9.3）与矩形 Vertex Pulling 管线
//! （[`draw_rect`]：消费 `GpuEntityBuffers` → GBuffer，PLAN §3.2/§9.3）；
//! Phase E 加入模板三角形渲染管线（[`draw_template`]：消费模板 VBO/IBO →
//! 同一 GBuffer，与 rect 路径同着色语义）；Phase F 加入矩形级 Compute 剔除
//! 与间接绘制参数生成（[`cull`]：视锥/背面/渲染类剔除 + `DrawIndirectArgs`，
//! 消费方 [`draw_rect::RectDrawPipeline::draw_indirect`]，PLAN §9.3）；
//! Phase G 加入 LOD 距离选择器（[`lod`]：纯 Rust hysteresis 状态机，渲染
//! 接线属 Phase H）。
//! [`test_support`]（仅测试编译）提供跨子模块共享的 headless device 基建。

pub mod abi;
pub(crate) mod arena;
pub mod chunk8_mesh;
pub mod cull;
pub mod draw_rect;
pub mod e2_m1;
pub mod e2_resolve;
pub mod draw_template;
pub mod entity_buffers;
pub mod gbuffer;
pub mod lod;
pub mod merge_profile;
pub mod scene;
pub mod tree64;
pub mod tree64_pool;

#[cfg(test)]
mod test_support;

#[derive(Debug)]
pub(crate) struct SubmitRejected(Box<str>);

impl std::fmt::Display for SubmitRejected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: native wgpu submission was not accepted", self.0)
    }
}

impl std::error::Error for SubmitRejected {}

/// Native paths require a real receipt before waiting, publishing or reclaiming.
/// The WebGPU backend cannot provide these receipts.
pub(crate) fn submit_native(
    queue: &wgpu::Queue,
    commands: impl IntoIterator<Item = wgpu::CommandBuffer>,
    operation: &str,
) -> Result<wgpu::SubmissionIndex, SubmitRejected> {
    queue
        .submit(commands)
        .ok_or_else(|| SubmitRejected(operation.into()))
}

pub use cull::{RectCullFrame, RectCullPipeline};
pub use draw_rect::RectDrawPipeline;
pub use draw_template::TemplateDrawPipeline;
pub use entity_buffers::{
    CommitError, EntityRenderState, EntityRenderStateKind, GpuEntityBuffers, LodLevel,
    RetiredQueue, TokenField,
};
pub use gbuffer::{
    GBuffer, GBUFFER_FORMAT_A, GBUFFER_FORMAT_B, GBUFFER_FORMAT_C, GBUFFER_FORMAT_DEPTH,
};
pub use lod::{distance, region_center, LodSelector, DEFAULT_HYSTERESIS_RATIO};
pub use merge_profile::{merge_regions_for_aabb, select_profile};
