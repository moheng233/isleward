//! GPU 侧模块：实体级 ABI、缓冲管理与渲染管线（v2 Phase C 起挂载）。
//!
//! 当前提供 Merge 区域 profile 选择与区域划分（[`merge_profile`]）、
//! CPU/WGSL 共享 POD ABI（[`abi`]）与每实体 GPU buffer 管理
//! （[`entity_buffers`]：矩形/模板 VBO/IBO/key 表四缓冲 + active/building
//! 双缓冲 + [`BuildToken`] 交换）；`gbuffer`/`draw_rect`/`cull` 等随
//! Phase D 起逐步加入（PLAN §3.2）。[`test_support`]（仅测试编译）提供
//! 跨子模块共享的 headless device 基建。

pub mod abi;
pub mod entity_buffers;
pub mod merge_profile;

#[cfg(test)]
mod test_support;

pub use entity_buffers::{
    CommitError, EntityRenderState, EntityRenderStateKind, GpuEntityBuffers, LodLevel,
    RetiredQueue, TokenField,
};
pub use merge_profile::{merge_regions_for_aabb, select_profile};
