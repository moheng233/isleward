//! GPU surface compilation, geometry storage and the shared reverse-Z view.
pub mod compiled;
pub mod gbuffer;
pub mod pipeline;
pub mod scene_shared;
#[cfg(test)]
mod test_support;
pub use gbuffer::{
    GBUFFER_FORMAT_A, GBUFFER_FORMAT_B, GBUFFER_FORMAT_C, GBUFFER_FORMAT_DEPTH, GBuffer,
    GBufferLayout,
};
pub use pipeline::{AntiAliasing, ViewTiming, VoxelView};
