//! GPU surface compilation, geometry storage and the shared reverse-Z view.
pub mod compiled;
pub mod material;
pub mod pipeline;
mod scene_shared;
pub use pipeline::{AntiAliasing, ViewTiming, VoxelView};
#[cfg(test)]
use render_view::test_support;
pub use render_view::{GBUFFER_FORMAT_A, GBUFFER_FORMAT_B, GBUFFER_FORMAT_DEPTH, GBuffer, gbuffer};
