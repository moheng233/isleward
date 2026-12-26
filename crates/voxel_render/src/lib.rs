//! GPU-only voxel surface compilation and drawing.
pub mod camera;
pub mod gpu;
pub mod scene;

pub use gpu::compiled::model::{VoxelModel, VoxelModelPipeline};
