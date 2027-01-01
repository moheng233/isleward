pub mod gbuffer;
mod pipeline;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;

pub use gbuffer::{GBUFFER_FORMAT_A, GBUFFER_FORMAT_B, GBUFFER_FORMAT_DEPTH, GBuffer};
pub use pipeline::{AntiAliasing, SceneView, ViewTiming};

pub const METERS_PER_VOXEL: f64 = 0.125;
pub const PARENT_WGSL: &str = include_str!("parent.wgsl");

pub trait GeometryPass {
    fn draw_geometry(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &GBuffer,
        timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    );

    fn has_transparency(&self) -> bool {
        false
    }

    fn draw_transparency(&self, _pass: &mut wgpu::RenderPass<'_>, _format: wgpu::TextureFormat) {}
}
