//! GPU surface inputs and shared grid coordinates.
pub use render_view::METERS_PER_VOXEL;
use voxel::surface_ir::codec::RenderClass;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaterialBuildRules {
    /// Frozen geometry-relevant classification, indexed by stable material identity.
    pub classes: [RenderClass; 256],
}

impl Default for MaterialBuildRules {
    fn default() -> Self {
        Self {
            classes: [RenderClass::Opaque; 256],
        }
    }
}
