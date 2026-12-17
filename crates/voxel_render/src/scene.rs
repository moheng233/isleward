//! GPU surface inputs and shared grid coordinates.
use voxel::surface_ir::codec::RenderClass;
pub const METERS_PER_VOXEL: f64 = 0.125;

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
