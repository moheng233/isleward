//! GPU surface inputs and shared grid coordinates.
use glam::IVec3;
use voxel::surface_ir::codec::RenderClass;
pub const METERS_PER_VOXEL: f64 = 0.125;
pub const CELL_EDGE: i32 = voxel::BLOCK_SIZE as i32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CellCoord(pub IVec3);

impl CellCoord {
    pub fn containing(voxel: IVec3) -> Self {
        Self(voxel.div_euclid(IVec3::splat(CELL_EDGE)))
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InterfaceRule {
    /// Opaque contacts remove overlap regardless of material. Non-opaque contacts
    /// use the same rules as MaterialBoundaries; they are never treated as solid.
    OpaqueShapeCoverage,
    /// Distinct opaque materials retain one interface (lower material ID owns it).
    /// Opaque hides Masked/Blend overlap; the opaque side remains. Masked coverage
    /// is unknown, so Masked/Masked and Masked/Blend retain both oriented surfaces.
    /// Equal Blend media remove overlap; different Blend media retain one surface
    /// owned by the lower material ID. Uncovered portions always remain.
    MaterialBoundaries,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaterialBuildRules {
    /// Frozen geometry-relevant classification, indexed by stable material identity.
    pub classes: [RenderClass; 256],
    pub interface: InterfaceRule,
}

impl Default for MaterialBuildRules {
    fn default() -> Self {
        Self {
            classes: [RenderClass::Opaque; 256],
            interface: InterfaceRule::OpaqueShapeCoverage,
        }
    }
}
