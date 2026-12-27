use super::{Handle, Region, Replica, check_target};
use crate::logic::{SpatialId, SpatialSnapshot};
use isleward::scenes::MATERIALS;
use isleward_render::{
    PartIntent, PartPreview,
    preview::{Selection, StructureGhost, VoxelPreview},
};

const WARNING: [f32; 3] = [1., 0.018, 0.036];
const HOLOGRAM: [f32; 3] = [0.015, 1., 0.68];
const LOCKED: [f32; 3] = [1., 0.52, 0.065];

pub(super) fn image(source: &SpatialSnapshot) -> StructureGhost {
    let mut palette = [HOLOGRAM; 256];
    for (material, _) in &MATERIALS {
        palette[material.slot as usize] =
            std::array::from_fn(|i| 0.55 * HOLOGRAM[i] + 0.45 * material.color[i]);
    }
    StructureGhost::new(source, &palette)
}

#[derive(Default)]
pub(in crate::workshop) struct Framing {
    cached: Option<(SpatialId, u64, Region)>,
}

impl Framing {
    fn bounds(&mut self, source: &SpatialSnapshot) -> Option<Region> {
        if let Some((id, revision, bounds)) = self.cached
            && id == source.id
            && revision == source.structure_revision
        {
            return Some(bounds);
        }
        let mut bounds = source.voxels.aabb()?;
        for part in source.parts.iter() {
            let extent = part.extent();
            bounds.min = bounds.min.min(extent.min);
            bounds.max = bounds.max.max(extent.max - glam::IVec3::ONE);
        }
        let region = Region {
            lo: bounds.min,
            hi: bounds.max,
        };
        self.cached = Some((source.id, source.structure_revision, region));
        Some(region)
    }

    pub(in crate::workshop) fn present<'a>(
        &mut self,
        replica: Option<&'a Replica>,
        held: Option<&'a Handle>,
        states: &[SpatialSnapshot],
        hovered: Option<&SpatialSnapshot>,
        layers: &mut Vec<VoxelPreview<'_>>,
    ) -> Option<PartPreview<'a>> {
        if let Some(replica) = replica {
            let intent = if replica.blocked.is_some() {
                PartIntent::Blocked
            } else {
                PartIntent::Place
            };
            return Some(replica.image.preview(replica.pose, intent));
        }
        let (state, deletion) = if let Some(handle) = held {
            let (state, _) = handle.gripped(states)?;
            (
                state,
                handle
                    .delete
                    .as_ref()
                    .filter(|_| state.check_object_edit().is_ok()),
            )
        } else {
            let state = hovered?;
            check_target(state).ok()?;
            (state, None)
        };
        let bounds = self.bounds(state)?;
        layers.push(VoxelPreview {
            pose: state.pose,
            animations: Vec::new(),
            ghosts: Vec::new(),
            selection: Some(Selection {
                min: bounds.lo,
                max: bounds.hi,
                color: if deletion.is_some() {
                    WARNING
                } else if state.position_locked {
                    LOCKED
                } else {
                    HOLOGRAM
                },
            }),
        });
        Some(deletion?.image.preview(state.pose, PartIntent::Blocked))
    }
}
