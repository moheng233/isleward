// Adapted by Isleward from Rapier b0f27467, src/geometry/collider.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::dynamics::{RigidBodyHandle, RigidBodySet};

use crate::solver::kernel::geometry::{
    ActiveCollisionTypes, ColliderChanges, ColliderFlags, ColliderMassProps, ColliderMaterial,
    ColliderParent, ColliderPosition, ColliderShape, ColliderType, SharedShape,
};
use crate::solver::kernel::math::{Pose, Real};
use crate::solver::kernel::pipeline::ActiveEvents;
use crate::solver::kernel::{dynamics::IntegrationParameters, geometry::ColliderEnabled};
use parry3d_f64::bounding_volume::{Aabb, BoundingVolume};

#[derive(Clone, Debug)]
pub struct Collider {
    pub(crate) coll_type: ColliderType,
    pub(crate) geometry: Option<crate::geometry::contact::BoundGeometry>,
    pub(crate) previous_geometry: Option<crate::geometry::contact::BoundGeometry>,
    pub(crate) shape: ColliderShape,
    pub(crate) mprops: ColliderMassProps,
    pub(crate) changes: ColliderChanges,
    pub(crate) parent: Option<ColliderParent>,
    pub(crate) pos: ColliderPosition,
    pub(crate) material: ColliderMaterial,
    pub(crate) flags: ColliderFlags,
    contact_skin: Real,
    contact_force_event_threshold: Real,
}

impl Collider {
    pub(crate) fn reset_internal_references(&mut self) {
        self.changes = ColliderChanges::all();
    }

    pub(crate) fn effective_contact_force_event_threshold(&self) -> Real {
        if self
            .flags
            .active_events
            .contains(ActiveEvents::CONTACT_FORCE_EVENTS)
        {
            self.contact_force_event_threshold
        } else {
            Real::MAX
        }
    }

    pub fn parent(&self) -> Option<RigidBodyHandle> {
        self.parent.map(|parent| parent.handle)
    }

    pub fn is_sensor(&self) -> bool {
        self.coll_type.is_sensor()
    }

    pub fn contact_skin(&self) -> Real {
        self.contact_skin
    }

    pub fn is_enabled(&self) -> bool {
        matches!(self.flags.enabled, ColliderEnabled::Enabled)
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        match self.flags.enabled {
            ColliderEnabled::Enabled | ColliderEnabled::DisabledByParent => {
                if !enabled {
                    self.changes.insert(ColliderChanges::ENABLED_OR_DISABLED);
                    self.flags.enabled = ColliderEnabled::Disabled;
                }
            }
            ColliderEnabled::Disabled => {
                if enabled {
                    self.changes.insert(ColliderChanges::ENABLED_OR_DISABLED);
                    self.flags.enabled = ColliderEnabled::Enabled;
                }
            }
        }
    }

    pub fn position(&self) -> &Pose {
        &self.pos
    }

    pub fn compute_collision_aabb(&self, prediction: Real) -> Aabb {
        self.shape
            .compute_aabb(&self.pos)
            .loosened(self.contact_skin + prediction)
    }

    // TODO: we have a lot of different AABB computation functions
    //       We should group them somehow.
    pub fn compute_broad_phase_aabb(
        &self,
        params: &IntegrationParameters,
        bodies: &RigidBodySet,
    ) -> Aabb {
        let parent = self.parent.and_then(|p| Some((p, bodies.get(p.handle)?)));
        // Take soft-ccd into account by growing the aabb.
        let next_pose = parent.and_then(|(p, parent)| {
            (parent.soft_ccd_prediction() > 0.0).then(|| {
                parent.predict_position_using_velocity_and_forces_with_max_dist(
                    params.dt,
                    parent.soft_ccd_prediction(),
                ) * p.pos_wrt_parent
            })
        });

        let prediction_distance = params.prediction_distance();
        let mut aabb = self.compute_collision_aabb(prediction_distance / 2.0);
        if let Some(next_pose) = next_pose {
            let next_aabb = self
                .shape
                .compute_aabb(&next_pose)
                .loosened(self.contact_skin() + prediction_distance / 2.0);
            aabb.merge(&next_aabb);
        }

        aabb
    }
}

#[derive(Clone, Debug)]
#[must_use = "Builder functions return the updated builder"]
pub struct ColliderBuilder {
    pub shape: ColliderShape,
    pub mass_properties: ColliderMassProps,
    pub friction: Real,
    pub restitution: Real,
    pub position: Pose,
    pub is_sensor: bool,
    pub active_collision_types: ActiveCollisionTypes,
    pub filter_contacts: bool,
    pub active_events: ActiveEvents,

    pub enabled: bool,
    pub contact_force_event_threshold: Real,
    pub contact_skin: Real,
}

impl Default for ColliderBuilder {
    fn default() -> Self {
        Self::ball(0.5)
    }
}

impl ColliderBuilder {
    pub fn new(shape: impl Into<ColliderShape>) -> Self {
        Self {
            shape: shape.into(),
            mass_properties: ColliderMassProps::default(),
            friction: Self::default_friction(),
            restitution: 0.0,
            position: Pose::IDENTITY,
            is_sensor: false,

            active_collision_types: ActiveCollisionTypes::default(),
            filter_contacts: false,
            active_events: ActiveEvents::empty(),
            enabled: true,
            contact_force_event_threshold: 0.0,
            contact_skin: 0.0,
        }
    }

    pub fn ball(radius: Real) -> Self {
        Self::new(SharedShape::ball(radius))
    }

    #[cfg(test)]
    pub fn cuboid(hx: Real, hy: Real, hz: Real) -> Self {
        Self::new(SharedShape::cuboid(hx, hy, hz))
    }

    pub fn default_friction() -> Real {
        0.5
    }

    pub fn friction(mut self, friction: Real) -> Self {
        self.friction = friction;
        self
    }

    pub fn density(mut self, density: Real) -> Self {
        self.mass_properties = ColliderMassProps::Density(density);
        self
    }

    pub fn position(mut self, pos: Pose) -> Self {
        self.position = pos;
        self
    }

    pub fn build(&self) -> Collider {
        let shape = self.shape.clone();
        let material = ColliderMaterial {
            friction: self.friction,
            restitution: self.restitution,
        };
        let flags = ColliderFlags {
            active_collision_types: self.active_collision_types,
            filter_contacts: self.filter_contacts,
            active_events: self.active_events,
            enabled: if self.enabled {
                ColliderEnabled::Enabled
            } else {
                ColliderEnabled::Disabled
            },
        };
        let changes = ColliderChanges::all();
        let pos = ColliderPosition(self.position);
        let coll_type = if self.is_sensor {
            ColliderType::Sensor
        } else {
            ColliderType::Solid
        };

        Collider {
            shape,
            geometry: None,
            previous_geometry: None,
            mprops: self.mass_properties.clone(),
            material,
            parent: None,
            changes,
            pos,
            flags,
            coll_type,
            contact_force_event_threshold: self.contact_force_event_threshold,
            contact_skin: self.contact_skin,
        }
    }
}

impl From<ColliderBuilder> for Collider {
    fn from(val: ColliderBuilder) -> Collider {
        val.build()
    }
}
