use std::collections::HashMap;

use glam::{DMat4, DQuat, DVec3, DVec4, Mat4};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LogicalEntityId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RenderHandle {
    pub slot: u32,
    pub generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GeometryHandle {
    pub slot: u32,
    pub generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneError {
    InvalidPose,
    InvalidBounds,
    DuplicateIdentity,
    StaleHandle,
    RevisionRegression,
    Capacity,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidPose {
    translation: DVec3,
    rotation: DQuat,
}

impl Default for RigidPose {
    fn default() -> Self {
        Self {
            translation: DVec3::ZERO,
            rotation: DQuat::IDENTITY,
        }
    }
}

impl RigidPose {
    pub fn new(translation: DVec3, rotation: DQuat) -> Result<Self, SceneError> {
        if !translation.is_finite()
            || !rotation.is_finite()
            || (rotation.length_squared() - 1.0).abs() > 1e-12
        {
            return Err(SceneError::InvalidPose);
        }
        Ok(Self {
            translation,
            rotation,
        })
    }

    pub fn translation(self) -> DVec3 {
        self.translation
    }
    pub fn rotation(self) -> DQuat {
        self.rotation
    }
    pub fn transform_point(self, local_meters: DVec3) -> DVec3 {
        self.translation + self.rotation * local_meters
    }
    pub fn inverse_point(self, world_meters: DVec3) -> DVec3 {
        self.rotation.conjugate() * (world_meters - self.translation)
    }
    pub fn transform_normal(self, normal: DVec3) -> DVec3 {
        self.rotation * normal
    }
    pub fn relative_matrix(self, camera: DVec3, local_origin_meters: DVec3) -> Mat4 {
        DMat4::from_rotation_translation(
            self.rotation,
            (self.translation - camera) + self.rotation * local_origin_meters,
        )
        .as_mat4()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub min: DVec3,
    pub max: DVec3,
}

impl Bounds {
    pub fn new(min: DVec3, max: DVec3) -> Result<Self, SceneError> {
        if !min.is_finite() || !max.is_finite() || !min.cmple(max).all() {
            return Err(SceneError::InvalidBounds);
        }
        Ok(Self { min, max })
    }
    pub fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }
    pub fn transformed(self, pose: RigidPose) -> Self {
        let center = (self.min + self.max) * 0.5;
        let extent = (self.max - self.min) * 0.5;
        let rotation = glam::DMat3::from_quat(pose.rotation);
        let extent = rotation.x_axis.abs() * extent.x
            + rotation.y_axis.abs() * extent.y
            + rotation.z_axis.abs() * extent.z;
        let center = pose.transform_point(center);
        Self {
            min: center - extent,
            max: center + extent,
        }
    }
}

pub struct Frustum {
    planes: [DVec4; 6],
}

impl Frustum {
    pub fn from_view_projection(matrix: DMat4) -> Self {
        let rows = matrix.transpose();
        Self {
            planes: [
                rows.w_axis + rows.x_axis,
                rows.w_axis - rows.x_axis,
                rows.w_axis + rows.y_axis,
                rows.w_axis - rows.y_axis,
                rows.z_axis,
                rows.w_axis - rows.z_axis,
            ],
        }
    }
    pub fn intersects(&self, bounds: Bounds) -> bool {
        self.planes.iter().all(|plane| {
            let normal = plane.truncate();
            let positive = DVec3::new(
                if normal.x >= 0.0 {
                    bounds.max.x
                } else {
                    bounds.min.x
                },
                if normal.y >= 0.0 {
                    bounds.max.y
                } else {
                    bounds.min.y
                },
                if normal.z >= 0.0 {
                    bounds.max.z
                } else {
                    bounds.min.z
                },
            );
            normal.dot(positive) + plane.w >= -1e-9 * normal.length()
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InstanceMetrics {
    pub pose_updates: u64,
    pub content_updates: u64,
    pub builds: u64,
}

#[derive(Debug)]
pub struct Instance {
    pub identity: LogicalEntityId,
    pub pose: RigidPose,
    pub revision: u64,
    pub geometry: Option<GeometryHandle>,
    pub local_bounds: Option<Bounds>,
    pub world_bounds: Option<Bounds>,
    pub metrics: InstanceMetrics,
}

struct Slot {
    generation: u64,
    instance: Option<Instance>,
}

#[derive(Default)]
pub struct Scene {
    slots: Vec<Slot>,
    free: Vec<u32>,
    identities: HashMap<LogicalEntityId, RenderHandle>,
}

impl Scene {
    pub fn register(
        &mut self,
        identity: LogicalEntityId,
        pose: RigidPose,
    ) -> Result<RenderHandle, SceneError> {
        if self.identities.contains_key(&identity) {
            return Err(SceneError::DuplicateIdentity);
        }
        let index = if let Some(index) = self.free.pop() {
            index
        } else {
            let index = u32::try_from(self.slots.len()).map_err(|_| SceneError::Capacity)?;
            self.slots.push(Slot {
                generation: 1,
                instance: None,
            });
            index
        };
        let slot = &mut self.slots[index as usize];
        let handle = RenderHandle {
            slot: index,
            generation: slot.generation,
        };
        slot.instance = Some(Instance {
            identity,
            pose,
            revision: 0,
            geometry: None,
            local_bounds: None,
            world_bounds: None,
            metrics: InstanceMetrics::default(),
        });
        self.identities.insert(identity, handle);
        Ok(handle)
    }
    pub fn handle(&self, identity: LogicalEntityId) -> Option<RenderHandle> {
        self.identities.get(&identity).copied()
    }
    pub fn get(&self, handle: RenderHandle) -> Result<&Instance, SceneError> {
        self.slots
            .get(handle.slot as usize)
            .filter(|slot| slot.generation == handle.generation)
            .and_then(|slot| slot.instance.as_ref())
            .ok_or(SceneError::StaleHandle)
    }
    fn get_mut(&mut self, handle: RenderHandle) -> Result<&mut Instance, SceneError> {
        self.slots
            .get_mut(handle.slot as usize)
            .filter(|slot| slot.generation == handle.generation)
            .and_then(|slot| slot.instance.as_mut())
            .ok_or(SceneError::StaleHandle)
    }
    pub fn update_pose(&mut self, handle: RenderHandle, pose: RigidPose) -> Result<(), SceneError> {
        let instance = self.get_mut(handle)?;
        if instance.pose != pose {
            instance.pose = pose;
            instance.world_bounds = instance.local_bounds.map(|bounds| bounds.transformed(pose));
            instance.metrics.pose_updates += 1;
        }
        Ok(())
    }
    pub fn update_content(
        &mut self,
        handle: RenderHandle,
        revision: u64,
    ) -> Result<bool, SceneError> {
        let instance = self.get_mut(handle)?;
        if revision < instance.revision {
            return Err(SceneError::RevisionRegression);
        }
        let changed = revision != instance.revision;
        if changed {
            instance.revision = revision;
            instance.metrics.content_updates += 1;
        }
        Ok(changed)
    }
    pub fn publish_geometry(
        &mut self,
        handle: RenderHandle,
        revision: u64,
        geometry: Option<GeometryHandle>,
        bounds: Option<Bounds>,
    ) -> Result<(), SceneError> {
        let instance = self.get_mut(handle)?;
        if revision != instance.revision {
            return Err(SceneError::RevisionRegression);
        }
        instance.geometry = geometry;
        instance.local_bounds = bounds;
        instance.world_bounds = bounds.map(|bounds| bounds.transformed(instance.pose));
        Ok(())
    }

    pub fn record_build(&mut self, handle: RenderHandle) -> Result<(), SceneError> {
        self.get_mut(handle)?.metrics.builds += 1;
        Ok(())
    }
    pub fn remove(&mut self, handle: RenderHandle) -> Result<Instance, SceneError> {
        let identity = self.get(handle)?.identity;
        self.identities.remove(&identity);
        let slot = &mut self.slots[handle.slot as usize];
        let instance = slot.instance.take().ok_or(SceneError::StaleHandle)?;
        if let Some(next) = slot.generation.checked_add(1) {
            slot.generation = next;
            self.free.push(handle.slot);
        }
        Ok(instance)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifecycle_and_pose_do_not_rebuild_content() {
        let mut scene = Scene::default();
        let first = scene
            .register(LogicalEntityId(7), RigidPose::default())
            .unwrap();
        assert_eq!(
            scene.register(LogicalEntityId(7), RigidPose::default()),
            Err(SceneError::DuplicateIdentity)
        );
        scene.update_content(first, 3).unwrap();
        let geometry = GeometryHandle {
            slot: 8,
            generation: 4,
        };
        scene.record_build(first).unwrap();
        scene
            .publish_geometry(
                first,
                3,
                Some(geometry),
                Some(Bounds::new(DVec3::ZERO, DVec3::ONE).unwrap()),
            )
            .unwrap();
        for step in 0..100 {
            scene
                .update_pose(
                    first,
                    RigidPose::new(
                        DVec3::new(step as f64, -2.0, 1.0),
                        DQuat::from_rotation_z(step as f64),
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        let instance = scene.get(first).unwrap();
        assert_eq!(
            (
                instance.revision,
                instance.geometry,
                instance.metrics.builds
            ),
            (3, Some(geometry), 1)
        );
        assert_eq!(
            scene.update_content(first, 2),
            Err(SceneError::RevisionRegression)
        );
        scene.remove(first).unwrap();
        let second = scene
            .register(LogicalEntityId(7), RigidPose::default())
            .unwrap();
        assert_eq!(first.slot, second.slot);
        assert_ne!(first.generation, second.generation);
        assert!(scene.get(first).is_err());
        assert!(scene.update_pose(first, RigidPose::default()).is_err());
        assert!(
            scene
                .publish_geometry(first, 3, Some(geometry), None)
                .is_err()
        );
        assert!(scene.remove(first).is_err());
        assert_eq!(scene.handle(LogicalEntityId(7)), Some(second));
    }

    #[test]
    fn rigid_space_precision_and_bounds() {
        let pose = RigidPose::new(DVec3::splat(1e9), DQuat::from_rotation_z(0.7)).unwrap();
        let local = DVec3::new(-4.0, 0.0625, 8.0);
        assert!((pose.inverse_point(pose.transform_point(local)) - local).length() < 2e-7);
        let relative = pose.relative_matrix(DVec3::splat(1e9), local);
        assert!((relative.w_axis.truncate().as_dvec3() - pose.rotation() * local).length() < 1e-6);
        let bounds = Bounds::new(-DVec3::ONE, DVec3::new(2.0, 4.0, 8.0)).unwrap();
        let transformed = bounds.transformed(pose);
        for mask in 0..8 {
            let point = DVec3::new(
                if mask & 1 == 0 {
                    bounds.min.x
                } else {
                    bounds.max.x
                },
                if mask & 2 == 0 {
                    bounds.min.y
                } else {
                    bounds.max.y
                },
                if mask & 4 == 0 {
                    bounds.min.z
                } else {
                    bounds.max.z
                },
            );
            let point = pose.transform_point(point);
            assert!(point.cmpge(transformed.min - DVec3::splat(2e-7)).all());
            assert!(point.cmple(transformed.max + DVec3::splat(2e-7)).all());
        }
        assert!(RigidPose::new(DVec3::ZERO, DQuat::from_xyzw(0.0, 0.0, 0.0, 2.0)).is_err());
        assert!(RigidPose::new(DVec3::splat(f64::NAN), DQuat::IDENTITY).is_err());
    }

    #[test]
    fn exhausted_generation_retires_slot_without_wrapping() {
        let mut scene = Scene::default();
        let handle = scene
            .register(LogicalEntityId(1), RigidPose::default())
            .unwrap();
        scene.slots[handle.slot as usize].generation = u64::MAX;
        let exhausted = RenderHandle {
            slot: handle.slot,
            generation: u64::MAX,
        };
        scene.identities.insert(LogicalEntityId(1), exhausted);
        scene.remove(exhausted).unwrap();
        let replacement = scene
            .register(LogicalEntityId(1), RigidPose::default())
            .unwrap();
        assert_ne!(replacement.slot, exhausted.slot);
        assert!(scene.get(exhausted).is_err());
        assert!(scene.get(handle).is_err());
    }

    #[test]
    fn clip_volume_includes_intersections_and_rejects_outside() {
        let frustum = Frustum::from_view_projection(DMat4::IDENTITY);
        assert!(
            frustum
                .intersects(Bounds::new(DVec3::new(-0.5, -0.5, 0.0), DVec3::splat(0.5)).unwrap())
        );
        assert!(
            frustum
                .intersects(Bounds::new(DVec3::new(-2.0, -2.0, -1.0), DVec3::splat(2.0)).unwrap())
        );
        assert!(
            !frustum.intersects(Bounds::new(DVec3::new(2.0, 0.0, 0.0), DVec3::splat(3.0)).unwrap())
        );
        assert!(!frustum.intersects(Bounds::new(DVec3::splat(-2.0), DVec3::splat(-1.5)).unwrap()));
    }
}
