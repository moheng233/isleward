use super::PhysicsPipeline;
use crate::{
    broad_phase::Aabb as Bounds,
    geometry::contact::BoundGeometry,
    solver::{
        kernel::{
            State,
            dynamics::{IntegrationParameters, RigidBodySet},
            geometry::{Aabb, BroadPhaseBvh, Collider, ColliderHandle, ColliderSet, NarrowPhase},
        },
        simulation::{collider, vec3, vector},
    },
};
use parry3d_f64::bounding_volume::BoundingVolume;

#[derive(Default)]
pub(super) struct LocalEdits {
    roots: Vec<ColliderHandle>,
    pub(super) pairs: Vec<(ColliderHandle, ColliderHandle)>,
}

impl PhysicsPipeline {
    pub(crate) fn replace_local(
        &mut self,
        state: &mut State,
        handle: ColliderHandle,
        geometry: BoundGeometry,
    ) -> Result<(), String> {
        let co = &state.colliders[handle];
        let change = co
            .geometry
            .as_ref()
            .and_then(|old| geometry.change_from(old))
            .ok_or("local replacement needs a matching predecessor")?;
        let changed = !change.old.is_empty() || !change.new.is_empty();
        let shape = collider(&geometry)?.ok_or("empty local replacement")?;
        let co = state.colliders.index_mut_internal(handle);
        let parent = co
            .parent
            .as_mut()
            .ok_or("local replacement needs a parent")?;
        let body = parent.handle;
        parent.pos_wrt_parent = shape.position;
        co.pos.0 = *state.bodies[body].position() * shape.position;
        co.previous_geometry = co.geometry.replace(geometry).filter(|_| changed);
        co.shape = shape.shape;
        let rb = state.bodies.index_mut_internal(body);
        rb.ccd.ccd_thickness = rb
            .colliders()
            .iter()
            .map(|&id| &state.colliders[id])
            .filter(|c| c.is_enabled())
            .map(|c| c.shape.ccd_thickness())
            .fold(f64::MAX, f64::min);
        rb.mprops
            .recompute_max_extent(&state.colliders, &rb.colliders);
        if changed {
            self.edits.roots.push(handle);
            if rb.is_fixed() {
                state.ccd_solver.invalidate_fixed_targets_cache();
            }
            if rb.is_dynamic() {
                state.islands.wake_up(&mut state.bodies, body, true);
            }
        }
        Ok(())
    }
}

impl LocalEdits {
    pub(super) fn update_roots(
        &mut self,
        params: &IntegrationParameters,
        broad: &mut BroadPhaseBvh,
        narrow: &NarrowPhase,
        bodies: &RigidBodySet,
        colliders: &ColliderSet,
    ) {
        self.pairs.clear();
        if self.roots.is_empty() {
            return;
        }
        self.roots.sort_unstable_by_key(|h| h.into_raw_parts());
        // 两端可同时移出旧交区。旧图还可判别 BVH 槽位是否已经换代。
        self.collect_regions(params, broad, bodies, colliders, Some(narrow));
        broad.set_edited_aabbs(params, bodies, colliders, &self.roots);
    }

    pub(super) fn finish(
        &mut self,
        params: &IntegrationParameters,
        broad: &BroadPhaseBvh,
        bodies: &RigidBodySet,
        colliders: &mut ColliderSet,
    ) {
        if self.roots.is_empty() {
            return;
        }
        self.collect_regions(params, broad, bodies, colliders, None);
        for id in self.roots.drain(..) {
            if let Some(co) = colliders.get_mut_internal(id) {
                co.previous_geometry = None;
            }
        }
        self.pairs
            .sort_unstable_by_key(|(a, b)| (a.into_raw_parts(), b.into_raw_parts()));
        self.pairs.dedup();
    }

    fn collect_regions(
        &mut self,
        params: &IntegrationParameters,
        broad: &BroadPhaseBvh,
        bodies: &RigidBodySet,
        colliders: &ColliderSet,
        previous: Option<&NarrowPhase>,
    ) {
        for &id in &self.roots {
            let Some(co) = colliders.get(id).filter(|c| c.is_enabled()) else {
                continue;
            };
            let Some((old, new)) = co.previous_geometry.as_ref().zip(co.geometry.as_ref()) else {
                continue;
            };
            let Some(change) = new.change_from(old) else {
                continue;
            };
            let pose = bodies[co.parent().unwrap()].position();
            let margin = params.prediction_distance() + co.contact_skin();
            let regions = if previous.is_some() {
                change.old
            } else {
                change.new
            };
            for bounds in regions {
                let world = Aabb::new(vector(bounds.min), vector(bounds.max))
                    .transform_by(pose)
                    .loosened(margin);
                broad.visit_local(&world, |slot| {
                    let Some((target, other)) = colliders.get_unknown_gen(slot) else {
                        return;
                    };
                    if !target.is_enabled() || target.parent() == co.parent() {
                        return;
                    }
                    if previous.is_some_and(|graph| {
                        graph.contact_edge(id, other).is_none()
                            && graph.intersection_edge(id, other).is_none()
                    }) {
                        return;
                    }
                    let use_old = previous.is_some()
                        && self
                            .roots
                            .binary_search_by_key(&other.into_raw_parts(), |h| h.into_raw_parts())
                            .is_ok();
                    if !intersects_region(target, &world, bodies, use_old) {
                        return;
                    }
                    self.pairs
                        .push(if id.into_raw_parts() < other.into_raw_parts() {
                            (id, other)
                        } else {
                            (other, id)
                        });
                });
            }
        }
    }
}

fn intersects_region(
    target: &Collider,
    region: &Aabb,
    bodies: &RigidBodySet,
    before: bool,
) -> bool {
    let geometry = if before {
        &target.previous_geometry
    } else {
        &target.geometry
    };
    let (Some(geometry), Some(body)) = (geometry, target.parent()) else {
        return target.compute_collision_aabb(0.).intersects(region);
    };
    let local = region
        .loosened(target.contact_skin())
        .transform_by(&bodies[body].position().inverse());
    geometry.view().visit_raw(
        Bounds {
            min: vec3(local.mins),
            max: vec3(local.maxs),
        },
        |_, _| true,
    )
}
