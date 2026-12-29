use super::*;
use isleward_physics::broad_phase::{Aabb, DynamicTree, Leaf};
use std::collections::HashMap;

#[cfg(test)]
mod tests;

const PICK: u8 = 1;
const COLLISION: u8 = 2;
const FIELD: u8 = 4;

#[derive(Clone)]
pub(in crate::logic) struct Boundary {
    pub body: TreeBody,
    family: SpatialId,
    pub(in crate::logic) voxel_colliders: usize,
}

impl Boundary {
    fn intersects(&self, pose: Pose, shape: &Collider) -> bool {
        let body = &self.body;
        let center = body.pose.local(pose.point((shape.min + shape.max) * 0.5));
        let r = (shape.max - shape.min).length() * 0.5;
        let query = Aabb {
            min: center - r,
            max: center + r,
        };
        body.colliders.visit_raw(query, |ci| {
            #[cfg(test)]
            tests::VISITS.with_borrow_mut(|v| v.fixed += 1);
            let other = body.colliders.raw(ci);
            if !query.max.cmpgt(other.min).all() || !query.min.cmplt(other.max).all() {
                return false;
            }
            #[cfg(test)]
            tests::VISITS.with_borrow_mut(|v| v.overlaps += 1);
            solver::overlaps(pose, shape, body.pose, other)
        })
    }
}

#[derive(Clone)]
struct Object {
    pose: Pose,
    voxels: Weak<ModelVersion>,
    parts: Weak<PartVersion>,
    pick: Option<Aabb>,
    field: Option<MeterBox>,
    local: Option<Aabb>,
    mask: u8,
    leaf: Option<Leaf>,
}

impl Object {
    fn new(entity: &SpatialEntity, leaf: Option<Leaf>) -> Self {
        let model = entity.config.voxels.snapshot();
        let parts = &entity.config.parts.current;
        let voxels = model.aabb().map(|b| Aabb {
            min: b.min.as_dvec3() * CELL,
            max: (b.max.as_dvec3() + DVec3::ONE) * CELL,
        });
        let pickup = parts.iter().flat_map(PartInstance::pickup).map(|b| Aabb {
            min: b.min,
            max: b.max,
        });
        let pick = voxels.into_iter().chain(pickup).reduce(Aabb::union);
        let rigid = entity.simulation.rigid.as_ref();
        let colliders = rigid.and_then(|r| r.body.colliders.bounds());
        let field = rigid.and_then(|r| r.field);
        let local = [
            pick,
            colliders,
            field.map(|b| Aabb {
                min: b.min,
                max: b.max,
            }),
        ]
        .into_iter()
        .flatten()
        .reduce(Aabb::union);
        let mask = (u8::from(pick.is_some()) * PICK)
            | (u8::from(colliders.is_some()) * COLLISION)
            | (u8::from(field.is_some()) * FIELD);
        Self {
            pose: entity.simulation.pose,
            voxels: Arc::downgrade(&model),
            parts: Arc::downgrade(parts),
            pick,
            field,
            local,
            mask,
            leaf,
        }
    }

    fn publish(&mut self, tree: &mut DynamicTree<SpatialId>, id: SpatialId) {
        let Some(bounds) = self.local.map(|b| b.world(self.pose)) else {
            if let Some(old) = self.leaf.take() {
                tree.remove(old);
            }
            return;
        };
        if let Some(leaf) = &mut self.leaf {
            tree.update(leaf, bounds, id, self.mask);
        } else {
            self.leaf = Some(tree.insert(bounds, id, self.mask));
        }
    }
}

#[derive(Clone, Default)]
pub(in crate::logic) struct Projection {
    tree: DynamicTree<SpatialId>,
    objects: HashMap<SpatialId, Object>,
    bodies: BTreeMap<SpatialId, Boundary>,
}

impl Projection {
    pub(in crate::logic) fn debug_boundary(&self, id: SpatialId) -> Option<&Boundary> {
        self.bodies.get(&id)
    }

    pub(in crate::logic) fn id_for_local(&self, local: u64) -> Option<SpatialId> {
        self.bodies.keys().find(|id| id.local == local).copied()
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = &Boundary> {
        self.bodies.values()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.bodies.is_empty()
    }

    pub(super) fn body(&self, id: SpatialId) -> Option<&TreeBody> {
        self.bodies.get(&id).map(|b| &b.body)
    }

    pub(super) fn intersects(&self, pose: Pose, shape: &Collider, excluded: &[SpatialId]) -> bool {
        let world = Aabb::from(shape).world(pose);
        self.tree.any(world, COLLISION, |id| {
            !excluded.contains(&id) && self.bodies[&id].intersects(pose, shape)
        })
    }

    pub(super) fn grip_visible(&self, eye: DVec3, target: SpatialId, point: DVec3) -> bool {
        let ray = point - eye;
        let length = ray.length();
        if !(1e-6..=Grip::REACH).contains(&length) {
            return false;
        }
        let direction = ray / length;
        let reach = length - 1e-6;
        let Some(intersects) = pick::segment(eye, direction, reach) else {
            return false;
        };
        !self.tree.query(PICK, &intersects, |id| {
            let object = &self.objects[&id];
            if id == target || !intersects(object.pick.unwrap().world(object.pose)) {
                return false;
            }
            let Some((voxels, parts)) = object.voxels.upgrade().zip(object.parts.upgrade()) else {
                return true;
            };
            let (origin, local) = object.pose.local_ray(eye, direction);
            pick::pick_local(&voxels, &parts, origin, local, reach).is_some()
        })
    }

    pub(super) fn copy_blocked(&self, source: SpatialId, pose: Pose, player: &Character) -> bool {
        let shapes = &self.bodies[&source].body.colliders;
        shapes.is_empty() || self.blocked(shapes, pose, Some(player), &[])
    }

    pub(super) fn blocked(
        &self,
        shapes: &LocalTree,
        pose: Pose,
        player: Option<&Character>,
        excluded: &[SpatialId],
    ) -> bool {
        let Some(bounds) = shapes.bounds() else {
            return false;
        };
        if player.is_some_and(|player| overlaps_player(shapes, pose, player)) {
            return true;
        }
        self.tree.any(bounds.world(pose), COLLISION, |id| {
            #[cfg(test)]
            tests::VISITS.with_borrow_mut(|v| v.scene += 1);
            if excluded.contains(&id) {
                return false;
            }
            let other = &self.bodies[&id];
            let relative = Pose {
                translation: pose.local(other.body.pose.translation),
                rotation: pose.rotation.conjugate() * other.body.pose.rotation,
            };
            other.body.colliders.bounds().is_some_and(|b| {
                shapes.visit_raw(b.world(relative), |i| {
                    #[cfg(test)]
                    tests::VISITS.with_borrow_mut(|v| v.moved += 1);
                    other.intersects(pose, shapes.raw(i))
                })
            })
        })
    }

    pub(super) fn overlaps_player(&self, player: &Character) -> bool {
        self.tree
            .any(player.bounds_in(Pose::IDENTITY), COLLISION, |id| {
                let body = &self.bodies[&id].body;
                overlaps_player(&body.colliders, body.pose, player)
            })
    }

    pub(super) fn field_at(&self, point: DVec3) -> Option<&TreeBody> {
        let mut best: Option<&TreeBody> = None;
        let distance = |b: &TreeBody| b.center().distance_squared(point);
        self.tree.any(
            Aabb {
                min: point,
                max: point,
            },
            FIELD,
            |id| {
                let object = &self.objects[&id];
                let field = object.field.unwrap();
                let local = object.pose.local(point);
                let body = &self.bodies[&id].body;
                if field.min.cmple(local).all()
                    && local.cmplt(field.max).all()
                    && best.is_none_or(|old| {
                        distance(body)
                            .total_cmp(&distance(old))
                            .then(body.id.cmp(&old.id))
                            .is_lt()
                    })
                {
                    best = Some(body);
                }
                false
            },
        );
        best
    }

    pub(in crate::logic) fn matches(&self, state: &SpatialSnapshot) -> bool {
        // Weak 持有控制块，原版本释放后地址仍不可复用。公开快照字段允许调用方单独替换。
        self.objects.get(&state.id).is_some_and(|object| {
            object.pose == state.pose
                && object.voxels.as_ptr() == Arc::as_ptr(&state.voxels)
                && object.parts.as_ptr() == Arc::as_ptr(&state.parts)
        })
    }

    pub(in crate::logic) fn pick_candidates(
        &self,
        intersects: impl Fn(Aabb) -> bool,
    ) -> Vec<SpatialId> {
        let mut ids = Vec::new();
        self.tree.query(PICK, &intersects, |id| {
            let object = &self.objects[&id];
            if intersects(object.pick.unwrap().world(object.pose)) {
                ids.push(id);
            }
            false
        });
        ids.sort_unstable();
        ids
    }

    pub(super) fn moved(&mut self, id: SpatialId, body: &TreeBody) {
        let old = &mut self.bodies.get_mut(&id).unwrap().body;
        if old.pose != body.pose {
            let object = self.objects.get_mut(&id).unwrap();
            object.pose = body.pose;
            object.publish(&mut self.tree, id);
        }
        old.clone_from(body);
    }
}

fn overlaps_player(tree: &LocalTree, pose: Pose, player: &Character) -> bool {
    tree.visit_raw(player.bounds_in(pose), |i| {
        #[cfg(test)]
        tests::VISITS.with_borrow_mut(|v| v.player += 1);
        player.overlaps(pose, tree.raw(i))
    })
}

impl Physics {
    pub(in crate::logic) fn clear_indexes(&mut self) {
        self.projection = Arc::default();
        self.broad = BroadPhase::default();
        self.family_sizes.clear();
        self.balanced = false;
    }

    pub(in crate::logic) fn publish(&mut self, id: SpatialId, entity: Option<&SpatialEntity>) {
        self.shafts.changed = true;
        let scene = Arc::make_mut(&mut self.projection);
        let leaf = scene.objects.remove(&id).and_then(|o| o.leaf);
        if let Some(old) = scene.bodies.remove(&id) {
            self.balanced = false;
            let count = self.family_sizes.get_mut(&old.family).unwrap();
            *count -= 1;
            if *count == 0 {
                self.family_sizes.remove(&old.family);
            }
        }
        let Some(entity) = entity else {
            if let Some(leaf) = leaf {
                scene.tree.remove(leaf);
            }
            return;
        };
        if let Some(&key) = self.rotors.heads.get(&id) {
            let directly_mounted = entity
                .config
                .parts
                .current
                .iter()
                .any(|part| part.support().is_some_and(RotorState::disk_cell));
            let axes = &mut Arc::make_mut(&mut self.rotors).axes;
            axes.get_mut(&key).unwrap().has_direct_mounts = directly_mounted;
        }
        let mut object = Object::new(entity, leaf);
        object.publish(&mut scene.tree, id);
        scene.objects.insert(id, object);
        if let Some(rigid) = &entity.simulation.rigid {
            self.balanced = false;
            *self.family_sizes.entry(entity.family).or_default() += 1;
            scene.bodies.insert(
                id,
                Boundary {
                    body: rigid.body.clone(),
                    family: entity.family,
                    voxel_colliders: rigid.geometry.voxel_count(),
                },
            );
        }
    }
}
