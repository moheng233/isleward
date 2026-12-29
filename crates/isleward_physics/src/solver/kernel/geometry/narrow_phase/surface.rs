use crate::{
    Pose,
    geometry::{
        boundary::{Merged, candidates},
        contact::{Decision, Exclusion, PairView, Patches, Response, Witness},
        convex, patch,
    },
    precision::RIGID_CONTACT_M,
    solver::{
        kernel::{
            dynamics::RigidBody,
            geometry::{
                Collider, Contact, ContactManifold,
                contact_clustering::transfer_filtered,
                contact_pair::{DerivedRows, RigidPairContacts},
            },
            math::MAX_MANIFOLD_POINTS,
            pipeline::PhysicsHooks,
        },
        simulation::{quat, vec3, vector},
    },
};
use parry3d_f64::shape::PackedFeatureId;

#[derive(Default)]
pub(super) struct Scratch {
    raw: Vec<Witness>,
    verified: Vec<Witness>,
    indices: Vec<([Merged; 2], usize)>,
    patches: Patches,
    previous: DerivedRows,
}

fn body_pose(body: &RigidBody) -> Pose {
    Pose {
        translation: vec3(body.position().translation),
        rotation: quat(body.position().rotation),
    }
}

pub(super) struct Surface<'a> {
    pair: PairView<'a>,
    mask: Option<Exclusion>,
    bodies: [&'a RigidBody; 2],
    colliders: [&'a Collider; 2],
}

impl<'a> Surface<'a> {
    pub(super) fn for_pair(
        [a, b]: [Option<&'a RigidBody>; 2],
        colliders: [&'a Collider; 2],
        hooks: &dyn PhysicsHooks,
    ) -> Option<Self> {
        let bodies = [a?, b?];
        let [left, right] = colliders;
        let shapes = [left.geometry.as_ref()?, right.geometry.as_ref()?];
        let mask = if left.flags.filter_contacts || right.flags.filter_contacts {
            hooks.exclusion(bodies.map(|b| b.slot))
        } else {
            None
        };
        if mask.is_none() && !shapes.iter().any(|s| s.needs_boundary()) {
            return None;
        }
        let poses = bodies.map(body_pose);
        let pair = PairView::new(shapes.map(|s| s.view()), poses, Response(0));
        Some(Self {
            pair,
            mask,
            bodies,
            colliders,
        })
    }

    fn append_raw(
        out: &mut Vec<Witness>,
        leaves: [&crate::Collider; 2],
        m: &ContactManifold,
        indices: impl Iterator<Item = usize>,
    ) {
        let centers = leaves.map(|c| (c.min + c.max) * 0.5);
        out.extend(indices.map(|i| &m.points[i]).map(|p| Witness {
            local: [centers[0] + vec3(p.local_p1), centers[1] + vec3(p.local_p2)],
            n_a: vec3(m.local_n1),
            gap: p.dist,
            feature: [None; 2],
        }));
    }

    fn patches(&self, manifolds: &[ContactManifold], margin: f64, scratch: &mut Scratch) {
        let indices = &mut scratch.indices;
        indices.clear();
        indices.extend(manifolds.iter().enumerate().map(|(i, m)| {
            (
                [Merged(m.subshape1 as usize), Merged(m.subshape2 as usize)],
                i,
            )
        }));
        indices.sort_unstable();
        let patches = &mut scratch.patches;
        patches.pieces.clear();
        patches.vertices.clear();
        candidates(&self.pair, margin, |key| {
            let leaves = [
                self.pair.sides[0].leaf(key[0]),
                self.pair.sides[1].leaf(key[1]),
            ];
            let raw = &mut scratch.raw;
            raw.clear();
            let start = indices.partition_point(|(k, _)| *k < key);
            for &(_, i) in indices[start..].iter().take_while(|(k, _)| *k == key) {
                let m = &manifolds[i];
                Self::append_raw(raw, leaves, m, 0..m.points.len());
            }
            let fixed = &mut scratch.verified;
            let [a, b] = self.bodies;
            let relative_velocity = |local| {
                let world = *a.position() * vector(local);
                let delta = b.velocity_at_point(world) - a.velocity_at_point(world);
                vec3(a.position().rotation.inverse() * delta)
            };
            let points = match convex::verify_motion(
                leaves,
                self.pair.b_in_a,
                margin,
                raw,
                fixed,
                relative_velocity,
            ) {
                Decision::Separate => return,
                Decision::Keep => raw,
                Decision::Replace => fixed,
            };
            patch::exposed_motion(
                &self.pair,
                key,
                points,
                self.mask.as_ref(),
                patches,
                relative_velocity,
            );
        });
    }

    pub(super) fn derive(
        &self,
        rigid: &mut RigidPairContacts,
        margin: f64,
        dt: f64,
        prediction: f64,
        scratch: &mut Scratch,
    ) -> bool {
        self.patches(rigid.manifolds.as_slice(), margin, scratch);
        let rows = rigid.derived.get_or_insert_with(Default::default);
        core::mem::swap(&mut scratch.previous, rows);
        rows.mask = self.mask;
        for m in rigid.manifolds.as_mut_slice() {
            m.data.solver_contacts.clear();
            for p in &mut m.points {
                p.data = Default::default();
            }
        }
        rows.keys.clear();
        rows.starts.clear();
        let [a, b] = self.bodies;
        let skin = self.colliders[0].contact_skin() + self.colliders[1].contact_skin();
        let world = |w: &Witness| {
            [
                *a.position() * vector(w.local[0]),
                *b.position() * vector(w.local[1]),
            ]
        };
        patch::group(
            &self.pair,
            &scratch.patches,
            |site| {
                let p = &site.point;
                eligible(p.gap - skin, dt, || {
                    let [x, y] = world(p);
                    let v = b.velocity_at_point(y) - a.velocity_at_point(x);
                    v.dot(a.position().rotation * vector(p.n_a))
                })
            },
            |points| {
                assert!((1..=MAX_MANIFOLD_POINTS).contains(&points.len()));
                rows.starts.push(rows.keys.len());
                rows.keys.extend_from_slice(points);
            },
        );

        let offsets = self.colliders.map(|c| c.parent.unwrap().pos_wrt_parent);
        let previous = &mut rigid.solver_clusters_prev;
        core::mem::swap(previous, &mut rigid.solver_clusters);
        let prev = previous.as_mut_slice();
        let lost_slot = prev
            .iter()
            .skip(rows.starts.len())
            .any(|m| m.data.graph_pos.is_some());
        rigid.solver_clusters.edit(|out| {
            out.resize_with(rows.starts.len(), ContactManifold::new);
            for (i, m) in out.iter_mut().enumerate() {
                let start = rows.starts[i];
                let end = rows.starts.get(i + 1).copied().unwrap_or(rows.keys.len());
                let first = &rows.keys[start];
                if let Some(old) = prev.get_mut(i) {
                    core::mem::swap(&mut m.data, &mut old.data);
                } else {
                    m.data = Default::default();
                }
                m.points.clear();
                m.local_n1 = vector(first.normals[0]);
                m.local_n2 = vector(first.normals[1]);
                for index in start..end {
                    let p = &rows.keys[index].site.point;
                    m.points.push(Contact::new(
                        offsets[0].inverse_transform_point(vector(p.local[0])),
                        offsets[1].inverse_transform_point(vector(p.local[1])),
                        PackedFeatureId::UNKNOWN,
                        PackedFeatureId::UNKNOWN,
                        p.gap,
                    ));
                }
            }
            let old = &scratch.previous;
            if old.mask == self.mask {
                transfer_filtered(prev, out, prediction, |[a, i], [b, j]| {
                    patch::compatible(
                        &self.pair,
                        self.mask.as_ref(),
                        &old.keys[old.starts[a] + i],
                        &rows.keys[rows.starts[b] + j],
                    )
                });
            }
        });
        lost_slot
    }
}

fn eligible(gap: f64, dt: f64, normal_speed: impl FnOnce() -> f64) -> bool {
    gap <= RIGID_CONTACT_M || gap + dt * normal_speed() <= RIGID_CONTACT_M
}
