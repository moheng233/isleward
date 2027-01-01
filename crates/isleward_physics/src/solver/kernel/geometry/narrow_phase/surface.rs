use crate::{
    Pose,
    geometry::{
        boundary::{Merged, View, candidates},
        contact::{
            Decision, Exclusion, Housing, PairView, Patches, Response, RowKey, Site, Witness,
            contact_roundoff,
        },
        convex, patch,
    },
    precision::RIGID_CONTACT_M,
    solver::{
        kernel::{
            dynamics::{RigidBody, ccd::ccd_solver::SweepHit},
            geometry::{
                Collider, ColliderChanges, Contact, ContactManifold, SolverContact,
                contact_pair::{NEW_CONTACT_BIT, RigidPairContacts},
                manifold_reduction::{distinct_contacts, reduce_manifold_naive},
                persistence::{Publication, Seed, SolvedSite, centered_key, plain_key, transfer},
            },
            math::{MAX_MANIFOLD_POINTS, Pose as ShapePose, Vector},
            pipeline::PhysicsHooks,
        },
        simulation::{quat, vec3, vector},
    },
};
use arrayvec::ArrayVec;
use parry3d_f64::shape::PackedFeatureId;

#[cfg(test)]
mod raw_tests;

#[derive(Clone, Copy)]
pub(super) enum ContactRange {
    Projected(f64),
    Timed(f64),
    PredictedSupport,
}

impl ContactRange {
    fn eligible(
        self,
        gap: f64,
        roundoff: impl FnOnce() -> f64,
        normal_speed: impl FnOnce() -> f64,
    ) -> bool {
        match self {
            Self::Projected(dt) => {
                gap <= RIGID_CONTACT_M || gap + dt * normal_speed() <= RIGID_CONTACT_M
            }
            Self::Timed(retention) => gap <= retention || gap <= roundoff(),
            Self::PredictedSupport => true,
        }
    }
}

pub(super) fn select_native<'a>(
    selected: &'a mut [usize; MAX_MANIFOLD_POINTS],
    manifold: &ContactManifold,
    colliders: [&Collider; 2],
    bodies: [Option<&RigidBody>; 2],
    poses: [ShapePose; 2],
    range: ContactRange,
) -> &'a [usize] {
    let skin = colliders[0].contact_skin() + colliders[1].contact_skin();
    let mut count = 0;
    reduce_manifold_naive(manifold, selected, &mut count, |p| {
        range.eligible(
            p.dist - skin,
            || {
                let [Some(a), Some(b)] = colliders.map(|co| co.geometry.as_ref()) else {
                    return 0.;
                };
                let origins = bodies.map(|b| {
                    b.map(|b| vec3(b.position().translation))
                        .unwrap_or_default()
                });
                let leaves = [
                    a.view().leaf(Merged(manifold.subshape1 as usize)),
                    b.view().leaf(Merged(manifold.subshape2 as usize)),
                ];
                contact_roundoff(origins, leaves)
            },
            || {
                let v1 = bodies[0]
                    .map(|b| b.velocity_at_point(poses[0] * p.local_p1))
                    .unwrap_or_default();
                let v2 = bodies[1]
                    .map(|b| b.velocity_at_point(poses[1] * p.local_p2))
                    .unwrap_or_default();
                (v2 - v1).dot(poses[0].rotation * manifold.local_n1)
            },
        )
    });
    &selected[..count]
}

struct PlainRow {
    centered: [Vector; 2],
    gap: f64,
    seed: Seed,
}

#[derive(Default)]
pub(super) struct Scratch {
    raw: Vec<Witness>,
    verified: Vec<Witness>,
    indices: Vec<([Merged; 2], usize)>,
    patches: Patches,
    plain: ArrayVec<PlainRow, MAX_MANIFOLD_POINTS>,
    previous_raw: ArrayVec<[u64; 7], 8>,
    previous_normal: [u64; 3],
    normals: [Vector; 2],
    previous_mask: Option<Exclusion>,
    old: Vec<SolvedSite>,
    next: Vec<RowKey>,
    seeds: Vec<Seed>,
}

impl Scratch {
    fn bits(p: &Contact) -> [u64; 7] {
        let [a, b, c] = p.local_p1.to_array();
        let [x, y, z] = p.local_p2.to_array();
        [a, b, c, x, y, z, p.dist].map(f64::to_bits)
    }

    // 一个盒面最多有八个裁剪点，求解表已约简和重排，不能拿来校验原表。
    pub(super) fn capture_raw(&mut self, manifolds: &[ContactManifold]) {
        self.previous_raw.clear();
        if let [m] = manifolds
            && m.points.len() <= self.previous_raw.capacity()
        {
            self.previous_normal = m.local_n1.to_array().map(f64::to_bits);
            self.previous_raw.extend(m.points.iter().map(Self::bits));
        }
    }

    fn same_points(&self, m: &ContactManifold) -> bool {
        !self.previous_raw.is_empty()
            && self.previous_raw.len() == m.points.len()
            && self.previous_normal == m.local_n1.to_array().map(f64::to_bits)
            && self
                .previous_raw
                .iter()
                .copied()
                .eq(m.points.iter().map(Self::bits))
    }

    pub(super) fn continued_rows(&self, rigid: &RigidPairContacts, m: &ContactManifold) -> u8 {
        const { assert!(MAX_MANIFOLD_POINTS <= u8::BITS as usize) };
        let mut claimed = 0u8;
        let mut continued = 0u8;
        for (i, row) in m.data.solver_contacts.iter().enumerate() {
            if row.dist > 0. {
                continue;
            }
            let id = row.contact_indices()[0] as usize;
            let old = if let Some(rows) = &rigid.derived {
                let key = &rows.keys[id];
                self.old.iter().position(|prev| {
                    prev.seed.loaded
                        && prev.key.response == key.response
                        && prev.key.site.point.n_a == key.site.point.n_a
                        && prev.key.site.point.feature == key.site.point.feature
                        && prev.key.site.source == key.site.source
                        && prev.key.site.raw == key.site.raw
                        && prev.key.site.point.local == key.site.point.local
                })
            } else {
                let point = &m.points[id];
                self.plain.iter().position(|prev| {
                    prev.seed.loaded && prev.centered == [point.local_p1, point.local_p2]
                })
            };
            let Some(index) = old else { continue };
            let bit = 1 << index;
            if claimed & bit != 0 {
                return 0;
            }
            claimed |= bit;
            continued |= 1 << i;
        }
        continued
    }

    pub(super) fn predicts_support(
        &self,
        bodies: [Option<&RigidBody>; 2],
        colliders: [&Collider; 2],
        dt: f64,
        limit: f64,
    ) -> bool {
        let [Some(a), Some(b)] = bodies else {
            return false;
        };
        let [Some(left), Some(right)] = colliders.map(|c| c.geometry.as_ref()?.single_box()) else {
            return false;
        };
        let skin = colliders[0].contact_skin() + colliders[1].contact_skin();
        let origins = [a, b].map(|body| vec3(body.position().translation));
        let roundoff = contact_roundoff(origins, [left, right]);
        !self.raw.is_empty()
            && self.raw.iter().all(|w| {
                let gap = w.gap - skin;
                let x = *a.position() * vector(w.local[0]);
                let y = *b.position() * vector(w.local[1]);
                let v = b.velocity_at_point(y) - a.velocity_at_point(x);
                gap > roundoff
                    && gap <= limit
                    && dt * v.dot(a.position().rotation * vector(w.n_a)).abs() <= limit
            })
    }
}

pub(super) fn is_current(rigid: &RigidPairContacts, colliders: [&Collider; 2]) -> bool {
    let Some(previous) = rigid.publication.as_deref() else {
        return true;
    };
    let [Some(a), Some(b)] = colliders.map(|co| co.geometry.as_ref()) else {
        return false;
    };
    previous.current([a.view(), b.view()])
}

fn migrate<'a>(
    rigid: &RigidPairContacts,
    published: &Publication,
    colliders: [&'a Collider; 2],
    current: [View<'a>; 2],
    mask: Option<Exclusion>,
) -> Option<Vec<SolvedSite>> {
    let mut previous = current;
    let mut edits = [None; 2];
    for (i, co) in colliders.into_iter().enumerate() {
        if co.changes.contains(ColliderChanges::SHAPE) {
            return None;
        }
        if published.matches(i, current[i]) {
            continue;
        }
        previous[i] = co.previous_geometry.as_ref()?.view();
        if !published.matches(i, previous[i]) {
            return None;
        }
        let (View::Tree(old), View::Tree(new)) = (previous[i], current[i]) else {
            return None;
        };
        if let Some(mask) = mask
            && mask.parent == i
            && !matches!(mask.housing, Housing::Source(key) if old.raw_for(key).is_some() && new.raw_for(key).is_some())
        {
            return None;
        }
        edits[i] = Some((old.snapshot()?, new.snapshot()?));
    }
    let mut rows = Vec::new();
    rigid.capture(previous, &mut rows);
    rows.retain_mut(|row| {
        for (i, edit) in edits.iter().enumerate() {
            if let Some(&(before, after)) = edit.as_ref() {
                let Some(key) = row.rebind(i, before, after) else {
                    return false;
                };
                *row = key;
            }
        }
        true
    });
    Some(rows)
}

fn refresh_publication(
    rigid: &mut RigidPairContacts,
    colliders: [&Collider; 2],
    mask: Option<Exclusion>,
) -> bool {
    let [Some(a), Some(b)] = colliders.map(|co| co.geometry.as_ref()) else {
        return rigid.publication.take().is_some();
    };
    let sides = [a.view(), b.view()];
    let Some(previous) = rigid.publication.as_deref() else {
        rigid.publication = Publication::record(sides);
        return false;
    };
    if previous.current(sides) {
        return false;
    }
    let rows = migrate(rigid, previous, colliders, sides, mask).unwrap_or_default();
    rigid.stage(rows);
    rigid.publication = Publication::record(sides);
    #[cfg(test)]
    {
        rigid.revision_updates += 1;
    }
    true
}

pub(super) fn prepare(
    rigid: &mut RigidPairContacts,
    colliders: [&Collider; 2],
    scratch: &mut Scratch,
) -> bool {
    scratch.old.clear();
    scratch.plain.clear();
    scratch.previous_mask = rigid.derived.as_ref().and_then(|rows| rows.mask);
    rigid.invalidate_unbound();
    if refresh_publication(rigid, colliders, scratch.previous_mask) {
        return true;
    }
    if rigid.pending.is_some() || rigid.derived.is_some() {
        return false;
    }
    let [m] = rigid.solver_manifolds() else {
        return false;
    };
    if !m.data.graph_pos.is_some()
        || colliders
            .iter()
            .any(|c| c.geometry.is_none() || c.changes.contains(ColliderChanges::SHAPE))
    {
        return false;
    }
    // Parry 将原地重写原表；是否切表要到分派后才知道。
    scratch.normals = [m.local_n1, m.local_n2];
    for row in &m.data.solver_contacts {
        let p = &m.points[row.contact_indices()[0] as usize];
        scratch.plain.push(PlainRow {
            centered: [p.local_p1, p.local_p2],
            gap: p.dist,
            seed: Seed::from_solved(&p.data),
        });
    }
    false
}

pub(super) fn switch(rigid: &RigidPairContacts, colliders: [&Collider; 2], scratch: &mut Scratch) {
    if rigid.pending.is_some()
        || colliders
            .iter()
            .any(|c| c.changes.contains(ColliderChanges::SHAPE))
    {
        return;
    }
    let [Some(a), Some(b)] = colliders.map(|c| c.geometry.as_ref()) else {
        return;
    };
    let sides = [a.view(), b.view()];
    if let Some(previous) = &rigid.derived {
        if previous.mask.is_none() {
            rigid.capture(sides, &mut scratch.old);
        }
        return;
    }
    scratch
        .old
        .extend(scratch.plain.iter().map(|row| SolvedSite {
            key: centered_key(sides, row.centered, scratch.normals, row.gap),
            seed: row.seed,
        }));
}

fn reassign(
    pair: &PairView,
    mask: Option<&Exclusion>,
    old: &[SolvedSite],
    next: &[RowKey],
    seeds: &mut Vec<Seed>,
) {
    seeds.resize(next.len(), Seed::default());
    transfer(
        old.iter().map(|s| s.projected(pair.b_in_a)),
        next,
        |old, new| patch::compatible(pair, mask, old, new),
        seeds,
    );
}

pub(super) fn body_pose(body: &RigidBody) -> Pose {
    Pose {
        translation: vec3(body.position().translation),
        rotation: quat(body.position().rotation),
    }
}

pub(super) fn restore_plain(
    rigid: &mut RigidPairContacts,
    bodies: [Option<&RigidBody>; 2],
    colliders: [&Collider; 2],
    scratch: &mut Scratch,
) {
    if rigid.derived.is_some() || rigid.pending.is_none() && scratch.old.is_empty() {
        return;
    }
    let pending = rigid.pending.take();
    if scratch.previous_mask.is_some() {
        return;
    }
    let old = pending.as_deref().unwrap_or(&scratch.old);
    let [Some(a), Some(b)] = bodies else { return };
    let [Some(left), Some(right)] = colliders.map(|c| c.geometry.as_ref()) else {
        return;
    };
    debug_assert!(rigid.derived.is_none());
    let pair = PairView::new(
        [left.view(), right.view()],
        [a, b].map(body_pose),
        Response(0),
    );
    scratch.next.clear();
    for m in rigid.solver_manifolds() {
        scratch.next.extend(
            m.data
                .solver_contacts
                .iter()
                .map(|r| plain_key(pair.sides, m, r.contact_indices()[0] as usize)),
        );
    }
    reassign(&pair, None, old, &scratch.next, &mut scratch.seeds);
    let mut seeds = scratch.seeds.iter();
    for m in rigid.solver_manifolds_mut() {
        for r in &mut m.data.solver_contacts {
            let point = r.contact_indices()[0];
            let seed = *seeds.next().unwrap();
            m.points[point as usize].data.install(seed);
            r.contact_id[0] = point | if seed.loaded { 0 } else { NEW_CONTACT_BIT };
        }
    }
}

pub(super) struct Surface<'a> {
    pub(super) native: bool,
    refresh_raw: bool,
    pair: PairView<'a>,
    mask: Option<Exclusion>,
    bodies: [&'a RigidBody; 2],
    colliders: [&'a Collider; 2],
}

pub(super) fn matches_face(
    raw: &[Witness],
    mut hit: Witness,
    reversed: bool,
    b_in_a: Pose,
) -> bool {
    if reversed {
        hit.local.swap(0, 1);
        hit.n_a = -(b_in_a.rotation * hit.n_a);
    }
    let Some(origin) = raw.iter().find(|w| {
        w.gap <= RIGID_CONTACT_M
            && w.n_a.dot(hit.n_a) >= 1. - 128. * f64::EPSILON
            && (0..2).all(|i| w.local[i].distance(hit.local[i]) <= RIGID_CONTACT_M)
    }) else {
        return false;
    };
    let mut offsets = raw.iter().map(|w| w.local[0] - origin.local[0]);
    let Some(edge) = offsets.find(|v| v.length() > RIGID_CONTACT_M) else {
        return false;
    };
    let tolerance = RIGID_CONTACT_M * edge.length();
    offsets.any(|v| edge.cross(v).length() > tolerance)
}

impl<'a> Surface<'a> {
    pub(super) fn for_pair(
        bodies: [Option<&'a RigidBody>; 2],
        colliders: [&'a Collider; 2],
        hooks: &dyn PhysicsHooks,
        manifolds: &[ContactManifold],
        arrival: Option<&SweepHit>,
        retained: bool,
        check: super::contact_graph::revisions::Check<'_>,
        scratch: &mut Scratch,
    ) -> (Option<Self>, bool) {
        scratch.raw.clear();
        let [Some(a), Some(b)] = bodies else {
            return (None, false);
        };
        let bodies = [a, b];
        let [left, right] = colliders;
        let [Some(first), Some(second)] = colliders.map(|c| c.geometry.as_ref()) else {
            return (None, false);
        };
        let shapes = [first, second];
        let mask = if left.flags.filter_contacts || right.flags.filter_contacts {
            hooks.exclusion(bodies.map(|b| b.slot))
        } else {
            None
        };
        let poses = bodies.map(body_pose);
        let pair = PairView::new(shapes.map(|s| s.view()), poses, Response(0));
        let mut native = false;
        let mut refresh_raw = false;
        let mut driven_face = false;
        if mask.is_none()
            && let [Some(left), Some(right)] = shapes.map(|s| s.single_box())
            && let [m] = manifolds
        {
            let leaves = [left, right];
            Self::append_raw(&mut scratch.raw, leaves, m, 0..m.points.len());
            // 旧切向锚仍可被 Parry 复用，但整片正隙不能代表 CCD 刚确认的到达。
            refresh_raw = arrival.is_some() && {
                let skin = colliders[0].contact_skin() + colliders[1].contact_skin();
                let roundoff = contact_roundoff(poses.map(|p| p.translation), leaves);
                !scratch.raw.iter().any(|p| p.gap - skin <= roundoff)
            };
            let split_face = m.points.len() > MAX_MANIFOLD_POINTS && {
                let depth = m.points[0].dist;
                m.points
                    .iter()
                    .all(|p| (p.dist - depth).abs() <= RIGID_CONTACT_M)
                    && distinct_contacts(m, &mut [0; MAX_MANIFOLD_POINTS], |_| true).is_none()
            };
            // 抓持使已承压箱体绕先撞上的棱转动。只在双锚与法向均吻合时保留该面的其余支点。
            driven_face = retained
                && !refresh_raw
                && !split_face
                && arrival.is_some_and(|hit| {
                    bodies.iter().all(|b| b.is_dynamic())
                        && bodies.iter().any(|b| b.driven)
                        && matches_face(
                            &scratch.raw,
                            hit.site.point,
                            colliders[0].parent() == Some(hit.bodies[1]),
                            pair.b_in_a,
                        )
                });
            let use_raw = !refresh_raw
                && !split_face
                && (driven_face || {
                    let required = check
                        .previous
                        .filter(|_| scratch.same_points(m))
                        .unwrap_or_else(|| {
                            convex::requires_motion(leaves, pair.b_in_a, &scratch.raw)
                        });
                    check.record(required);
                    !required
                });
            if use_raw {
                if !shapes.iter().any(|s| s.needs_boundary()) {
                    return (None, driven_face);
                }
                scratch.next.clear();
                scratch
                    .next
                    .extend(scratch.raw.iter().filter_map(|&w| patch::box_row(&pair, w)));
                native = scratch.next.len() == m.points.len();
            }
        }
        let surface = Self {
            native,
            refresh_raw,
            pair,
            mask,
            bodies,
            colliders,
        };
        (Some(surface), native && driven_face)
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
        range: ContactRange,
        scratch: &mut Scratch,
    ) -> bool {
        if !self.native {
            self.patches(rigid.manifolds.as_slice(), margin, scratch);
        }
        let pending = rigid.pending.take();
        let old: &[SolvedSite] = if scratch.previous_mask != self.mask {
            &[]
        } else if let Some(rows) = pending.as_deref() {
            rows
        } else {
            if rigid.derived.is_some() {
                rigid.capture(self.pair.sides, &mut scratch.old);
            }
            &scratch.old
        };
        let rows = rigid.derived.get_or_insert_with(Default::default);
        rows.mask = self.mask;
        for m in rigid.manifolds.as_mut_slice() {
            if self.refresh_raw {
                m.mark_shapes_deformed();
            }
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
        let keep = |site: &Site| {
            let p = &site.point;
            range.eligible(
                p.gap - skin,
                || {
                    let origins = self.bodies.map(|b| vec3(b.position().translation));
                    let leaves = std::array::from_fn(|i| self.pair.sides[i].raw(site.raw[i]));
                    contact_roundoff(origins, leaves)
                },
                || {
                    let [x, y] = world(p);
                    let v = b.velocity_at_point(y) - a.velocity_at_point(x);
                    v.dot(a.position().rotation * vector(p.n_a))
                },
            )
        };
        if self.native {
            let poses = std::array::from_fn(|i| {
                let c = self.pair.sides[i].leaf(Merged(0));
                *self.bodies[i].position()
                    * ShapePose::from_translation(vector((c.min + c.max) * 0.5))
            });
            let mut indices = [0; MAX_MANIFOLD_POINTS];
            let selected = select_native(
                &mut indices,
                &rigid.manifolds.as_slice()[0],
                self.colliders,
                self.bodies.map(Some),
                poses,
                range,
            );
            rows.keys.extend(selected.iter().map(|&i| scratch.next[i]));
            if !rows.keys.is_empty() {
                rows.starts.push(0);
            }
        } else {
            patch::group(&self.pair, &scratch.patches, keep, |points| {
                assert!((1..=MAX_MANIFOLD_POINTS).contains(&points.len()));
                rows.starts.push(rows.keys.len());
                rows.keys.extend_from_slice(points);
            });
        }
        reassign(
            &self.pair,
            self.mask.as_ref(),
            old,
            &rows.keys,
            &mut scratch.seeds,
        );

        let offsets = self.colliders.map(|c| c.parent.unwrap().pos_wrt_parent);
        let mut lost_slot = false;
        rigid.solver_clusters.edit(|out| {
            // 图引用只含边号和流形序号。保留相同槽上的反向引用，缩短时再重建。
            lost_slot = out
                .iter()
                .skip(rows.starts.len())
                .any(|m| m.data.graph_pos.is_some());
            out.resize_with(rows.starts.len(), ContactManifold::new);
            for (i, m) in out.iter_mut().enumerate() {
                let start = rows.starts[i];
                let end = rows.starts.get(i + 1).copied().unwrap_or(rows.keys.len());
                let first = &rows.keys[start];
                m.points.clear();
                m.data.solver_contacts.clear();
                m.local_n1 = vector(first.normals[0]);
                m.local_n2 = vector(first.normals[1]);
                for index in start..end {
                    let p = &rows.keys[index].site.point;
                    let seed = scratch.seeds[index];
                    let mut point = Contact::new(
                        offsets[0].inverse_transform_point(vector(p.local[0])),
                        offsets[1].inverse_transform_point(vector(p.local[1])),
                        PackedFeatureId::UNKNOWN,
                        PackedFeatureId::UNKNOWN,
                        p.gap,
                    );
                    point.data = seed.contact_data();
                    let new_bit = if seed.loaded { 0 } else { NEW_CONTACT_BIT };
                    let [anchor1, anchor2] = world(p);
                    m.data.solver_contacts.push(SolverContact {
                        contact_id: [(index - start) as u64 | new_bit],
                        anchor1,
                        anchor2,
                        dist: p.gap - skin,
                        tangent_velocity: Default::default(),
                        padding: Default::default(),
                    });
                    m.points.push(point);
                }
            }
        });
        lost_slot
    }
}
