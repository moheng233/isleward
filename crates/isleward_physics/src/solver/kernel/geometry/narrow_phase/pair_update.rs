// Adapted by Isleward from Rapier b0f27467, src/geometry/narrow_phase/pair_update.rs (Apache-2.0, see LICENSE-RAPIER).
use super::{
    PAIR_HINT_COUNT_MASK, PAIR_HINT_DYN_BIT, clear_filtered_pair, pair_qualified_manifold_count,
    single_manifold_bucket_drift,
};

use super::surface::{self, ContactRange, Scratch, Surface, select_native};
use crate::solver::kernel::dynamics::{
    ImpulseJointSet, RigidBodyChanges, RigidBodyDominance, RigidBodyHandle, RigidBodySet,
    RigidBodyType,
};
use crate::solver::kernel::geometry::{
    BoundingVolume, ColliderChanges, ColliderSet, ContactData, ContactManifold,
    ContactManifoldData, ContactPair, SolverContact, SolverFlags, contact_pair::NEW_CONTACT_BIT,
};
use crate::solver::kernel::math::{MAX_MANIFOLD_POINTS, Real};
use crate::solver::kernel::pipeline::{PhysicsHooks, toi::ContactQuery};
use parry3d_f64::query::PersistentQueryDispatcher;
use parry3d_f64::utils::PoseOpt;

pub(super) type PairTransition = (
    u32,
    Option<crate::solver::kernel::dynamics::RigidBodyHandle>,
    Option<crate::solver::kernel::dynamics::RigidBodyHandle>,
    bool,
);

// Outcome tags returned by `process_pair` (statistics only).
pub(super) const OUTCOME_SKIPPED: u8 = 0;
pub(super) const OUTCOME_RECYCLED: u8 = 1;
pub(super) const OUTCOME_FULL: u8 = 2;
// A recycled pair whose solver hint was repaired from count-cleared back to
// selectable (a sleeping side woke): it re-enters the selection without a
// full update, so the solver contact graph must reconcile it too.
pub(super) const OUTCOME_RECYCLED_REQUALIFIED: u8 = 3;
// A full update whose solver-graph bucket membership provably didn't
// change: counted as a full update, but not reconciled.
pub(super) const OUTCOME_FULL_CLEAN: u8 = 4;
// Full update of a composite pair (persistent workspace: heightfield/trimesh/
// voxels/compound). Manifold ordinals are NOT stable across such updates (BVH-order
// rebuild, dropped subshapes lose `graph_pos`), so force a full solver-graph rebuild.
pub(super) const OUTCOME_FULL_COMPOSITE: u8 = 5;
// Pair cleared by a filter early-out while it still had manifolds in the solver
// graph: `ContactPair::clear` destroys the `graph_pos` back-references the
// incremental reconcile needs, so the graph must be rebuilt from scratch (rare).
pub(super) const OUTCOME_CLEARED_IN_GRAPH: u8 = 6;

pub(super) enum Retention {
    Step {
        distance: Real,
        pressed: std::collections::HashSet<RigidBodyHandle>,
    },
    Impact {
        direct: Real,
        support: Real,
        pressed: std::collections::HashSet<RigidBodyHandle>,
    },
}

impl Retention {
    pub(super) fn impact(
        direct: Real,
        contact_arc: Real,
        bodies: &RigidBodySet,
        hits: impl Iterator<Item = [RigidBodyHandle; 2]>,
    ) -> Self {
        // 只延续直接受压体已有的固定支撑，避免把抓持传到同岛的其他碰撞。
        let mut pressed = std::collections::HashSet::new();
        for [a, b] in hits {
            let load = match (bodies[a].driven, bodies[b].driven) {
                (true, false) => b,
                (false, true) => a,
                _ => continue,
            };
            if bodies[load].is_dynamic() {
                pressed.insert(load);
            }
        }
        Self::Impact {
            direct,
            support: direct.min(contact_arc),
            pressed,
        }
    }

    pub(super) fn distance(
        &self,
        bodies: &RigidBodySet,
        pair: [Option<RigidBodyHandle>; 2],
        restitution: Real,
        previous: &[ContactManifold],
    ) -> Real {
        match self {
            Self::Step { distance, pressed } => {
                // 固定支撑开缝后，预测行不能自行续期。抓持体仍直接压住的邻居除外。
                let fixed = pair
                    .into_iter()
                    .any(|h| h.is_none_or(|h| bodies[h].is_fixed()));
                if !fixed
                    || previous
                        .iter()
                        .any(|m| m.data.solver_contacts.iter().any(|row| row.dist <= 0.))
                    || pair.into_iter().flatten().any(|h| pressed.contains(&h))
                {
                    *distance
                } else {
                    0.
                }
            }
            Self::Impact { .. } if restitution != 0. => 0.,
            Self::Impact {
                direct,
                support,
                pressed,
            } => {
                if pair.into_iter().flatten().any(|h| bodies[h].driven) {
                    return *direct;
                }
                if !pressed.is_empty()
                    && pair.into_iter().flatten().any(|h| bodies[h].is_fixed())
                    && pair.into_iter().flatten().any(|h| pressed.contains(&h))
                {
                    return *support;
                }
                0.
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn process_pair(
    pair: &mut ContactPair,
    edge_id: u32,
    prediction_distance: Real,
    retention: &Retention,
    horizon: Option<Real>,
    support: Option<(Real, Real)>,
    timed: Option<ContactQuery<'_>>,
    contact_clustering: bool,
    // Contact-recycling drift threshold; `0.0` disables recycling.
    contact_recycle_distance: Real,
    bodies: &RigidBodySet,
    colliders: &ColliderSet,
    impulse_joints: &ImpulseJointSet,
    hooks: &dyn PhysicsHooks,
    query_dispatcher: &dyn PersistentQueryDispatcher<ContactManifoldData, ContactData>,
    awake_body_mask: &[bool],
    hint: &mut u16,
    check: super::contact_graph::revisions::Check<'_>,
    snd: &std::sync::mpsc::Sender<PairTransition>,
    scratch: &mut Scratch,
) -> u8 {
    let co1 = &colliders[pair.collider1];
    let co2 = &colliders[pair.collider2];

    let body_awake = |co: &crate::solver::kernel::geometry::Collider| {
        co.parent.as_ref().is_some_and(|p| {
            awake_body_mask
                .get(p.handle.into_raw_parts().0 as usize)
                .copied()
                .unwrap_or(false)
        })
    };
    if !co1.changes.needs_narrow_phase_update()
        && !co2.changes.needs_narrow_phase_update()
        && !body_awake(co1)
        && !body_awake(co2)
    {
        // Neither collider was changed by the user nor possibly moved by the
        // simulation (its parent body is asleep or fixed).
        pair.contacts.discard_pending();
        return OUTCOME_SKIPPED;
    }

    // Contact recycling: if the relative pose barely moved since the
    // last full update, skip contact determination entirely. Must run before the
    // `has_any_active_contact` walk below (whose result recycling cannot change).
    let arrival = if let Some(ContactQuery::Impact(_, due)) = timed {
        let mut key = [pair.collider1, pair.collider2].map(|h| h.into_raw_parts());
        key.sort_unstable();
        due.hits
            .binary_search_by_key(&key, |hit| hit.colliders.map(|h| h.into_raw_parts()))
            .ok()
            .map(|i| &due.hits[i])
    } else {
        None
    };
    if contact_recycle_distance > 0.0
        && arrival.is_none()
        && support.is_none()
        && surface::is_current(&pair.contacts, [co1, co2])
        && let Some(state) = pair.contacts.recycle_state.as_ref()
    {
        // Anything beyond a position change (shape, groups, type,
        // enabled flag, ...) requires a full update, as do pairs
        // relying on per-step user hooks.
        let recycle_safe = ColliderChanges::IN_MODIFIED_SET
            | ColliderChanges::POSITION
            | ColliderChanges::LOCAL_MASS_PROPERTIES;
        let hooks_involved = co1.flags.filter_contacts || co2.flags.filter_contacts;

        if ((co1.changes | co2.changes) & !recycle_safe).is_empty() && !hooks_involved {
            let pos12 = co1.pos.inv_mul(&co2.pos);
            // Conservative bound on how far any contact point moved in
            // the pair's local space since the last full update (chord
            // form, no `atan2`; see `relative_pose_drift`).
            let drift = crate::solver::kernel::geometry::contact_pair::relative_pose_drift(
                &state.pos12,
                &pos12,
                state.max_extent,
            );
            // The solver arms and normal are frozen in world space while
            // recycled, so each body's *absolute* rotation since the
            // freeze must stay small too (bound: cos Δθ > 0.98).
            let rot_cos = crate::solver::kernel::geometry::contact_pair::relative_rot_cos(
                &state.rot1,
                &co1.pos.rotation,
            )
            .min(
                crate::solver::kernel::geometry::contact_pair::relative_rot_cos(
                    &state.rot2,
                    &co2.pos.rotation,
                ),
            );

            if drift <= state.max_drift && rot_cos > 0.98 {
                // Recycling can't change the qualified-manifold count: only recompute
                // a count-cleared hint (pair slept, or state was deserialized).
                let mut requalified = false;
                if *hint & PAIR_HINT_COUNT_MASK == 0 {
                    let dyn_awake = |co: &crate::solver::kernel::geometry::Collider| {
                        co.parent.is_some_and(|p| {
                            let rb = &bodies[p.handle];
                            rb.body_type.is_dynamic() && !rb.activation.sleeping
                        })
                    };
                    let is_dyn = dyn_awake(co1) || dyn_awake(co2);
                    *hint =
                        pair_qualified_manifold_count(pair) | ((is_dyn as u16) * PAIR_HINT_DYN_BIT);
                    // The pair re-entered the selection: the solver graph
                    // must reconcile it even though this is a recycle.
                    requalified =
                        *hint & PAIR_HINT_DYN_BIT != 0 && *hint & PAIR_HINT_COUNT_MASK != 0;
                }

                return if requalified {
                    OUTCOME_RECYCLED_REQUALIFIED
                } else {
                    OUTCOME_RECYCLED
                };
            }
        }
    }

    let had_any_active_contact = pair.has_any_active_contact();
    let rb_handle1 = co1.parent.map(|p| p.handle);
    let rb_handle2 = co2.parent.map(|p| p.handle);
    let mut outcome = OUTCOME_SKIPPED;

    'emit_events: {
        if rb_handle1 == rb_handle2 && co1.parent.is_some() {
            // Same parents. Ignore collisions.
            if clear_filtered_pair(pair) {
                outcome = OUTCOME_CLEARED_IN_GRAPH;
            }
            break 'emit_events;
        }

        let rb1 = co1.parent.map(|co_parent1| &bodies[co_parent1.handle]);
        let rb2 = co2.parent.map(|co_parent2| &bodies[co_parent2.handle]);

        let rb_type1 = rb1.map(|rb| rb.body_type).unwrap_or(RigidBodyType::Fixed);
        let rb_type2 = rb2.map(|rb| rb.body_type).unwrap_or(RigidBodyType::Fixed);

        // Deal with contacts disabled between bodies attached by joints.
        if let (Some(co_parent1), Some(co_parent2)) = (&co1.parent, &co2.parent) {
            for (_, joint) in impulse_joints.joints_between(co_parent1.handle, co_parent2.handle) {
                if !joint.data.contacts_enabled {
                    if clear_filtered_pair(pair) {
                        outcome = OUTCOME_CLEARED_IN_GRAPH;
                    }
                    break 'emit_events;
                }
            }
        }

        // Filter based on the rigid-body types.
        if !co1.flags.active_collision_types.test(rb_type1, rb_type2)
            && !co2.flags.active_collision_types.test(rb_type1, rb_type2)
        {
            if clear_filtered_pair(pair) {
                outcome = OUTCOME_CLEARED_IN_GRAPH;
            }
            break 'emit_events;
        }

        let mut solver_flags = SolverFlags::default();
        let pos12 = co1.pos.inv_mul(&co2.pos);

        let contact_skin_sum = co1.contact_skin() + co2.contact_skin();
        let soft_ccd_prediction1 = rb1.map(|rb| rb.soft_ccd_prediction()).unwrap_or(0.0);
        let soft_ccd_prediction2 = rb2.map(|rb| rb.soft_ccd_prediction()).unwrap_or(0.0);
        let effective_prediction_distance = if let Some(dt) = horizon
            && (soft_ccd_prediction1 > 0.0 || soft_ccd_prediction2 > 0.0)
        {
            let aabb1 = co1.compute_collision_aabb(0.0);
            let aabb2 = co2.compute_collision_aabb(0.0);
            let inv_dt = crate::solver::kernel::utils::inv(dt);

            let linvel1 = rb1
                .map(|rb| rb.linvel().clamp_length_max(soft_ccd_prediction1 * inv_dt))
                .unwrap_or_default();
            let linvel2 = rb2
                .map(|rb| rb.linvel().clamp_length_max(soft_ccd_prediction2 * inv_dt))
                .unwrap_or_default();

            if !aabb1.intersects(&aabb2) && !aabb1.intersects_moving_aabb(&aabb2, linvel2 - linvel1)
            {
                if clear_filtered_pair(pair) {
                    outcome = OUTCOME_CLEARED_IN_GRAPH;
                }
                break 'emit_events;
            }

            prediction_distance.max(dt * (linvel1 - linvel2).length()) + contact_skin_sum
        } else {
            prediction_distance + contact_skin_sum
        };

        outcome = OUTCOME_FULL;
        let friction = (co1.material.friction + co2.material.friction) / 2.0;
        let restitution = (co1.material.restitution + co2.material.restitution) / 2.0;

        let rigid = &mut pair.contacts;
        if let Retention::Step { pressed, .. } = retention
            && [rb_handle1, rb_handle2]
                .into_iter()
                .flatten()
                .any(|h| bodies[h].driven || (!pressed.is_empty() && pressed.contains(&h)))
        {
            solver_flags.insert(SolverFlags::DRIVEN_CONTACT);
        }
        let retained = if had_any_active_contact {
            retention.distance(
                bodies,
                [rb_handle1, rb_handle2],
                restitution,
                rigid.solver_manifolds(),
            )
        } else {
            0.
        };
        let rebound = surface::prepare(rigid, [co1, co2], scratch);
        let prior_face = if matches!(timed, Some(ContactQuery::Initial))
            && support.is_some()
            && contact_recycle_distance == 0.
            && !contact_clustering
            && !rebound
            && rigid.pending.is_none()
            && restitution == 0.
            && let [raw] = rigid.manifolds.as_slice()
            && let [old] = rigid.solver_manifolds()
            && old.data.graph_pos.is_some()
            && old.data.friction == friction
            && old.data.restitution == restitution
            && old.data.solver_contacts.iter().any(|sc| sc.dist <= 0.)
            && !old
                .data
                .solver_flags
                .contains(SolverFlags::PREDICTED_SUPPORT)
            && let [Some(a), Some(b)] = [rb1, rb2]
            && [a, b].iter().all(|rb| {
                rb.body_type != RigidBodyType::KinematicPositionBased
                    && (rb.changes - RigidBodyChanges::IN_MODIFIED_SET).is_empty()
            })
            && ((co1.changes | co2.changes) - ColliderChanges::IN_MODIFIED_SET).is_empty()
            && [rb_handle1, rb_handle2]
                .into_iter()
                .flatten()
                .all(|h| impulse_joints.attached_enabled_joints(h).next().is_none())
        {
            Some([raw.local_n1, raw.local_n2])
        } else {
            None
        };

        let changed = rebound
            || co1.changes.contains(ColliderChanges::SHAPE)
            || co2.changes.contains(ColliderChanges::SHAPE);
        if changed {
            if rigid
                .manifolds
                .as_slice()
                .iter()
                .any(|m| m.data.graph_pos.is_some())
            {
                outcome = OUTCOME_FULL_COMPOSITE;
            }
            rigid.manifolds.clear();
            rigid.workspace = None;
            // 旧图槽仍需按原序解绑，换形前的冲量不再属于新流形。
            for manifold in rigid.solver_clusters.as_mut_slice() {
                manifold.data.solver_contacts.clear();
                for point in &mut manifold.points {
                    point.data = Default::default();
                }
            }
        }

        let margin = support.map_or(effective_prediction_distance, |(_, limit)| {
            effective_prediction_distance.max(limit + contact_skin_sum)
        });
        if check.previous.is_some() {
            scratch.capture_raw(rigid.manifolds.as_slice());
        }
        if let (Some(first), Some(second)) = (co1.shape.parry(), co2.shape.parry()) {
            rigid.manifolds.edit(|manifolds| {
                let _ = query_dispatcher.contact_manifolds(
                    &pos12,
                    first,
                    second,
                    margin,
                    manifolds,
                    &mut rigid.workspace,
                );
            });
        } else if !co1.flags.filter_contacts
            && !co2.flags.filter_contacts
            && let [Some(a), Some(b)] = [rb1, rb2]
            && let [Some(left), Some(right)] = [co1, co2].map(|c| c.geometry.as_ref()?.single_box())
        {
            use crate::solver::{kernel::math::Pose, simulation::vector};
            use parry3d_f64::shape::Cuboid;
            let [(pa, first), (pb, second)] = [(a, left), (b, right)].map(|(body, c)| {
                let center = vector((c.min + c.max) * 0.5);
                let half = vector((c.max - c.min) * 0.5);
                (
                    *body.position() * Pose::from_translation(center),
                    Cuboid::new(half),
                )
            });
            rigid.manifolds.edit(|manifolds| {
                let _ = query_dispatcher.contact_manifolds(
                    &pa.inv_mul(&pb),
                    &first,
                    &second,
                    margin,
                    manifolds,
                    &mut rigid.workspace,
                );
            });
        }

        let zero = RigidBodyDominance(0); // The value doesn't matter, it will be MAX because of the effective groups.
        let dominance1 = rb1.map(|rb| rb.dominance).unwrap_or(zero);
        let dominance2 = rb2.map(|rb| rb.dominance).unwrap_or(zero);

        let retained = if changed || rigid.pending.is_some() {
            0.
        } else {
            retained
        };
        let (surface, driven_face) = Surface::for_pair(
            [rb1, rb2],
            [co1, co2],
            hooks,
            rigid.manifolds.as_slice(),
            arrival,
            retained > 0.,
            check,
            scratch,
        );
        let derived = surface.is_some();
        let native = surface.as_ref().is_none_or(|s| s.native);
        let predicted = native
            && support.is_some_and(|(dt, limit)| {
                scratch.predicts_support([rb1, rb2], [co1, co2], dt, limit)
            });
        let range = if predicted {
            solver_flags.insert(SolverFlags::PREDICTED_SUPPORT);
            ContactRange::PredictedSupport
        } else if let Some(dt) = horizon {
            ContactRange::Projected(dt)
        } else if driven_face {
            ContactRange::Timed(prediction_distance.max(retained))
        } else {
            ContactRange::Timed(retained)
        };
        let switched = derived != rigid.derived.is_some();
        if switched {
            if !rebound {
                surface::switch(rigid, [co1, co2], scratch);
            }
            if rigid
                .solver_manifolds()
                .iter()
                .any(|m| m.data.graph_pos.is_some())
            {
                outcome = OUTCOME_FULL_COMPOSITE;
            }
            rigid.solver_clusters.clear();
            rigid.solver_clusters_prev.clear();
            rigid.derived = None;
            for m in rigid.manifolds.as_mut_slice() {
                for p in &mut m.points {
                    p.data = Default::default();
                }
            }
        }
        let use_clusters = contact_clustering && rigid.manifolds.as_slice().len() > 1;

        if let Some(surface) = surface {
            if surface.derive(rigid, effective_prediction_distance, range, scratch) {
                outcome = OUTCOME_FULL_COMPOSITE;
            }
        } else if use_clusters {
            // Rebuild the solver clusters, using the clusters solved at the
            // previous step as the warm-start source.
            core::mem::swap(&mut rigid.solver_clusters, &mut rigid.solver_clusters_prev);
            rigid.solver_clusters.edit(|clusters| {
                crate::solver::kernel::geometry::contact_clustering::cluster_manifolds_for_solver(
                    rigid.manifolds.as_slice(),
                    rigid.solver_clusters_prev.as_slice(),
                    clusters,
                    prediction_distance,
                );
            });

            // The plain manifolds won't be seen by the solver, but keep their
            // user-facing data coherent.
            for manifold in rigid.manifolds.as_mut_slice() {
                let world_pos1 = manifold.subshape_pos1().prepend_to(&co1.pos);
                manifold.data.solver_contacts.clear();
                manifold.data.rigid_body1 = rb_handle1;
                manifold.data.rigid_body2 = rb_handle2;
                manifold.data.solver_flags = solver_flags;
                manifold.data.friction = friction;
                manifold.data.restitution = restitution;
                manifold.data.relative_dominance =
                    dominance1.effective_group(&rb_type1) - dominance2.effective_group(&rb_type2);
                manifold.data.normal = world_pos1.rotation * manifold.local_n1;
            }
        } else if !rigid.solver_clusters.as_slice().is_empty() {
            // Clustering stopped applying to this pair: transfer the warm-start
            // data back into the plain manifolds once, then drop the clusters.
            crate::solver::kernel::geometry::contact_clustering::transfer_warmstart_data(
                rigid.solver_clusters.as_slice(),
                rigid.manifolds.as_mut_slice(),
                prediction_distance,
            );
            rigid.solver_clusters.clear();
            rigid.solver_clusters_prev.clear();
        }

        for manifold in rigid.solver_manifolds_mut() {
            let world_pos1 = manifold.subshape_pos1().prepend_to(&co1.pos);
            let world_pos2 = manifold.subshape_pos2().prepend_to(&co2.pos);
            manifold.data.rigid_body1 = rb_handle1;
            manifold.data.rigid_body2 = rb_handle2;
            manifold.data.solver_flags = solver_flags;
            manifold.data.continued_rows = 0;
            manifold.data.friction = friction;
            manifold.data.restitution = restitution;
            manifold.data.relative_dominance =
                dominance1.effective_group(&rb_type1) - dominance2.effective_group(&rb_type2);
            manifold.data.normal = world_pos1.rotation * manifold.local_n1;

            if !derived {
                manifold.data.solver_contacts.clear();
                let mut indices = [0; MAX_MANIFOLD_POINTS];
                let selected = select_native(
                    &mut indices,
                    manifold,
                    [co1, co2],
                    [rb1, rb2],
                    [world_pos1, world_pos2],
                    range,
                );
                for &id in selected {
                    let contact = &mut manifold.points[id];
                    let new_bit = if contact.data.refresh_history() {
                        0
                    } else {
                        NEW_CONTACT_BIT
                    };
                    manifold.data.solver_contacts.push(SolverContact {
                        contact_id: [id as u64 | new_bit],
                        anchor1: world_pos1 * contact.local_p1,
                        anchor2: world_pos2 * contact.local_p2,
                        dist: contact.dist - contact_skin_sum,
                        tangent_velocity: Default::default(),
                        padding: Default::default(),
                    });
                }

                for (id, point) in manifold.points.iter_mut().enumerate() {
                    if !selected.contains(&id) {
                        point.data = Default::default();
                    }
                }
            }

            if manifold.data.solver_contacts.len() > 1 {
                use crate::solver::kernel::utils::OrthonormalBasis;
                let basis = manifold.local_n1.orthonormal_basis();
                let key = |row: &SolverContact| {
                    let p = manifold.points[row.contact_indices()[0] as usize].local_p1;
                    (p.dot(basis[0]), p.dot(basis[1]))
                };
                manifold.data.solver_contacts.sort_unstable_by(|a, b| {
                    key(a).partial_cmp(&key(b)).expect("接触面投影必须有限")
                });
            }

            // Localize solver contacts: bake skins (and hook-written `dist`) into the anchors, then
            // express each in its body's CoM frame (world-attached/dominance-superior sides keep world
            // anchors, matching the solver's identity pose). Riding rigidly lets recycled steps skip updates.
            {
                let normal = manifold.data.normal;
                let rel_dom = manifold.data.relative_dominance;
                let com_pose = |rb: &&crate::solver::kernel::dynamics::RigidBody| {
                    rb.pos
                        .position
                        .prepend_translation(rb.mprops.local_mprops.local_com)
                };
                let com_pose1 = rb1.as_ref().filter(|_| rel_dom <= 0).map(com_pose);
                let com_pose2 = rb2.as_ref().filter(|_| rel_dom >= 0).map(com_pose);
                // 双点求解优先使用力矩互消的对角，避免中心承压产生横向漂移。
                let contacts = &mut manifold.data.solver_contacts;
                if contacts.len() == 4
                    && contacts.iter().all(|c| {
                        (c.dist - contacts[0].dist).abs() <= crate::precision::RIGID_CONTACT_M
                    })
                {
                    let balanced = |i: usize, j: usize| {
                        [com_pose1, com_pose2].into_iter().flatten().all(|pose| {
                            let sum = (contacts[i].anchor1 - pose.translation)
                                + (contacts[j].anchor1 - pose.translation);
                            sum.cross(normal).length_squared()
                                <= crate::precision::RIGID_CONTACT_M.powi(2)
                        })
                    };
                    if balanced(0, 3) && balanced(1, 2) {
                        contacts.swap(1, 3);
                    }
                }
                // Split-borrow: the frozen solver arms are written to the
                // manifold points while iterating the solver contacts.
                let manifold_points = &mut manifold.points;
                for sc in &mut manifold.data.solver_contacts {
                    let shift = (sc.anchor2 - sc.anchor1).dot(normal) - sc.dist;
                    let p1 = sc.anchor1 + normal * shift;

                    // Freeze the solver's lever arms (world-space, CoM-relative; plain
                    // world for a world-attached side) at this full update. They stay
                    // verbatim while recycled: anchor freezing (see `ContactData::solver_dp1`).
                    let point = (p1 + sc.anchor2) * 0.5;
                    let cid = (sc.contact_id[0]
                        & !crate::solver::kernel::geometry::contact_pair::NEW_CONTACT_BIT)
                        as usize;
                    let pt_data = &mut manifold_points[cid].data;
                    pt_data.solver_dp1 = match &com_pose1 {
                        Some(pose) => point - pose.translation,
                        None => point,
                    };
                    pt_data.solver_dp2 = match &com_pose2 {
                        Some(pose) => point - pose.translation,
                        None => point,
                    };

                    sc.anchor1 = match &com_pose1 {
                        Some(pose) => pose.inverse_transform_point(p1),
                        None => p1,
                    };

                    if let Some(pose) = &com_pose2 {
                        sc.anchor2 = pose.inverse_transform_point(sc.anchor2);
                    }
                }
            }
        }

        surface::restore_plain(rigid, [rb1, rb2], [co1, co2], scratch);
        if let Some(normals) = prior_face
            && !predicted
            && !switched
            && native
            && let [raw] = rigid.manifolds.as_slice()
            && normals == [raw.local_n1, raw.local_n2]
            && let [m] = rigid.solver_manifolds()
        {
            let rows = scratch.continued_rows(rigid, m);
            rigid.solver_manifolds_mut()[0].data.continued_rows = rows;
        }
        if matches!(range, ContactRange::Timed(d) if d > 0.) {
            for m in rigid.solver_manifolds_mut() {
                let mut separated = true;
                for (i, row) in m.data.solver_contacts.iter().enumerate() {
                    if row.dist > crate::precision::RIGID_CONTACT_M {
                        m.data.continued_rows |= 1 << i;
                    } else {
                        separated = false;
                    }
                }
                if separated {
                    m.data.solver_flags.insert(SolverFlags::PREDICTED_SUPPORT);
                }
            }
        }

        let previous = rigid.friction_anchor.take();
        #[cfg(feature = "avbd")]
        {
            rigid.friction_anchor = super::stiction::patch::update(
                rigid.solver_manifolds_mut(),
                [rb1, rb2],
                [*co1.pos, *co2.pos],
                pos12,
                previous,
                changed,
            );
        }
        #[cfg(not(feature = "avbd"))]
        if !predicted && let [m] = rigid.solver_manifolds_mut() {
            rigid.friction_anchor = super::stiction::update(
                m,
                [rb1, rb2],
                [*co1.pos, *co2.pos],
                pos12,
                previous,
                changed || switched,
            );
        }

        // Remember the relative configuration this full update ran at, so
        // subsequent steps can recycle the pair while it stays close to it.
        if predicted || rigid.friction_anchor.is_some() {
            rigid.recycle_state = None;
        } else if contact_recycle_distance > 0.0 {
            // Computing the local AABBs goes through a dyn Shape call per
            // collider per full update; the extents only change when a
            // shape does, so reuse the previous full update's value.
            let shapes_changed = (co1.changes | co2.changes)
                .contains(crate::solver::kernel::geometry::ColliderChanges::SHAPE);
            let max_extent = match &rigid.recycle_state {
                Some(state) if !shapes_changed => state.max_extent,
                _ => {
                    let origin_radius = |co: &crate::solver::kernel::geometry::Collider| {
                        let aabb = co.shape.compute_local_aabb();
                        aabb.mins.length().max(aabb.maxs.length())
                    };
                    origin_radius(co1).max(origin_radius(co2))
                }
            };
            // A pair without contacts has an (unknown) separation larger than
            // the prediction distance. Cap its recycle window by the
            // prediction distance so an incoming contact can't be missed.
            let max_drift = if rigid.has_any_active_contact() {
                contact_recycle_distance
            } else {
                contact_recycle_distance.min(prediction_distance)
            };
            rigid.remember_configuration(crate::solver::kernel::geometry::ContactRecycleState {
                pos12,
                rot1: co1.pos.rotation,
                rot2: co2.pos.rotation,
                max_extent,
                max_drift,
            });
        }
    }

    /*
     * Handle actions on contact start/stop: record the transition for the
     * deferred post-loop pass (see `PairTransition` — event emission, wake-ups,
     * coloring and island updates all mutate shared state, and deferring keeps
     * the result independent of the update schedule).
     */
    let has_any_active_contact = pair.has_any_active_contact();

    if !has_any_active_contact {
        pair.event_status.remove(
            crate::solver::kernel::geometry::PairEventStatus::INITIAL_FORCE_THRESHOLD_EVENT_EMITTED,
        );
    }
    if has_any_active_contact != had_any_active_contact {
        let transition = (edge_id, rb_handle1, rb_handle2, has_any_active_contact);

        let _ = snd.send(transition);
    }

    // Update the pair's solver-qualification hint from its final state
    // (this point is reached by every path that may have changed the
    // manifolds: full updates and the various pair-clearing branches).
    let mut membership_changed = true;
    {
        let dyn_awake = |co: &crate::solver::kernel::geometry::Collider| {
            co.parent.is_some_and(|p| {
                let rb = &bodies[p.handle];
                rb.body_type.is_dynamic() && !rb.activation.sleeping
            })
        };
        let is_dyn = dyn_awake(co1) || dyn_awake(co2);
        let new_hint = pair_qualified_manifold_count(pair) | ((is_dyn as u16) * PAIR_HINT_DYN_BIT);
        let old_hint = core::mem::replace(hint, new_hint);

        // Event-driven graph maintenance: reconcile only when bucket
        // membership changed — hint flip or (color, active-count) drift — so routine
        // updates cost nothing. Only exact for single-manifold pairs (stable ordinals).
        if outcome == OUTCOME_FULL && old_hint == new_hint {
            let selectable =
                new_hint & PAIR_HINT_DYN_BIT != 0 && new_hint & PAIR_HINT_COUNT_MASK != 0;
            membership_changed = match pair.solver_manifolds().len() {
                // No solver manifolds: nothing can be in the graph (a
                // manifold entering/leaving the graph flips the hint).
                0 => false,
                1 => single_manifold_bucket_drift(pair, selectable),
                // Multi-manifold/clustered lists are rebuilt by the
                // update (ordinals unstable): always reconcile while
                // selected.
                _ => selectable,
            };
        }
    }

    // Composite pairs have unstable manifold ordinals (see `OUTCOME_FULL_COMPOSITE`),
    // so signal a full rebuild. Must be checked before the `FULL_CLEAN` shortcut: a
    // surviving manifold can look "clean" while a dropped sibling leaked its graph slot.
    if outcome == OUTCOME_FULL
        && pair.contacts.workspace.is_some()
        && pair.contacts.derived.is_none()
    {
        return OUTCOME_FULL_COMPOSITE;
    }
    if outcome == OUTCOME_FULL && !membership_changed {
        return OUTCOME_FULL_CLEAN;
    }
    outcome
}
