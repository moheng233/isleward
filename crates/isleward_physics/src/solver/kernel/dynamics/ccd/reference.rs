// Adapted by Isleward from Rapier b0f27467, src/dynamics/ccd/sweeps.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::geometry::{
    boundary::candidates,
    contact::{Decision, Exclusion, PairView, Patches, Response, contact_roundoff},
    convex,
    distance::Convex,
    patch,
};
use crate::solver::kernel::dynamics::{RigidBody, RigidBodyHandle, RigidBodySet};
use crate::solver::kernel::geometry::{Collider, ColliderHandle, ColliderSet};
use crate::solver::kernel::math::{Pose, Real, Vector};
use crate::solver::kernel::pipeline::PhysicsHooks;
use crate::solver::simulation::{quat, vec3, vector};

use parry3d_f64::bounding_volume::Aabb;
use parry3d_f64::bounding_volume::BoundingVolume;
use parry3d_f64::partitioning::Bvh;

use parry3d_f64::query::sweep_toi::{
    Sweep, SweepCompositeFastShape, SweepToiStatus, ToiProxy, sweep_time_of_impact,
    sweep_time_of_impact_composite,
};
use parry3d_f64::query::{NonlinearRigidMotion, QueryDispatcher};
use parry3d_f64::shape::{Shape, TypedShape};

fn is_fixed_target(rb: Option<&RigidBody>) -> bool {
    rb.map(|b| b.is_fixed()).unwrap_or(true)
}

pub(super) fn is_bullet(rb: &RigidBody) -> bool {
    rb.is_dynamic() && rb.ccd.ccd_enabled
}

fn tier_allows(rb1: &RigidBody, rb2: Option<&RigidBody>) -> bool {
    if is_bullet(rb1) {
        !rb2.map(is_bullet).unwrap_or(false)
    } else {
        is_fixed_target(rb2)
    }
}

fn is_composite_shape(shape: &dyn Shape) -> bool {
    matches!(
        shape.as_typed_shape(),
        TypedShape::TriMesh(_)
            | TypedShape::Polyline(_)
            | TypedShape::HeightField(_)
            | TypedShape::Compound(_)
    )
}

pub(crate) fn shape_never_ccd_swept(shape: &dyn Shape) -> bool {
    matches!(
        shape.as_typed_shape(),
        TypedShape::TriMesh(_)
            | TypedShape::Polyline(_)
            | TypedShape::HeightField(_)
            | TypedShape::Voxels(_)
    )
}

fn target_collider_pose(co: &Collider, rb: Option<&RigidBody>) -> Pose {
    match (rb, co.parent.as_ref()) {
        (Some(rb), Some(parent)) => rb.pos.next_position * parent.pos_wrt_parent,
        _ => co.pos.0,
    }
}

fn intersect_swept_aabb<'a>(
    bvh: &'a Bvh,
    colliders: &'a ColliderSet,
    aabb: Aabb,
) -> impl Iterator<Item = (ColliderHandle, &'a Collider)> + 'a {
    bvh.leaves(move |node| node.aabb().intersects(&aabb))
        .filter_map(move |leaf| {
            // NOTE: do **not** recompute and check the latest collider AABB: checking only
            //       against the one in the BVH is what makes the query conservative (the
            //       leaves hold the swept AABBs).
            let (co, ch) = colliders.get_unknown_gen(leaf)?;
            Some((ch, co))
        })
}

#[derive(Copy, Clone)]
pub(super) enum CcdTargets<'a> {
    Fixed(&'a [(ColliderHandle, Aabb)]),
    FullBvh(&'a Bvh),
}

const FIXED_TARGETS_LIST_MAX: usize = 512;

pub(super) fn collect_fixed_targets(
    bodies: &RigidBodySet,
    colliders: &ColliderSet,
    prediction_distance: Real,
) -> Option<Vec<(ColliderHandle, Aabb)>> {
    let mut fixed = Vec::new();
    for (ch, co) in colliders.iter_enabled() {
        let rb = co.parent.and_then(|p| bodies.get(p.handle));
        if is_fixed_target(rb) {
            if fixed.len() == FIXED_TARGETS_LIST_MAX {
                return None;
            }
            let aabb = co.shape.compute_aabb(&co.pos).loosened(prediction_distance);
            fixed.push((ch, aabb));
        }
    }
    Some(fixed)
}

struct FastSubShape<'a> {
    proxy: ToiProxy<'a>,
    sweep: Sweep,
    local_centroid: Vector,
    min_extent: Real,
}

// Only ever a stack local, built once per fast collider per step: boxing the convex variant
// to even out the sizes would buy an allocation on that path and nothing else.
#[allow(clippy::large_enum_variant)]
enum FastShapeKind<'a> {
    Convex(FastSubShape<'a>),
    Compound(Vec<FastSubShape<'a>>),
    Tree,
    Nonlinear,
}

struct FastColliderInfo<'a> {
    collider: &'a Collider,
    body: &'a RigidBody,
    kind: FastShapeKind<'a>,
}

impl<'a> FastColliderInfo<'a> {
    fn new(
        collider: &'a Collider,
        body: &'a RigidBody,
        start: &Pose,
        end: &Pose,
        local_com: Vector,
    ) -> Option<Self> {
        let Some(shape) = collider.shape.parry() else {
            return Some(Self {
                collider,
                body,
                kind: FastShapeKind::Tree,
            });
        };
        if shape_never_ccd_swept(shape) {
            return None;
        }

        let kind = if let Some(proxy) = ToiProxy::from_shape(shape) {
            FastShapeKind::Convex(FastSubShape {
                proxy,
                sweep: Sweep::from_poses(start, end, local_com),
                local_centroid: shape.mass_properties(1.0).local_com,
                min_extent: shape.ccd_thickness(),
            })
        } else if let TypedShape::Compound(compound) = shape.as_typed_shape() {
            let children: Vec<_> = compound
                .shapes()
                .iter()
                .filter_map(|(child_pose, child_shape)| {
                    let proxy = ToiProxy::from_shape(child_shape.as_ref())?;
                    Some(FastSubShape {
                        proxy,
                        sweep: Sweep::from_poses(
                            &(*start * *child_pose),
                            &(*end * *child_pose),
                            child_pose.inverse_transform_point(local_com),
                        ),
                        local_centroid: child_shape.mass_properties(1.0).local_com,
                        min_extent: child_shape.ccd_thickness(),
                    })
                })
                .collect();
            if children.is_empty() {
                return None;
            }
            FastShapeKind::Compound(children)
        } else {
            FastShapeKind::Nonlinear
        };

        Some(Self {
            collider,
            body,
            kind,
        })
    }
}

// Stack-local per pair, like [`FastShapeKind`] — indirection would only add an allocation.
#[allow(clippy::large_enum_variant)]
enum TargetKind<'a> {
    Proxy(ToiProxy<'a>),
    Composite,
}

pub(super) struct PseudoHit {
    pub(super) ch1: ColliderHandle,
    pub(super) ch2: ColliderHandle,
    pub(super) fraction: Real,
}

pub(super) struct BodyContinuousResult {
    pub(super) handle: RigidBodyHandle,
    pub(super) fraction: Real,
    pub(super) pseudo_hits: Vec<PseudoHit>,
}

fn proxy<'a>(shape: &crate::Collider, points: &'a mut Vec<Vector>) -> ToiProxy<'a> {
    match Convex::new(shape) {
        Convex::Cuboid(corners) => ToiProxy::from_array(corners.map(vector), 0.),
        Convex::Hull(hull) => {
            points.clear();
            points.extend(hull.vertices.iter().copied().map(vector));
            ToiProxy::from_points(points, 0.)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cast_surface_pair(
    fast: &FastColliderInfo,
    target: &Collider,
    fixed: &RigidBody,
    mask: Option<Exclusion>,
    max_fraction: Real,
    dt: Real,
    linear_slop: Real,
    is_pseudo: bool,
) -> Option<Real> {
    let body = fast.body;
    let com = body.mprops.local_mprops.local_com;
    let motion = Sweep::from_poses(&body.pos.position, &body.pos.next_position, com);
    let stationary = Sweep::constant(&fixed.pos.next_position, Vector::ZERO);
    let sides = [fast.collider, target].map(|c| c.geometry.as_ref().expect("bound surface").view());
    let pair_at = |pose: Pose| {
        let poses = [pose, fixed.pos.next_position].map(|p| crate::Pose {
            translation: vec3(p.translation),
            rotation: quat(p.rotation),
        });
        PairView::new(sides, poses, Response(0))
    };
    let speed = body
        .ccd
        .max_point_velocity(&body.ccd_vels, body.mprops.max_extent());
    let margin = 1.25 * linear_slop;
    let mut best = None;
    let mut limit = max_fraction;
    let mut vertices = [Vec::new(), Vec::new()];
    let mut verified = Vec::new();
    let mut patches = Patches::default();
    candidates(&pair_at(body.pos.position), speed * dt + margin, |ids| {
        let leaves = [sides[0].leaf(ids[0]), sides[1].leaf(ids[1])];
        let [a, b] = &mut vertices;
        let hit = sweep_time_of_impact(
            &proxy(leaves[1], b),
            &stationary,
            &proxy(leaves[0], a),
            &motion,
            limit,
            linear_slop,
        );
        let fraction = hit.fraction;
        if hit.status == SweepToiStatus::Separated
            || fraction > limit
            || (!is_pseudo && (fraction <= 0. || fraction >= limit))
        {
            return;
        }
        let pose = motion.transform_at(fraction);
        let pair = pair_at(pose);
        let relative_velocity = |local| {
            let v = body
                .ccd_vels
                .velocity_at_point(pose * vector(local), pose * com);
            vec3(pose.rotation.inverse() * -v)
        };
        let reach = margin
            + contact_roundoff(
                [
                    vec3(pose.translation),
                    vec3(fixed.pos.next_position.translation),
                ],
                leaves,
            );
        if convex::verify_motion(
            leaves,
            pair.b_in_a,
            reach,
            &[],
            &mut verified,
            relative_velocity,
        ) == Decision::Separate
        {
            return;
        }
        patches.vertices.clear();
        patches.pieces.clear();
        patch::exposed_motion(
            &pair,
            ids,
            &verified,
            mask.as_ref(),
            &mut patches,
            relative_velocity,
        );
        if patches.vertices.iter().any(|site| {
            let w = site.point;
            w.gap <= reach && (is_pseudo || relative_velocity(w.local[0]).dot(w.n_a) < 0.)
        }) {
            best = Some(fraction);
            limit = fraction;
        }
    });
    best
}

#[allow(clippy::too_many_arguments)]
fn cast_collider_pair(
    dispatcher: &dyn QueryDispatcher,
    hooks: &dyn PhysicsHooks,
    fast: &FastColliderInfo,
    co2: &Collider,
    rb2: Option<&RigidBody>,
    max_fraction: Real,
    dt: Real,
    linear_slop: Real,
    is_pseudo: bool,
) -> Option<Real> {
    let mask = if fast.collider.flags.filter_contacts || co2.flags.filter_contacts {
        rb2.and_then(|target| hooks.exclusion([fast.body.slot, target.slot]))
    } else {
        None
    };
    if matches!(fast.kind, FastShapeKind::Tree) || co2.shape.parry().is_none() || mask.is_some() {
        return cast_surface_pair(
            fast,
            co2,
            rb2.expect("bound body"),
            mask,
            max_fraction,
            dt,
            linear_slop,
            is_pseudo,
        );
    }
    let target_pose = target_collider_pose(co2, rb2);

    let sub_shapes: &[FastSubShape] = match &fast.kind {
        FastShapeKind::Convex(sub) => core::slice::from_ref(sub),
        FastShapeKind::Compound(children) => children,
        FastShapeKind::Tree => unreachable!(),
        FastShapeKind::Nonlinear => {
            return fallback_nonlinear_fraction(
                dispatcher,
                fast,
                co2,
                &target_pose,
                max_fraction,
                dt,
                is_pseudo,
            );
        }
    };

    let shape2 = co2.shape.parry()?;
    let target = match ToiProxy::from_shape(shape2) {
        Some(proxy) => TargetKind::Proxy(proxy),
        None if is_composite_shape(shape2) => TargetKind::Composite,
        // Targets with neither a point-cloud proxy nor a supported composite sweep
        // (cylinders, cones, voxels, custom shapes): one whole-collider nonlinear cast.
        None => {
            return fallback_nonlinear_fraction(
                dispatcher,
                fast,
                co2,
                &target_pose,
                max_fraction,
                dt,
                is_pseudo,
            );
        }
    };

    // Each accepted piece fraction tightens `max_fraction`, so the returned value is the
    // earliest impact across all the pieces (both the solid and pseudo accept conditions
    // only pass at or below the current bound).
    let mut best = None;
    let mut max_fraction = max_fraction;
    for sub in sub_shapes {
        if let Some(fraction) = cast_sub_shape(
            sub,
            &target,
            shape2,
            &target_pose,
            max_fraction,
            linear_slop,
            is_pseudo,
        ) {
            best = Some(fraction);
            max_fraction = fraction;
        }
    }
    best
}

fn cast_sub_shape(
    sub: &FastSubShape,
    target: &TargetKind,
    shape2: &dyn Shape,
    target_pose: &Pose,
    max_fraction: Real,
    linear_slop: Real,
    is_pseudo: bool,
) -> Option<Real> {
    let output = match target {
        TargetKind::Proxy(target_proxy) => {
            let target_sweep = Sweep::constant(target_pose, Vector::ZERO);
            sweep_time_of_impact(
                target_proxy,
                &target_sweep,
                &sub.proxy,
                &sub.sweep,
                max_fraction,
                linear_slop,
            )
        }
        TargetKind::Composite => {
            // Heightfields are treated as one-sided in 3D; oriented polylines and
            // oriented meshes enable the one-sided early-outs from their own flags inside
            // the composite dispatch.

            let one_sided = matches!(shape2.as_typed_shape(), TypedShape::HeightField(_));

            let fast_desc = SweepCompositeFastShape {
                proxy: &sub.proxy,
                sweep: &sub.sweep,
                local_centroid: sub.local_centroid,
                min_extent: sub.min_extent,
            };
            sweep_time_of_impact_composite(
                shape2,
                target_pose,
                fast_desc,
                one_sided,
                is_pseudo,
                max_fraction,
                linear_slop,
            )?
        }
    };

    if is_pseudo {
        // Any genuine impact counts (initial overlaps are filtered later by the endpoint
        // intersection re-check); `Separated` does not.
        return match output.status {
            SweepToiStatus::Hit | SweepToiStatus::Failed | SweepToiStatus::Overlapped
                if output.fraction <= max_fraction =>
            {
                Some(output.fraction)
            }
            _ => None,
        };
    }

    if 0.0 < output.fraction && output.fraction < max_fraction {
        return Some(output.fraction);
    }

    None
}

fn fallback_nonlinear_fraction(
    dispatcher: &dyn QueryDispatcher,
    fast: &FastColliderInfo,
    co2: &Collider,
    target_pose: &Pose,
    max_fraction: Real,
    dt: Real,
    is_pseudo: bool,
) -> Option<Real> {
    if dt == 0.0 {
        return None;
    }

    let rb1 = fast.body;
    let parent1 = fast.collider.parent.as_ref()?;
    let motion1 = NonlinearRigidMotion::new(
        rb1.pos.position,
        rb1.mprops.local_mprops.local_com,
        rb1.ccd_vels.linvel,
        rb1.ccd_vels.angvel,
    )
    .prepend(parent1.pos_wrt_parent);
    let motion2 = NonlinearRigidMotion::constant_position(*target_pose);

    let hit = dispatcher
        .cast_shapes_nonlinear(
            &motion1,
            fast.collider.shape.parry()?,
            &motion2,
            co2.shape.parry()?,
            0.0,
            dt,
            is_pseudo, // Sensors stop at the first penetration.
        )
        .ok()??;

    let fraction = hit.time_of_impact / dt;
    if is_pseudo {
        (fraction <= max_fraction).then_some(fraction)
    } else {
        (0.0 < fraction && fraction < max_fraction).then_some(fraction)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sweep_fast_body(
    handle: RigidBodyHandle,
    bodies: &RigidBodySet,
    colliders: &ColliderSet,
    targets: CcdTargets,
    dispatcher: &dyn QueryDispatcher,
    hooks: &dyn PhysicsHooks,
    dt: Real,
    linear_slop: Real,
) -> BodyContinuousResult {
    let rb1 = &bodies[handle];
    let mut fraction: Real = 1.0;
    let mut pseudo_hits = Vec::new();

    for ch1 in &rb1.colliders.0 {
        let co1 = &colliders[*ch1];
        let Some(parent1) = co1.parent.as_ref() else {
            continue;
        };

        let start = rb1.pos.position * parent1.pos_wrt_parent;
        let end = rb1.pos.next_position * parent1.pos_wrt_parent;
        let local_com = parent1
            .pos_wrt_parent
            .inverse_transform_point(rb1.mprops.local_mprops.local_com);
        let Some(fast) = FastColliderInfo::new(co1, rb1, &start, &end, local_com) else {
            // Never-swept shape (mesh, heightfield, polyline, voxels): no CCD.
            continue;
        };

        // Swept box: union of the collider's AABBs at the start and end poses.
        let start_aabb = co1.shape.compute_aabb(&start);
        let end_aabb = co1.shape.compute_aabb(&end);
        let swept_aabb = start_aabb.merged(&end_aabb);

        let mut handle_candidate = |ch2: ColliderHandle, co2: &Collider| {
            if ch2 == *ch1 {
                return;
            }
            let bh2 = co2.parent.map(|p| p.handle);
            if bh2 == Some(handle) {
                return; // Skip same body.
            }
            let rb2 = bh2.and_then(|h| bodies.get(h));
            if !tier_allows(rb1, rb2) {
                return;
            }
            let is_pseudo = co1.is_sensor() || co2.is_sensor();
            if let Some(hit_fraction) = cast_collider_pair(
                dispatcher,
                hooks,
                &fast,
                co2,
                rb2,
                fraction,
                dt,
                linear_slop,
                is_pseudo,
            ) {
                if is_pseudo {
                    pseudo_hits.push(PseudoHit {
                        ch1: *ch1,
                        ch2,
                        fraction: hit_fraction,
                    });
                } else {
                    fraction = hit_fraction;
                }
            }
        };

        match targets {
            CcdTargets::Fixed(fixed) => {
                for (ch2, aabb2) in fixed {
                    if aabb2.intersects(&swept_aabb) {
                        handle_candidate(*ch2, &colliders[*ch2]);
                    }
                }
            }
            CcdTargets::FullBvh(bvh) => {
                for (ch2, co2) in intersect_swept_aabb(bvh, colliders, swept_aabb) {
                    handle_candidate(ch2, co2);
                }
            }
        }
    }

    BodyContinuousResult {
        handle,
        fraction,
        pseudo_hits,
    }
}

pub(super) fn map_bodies_parallel<T: Send>(
    handles: &[RigidBodyHandle],

    f: impl Fn(RigidBodyHandle) -> T + Sync + Send,
) -> Vec<T> {
    // Below a few dozen bodies the rayon fan-out (pool wake + join) costs more
    // than the sweeps themselves.
    if handles.len() >= 64 {
        use rayon::prelude::*;
        return handles.par_iter().copied().map(f).collect();
    }
    handles.iter().copied().map(f).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Collider as Leaf,
        geometry::contact::BoundGeometry,
        solver::{kernel::RigidBodyBuilder, simulation::collider},
    };
    use glam::DVec3;
    use std::sync::Arc;

    fn bound(leaves: impl Into<Arc<[Leaf]>>) -> Collider {
        let geometry = BoundGeometry::new(&leaves.into());
        let mut shape = collider(&geometry).unwrap().unwrap().build();
        shape.geometry = Some(geometry);
        shape
    }

    #[test]
    fn swept_leaves_pass_through_an_open_slot_and_hit_the_exposed_face() {
        let panel = |lo, hi| Leaf::cuboid(DVec3::new(lo, -1., -0.125), DVec3::new(hi, 1., 0.));
        let wall = bound([panel(-1., -0.25), panel(0.25, 1.)]);
        let fixed = RigidBodyBuilder::fixed().build();
        let half = DVec3::splat(0.125);
        let block = bound([Leaf::cuboid(-half, half)]);
        let split = bound([
            Leaf::cuboid(-half, half.with_x(0.)),
            Leaf::cuboid((-half).with_x(0.), half),
        ]);
        let dt = 1. / 60.;
        let slop = 0.0005;
        let cast = |shape: &Collider, x| {
            let mut body = RigidBodyBuilder::dynamic()
                .translation(Vector::new(x, 0., 1.))
                .build();
            body.pos.next_position.translation.z = -1.;
            body.ccd_vels.linvel = Vector::Z * (-2. / dt);
            let fast = FastColliderInfo::new(
                shape,
                &body,
                body.position(),
                &body.pos.next_position,
                Vector::ZERO,
            )
            .unwrap();
            cast_collider_pair(
                &parry3d_f64::query::DefaultQueryDispatcher,
                &(),
                &fast,
                &wall,
                Some(&fixed),
                1.,
                dt,
                slop,
                false,
            )
        };
        for shape in [&block, &split] {
            assert_eq!(cast(shape, 0.), None);
            for x in [-0.5, 0.5] {
                let fraction = cast(shape, x).unwrap();
                let gap = 1. - 2. * fraction - half.z;
                assert!((0. ..=1.25 * slop).contains(&gap), "{fraction} {gap}");
            }
        }
    }
}
