use super::*;
use crate::precision::RIGID_CONTACT_M;
use crate::solver::kernel::{MassProperties, RigidBody, RigidBodyHandle};
use crate::{
    Body, Collider, Mass,
    broad_phase::BroadPhase,
    solver::{
        simulation::{quat, vec3},
        small_steps::{SmallStepConfig, SmallSteps},
    },
};
use glam::{DMat3, DQuat, DVec3};
use simba::simd::SimdValue;
use std::collections::BTreeMap;

const COUNT: usize = 257;
const H: f64 = 1. / 240.;
const G: f64 = 9.81;
const FOOT: f64 = 0.4;
const HALF: f64 = 0.24;
const EPS: f64 = 1e-12;
const ARM: f64 = 0.5;
const LOAD: f64 = 1.;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Feet {
    Sliding,
    Decoupled,
}

fn corners(side: usize) -> [Vector; 4] {
    let x = [-FOOT, FOOT][side];
    std::array::from_fn(|i| Vector::new(x + [-HALF, HALF][i / 2], [-0.5, 0.5][i % 2], -0.5))
}

fn fixture(reverse: bool, sink: f64, feet: Feet) -> (State, Vec<RigidBodyHandle>) {
    let mut world = State {
        gravity: -G * Vector::Z,
        ..State::default()
    };
    let p = &mut world.integration_parameters;
    p.dt = H;
    p.num_solver_iterations = 1;
    p.contact_recycling = false;
    p.contact_clustering = false;
    let mut handles = Vec::new();
    for index in 0..=COUNT {
        let slot = if reverse { COUNT - index } else { index };
        let Some(i) = slot.checked_sub(1) else {
            let mut floor = ColliderBuilder::cuboid(COUNT as f64 + 2., 1., 0.5);
            if feet == Feet::Decoupled {
                floor = floor.friction(0.);
            }
            world.insert(RigidBodyBuilder::fixed(), floor);
            continue;
        };
        let x = (2 * i + 1) as f64 - COUNT as f64;
        if i == 0 && feet == Feet::Decoupled {
            let pads = [-ARM, ARM].map(|a| {
                (
                    Pose::from_translation(Vector::new(a, 0., -0.25)),
                    SharedShape::ball(0.25),
                )
            });
            let shape = ColliderBuilder::new(SharedShape::compound(pads.into()))
                .density(0.)
                .friction(0.);
            let body = RigidBodyBuilder::dynamic().translation(Vector::new(x, 0., 1.));
            let (handle, _) = world.insert(body, shape);
            // K₁₂ = 1/m − a²/Iyy = 0，任一足的法向冲量不改变另一个足的法向速度。
            let inertia = Vector::splat(LOAD * ARM * ARM);
            world.bodies[handle].set_additional_mass_properties(
                MassProperties::new(Vector::ZERO, LOAD, inertia),
                true,
            );
            world.bodies[handle].recompute_mass_properties_from_colliders(&world.colliders);
            handles.push(handle);
            continue;
        }
        let shape = if i == 0 {
            let feet = [-FOOT, FOOT].map(|x| {
                (
                    Pose::from_translation(x * Vector::X),
                    SharedShape::cuboid(HALF, 0.5, 0.5),
                )
            });
            ColliderBuilder::new(SharedShape::compound(feet.into()))
        } else if i % 2 == 0 {
            ColliderBuilder::cuboid(0.5, 0.5, 0.5)
        } else {
            ColliderBuilder::ball(0.5)
        };
        let body = RigidBodyBuilder::dynamic()
            .translation(Vector::new(x, 0., 1. - sink))
            .linvel(Vector::X * 0.07);
        handles.push(world.insert(body, shape).0);
    }
    if reverse {
        handles.reverse();
    }
    (world, handles)
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Motion {
    pose: Pose,
    linear: Vector,
    angular: Vector,
}

impl From<&RigidBody> for Motion {
    fn from(b: &RigidBody) -> Self {
        Self {
            pose: *b.position(),
            linear: b.linvel(),
            angular: b.angvel(),
        }
    }
}

impl Motion {
    fn gap(self, local: Vector) -> f64 {
        (self.pose * local).z - 0.5
    }

    fn speed(self, local: Vector) -> f64 {
        self.linear.z + self.angular.cross(self.pose.rotation * local).z
    }
}

// 裸核单次归一化 (1, ωt/2) 的角点高度，t 是整片比例。
fn gap_on_arc(start: Motion, local: Vector, dz: f64, half_turn: Vector, t: f64) -> f64 {
    let arm = start.pose.rotation * local;
    let v = t * half_turn;
    start.gap(local) + t * dz + 2. * v.cross(arm + v.cross(arm)).z / (1. + v.length_squared())
}

fn inspect_drift(start: Motion, end: Motion, free: Motion) -> [f64; 4] {
    let rotation = end.pose.rotation * start.pose.rotation.conjugate();
    assert!(rotation.w.abs() > 0.99);
    let turn = Vector::new(rotation.x, rotation.y, rotation.z) / rotation.w;
    let dz = end.pose.translation.z - start.pose.translation.z;
    corners(0).map(|local| {
        let gap = start.gap(local);
        let before = gap + H * start.speed(local);
        let ballistic = gap_on_arc(start, local, free.linear.z * H, free.angular * (H * 0.5), 1.);
        let height = |t| gap_on_arc(start, local, dz, turn, t);
        let last = height(1.);
        assert!((last - end.gap(local)).abs() < EPS);
        // θ(u)=2 atan(u|turn|)，|z''|≤r (max θ'² + max |θ''|)。
        let curvature = 4. * local.length() * turn.length_squared() * (1. + turn.length());
        assert!(last - gap + curvature + EPS < 0., "非单调漂移 {local:?} {gap} {last}");
        assert!(curvature < RIGID_CONTACT_M && last > RIGID_CONTACT_M + EPS);
        assert!(gap > RIGID_CONTACT_M && start.speed(local) < 0. && before > RIGID_CONTACT_M);
        assert!(ballistic < -RIGID_CONTACT_M);
        eprintln!("raw local={local:?} gap={gap:e} vn={:e} pre_end={before:e} free_end={ballistic:e} drift_end={last:e} curvature={curvature:e}", start.speed(local));
        last
    })
}

fn bare(workers: usize) -> [Motion; 3] {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .unwrap();
    let (mut world, handles) = fixture(false, 0., Feet::Sliding);
    let body = handles[0];
    let mut pipeline = PhysicsPipeline::new();
    let mut history = Vec::new();
    for (convergence, audit) in [(false, false), (false, true), (true, false)] {
        let start = Motion::from(&world.bodies[body]);
        pipeline.set_diagnostics(convergence, audit);
        assert!(!pool.install(|| pipeline.step(&mut world, &())));
        assert_eq!(pipeline.staged_solver.diagnostics.workers(), workers);
        let end = Motion::from(&world.bodies[body]);
        assert_eq!(world.bodies[body].local_center_of_mass(), Vector::ZERO);
        history.push(end);
        let (edge, pair) = world
            .narrow_phase
            .contact_pairs()
            .enumerate()
            .find(|(_, pair)| {
                [pair.collider1, pair.collider2]
                    .into_iter()
                    .any(|co| world.colliders[co].parent() == Some(body))
            })
            .unwrap();
        assert_eq!(pair.solver_manifolds().len(), 2);
        let mut seen = [false; 2];
        for (ordinal, m) in pair.solver_manifolds().iter().enumerate() {
            assert_eq!(m.data.rigid_body2, Some(body));
            let side = m.subshape2 as usize;
            assert!(!std::mem::replace(&mut seen[side], true));
            let mut ends = [false; 4];
            let mut expected = Vec::new();
            for (id, p) in m.points.iter().enumerate() {
                let local = m.subshape_pos2().unwrap() * p.local_p2;
                let k = corners(side)
                    .iter()
                    .position(|v| v.distance(local) < EPS)
                    .unwrap();
                assert!(!std::mem::replace(&mut ends[k], true));
                let gap = start.gap(local);
                assert!((gap - p.dist).abs() < EPS);
                if gap.min(gap + start.speed(local) * H) <= RIGID_CONTACT_M {
                    expected.push(id as u64);
                } else {
                    assert_eq!(p.data.impulse, 0.);
                    assert_eq!(p.data.warmstart_impulse, 0.);
                    assert_eq!(p.data.warmstart_tangent_world, Vector::ZERO);
                }
            }
            assert_eq!(ends, [true; 4]);
            let mut actual: Vec<_> = m
                .data
                .solver_contacts
                .iter()
                .map(|c| c.contact_indices()[0])
                .collect();
            actual.sort_unstable();
            assert_eq!(actual, expected);
            assert_eq!(m.data.graph_pos.is_some(), !actual.is_empty());
            let seeds: Vec<_> = pipeline
                .seeds()
                .filter(|s| (s.0, s.1) == (edge, ordinal))
                .collect();
            assert_eq!(seeds.len(), if audit { actual.len() } else { 0 });
            let j: f64 = m.points.iter().map(|p| p.data.impulse).sum();
            eprintln!(
                "raw workers={workers} step={} side={side} rows={actual:?} seeds={seeds:?} J={j:e}",
                history.len()
            );
            if audit {
                if side == 0 {
                    assert!(actual.is_empty());
                } else {
                    assert!(j > 0.);
                }
            }
        }
        if audit {
            let (_, dv, linear, angular) = pipeline
                .free_motion()
                .map(Result::unwrap)
                .find(|s| s.0 == body)
                .unwrap();
            assert!((dv + G * H * Vector::Z).length() < EPS);
            assert!((linear - start.linear - dv).length() < EPS);
            let last = inspect_drift(
                start,
                end,
                Motion {
                    linear,
                    angular,
                    ..start
                },
            );
            eprintln!("raw last={last:?} start={start:?} end={end:?}");
        }
    }
    history.try_into().unwrap()
}

#[test]
fn raw_foot_tracks_each_corner_through_the_solved_drift() {
    assert_eq!(bare(1), bare(3));
}

type Slot = (usize, usize, u8);
type Site = (usize, usize, usize);

fn batches(pipeline: &PhysicsPipeline) -> BTreeMap<Slot, Vector> {
    let mut rows = BTreeMap::new();
    let (mut padding, mut inactive) = (0, 0);
    for batch in &pipeline
        .staged_solver
        .contact_constraints
        .simd_velocity_coulomb_constraints
    {
        for (lane, id) in batch.manifold_id.iter().enumerate() {
            if id.is_padding() {
                padding += 1;
                assert_eq!(
                    (batch.solver_vel1[lane], batch.solver_vel2[lane]),
                    (u32::MAX, u32::MAX)
                );
                continue;
            }
            for i in 0..batch.num_contacts as usize {
                let point = batch.manifold_contact_id[i][lane];
                let normal = batch.normal_part[i].total_impulse().extract(lane);
                let tangent = batch.tangent_part[i].total_impulse();
                let impulse = Vector::new(tangent.x.extract(lane), tangent.y.extract(lane), normal);
                if point == u8::MAX {
                    inactive += 1;
                    assert_eq!(impulse, Vector::ZERO);
                    continue;
                }
                let key = (id.edge as usize, id.manifold as usize, point);
                assert!(rows.insert(key, impulse).is_none());
            }
        }
    }
    assert!(padding > 0 && inactive > 0);
    eprintln!(
        "simd rows={} padding={padding} inactive={inactive}",
        rows.len()
    );
    rows
}

fn check_rows(
    world: &State,
    pipeline: &PhysicsPipeline,
    handles: &[RigidBodyHandle],
    starts: &[Motion],
    prior: &BTreeMap<Site, Vector>,
    setup: Feet,
) -> BTreeMap<Site, Vector> {
    let mut slots = batches(pipeline);
    let mut seeds = BTreeMap::new();
    for (e, o, p, n, f) in pipeline.seeds() {
        assert!(seeds.insert((e, o, p), (n, f)).is_none());
    }
    let mut result = BTreeMap::new();
    let mut warm = 0;
    let factor = world.integration_parameters.warmstart_coefficient;
    let mut totals = vec![Vector::ZERO; COUNT];
    let mut manifolds = vec![0; COUNT];
    let mut feet = [Vector::ZERO; 2];
    let mut initial = [Vector::ZERO; 2];
    for (e, pair) in world.narrow_phase.contact_pairs().enumerate() {
        let [h1, h2] =
            [pair.collider1, pair.collider2].map(|c| world.colliders[c].parent().unwrap());
        let first = world.bodies[h1].is_dynamic();
        let body = if first { h1 } else { h2 };
        let i = handles.iter().position(|&h| h == body).unwrap();
        let sign = if first { 1. } else { -1. };
        let start = starts[i];
        for (o, m) in pair.solver_manifolds().iter().enumerate() {
            assert!(m.data.graph_pos.is_some());
            assert!(m.data.normal.abs_diff_eq(-sign * Vector::Z, EPS));
            let leaf = if first { m.subshape1 } else { m.subshape2 } as usize;
            let point_foot = i == 0 && setup == Feet::Decoupled;
            let size = if i % 2 == 0 && !point_foot { 4 } else { 1 };
            assert_eq!(m.points.len(), size);
            assert_eq!(m.data.solver_contacts.len(), size);
            manifolds[i] += 1;
            for row in &m.data.solver_contacts {
                let id = row.contact_indices()[0] as usize;
                let p = &m.points[id];
                let local = if first { p.local_p1 } else { p.local_p2 };
                let corner = if point_foot {
                    let tip = Vector::new([-ARM, ARM][leaf], 0., -0.5);
                    assert!(start.gap(tip) <= 0. && (p.dist - start.gap(tip)).abs() < EPS);
                    let arm = if first {
                        p.data.solver_dp1
                    } else {
                        p.data.solver_dp2
                    };
                    assert!((arm.x - tip.x).abs() < EPS && arm.y.abs() < EPS);
                    0
                } else if i == 0 {
                    let local = local + [-FOOT, FOOT][leaf] * Vector::X;
                    let k = corners(leaf)
                        .iter()
                        .position(|v| v.distance(local) < EPS)
                        .unwrap();
                    let gap = start.gap(local);
                    assert!(
                        gap <= 0. && (gap - p.dist).abs() < EPS,
                        "足{leaf} 角{k}: {gap:e}"
                    );
                    k
                } else if size == 4 {
                    usize::from(local.x > 0.) * 2 + usize::from(local.y > 0.)
                } else {
                    0
                };
                let site = (i, leaf, corner);
                let slot = (e, o, id as u8);
                let (n, f) = seeds.remove(&slot).unwrap();
                let seed = n * Vector::Z + sign * f;
                let expected = if prior.is_empty() {
                    Vector::ZERO
                } else {
                    prior[&site] * factor
                };
                assert!(
                    seed.abs_diff_eq(expected, EPS),
                    "{site:?} seed={seed:?} expected={expected:?}"
                );
                warm += usize::from(expected != Vector::ZERO);
                let t = p.data.tangent_impulse;
                let scalar = Vector::new(t.x, t.y, p.data.impulse);
                assert_eq!(slots.remove(&slot), Some(scalar));
                // 水平面上第一侧切基为 (±Y, -X)，全部统一为动体受力。
                let impulse = Vector::new(-sign * t.y, t.x, p.data.impulse);
                assert!(impulse.z >= 0. && t.norm() <= impulse.z * m.data.friction + EPS);
                assert!(result.insert(site, impulse).is_none());
                totals[i] += impulse;
                if i == 0 {
                    feet[leaf] += impulse;
                    initial[leaf] += seed;
                }
            }
        }
    }
    assert!(slots.is_empty() && seeds.is_empty());
    assert_eq!(pipeline.warm_rows(), warm);
    assert_eq!(manifolds[0], 2);
    assert!(manifolds[1..].iter().all(|&n| n == 1));
    let per_foot = if setup == Feet::Sliding { 4 } else { 1 };
    assert_eq!(result.len(), COUNT / 2 * (4 + 1) + 2 * per_foot);
    eprintln!("simd factor={factor} warm={warm} feet_seed={initial:?} feet_J={feet:?}");
    if setup == Feet::Decoupled {
        let support = Vector::Z * (LOAD * G * H / 2.);
        let seed = if prior.is_empty() {
            Vector::ZERO
        } else {
            support * factor
        };
        for k in 0..2 {
            assert!(feet[k].abs_diff_eq(support, EPS));
            assert!(initial[k].abs_diff_eq(seed, EPS));
        }
        let body = &world.bodies[handles[0]];
        assert!(body.linvel().length() < EPS && body.angvel().length() < EPS);
    }
    for (i, &h) in handles.iter().enumerate() {
        let mass = if i == 0 && setup == Feet::Decoupled {
            LOAD
        } else if i == 0 {
            4. * HALF
        } else if i % 2 == 0 {
            1.
        } else {
            std::f64::consts::PI / 6.
        };
        let dv = world.bodies[h].linvel() - starts[i].linear + G * H * Vector::Z;
        assert!(
            totals[i].abs_diff_eq(mass * dv, EPS),
            "body={i} sum={:?} mΔv={:?}",
            totals[i],
            mass * dv
        );
    }
    result
}

fn control(
    setup: Feet,
    reverse: bool,
    workers: usize,
    factor: f64,
) -> (Vec<Motion>, BTreeMap<Site, Vector>) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .unwrap();
    let (mut world, handles) = fixture(reverse, 0.00025, setup);
    let mut pipeline = PhysicsPipeline::new();
    pipeline.set_diagnostics(false, true);
    let mut prior = BTreeMap::new();
    let states = |w: &State| {
        handles
            .iter()
            .map(|&h| Motion::from(&w.bodies[h]))
            .collect::<Vec<_>>()
    };
    for coefficient in [1., factor] {
        world.integration_parameters.warmstart_coefficient = coefficient;
        let starts = states(&world);
        assert!(!pool.install(|| pipeline.step(&mut world, &())));
        assert_eq!(pipeline.staged_solver.diagnostics.workers(), workers);
        assert_eq!(pipeline.free_motion().map(Result::unwrap).count(), COUNT);
        let next = check_rows(&world, &pipeline, &handles, &starts, &prior, setup);
        if setup == Feet::Sliding && !reverse && factor == 1. && !prior.is_empty() {
            // 接触点存在且实用过暖种，仍可能在稳定化时卸载；不能将它当成缺行。
            let end = Motion::from(&world.bodies[handles[0]]);
            for (k, local) in corners(0).into_iter().enumerate() {
                assert!(prior[&(0, 0, k)].z > 0.);
                assert_eq!(next[&(0, 0, k)], Vector::ZERO);
                assert!(end.speed(local) > 0.);
            }
            assert!((0..4).any(|k| next[&(0, 1, k)].z > 0.));
        }
        prior = next;
    }
    (states(&world), prior)
}

#[test]
fn simultaneous_feet_match_ledger_in_mixed_lanes_both_orders() {
    for setup in [Feet::Sliding, Feet::Decoupled] {
        for factor in [1., 0.] {
            for reverse in [false, true] {
                eprintln!("simd setup={setup:?} reverse={reverse} factor={factor}");
                assert_eq!(
                    control(setup, reverse, 1, factor),
                    control(setup, reverse, 3, factor)
                );
            }
        }
    }
}

fn scene(start: Motion) -> [Body; 2] {
    let floor = DVec3::new(COUNT as f64 + 2., 1., 0.5);
    let base = Body {
        id: 1,
        pose: crate::Pose::IDENTITY,
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        mass: Mass::default(),
        colliders: [Collider::cuboid(-floor, floor)].into(),
        prescribed: true,
        sleeping: false,
        gravity: DVec3::ZERO,
    };
    let half = DVec3::new(HALF, 0.5, 0.5);
    let kg = 4. * HALF;
    let inertia = Mass::cuboid(-half, half, kg).inertia
        + DMat3::from_diagonal(kg * FOOT.powi(2) * (DVec3::Y + DVec3::Z));
    let body = Body {
        id: 2,
        pose: crate::Pose {
            translation: vec3(start.pose.translation),
            rotation: quat(start.pose.rotation),
        },
        linear: vec3(start.linear),
        angular: vec3(start.angular),
        mass: Mass {
            kg,
            center: DVec3::ZERO,
            inertia,
        },
        colliders: [-FOOT, FOOT]
            .map(|x| Collider::cuboid(x * DVec3::X - half, x * DVec3::X + half))
            .into(),
        prescribed: false,
        sleeping: false,
        gravity: -G * DVec3::Z,
    };
    [base, body]
}

#[test]
fn timed_replay_of_the_second_slice_rechecks_left_corners_after_each_impact() {
    let (mut world, handles) = fixture(false, 0., Feet::Sliding);
    PhysicsPipeline::new().step(&mut world, &());
    let start = Motion::from(&world.bodies[handles[0]]);
    for reverse in [false, true] {
        let mut pair = scene(start);
        if reverse {
            pair.reverse();
        }
        let i = usize::from(!reverse);
        let mut broad = BroadPhase::default();
        let config = SmallStepConfig {
            substeps: 1,
            ..SmallStepConfig::default()
        };
        broad.solver = Some(Box::new(SmallSteps::new(config).unwrap()));
        let audit = broad.step_with_audit(&mut pair, H).unwrap();
        let mut time = 0.;
        let mut supported = false;
        for (k, s) in audit.substeps.iter().enumerate() {
            assert_eq!(s.time, time);
            assert_eq!(s.external_dt, if k == 0 { H } else { 0. });
            let mut j = [0.; 2];
            for row in &s.rows {
                let side = usize::from(row.net.second == 2);
                let leaf = row.leaves[side];
                j[leaf] += row.net.normal_impulse;
                if k == 0 {
                    assert_eq!(leaf, 1);
                }
            }
            if k == 0 {
                assert!(j[1] > 0.);
            } else if s.drift_dt > 0. {
                assert!(j[0] > 0. && j[1] > 0.);
                supported = true;
            }
            let dt = s.drift_dt;
            eprintln!(
                "timed reverse={reverse} t={time:e} dt={dt:e} feet_J={j:?} due={:?}",
                s.sweep_pairs
            );
            if dt == 0. {
                assert_eq!(time, H);
                continue;
            }
            let path = s.path[i];
            let next = audit
                .substeps
                .get(k + 1)
                .map_or(pair[i].pose, |s| s.incoming[i].pose);
            let mut ends = [0.; 4];
            let mut first = f64::INFINITY;
            for (corner, local) in corners(0).into_iter().map(vec3).enumerate() {
                let arm = path.pose.rotation * local;
                let gap = |t: f64| {
                    path.center.z
                        + path.linear.z * t
                        + (DQuat::from_scaled_axis(path.angular * t) * arm).z
                        - 0.5
                };
                let end = gap(dt);
                assert!((end - (next.point(local).z - 0.5)).abs() < EPS);
                ends[corner] = end;
                let remaining = H - time;
                let curve = local.length() * path.angular.length_squared();
                // 二阶导数控制了旋转弧与弦的最大距离，不只检查两个端点。
                assert!(
                    gap(0.).min(end) - curve * dt * dt / 8. >= -RIGID_CONTACT_M,
                    "left={local:?} t={time:e} dt={dt:e} gap={} end={end:e}",
                    gap(0.)
                );
                if gap(0.) > RIGID_CONTACT_M && gap(remaining) < -RIGID_CONTACT_M {
                    assert!(path.linear.z + path.angular.cross(arm).z + curve * remaining < 0.);
                    let (mut lo, mut hi) = (0_f64, remaining);
                    for _ in 0..53 {
                        let mid = lo.midpoint(hi);
                        if gap(mid) > 0. {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    eprintln!(
                        "timed left={local:?} t={time:e} arrival={hi:e} free_end={:e}",
                        gap(remaining)
                    );
                    first = first.min(hi);
                    assert!(dt <= hi + 1e-10 && !s.sweep_pairs.is_empty());
                }
            }
            eprintln!("timed t={time:e} left_end={ends:?}");
            if k == 0 {
                assert!((dt - first).abs() < 1e-10 && dt < H);
                assert!(s.sweep_pairs.iter().any(|p| p.contains(&(2, 0))));
                assert!(ends.iter().any(|z| z.abs() <= RIGID_CONTACT_M));
            }
            time += dt;
        }
        assert!(supported);
        assert_eq!(time, H);
    }
}
