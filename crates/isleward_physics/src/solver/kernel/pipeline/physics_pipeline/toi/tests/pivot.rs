use super::*;
use crate::{
    Collider as Leaf,
    geometry::{boundary::Merged, contact::BoundGeometry},
    solver::{kernel::MassProperties, simulation::leaf},
};
use glam::DVec3;
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
struct Board {
    side: f64,
    thickness: f64,
    radius: f64,
    angle: f64,
    speed: f64,
    h: f64,
    at: f64,
}

const RIGHT: Board = Board {
    thickness: 1.,
    side: 1.,
    radius: 0.125,
    angle: -0.04,
    speed: 20.,
    h: 1. / 240.,
    at: 0.002,
};
const LEFT: Board = Board {
    thickness: 0.5,
    side: -1.,
    radius: 0.25,
    angle: 0.125,
    speed: -2.,
    h: 0.08,
    at: 0.0625,
};

fn run(input: Board, split: bool, reverse: bool, spin: bool) {
    let Board {
        side,
        thickness,
        radius: r,
        angle,
        speed,
        h,
        at,
    } = input;
    let speed = if spin { speed } else { 0. };
    let (mut world, mut pipeline) = fixture();
    world.integration_parameters.dt = h;
    let floor = Leaf::cuboid(DVec3::new(-2., -2., -thickness), DVec3::new(2., 2., 0.));
    let section =
        |a: f64, b: f64| Leaf::cuboid(DVec3::new(a.min(b), -r, 0.), DVec3::new(a.max(b), r, r));
    let parts: Arc<[Leaf]> = if split {
        [section(0., side / 2.), section(side / 2., side)].into()
    } else {
        [section(0., side)].into()
    };
    let mut plate = RigidBodyBuilder::dynamic().rotation(Vector::Y * angle);
    plate.angvel = speed * Vector::Y;
    plate.ccd_enabled = true;
    let mut scene = [(RigidBodyBuilder::fixed(), [floor].into()), (plate, parts)];
    if reverse {
        scene.reverse();
    }
    let mut order = Vec::new();
    for (slot, (body, raw)) in scene.into_iter().enumerate() {
        let geometry = BoundGeometry::new(&raw);
        assert_eq!(geometry.surface_len(), 1);
        let (pose, shape) = leaf(geometry.view().leaf(Merged(0))).unwrap();
        let collider = ColliderBuilder::new(shape)
            .position(pose)
            .density(0.)
            .friction(0.);
        let (handle, co) = world.insert(body.binding(1 + slot as u64, slot), collider);
        world.colliders.index_mut_internal(co).geometry = Some(geometry);
        order.push(handle);
    }
    let slot = usize::from(!reverse);
    let body = order[slot];
    let inertia = Vector::new(5. * r * r, 1. + r * r, 1. + 4. * r * r) / 12.;
    world.bodies[body]
        .set_additional_mass_properties(MassProperties::new(Vector::ZERO, 1., inertia), true);
    world.bodies[body].recompute_mass_properties_from_colliders(&world.colliders);
    assert_eq!(world.bodies[body].local_center_of_mass(), Vector::ZERO);
    assert_eq!(world.bodies[body].mass(), 1.);
    let mut clock = Clock::default();
    clock.begin(&world, &order, 0., h);
    let mut pass = SolvedPass::new(Phase::Kick, clock.window(h));
    if let Some(initial) = pipeline.initial_due(&mut world, &(), &mut clock) {
        pipeline.wake_due(&mut world, &clock.due);
        pass.begin(Phase::Impact, clock.window(0.));
        pipeline
            .step_pass(&mut world, &(), &mut clock, &initial, &mut pass)
            .unwrap();
        assert_eq!(pass.window.drift_dt, 0.);
        assert!(world.bodies[body].linvel().length() < 1e-12);
        assert!((world.bodies[body].angvel() - speed * Vector::Y).length() < 1e-12);
        pipeline.refresh_history(&mut world, &pass);
    }
    pass.begin(Phase::Kick, clock.window(h));
    pipeline
        .step_pass(
            &mut world,
            &(),
            &mut clock,
            &SolveSelection::kick(),
            &mut pass,
        )
        .unwrap();
    let path = clock.paths[slot];
    let tip = side * Vector::X;
    let depth = |time: f64| (path.at(time) * tip).z;
    let z = |time: f64| -side * (angle + time * speed).sin();
    eprintln!(
        "{input:?} split={split} reverse={reverse} spin={spin} rows={} first={} z(first)={} z(free_end)={} path={path:?} due={:?}",
        pass.rows.len(),
        clock.time,
        depth(clock.time),
        depth(h),
        clock.due.hits
    );
    let pair = world.narrow_phase.contact_pairs().next().unwrap();
    for row in &pass.rows {
        let p = pair.solver_manifolds()[row.ordinal].points[row.point as usize].data;
        assert!(p.solver_dp1.x.abs() < 1e-10 && p.solver_dp2.x.abs() < 1e-10);
        assert!(p.impulse.abs() < 1e-12);
    }
    assert!(path.linear.length() < 1e-12);
    assert!((path.angular - speed * Vector::Y).length() < 1e-12);
    for t in [0., at / 2., at, h] {
        assert!((depth(t) - z(t)).abs() < 1e-12);
        assert!(path.at(t).translation.length() < 1e-12);
    }
    assert!(((*world.bodies[body].position() * tip).z - z(clock.time)).abs() < 1e-12);
    if !spin {
        assert_eq!(clock.time, h);
        assert!(clock.due.hits.is_empty());
        assert!(depth(h) > 0.);
        return;
    }
    assert!(depth(h) < 0.);
    assert!((clock.time - at).abs() < 1e-10 && !clock.due.hits.is_empty());
    for hit in &clock.due.hits {
        let i = usize::from(hit.bodies[1] == body);
        let [a, b] = hit.site.point.local;
        assert!((a.x - side).abs() < 1e-8 && (a - b).length() < 1e-8);
        assert_eq!(hit.site.raw[i].0, usize::from(split));
        assert!((path.velocity_at(at, tip).z + speed.abs()).abs() < 1e-12);
    }
    let selection = SolveSelection::impact(&clock.due, &world.bodies);
    pipeline.wake_due(&mut world, &clock.due);
    pass.begin(Phase::Impact, clock.window(0.));
    pipeline
        .step_pass(&mut world, &(), &mut clock, &selection, &mut pass)
        .unwrap();
    let pair = world.narrow_phase.contact_pairs().next().unwrap();
    let i = usize::from(world.colliders[pair.collider2].parent() == Some(body));
    let mut j = [Vector::ZERO; 2];
    let mut l = [Vector::ZERO; 2];
    let mut ends = [false; 2];
    for row in &pass.rows {
        let m = &pair.solver_manifolds()[row.ordinal];
        let p = m.points[row.point as usize].data;
        let arms = [p.solver_dp1, p.solver_dp2];
        assert!((arms[0] - arms[1]).length() < 1e-8);
        assert_eq!(p.tangent_impulse.norm(), 0.);
        if p.impulse > 1e-10 {
            assert!((arms[i].x - side).abs() < 1e-8 && (arms[i].y.abs() - r).abs() < 1e-8);
            ends[usize::from(arms[i].y > 0.)] = true;
        }
        for k in 0..2 {
            let force = m.data.normal * if k == 0 { -p.impulse } else { p.impulse };
            j[k] += force;
            l[k] += arms[k].cross(force);
        }
    }
    let impulse = speed.abs() / (1. + inertia.y.recip());
    let omega = speed - side * impulse / inertia.y;
    let remainder = h - at;
    let rb = &world.bodies[body];
    let final_z = (*rb.position() * tip).z;
    eprintln!(
        "solved={:?} J={j:?} L={l:?} want_J={impulse} next={} tip={final_z} end={:?}",
        pass.rows,
        clock.time,
        rb.position()
    );
    assert_eq!(ends, [true; 2]);
    assert!((j[i] - impulse * Vector::Z).length() < 1e-8);
    assert!((l[i] + side * impulse * Vector::Y).length() < 1e-8);
    assert!((j[0] + j[1]).length() < 1e-10 && (l[0] + l[1]).length() < 1e-10);
    assert!(clock.due.hits.is_empty());
    assert_eq!(clock.time, h);
    assert!((pass.window.drift_dt - remainder).abs() < 1e-10);
    assert!((rb.linvel() - impulse * Vector::Z).length() < 1e-8);
    assert!((rb.angvel() - omega * Vector::Y).length() < 1e-8);
    assert!((rb.translation() - impulse * remainder * Vector::Z).length() < 1e-8);
    assert!(rb.translation().z > 0. && final_z >= -1e-10);
    assert!((final_z - (impulse * remainder - side * (omega * remainder).sin())).abs() < 1e-8);
}

#[test]
fn the_unloaded_pivot_does_not_mask_a_far_impact_on_the_same_leaf() {
    for reverse in [false, true] {
        run(RIGHT, false, reverse, true);
    }
}

#[test]
fn the_mirrored_far_impact_opens_the_unloaded_pivot() {
    for reverse in [false, true] {
        run(LEFT, false, reverse, true);
    }
}

#[test]
fn coalesced_half_boards_keep_the_hit_source_and_impulse() {
    for input in [RIGHT, LEFT] {
        for reverse in [false, true] {
            run(input, true, reverse, true);
        }
    }
}

#[test]
fn an_unloaded_pivot_without_spin_never_impacts() {
    for input in [RIGHT, LEFT] {
        for split in [false, true] {
            for reverse in [false, true] {
                run(input, split, reverse, false);
            }
        }
    }
}

mod negative_pivot {
    use super::*;
    use crate::broad_phase::Aabb;
    use crate::geometry::{
        boundary::Raw,
        contact::{Exclusion, Housing},
    };

    const DEPTH: f64 = 1e-6;
    const I: f64 = (1. + RIGHT.radius * RIGHT.radius) / 12.;

    struct Strip(usize);

    impl PhysicsHooks for Strip {
        fn exclusion(&self, slots: [usize; 2]) -> Option<Exclusion> {
            Some(Exclusion {
                parent: slots.iter().position(|s| *s == self.0)?,
                housing: Housing::Raw(Raw(0)),
                head_local: Aabb {
                    min: DVec3::new(0.2, -1., -1.),
                    max: DVec3::new(0.8, 1., 1.),
                },
            })
        }
    }

    #[derive(Clone, Copy, Debug)]
    struct Motion {
        t: f64,
        z: f64,
        theta: f64,
        v: f64,
        omega: f64,
    }

    impl Motion {
        fn at(self, t: f64) -> Self {
            let dt = t - self.t;
            Self {
                t,
                z: self.z + self.v * dt,
                theta: self.theta + self.omega * dt,
                ..self
            }
        }

        fn gap(self, x: f64) -> f64 {
            self.z - x * self.theta.sin()
        }

        fn entry(self, x: f64) -> f64 {
            let (mut lo, mut hi) = (self.t, RIGHT.h);
            assert!(self.gap(x) > 0. && self.at(hi).gap(x) < 0.);
            while lo.next_up() < hi {
                let mid = lo.midpoint(hi);
                if self.at(mid).gap(x) > 0. {
                    lo = mid
                } else {
                    hi = mid
                }
            }
            hi
        }
    }

    fn run_case(reverse: bool, split: bool, strip: bool) {
        let (mut world, mut pipeline) = fixture();
        let Board {
            h,
            angle,
            speed,
            radius: r,
            ..
        } = RIGHT;
        world.integration_parameters.dt = h;
        let floor = Leaf::cuboid(DVec3::new(-2., -2., -1.), DVec3::new(2., 2., 0.));
        let panel = |a, b| Leaf::cuboid(DVec3::new(a, -r, 0.), DVec3::new(b, r, r));
        let parts: Arc<[Leaf]> = if split {
            [panel(0., 0.5), panel(0.5, 1.)].into()
        } else {
            [panel(0., 1.)].into()
        };
        let mut moving = RigidBodyBuilder::dynamic()
            .translation(-DEPTH * Vector::Z)
            .rotation(angle * Vector::Y);
        moving.angvel = speed * Vector::Y;
        moving.ccd_enabled = true;
        let mut members = [(RigidBodyBuilder::fixed(), [floor].into()), (moving, parts)];
        let parent = usize::from(reverse);
        members.swap(0, parent);
        let slot = 1 - parent;
        let exclusion = Strip(parent);
        let hooks: &dyn PhysicsHooks = if strip { &exclusion } else { &() };
        let mut order = Vec::new();
        for (index, (builder, raw)) in members.into_iter().enumerate() {
            let geometry = BoundGeometry::new(&raw);
            assert_eq!(geometry.surface_len(), 1);
            let (local, shape) = leaf(geometry.view().leaf(Merged(0))).unwrap();
            let (handle, co) = world.insert(
                builder.binding(1 + index as u64, index),
                ColliderBuilder::new(shape)
                    .position(local)
                    .density(0.)
                    .friction(0.),
            );
            let collider = world.colliders.index_mut_internal(co);
            collider.geometry = Some(geometry);
            collider.flags.filter_contacts = index == parent;
            order.push(handle);
        }
        let body = order[slot];
        let inertia = Vector::new(5. * r * r, 1. + r * r, 1. + 4. * r * r) / 12.;
        world.bodies[body]
            .set_additional_mass_properties(MassProperties::new(Vector::ZERO, 1., inertia), true);
        world.bodies[body].recompute_mass_properties_from_colliders(&world.colliders);
        let mut clock = Clock::default();
        clock.begin(&world, &order, 0., h);
        let mut pass = SolvedPass::new(Phase::Kick, clock.window(h));
        if let Some(initial) = pipeline.initial_due(&mut world, hooks, &mut clock) {
            pipeline.wake_due(&mut world, &clock.due);
            pass.begin(Phase::Impact, clock.window(0.));
            pipeline
                .step_pass(&mut world, hooks, &mut clock, &initial, &mut pass)
                .unwrap();
            assert_eq!(pass.window.drift_dt, 0.);
            eprintln!(
                "initial rows={:?} v={:?} omega={:?}",
                pass.rows,
                world.bodies[body].linvel(),
                world.bodies[body].angvel()
            );
            pipeline.refresh_history(&mut world, &pass);
        }
        pass.begin(Phase::Kick, clock.window(h));
        pipeline
            .step_pass(
                &mut world,
                hooks,
                &mut clock,
                &SolveSelection::kick(),
                &mut pass,
            )
            .unwrap();
        let path = clock.paths[slot];
        let mut motion = Motion {
            t: 0.,
            z: -DEPTH,
            theta: angle,
            v: path.linear.z,
            omega: path.angular.y,
        };
        eprintln!(
            "negative pivot reverse={reverse} split={split} strip={strip} path={path:?} kick_rows={:?} first={:.17e} hits={:?}",
            pass.rows, clock.time, clock.due.hits
        );
        assert!((path.linear - motion.v * Vector::Z).length() < 1e-12);
        assert!((path.angular - motion.omega * Vector::Y).length() < 1e-12);
        assert!((path.pose.translation + DEPTH * Vector::Z).length() < 1e-12);
        let mut net_v = 0.;
        let mut net_omega = speed;
        let pair = world.narrow_phase.contact_pairs().next().unwrap();
        for row in &pass.rows {
            let d = pair.solver_manifolds()[row.ordinal].points[row.point as usize].data;
            assert!(d.impulse.abs() < 1e-12 && d.tangent_impulse.norm() < 1e-12);
            assert!(d.solver_dp1.x.abs() < 1e-12 && d.solver_dp2.x.abs() < 1e-12);
        }
        let rims: &[f64] = if strip { &[0.2, 1.] } else { &[1.] };
        for (stage, &x) in rims.iter().enumerate() {
            let t = motion.entry(x);
            let entry = motion.at(t);
            let axis = x * entry.theta.cos();
            let vn = net_v - net_omega * axis;
            let path_vn = entry.v - entry.omega * axis;
            let impulse = -vn / (1. + axis * axis / I);
            let path = clock.paths[slot];
            let incoming = &world.bodies[body];
            assert!((incoming.linvel() - net_v * Vector::Z).length() < 1e-10);
            assert!((incoming.angvel() - net_omega * Vector::Y).length() < 1e-10);
            if stage == 0 {
                assert!(entry.v > net_v && path_vn > vn);
            }
            let before = t - DEPTH / (2. * x * speed);
            let tip = x * Vector::X;
            eprintln!(
                "stage={stage} t={t:.17e} actual={:.17e} entry={entry:?} x={x} J={impulse} vn={vn} path_vn={path_vn} incoming={:?}/{:?} hits={:?}",
                clock.time,
                incoming.linvel(),
                incoming.angvel(),
                clock.due.hits
            );
            assert!(vn < 0. && motion.t < before && motion.at(before).gap(x) > 0.);
            for when in [motion.t, before, t] {
                assert!(((path.at(when) * tip).z - motion.at(when).gap(x)).abs() < 1e-12);
            }
            if stage == 0 {
                let free_entry = (0.04 - (DEPTH / x).asin()) / speed;
                assert!(free_entry < t && motion.at(free_entry).gap(x) > 0.);
            }
            if stage == 1 {
                assert!((motion.entry(0.8) - t).abs() < 1e-13);
                assert!(t > (0.04 - (DEPTH / 0.8).asin()) / speed);
            }
            assert!((clock.time - t).abs() < 1e-13 && !clock.due.hits.is_empty());
            let mut witnesses = [[false; 2]; 2];
            for hit in &clock.due.hits {
                assert_eq!(hit.at, clock.time);
                let i = usize::from(hit.bodies[1] == body);
                let point = hit.site.point;
                let p = point.local[i];
                let q = point.local[1 - i];
                let local_x = if stage == 1 && (p.x - 0.8).abs() < 1e-12 {
                    0.8
                } else {
                    x
                };
                let near = local_x * entry.theta.cos();
                assert!(p.abs_diff_eq(DVec3::new(local_x, p.y.signum() * r, 0.), 1e-12));
                assert!(q.abs_diff_eq(DVec3::new(near, p.y, 0.), 1e-12));
                assert_eq!(hit.site.raw[i], Raw(usize::from(split && local_x > 0.5)));
                assert_eq!(hit.site.raw[1 - i], Raw(0));
                let pose = clock.paths[world.bodies[hit.bodies[0]].slot].at(hit.at);
                let normal = crate::solver::simulation::quat(pose.rotation) * point.n_a;
                let up = if i == 1 { normal } else { -normal };
                assert!(up.abs_diff_eq(DVec3::Z, 1e-12) && point.gap.abs() < 1e-12);
                let point = Vector::new(q.x, q.y, q.z);
                let velocity = path.velocity_at(hit.at, point);
                assert!((velocity.z - (entry.v - entry.omega * near)).abs() < 1e-10);
                let actual = incoming.velocity_at_point(point).z;
                assert!((actual - (net_v - net_omega * near)).abs() < 1e-10);
                if stage == 0 {
                    assert!(velocity.z > actual);
                }
                let end = &mut witnesses[usize::from(local_x != x)][usize::from(p.y > 0.)];
                assert!(!*end);
                *end = true;
            }
            assert_eq!(witnesses, [[true; 2], [stage == 1; 2]]);
            let selected = SolveSelection::impact(&clock.due, &world.bodies);
            pipeline.wake_due(&mut world, &clock.due);
            pass.begin(Phase::Impact, clock.window(0.));
            pipeline
                .step_pass(&mut world, hooks, &mut clock, &selected, &mut pass)
                .unwrap();
            assert_eq!(pass.window.external_dt, 0.);
            assert_eq!(pipeline.warm_rows(), 0);
            let pair = world.narrow_phase.contact_pairs().next().unwrap();
            let i = usize::from(world.colliders[pair.collider2].parent() == Some(body));
            let mut loaded = [0.; 2];
            let mut j = [Vector::ZERO; 2];
            let mut l = j;
            for row in &pass.rows {
                let m = &pair.solver_manifolds()[row.ordinal];
                let p = m.points[row.point as usize].data;
                let mut arms = [p.solver_dp1, p.solver_dp2];
                arms[i] += entry.z * Vector::Z;
                eprintln!(
                    "stage={stage} row={row:?} arms={arms:?} J={} W={} dist={}",
                    p.impulse, p.warmstart_impulse, m.points[row.point as usize].dist
                );
                assert!((arms[0] - arms[1]).length() < 1e-10);
                assert_eq!(p.tangent_impulse.norm(), 0.);
                if (arms[i].x - axis).abs() < 1e-10 {
                    assert!((arms[i].y.abs() - r).abs() < 1e-10);
                    loaded[usize::from(arms[i].y > 0.)] += p.impulse;
                } else {
                    assert!(p.impulse.abs() < 1e-10);
                }
                for k in 0..2 {
                    let action = m.data.normal * if k == 0 { -p.impulse } else { p.impulse };
                    j[k] += action;
                    l[k] += arms[k].cross(action);
                }
            }
            eprintln!(
                "stage={stage} J={j:?} L={l:?} ends={loaded:?} next={:.17e} drift={:?} due={:?}",
                clock.time, clock.paths[slot], clock.due.hits
            );
            assert!(loaded.into_iter().all(|y| (y - impulse * 0.5).abs() < 1e-8));
            assert!((j[i] - impulse * Vector::Z).length() < 1e-8);
            assert!((l[i] + axis * impulse * Vector::Y).length() < 1e-8);
            assert!((j[0] + j[1]).length() < 1e-10 && (l[0] + l[1]).length() < 1e-10);
            net_v += impulse;
            net_omega -= axis * impulse / I;
            motion = Motion {
                v: net_v,
                omega: net_omega,
                ..entry
            };
            assert!((clock.paths[slot].linear - motion.v * Vector::Z).length() < 1e-8);
            assert!((clock.paths[slot].angular - motion.omega * Vector::Y).length() < 1e-8);
            assert!((pass.window.drift_dt - (clock.time - t)).abs() < 1e-13);
        }
        let end = motion.at(h);
        let rb = &world.bodies[body];
        eprintln!(
            "end={end:?} at={} tip={:.17e} net={:?}/{:?} pose={:?}",
            clock.time,
            (*rb.position() * Vector::X).z,
            rb.linvel(),
            rb.angvel(),
            rb.position()
        );
        assert_eq!(clock.time, h);
        assert!(clock.due.hits.is_empty());
        assert!((rb.linvel() - end.v * Vector::Z).length() < 1e-8);
        assert!((rb.angvel() - end.omega * Vector::Y).length() < 1e-8);
        assert!((rb.translation() - end.z * Vector::Z).length() < 1e-10);
        assert!(
            (*rb.rotation() * Vector::X - Vector::new(end.theta.cos(), 0., -end.theta.sin()))
                .length()
                < 1e-10
        );
        assert!(((*rb.position() * Vector::X).z - end.gap(1.)).abs() < 1e-10);
        assert!(end.gap(1.) > 0.);
    }

    #[test]
    fn whole_forward() {
        run_case(false, false, false);
    }
    #[test]
    fn whole_reverse() {
        run_case(true, false, false);
    }
    #[test]
    fn split_forward() {
        run_case(false, true, false);
    }
    #[test]
    fn split_reverse() {
        run_case(true, true, false);
    }
    #[test]
    fn strip_forward() {
        run_case(false, false, true);
    }
    #[test]
    fn strip_reverse() {
        run_case(true, false, true);
    }
    #[test]
    fn split_strip_forward() {
        run_case(false, true, true);
    }
    #[test]
    fn split_strip_reverse() {
        run_case(true, true, true);
    }
}
#[test]
fn closed_remainder_clock_checks_a_preserved_drift_and_the_actual_initial_solve() {
    let mut failed = Vec::new();
    for controlled in [true, false] {
        for reverse in [false, true] {
            let (mut state, mut pipeline) = fixture();
            let h = state.integration_parameters.dt;
            let plate = RigidBodyBuilder::dynamic()
                .rotation(Vector::Y * 0.125)
                .translation(Vector::Z * 1.05)
                .linvel(Vector::Z * -12.);
            let mut pair = [
                (
                    RigidBodyBuilder::fixed(),
                    Leaf::cuboid(DVec3::new(-2., -2., 0.), DVec3::new(2., 2., 1.)),
                ),
                (
                    plate,
                    Leaf::cuboid(DVec3::new(0., -0.125, 0.), DVec3::new(1., 0.125, 0.5)),
                ),
            ];
            if reverse {
                pair.reverse();
            }
            let mut order = Vec::new();
            for (index, (mut builder, shape)) in pair.into_iter().enumerate() {
                builder.ccd_enabled = index == usize::from(!reverse);
                let raw: Arc<[Leaf]> = [shape].into();
                let geometry = BoundGeometry::new(&raw);
                let (local, shape) = leaf(&raw[0]).unwrap();
                let (id, co) = state.insert(
                    builder.binding(1 + index as u64, index),
                    ColliderBuilder::new(shape)
                        .position(local)
                        .density(0.)
                        .friction(0.),
                );
                state.colliders.index_mut_internal(co).geometry = Some(geometry);
                order.push(id);
            }
            let slot = usize::from(!reverse);
            let id = order[slot];
            let center = Vector::new(0.5, 0., 0.25);
            let inertia = Vector::new(0.3125, 1.25, 1.0625) / 12.;
            state.bodies[id]
                .set_additional_mass_properties(MassProperties::new(center, 1., inertia), true);
            state.bodies[id].recompute_mass_properties_from_colliders(&state.colliders);
            let mut clock = Clock::default();
            clock.begin(&state, &order, 0., h);
            let source = clock.paths[slot];
            assert_eq!((source.at(h) * Vector::ZERO).z, 1.);
            assert!((source.at(0.) * Vector::X).z < 1.);
            let mut pass = SolvedPass::new(Phase::Impact, clock.window(0.));
            let initial = pipeline.initial_due(&mut state, &(), &mut clock).unwrap();
            let record = |label: &str, state: &State, pass: &SolvedPass| {
                let pair = state.narrow_phase.contact_pairs().next().unwrap();
                let co = [pair.collider1, pair.collider2];
                let sides =
                    co.map(|handle| state.colliders[handle].geometry.as_ref().unwrap().view());
                let side = usize::from(state.colliders[co[1]].parent() == Some(id));
                let mut j = Vector::ZERO;
                let mut ends = [false; 2];
                for row in &pass.rows {
                    let m = &pair.solver_manifolds()[row.ordinal];
                    let p = m.points[row.point as usize].data;
                    let key = pair
                        .current_row(sides, row.ordinal, row.point as usize)
                        .unwrap();
                    let point = key.site.point.local[side];
                    let force = m.data.normal * if side == 0 { -p.impulse } else { p.impulse };
                    j += force;
                    if point.x.abs() < 1e-12
                        && point.z.abs() < 1e-12
                        && (point.y.abs() - 0.125).abs() < 1e-12
                        && p.impulse > 0.
                    {
                        ends[usize::from(point.y > 0.)] = true;
                    }
                    eprintln!(
                        "closed-clock-row controlled={controlled} reverse={reverse} phase={label} t={:.17e} raw={:?} local={:?} gap={:.17e} J={force:?}",
                        pass.window.time, key.site.raw, key.site.point.local, key.site.point.gap
                    );
                }
                (j, ends)
            };
            if controlled {
                // 保留指定的无旋轨迹，跳过本应改变它的起点冲击，仅调度空闭包的余程。
                clock.prepared = false;
                let empty = SolveSelection::impact(&clock.due, &state.bodies);
                pipeline
                    .step_pass(&mut state, &(), &mut clock, &empty, &mut pass)
                    .unwrap();
                assert!(pass.rows.is_empty() && pass.affected.is_empty());
                assert_eq!(clock.paths[slot], source);
            } else {
                pipeline.wake_due(&mut state, &clock.due);
                pipeline
                    .step_pass(&mut state, &(), &mut clock, &initial, &mut pass)
                    .unwrap();
                let (j, _) = record("initial", &state, &pass);
                assert!(
                    j.z > 0. && (state.bodies[id].linvel() - source.linear - j).length() < 1e-9
                );
                assert_eq!(clock.time, 0.);
                pipeline.refresh_history(&mut state, &pass);
                pass.begin(Phase::Kick, clock.window(h));
                pipeline
                    .step_pass(
                        &mut state,
                        &(),
                        &mut clock,
                        &SolveSelection::kick(),
                        &mut pass,
                    )
                    .unwrap();
                record("kick", &state, &pass);
            }
            let path = clock.paths[slot];
            let speeds = (state.bodies[id].linvel(), state.bodies[id].angvel());
            let when = clock.time;
            let gap = |t: f64, y: f64| {
                let arm = path.pose.rotation * (Vector::Y * y - path.local_com);
                let w = path.angular.length();
                let n = if w > 0. {
                    path.angular / w
                } else {
                    Vector::ZERO
                };
                let (sin, cos) = (t * w).sin_cos();
                let lift = n.cross(arm).z * sin + (arm.z - n.z * n.dot(arm)) * (cos - 1.);
                (path.pose.translation.z - 1.) + path.linear.z * t + lift
            };
            let ends = [-0.125, 0.125].map(|y| gap(h, y));
            let now = [-0.125, 0.125].map(|y| gap(when, y));
            eprintln!(
                "closed-clock controlled={controlled} reverse={reverse} path={path:?} net={speeds:?} at={when:.17e} at_gap={now:?} H_gap={ends:?} due={:?}",
                clock.due.hits
            );
            for (y, g) in [-0.125, 0.125].into_iter().zip(now) {
                assert!(
                    ((*state.bodies[id].position() * (Vector::Y * y)).z - 1. - g).abs() < 1e-13
                );
            }
            if clock.due.hits.is_empty() {
                if controlled || when != h || ends.iter().any(|g| *g < 0.) {
                    failed.push((controlled, reverse, "no closure"));
                }
                continue;
            }
            if controlled && (when != h || clock.due.hits.len() != 2) {
                failed.push((controlled, reverse, "time or count"));
            }
            for hit in &clock.due.hits {
                let local = hit.site.point.local[slot];
                assert!(
                    local.x.abs() < 1e-12
                        && local.z.abs() < 1e-12
                        && (local.y.abs() - 0.125).abs() < 1e-12
                );
                assert!(gap(when, local.y).abs() < 1e-12);
                let point = path.at(when) * (Vector::Y * local.y);
                assert!(path.velocity_at(when, point).z < 0.);
            }
            let due = SolveSelection::impact(&clock.due, &state.bodies);
            pipeline.wake_due(&mut state, &clock.due);
            pass.begin(Phase::Impact, clock.window(0.));
            pipeline
                .step_pass(&mut state, &(), &mut clock, &due, &mut pass)
                .unwrap();
            let (j, loaded) = record("impact", &state, &pass);
            let rb = &state.bodies[id];
            eprintln!(
                "closed-clock solved controlled={controlled} reverse={reverse} J={j:?} loaded={loaded:?} v={:?} w={:?} t={:.17e} next={:?}",
                rb.linvel(),
                rb.angvel(),
                clock.time,
                clock.due.hits
            );
            assert!((rb.linvel() - speeds.0 - j).length() < 1e-9);
            if !(j.z > 0. && loaded.iter().any(|x| *x)) {
                failed.push((controlled, reverse, "missing rim impulse"));
            }
            if controlled {
                assert_eq!(pass.window.drift_dt, 0.);
            }
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}
