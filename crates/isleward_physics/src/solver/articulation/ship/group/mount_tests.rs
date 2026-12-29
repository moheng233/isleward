use super::super::geometry_tests::{HOUSING, IDLE, compiled, disk, housing, rotor};
use super::*;
use crate::{
    broad_phase::Aabb,
    geometry::contact::Exclusion,
    solver::{
        audit::{ContactRow, Motion, StepAudit},
        kernel as r,
        kernel::pipeline::toi::{Phase as SolvePhase, SolvedPass},
        revolute::State,
        simulation::{JointDriver, MountFilter, vec3},
    },
};
use glam::DVec3;

#[derive(Debug, PartialEq)]
struct Row {
    first: u64,
    manifold: usize,
    index: usize,
    leaves: [usize; 2],
    anchors: [DVec3; 2],
    normals: [DVec3; 2],
    new: bool,
    solved: bool,
    impulse: f64,
}

#[derive(Default)]
struct Trace {
    steps: Vec<Vec<Row>>,
    phases: Vec<(f64, SolvePhase)>,
    audit: StepAudit,
}

struct Sample<'a> {
    before: &'a [Motion],
    solved: &'a [Motion],
    path: &'a [Motion],
    rows: &'a [ContactRow],
}

impl Trace {
    fn sample(&self, i: usize) -> Sample<'_> {
        let (time, phase) = self.phases[i];
        let s = self.audit.substeps.iter().find(|s| s.time == time).unwrap();
        if phase == SolvePhase::Impact
            && let Some(hit) = &s.impact
        {
            return Sample {
                before: &hit.before,
                solved: &hit.solved,
                path: &[],
                rows: &s.rows[hit.rows.clone()],
            };
        }
        assert_eq!(phase == SolvePhase::Kick, s.external_dt > 0.);
        let start = s.impact.as_ref().map_or(0, |hit| hit.rows.end);
        Sample {
            before: &s.before,
            solved: &s.solved,
            path: &s.path,
            rows: &s.rows[start..],
        }
    }
}

fn rows(world: &r::State, pass: &SolvedPass) -> Vec<Row> {
    let mut out = Vec::new();
    for (edge, pair) in world.narrow_phase.contact_pairs().enumerate() {
        let [a, b] = [pair.collider1, pair.collider2].map(|h| world.colliders[h].parent.unwrap());
        let first = world.bodies[a.handle].id;
        for (i, m) in pair.solver_manifolds().iter().enumerate() {
            let pa = m
                .subshape_pos1()
                .map_or(a.pos_wrt_parent, |p| a.pos_wrt_parent * *p);
            let pb = m
                .subshape_pos2()
                .map_or(b.pos_wrt_parent, |p| b.pos_wrt_parent * *p);
            for contact in &m.data.solver_contacts {
                let j = contact.contact_indices()[0] as usize;
                let point = &m.points[j];
                let mut anchors = [vec3(pa * point.local_p1), vec3(pb * point.local_p2)];
                let mut normals = [
                    vec3(pa.rotation * m.local_n1),
                    vec3(pb.rotation * m.local_n2),
                ];
                let mut leaves = pair.raw_leaves(i, j);
                if first == 2 {
                    anchors.reverse();
                    normals.reverse();
                    leaves.reverse();
                }
                let solved = pass.solved(edge, i);
                out.push(Row {
                    first,
                    manifold: i,
                    index: j,
                    leaves,
                    anchors,
                    normals,
                    new: contact.contact_id[0] != contact.contact_indices()[0],
                    solved,
                    impulse: if solved { point.data.impulse } else { 0. },
                });
            }
        }
    }
    out
}

// Driver 的装配序固定为父在前。反序限于求解器输入，回调仍交给原驱动。
struct Probe<'a, G> {
    driver: &'a mut Driver<G>,
    slots: [usize; 2],
    trace: Option<&'a mut Trace>,
}

impl<G: BodyGeometry> r::PhysicsHooks for Probe<'_, G> {
    fn exclusion(&self, pair: [usize; 2]) -> Option<Exclusion> {
        self.driver.exclusion(pair.map(|i| self.slots[i]))
    }
}

impl<G: BodyGeometry> JointDriver for Probe<'_, G> {
    fn mount_filter(&self, slot: usize) -> Option<MountFilter> {
        self.driver.mount_filter(self.slots[slot])
    }

    fn prepare(
        &mut self,
        world: &mut r::State,
        handles: &[r::RigidBodyHandle],
    ) -> Result<(), String> {
        self.driver.prepare(world, &self.slots.map(|i| handles[i]))
    }

    fn before_step(&mut self, world: &mut r::State, dt: f64) {
        self.driver.before_step(world, dt);
    }

    fn before_impact(&mut self, world: &r::State, time: f64) {
        self.driver.before_impact(world, time);
    }

    fn after_pass(&mut self, world: &r::State, pass: &SolvedPass, impulses: &[ContactDiagnostic]) {
        self.driver.after_pass(world, pass, impulses);
        if let Some(trace) = &mut self.trace {
            trace.phases.push((pass.window.time, pass.phase));
            trace.steps.push(rows(world, pass));
        }
    }
}

fn advance<G: BodyGeometry>(
    ship: &Ship<G>,
    reverse: bool,
    trace: Option<&mut Trace>,
) -> (GroupStep<G>, ContactStep) {
    let mut solver = SmallSteps::default();
    let mut broad = BroadPhase::default();
    let mut driver = Driver::new();
    let mut bodies = [ship.hull().clone(), ship.members()[0].clone()];
    for (slot, body) in bodies.iter().enumerate() {
        let kick = match &ship.phase {
            Phase::Ready { kicks, .. } => kicks.get(slot),
            Phase::Waiting => None,
        };
        driver.add_body(body, 0, kick).unwrap();
    }
    validate_mount(&solver, ship, &bodies, &mut driver).unwrap();
    driver.add_joint(&ship.rig.nodes[0], ship.commands[0], 0);
    if reverse {
        bodies.reverse();
    }
    let mut probe = Probe {
        driver: &mut driver,
        slots: if reverse { [1, 0] } else { [0, 1] },
        trace,
    };
    if probe.trace.is_some() {
        let audit = solver
            .step_jointed_audit(&mut broad, &mut bodies, DT, &mut probe)
            .unwrap();
        probe.trace.unwrap().audit = audit;
    } else {
        solver
            .step_jointed(&mut broad, &mut bodies, DT, &mut probe)
            .unwrap();
    }
    let frame = solver.contact_frame(&mut broad, &bodies, DT);
    if reverse {
        bodies.reverse();
    }
    let step = driver
        .finish(&bodies, solver.impulses().to_vec(), 2)
        .unwrap();
    (step, frame)
}

#[derive(Clone, Copy, Debug)]
enum Face {
    FullMask,
    EdgeOnly,
    PointOnly,
    PartialMask,
    CutDisk,
}

struct Observation {
    trace: Trace,
    frame: ContactStep,
    load: Load,
    state: State,
}

fn measure<G: BodyGeometry>(mut ship: Ship<G>, face: Face, reverse: bool) -> Observation {
    let pivot = ship.rig.nodes[0].joint.mount.pivot;
    let mut trace = Trace::default();
    let (step, frame) = advance(&ship, reverse, Some(&mut trace));
    let (plain, expected) = if reverse {
        advance(&ship, reverse, None)
    } else {
        ship.begin(ship.stamp()).unwrap();
        advance_mixed(
            std::slice::from_mut(&mut ship),
            &[(2, IDLE)],
            &mut [],
            &mut BroadPhase::default(),
            true,
        )
        .unwrap()
    };
    assert_eq!(frame.events, expected.events);
    assert_eq!(frame.final_contacts, expected.final_contacts);
    assert!(!frame.truncated && !expected.truncated);
    assert_eq!(step.contacts, plain.contacts);
    let (a, b) = (&step.axes[0], &plain.axes[0]);
    assert_eq!(a.state, b.state);
    assert_eq!(a.member.pose, b.member.pose);
    assert_eq!(
        (a.member.linear, a.member.angular),
        (b.member.linear, b.member.angular)
    );
    assert_eq!(
        (a.bearing.linear, a.bearing.angular),
        (b.bearing.linear, b.bearing.angular)
    );
    let mut load = Load::ZERO;
    for row in &step.contacts {
        assert_eq!(
            [row.first, row.second],
            if reverse { [2, 1] } else { [1, 2] }
        );
        let impulse = row.normal * row.normal_impulse + row.friction_impulse;
        let on_disk = if row.second == 2 { impulse } else { -impulse };
        load.linear += on_disk;
        load.angular += (row.point - pivot).cross(on_disk);
    }
    let first = &trace.steps[0];
    eprintln!(
        "{face:?} reverse={reverse} pivot={pivot:?} rows={} final={:?} net={load:?} axis={:?}",
        first.len(),
        frame
            .final_contacts
            .iter()
            .map(|c| (c.point, c.normal_impulse))
            .collect::<Vec<_>>(),
        a.state
    );
    Observation {
        trace,
        frame,
        load,
        state: a.state,
    }
}

fn run(face: Face, reverse: bool, tree: bool, offset: Option<f64>) -> Observation {
    let mut base = housing();
    let mut child = disk();
    let mut head = Aabb::from(&child);
    match face {
        Face::FullMask => (),
        Face::EdgeOnly | Face::PointOnly => {
            base.min.x = -2.;
            base.max.x = -1.;
            if matches!(face, Face::PointOnly) {
                base.min.y = -2.;
                base.max.y = -1.;
            }
        }
        Face::PartialMask => head.max.x = 0.,
        Face::CutDisk => child.min.x = 0.,
    }
    let (pivot, axis, speed) = if let Some(x) = offset {
        (DVec3::new(x, 0., -0.125), DVec3::Y, -1.)
    } else {
        (DVec3::ZERO, DVec3::Z, 0.)
    };
    if tree {
        let parent = compiled(1, [(9, 0, base)]);
        let member = compiled(2, [(8, 0, child)]);
        let mut ship = rotor(parent.clone(), member.clone(), pivot, axis, speed);
        if !matches!(face, Face::CutDisk) {
            ship.set_sourced_mount_interface(2, &parent, HOUSING, head)
                .unwrap();
        }
        let result = measure(ship, face, reverse);
        parent.assert_unexported();
        member.assert_unexported();
        return result;
    }
    let mut ship: Ship = rotor([base.clone()].into(), [child].into(), pivot, axis, speed);
    if !matches!(face, Face::CutDisk) {
        ship.set_mount_interface(2, &base, head).unwrap();
    }
    measure(ship, face, reverse)
}

fn check_half_face(result: &Observation) {
    let first = &result.trace.steps[0];
    assert_eq!(first.len(), 4);
    for x in [0., 1.] {
        for y in [-1., 1.] {
            let point = DVec3::new(x, y, -0.125);
            assert!(
                first.iter().any(|row| {
                    row.solved && row.leaves == [0, 0] && row.anchors == [point, point]
                }),
                "{:?}",
                first
            );
        }
    }
}

#[test]
fn fully_masked_contacts_including_a_shared_edge_or_point_create_no_rows() {
    for tree in [false, true] {
        for reverse in [false, true] {
            for face in [Face::FullMask, Face::EdgeOnly, Face::PointOnly] {
                let result = run(face, reverse, tree, None);
                assert!(
                    result.trace.steps.iter().all(Vec::is_empty)
                        && result.frame.final_contacts.is_empty()
                );
                assert_eq!(result.load.linear, DVec3::ZERO);
                assert_eq!(result.load.angular, DVec3::ZERO);
            }
        }
    }
}

#[test]
fn partial_mount_preserves_the_same_unloaded_boundary_as_a_half_disk() {
    for tree in [false, true] {
        let mut first = Vec::new();
        for reverse in [false, true] {
            for face in [Face::PartialMask, Face::CutDisk] {
                let result = run(face, reverse, tree, None);
                check_half_face(&result);
                if matches!(face, Face::PartialMask) {
                    first.push(result.trace.steps[0][0].first);
                }
                assert!(
                    result
                        .trace
                        .steps
                        .iter()
                        .flatten()
                        .all(|row| row.impulse == 0.)
                );
                assert_eq!(result.frame.final_contacts.len(), 4);
                assert!(result.frame.events.is_empty());
                for row in &result.trace.steps[0] {
                    assert!(
                        result
                            .frame
                            .final_contacts
                            .iter()
                            .any(|c| c.point == row.anchors[1]
                                && c.normal_impulse == 0.
                                && !c.supporting)
                    );
                }
            }
        }
        assert_ne!(first[0], first[1]);
    }
}

fn corners(rows: &[Row], contacts: &[ContactRow]) -> Vec<usize> {
    let solved = rows.iter().filter(|row| row.solved);
    assert_eq!(solved.clone().count(), contacts.len());
    let mut order = Vec::new();
    for (row, contact) in solved.zip(contacts) {
        assert_eq!(row.impulse, contact.net.normal_impulse);
        assert_eq!(row.leaves, [0, 0]);
        let [a, b] = row
            .anchors
            .map(|p| 2 * usize::from(p.x > 0.5) + usize::from(p.y > 0.));
        assert_eq!(a, b);
        assert!(!order.contains(&a));
        order.push(a);
    }
    order
}

fn compare_steps(masked: &Trace, cut: &Trace, reverse: bool, tree: bool, offset: f64) {
    let child = usize::from(!reverse);
    assert_eq!(masked.steps.len(), cut.steps.len());
    assert_eq!(masked.phases, cut.phases);
    let mut printed = false;
    for (i, (left, right)) in masked.steps.iter().zip(&cut.steps).enumerate() {
        let a = masked.sample(i);
        let b = cut.sample(i);
        let mask_order = corners(left, a.rows);
        let cut_order = corners(right, b.rows);
        assert_eq!(mask_order.len(), cut_order.len());
        let aligned: Vec<_> = mask_order
            .iter()
            .map(|c| cut_order.iter().position(|v| c == v).unwrap())
            .collect();
        let peak = |f: fn(&ContactRow) -> DVec3| {
            aligned
                .iter()
                .enumerate()
                .map(|(j, &k)| f(&a.rows[j]).distance(f(&b.rows[k])))
                .fold(0_f64, f64::max)
        };
        let seed_diff = peak(|row| row.seed_friction).max(peak(|row| DVec3::Z * row.seed_normal));
        let jn_diff = peak(|row| DVec3::Z * row.net.normal_impulse);
        let jt_diff = peak(|row| row.net.friction_impulse);
        let difference = left != right || seed_diff != 0. || jt_diff != 0. || a.solved != b.solved;
        eprintln!(
            "rim tree={tree} reverse={reverse} pivot={offset} i={i} rows={}/{} seed={seed_diff:e} jn={jn_diff:e} jt={jt_diff:e} same_start={} same_end={} order={mask_order:?}/{cut_order:?}",
            left.len(),
            right.len(),
            a.before == b.before,
            a.solved == b.solved
        );
        if !tree
            && ((offset == 1. && (!printed || !reverse))
                || seed_diff > 1e-3
                || mask_order != cut_order)
        {
            printed |= difference;
            for (label, pass, rows) in [("mask", a, left), ("cut", b, right)] {
                let motion = pass.before[child];
                eprintln!(
                    "rim {label} i={i} phase={:?} pose={:?} v={:?} w={:?} solved={:?}/{:?} path={:?}",
                    masked.phases[i],
                    motion.pose,
                    motion.linear,
                    motion.angular,
                    pass.solved[child].linear,
                    pass.solved[child].angular,
                    pass.path.get(child).map(|p| (p.linear, p.angular))
                );
                for (row, contact) in rows.iter().filter(|row| row.solved).zip(pass.rows) {
                    let sign = if contact.net.second == 2 { 1. } else { -1. };
                    eprintln!(
                        "rim {label} i={i} row={row:?} p={:?} n={:?} seed={:?}/{:?} jt={:?}",
                        contact.net.point,
                        sign * contact.net.normal,
                        contact.seed_normal,
                        sign * contact.seed_friction,
                        sign * contact.net.friction_impulse
                    );
                }
            }
        }
    }
}

#[test]
fn offset_axis_loads_the_cut_endpoints_as_on_a_physical_half_disk() {
    let mut results = Vec::new();
    for tree in [false, true] {
        for reverse in [false, true] {
            for offset in [1., 1.5, 2.] {
                let masked = run(Face::PartialMask, reverse, tree, Some(offset));
                let cut = run(Face::CutDisk, reverse, tree, Some(offset));
                compare_steps(&masked.trace, &cut.trace, reverse, tree, offset);
                eprintln!(
                    "rim net tree={tree} reverse={reverse} pivot={offset} linear={:e} angular={:e} speed={:e} angle={:e}",
                    masked.load.linear.distance(cut.load.linear),
                    masked.load.angular.distance(cut.load.angular),
                    (masked.state.speed - cut.state.speed).abs(),
                    (masked.state.angle - cut.state.angle).abs(),
                );
                results.push((masked, cut));
            }
        }
    }
    for (masked, cut) in results {
        for result in [&masked, &cut] {
            check_half_face(result);
            assert!(
                result.trace.steps[0]
                    .iter()
                    .any(|r| r.anchors[1].x == 0. && r.impulse > 0.)
            );
            assert!(result.load.linear.z > 0. && result.load.angular.y > 0.);
            assert!(result.state.speed > -1.);
        }
        assert!((masked.load.linear - cut.load.linear).length() < 1e-8);
        assert!((masked.load.angular - cut.load.angular).length() < 1e-8);
        assert!((masked.state.speed - cut.state.speed).abs() < 1e-8);
        assert!((masked.state.angle - cut.state.angle).abs() < 1e-8);
    }
}

#[test]
fn rotating_support_carries_the_eccentric_launch_and_gravity_once_across_four_substeps() {
    let z = DVec3::Z;
    let spin = State {
        angle: 0.,
        speed: 0.5,
    };
    let model = rotor(
        compiled(1, []),
        compiled(2, [(8, 0, disk())]),
        DVec3::ZERO,
        z,
        spin.speed,
    );
    let mut hull = model.hull().clone();
    hull.linear = 1.25 * z;
    let mut ship = Ship::mounted(hull, model.rig.clone(), model.stamp(), &[(2, spin)]).unwrap();
    ship.begin(ship.stamp()).unwrap();
    let pair = [ship.hull().clone(), ship.members()[0].clone()];
    let local = DVec3::new(0.25, 0.375, 0.125);
    let reply = ship.point_response(2, local, z, &pair).unwrap();
    assert_eq!((reply.speed, reply.inverse_mass), (1.25, 0.));
    let initial = 1.25 - 0.125;
    let launch = (7. - (initial - reply.speed)) / (1. / 80. + reply.inverse_mass);
    assert_eq!(launch, 570.);
    let impulse = -launch * z;
    let torque = local.cross(impulse);
    let mass = pair[1].mass;
    ship.set_gravity(2, -9.81 * z).unwrap();
    ship.apply_kicks(&[(2, impulse / mass.kg, mass.inertia.inverse() * torque)])
        .unwrap();
    let mut trace = Trace::default();
    let (step, frame) = advance(&ship, false, Some(&mut trace));
    assert!(frame.final_contacts.is_empty() && step.contacts.is_empty());
    assert_eq!(trace.steps.len(), 4);
    for (i, pass) in trace.audit.substeps.iter().take(4).enumerate() {
        assert_eq!(
            (pass.time, pass.external_dt),
            (i as f64 * (DT / 4.), DT / 4.)
        );
        for state in [&pass.incoming[1], &pass.solved[1]] {
            let arm = state.pose.point(local) - state.center;
            let support = state.linear + state.angular.cross(arm);
            assert!(
                (initial + launch / 80. - support.z - 7.).abs() < 1e-10,
                "{i} {state:?}"
            );
        }
    }
    let mut broad = BroadPhase::default();
    let (plain, _) = advance_mixed(
        std::slice::from_mut(&mut ship),
        &[(2, IDLE)],
        &mut [],
        &mut broad,
        true,
    )
    .unwrap();
    assert_eq!(plain.axes[0].state, step.axes[0].state);
    assert_eq!(plain.axes[0].member.pose, step.axes[0].member.pose);
    assert_eq!(plain.axes[0].bearing.linear, step.axes[0].bearing.linear);
    assert_eq!(plain.axes[0].bearing.angular, step.axes[0].bearing.angular);
    assert!((step.roots[0].external.linear - impulse).length() < 1e-10);
    assert!((step.roots[0].external.angular - torque).length() < 1e-10);
    for load in [step.axes[0].bearing, step.roots[0].on_root] {
        assert!((load.linear - impulse + mass.kg * 9.81 * DT * z).length() < 1e-9);
        assert!((load.angular - torque).length() < 1e-9);
    }
    ship.begin(ship.stamp()).unwrap();
    ship.set_gravity(2, DVec3::ZERO).unwrap();
    let (next, _) = advance_mixed(&mut [ship], &[(2, IDLE)], &mut [], &mut broad, true).unwrap();
    for load in [
        next.axes[0].bearing,
        next.roots[0].external,
        next.roots[0].on_root,
    ] {
        assert!(load.linear.length() < 1e-9 && load.angular.length() < 1e-9);
    }
}
