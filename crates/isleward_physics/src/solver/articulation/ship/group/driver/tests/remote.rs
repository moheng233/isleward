use super::*;

fn spin(q: DQuat, w: DVec3) -> DVec3 {
    let n = q * Z;
    (65. * w + 63. * n * n.dot(w)) / 32.
}

fn oblique() -> Ship {
    let speed = std::f64::consts::SQRT_2;
    let remote = assembly(Target::Remote, speed);
    let hull = remote.hull().clone();
    let model = rotor(
        hull.colliders.clone(),
        remote.members()[0].colliders.clone(),
        ZERO,
        (X + Z).normalize(),
        speed,
    );
    let stamp = model.stamp();
    let mut ship =
        Ship::mounted(hull, model.rig, stamp, &[(2, State { angle: 0., speed })]).unwrap();
    ship.begin(stamp).unwrap();
    ship.set_gravity(2, -9.81 * Z).unwrap();
    ship
}

#[test]
fn unselected_impacts_never_charge_oblique_spin_drift_to_the_bearing() {
    let mut ship = oblique();
    let mut loose = [brick(3, 9.5, 0.001), brick(4, 10.5, 0.003)];
    let mut bodies = [
        ship.hull().clone(),
        ship.members()[0].clone(),
        loose[0].clone(),
        loose[1].clone(),
    ];
    same(bodies[1].angular, X + Z);
    let mut driver = Driver::new();
    for (i, b) in bodies.iter().enumerate() {
        driver.add_body(b, if i < 2 { 0 } else { i }, None).unwrap();
    }
    driver.add_joint(
        &ship.rig.nodes[0],
        Command {
            drive: IDLE,
            ..ship.commands[0]
        },
        0,
    );
    let mut probe = Probe {
        driver,
        controls: vec![],
        passes: vec![],
    };
    let mut solver = SmallSteps::default();
    let audit = solver
        .step_jointed_audit(&mut BroadPhase::default(), &mut bodies, DT, &mut probe)
        .unwrap();
    let step = probe
        .driver
        .finish(&bodies, solver.impulses().to_vec(), 2)
        .unwrap();
    let (plain, _) = advance_mixed(
        std::slice::from_mut(&mut ship),
        &[(2, IDLE)],
        &mut loose,
        &mut BroadPhase::default(),
        false,
    )
    .unwrap();
    assert_eq!(plain.contacts, step.contacts);
    let axis = &step.axes[0];
    assert_eq!(plain.axes[0].state, axis.state);
    assert_eq!(plain.axes[0].bearing.angular, axis.bearing.angular);
    assert_eq!(
        plain.roots[0].on_root.angular,
        step.roots[0].on_root.angular
    );
    assert_eq!(probe.controls, [(0., H), (H, H), (2. * H, H), (3. * H, H)]);
    assert_eq!(energy(&probe.driver.axes[0]), [0.; 4]);
    assert_eq!(audit.substeps.len(), probe.passes.len() + 1);
    let mut previous = Load::ZERO;
    let mut root = Load::ZERO;
    let (mut free, mut drift, mut intrinsic) = (ZERO, ZERO, ZERO);
    let (mut axis_j, mut axis_l) = (ZERO, ZERO);
    let (mut root_j, mut root_l) = (ZERO, ZERO);
    let (mut direct_j, mut direct_l) = (ZERO, ZERO);
    let mut impacts = vec![];
    let mut failures = vec![];
    for (p, pair) in probe.passes.iter().zip(audit.substeps.windows(2)) {
        let s = &pair[0];
        assert_eq!((s.time, s.drift_dt), (p.time, p.drift));
        assert!(s.impact.is_none());
        let (a, b, c) = (s.incoming[1], s.before[1], s.solved[1]);
        let end = pair[1].incoming[1];
        assert_eq!((a.pose, b.pose), (c.pose, c.pose));
        let pivot = s.before[0].center;
        same(pivot, CARRIER * p.time);
        let initial = spin(a.pose.rotation, a.angular);
        let gyro = spin(a.pose.rotation, b.angular - a.angular);
        let reaction = spin(a.pose.rotation, b.angular - c.angular);
        let shift = spin(end.pose.rotation, c.angular) - spin(c.pose.rotation, c.angular);
        let j = 6. * (b.linear - c.linear);
        let l = reaction + (b.center - pivot).cross(j);
        if p.phase == Phase::Impact {
            assert!(!p.selected && !s.free[1].applied);
            same(gyro, ZERO);
            same(j, ZERO);
            same(l, ZERO);
            impacts.push((p.time, p.drift, shift));
        } else {
            assert!(p.selected && s.free[1].applied);
            let trial = initial - H * a.angular.cross(initial);
            same(gyro, trial.normalize() * initial.length() - initial);
            same(b.linear - a.linear, -9.81 * H * Z);
        }
        same(spin(a.pose.rotation, s.free[1].gyroscopic_angular), gyro);
        same(end.angular, c.angular);
        free += gyro;
        drift += shift;
        intrinsic += reaction;
        axis_j += j;
        axis_l += l;

        // 箱的动量差独立给出基座直接接收的载荷，与轴上传回的份额分开。
        let (mut external_j, mut external_l) = (ZERO, ZERO);
        for i in 2..4 {
            let (before, solved) = (s.before[i], s.solved[i]);
            let impulse = before.linear - solved.linear;
            external_j += impulse;
            external_l += before.center.cross(impulse) + (before.angular - solved.angular) / 96.;
        }
        assert!(p.impulses.iter().all(|c| c.first == 1 && c.second >= 3));
        direct_j += external_j;
        direct_l += external_l;
        root_j += external_j + j;
        root_l += external_l + l + pivot.cross(j);
        let measured_j = p.bearing.linear - previous.linear;
        let measured_l = p.bearing.angular - previous.angular;
        let transmitted_j = p.root.linear - root.linear - external_j;
        let transmitted_l = p.root.angular - root.angular - external_l - pivot.cross(transmitted_j);
        same(measured_j, j);
        same(transmitted_j, j);
        eprintln!(
            "oblique {:?} t={:.17e} dt={:.17e} selected={} gyro={gyro:?} drift={shift:?} expected={l:?} axis={measured_l:?} from_root={transmitted_l:?}",
            p.phase, p.time, p.drift, p.selected
        );
        if measured_l.distance(l) > 1e-8 || transmitted_l.distance(l) > 1e-8 {
            failures.push((p.phase, p.time, measured_l - l, transmitted_l - l));
        }
        previous = p.bearing;
        root = p.root;
    }
    assert_eq!(impacts.len(), 2);
    close(impacts[0].0, 0.001);
    close(impacts[0].1, 0.002);
    close(impacts[1].0, 0.003);
    assert!(impacts[0].2.y < -0.0039);
    let total = spin(bodies[1].pose.rotation, bodies[1].angular) - spin(DQuat::IDENTITY, X + Z);
    same(total, free + drift - intrinsic);
    let center = bodies[0].center();
    let published = &step.roots[0];
    same(published.external.linear, direct_j);
    same(
        published.external.angular,
        direct_l - center.cross(direct_j),
    );
    same(published.on_root.linear, root_j);
    same(axis.bearing.linear, axis_j);
    let axis_error = axis.bearing.angular - axis_l;
    let root_error = published.on_root.angular - (root_l - center.cross(root_j));
    eprintln!(
        "oblique end free={free:?} drift={drift:?} reaction={intrinsic:?} spin_change={total:?} axis_error={axis_error:?} root_error={root_error:?}"
    );
    assert!(
        failures.is_empty(),
        "phase, time, bearing error, root error = {failures:?}"
    );
    same(axis_error, ZERO);
    same(root_error, ZERO);
}
