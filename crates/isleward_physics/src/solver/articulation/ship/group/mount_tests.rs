use super::super::geometry_tests::{IDLE, compiled, disk, rotor};
use super::*;
use crate::solver::{audit::StepAudit, revolute::State};
use glam::DVec3;

fn audited_step<G: BodyGeometry>(ship: &Ship<G>) -> (GroupStep<G>, ContactStep, StepAudit) {
    let mut solver = SmallSteps::default();
    let mut broad = BroadPhase::default();
    let mut driver = Driver::new();
    let mut bodies = [ship.hull().clone(), ship.members()[0].clone()];
    let Phase::Ready { kicks, .. } = &ship.phase else {
        panic!("expected a prepared ship");
    };
    for (slot, body) in bodies.iter().enumerate() {
        driver.add_body(body, 0, kicks.get(slot)).unwrap();
    }
    validate_mount(&solver, ship, &bodies, &mut driver).unwrap();
    driver.add_joint(&ship.rig.nodes[0], ship.commands[0], 0);
    let audit = solver
        .step_jointed_audit(&mut broad, &mut bodies, DT, &mut driver)
        .unwrap();
    let frame = solver.contact_frame(&mut broad, &bodies, DT);
    let step = driver
        .finish(&bodies, solver.impulses().to_vec(), 2)
        .unwrap();
    (step, frame, audit)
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
    let (step, frame, audit) = audited_step(&ship);
    assert!(frame.final_contacts.is_empty() && step.contacts.is_empty());
    let (end, steps) = audit.substeps.split_last().unwrap();
    assert_eq!((end.time, end.external_dt), (DT, 0.));
    assert_eq!(steps.len(), 4);
    for (i, pass) in steps.iter().enumerate() {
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
