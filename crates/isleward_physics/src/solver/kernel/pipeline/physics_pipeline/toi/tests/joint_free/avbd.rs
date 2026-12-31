use super::*;

fn pair(
    w: &mut State,
    mut joint: GenericJoint,
) -> (RigidBodyHandle, RigidBodyHandle, ImpulseJointHandle) {
    w.gravity = Vector::ZERO;
    let mut body = |x| {
        w.insert(
            RigidBodyBuilder::dynamic().translation(Vector::X * x),
            ColliderBuilder::cuboid(0.5, 0.5, 0.5).density(1.),
        )
        .0
    };
    let (a, b) = (body(-1.), body(1.));
    joint.set_contacts_enabled(false);
    let handle = w.impulse_joints.insert(a, b, joint, true);
    (a, b, handle)
}

fn hinge() -> GenericJoint {
    let mut joint = GenericJoint::new(JointAxesMask::LOCKED_REVOLUTE_AXES);
    joint.local_frame1.translation = Vector::X;
    joint.local_frame2.translation = -Vector::X;
    joint
}

#[test]
fn impact_crosses_a_contact_and_a_joint_without_touching_a_remote_motor() {
    let (mut w, mut pipeline) = fixture();
    let (a, b, id) = pair(&mut w, hinge());
    let collider = || ColliderBuilder::cuboid(0.5, 0.5, 0.5).density(1.);
    let (incoming, _) = w.insert(
        RigidBodyBuilder::dynamic().translation(-2. * Vector::X),
        collider(),
    );
    let fixed = w
        .bodies
        .insert(RigidBodyBuilder::fixed().translation(10. * Vector::X));
    let (remote, _) = w.insert(
        RigidBodyBuilder::dynamic().translation(12. * Vector::X),
        collider(),
    );
    let mut driven = hinge();
    driven
        .set_motor_velocity(JointAxis::AngX, 2., 1e6)
        .set_motor_max_force(JointAxis::AngX, 12.);
    let other = w.impulse_joints.insert(fixed, remote, driven, true);
    kick(&mut w, &mut pipeline, &mut fresh());
    let before = w.bodies[remote].angvel();
    let receipt = w.impulse_joints.get(other).unwrap().data;
    assert!(before.x > 0.);
    w.bodies[incoming].set_linvel(6. * Vector::X, true);
    let hit = impulse(&mut w, &mut pipeline, vec![incoming]);
    assert_eq!(hit.affected.len(), 3);
    assert_eq!(hit.rows.len(), 4);
    assert!(hit.solved_joint(id) && !hit.solved_joint(other));
    assert_eq!(w.bodies[remote].angvel(), before);
    assert_eq!(w.impulse_joints.get(other).unwrap().data, receipt);
    let mut momentum = Vector::ZERO;
    for h in [a, b, incoming] {
        let speed = w.bodies[h].linvel();
        assert!((speed - 2. * Vector::X).length() < 1e-8, "{speed:?}");
        momentum += speed;
    }
    assert!((momentum - 6. * Vector::X).length() < 1e-13);
}

#[test]
fn mismatched_anchors_transfer_momentum_at_one_world_pivot() {
    let (mut w, mut pipeline) = fixture();
    let mut joint = hinge();
    joint.local_frame1.translation += Vector::X * 0.125;
    let (a, b, id) = pair(&mut w, joint);
    kick(&mut w, &mut pipeline, &mut fresh());
    assert_eq!(w.bodies[a].linvel(), Vector::ZERO);
    assert_eq!(w.bodies[b].linvel(), Vector::ZERO);
    w.bodies[a].set_linvel(3. * Vector::Y, true);
    let pass = impulse(&mut w, &mut pipeline, vec![a]);
    assert_eq!(pass.affected.len(), 2);
    assert!(pass.solved_joint(id));
    let [first, second] = [a, b].map(|h| &w.bodies[h]);
    let angular = |body: &crate::solver::kernel::dynamics::RigidBody| {
        body.center_of_mass().cross(body.linvel()) + body.angvel() / 6.
    };
    assert!((first.linvel() + second.linvel() - 3. * Vector::Y).length() < 1e-13);
    assert!((angular(first) + angular(second) + 3. * Vector::Z).length() < 1e-13);
    let pivot = 0.0625 * Vector::X;
    let speed = |body: &crate::solver::kernel::dynamics::RigidBody| {
        body.linvel() + body.angvel().cross(pivot - body.center_of_mass())
    };
    assert!((speed(first) - speed(second)).length() < 1e-8);
    assert!((first.angvel() - second.angvel()).length() < 1e-8);
}

#[test]
fn impact_does_not_replay_the_motor_or_change_its_kick_receipt() {
    let (mut w, mut pipeline) = fixture();
    let mut joint = hinge();
    joint
        .set_motor_velocity(JointAxis::AngX, 10., 1e6)
        .set_motor_max_force(JointAxis::AngX, 12.);
    let (a, b, id) = pair(&mut w, joint);
    let mut pass = fresh();
    kick(&mut w, &mut pipeline, &mut pass);
    assert_eq!(
        pass.solved_joint_free(id, b),
        Some((Vector::ZERO, Vector::ZERO))
    );
    let motor = *w
        .impulse_joints
        .get(id)
        .unwrap()
        .data
        .motor(JointAxis::AngX)
        .unwrap();
    assert_eq!(motor.impulse, -12. * w.integration_parameters.dt);
    w.bodies[a].set_linvel(10. * Vector::X, true);
    let hit = impulse(&mut w, &mut pipeline, vec![a]);
    assert_eq!(hit.solved_joint_free(id, b), None);
    assert!(hit.rows.is_empty());
    assert!(hit.solved_joint(id));
    for (h, sign) in [(a, 1.), (b, -1.)] {
        assert!((w.bodies[h].linvel() - 5. * Vector::X).length() < 1e-8);
        assert!((w.bodies[h].angvel() - sign * 6. * motor.impulse * Vector::X).length() < 1e-13);
    }
    let edge = w.impulse_joints.get(id).unwrap();
    assert_eq!(edge.data.motor(JointAxis::AngX), Some(&motor));
    assert!((edge.impulses[0].abs() - 5.).abs() < 1e-8);
}

#[test]
fn stop_opposes_a_powered_axis_but_releases_on_reversal() {
    for sign in [-1., 1.] {
        let (mut w, mut pipeline) = fixture();
        let mut joint = hinge();
        joint.set_limits(JointAxis::AngX, [-0.5, 0.]);
        joint
            .set_motor_velocity(JointAxis::AngX, 10. * sign, 1e6)
            .set_motor_max_force(JointAxis::AngX, 12.);
        let (a, b, id) = pair(&mut w, joint);
        kick(&mut w, &mut pipeline, &mut fresh());
        let edge = &w.impulse_joints.get(id).unwrap().data;
        let motor = edge.motor(JointAxis::AngX).unwrap().impulse;
        let stop = edge.limits(JointAxis::AngX).unwrap().impulse;
        assert_eq!(motor, -sign * 12. * w.integration_parameters.dt);
        let speed = (w.bodies[b].angvel() - w.bodies[a].angvel()).x;
        if sign > 0. {
            assert!((stop + motor).abs() < 1e-9, "stop={stop} motor={motor}");
            assert!(speed.abs() < 1e-8, "{speed}");
        } else {
            assert_eq!(stop, 0.);
            assert!((speed + 12. * motor).abs() < 1e-13);
        }
    }
}
