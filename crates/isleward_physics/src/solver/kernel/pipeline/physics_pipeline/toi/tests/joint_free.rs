use super::*;

#[cfg(feature = "avbd")]
mod avbd;

fn child(w: &mut State, index: usize, extra: usize) -> RigidBodyHandle {
    let mut rb = RigidBodyBuilder::dynamic()
        .translation(4. * index as f64 * Vector::X)
        .linvel(Vector::new(index as f64 / 100., 0., 0.));
    rb.angvel = Vector::new(1., 2., 3.);
    rb.additional_solver_iterations = extra;
    w.insert(rb, ColliderBuilder::cuboid(0.2, 0.3, 0.4).density(1.))
        .0
}

fn axis(
    w: &mut State,
    a: RigidBodyHandle,
    b: RigidBodyHandle,
    mask: JointAxesMask,
) -> ImpulseJointHandle {
    w.impulse_joints.insert(a, b, GenericJoint::new(mask), true)
}

fn kick(w: &mut State, pipeline: &mut PhysicsPipeline, pass: &mut SolvedPass) {
    let mut clock = Clock {
        end: w.integration_parameters.dt,
        ..Clock::default()
    };
    assert!(pipeline.initial_due(w, &(), &mut clock).is_none());
    pass.begin(Phase::Kick, clock.window(clock.end));
    pipeline.build_islands_and_solve_velocity_constraints(w, Some((&SolveSelection::kick(), pass)));
}

fn fresh() -> SolvedPass {
    SolvedPass::new(Phase::Kick, Clock::default().window(0.))
}

#[test]
fn sparse_samples_are_shared_by_child_and_ignore_the_observation_mode() {
    let mut reference = None;
    for (threads, observe) in [(1, true), (1, false), (3, true), (3, false)] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let result = pool.install(|| {
            let (mut w, mut pipeline) = fixture();
            pipeline.set_diagnostics(observe, observe);
            w.gravity = -8. * Vector::Z;
            let parent = w.bodies.insert(RigidBodyBuilder::fixed());
            let parent2 = w.bodies.insert(RigidBodyBuilder::fixed());
            let mut pairs = Vec::new();
            for i in 0..521 {
                let h = child(&mut w, i, 0);
                let j = axis(&mut w, parent, h, JointAxesMask::ANG_X);
                pairs.push((h, j));
            }
            let shared = pairs[256].0;
            let other = axis(&mut w, parent2, shared, JointAxesMask::ANG_Y);
            let mut pass = fresh();
            kick(&mut w, &mut pipeline, &mut pass);
            assert_eq!(pass.free_slots.len(), pairs.len());
            assert_eq!(pass.free_values.len(), pairs.len());
            assert_eq!(
                pass.solved_joint_free(other, shared),
                pass.solved_joint_free(pairs[256].1, shared)
            );
            assert_eq!(pass.solved_joint_free(other, pairs[255].0), None);
            let observed: Vec<_> = pipeline.free_motion().map(|r| r.unwrap()).collect();
            assert_eq!(observed.is_empty(), !observe);
            let mut output = Vec::new();
            for (i, &(h, joint)) in pairs.iter().enumerate() {
                let free = pass.solved_joint_free(joint, h).unwrap();
                assert!(
                    (free.0 - Vector::new(i as f64 / 100., 0., -8. * w.integration_parameters.dt))
                        .length()
                        < 1e-13
                );
                assert_ne!(free.1, Vector::new(1., 2., 3.));
                assert_ne!(free.1, w.bodies[h].angvel());
                if observe {
                    let row = observed[w.bodies[h].ids.active_set_id as usize];
                    assert_eq!((row.0, row.2, row.3), (h, free.0, free.1));
                }
                output.push((free, w.bodies[h].linvel(), w.bodies[h].angvel()));
            }
            output
        });
        assert_eq!(reference.get_or_insert_with(|| result.clone()), &result);
    }
}

#[test]
fn contact_only_updates_leave_remote_joint_layout_and_impulses_alone() {
    let (mut w, mut pipeline) = fixture();
    let parent = w.bodies.insert(RigidBodyBuilder::fixed());
    let remote = child(&mut w, 3, 0);
    let axis = axis(&mut w, parent, remote, JointAxesMask::ANG_X);
    let shape = || ColliderBuilder::cuboid(0.5, 0.5, 0.5).density(1.);
    w.insert(RigidBodyBuilder::fixed(), shape());
    let (near, _) = w.insert(RigidBodyBuilder::dynamic().translation(Vector::Z), shape());
    let mut pass = fresh();
    kick(&mut w, &mut pipeline, &mut pass);
    let layout = |p: &PhysicsPipeline| {
        let set = &p.staged_solver.joint_constraints;
        (
            set.velocity_constraints.len(),
            set.simd_velocity_constraints.len(),
        )
    };
    let before = layout(&pipeline);
    assert_ne!(before, (0, 0));
    let spin = w.bodies[remote].angvel();
    let impulses = w.impulse_joints.get(axis).unwrap().impulses;
    assert_ne!(impulses[JointAxis::AngX as usize], 0.);
    w.bodies[near].set_linvel(-Vector::Z, true);
    let update = impulse(&mut w, &mut pipeline, vec![near]);
    assert!(!update.solved_joint(axis));
    assert_eq!(update.affected, [near]);
    assert_eq!(layout(&pipeline), before);
    assert_eq!(w.bodies[remote].angvel(), spin);
    assert_eq!(w.impulse_joints.get(axis).unwrap().impulses, impulses);
    kick(&mut w, &mut pipeline, &mut pass);
    assert!(pass.solved_joint(axis));
    assert!(pass.solved_joint_free(axis, remote).is_some());
}

#[test]
fn samples_follow_generation_and_never_survive_an_impact_or_empty_kick() {
    let (mut w, mut pipeline) = fixture();
    let parent = w.bodies.insert(RigidBodyBuilder::fixed());
    let a = child(&mut w, 0, 0);
    let b = child(&mut w, 1, 0);
    let mut pass = fresh();
    kick(&mut w, &mut pipeline, &mut pass);
    assert_eq!(pass.free_slots.capacity(), 0);
    assert_eq!(pass.free_values.capacity(), 0);
    let ja = axis(&mut w, parent, a, JointAxesMask::ANG_X);
    let jb = axis(&mut w, parent, b, JointAxesMask::ANG_X);
    kick(&mut w, &mut pipeline, &mut pass);
    assert_eq!(pass.solved_joint_free(ja, a).unwrap().0.x, 0.);
    assert_eq!(pass.solved_joint_free(jb, b).unwrap().0.x, 0.01);
    let hit = impulse(&mut w, &mut pipeline, vec![a]);
    assert!(hit.solved_joint(ja));
    assert_eq!(hit.solved_joint_free(ja, a), None);
    assert!(!hit.solved_joint(jb));
    w.remove_body(a);
    let c = child(&mut w, 2, 0);
    let jc = axis(&mut w, parent, c, JointAxesMask::ANG_Y);
    assert_ne!(a, c);
    assert_ne!(ja, jc);
    assert_eq!(pass.solved_joint_free(ja, c), None);
    kick(&mut w, &mut pipeline, &mut pass);
    assert!(!pass.solved_joint(ja));
    assert_eq!(pass.solved_joint_free(ja, a), None);
    assert_eq!(pass.solved_joint_free(jc, a), None);
    assert_eq!(pass.solved_joint_free(jc, c).unwrap().0.x, 0.02);
    assert_eq!(pass.solved_joint_free(jb, b).unwrap().0.x, 0.01);
    for h in [jc, jb] {
        w.impulse_joints.remove(h, true).unwrap();
    }
    kick(&mut w, &mut pipeline, &mut pass);
    assert!(pass.free_values.is_empty());
    assert_eq!(pass.solved_joint_free(jb, b), None);
}

#[test]
fn only_dynamic_single_substep_children_have_one_free_velocity() {
    let (mut w, mut pipeline) = fixture();
    pipeline.set_diagnostics(false, false);
    let parent = w.bodies.insert(RigidBodyBuilder::fixed());
    let a = child(&mut w, 0, 1);
    let b = child(&mut w, 1, 0);
    let c = child(&mut w, 2, 0);
    let ja = axis(&mut w, parent, a, JointAxesMask::ANG_X);
    let jb = axis(&mut w, parent, b, JointAxesMask::ANG_X);
    let jc = axis(&mut w, c, parent, JointAxesMask::ANG_X);
    let mut pass = fresh();
    kick(&mut w, &mut pipeline, &mut pass);
    assert!(pass.solved_joint(ja) && pass.solved_joint(jb) && pass.solved_joint(jc));
    assert_eq!(pass.solved_joint_free(ja, a), None);
    assert!(pass.solved_joint_free(jb, b).is_some());
    assert_eq!(pass.solved_joint_free(jc, parent), None);
    w.integration_parameters.num_solver_iterations = 2;
    kick(&mut w, &mut pipeline, &mut pass);
    assert!(pass.solved_joint(jb));
    assert_eq!(pass.solved_joint_free(jb, b), None);
}
