use super::*;
use crate::solver::kernel::dynamics::solver::solver_contact_graph::ContactRef;
use crate::solver::kernel::{
    ColliderBuilder, GenericJoint, JointAxesMask, JointAxis, PhysicsPipeline, RigidBodyBuilder,
    Vector,
};

mod crossing;
mod history;
mod joint_free;
mod mount;
mod onset;
mod pivot;

fn fixture() -> (State, PhysicsPipeline) {
    let mut w = State::default();
    let p = &mut w.integration_parameters;
    p.dt = 1. / 240.;
    p.num_solver_iterations = 1;
    p.num_internal_pgs_iterations = 12;
    p.num_internal_stabilization_iterations = 12;
    p.contact_recycling = false;
    p.contact_clustering = false;
    let mut pipeline = PhysicsPipeline::new();
    pipeline.set_diagnostics(true, true);
    (w, pipeline)
}

fn impulse(
    w: &mut State,
    pipeline: &mut PhysicsPipeline,
    roots: Vec<RigidBodyHandle>,
) -> SolvedPass {
    let selection = SolveSelection {
        phase: Phase::Impact,
        roots,
    };
    let mut pass = SolvedPass::new(
        Phase::Impact,
        Window {
            time: 0.,
            external_dt: 0.,
            drift_dt: 0.,
        },
    );
    pipeline.build_islands_and_solve_velocity_constraints(w, Some((&selection, &mut pass)));
    check_full_graph(w, pipeline, &selection);
    assert_eq!(pipeline.warm_rows(), 0);
    assert_eq!(pipeline.free_motion().count(), 0);
    let seeds: Vec<_> = pipeline.seeds().collect();
    assert_eq!(seeds.len(), pass.rows.len());
    for ((edge, ordinal, point, n, t), row) in seeds.into_iter().zip(&pass.rows) {
        assert_eq!((edge, ordinal, point), (row.edge, row.ordinal, row.point));
        assert_eq!((n, t), (0., Vector::ZERO));
    }
    pass
}

fn check_full_graph(w: &mut State, pipeline: &PhysicsPipeline, selection: &SolveSelection) {
    let active = w.islands.island(w.islands.awake_island.unwrap()).bodies();
    let (graph, store, _) = w.narrow_phase.solver_data();
    let joints = w.impulse_joints.joints_mut();
    let mut groups = Components::new(active.iter().map(|&h| w.bodies[h].is_dynamic()));
    let contacts = || {
        graph.buckets().flat_map(|(color, refs)| {
            refs.iter()
                .copied()
                .filter(|&id| touching(store.get(id)))
                .map(move |id| (color, id))
        })
    };
    for (_, id) in contacts() {
        groups.connect(store.get(id).data.solver_body_ids);
    }
    let passive_rows = || {
        pipeline
            .joint_constraint_indices
            .iter()
            .copied()
            .filter(|&i| passive(&joints[i].weight))
    };
    for i in passive_rows() {
        groups.connect(joints[i].weight.solver_body_ids);
    }
    let selected = groups.select(
        selection
            .roots()
            .iter()
            .map(|&h| w.bodies[h].ids.active_set_id),
    );
    let accepts = |ids: [u32; 2]| {
        ids.into_iter()
            .any(|i| i != u32::MAX && selected[i as usize])
    };
    let update = &pipeline.update;
    assert!(
        update.outputs().iter().copied().eq(selected
            .iter()
            .enumerate()
            .filter_map(|(i, &on)| on.then_some(i as u32)))
    );
    let actual = update
        .graph
        .buckets()
        .flat_map(|(color, refs)| refs.iter().map(move |&id| (color, id)));
    assert!(actual.eq(contacts().filter(|&(_, id)| accepts(store.get(id).data.solver_body_ids))));
    assert!(
        update
            .joints
            .iter()
            .copied()
            .eq(passive_rows().filter(|&i| accepts(joints[i].weight.solver_body_ids)))
    );
}

#[test]
fn sparse_updates_read_the_platform_without_propagating_to_its_other_stacks() {
    let offset = 0.25 * Vector::Z;
    let stationary = impact_on_platform(Vector::ZERO);
    let moving = impact_on_platform(offset);
    for ((v, w), (translated, spin)) in stationary.into_iter().zip(moving) {
        assert!(translated.distance(v + offset) < 1e-10);
        assert!(spin.distance(w) < 1e-10);
    }
}

fn impact_on_platform(offset: Vector) -> Vec<(Vector, Vector)> {
    use crate::solver::kernel::RigidBodyType;
    let (mut w, mut pipeline) = fixture();
    let (deck, _) = w.insert(
        RigidBodyBuilder::new(RigidBodyType::KinematicVelocityBased),
        ColliderBuilder::cuboid(520., 1., 0.5),
    );
    let stacks: Vec<_> = (0..256)
        .map(|i| {
            [1., 2.].map(|z| {
                w.insert(
                    RigidBodyBuilder::dynamic().translation(Vector::new(2. * i as f64, 0., z)),
                    ColliderBuilder::cuboid(0.5, 0.5, 0.5).density(1.),
                )
                .0
            })
        })
        .collect();
    pipeline.step(&mut w, &());
    let mut result = Vec::new();
    w.bodies[deck].set_linvel(offset, true);
    for h in stacks.iter().flatten() {
        w.bodies[*h].set_linvel(offset, true);
    }
    for i in [255, 0, 128, 255] {
        let [bottom, top] = stacks[i];
        let remote = stacks[255 - i][0];
        let before = w.bodies[remote].linvel();
        w.bodies[top].set_linvel(offset - Vector::Z, true);
        let pass = impulse(&mut w, &mut pipeline, vec![top, top]);
        assert_eq!(pipeline.update.inputs().len(), 3);
        assert_eq!(pass.affected.len(), 2);
        assert_eq!(pass.rows.len(), 8);
        for h in [bottom, top] {
            assert!(pass.affected.contains(&h));
            if i == 0 {
                assert!(w.bodies[h].linvel().distance(offset) < 1e-8);
            }
            result.push((w.bodies[h].linvel(), w.bodies[h].angvel()));
        }
        assert_eq!(w.bodies[deck].linvel(), offset);
        assert_eq!(w.bodies[remote].linvel(), before);
        assert!(
            pipeline
                .point_delta(w.bodies[remote].ids.active_set_id, Vector::ZERO)
                .is_err()
        );
    }
    result
}

#[test]
fn an_impact_pass_writes_only_selected_rows_and_never_turns_the_hit_into_a_warm_seed() {
    for (workers, count, budget) in [(1, 1, 12), (3, 257, 12), (1, 1, 133), (3, 257, 137)] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        pool.install(|| {
            let (mut w, mut pipeline) = fixture();
            w.insert(
                RigidBodyBuilder::fixed(),
                ColliderBuilder::cuboid(2. * count as f64 + 2., 1., 0.5),
            );
            let mut handles = Vec::new();
            for i in 0..=count {
                let pose = Vector::new(2. * i as f64, 0., 1.);
                let b = RigidBodyBuilder::dynamic().translation(pose);
                handles.push(
                    w.insert(b, ColliderBuilder::cuboid(0.5, 0.5, 0.5).density(1.))
                        .0,
                );
            }
            pipeline.step(&mut w, &());
            w.integration_parameters
                .num_internal_stabilization_iterations = budget;
            let mut poses = Vec::new();
            for &h in &handles {
                let b = &mut w.bodies[h];
                b.set_linvel(-4. * Vector::Z, true);
                b.add_force(200. * Vector::Z, true);
                b.forces
                    .compute_effective_force_and_torque(Vector::ZERO, b.mprops.effective_mass());
                poses.push(*b.position());
            }
            let pass = impulse(&mut w, &mut pipeline, handles[..count].to_vec());
            let diagnostics = &pipeline.staged_solver.diagnostics;
            assert_eq!(diagnostics.workers(), workers);
            let (biased, executed) = diagnostics.iterations().unwrap().unwrap();
            assert_eq!(biased, 0);
            assert!(pass.skipped_iterations > 0);
            assert!(pass.skipped_iterations.is_multiple_of(8));
            assert_eq!(executed + pass.skipped_iterations, budget.max(128));
            assert_eq!(pass.affected.len(), count);
            assert_eq!(pass.rows.len(), 4 * count);
            let (_, store, _) = w.narrow_phase.solver_data();
            let mut sum = 0.;
            for row in &pass.rows {
                assert!(pass.solved(row.edge, row.ordinal));
                let m = store.get(ContactRef {
                    edge: row.edge as u32,
                    manifold: row.ordinal as u32,
                });
                let data = m.points[row.point as usize].data;
                sum += data.impulse;
                assert_eq!(data.loaded, data.impulse > 0.);
                assert_eq!(data.warmstart_impulse, 0.);
                assert_eq!(data.warmstart_tangent_world, Vector::ZERO);
            }
            assert!((sum - 4. * count as f64).abs() < 1e-8);
            for (i, &h) in handles.iter().enumerate() {
                let b = &w.bodies[h];
                let expected = if i < count {
                    Vector::ZERO
                } else {
                    -4. * Vector::Z
                };
                assert!((b.linvel() - expected).length() < 1e-10);
                assert!(b.angvel().length() < 1e-10);
                assert_eq!(b.position(), &poses[i]);
            }
        });
    }
}

#[test]
fn a_delta_between_two_advances_does_not_reuse_seeds_or_charge_a_second_force() {
    let (mut w, mut pipeline) = fixture();
    let shape = || ColliderBuilder::cuboid(0.5, 0.5, 0.5).density(1.);
    w.insert(RigidBodyBuilder::fixed(), shape());
    let (h, _) = w.insert(RigidBodyBuilder::dynamic().translation(Vector::Z), shape());
    pipeline.step(&mut w, &());
    w.bodies[h].add_force(-24. * Vector::Z, true);
    let dt = w.integration_parameters.dt;
    let mut pass = SolvedPass::new(Phase::Kick, Clock::default().window(dt));
    for budget in [40, 12] {
        w.integration_parameters
            .num_internal_stabilization_iterations = budget;
        pass.begin(Phase::Kick, Clock::default().window(dt));
        pipeline.build_islands_and_solve_velocity_constraints(
            &mut w,
            Some((&SolveSelection::kick(), &mut pass)),
        );
        let (biased, done) = pipeline.iterations().unwrap().unwrap();
        assert_eq!((biased, done + pass.skipped_iterations), (12, budget));
        assert_eq!(pass.skipped_iterations != 0, budget == 40);
        assert_eq!(pipeline.free_motion().count(), 1);
        assert_eq!(pass.rows.len(), 4);
        let pose = *w.bodies[h].position();
        w.bodies[h].set_linvel(2. * Vector::Z, true);
        pass = impulse(&mut w, &mut pipeline, vec![h]);
        assert_eq!(w.bodies[h].linvel(), 2. * Vector::Z);
        assert_eq!(w.bodies[h].position(), &pose);
        w.bodies[h].set_linvel(Vector::ZERO, true);
    }
}

#[test]
fn a_coupled_train_keeps_the_full_unbiased_budget_while_impulses_propagate() {
    let (mut w, mut pipeline) = fixture();
    let handles: Vec<_> = (0..24)
        .map(|i| {
            w.insert(
                RigidBodyBuilder::dynamic().translation(i as f64 * Vector::X),
                ColliderBuilder::cuboid(0.5, 0.5, 0.5).density(1.),
            )
            .0
        })
        .collect();
    pipeline.step(&mut w, &());
    w.bodies[handles[0]].set_linvel(6. * Vector::X, true);
    let pass = impulse(&mut w, &mut pipeline, vec![handles[0]]);
    assert_eq!(pass.affected.len(), handles.len());
    assert_eq!(pass.skipped_iterations, 0);
    assert_eq!(
        pipeline.staged_solver.diagnostics.iterations().unwrap(),
        Some((0, 128))
    );
    let speed = |i: usize| w.bodies[handles[i]].linvel().x;
    assert!(speed(0) > speed(23) && speed(23) > 0.);
    let momentum = (0..handles.len()).map(speed).sum::<f64>();
    assert!((momentum - 6.).abs() < 1e-10);
}

#[test]
fn impact_transmits_through_locked_axes_without_reapplying_the_motor() {
    let (mut w, mut pipeline) = fixture();
    let shape = || ColliderBuilder::cuboid(0.5, 0.5, 0.5).density(1.);
    let (a, _) = w.insert(RigidBodyBuilder::dynamic(), shape());
    let (b, _) = w.insert(RigidBodyBuilder::dynamic(), shape());
    let mut axis = GenericJoint::new(JointAxesMask::LOCKED_REVOLUTE_AXES);
    axis.set_contacts_enabled(false);
    let handle = w.impulse_joints.insert(a, b, axis, true);
    pipeline.step(&mut w, &());
    let joint = &mut w.impulse_joints.get_mut(handle, false).unwrap().data;
    joint.set_motor_velocity(JointAxis::AngX, 1., 1.);
    joint.set_motor_max_force(JointAxis::AngX, 100.);
    let motor = joint.motor(JointAxis::AngX).copied().unwrap();
    w.bodies[a].set_linvel(10. * Vector::X, true);
    let pass = impulse(&mut w, &mut pipeline, vec![a]);
    assert!(pass.solved_joint(handle));
    assert_eq!(pass.affected.len(), 2);
    assert!(pass.rows.is_empty());
    for h in [a, b] {
        assert!((w.bodies[h].linvel() - 5. * Vector::X).length() < 1e-8);
        assert_eq!(w.bodies[h].angvel(), Vector::ZERO);
    }
    let joint = w.impulse_joints.get(handle).unwrap();
    assert_eq!(joint.data.motor(JointAxis::AngX), Some(&motor));
    assert!((joint.impulses[0].abs() - 5.).abs() < 1e-8);
}

#[test]
fn passive_wide_rows_preserve_the_motor_and_the_full_graph_coloring() {
    let (mut w, mut pipeline) = fixture();
    let mut axis = GenericJoint::new(JointAxesMask::LOCKED_REVOLUTE_AXES);
    axis.set_contacts_enabled(false);
    axis.set_motor_velocity(JointAxis::AngX, 1., 1.);
    let pairs: Vec<_> = (0..65)
        .map(|i| {
            let mut body = || {
                w.insert(
                    RigidBodyBuilder::dynamic().translation(Vector::X * (i as f64 * 3.)),
                    ColliderBuilder::cuboid(0.5, 0.5, 0.5).density(1.),
                )
                .0
            };
            let (a, b) = (body(), body());
            (a, b, w.impulse_joints.insert(a, b, axis, true))
        })
        .collect();
    pipeline.step(&mut w, &());
    for &(a, b, id) in &pairs {
        let joint = w.impulse_joints.get_mut(id, false).unwrap();
        joint.solver_color = u8::MAX;
        joint.data.motors[JointAxis::AngX as usize].impulse = 0.125;
        w.bodies[a].set_linvel(Vector::X * 6., true);
        for h in [a, b] {
            w.bodies[h].set_angvel(Vector::ZERO, true);
        }
    }
    let pass = impulse(&mut w, &mut pipeline, pairs.iter().map(|p| p.0).collect());
    for (a, b, id) in pairs {
        assert!(pass.solved_joint(id));
        let joint = w.impulse_joints.get(id).unwrap();
        assert_eq!(joint.solver_color, u8::MAX);
        assert_eq!(joint.data.motor(JointAxis::AngX).unwrap().impulse, 0.125);
        for h in [a, b] {
            assert!((w.bodies[h].linvel() - 3. * Vector::X).length() < 1e-8);
            assert_eq!(w.bodies[h].angvel(), Vector::ZERO);
        }
    }
}

#[test]
fn a_motor_only_link_never_recounts_a_remote_locked_axis() {
    let (mut w, mut pipeline) = fixture();
    let [a, b, c, d] = [0., 0., 10., 10.].map(|x| {
        w.insert(
            RigidBodyBuilder::dynamic().translation(Vector::X * x),
            ColliderBuilder::cuboid(0.5, 0.5, 0.5).density(1.),
        )
        .0
    });
    let mut axis = GenericJoint::new(JointAxesMask::LOCKED_REVOLUTE_AXES);
    axis.set_contacts_enabled(false);
    let near = w.impulse_joints.insert(a, b, axis, true);
    let far = w.impulse_joints.insert(c, d, axis, true);
    let mut motor = GenericJoint::new(JointAxesMask::empty());
    motor.set_motor_velocity(JointAxis::AngX, 0., 1.);
    let bridge = w.impulse_joints.insert(b, c, motor, true);
    pipeline.step(&mut w, &());
    w.bodies[c].set_linvel(6. * Vector::X, true);
    let first = impulse(&mut w, &mut pipeline, vec![c]);
    assert_eq!(first.affected.len(), 2);
    assert!(first.solved_joint(far) && !first.solved_joint(near) && !first.solved_joint(bridge));
    let previous = w.impulse_joints.get(far).unwrap().impulses;
    assert!((previous[0].abs() - 3.).abs() < 1e-8);
    let untouched = [c, d].map(|h| w.bodies[h].linvel());
    let mut pass = first;
    for incoming in [4., -3.] {
        w.bodies[a].set_linvel(incoming * Vector::X, true);
        pass = impulse(&mut w, &mut pipeline, vec![a]);
        assert_eq!(pass.affected.len(), 2);
        assert!(pass.solved_joint(near));
        assert!(!pass.solved_joint(far) && !pass.solved_joint(bridge));
        assert_eq!(w.impulse_joints.get(far).unwrap().impulses, previous);
        assert_eq!([c, d].map(|h| w.bodies[h].linvel()), untouched);
        pass.begin(Phase::Kick, pass.window);
        assert!(!pass.solved_joint(near));
    }
    pass.window.external_dt = w.integration_parameters.dt;
    pipeline.build_islands_and_solve_velocity_constraints(
        &mut w,
        Some((&SolveSelection::kick(), &mut pass)),
    );
    assert!(pass.solved_joint(near) && pass.solved_joint(far) && pass.solved_joint(bridge));
}

#[test]
fn only_shared_writable_motion_joins_an_impact() {
    let mut groups = Components::new([true, true, true, false, true, true, true].into_iter());
    for pair in [
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 5],
        [0, 1],
        [0, u32::MAX],
        [6, u32::MAX],
    ] {
        groups.connect(pair);
    }
    assert_eq!(
        groups.select([0, 6].into_iter()),
        [true, true, true, false, false, false, true]
    );
}

#[test]
fn unresolved_intervals_are_rechecked_without_advancing_the_solver_clock() {
    let mut clock = Clock {
        time: 5.,
        end: 9.,
        ..Default::default()
    };
    let mut pass = SolvedPass::new(Phase::Kick, clock.window(4.));
    let mut intervals = Vec::new();
    let drift = clock
        .search(pass.window, |window, _, _| {
            intervals.push((window.time, window.drift_dt));
            match intervals.len() {
                1 => Frontier::Refine {
                    safe: 5.,
                    upper: 9.,
                },
                2 => Frontier::Refine {
                    safe: 6.,
                    upper: 6.5,
                },
                _ => Frontier::Clear,
            }
        })
        .unwrap();
    assert_eq!(intervals, [(5., 4.), (5., 2.), (6., 0.5), (6.5, 2.5)]);
    assert_eq!(clock.time, 5.);
    clock.accept(&mut pass.window, drift);
    assert_eq!(clock.time, 9.);
    assert_eq!(
        pass.window,
        Window {
            time: 5.,
            external_dt: 4.,
            drift_dt: 4.
        }
    );
}

#[test]
fn impact_at_endpoint_has_no_second_drift() {
    let mut clock = Clock {
        time: 2.,
        end: 2.,
        ..Default::default()
    };
    let mut pass = SolvedPass::new(Phase::Impact, clock.window(0.));
    let drift = clock
        .search(pass.window, |_, _, _| panic!("empty interval"))
        .unwrap();
    clock.accept(&mut pass.window, drift);
    assert_eq!(
        pass.window,
        Window {
            time: 2.,
            external_dt: 0.,
            drift_dt: 0.
        }
    );
}

#[test]
fn rechecks_reach_the_exact_slice_end_after_rounding_and_adjacent_refinements() {
    let end = 0.01;
    for start in [0.002161111111111111_f64, 0.0021666666666666666] {
        assert_ne!(start + (end - start), end);
        let mut clock = Clock {
            time: start,
            end,
            ..Default::default()
        };
        let mut pass = SolvedPass::new(Phase::Impact, clock.window(0.));
        let mut cursor = start;
        let mut count = 0;
        let drift = clock
            .search(pass.window, |w, _, _| {
                assert_eq!(w.time, cursor);
                let right = w.time + w.drift_dt;
                assert!(cursor < right && right <= end);
                count += 1;
                if count == 1 {
                    return Frontier::Refine {
                        safe: cursor,
                        upper: cursor.next_up(),
                    };
                }
                if count == 2 {
                    assert_eq!(right, start.next_up());
                }
                cursor = right;
                Frontier::Clear
            })
            .unwrap();
        assert_eq!(cursor, end);
        assert_eq!(clock.time, start);
        clock.accept(&mut pass.window, drift);
        assert_eq!(clock.time, end);
        assert_eq!(pass.window.drift_dt, end - start);
    }
}

#[test]
fn invalid_frontier_after_a_safe_prefix_does_not_publish_time() {
    let mut clock = Clock {
        time: 1.,
        end: 3.,
        ..Clock::default()
    };
    let window = clock.window(2.);
    let err = clock.search(window, |w, _, _| {
        if w.time == 1. {
            Frontier::Refine {
                safe: 2.,
                upper: 2.5,
            }
        } else {
            Frontier::Hit { at: 3. }
        }
    });
    assert!(matches!(err, Err(e) if e.contains("invalid CCD frontier")));
    assert_eq!(clock.time, 1.);
    let drift = clock.search(window, |_, _, _| Frontier::Clear).unwrap();
    assert_eq!(drift.through, 3.);
    assert_eq!(clock.time, 1.);
}
