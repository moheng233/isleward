use super::*;
use crate::solver::kernel::{
    ColliderBuilder, PhysicsPipeline, RigidBodyBuilder, State, Vector,
    dynamics::solver::reset_buffer,
    geometry::{contact_pair::NEW_CONTACT_BIT, persistence::Seed},
};
use std::cell::Cell;

#[test]
fn mixed_bias_pass_only_changes_the_selected_tangent_impulses() {
    use crate::solver::kernel::dynamics::solver::SolverVel;
    type V = <SimdReal as ScalarType>::Vector;
    let one = SimdReal::splat(1.);
    let zero = SimdReal::zero();
    let mut active = zero;
    active.replace(0, 1.);
    let mask = active.simd_gt(zero);
    let mut tangent = ContactConstraintTangentPart::<SimdReal> {
        r: [one, one, zero],
        impulse: TangentImpulse::new(one, zero),
        impulse_accumulator: Default::default(),
        rhs: [one, zero],
        rhs_wo_bias: [zero; 2],
        torque_dir1: Default::default(),
        torque_dir2: Default::default(),
        ii_torque_dir1: Default::default(),
        ii_torque_dir2: Default::default(),
    };
    let x = V::new(one, zero, zero);
    let y = V::new(zero, one, zero);
    let mut a = SolverVel::default();
    let mut b = SolverVel::default();
    tangent.solve([&x, &y], &x, &x, zero, Some(mask), [&mut a, &mut b]);
    for lane in 0..SIMD_WIDTH {
        let delta = if lane == 0 { -1. } else { 0. };
        assert_eq!(tangent.impulse[0].extract(lane), 1. + delta);
        assert_eq!(a.linear[0].extract(lane), delta);
        assert_eq!(b.linear[0].extract(lane), -delta);
    }
}

#[test]
fn sticking_extra_traction_does_not_survive_the_unbiased_pass() {
    type V = <SimdReal as ScalarType>::Vector;
    let bodies = SolverBodies {
        vels: &[Cell::default(), Cell::default()],
        poses: &[],
        flags: &[],
    };
    let mut chunks: Vec<ContactWithCoulombFriction<SimdReal>> = Vec::new();
    // 与岛求解器相同，约束块内仅有可按零初始化的数值和索引。
    unsafe { reset_buffer(&mut chunks, 1) };
    let c = &mut chunks[0];
    let one = SimdReal::splat(1.);
    let zero = SimdReal::zero();
    c.solver_vel1 = [0; SIMD_WIDTH];
    c.solver_vel2 = [1; SIMD_WIDTH];
    c.im1 = V::new(one, one, one);
    c.im2 = c.im1;
    c.dir1 = V::new(zero, zero, one);
    c.tangent1 = V::new(one, zero, zero);
    c.num_contacts = 1;
    c.limit = SimdReal::splat(crate::solver::FRICTION);
    c.sticking = one.simd_gt(zero);
    c.normal_part[0].impulse = one;
    c.tangent_part[0].r = [one + one, one + one, zero];
    c.tangent_part[0].rhs = [SimdReal::splat(-4.), zero];
    c.solve(&bodies, false, false);
    assert!(bodies.get_vel(0).linear.x > crate::solver::FRICTION);
    c.solve(&bodies, false, true);
    assert_eq!(bodies.get_vel(0).linear.x, crate::solver::FRICTION);
    assert_eq!(bodies.get_vel(0).linear, -bodies.get_vel(1).linear);
    c.normal_part[0].impulse = zero;
    c.solve(&bodies, false, false);
    assert_eq!(bodies.get_vel(0).linear, Vector::ZERO);
    assert_eq!(bodies.get_vel(1).linear, Vector::ZERO);
}

#[test]
fn only_penetrating_points_harden_over_the_contact_tolerance() {
    for (gap, expected) in [
        (0.001, 1.),
        (0., 0.75),
        (-0.00025, 0.875),
        (-0.0005, 1.),
        (-0.01, 1.),
    ] {
        let cfm = normal_cfm(
            SimdReal::splat(gap),
            SimdReal::splat(0.75),
            SimdReal::splat(2000.),
        );
        assert_eq!(cfm.extract(0), expected);
    }
}

#[test]
fn impacts_do_not_replay_the_last_kick_as_a_load() {
    let mut state = State::default();
    state.integration_parameters.dt = 1. / 240.;
    let mut shape = ColliderBuilder::cuboid(0.5, 0.5, 0.5).density(1.);
    shape.restitution = 0.5;
    state.insert(RigidBodyBuilder::fixed(), shape.clone());
    let (id, _) = state.insert(RigidBodyBuilder::dynamic().translation(Vector::Z), shape);
    PhysicsPipeline::new().step(&mut state, &());
    state.bodies[id].set_linvel(-Vector::Z, true);
    let bodies = SolverBodies {
        vels: &[Cell::default()],
        poses: &[Cell::default()],
        flags: &[Cell::default()],
    };
    bodies.copy_from(0, &state.bodies[id]);
    let (graph, store, _) = state.narrow_phase.solver_data();
    let mut refs = graph.buckets().flat_map(|(_, bucket)| bucket);
    let key = *refs.next().unwrap();
    assert!(refs.next().is_none());
    let mut lanes = [ContactRef::PADDING; SIMD_WIDTH];
    lanes[0] = key;
    let mut builders = Vec::new();
    let mut constraints = Vec::new();
    // 与 staged 解算器相同，数值约束和索引字段允许全零初始化。
    unsafe {
        reset_buffer(&mut builders, 1);
        reset_buffer(&mut constraints, 1);
    }
    let mut snapshots = Vec::new();
    for (step, (kick, j)) in [
        (true, 2.),
        (false, 0.),
        (false, 0.),
        (true, 0.),
        (false, 3.),
        (true, 0.),
    ]
    .into_iter()
    .enumerate()
    {
        // 整个夹具只有一个独占图槽；重组与写回之间不保留任何借用。
        let manifold = unsafe { store.get_mut(key) };
        let sc = &mut manifold.data.solver_contacts[0];
        let index = sc.contact_indices()[0] as usize;
        let point = &mut manifold.points[index].data;
        let seed = if step == 0 {
            Seed::default()
        } else {
            Seed::from_solved(point)
        };
        let (a, b) = (point.solver_dp1, point.solver_dp2);
        *point = seed.contact_data();
        (point.solver_dp1, point.solver_dp2) = (a, b);
        sc.contact_id[0] = index as u64 | if seed.loaded { 0 } else { NEW_CONTACT_BIT };
        let constraint = &mut constraints[0];
        ContactWithCoulombFrictionBuilder::generate(
            lanes,
            [&*manifold; SIMD_WIDTH],
            &bodies,
            &mut builders[0],
            constraint,
        );
        let bounce = builders[0].infos[0].restitution_seed.extract(0);
        constraint.num_contacts = 1;
        let normal = &mut constraint.normal_part[0];
        normal.impulse = SimdReal::splat(j);
        normal.impulse_accumulator = SimdReal::zero();
        constraint.writeback_impulses(&store, kick);
        let data = store.get(key).points[index].data;
        eprintln!(
            "{step} kick={kick} J={} W={} was={} loaded={} e½={bounce}",
            data.impulse,
            data.warmstart_impulse,
            store.get(key).data.solver_contacts[0].was_loaded(),
            data.loaded
        );
        assert_eq!(data.impulse, j);
        snapshots.push((data.loaded, data.warmstart_impulse, bounce));
    }
    assert_eq!(
        snapshots,
        [
            (true, 2., -0.5),
            (false, 0., 0.),
            (false, 0., -0.5),
            (false, 0., -0.5),
            (true, 0., -0.5),
            (false, 0., 0.)
        ]
    );
}
