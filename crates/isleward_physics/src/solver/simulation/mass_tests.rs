use super::*;
use crate::{Body, CELL, geometry::Geometry};
use glam::IVec3;
use std::sync::Arc;
use voxel::{MaterialId, StateId, Symbol, VoxelModel};

fn voxel_body(state: StateId) -> Body {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.set(IVec3::ZERO, Symbol::new(state, MaterialId(1)))
        .unwrap();
    edit.publish();
    let geometry = Geometry::compile(&model.snapshot(), None, |_| 1000.);
    Body {
        id: 1,
        pose: Pose {
            translation: DVec3::new(2., -1., 3.),
            rotation: DQuat::from_scaled_axis(DVec3::new(0.7, -1.2, 0.4)),
        },
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        mass: geometry.mass(),
        colliders: geometry.colliders().into(),
        prescribed: false,
        sleeping: false,
        gravity: DVec3::ZERO,
    }
}

fn assert_mass(actual: r::MassProperties, expected: Mass) {
    let tensor = DMat3::from_cols_array(&actual.reconstruct_inertia_matrix().to_cols_array());
    let scale = expected.inertia.diagonal().max_element();
    assert!((actual.mass() - expected.kg).abs() <= 4. * f64::EPSILON * expected.kg);
    assert!(vec3(actual.local_com).abs_diff_eq(expected.center, 4. * f64::EPSILON));
    assert!(
        tensor.abs_diff_eq(expected.inertia, 128. * f64::EPSILON * scale),
        "expected {:?}, got {tensor:?}",
        expected.inertia
    );
}

#[test]
fn all_voxel_tensors_drive_rotated_off_center_impulses() {
    let mut sim = Simulation::new(SmallStepConfig::default());
    for state in (0..=u8::MAX)
        .filter_map(StateId::from_u8)
        .filter(|s| *s != StateId::AIR)
    {
        let b = voxel_body(state);
        if state.as_u8() == 6 {
            let ixz = -b.mass.kg * CELL.powi(2) / 36.;
            assert!((b.mass.inertia.z_axis.x - ixz).abs() <= 16. * f64::EPSILON * ixz.abs());
        }
        assert_mass(mass_properties(b.mass), b.mass);
        sim.sync(std::slice::from_ref(&b), &()).unwrap();
        let rb = &mut sim.world.bodies[sim.order[0]];
        assert_mass(rb.mprops.local_mprops, b.mass);
        assert!(vec3(rb.center_of_mass()).abs_diff_eq(b.center(), 1e-14));
        let rotation = DMat3::from_quat(b.pose.rotation);
        let world_inertia = rotation * b.mass.inertia * rotation.transpose();
        let point = b.center() + DVec3::new(0.5, -0.125, 0.25);
        let impulse = DVec3::new(-0.3, 0.1, 0.7);
        rb.apply_impulse_at_point(vector(impulse), vector(point), true);
        let moment = (point - b.center()).cross(impulse);
        let residual = (world_inertia * vec3(rb.angvel()) - moment).length();
        assert!(
            residual <= 128. * f64::EPSILON * moment.length(),
            "{state:?}: {residual:e}"
        );
    }
}

#[test]
fn arbitrary_axes_preserve_distinct_repeated_and_nearly_repeated_moments() {
    for moments in [
        DVec3::splat(2.),
        DVec3::new(2., 2., 3.),
        DVec3::new(2., 2. + 1e-10, 3.),
        DVec3::new(3., 2., 2. + 1e-13),
        DVec3::new(3., 2., 1.5),
    ] {
        for i in 0..32 {
            let axis = DVec3::new(0.4, -0.7, 0.25 * f64::from(i));
            let r = DMat3::from_quat(DQuat::from_scaled_axis(axis));
            let mass = Mass {
                kg: 7.,
                center: DVec3::new(-1., 0.2, 0.3),
                inertia: r * DMat3::from_diagonal(moments) * r.transpose(),
            };
            assert_mass(mass_properties(mass), mass);
        }
    }
}

#[test]
fn reordering_reshaping_and_loading_preserve_the_bound_body() {
    let ramp = voxel_body(StateId::from_u8(6).unwrap());
    let mut other = ramp.clone();
    other.id = 2;
    other.pose.translation.x += 10.;
    let original = ramp.colliders.clone();
    let offset = Collider::cuboid(DVec3::splat(-3.), -DVec3::ONE);
    let mut bodies = [ramp, other];
    let mut sim = Simulation::new(SmallStepConfig::default());
    sim.sync(&bodies, &()).unwrap();
    let handle = sim.order[0];
    let initial = sim.world.bodies[handle].mprops.local_mprops;
    let mut slot = 0;
    for geometry in [
        Arc::from([offset.clone()]),
        Arc::from([offset, original[0].clone()]),
        Arc::from([]),
        original,
    ] {
        sim.world.bodies[handle].sleep();
        bodies[slot].sleeping = true;
        bodies.reverse();
        slot = 1 - slot;
        sim.sync(&bodies, &()).unwrap();
        assert_eq!(sim.order[slot], handle);
        assert!(sim.world.bodies[handle].is_sleeping());

        bodies[slot].colliders = geometry;
        sim.sync(&bodies, &()).unwrap();
        let rb = &sim.world.bodies[handle];
        assert!(!rb.is_sleeping());
        assert_eq!(rb.mprops.local_mprops, initial);
        assert_mass(rb.mprops.local_mprops, bodies[slot].mass);
    }
    sim.world.bodies[handle].sleep();
    let load = Mass::cuboid(-DVec3::ONE, DVec3::new(1., 2., 3.), 7.);
    bodies[slot].mass = bodies[slot].mass.combined(load);
    sim.sync(&bodies, &()).unwrap();
    let rb = &sim.world.bodies[handle];
    assert!(!rb.is_sleeping());
    assert_mass(rb.mprops.local_mprops, bodies[slot].mass);
    assert!(vec3(rb.center_of_mass()).abs_diff_eq(bodies[slot].center(), 1e-14));
}

#[test]
fn spinning_ramp_keeps_its_momentum_norm_across_shape_changes() {
    let mut body = voxel_body(StateId::from_u8(6).unwrap());
    let mass = body.mass;
    let center = body.center();
    let spin = DVec3::new(0.5, 1.5, -0.7);
    body.angular = spin;
    let momentum = |b: &Body| {
        let r = DMat3::from_quat(b.pose.rotation);
        r * mass.inertia * r.transpose() * b.angular
    };
    let initial = momentum(&body).length();
    let mut sim = Simulation::new(SmallStepConfig::default());
    for i in 1..=8 {
        let min = DVec3::X * (f64::from(i) * CELL);
        body.colliders = [Collider::cuboid(min, min + DVec3::splat(CELL))].into();
        sim.advance(
            std::slice::from_mut(&mut body),
            1. / 60.,
            &mut (),
            &mut Report::Off,
        )
        .unwrap();
        let rb = &sim.world.bodies[sim.order[0]];
        assert_mass(rb.mprops.local_mprops, mass);
        assert!(body.center().abs_diff_eq(center, 1e-13));
        let angular_momentum = momentum(&body);
        assert!((angular_momentum.length() - initial).abs() <= 1e-12 * initial);
        let angular = rb.mprops.effective_world_inv_inertia * vector(angular_momentum);
        assert!(vec3(angular).abs_diff_eq(body.angular, 1e-13));
    }
    assert!(body.angular.distance(spin) > 1e-3);
}

#[test]
fn offset_massless_colliders_are_neutral_on_attach_and_rebuild() {
    let mut world = r::State::default();
    let handle = world.bodies.insert(r::RigidBodyBuilder::dynamic());
    let input = mass_properties(voxel_body(StateId::from_u8(6).unwrap()).mass);
    world.bodies[handle].set_additional_mass_properties(input, true);
    world.bodies[handle].recompute_mass_properties_from_colliders(&world.colliders);
    let offset = r::Pose::from_parts(
        r::Vector::new(-2., 4., 1.),
        r::Rotation::from_rotation_x(0.5),
    );
    let shape = r::ColliderBuilder::cuboid(1., 1., 1.)
        .position(offset)
        .density(0.);
    let mut explicit = shape.clone();
    explicit.mass_properties = r::MassProperties::new(r::Vector::X, 0., r::Vector::ZERO).into();
    for collider in [shape, explicit] {
        world
            .colliders
            .insert_with_parent(collider, handle, &mut world.bodies);
        let rb = &mut world.bodies[handle];
        assert_eq!(rb.mprops.local_mprops, input);
        rb.recompute_mass_properties_from_colliders(&world.colliders);
        assert_eq!(rb.mprops.local_mprops, input);
        assert!(rb.mprops.max_extent() > 4.);
    }
}

#[test]
fn nonzero_collider_mass_and_independent_inertia_still_accumulate() {
    let mut world = r::State::default();
    let handle = world.bodies.insert(r::RigidBodyBuilder::dynamic());
    let extra = Mass::cuboid(-DVec3::ONE, DVec3::ONE, 3.);
    world.bodies[handle].set_additional_mass_properties(mass_properties(extra), true);
    let half = DVec3::new(0.5, 1., 1.5);
    let center = DVec3::X * 3.;
    let shape = r::ColliderBuilder::cuboid(half.x, half.y, half.z)
        .position(r::Pose::from_translation(vector(center)))
        .density(2.);
    world
        .colliders
        .insert_with_parent(shape, handle, &mut world.bodies);
    let mut expected = extra.combined(Mass::cuboid(center - half, center + half, 12.));
    world.bodies[handle].recompute_mass_properties_from_colliders(&world.colliders);
    assert_mass(world.bodies[handle].mprops.local_mprops, expected);

    let mut point = r::ColliderBuilder::ball(0.1);
    point.mass_properties = r::MassProperties::new(r::Vector::NEG_X, 1., r::Vector::ZERO).into();
    world
        .colliders
        .insert_with_parent(point, handle, &mut world.bodies);
    expected = expected.combined(Mass {
        kg: 1.,
        center: DVec3::NEG_X,
        inertia: DMat3::ZERO,
    });
    assert_mass(world.bodies[handle].mprops.local_mprops, expected);

    let mut rotor = r::ColliderBuilder::ball(0.1);
    rotor.mass_properties = r::MassProperties::new(r::Vector::ZERO, 0., r::Vector::ONE).into();
    world
        .colliders
        .insert_with_parent(rotor, handle, &mut world.bodies);
    expected.inertia += DMat3::IDENTITY;
    let rb = &mut world.bodies[handle];
    assert_mass(rb.mprops.local_mprops, expected);
    rb.recompute_mass_properties_from_colliders(&world.colliders);
    assert_mass(rb.mprops.local_mprops, expected);
}
