use super::*;
use crate::{DT, Mass};
use bootstarp_tasks::{TaskLimits, TaskScheduler};

fn stack(kg: f64, scale: f64, offset: f64, yaw: f64, drop: f64) -> [Body; 3] {
    let size = DVec3::new(0.5, 0.375, 0.375);
    let cuboid = |id, half: DVec3, mass, z| {
        let mut b = body(id, DVec3::Z * z, mass, -9.81 * DVec3::Z);
        b.colliders = [Collider::cuboid(-half, half)].into();
        b.mass = Mass::cuboid(-half, half, mass.max(1.));
        b
    };
    let mut floor = cuboid(1, DVec3::new(10., 10., 0.5), 0., -0.5);
    floor.gravity = DVec3::ZERO;
    let base = cuboid(2, size, 100., size.z);
    let mut top = cuboid(
        3,
        size * DVec3::new(scale, scale, 1.),
        kg,
        3. * size.z + drop,
    );
    top.pose.translation.x = offset;
    top.pose.rotation = DQuat::from_rotation_z(yaw);
    [floor, base, top]
}

#[test]
fn heavy_loads_stay_supported_across_offset_and_rotated_footprints() {
    for (kg, scale, offset, yaw, drop, reverse) in [
        (100_000., 1., 0., 0., 0., false),
        (100_000., 0.4, 0.13, 0., 0.25, true),
        (100_000., 0.75, 0.05, 0.3, 0., true),
        (10_000., 1., 0., 0.37, 0.25, false),
    ] {
        let mut scene = stack(kg, scale, offset, yaw, drop);
        let mut broad = BroadPhase::default();
        for tick in 1..=180 {
            if reverse {
                scene.reverse();
            }
            broad.step(&mut scene, DT).unwrap();
            if reverse {
                scene.reverse();
            }
            for pair in scene.windows(2) {
                let (a, b) = (&pair[0], &pair[1]);
                let intrusion =
                    simulation::contact_depth(a.pose, &a.colliders[0], b.pose, &b.colliders[0]);
                assert!(intrusion < 0.002, "{tick} {kg} {yaw} {intrusion}");
            }
            assert!(scene[1].center().z > 0.37 && scene[2].center().z > 1.12);
        }
        assert!(scene[1].sleeping && scene[2].sleeping);
        assert!((scene[2].center().z - 1.125).abs() < 0.002);
        broad.step(&mut scene[1..], DT).unwrap();
        assert!(scene[1..].iter().all(|b| b.linear.z < -0.1));
    }
}

#[test]
fn opposed_contacts_write_back_friction_and_momentum_in_mixed_lanes() {
    let run = |workers| {
        let scheduler = TaskScheduler::new(TaskLimits {
            workers,
            background_workers: 0,
            ..Default::default()
        })
        .unwrap();
        let mut broad = BroadPhase::default();
        broad.set_executor(Some(scheduler.executor()));
        let mut scene = Vec::new();
        for i in 0..13 {
            let kg = if i % 2 == 0 { 100_000. } else { 100. };
            let mut pile = stack(kg, 0.7, 0.05, 0., 0.);
            pile[2].linear = 0.13 * DVec3::X - 0.4 * DVec3::Z;
            for mut b in pile {
                b.id += 3 * i;
                b.pose.translation.x += 24. * i as f64;
                scene.push(b);
            }
        }
        let old = scene.clone();
        let audit = broad.step_with_audit(&mut scene, DT).unwrap();
        let mut impulses = vec![DVec3::ZERO; scene.len()];
        let mut friction = 0.;
        for row in audit.substeps.iter().flat_map(|s| &s.rows) {
            let c = row.net;
            let change = c.normal * c.normal_impulse + c.friction_impulse;
            impulses[c.first as usize - 1] -= change;
            impulses[c.second as usize - 1] += change;
            assert!(c.normal_impulse >= 0.);
            assert!(c.friction_impulse.length() <= FRICTION * c.normal_impulse + 1e-9);
            friction += c.friction_impulse.length();
        }
        assert!(friction > 0.);
        for (i, b) in scene.iter().enumerate().filter(|(_, b)| !b.prescribed) {
            let expected = old[i].linear + b.gravity * DT + impulses[i] / b.mass.kg;
            assert!(
                expected.distance(b.linear) < 1e-9,
                "{i} {expected:?} {:?}",
                b.linear
            );
        }
        scene
            .into_iter()
            .map(|b| (b.linear, b.angular))
            .collect::<Vec<_>>()
    };
    assert_eq!(run(1), run(3));
}
