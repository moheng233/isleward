use super::*;
use crate::{Collider, DT, Mass, Pose};
use glam::DQuat;

fn cube(x: f64) -> Collider {
    Collider::cuboid(DVec3::X * x, DVec3::X * x + DVec3::ONE)
}

fn body(id: u64, x: f64) -> Body {
    Body {
        id,
        pose: Pose {
            translation: DVec3::X * x,
            ..Pose::IDENTITY
        },
        linear: DVec3::ZERO,
        angular: DVec3::ZERO,
        mass: Mass::cuboid(DVec3::ZERO, DVec3::ONE, 1.),
        colliders: Arc::from([cube(0.)]),
        prescribed: false,
        sleeping: false,
        gravity: DVec3::ZERO,
    }
}

#[test]
fn sparse_compounds_prune_whole_blocks_and_large_part_keeps_its_far_end() {
    let mut a = body(9, 0.);
    let mut b = body(2, 0.);
    let voxels = LocalTree::new((0..4096).map(|i| cube(i as f64 * 4.)).collect());
    let long = Collider::cuboid(DVec3::X * -512., DVec3::ONE);
    let local = voxels.with_parts(std::iter::once(long));
    a.colliders = local.colliders().clone();
    b.colliders = (0..4096)
        .map(|i| cube(i as f64 * 4. + 2.))
        .chain([cube(-512.)])
        .collect();
    let mut phase = BroadPhase::default();
    phase.set_local(a.id, Some(local));
    let bodies = [a, b];
    let expected = [Pair {
        a: 0,
        b: 1,
        ca: 4096,
        cb: 4096,
    }];
    assert_eq!(phase.pairs_linear(&bodies, DT), expected);
    assert_eq!(phase.stats().inserts, 0);
    assert_eq!(phase.stats().root_tests, 1);
    assert_eq!(phase.stats().local_builds, 1);
    assert_eq!(phase.query_pairs(), expected);
    assert_eq!(phase.stats().inserts, 2);
    assert_eq!(phase.pairs(&bodies, 0.), expected);
    assert_eq!(phase.stats().local_builds, 0);
    assert!(phase.stats().leaf_tests < 4096 * 4);
    assert!(phase.stats().local_node_tests < 4096 * 32);
    assert!(phase.pairs(&bodies[..1], DT).is_empty());
    assert_eq!((phase.stats().root_tests, phase.stats().leaf_tests), (0, 0));
}

#[test]
fn tight_sweeps_are_refreshed_inside_fat_boxes_and_after_center_changes() {
    let mut bodies = [body(1, 0.), body(2, 1.05)];
    let mut phase = BroadPhase::default();
    assert!(phase.pairs(&bodies, 0.).is_empty());
    bodies[0].linear = DVec3::X * 6.;
    assert_eq!(phase.pairs(&bodies, DT).len(), 1);
    assert_eq!(phase.stats().reinserts, 0);
    assert!(phase.pairs(&bodies, DT / 3.).is_empty());
    bodies[0].linear = DVec3::ZERO;
    bodies[0].angular = DVec3::Z;
    assert!(phase.pairs(&bodies, DT).is_empty());
    let radius = phase.orbital_radius(0, bodies[0].mass.center);
    bodies[0].mass.center = DVec3::X * 12.;
    assert_eq!(phase.pairs(&bodies, DT).len(), 1);
    assert!(phase.orbital_radius(0, bodies[0].mass.center) > 10. * radius);
    assert_eq!(phase.stats().local_builds, 0);
    assert_eq!(phase.stats().reinserts, 1);
    bodies[0].prescribed = true;
    assert!(phase.pairs(&bodies, DT).is_empty());
    bodies[1].pose.translation = DVec3::X;
    bodies[1].sleeping = true;
    assert_eq!(phase.pairs(&bodies, DT).len(), 1);
    bodies[1].prescribed = true;
    assert!(phase.pairs(&bodies, DT).is_empty());
    assert_eq!(phase.stats().world_node_tests, 0);
}

#[test]
fn transient_short_intervals_keep_the_sweep_but_an_abandoned_sweep_expires() {
    let mut phase = BroadPhase::default();
    let mut bodies: Vec<_> = (0..256)
        .map(|i| {
            let mut b = body(i, (i % 16) as f64 * 2. - 15.);
            b.pose.translation.y = (i / 16) as f64 * 2. - 15.;
            b.linear = -b.pose.translation / DT;
            b
        })
        .collect();
    phase.sync(&bodies, DT);
    for _ in 0..8 {
        for time in [0., DT / 8., 0., DT] {
            phase.sync(&bodies, time);
            assert_eq!(phase.stats().reinserts, 0);
        }
    }
    for b in &mut bodies {
        b.linear = DVec3::ZERO;
    }
    for pass in 1..=5 {
        assert!(phase.pairs(&bodies, DT).is_empty());
        let stats = phase.stats();
        assert_eq!(stats.reinserts, if pass == 4 { bodies.len() } else { 0 });
        if pass >= 4 {
            assert_eq!(stats.root_tests, 0);
            assert!(stats.world_node_tests < 16 * bodies.len());
        }
    }
}

#[test]
fn reordering_does_not_rebuild_and_same_id_replacement_is_not_an_alias() {
    let mut bodies = [body(42, 0.), body(2, 1.), body(3, 10.)];
    let old = LocalTree::new(bodies[0].colliders.clone());
    let mut phase = BroadPhase::default();
    phase.set_local(42, Some(old));
    assert_eq!(phase.pairs(&bodies, DT).len(), 1);
    bodies.reverse();
    assert_eq!(
        phase.pairs(&bodies, DT),
        [Pair {
            a: 1,
            b: 2,
            ca: 0,
            cb: 0
        }]
    );
    let s = phase.stats();
    assert_eq!(
        (s.local_builds, s.inserts, s.reinserts, s.removals),
        (0, 0, 0, 0)
    );
    Arc::make_mut(&mut bodies[2].colliders)[0] = cube(10.);
    assert_eq!(
        phase.pairs(&bodies, DT),
        [Pair {
            a: 0,
            b: 2,
            ca: 0,
            cb: 0
        }]
    );
    assert_eq!(phase.stats().local_builds, 1);
    assert!(phase.pairs(&[], DT).is_empty());
    assert_eq!(phase.stats().removals, 3);
    assert_eq!(phase.pairs(&bodies, 0.).len(), 1);
    assert_eq!(phase.stats().inserts, 3);
}

#[test]
fn swept_parent_contains_each_original_leaf_at_large_coordinates() {
    let mut b = body(1, 0.);
    b.mass.center = DVec3::new(-2.0e7, 1., -1.);
    b.angular = DVec3::new(0., 0.1, 31.415);
    b.linear = DVec3::new(80., -1., 3.);
    let offset = DVec3::new(2.0e7, -5.0e7, 6.0e7);
    let shapes: Vec<_> = (0..128)
        .map(|i| {
            let min = offset + DVec3::new(i as f64, -1., i as f64 * 0.025);
            Aabb {
                min,
                max: min + DVec3::splat(0.125),
            }
        })
        .collect();
    let parent = shapes.iter().copied().reduce(Aabb::union).unwrap();
    for turn in 0..64 {
        b.pose.rotation = DQuat::from_rotation_y(turn as f64 * 0.098);
        b.pose.translation = -(b.pose.rotation * offset);
        for dt in [0., DT / 13., DT] {
            let sweep = Sweep::new(&b, b.linear, dt);
            let root = sweep.node(parent);
            for &shape in &shapes {
                assert!(root.contains(sweep.leaf(shape)));
            }
        }
    }
}

#[test]
fn contact_feedback_can_create_a_new_pair_during_the_remainder() {
    let mut bodies = [body(1, -1.2), body(2, 0.), body(3, 1.2)];
    bodies[0].linear = DVec3::X * 8.;
    bodies[2].prescribed = true;
    let mut phase = BroadPhase::default();
    assert_eq!(
        phase.pairs(&bodies, 0.1),
        [Pair {
            a: 0,
            b: 1,
            ca: 0,
            cb: 0
        }]
    );
    let contacts = phase.step_with_diagnostics(&mut bodies, 0.1).unwrap();
    assert!(contacts.iter().any(|c| c.first == 2 && c.second == 3));
    let step = phase.step_stats();
    assert!(step.sweep_queries >= 3);
    assert_eq!(step.contact_queries, step.sweep_queries + 1);
}
