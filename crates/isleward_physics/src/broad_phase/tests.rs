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
fn resweeping_a_subset_visits_exactly_the_invalidated_pairs_once() {
    let mut bodies = [
        body(1, 0.),
        body(2, 1.),
        body(3, 2.),
        body(4, 4.),
        body(5, 10.),
    ];
    bodies[0].prescribed = true;
    bodies[1].colliders = Arc::from([cube(-0.5), cube(0.8)]);
    bodies[2].sleeping = true;
    bodies[3].linear = -200. * DVec3::X;
    bodies[4].colliders = Arc::from([cube(-10.), cube(-6.)]);
    let mut phase = BroadPhase::default();
    for dt in [0., DT] {
        let mut full = Vec::new();
        phase.for_each_contact_pair(&bodies, dt, |pair, _, _| full.push(pair));
        assert!(full.len() > 3);
        for mask in 1..16 {
            let mut active: Vec<_> = (0..5).map(|i| (mask << 1) & (1 << i) != 0).collect();
            let expected: Vec<_> = full
                .iter()
                .copied()
                .filter(|p| active[p.a] || active[p.b])
                .collect();
            let mut found = Vec::new();
            phase.visit_active(&mut active, |pair, _, _| {
                found.push(pair);
                false
            });
            found.sort_unstable();
            assert_eq!(found, expected, "mask={mask} dt={dt}");
        }
    }
}

#[test]
fn surface_views_follow_geometry_not_body_id_and_preserve_query_indices() {
    use crate::{CELL, geometry::Geometry};
    use glam::IVec3;
    use voxel::{Symbol, VoxelModel};

    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for x in -4..4 {
        for y in -2..2 {
            edit.set(IVec3::new(x, y, 0), Symbol::cube(1)).unwrap();
        }
    }
    edit.publish();
    let full = Geometry::compile(&model.snapshot(), None, |_| 1000.);
    let mut edit = model.begin_edit();
    edit.set(IVec3::ZERO, Symbol::AIR).unwrap();
    edit.publish();
    let open = Geometry::compile(&model.snapshot(), Some(&full), |_| 1000.);
    let first = full.collision_tree(std::iter::empty());
    let second = open.collision_tree(std::iter::empty());
    assert_eq!(first.colliders().len(), 4);
    assert_eq!(first.surface().colliders().len(), 1);
    let saved = first.surface().colliders().clone();
    let mut bodies = [body(1, 0.), body(2, 0.)];
    bodies[0].prescribed = true;
    let pin = Collider::cuboid(DVec3::splat(0.25 * CELL), DVec3::splat(0.75 * CELL));
    bodies[1].colliders = Arc::from([pin.clone()]);
    let mut phase = BroadPhase::default();
    for (local, expected) in [(&first, 1), (&second, 0), (&first, 1)] {
        phase.set_local(1, Some(local.clone()));
        bodies[0].colliders = local.colliders().clone();
        let mut hits = 0;
        phase.for_each_contact_pair(&bodies, DT, |_, _, _| hits += 1);
        assert_eq!(hits, expected);
        let query = phase.query_pairs();
        assert_eq!(query.len(), expected);
        if expected != 0 {
            assert_eq!(query[0].ca, 3);
            assert!(Arc::ptr_eq(&saved, phase.local(0).surface().colliders()));
        }
    }
    let plate = Collider::cuboid(DVec3::new(-1., -1., CELL), DVec3::new(1., 1., CELL + 0.003));
    let mixed = first.with_parts(std::iter::once(plate.clone()));
    assert_eq!(mixed.colliders()[4], plate);
    assert_eq!(mixed.surface().colliders()[1], plate);
    assert!(Arc::ptr_eq(&saved, first.surface().colliders()));
}

#[test]
fn joined_parts_keep_metric_endpoints_and_leave_real_gaps_open() {
    let plate = |a, b| Collider::cuboid(DVec3::new(a, 0., 0.), DVec3::new(b, 2., 0.003));
    let tiles = [plate(-0.91, 0.04), plate(0.04, 0.51), plate(0.510001, 0.8)];
    for base in [LocalTree::default(), LocalTree::new(Arc::from([cube(2.)]))] {
        let floor = base.with_parts(tiles.iter().cloned());
        let start = base.colliders().len();
        assert_eq!(&floor.colliders()[start..], &tiles);
        assert_eq!(
            &floor.surface().colliders()[start..],
            &[plate(-0.91, 0.51), tiles[2].clone()]
        );
    }
}

#[test]
fn sparse_joins_and_attached_parts_query_like_a_fresh_surface_tree() {
    use std::sync::OnceLock;
    let mut raw: Vec<_> = (0..1024).map(|i| cube(3. * i as f64)).collect();
    raw.push(cube(-1.));
    raw[0].min.x = -0.;
    raw.push(cube(301.));
    raw.reverse();
    let source: Arc<[_]> = raw.into();
    let blocks: Vec<_> = (0..1024).map(|_| OnceLock::new()).collect();
    for tree in [
        LocalTree::new(source.clone()),
        LocalTree::from_blocks(source.clone(), |b| &blocks[(b.x + 1) as usize]),
    ] {
        let mut expected: Vec<_> = (0..1024).map(|i| cube(3. * i as f64)).collect();
        expected[0].min.x = -1.;
        expected[100].max.x = 302.;
        let part = cube(-5.);
        let joined = tree.with_parts(std::iter::once(part.clone()));
        expected.push(part);
        let view = joined.surface();
        assert_eq!(view.colliders().as_ref(), &expected);
        let solved: Vec<_> = joined.debug_colliders(1026).collect();
        assert_eq!(solved.len(), view.colliders().len());
        assert_eq!(solved.iter().filter(|(_, part)| *part).count(), 1);
        let fresh = LocalTree::new(expected.into());
        for x in [-5., -0.9, 0.1, 1.5, 301.8, 303., 3069.] {
            let query = Aabb::from(&cube(x));
            let mut actual = vec![];
            let mut wanted = vec![];
            view.ordered(query, 0, &mut actual);
            fresh.ordered(query, 0, &mut wanted);
            assert_eq!(actual, wanted, "x={x}");
        }
        let mut a = body(1, 0.);
        a.colliders = joined.colliders().clone();
        let mut b = body(2, 0.);
        b.colliders = [-5., -0.9, 0.1, 301.8, 303., 3069.].map(cube).into();
        b.angular = DVec3::Y * 0.01;
        let mut bodies = [a, b];
        let mut phase = BroadPhase::default();
        phase.set_local(1, Some(joined));
        let mut actual = Vec::new();
        phase.for_each_contact_pair(&bodies, DT, |p, _, _| actual.push(p));
        bodies[0].colliders = fresh.colliders().clone();
        assert_eq!(actual, BroadPhase::default().pairs(&bodies, DT));
        assert_eq!(tree.colliders().len(), 1026);
    }
}

#[test]
fn surface_colliders_keep_part_source_after_part_merging() {
    let joined = LocalTree::new(Arc::from([cube(0.)])).with_parts([cube(1.), cube(2.)].into_iter());
    let solved: Vec<_> = joined.debug_colliders(1).collect();
    assert_eq!(solved.iter().filter(|(_, part)| *part).count(), 1);

    let direct = LocalTree::new(Arc::from([cube(0.), cube(4.)]));
    let solved: Vec<_> = direct.debug_colliders(1).collect();
    assert_eq!(solved.iter().filter(|(_, part)| *part).count(), 1);
}

#[test]
fn sparse_ramp_edits_keep_swept_and_local_queries_in_sync() {
    use crate::{CELL, geometry::cell_colliders};
    use glam::IVec3;
    use voxel::{Shape, Symbol};

    let base: Vec<_> = (0..1024).map(|i| cube(4. + i as f64 * 3.)).collect();
    let ramp = |y| {
        let s = Symbol::from_geometry(Shape::RampUpXPos as u8, 1);
        cell_colliders(IVec3::new(0, y, 0), s).pop().unwrap()
    };
    let mut whole = ramp(0);
    whole.max.y = CELL * 2.;
    for p in &mut Arc::make_mut(whole.hull.as_mut().unwrap()).vertices {
        p.y *= 2.;
    }
    let mut probe = body(2, 0.);
    probe.angular = DVec3::Y * 0.25;
    probe.linear = -DVec3::X * 6.;
    let pin = |x| {
        let lo = DVec3::new(x, 1.5 * CELL, CELL * 0.25);
        Collider::cuboid(lo, lo + DVec3::splat(0.01))
    };
    probe.colliders = Arc::from([pin(0.02), pin(0.2), pin(4.5), pin(103.5)]);
    let mut phase = BroadPhase::default();
    for installed in [false, true, false, true] {
        let mut deck = body(1, 0.);
        deck.prescribed = true;
        let mut parts = base.clone();
        let mut expected = base.clone();
        if installed {
            parts.extend([ramp(0), ramp(1)]);
            parts.reverse();
            expected.insert(0, whole.clone());
        }
        deck.colliders = parts.into();
        let mut bodies = [deck, probe.clone()];
        let mut found = Vec::new();
        phase.for_each_contact_pair(&bodies, DT, |pair, _, _| found.push(pair));
        let view = phase.local(0).surface();
        assert_eq!(view.colliders().len(), expected.len());
        assert_eq!(view.any(Aabb::from(&pin(0.02)), |_| true), installed);
        assert!(view.any(Aabb::from(&pin(103.5)), |_| true));
        assert_eq!(found.iter().any(|p| p.cb == 1), installed);
        bodies[0].colliders = expected.into();
        assert_eq!(found, BroadPhase::default().pairs(&bodies, DT));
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
    let mut phase = BroadPhase::bp2();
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
fn changing_the_pivot_invalidates_a_rotational_separation() {
    let mut bodies = [body(1, 0.), body(2, 1.05)];
    let mut phase = BroadPhase::default();
    bodies[0].angular = DVec3::Z;
    bodies[0].mass.center = DVec3::X * 12.;
    assert!(12. - 11. * DT.cos() < 1.05);
    assert!(phase.pairs(&bodies, DT).is_empty());
    assert_eq!(phase.stats().pruned_roots, 1);
    bodies[0].mass.center = DVec3::Y * 12.;
    let corner = bodies[0].project(DVec3::ZERO, DT).point(DVec3::X);
    assert!(corner.x > 1.05 && (0.0..1.).contains(&corner.y));
    assert_eq!(phase.pairs(&bodies, DT).len(), 1);
    assert_eq!(phase.stats().local_builds, 0);
    assert_eq!(phase.stats().reinserts, 0);
    bodies[0].mass.center = DVec3::X * 12.;
    assert!(phase.pairs(&bodies, DT).is_empty());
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
    assert!(phase.pairs(&[] as &[Body], DT).is_empty());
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
    assert_eq!(step.contact_queries, step.sweep_queries);
}
