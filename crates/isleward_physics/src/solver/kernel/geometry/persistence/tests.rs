use super::*;
use crate::{
    CELL, Collider, DT,
    broad_phase::LocalTree,
    geometry::{
        Geometry,
        boundary::{Generation, GridKey, Raw, Revision, SourceKey, View},
        contact::{Exclusion, Housing, PairView, Response, Site, Witness},
        patch,
    },
};
use glam::IVec3;
use voxel::{Symbol, VoxelModel};

mod bridge;

#[test]
fn no_load_from_an_unbound_manifold_a_pending_seed_or_a_reused_pair() {
    use crate::solver::kernel::{
        dynamics::solver::solver_contact_graph::GraphPos,
        geometry::{Contact, ContactPair, SolverContact},
    };
    use parry3d_f64::shape::PackedFeatureId;
    let c = Collider::cuboid(-DVec3::ONE, DVec3::ONE);
    let sides = [View::One(&c); 2];
    let mut pair = ContactPair::default();
    let mut m = ContactManifold::new();
    m.local_n1 = Vector::Z;
    m.local_n2 = -Vector::Z;
    m.points.push(Contact::new(
        Vector::Z,
        -Vector::Z,
        PackedFeatureId::UNKNOWN,
        PackedFeatureId::UNKNOWN,
        0.,
    ));
    m.points[0].data = ContactData {
        loaded: true,
        impulse: 4.,
        warmstart_impulse: 2.,
        ..Default::default()
    };
    m.data.solver_contacts.push(SolverContact {
        contact_id: [0],
        anchor1: Vector::Z,
        anchor2: -Vector::Z,
        dist: 0.,
        tangent_velocity: Vector::ZERO,
        padding: Default::default(),
    });
    pair.contacts.manifolds.edit(|ms| ms.push(m));
    let mut rows = vec![solved(row(DVec3::ZERO, DVec3::ZERO), 7.)];
    pair.contacts.capture(sides, &mut rows);
    assert!(rows.is_empty());
    assert_eq!(pair.total_impulse_magnitude(), 0.);
    pair.solver_manifolds_mut()[0].data.graph_pos = GraphPos::new(0, 0);
    pair.contacts.capture(sides, &mut rows);
    assert_eq!(rows.len(), 1);
    assert!(rows[0].seed.loaded);
    assert_eq!(rows[0].seed.normal, 2.);
    let data = &mut pair.solver_manifolds_mut()[0].points[0].data;
    data.impulse = 0.;
    assert_eq!(Seed::from_solved(data), Seed::default());
    data.impulse = 4.;
    pair.contacts.stage(rows);
    let mut stale = Vec::new();
    pair.contacts.capture(sides, &mut stale);
    assert!(stale.is_empty());
    pair.reset_for_reuse(pair.collider2, pair.collider1);
    assert!(pair.contacts.pending.is_none());
    assert!(!pair.has_any_active_contact());
    assert_eq!(pair.total_impulse_magnitude(), 0.);
}

fn row(a: DVec3, b: DVec3) -> RowKey {
    RowKey {
        site: Site {
            point: Witness {
                local: [a, b],
                n_a: DVec3::Z,
                gap: 0.,
                feature: [Some(Feature::Face(5)), Some(Feature::Vertex(3))],
            },
            raw: [Raw(0), Raw(1)],
            source: [
                Some(SourceKey::Cell {
                    grid: GridKey(7),
                    cell: IVec3::new(if a.x < 0. { -1 } else { 0 }, 0, 0),
                    piece: 0,
                }),
                Some(SourceKey::Part { part: 9, piece: 3 }),
            ],
        },
        normals: [DVec3::Z, -DVec3::Z],
        response: Response(0),
    }
}

fn solved(key: RowKey, normal: f64) -> SolvedSite {
    SolvedSite {
        key,
        seed: Seed {
            loaded: normal > 0.,
            normal,
            tangent_world: DVec3::new(-0.1, 0.2, 0.) * normal,
            #[cfg(feature = "avbd")]
            memory: Default::default(),
        },
    }
}

fn flat(previous: &[SolvedSite], next: &[RowKey]) -> Vec<Seed> {
    let mut out = vec![solved(row(DVec3::ZERO, DVec3::ZERO), 100.).seed; next.len()];
    transfer(
        previous.iter().map(|s| s.projected(Pose::IDENTITY)),
        next,
        |_, _| true,
        &mut out,
    );
    out
}

#[cfg(feature = "avbd")]
#[test]
fn avbd_memory_changes_sides_and_expires_with_load() {
    let mut site = solved(row(DVec3::ZERO, DVec3::ZERO), 2.);
    site.seed.memory.anchors = Some([Vector::X, Vector::Y]);
    site.seed.memory.penalty = Vector::new(1., 2., 3.);
    let flipped = site.flipped();
    assert_eq!(flipped.seed.memory.anchors, Some([Vector::Y, Vector::X]));
    assert_eq!(flipped.seed.tangent_world, -site.seed.tangent_world);
    let mut data = flipped.seed.contact_data();
    data.impulse = 3.;
    assert!(data.refresh_history());
    assert_eq!(data.memory, flipped.seed.memory);
    assert!(!data.refresh_history());
    assert_eq!(data.memory, Default::default());
}

#[test]
fn only_the_load_bit_and_world_seed_survive_a_solve() {
    let mut data = ContactData {
        impulse: 7.,
        warmstart_impulse: 2.,
        warmstart_tangent_world: Vector::new(0.4, -0.3, 0.),
        solver_dp1: Vector::X,
        solver_dp2: Vector::Y,
        ..ContactData::default()
    };
    data.tangent_impulse.x = 3.;
    data.warmstart_tangent_impulse.y = -0.4;
    let seed = Seed::from_solved(&data);
    assert!(seed.loaded);
    assert_eq!(seed.normal, 2.);
    assert_eq!(seed.tangent_world, DVec3::new(0.4, -0.3, 0.));
    let next = seed.contact_data();
    assert_eq!(next.impulse, 0.);
    assert_eq!(next.tangent_impulse.norm_squared(), 0.);
    assert_eq!(next.warmstart_tangent_impulse.norm_squared(), 0.);
    assert_eq!(next.solver_dp1, Vector::ZERO);
    assert_eq!(next.solver_dp2, Vector::ZERO);
    assert_eq!(next.warmstart_impulse, 2.);
    assert_eq!(next.warmstart_tangent_world, data.warmstart_tangent_world);
    assert_eq!(Seed::from_solved(&next), Seed::default());

    data.warmstart_impulse = 0.;
    data.warmstart_tangent_world = Vector::ZERO;
    let key = row(DVec3::ZERO, DVec3::ZERO);
    let loaded = Seed::from_solved(&data);
    let continued = flat(&[SolvedSite { key, seed: loaded }], &[key])[0];
    assert!(continued.loaded);
    assert_eq!(continued.normal, 0.);
    assert_eq!(continued.tangent_world, DVec3::ZERO);
}

#[test]
fn sliding_across_tiles_requires_unbroken_allowed_support_in_both_orders() {
    let half_step = 16. * DT / 4. / 2.;
    assert!(2. * half_step > 0.066);
    let geometry = Geometry::default();
    let housing = SourceKey::Part { part: 9, piece: 3 };
    let load = geometry.sourced_tree(
        GridKey(8),
        Revision::new(1),
        Generation(2),
        [(9, 3, Collider::cuboid(DVec3::ZERO, DVec3::ONE))],
        None,
    );
    for (edge, wall, forbidden, continuous) in [
        (0., false, false, true),
        (1e-6, false, false, false),
        (0., true, false, false),
        (0., false, true, false),
    ] {
        let mut tiles = vec![
            (
                10,
                0,
                Collider::cuboid(DVec3::splat(-1.), DVec3::new(-edge, 1., 0.)),
            ),
            (
                11,
                0,
                Collider::cuboid(DVec3::new(edge, -1., -2.), DVec3::new(1., 1., 0.)),
            ),
        ];
        if wall {
            tiles.push((
                12,
                0,
                Collider::cuboid(DVec3::new(-0.01, -1., 0.), DVec3::new(0.01, 1., 0.125)),
            ));
        }
        let ground =
            geometry.sourced_tree(GridKey(7), Revision::new(1), Generation(1), tiles, None);
        let point = |part, x| {
            let mut key = row(DVec3::X * x, DVec3::ZERO);
            let tile = SourceKey::Part { part, piece: 0 };
            key.site.source = [Some(tile), Some(housing)];
            key.site.raw = [
                ground.raw_for(tile).unwrap(),
                load.raw_for(housing).unwrap(),
            ];
            key.site.point.feature = std::array::from_fn(|i| {
                convex::feature(
                    &[&ground, &load][i].colliders()[key.site.raw[i].0],
                    key.site.point.local[i],
                )
            });
            solved(key, 2.)
        };
        for reversed in [false, true] {
            let mut old = point(10, -half_step);
            let mut new = point(11, half_step);
            let mut sides = [View::Tree(&ground), View::Tree(&load)];
            let mut poses = [
                Pose::IDENTITY,
                Pose {
                    translation: DVec3::X * half_step,
                    ..Pose::IDENTITY
                },
            ];
            if reversed {
                old = old.flipped();
                new = new.flipped();
                sides.swap(0, 1);
                poses.swap(0, 1);
            }
            let pair = PairView::new(sides, poses, old.key.response);
            let mask = forbidden.then_some(Exclusion {
                parent: usize::from(!reversed),
                housing: Housing::Source(housing),
                head_local: Aabb {
                    min: DVec3::splat(-0.001),
                    max: DVec3::splat(0.001),
                },
            });
            assert_eq!(
                patch::compatible(&pair, mask.as_ref(), &old.key, &new.key),
                continuous,
                "reversed={reversed} edge={edge} wall={wall} forbidden={forbidden}"
            );
            let mut out = [old.seed];
            transfer(
                [old.projected(pair.b_in_a)],
                &[new.key],
                |a, b| patch::compatible(&pair, mask.as_ref(), a, b),
                &mut out,
            );
            assert_eq!(
                out[0],
                if continuous {
                    old.seed
                } else {
                    Seed::default()
                }
            );
        }
    }
}

#[test]
fn all_four_corners_cross_a_bare_tree_seam_but_not_a_slot() {
    let half = DVec3::new(0.03125, 0.0078125, 0.00390625);
    let load = Collider::cuboid(-half, half);
    let from = DVec3::new(0., -0.03125, half.z);
    let to = from + DVec3::Y * (16. * DT / 4.);
    for gap in [0., 0.015625] {
        for reverse_leaves in [false, true] {
            let mut leaves = [
                Collider::cuboid(DVec3::new(-1., -1., -0.25), DVec3::new(1., -gap, 0.)),
                Collider::cuboid(DVec3::new(-1., gap, -0.5), DVec3::new(1., 1., 0.)),
            ];
            if reverse_leaves {
                leaves.reverse();
            }
            let deck = LocalTree::new(leaves.into());
            let corner = |i: usize, center: DVec3| {
                let local = half
                    * DVec3::new(
                        if i & 1 == 0 { -1. } else { 1. },
                        if i & 2 == 0 { -1. } else { 1. },
                        -1.,
                    );
                let p = center + local;
                let raw = deck
                    .colliders()
                    .iter()
                    .position(|c| (c.min.y..=c.max.y).contains(&p.y))
                    .unwrap();
                let mut key = row(p, local);
                key.site.raw = [Raw(raw), Raw(0)];
                key.site.source = [None; 2];
                key.site.point.feature = [
                    convex::feature(&deck.colliders()[raw], p),
                    convex::feature(&load, local),
                ];
                solved(key, 1. + i as f64)
            };
            for reverse_pair in [false, true] {
                let mut sides = [View::Tree(&deck), View::One(&load)];
                let mut poses = [
                    Pose::IDENTITY,
                    Pose {
                        translation: to,
                        ..Pose::IDENTITY
                    },
                ];
                if reverse_pair {
                    sides.swap(0, 1);
                    poses.swap(0, 1);
                }
                let orient = |site: SolvedSite| if reverse_pair { site.flipped() } else { site };
                let old = [0, 1, 2, 3].map(|i| orient(corner(i, from)));
                let order = [2, 0, 3, 1];
                let new = order.map(|i| orient(corner(i, to)).key);
                let pair = PairView::new(sides, poses, Response(0));
                let mut out = [old[0].seed; 4];
                transfer(
                    old.map(|s| s.projected(pair.b_in_a)),
                    &new,
                    |a, b| patch::compatible(&pair, None, a, b),
                    &mut out,
                );
                let expected = if gap == 0. {
                    order.map(|i| old[i].seed)
                } else {
                    [Seed::default(); 4]
                };
                assert_eq!(
                    out, expected,
                    "gap={gap} reverse_pair={reverse_pair} reverse_leaves={reverse_leaves}"
                );
            }
        }
    }
}

#[test]
fn exchange_uses_each_bodys_local_normal_and_negates_only_world_friction() {
    let rotation = DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2);
    let mut key = row(DVec3::X, DVec3::Z);
    key.normals[1] = -DVec3::Y;
    key.site.point.gap = -0.001;
    let previous = solved(key, 4.);
    let flipped = previous.flipped();
    assert_eq!(flipped.flipped(), previous);
    assert_eq!(flipped.key.site.point.n_a, -DVec3::Y);
    assert_eq!(flipped.key.site.point.local, [DVec3::Z, DVec3::X]);
    assert_eq!(
        flipped.key.site.point.feature,
        [Some(Feature::Vertex(3)), Some(Feature::Face(5))]
    );
    assert_eq!(flipped.key.site.point.gap, -0.001);
    assert_eq!(
        flipped.key.site.source[0],
        Some(SourceKey::Part { part: 9, piece: 3 })
    );
    let translation = DVec3::X + key.site.point.gap * DVec3::Z - rotation * DVec3::Z;
    let inverse = Pose {
        rotation: rotation.conjugate(),
        translation: rotation.conjugate() * -translation,
    };
    let mut out = [Seed::default()];
    transfer(
        [flipped.projected(inverse)],
        &[flipped.key],
        |_, _| true,
        &mut out,
    );
    assert_eq!(out[0].normal, 4.);
    assert!(out[0].loaded);
    assert_eq!(out[0].tangent_world, -previous.seed.tangent_world);
}

#[test]
fn unchanged_sources_follow_their_anchors_not_raw_or_manifold_order() {
    for count in [1, 4, 8, 17] {
        let mut old: Vec<_> = (0..count)
            .map(|i| {
                let point = DVec3::Y * i as f64 * 0.005;
                let mut key = row(point, point);
                key.site.point.feature = [Some(Feature::Face(2)), None];
                key.site.raw[1] = Raw(i);
                solved(key, i as f64 + 1.)
            })
            .collect();
        let mut next: Vec<_> = old.iter().rev().map(|s| s.key).collect();
        for (i, new) in next.iter_mut().enumerate() {
            new.site.raw = [Raw(count + 1), Raw(i)];
        }
        let expected: Vec<_> = old.iter().rev().map(|s| s.seed).collect();
        for _ in 0..count {
            assert_eq!(flat(&old, &next), expected);
            old.rotate_left(1);
        }
        assert!(flat(&old, &[]).is_empty());
        assert_eq!(flat(&[], &next), vec![Seed::default(); count]);
    }
}

#[test]
fn ties_on_either_side_go_cold_and_stronger_mutual_evidence_wins() {
    let key = row(DVec3::ZERO, DVec3::ZERO);
    let a = solved(key, 2.);
    let b = solved(key, 0.);
    assert_eq!(flat(&[a], &[key, key]), [Seed::default(); 2]);
    assert_eq!(flat(&[a, b], &[key]), [Seed::default()]);
    assert_eq!(flat(&[b, a], &[key]), [Seed::default()]);
    let mut weak = solved(key, 3.);
    weak.key.site.point.feature[1] = None;
    assert_eq!(flat(&[weak, a], &[key]), [a.seed]);
    assert_eq!(flat(&[a, weak], &[key]), [a.seed]);
    assert_eq!(flat(&[a], &[weak.key, key]), [Seed::default(), a.seed]);
    assert_eq!(flat(&[weak, a], &[key, key]), [Seed::default(); 2]);

    let mut second = key;
    second.site.point.feature[1] = Some(Feature::Edge(7));
    let mut moving = solved(row(DVec3::X * 0.01, -DVec3::X * 0.01), 7.);
    moving.key.site.point.feature = [None, Some(Feature::Edge(7))];
    assert_eq!(
        flat(&[moving], &[second, key]),
        [moving.seed, Seed::default()]
    );
    for previous in [[moving, a], [a, moving]] {
        assert_eq!(flat(&previous, &[second, key]), [Seed::default(), a.seed]);
    }
}

#[test]
fn no_reuse_after_stale_ownership_invalid_geometry_or_revocation() {
    let key = row(DVec3::ZERO, DVec3::ZERO);
    let previous = solved(key, 1.);
    let mut invalid = [key; 10];
    invalid[0].site.point.local[1].y += 0.1;
    invalid[1].site.point.local = [DVec3::Y * 0.05; 2];
    invalid[2].site.source[1] = Some(SourceKey::Part { part: 10, piece: 3 });
    invalid[3].site.source[0] = None;
    invalid[4].response = Response(1);
    invalid[5].normals[1] = DVec3::X;
    invalid[6].site.point.gap = 1e-3;
    invalid[7].site.point.n_a = DVec3::NAN;
    invalid[8].site.point.local[0].x = f64::NAN;
    invalid[9].site.point.local = [DVec3::Z * 0.5; 2];
    for new in invalid {
        assert_eq!(flat(&[previous], &[new]), [Seed::default()], "{new:?}");
    }
    let mut out = [previous.seed];
    transfer(
        [previous.projected(Pose::IDENTITY)],
        &[key],
        |_, _| false,
        &mut out,
    );
    assert_eq!(out, [Seed::default()]);
}

#[test]
fn moving_edges_share_the_relative_step_without_a_fixed_stationary_vertex() {
    let mut key = row(DVec3::ZERO, DVec3::ZERO);
    key.site.point.feature = [Some(Feature::Edge(2)), Some(Feature::Edge(4))];
    let old = solved(key, 3.);
    let mut new = key;
    new.site.point.local = [DVec3::X * 0.04, -DVec3::Y * 0.03];
    let pose = Pose {
        translation: DVec3::new(0.04, 0.03, 0.),
        ..Pose::IDENTITY
    };
    let mut out = [Seed::default()];
    transfer([old.projected(pose)], &[new], |_, _| true, &mut out);
    assert_eq!(out, [old.seed]);
    transfer([old.projected(pose)], &[new], |_, _| false, &mut out);
    assert_eq!(out, [Seed::default()]);
}

#[test]
fn a_rotating_load_must_still_touch_at_the_projected_old_anchor() {
    let mut key = row(DVec3::ZERO, DVec3::ZERO);
    key.site.point.feature[1] = Some(Feature::Face(4));
    let old = solved(key, 3.);
    for (angle, shift, carries) in [(0.05, 0., true), (0.05, 0.1, false), (0.5, 0., false)] {
        let rotation = DQuat::from_rotation_y(angle);
        let b = DVec3::X * shift;
        let pose = Pose {
            rotation,
            translation: -(rotation * b),
        };
        let mut new = key;
        new.site.point.local[1] = b;
        new.normals[1] = rotation.conjugate() * -DVec3::Z;
        assert!(pose.point(b).abs_diff_eq(DVec3::ZERO, 1e-14));
        if shift != 0. {
            assert!(pose.point(DVec3::ZERO).z > 0.004);
        }
        let mut out = [old.seed];
        transfer([old.projected(pose)], &[new], |_, _| true, &mut out);
        assert_eq!(out, [if carries { old.seed } else { Seed::default() }]);
    }
}

#[test]
fn rebinding_follows_a_real_source_but_not_an_identical_replacement_or_another_branch() {
    let geometry = Geometry::default();
    let grid = GridKey(12);
    let motion = Generation(8);
    let support = Collider::cuboid(DVec3::new(-1., -1., 0.), DVec3::ONE);
    let far = Collider::cuboid(DVec3::new(2., -1., 0.), DVec3::new(3., 1., 1.));
    let original = || {
        geometry.sourced_tree(
            grid,
            Revision::new(1),
            motion,
            [(9, 3, support.clone())],
            None,
        )
    };
    let first = original();
    let old = first.snapshot().unwrap();
    let mut key = row(DVec3::ZERO, DVec3::ZERO);
    key.site.raw[1] = Raw(0);
    key.site.point.feature[1] = convex::feature(&support, DVec3::ZERO);
    let cached = solved(key, 2.);
    let parts = [(9, 3, support.clone()), (4, 1, far)];
    let edited = |revision, generation| {
        geometry.sourced_tree(
            grid,
            Revision::new(revision),
            generation,
            parts.clone(),
            Some((&first, &[4])),
        )
    };
    let next = edited(2, motion);
    let current = next.snapshot().unwrap();
    let mapped = cached.rebind(1, old, current).unwrap();
    assert_eq!(mapped.key.site.raw[1], Raw(1));
    assert_eq!(mapped.key.site.source[1], key.site.source[1]);
    assert_eq!(mapped.key.site.point.feature[1], key.site.point.feature[1]);
    assert!(matches!(
        mapped.key.site.point.feature[1],
        Some(Feature::Face(_))
    ));
    assert_eq!(flat(&[mapped], &[mapped.key]), [cached.seed]);
    assert_eq!(
        cached.flipped().rebind(0, old, current),
        Some(mapped.flipped())
    );

    let fork = original();
    assert!(
        cached
            .rebind(1, fork.snapshot().unwrap(), current)
            .is_none()
    );
    let jump = edited(3, motion);
    assert!(cached.rebind(1, old, jump.snapshot().unwrap()).is_none());
    let recycled = edited(2, Generation(9));
    assert!(
        cached
            .rebind(1, old, recycled.snapshot().unwrap())
            .is_none()
    );
    let replacement = geometry.sourced_tree(
        grid,
        Revision::new(2),
        motion,
        [(4, 1, support.clone())],
        Some((&first, &[9, 4])),
    );
    assert_eq!(replacement.colliders(), first.colliders());
    assert!(
        cached
            .rebind(1, old, replacement.snapshot().unwrap())
            .is_none()
    );

    let reshaped = geometry.sourced_tree(
        grid,
        Revision::new(2),
        motion,
        [(9, 3, Collider::cuboid(support.min, DVec3::new(1., 1., 2.)))],
        Some((&first, &[9])),
    );
    assert_eq!(reshaped.raw_for(key.site.source[1].unwrap()), Some(Raw(0)));
    assert_eq!(
        convex::feature(&reshaped.colliders()[0], DVec3::ZERO),
        key.site.point.feature[1]
    );
    assert!(
        cached
            .rebind(1, old, reshaped.snapshot().unwrap())
            .is_none()
    );

    let blocking = Collider::cuboid(DVec3::splat(-0.1), DVec3::new(0.1, 0.1, 0.));
    let covered = geometry.sourced_tree(
        grid,
        Revision::new(2),
        motion,
        [(9, 3, support), (12, 0, blocking)],
        Some((&first, &[12])),
    );
    assert!(cached.rebind(1, old, covered.snapshot().unwrap()).is_none());
    let mut stale = cached;
    stale.key.site.raw[1] = Raw(usize::MAX);
    assert!(stale.rebind(1, old, current).is_none());
    stale.key.site.raw[1] = Raw(0);
    stale.key.site.point.feature[1] = Some(Feature::Vertex(0));
    assert!(stale.rebind(1, old, current).is_none());
}

#[test]
fn a_cross_block_split_preserves_the_other_cell_not_the_removed_anchor() {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for x in -4..4 {
        edit.set(IVec3::new(x, 0, 0), Symbol::cube(1)).unwrap();
    }
    edit.publish();
    let grid = GridKey(6);
    let motion = Generation(9);
    let original = Geometry::compile(&model.snapshot(), None, |_| 1.);
    let plate = original.sourced_tree(grid, Revision::new(1), motion, [], None);
    let old = plate.snapshot().unwrap();
    let anchor = |x| {
        let cell = IVec3::new(x, 0, 0);
        let source = SourceKey::Cell {
            grid,
            cell,
            piece: 0,
        };
        let raw = plate.raw_for(source).unwrap();
        let p = (cell.as_dvec3() + DVec3::new(0.5, 0.5, 1.)) * CELL;
        let mut key = row(p, p);
        key.site.source[0] = Some(source);
        key.site.raw[0] = raw;
        key.site.point.feature[0] = convex::feature(&plate.colliders()[raw.0], p);
        solved(key, (x + 5) as f64)
    };
    let far = anchor(2);
    let missing = anchor(-2);
    let hole = IVec3::new(-2, 0, 0);
    let mut edit = model.begin_edit();
    edit.set(hole, Symbol::AIR).unwrap();
    edit.publish();
    let split = Geometry::compile(&model.snapshot(), Some(&original), |_| 1.);
    let broken = split.sourced_tree(grid, Revision::new(2), motion, [], Some((&plate, &[])));
    let current = broken.snapshot().unwrap();
    let mapped = far.rebind(0, old, current).unwrap();
    assert_eq!(mapped.key.site.source, far.key.site.source);
    assert_ne!(mapped.key.site.raw[0], far.key.site.raw[0]);
    assert_eq!(
        broken.raw_for(far.key.site.source[0].unwrap()),
        Some(mapped.key.site.raw[0])
    );
    assert_eq!(mapped.seed, far.seed);
    assert!(missing.rebind(0, old, current).is_none());
    let mut edit = model.begin_edit();
    edit.set(hole, Symbol::cube(1)).unwrap();
    edit.publish();
    let repaired = Geometry::compile(&model.snapshot(), Some(&split), |_| 1.);
    let restored = repaired.sourced_tree(grid, Revision::new(3), motion, [], Some((&broken, &[])));
    let latest = restored.snapshot().unwrap();
    assert_eq!(restored.colliders(), plate.colliders());
    assert!(missing.rebind(0, old, latest).is_none());
    assert_eq!(mapped.rebind(0, current, latest), Some(far));
}
