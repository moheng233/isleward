use super::*;
use std::f64::consts::PI;

const X: DVec3 = DVec3::X;
const Y: DVec3 = DVec3::Y;
const Z: DVec3 = DVec3::Z;
const O: DVec3 = DVec3::ZERO;

fn corners(b: &Body, c: &Collider) -> (DVec3, DVec3) {
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = -lo;
    for x in [c.min.x, c.max.x] {
        for y in [c.min.y, c.max.y] {
            for z in [c.min.z, c.max.z] {
                let p = b.pose.point(DVec3::new(x, y, z));
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }
    }
    (lo, hi)
}

// 盒角逐个变换，按世界轴计算接触开始和结束的秒数，不复用树或生产扫掠界。
fn translations(bodies: &[Body], dt: f64) -> Vec<Pair> {
    let mut expected = vec![];
    for (a, left) in bodies.iter().enumerate() {
        assert_eq!(left.angular, O);
        for (b, right) in bodies.iter().enumerate().skip(a + 1) {
            if left.prescribed && right.prescribed {
                continue;
            }
            let v = right.linear - left.linear;
            for (ca, l) in left.colliders.iter().enumerate() {
                let (min, max) = corners(left, l);
                'leaf: for (cb, r) in right.colliders.iter().enumerate() {
                    let (lo, hi) = corners(right, r);
                    let (mut enter, mut leave) = (0_f64, dt);
                    for k in 0..3 {
                        let start = min[k] - hi[k] - 2e-8;
                        let end = max[k] - lo[k] + 2e-8;
                        if v[k] == 0. {
                            if start > 0. || end < 0. {
                                continue 'leaf;
                            }
                        } else {
                            let (x, y) = (start / v[k], end / v[k]);
                            enter = enter.max(x.min(y));
                            leave = leave.min(x.max(y));
                        }
                    }
                    if enter <= leave {
                        expected.push(Pair { a, b, ca, cb });
                    }
                }
            }
        }
    }
    expected
}

#[test]
fn equal_drift_rejects_disjoint_roots_before_leaf_traversal() {
    let shapes: Arc<[_]> = (0..32).map(|i| cube(Y * i as f64)).collect();
    let mut bodies: Vec<_> = (0..24)
        .map(|i| body(i + 1, X * (1.5 * i as f64), shapes.clone()))
        .collect();
    let mut index = BroadPhase::default();
    for u in [O, 80. * X, -240. * X + 20. * Z] {
        for b in &mut bodies {
            b.linear = u;
        }
        if u != O {
            assert!(!exhaustive(&bodies, DT).is_empty());
        }
        assert!(index.pairs(&bodies, DT).is_empty());
        assert!(index.root_pairs().is_empty());
        assert_eq!(index.stats().leaf_tests, 0);
        assert_eq!(index.stats().local_node_tests, 0);
    }
}

#[test]
fn a_shared_translation_keeps_only_touching_leaves_in_both_directions() {
    let shape: Arc<[_]> = (0..16).map(|i| cube(3. * i as f64 * X)).collect();
    let mut bodies = [body(1, O, shape.clone()), body(2, O, shape)];
    let mut tree = BroadPhase::default();
    for d in [1., 1. + 1e-8, 1. + 2.1e-8, 1.5] {
        bodies[1].pose.translation = d * X;
        for v in [O, 180. * X - 60. * Z, 90. * Y - 300. * X] {
            bodies[0].linear = v;
            bodies[1].linear = v;
            let expected = translations(&bodies, DT);
            assert_eq!(expected.len(), if d <= 1. + 2e-8 { 16 } else { 0 });
            if v != O {
                assert!(exhaustive(&bodies, DT).len() > expected.len());
            }
            assert_eq!(tree.pairs(&bodies, DT), expected);
        }
    }
}

#[test]
fn entry_and_exit_must_share_a_time_including_one_instant() {
    let shape: Arc<[_]> = [Collider::cuboid(
        DVec3::splat(-0.0625),
        DVec3::splat(0.0625),
    )]
    .into();
    let mut index = BroadPhase::default();
    for offset in [0.75, 0.5, 0.25, 0.5000001, 0.50000003] {
        let mut pair = [
            body(1, -0.25 * X, shape.clone()),
            body(2, -offset * Y, shape.clone()),
        ];
        for boost in [O, 100. * (X + Y + Z), -256. * (X + Y)] {
            pair[0].linear = boost + 60. * X;
            pair[1].linear = boost + 60. * Y;
            assert_eq!(exhaustive(&pair, DT).len(), 1);
            assert_eq!(
                index.pairs(&pair, DT).len(),
                usize::from(offset <= 0.5 + 4e-8),
                "{offset} {boost}"
            );
        }
    }
    let mut pair = [
        body(1, O, [cube(O)].into()),
        body(2, X * 2., [cube(O)].into()),
    ];
    pair[0].linear = X / DT;
    for dt in [DT, 0., DT / 2., DT] {
        assert_eq!(index.pairs(&pair, dt).len(), usize::from(dt == DT));
    }
    pair[1].pose.translation.y = 1. + 2e-8;
    assert_eq!(index.pairs(&pair, DT).len(), 1);
    pair[1].pose.translation.y += 1e-9;
    assert!(index.pairs(&pair, DT).is_empty());
}

#[test]
fn all_translating_leaves_match_continuous_overlap_after_edits_and_boosts() {
    let mut rng = Random(20261226);
    let mut bodies: Vec<_> = (0..9)
        .map(|i| body(i + 1, rng.vector(), rng.compound(12)))
        .collect();
    let mut index = BroadPhase::default();
    let mut true_hits = 0;
    let mut excluded = 0;
    for turn in 0..18 {
        bodies.rotate_left(1);
        bodies[2].colliders = rng.compound(turn % 17);
        for (i, b) in bodies.iter_mut().enumerate() {
            b.linear = 200. * rng.vector();
            b.pose.rotation = DQuat::from_scaled_axis(rng.vector());
            b.prescribed = i % 4 == 0;
            b.sleeping = !b.prescribed && i % 3 == 0;
        }
        for dt in [0., DT / 3., DT] {
            let reference = translations(&bodies, dt);
            true_hits += reference.len();
            for boost in [O, 720. * X - 30. * Y + 75. * Z] {
                let mut moved = bodies.clone();
                for b in &mut moved {
                    b.linear += boost;
                }
                let old = exhaustive(&moved, dt);
                excluded += old.len() - reference.len();
                let actual = index.pairs(&moved, dt);
                assert_eq!(
                    actual.len(),
                    reference.len(),
                    "{turn} dt={dt} boost={boost}"
                );
                assert_eq!(actual, reference);
                assert_eq!(index.query_pairs(), reference);
            }
        }
    }
    assert!(true_hits > 100 && excluded > 1000);
}

#[test]
fn rotation_encloses_mid_arc_but_excludes_distant_arc_length_ghosts() {
    let h = DVec3::new(4., 0.01, 0.01);
    let mut rotor = body(1, O, [Collider::cuboid(-h, h)].into());
    rotor.pose.rotation = DQuat::from_rotation_z(-PI / 12.);
    rotor.angular = 10. * PI * Z;
    let half = DVec3::splat(0.01);
    let target = |x| Collider::cuboid(x * X - half, x * X + half);
    let mut wall = body(2, O, [target(3.99), target(4.1), target(5.)].into());
    wall.prescribed = true;
    let mut bodies = [rotor, wall];
    let mut index = BroadPhase::default();
    for boost in [O, 300. * X - 20. * Z] {
        for b in &mut bodies {
            b.linear = boost;
        }
        assert!(index.pairs(&bodies, 0.).is_empty());
        assert_eq!(exhaustive(&bodies, DT).len(), 3);
        assert_eq!(
            index.pairs(&bodies, DT),
            [Pair {
                a: 0,
                b: 1,
                ca: 0,
                cb: 0
            }]
        );
    }
}

#[test]
fn two_offset_rotors_keep_every_planted_intersection_on_reused_proxies() {
    let mut rng = Random(934517);
    let mut index = BroadPhase::default();
    for i in 1..=256 {
        let t = DT * (i % 17) as f64 / 16.;
        let target = rng.vector() * if i % 2 == 0 { 1e7 } else { 10. };
        let mut planted = |id| {
            let local = rng.vector() * 5.;
            let h = DVec3::splat(0.001);
            let mut shapes = rng.compound(8).to_vec();
            shapes.push(Collider::cuboid(local - h, local + h));
            let mut b = body(id, O, shapes.into());
            b.mass.center = rng.vector() * 10.;
            b.linear = rng.vector() * 250.;
            b.angular = rng.vector() * if i % 4 == 0 { 800. } else { 30. };
            b.pose.rotation = DQuat::from_scaled_axis(rng.vector());
            let arm = b.pose.rotation * (local - b.mass.center);
            b.pose.translation = target
                - DQuat::from_scaled_axis(b.angular * t) * arm
                - b.linear * t
                - b.pose.rotation * b.mass.center;
            b
        };
        let bodies = [planted(1), planted(2)];
        let wanted = Pair {
            a: 0,
            b: 1,
            ca: 8,
            cb: 8,
        };
        let actual = index.pairs(&bodies, DT);
        assert!(actual.contains(&wanted), "{i} t={t}");
        let old = exhaustive(&bodies, DT);
        assert!(actual.iter().all(|p| old.contains(p)));
    }
}
