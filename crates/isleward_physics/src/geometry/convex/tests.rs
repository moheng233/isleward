use super::*;
use crate::{geometry::cell_colliders, solver};
use glam::{DQuat, IVec3};
use parry3d_f64::query::{ContactManifold, DefaultQueryDispatcher, PersistentQueryDispatcher};
use voxel::{MaterialId, StateId, Symbol};

const EPS: f64 = 1e-13;
const MARGIN: f64 = 0.015;

fn cube() -> Collider {
    Collider::cuboid(DVec3::splat(-0.5), DVec3::splat(0.5))
}

fn at(translation: DVec3) -> Pose {
    Pose {
        translation,
        ..Pose::IDENTITY
    }
}

fn reverse(pose: Pose) -> Pose {
    Pose {
        translation: pose.local(DVec3::ZERO),
        rotation: pose.rotation.conjugate(),
    }
}

fn checked(leaves: [&Collider; 2], pose: Pose, raw: &[Witness]) -> (Axis, Vec<Witness>) {
    let mut repair = Vec::new();
    let points = match verify(leaves, pose, MARGIN, raw, &mut repair) {
        Decision::Keep => raw,
        Decision::Replace => &repair,
        Decision::Separate => panic!("unexpected separation {pose:?}"),
    };
    assert!(!points.is_empty());
    let mut patch = Vec::new();
    let (axis, incident) = intersection(leaves, pose, points, &mut patch);
    assert!(!patch.is_empty(), "{points:?}");
    assert!(incident.iter().all(Option::is_some));
    for (i, w) in patch.iter().enumerate() {
        let delta = pose.point(w.local[1]) - w.local[0];
        assert!((delta - w.n_a * w.gap).length() < EPS, "{w:?}");
        assert!((w.n_a.length() - 1.).abs() < EPS);
        assert!(w.feature.iter().all(Option::is_some), "{w:?}");
        assert!(
            patch[..i]
                .iter()
                .all(|p| p.local[0].distance(w.local[0]) > EPS)
        );
        if patch.len() > 2 {
            let b = patch[(i + 1) % patch.len()].local[0];
            let c = patch[(i + 2) % patch.len()].local[0];
            assert!((b - w.local[0]).cross(c - b).dot(w.n_a) > 0.);
        }
    }
    (axis, patch)
}

#[test]
fn support_alone_does_not_certify_the_deep_side() {
    let c = cube();
    let pose = at(0.99 * DVec3::X);
    let wrong = Witness {
        local: [DVec3::new(0.495, 0.5, 0.), DVec3::new(-0.495, -0.5, 0.)],
        n_a: DVec3::Y,
        gap: -1.,
        feature: [None; 2],
    };
    let mut out = Vec::new();
    assert_eq!(
        verify([&c, &c], pose, MARGIN, &[wrong], &mut out),
        Decision::Replace
    );
    assert_eq!(out.len(), 4);
    assert!(
        out.iter()
            .all(|w| w.n_a == DVec3::X && (w.gap + 0.01).abs() < EPS)
    );
    let mut scratch = Vec::new();
    assert_eq!(
        verify([&c, &c], pose, MARGIN, &out, &mut scratch),
        Decision::Keep
    );
    assert_eq!(scratch.capacity(), 0);
    out[0].local[1].y += 0.1;
    assert_eq!(
        verify([&c, &c], pose, MARGIN, &out, &mut scratch),
        Decision::Replace
    );
}

#[test]
fn tilted_incident_face_retains_far_vertices_and_local_depths() {
    let floor = Collider::cuboid(DVec3::new(-2., -2., -1.), DVec3::new(2., 2., 0.));
    let c = cube();
    let angle = 0.1_f64;
    let low = -0.02;
    let high = low + angle.sin();
    let pose = Pose {
        rotation: DQuat::from_rotation_x(angle),
        translation: DVec3::Z * (low + (angle.cos() + angle.sin()) * 0.5),
    };
    for (leaves, rel, reference) in [([&floor, &c], pose, 0), ([&c, &floor], reverse(pose), 1)] {
        let (axis, mut ring) = checked(leaves, rel, &[]);
        assert_eq!(
            axis,
            Axis::Face {
                side: reference,
                face: 4
            }
        );
        assert_eq!(ring.len(), 4);
        ring.sort_unstable_by(|a, b| a.gap.total_cmp(&b.gap));
        for (w, d) in ring.iter().zip([low, low, high, high]) {
            assert!((w.gap - d).abs() < EPS);
            assert!(w.local[reference].z.abs() < EPS);
            assert!((w.local[1 - reference].z + 0.5).abs() < EPS);
        }
    }
}

#[test]
fn crossed_edges_parallel_edges_and_corner() {
    let c = cube();
    let n = (DVec3::X + DVec3::Y).normalize();
    let a = DVec3::new(0.5, 0.5, 0.);
    for d in [-0.005, 0., 0.005] {
        let pose = Pose {
            translation: 2. * a + n * d,
            rotation: DQuat::from_axis_angle(n, 0.67),
        };
        for (rel, sign) in [(pose, 1.), (reverse(pose), -1.)] {
            let (axis, line) = checked([&c, &c], rel, &[]);
            assert!(matches!(axis, Axis::Edges(_)), "{axis:?}");
            assert_eq!(line.len(), 1);
            let w = line[0];
            assert!(w.local[0].distance(sign * a) < EPS && w.local[1].distance(-sign * a) < EPS);
            assert!(w.n_a.distance(sign * n) < EPS && (w.gap - d).abs() < EPS);
        }
    }
    let (axis, edge) = checked([&c, &c], at(DVec3::new(1., 1., 0.25)), &[]);
    assert!(matches!(axis, Axis::Edges(_)));
    assert_eq!(edge.len(), 2);
    assert!((edge[0].local[0].distance(edge[1].local[0]) - 0.75).abs() < EPS);
    let (axis, tip) = checked([&c, &c], at(DVec3::ONE), &[]);
    assert_eq!(axis, Axis::Point);
    assert_eq!(tip.len(), 1);
    assert_eq!(
        tip[0].feature,
        [Some(Feature::Vertex(7)), Some(Feature::Vertex(0))]
    );
}

#[test]
fn separation_uses_true_distance_even_in_corner_band() {
    let c = cube();
    let mut out = Vec::new();
    let pose = at(DVec3::new(1.01, 1.01, 0.));
    for (translation, margin) in [
        (pose.translation, 0.012),
        (DVec3::splat(1.01), MARGIN),
        (DVec3::Z * 1.1, MARGIN),
    ] {
        assert_eq!(
            verify([&c, &c], at(translation), margin, &[], &mut out),
            Decision::Separate
        );
        assert!(out.is_empty());
    }
    let (_, edge) = checked([&c, &c], pose, &[]);
    assert_eq!(edge.len(), 2);
    assert!(
        edge.iter()
            .all(|w| (w.gap - 0.01 * 2_f64.sqrt()).abs() < EPS)
    );
    assert_eq!(feature(&c, DVec3::X * 0.5), Some(Feature::Face(0)));
    assert_eq!(
        feature(&c, DVec3::new(-0.5, -0.5, 0.)),
        Some(Feature::Edge(2))
    );
    assert_eq!(feature(&c, DVec3::ZERO), None);
}

#[test]
fn small_normal_error_does_not_lose_a_short_edge_witness() {
    let c = cube();
    let n = (DVec3::X + DVec3::Y).normalize();
    let a = DVec3::new(0.5, 0.5, 0.);
    let gap = 1e-4;
    let pose = Pose {
        translation: 2. * a + n * gap,
        rotation: DQuat::from_axis_angle(n, std::f64::consts::FRAC_PI_2),
    };
    let raw = Witness {
        local: [a, -a],
        n_a: n + 2e-14 * DVec3::Z,
        gap,
        feature: [None; 2],
    };
    let (axis, points) = checked([&c, &c], pose, &[raw]);
    assert!(matches!(axis, Axis::Edges(_)));
    assert_eq!(points.len(), 1);
    assert!(points[0].local[0].distance(a) < EPS);
    assert!(points[0].local[1].distance(-a) < EPS);
}

#[test]
fn nearly_coplanar_faces_do_not_turn_into_a_side_impact() {
    let floor = Collider::cuboid(DVec3::new(-2., -2., -1.), DVec3::new(2., 2., 0.));
    let c = cube();
    let pose = Pose {
        rotation: DQuat::from_rotation_x(1e-13),
        translation: DVec3::Z * (0.5 + 5e-14),
    };
    let (_, mut ring) = checked([&floor, &c], pose, &[]);
    assert_eq!(ring.len(), 4);
    ring.sort_unstable_by(|a, b| a.gap.total_cmp(&b.gap));
    assert!(ring.iter().all(|w| w.n_a.distance(DVec3::Z) < EPS));
    assert!(ring[0].gap.abs() < 1e-15);
    assert!((ring[3].gap - 1e-13).abs() < 1e-15);
}

#[test]
fn a_short_edge_cannot_win_by_the_scale_of_the_longer_leaf() {
    let u = DVec3::new(0.0016, 0.223, 0.54);
    let v = DVec3::new(1.58, 0.0034, 0.0026);
    let a = Collider::cuboid(-u, u);
    let b = Collider::cuboid(-v, v);
    let pose = Pose {
        translation: DVec3::new(-0.096, 0.132, 0.026),
        rotation: DQuat::from_rotation_x(1.7e-13) * DQuat::from_rotation_z(2.9e-13),
    };
    for (leaves, rel) in [([&a, &b], pose), ([&b, &a], reverse(pose))] {
        let mut ring = Vec::new();
        assert_eq!(verify(leaves, rel, 0., &[], &mut ring), Decision::Replace);
        let depth = ring.iter().map(|w| -w.gap).fold(0., f64::max);
        assert!((depth - (u.y + v.y - pose.translation.y)).abs() < EPS);
        for w in ring {
            assert!((rel.point(w.local[1]) - w.local[0] - w.gap * w.n_a).length() < EPS);
        }
    }
}

#[test]
fn a_vertex_inside_the_opposite_face_does_not_jump_to_its_rim() {
    let a = fixture(9);
    let b = fixture(63);
    let pose = Pose {
        translation: DVec3::new(
            0.009437770060112413,
            -0.037571190668426006,
            0.12500000000001,
        ),
        rotation: DQuat::from_rotation_x(-3e-14) * DQuat::from_rotation_z(0.37),
    };
    let tip = DVec3::new(0.125, 0.125, 0.);
    let projection = pose.point(tip).with_z(0.125);
    assert!(projection.y < 0.1242);
    for (leaves, rel, index) in [
        ([&a[0], &b[0]], pose, 0),
        ([&b[0], &a[0]], reverse(pose), 1),
    ] {
        let (_, ring) = checked(leaves, rel, &[]);
        assert!(
            ring.iter()
                .any(|w| w.local[index].distance(projection) < EPS
                    && w.local[1 - index].distance(tip) < EPS)
        );
    }
}

fn fixture(id: u8) -> Vec<Collider> {
    let state = StateId::from_u8(id).unwrap();
    cell_colliders(IVec3::ZERO, Symbol::new(state, MaterialId(1)))
}

fn compose(a: Pose, b: Pose) -> Pose {
    Pose {
        translation: a.point(b.translation),
        rotation: a.rotation * b.rotation,
    }
}

fn replay(
    leaves: [&Collider; 2],
    poses: [Pose; 2],
    compound: bool,
    cache: &mut ContactManifold<(), ()>,
) -> Vec<Witness> {
    let [(l, a), (r, b)] = leaves.map(|c| solver::leaf(c).unwrap());
    let [pa, pb] = poses.map(solver::pose);
    let rel = if compound {
        r.inv_mul(&(pa.inv_mul(&pb).inverse() * l)).inverse()
    } else {
        (pa * l).inv_mul(&(pb * r))
    };
    DefaultQueryDispatcher
        .contact_manifold_convex_convex(&rel, &*a, &*b, None, None, MARGIN, cache)
        .unwrap();
    cache
        .points
        .iter()
        .map(|p| Witness {
            local: [
                DVec3::from_array((l * p.local_p1).to_array()),
                DVec3::from_array((r * p.local_p2).to_array()),
            ],
            n_a: DVec3::from_array(cache.local_n1.to_array()),
            gap: p.dist,
            feature: [None; 2],
        })
        .collect()
}

#[test]
fn exact_face_pairs_in_both_orders_and_cache_histories() {
    let common = Pose {
        rotation: DQuat::from_rotation_y(1.91)
            * DQuat::from_rotation_x(-0.63)
            * DQuat::from_rotation_z(0.24),
        translation: DVec3::new(0.3125, -0.625, 1.75),
    };
    let cases = [
        (
            [36, 38],
            [-0.03125, -0.046875],
            [-0.07045496527720814, -0.07760429107199805],
            6,
            0.005373797776455847,
        ),
        (
            [73, 63],
            [-0.0546875, -0.078125],
            [-0.05306222993988759, -0.07923785733509267],
            4,
            0.003580017178497585,
        ),
        (
            [1, 1],
            [-0.0625, -0.0625],
            [-0.035669494602567034, -0.08087142359818728],
            8,
            0.013622833274459404,
        ),
    ];
    for (ids, lo, hi, count, area) in cases {
        let [a, b] = ids.map(fixture);
        let lower = at(DVec3::new(lo[0], lo[1], -0.125));
        let upper = |gap| Pose {
            translation: DVec3::new(hi[0], hi[1], gap),
            rotation: DQuat::from_rotation_z(0.37),
        };
        let compound = a.len() > 1;
        for (i, x) in a.iter().enumerate() {
            for (j, y) in b.iter().enumerate() {
                if compound && (i, j) != (1, 1) {
                    let rel = compose(reverse(lower), upper(0.));
                    assert_eq!(
                        verify([x, y], rel, MARGIN, &[], &mut Vec::new()),
                        Decision::Separate
                    );
                }
            }
        }
        for frame in [Pose::IDENTITY, common] {
            for flip in [false, true] {
                let mut leaves = [a.last().unwrap(), b.last().unwrap()];
                if flip {
                    leaves.reverse();
                }
                let world = |gap| {
                    let mut pair = [compose(frame, lower), compose(frame, upper(gap))];
                    if flip {
                        pair.reverse();
                    }
                    pair
                };
                for seed in [None, Some(0.), Some(1e-12), Some(-1e-12)] {
                    for gap in [0., 1e-12, -1e-12] {
                        let mut cache = ContactManifold::new();
                        if let Some(s) = seed {
                            replay(leaves, world(s), compound, &mut cache);
                        }
                        let poses = world(gap);
                        let raw = replay(leaves, poses, compound, &mut cache);
                        let relative = Pose {
                            translation: poses[0].local(poses[1].translation),
                            rotation: poses[0].rotation.conjugate() * poses[1].rotation,
                        };
                        let (_, ring) = checked(leaves, relative, &raw);
                        assert_eq!(ring.len(), count, "{ids:?} {flip} {gap} {seed:?}");
                        let sign = if flip { -1. } else { 1. };
                        let normal = frame.rotation * (sign * DVec3::Z);
                        for w in &ring {
                            assert!((poses[0].rotation * w.n_a).distance(normal) < EPS);
                            assert!((w.gap - gap).abs() < EPS);
                        }
                        let twice_area = ring
                            .iter()
                            .zip(ring.iter().cycle().skip(1))
                            .map(|(p, q)| p.local[0].cross(q.local[0]).dot(p.n_a))
                            .sum::<f64>();
                        assert!((0.5 * twice_area - area).abs() < EPS);
                    }
                }
            }
        }
    }
}

#[test]
fn only_a_certified_unique_face_can_bypass_motion() {
    let c = cube();
    let leaves = [&c, &c];
    let mut out = Vec::new();
    let pose = at(DVec3::X);
    let w = Witness {
        local: [0.5 * DVec3::X, -0.5 * DVec3::X],
        n_a: DVec3::X,
        gap: 0.,
        feature: [None; 2],
    };
    assert!(requires_motion(leaves, pose, &[]));
    assert!(!requires_motion(leaves, pose, &[w]));
    assert_eq!(
        verify_motion(leaves, pose, 0., &[w], &mut out, |_| panic!("unique face")),
        Decision::Keep
    );
    assert_eq!(out.capacity(), 0);
    let corner = at(DVec3::ONE);
    let anchors = [DVec3::splat(0.5), DVec3::splat(-0.5)];
    let mut expected = Vec::new();
    assert_eq!(
        verify(leaves, corner, 0., &[], &mut expected),
        Decision::Replace
    );
    assert_eq!(expected.len(), 1);
    assert_eq!(expected[0].local, anchors);
    for axis in DVec3::AXES {
        let raw = [Witness {
            local: anchors,
            n_a: axis,
            ..w
        }];
        assert!(requires_motion(leaves, corner, &raw));
        assert_eq!(
            verify(leaves, corner, 0., &raw, &mut out),
            Decision::Replace
        );
        assert_eq!(out, expected);
        assert_eq!(
            verify_motion(leaves, corner, 0., &raw, &mut out, |_| DVec3::ZERO),
            Decision::Replace
        );
        assert_eq!(out, expected);
    }
}

#[test]
fn cached_edge_and_corner_motion_matches_the_next_support_domain() {
    let c = cube();
    let leaves = [&c, &c];
    let frame = Pose {
        rotation: DQuat::from_rotation_y(1.91) * DQuat::from_rotation_x(-0.63),
        translation: DVec3::new(0.3125, -0.625, 1.75),
    };
    for (offset, point, velocity) in [
        (
            DVec3::new(1., 1., 0.25),
            DVec3::new(0.5, 0.5, 0.),
            DVec3::new(-1., 2., 0.),
        ),
        (
            DVec3::new(1., 1., 0.25),
            DVec3::new(0.5, 0.5, 0.),
            DVec3::new(-2., 1., 0.),
        ),
        (
            DVec3::new(1., 1., 0.25),
            DVec3::new(0.5, 0.5, 0.),
            DVec3::new(-2., 0., 0.),
        ),
        (
            DVec3::new(1., 1., 0.25),
            DVec3::new(0.5, 0.5, 0.),
            DVec3::new(-2., -1., 0.),
        ),
        (DVec3::ONE, DVec3::splat(0.5), DVec3::new(-2., -2., 1.)),
        (DVec3::ONE, DVec3::splat(0.5), DVec3::new(-1., -3., -2.)),
        (
            DVec3::new(1., 0.25, -1.),
            DVec3::new(0.5, 0., -0.5),
            DVec3::new(-2., 0., -1.),
        ),
    ] {
        let dt = 1e-6;
        let gap = |t: f64| (offset + velocity * t).abs().max_element() - 1.;
        assert_eq!(gap(0.), 0.);
        let next = gap(dt);
        let mut expected = None;
        for sign in [1., -1.] {
            let rel = at(sign * offset);
            let mut local = [point, point - offset];
            if sign < 0. {
                local.reverse();
            }
            let check = |raw: &[Witness], expected: &mut Option<DVec3>| {
                assert!(requires_motion(leaves, rel, raw));
                let mut out = Vec::new();
                assert_eq!(
                    verify_motion(leaves, rel, 0., raw, &mut out, |_| sign * velocity),
                    Decision::Replace
                );
                assert_eq!(out.len(), if offset == DVec3::ONE { 1 } else { 2 });
                for w in &out {
                    let n = sign * w.n_a;
                    assert!(n.distance(*expected.get_or_insert(n)) < EPS);
                    assert!(
                        (n.dot(velocity) * dt - next).abs() < EPS,
                        "{velocity:?} {w:?}"
                    );
                    assert!(rel.point(w.local[1]).distance(w.local[0]) < EPS);
                    assert!(w.feature.iter().all(Option::is_some));
                    assert!(w.gap.abs() < EPS);
                }
            };
            check(&[], &mut expected);
            let mut cold = ContactManifold::new();
            check(
                &replay(leaves, [Pose::IDENTITY, rel], false, &mut cold),
                &mut expected,
            );
            let poses = [frame, compose(frame, rel)];
            let transformed = compose(reverse(frame), poses[1]);
            let v_frame = frame.rotation * (sign * velocity);
            let mut out = Vec::new();
            let raw = replay(leaves, poses, false, &mut ContactManifold::new());
            assert_eq!(
                verify_motion(leaves, transformed, 0., &raw, &mut out, |_| frame
                    .rotation
                    .conjugate()
                    * v_frame),
                Decision::Replace
            );
            assert!(
                out.iter()
                    .all(|p| (sign * p.n_a).distance(expected.unwrap()) < EPS)
            );
            for n in DVec3::AXES {
                if offset.dot(n).abs() != 1. {
                    continue;
                }
                let axis = n * rel.translation.dot(n);
                check(
                    &[Witness {
                        local,
                        n_a: axis,
                        gap: 0.,
                        feature: [None; 2],
                    }],
                    &mut expected,
                );
                for step in [-1e-12, 1e-12] {
                    let mut warm = ContactManifold::new();
                    replay(
                        leaves,
                        [Pose::IDENTITY, at(rel.translation + step * axis)],
                        false,
                        &mut warm,
                    );
                    check(
                        &replay(leaves, [Pose::IDENTITY, rel], false, &mut warm),
                        &mut expected,
                    );
                }
            }
        }
    }
}

fn box_gap(offset: DVec3, rotation: DQuat) -> f64 {
    let a = DVec3::AXES;
    let b = a.map(|e| rotation * e);
    let cross = a.into_iter().flat_map(|u| b.map(|v| u.cross(v)));
    a.into_iter()
        .chain(b)
        .chain(cross)
        .filter_map(DVec3::try_normalize)
        .map(|n| {
            let radius = a
                .into_iter()
                .chain(b)
                .map(|u| 0.5 * u.dot(n).abs())
                .sum::<f64>();
            offset.dot(n).abs() - radius
        })
        .fold(f64::NEG_INFINITY, f64::max)
}

#[test]
fn a_narrow_wedge_uses_only_the_touching_endpoints_of_the_incident_face() {
    let c = cube();
    let theta = 1e-8;
    let r = DQuat::from_rotation_z(theta);
    let rel = Pose {
        translation: DVec3::new(0.5, 0.5, 0.) - r * DVec3::new(-0.5, 0.5, 0.),
        rotation: r,
    };
    for tangential in [0., 1e7] {
        let velocity = DVec3::new(-theta * 0.5, 1., tangential);
        let expected = (r * DVec3::X).dot(velocity);
        assert!(expected > 0.);
        for (pose, v) in [(rel, velocity), (reverse(rel), r.conjugate() * -velocity)] {
            let mut out = Vec::new();
            assert_eq!(
                verify_motion([&c, &c], pose, 0., &[], &mut out, |_| v),
                Decision::Replace
            );
            assert_eq!(out.iter().filter(|w| w.gap.abs() < EPS).count(), 2);
            assert!(out.iter().all(|w| (w.n_a.dot(v) - expected).abs() < EPS));
        }
    }
}

#[test]
fn rotating_edge_requires_simultaneous_inward_motion_somewhere_on_the_segment() {
    let c = cube();
    let offset = DVec3::new(1., 1., 0.25);
    let lo = DVec3::new(0.5, 0.5, -0.25);
    let hi = lo + 0.75 * DVec3::Z;
    let omega = DVec3::new(8., 4., 0.) / 0.75;
    for y in [1., 2., 3.] {
        let v = DVec3::new(-1., y, 0.);
        let speed = |p: DVec3| v + omega.cross(p - lo);
        let dt = 1e-7;
        let q = DQuat::from_scaled_axis(omega * dt);
        let gap = box_gap(offset + dt * speed(offset), q);
        if y != 2. {
            assert_eq!(gap < 0., y < 2.);
        }
        for sign in [1., -1.] {
            let rel = at(offset * sign);
            let to_first = |p| if sign > 0. { p } else { offset + p };
            let mut out = Vec::new();
            assert_eq!(
                verify_motion([&c, &c], rel, 0., &[], &mut out, |p| sign
                    * speed(to_first(p))),
                Decision::Replace
            );
            assert_eq!(out.len(), 2);
            for p in [lo, hi] {
                let w = out
                    .iter()
                    .find(|w| to_first(w.local[0]).distance(p) < EPS)
                    .unwrap();
                let n = sign * w.n_a;
                assert!(n.distance(DVec3::new(2., 1., 0.).normalize()) < EPS);
                assert!((speed(p).dot(n) - (y - 2.) / 5_f64.sqrt()).abs() < EPS);
            }
        }
    }
}

#[test]
fn each_permitted_span_selects_the_same_axis_as_a_physical_cut() {
    let c = cube();
    let offset = DVec3::new(1., 1., 0.25);
    for sign in [1., -1.] {
        let pose = at(sign * offset);
        let child = usize::from(sign > 0.);
        for vy in [1., -3.5] {
            let velocity = |p| {
                let b = if child == 1 { p - offset } else { p };
                sign * (DVec3::new(-1., vy, 0.) + (-8. * DVec3::X).cross(b))
            };
            let physical = |body: &Collider| {
                let mut leaves = [&c, &c];
                leaves[child] = body;
                let mut out = Vec::new();
                assert_eq!(
                    verify_motion(leaves, pose, 0., &[], &mut out, velocity),
                    Decision::Replace
                );
                assert_eq!(out.len(), 2);
                out
            };
            let whole = physical(&c);
            assert_eq!(whole[0].n_a, sign * DVec3::X);
            let anchor = |z| {
                let p = DVec3::new(-0.5, -0.5, z);
                let mut local = [p; 2];
                local[1 - child] += offset;
                Witness {
                    local,
                    feature: [None; 2],
                    ..whole[0]
                }
            };
            for (lo, hi) in [(-0.5, 0.25), (0., 0.25), (-0.5, -0.375), (0.125, 0.25)] {
                let permitted = [anchor(lo), anchor(hi)];
                let cut = Collider::cuboid(c.min.with_z(lo), c.max.with_z(hi));
                let reference = physical(&cut);
                for point in permitted {
                    assert!(reference.iter().any(|w| w.local == point.local));
                }
                let n = motion_axis([&c, &c], pose, &permitted, velocity).unwrap();
                assert_eq!(n, reference[0].n_a);
                let rate = permitted.map(|w| n.dot(velocity(w.local[0])));
                assert_eq!(rate[0].min(rate[1]), (-1_f64).max(vy + 8. * lo));
                let reversed = [permitted[1], permitted[0]];
                assert_eq!(motion_axis([&c, &c], pose, &reversed, velocity), Some(n));
            }
            let tip = anchor(0.125);
            let n = motion_axis([&c, &c], pose, &[tip], velocity).unwrap();
            assert_eq!(n.dot(velocity(tip.local[0])), (-1_f64).max(vy + 1.));
            assert_eq!(n.z, 0.);
        }
    }
}

#[test]
fn a_cut_cannot_add_a_wall_or_turn_a_gap_into_a_supporting_edge() {
    let c = cube();
    let witness = |p: DVec3| Witness {
        local: [p, p - DVec3::X],
        n_a: DVec3::X,
        gap: 0.,
        feature: [None; 2],
    };
    let check = |offset, points: &[Witness]| {
        assert_eq!(
            motion_axis([&c, &c], at(offset), points, |_| panic!(
                "no motion ambiguity"
            )),
            None
        );
    };
    let mid = witness(DVec3::new(0.5, 0., 0.));
    let rim = witness(DVec3::new(0.5, 0.5, 0.));
    check(DVec3::X, &[]);
    check(DVec3::X, &[mid, rim]);
    check(DVec3::X, &[rim]);
    check(
        DVec3::X,
        &[Witness {
            n_a: DVec3::Y,
            ..rim
        }],
    );
    let offset = DVec3::new(1., 1., 0.25);
    check(offset, &[rim]);
    for gap in [-1e-12, 1e-12] {
        let local = [rim.local[0], rim.local[0] - offset];
        check(offset + gap * DVec3::X, &[Witness { local, gap, ..rim }]);
    }
}
