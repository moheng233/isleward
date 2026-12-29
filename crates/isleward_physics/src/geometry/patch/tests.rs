use super::*;
use crate::{
    CELL, Pose,
    broad_phase::LocalTree,
    geometry::{
        Geometry,
        boundary::{Generation, GridKey, Revision, SourceKey, candidates},
        cell_colliders,
        contact::{Decision, Housing},
    },
    precision::RIGID_CONTACT_M,
};
use glam::{DQuat, IVec3, dvec3};
use voxel::{Face, MaterialId, Orientation, ShapeKind, Spin, StateId, Symbol};

const X: DVec3 = DVec3::X;
const Y: DVec3 = DVec3::Y;
const Z: DVec3 = DVec3::Z;
const O: DVec3 = DVec3::ZERO;

fn slab(x0: f64, x1: f64, z0: f64, z1: f64) -> Collider {
    Collider::cuboid(dvec3(x0, -1., z0), dvec3(x1, 1., z1))
}

fn tree(mut c: Vec<Collider>, flip: bool) -> LocalTree {
    if flip {
        c.reverse();
    }
    LocalTree::new(c.into())
}

fn pair<'a>(a: &'a LocalTree, b: &'a LocalTree, pose: Pose, reverse: bool) -> PairView<'a> {
    let mut views = [View::Tree(a), View::Tree(b)];
    let mut poses = [Pose::IDENTITY, pose];
    if reverse {
        views.reverse();
        poses.reverse();
    }
    PairView::new(views, poses, Response(0))
}

fn face(
    pair: &PairView,
    reverse: bool,
    base: Merged,
    normal: DVec3,
    mask: Option<&Exclusion>,
) -> Patches {
    let mut leaves = [base, Merged(0)];
    let mut n_a = normal;
    if reverse {
        leaves.reverse();
        n_a = -(pair.b_in_a.rotation * normal);
    }
    let mut out = Patches::default();
    let seed = Witness {
        local: [O; 2],
        n_a,
        gap: 0.,
        feature: [None; 2],
    };
    exposed(pair, leaves, &[seed], mask, &mut out);
    out
}

fn solve(pair: &PairView, mask: Option<&Exclusion>) -> Patches {
    let mut out = Patches::default();
    let mut points = Vec::new();
    candidates(pair, 0.015, |leaves| {
        let shapes = std::array::from_fn(|i| pair.sides[i].leaf(leaves[i]));
        if convex::verify(shapes, pair.b_in_a, 0.015, &[], &mut points) == Decision::Replace {
            exposed(pair, leaves, &points, mask, &mut out);
        }
    });
    out
}

fn rows(pair: &PairView, out: &Patches, max_gap: f64) -> Vec<Vec<RowKey>> {
    let mut result = Vec::new();
    group(
        pair,
        out,
        |s| s.point.gap <= max_gap,
        |g| {
            assert!((1..=4).contains(&g.len()));
            for row in g {
                let w = row.site.point;
                assert!(w.n_a.is_normalized() && w.n_a.abs_diff_eq(g[0].normals[0], 1e-12));
                assert_eq!(row.response, g[0].response);
                let delta = pair.b_in_a.point(w.local[1]) - w.local[0];
                assert!((delta.dot(w.n_a) - w.gap).abs() < 1e-13);
                assert!(delta.abs_diff_eq(w.gap * w.n_a, 1e-12));
                assert!(w.gap <= max_gap);
            }
            result.push(g.to_vec());
        },
    );
    result
}

fn check_points(g: &[Vec<RowKey>], side: usize, expected: &[DVec3]) {
    let actual: Vec<_> = g
        .iter()
        .flatten()
        .map(|r| r.site.point.local[side])
        .collect();
    assert_eq!(actual.len(), expected.len(), "{actual:?}");
    for &p in expected {
        assert!(
            actual.iter().any(|q| q.abs_diff_eq(p, 1e-10)),
            "{p:?} missing from {actual:?}"
        );
    }
}

fn rectangle(x: [f64; 2], y: [f64; 2]) -> Vec<DVec3> {
    x.into_iter()
        .flat_map(|a| y.map(|b| dvec3(a, b, 0.)))
        .collect()
}

#[test]
fn hidden_seam_has_no_rows_but_the_exposed_riser_keeps_its_cut() {
    let cargo = tree(
        vec![Collider::cuboid(
            dvec3(0., -0.5, -0.25),
            dvec3(1., 0.5, 0.25),
        )],
        false,
    );
    for reverse in [false, true] {
        for flip in [false, true] {
            for height in [0., CELL] {
                let deck = tree(
                    vec![slab(-1., 0., -1., height), slab(0., 1., -0.5, 0.)],
                    flip,
                );
                let pair = pair(&deck, &cargo, Pose::IDENTITY, reverse);
                let side = reverse as usize;
                let raw = Raw(flip as usize);
                assert!(!visible(&pair.sides[side], raw, -0.1 * Z, X));
                assert!(visible(&pair.sides[side], raw, -0.75 * Z, X));
                assert!(!visible(&pair.sides[side], raw, -0.75 * Z, O));
                let out = face(&pair, reverse, Merged(raw.0), X, None);
                let filter_other = Exclusion {
                    parent: side,
                    housing: Housing::Raw(Raw(1 - raw.0)),
                    head_local: Aabb::from(cargo.raw(Raw(0))),
                };
                assert_eq!(
                    face(&pair, reverse, Merged(raw.0), X, Some(&filter_other)),
                    out
                );
                if height == 0. {
                    assert!(out.pieces.is_empty());
                } else {
                    let expected: Vec<_> = [-0.5, 0.5]
                        .into_iter()
                        .flat_map(|y| [0., CELL].map(|z| dvec3(0., y, z)))
                        .collect();
                    check_points(&rows(&pair, &out, 0.), side, &expected);
                }
            }
        }
    }
}

#[test]
fn slot_bottom_survives_when_every_input_vertex_is_covered() {
    let deck = tree(
        vec![
            slab(-1., 1., -1., 0.),
            slab(-1., -0.375, 0., 1.),
            slab(0.375, 1., 0., 1.),
            Collider::cuboid(dvec3(-1., -1., 0.), dvec3(1., -0.25, 1.)),
            Collider::cuboid(dvec3(-1., 0.25, 0.), dvec3(1., 1., 1.)),
        ],
        false,
    );
    let cargo = tree(vec![slab(-0.75, 0.75, 0., 0.5)], false);
    for reverse in [false, true] {
        let pair = pair(&deck, &cargo, Pose::IDENTITY, reverse);
        let out = face(&pair, reverse, Merged(0), Z, None);
        check_points(
            &rows(&pair, &out, 0.),
            reverse as usize,
            &rectangle([-0.375, 0.375], [-0.25, 0.25]),
        );
    }
}

#[test]
fn tangency_keeps_real_points_and_segments() {
    let deck = tree(vec![slab(-1., 1., -1., 0.)], false);
    for reverse in [false, true] {
        for (y, kind) in [(0., Kind::Segment), (1., Kind::Point)] {
            let cargo = tree(
                vec![Collider::cuboid(dvec3(1., y, 0.), dvec3(2., 2., 1.))],
                false,
            );
            let pair = pair(&deck, &cargo, Pose::IDENTITY, reverse);
            let out = face(&pair, reverse, Merged(0), Z, None);
            assert_eq!(out.pieces.len(), 1);
            assert_eq!(out.pieces[0].kind, kind);
            let mut expected = vec![dvec3(1., 1., 0.)];
            if y == 0. {
                expected.push(X);
            }
            check_points(&rows(&pair, &out, 0.), reverse as usize, &expected);
        }
    }
}

#[test]
fn aligned_anchors_on_a_face_do_not_validate_an_unrelated_edge_normal() {
    let deck = tree(vec![slab(-1., 1., -1., 0.)], false);
    let cargo = tree(vec![slab(-0.5, 0.5, 0., 1.)], false);
    for reverse in [false, true] {
        let pair = pair(&deck, &cargo, Pose::IDENTITY, reverse);
        for normal in [O, DVec3::splat(f64::NAN), (X + Z).normalize()] {
            let out = face(&pair, reverse, Merged(0), normal, None);
            assert!(out.pieces.is_empty());
        }
        assert!(!visible(
            &pair.sides[reverse as usize],
            Raw(0),
            O,
            (X + Z).normalize()
        ));
        assert!(visible(&pair.sides[reverse as usize], Raw(0), O, Z));
        assert!(!visible(&pair.sides[reverse as usize], Raw(1), O, Z));
        let current = key(&pair, reverse, [0, 0], [O, O]);
        let mut stale = current;
        stale.site.raw[reverse as usize] = Raw(1);
        assert!(!compatible(&pair, None, &current, &stale));
    }
}

#[test]
fn planar_tiles_join_but_a_narrow_opening_separates_the_two_pads() {
    let cargo = tree(
        vec![Collider::cuboid(
            dvec3(-0.75, -0.5, 0.),
            dvec3(0.75, 0.5, 1.),
        )],
        false,
    );
    for flip in [false, true] {
        for reverse in [false, true] {
            for gap in [0., 1e-9, 1e-6, 0.25] {
                let deck = tree(
                    vec![slab(-1., -gap, -0.5, 0.), slab(gap, 1., -1., 0.)],
                    flip,
                );
                let pair = pair(&deck, &cargo, Pose::IDENTITY, reverse);
                let mut out = solve(&pair, None);
                let actual = rows(&pair, &out, RIGID_CONTACT_M);
                out.pieces.reverse();
                assert_eq!(actual, rows(&pair, &out, RIGID_CONTACT_M));
                let y = [-0.5, 0.5];
                let expected = if gap == 0. {
                    assert_eq!(actual.len(), 1);
                    rectangle([-0.75, 0.75], y)
                } else {
                    assert_eq!(actual.len(), 2);
                    for g in &actual {
                        let x = g[0].site.point.local[reverse as usize].x;
                        assert!(
                            g.iter()
                                .all(|r| r.site.point.local[reverse as usize].x * x > 0.)
                        );
                    }
                    [rectangle([-0.75, -gap], y), rectangle([gap, 0.75], y)].concat()
                };
                check_points(&actual, reverse as usize, &expected);
            }
        }
    }
}

#[test]
fn sloped_half_face_reconstructs_both_anchors_and_defers_prediction_to_eligibility() {
    let deck = tree(vec![slab(-1., 1., -1., 0.)], false);
    let cargo = tree(
        vec![Collider::cuboid(dvec3(-0.5, -0.5, 0.), dvec3(0.5, 0.5, 1.))],
        false,
    );
    let angle = 3e-5_f64;
    let pose = Pose {
        rotation: DQuat::from_rotation_y(angle),
        translation: (0.5 * angle.sin() - 7e-10) * Z,
    };
    for reverse in [false, true] {
        let pair = pair(&deck, &cargo, pose, reverse);
        let parent = reverse as usize;
        let mask = Exclusion {
            parent,
            housing: Housing::Raw(Raw(0)),
            head_local: Aabb {
                min: dvec3(-1., -1., 0.),
                max: dvec3(0.125, 1., 1.),
            },
        };
        let out = face(&pair, reverse, Merged(0), Z, Some(&mask));
        let all = rows(&pair, &out, 0.015);
        let y = [-0.5, 0.5];
        check_points(&all, 1 - parent, &rectangle([0.125, 0.5], y));
        for row in all.iter().flatten() {
            let p = row.site.point.local[1 - parent];
            let q = pose.point(p);
            assert!(row.site.point.local[parent].abs_diff_eq(dvec3(q.x, q.y, 0.), 1e-13));
            assert!((row.site.point.gap - q.z).abs() < 1e-14);
        }
        check_points(
            &rows(&pair, &out, RIGID_CONTACT_M),
            1 - parent,
            &y.map(|y| dvec3(0.5, y, 0.)),
        );
        let whole = face(&pair, reverse, Merged(0), Z, None);
        check_points(
            &rows(&pair, &whole, 0.015),
            1 - parent,
            &rectangle([-0.5, 0.5], y),
        );
    }
}

fn offset_mount_pose(sign: f64) -> Pose {
    Pose {
        rotation: DQuat::from_xyzw(0., -0.00015254948411724215 * sign, 0., 0.9999999883643272),
        translation: dvec3(
            -3.813737147306451e-5 * sign,
            -7.969108424471048e-37,
            -0.0003050981378269886,
        ),
    }
}

#[test]
fn a_rotated_mount_uses_the_allowed_support_on_both_axes_and_both_sides() {
    let housing = tree(vec![slab(-1., 1., -1., -0.125)], false);
    let disk = slab(-1., 1., -0.125, 0.125);
    let full = tree(vec![disk.clone()], false);
    for sign in [-1_f64, 1.] {
        let pose = offset_mount_pose(sign);
        let pivot = dvec3(sign, 0., -0.125);
        let half = slab(sign.min(0.), sign.max(0.), -0.125, 0.125);
        let head = slab((-sign).min(0.), (-sign).max(0.), -0.125, 0.125);
        let normal = pose.rotation * Z;
        let child_n = pose.rotation.conjugate() * -Z;
        assert!(child_n.x * sign < 0. && child_n.z < 0.);
        for axis in [Z, normal, X, pose.rotation * X, DVec3::Y] {
            for d in [axis, -axis] {
                let n = pose.rotation.conjugate() * d;
                let p = permitted_support(&Convex::new(&disk), &Convex::new(&head), n).unwrap();
                let corner = DVec3::select(n.cmpge(O), half.max, half.min);
                assert!((pose.point(p) - pose.point(corner)).dot(d).abs() < 1e-13);
            }
        }
        let cut = tree(vec![half], false);
        for reverse in [false, true] {
            let parent = reverse as usize;
            let child = 1 - parent;
            let mask = Exclusion {
                parent,
                housing: Housing::Raw(Raw(0)),
                head_local: Aabb::from(&head),
            };
            let expected = pair(&housing, &cut, pose, reverse);
            let actual = pair(&housing, &full, pose, reverse);
            let cut_rows = rows(&expected, &solve(&expected, None), 0.015);
            for patches in [
                solve(&actual, Some(&mask)),
                face(&actual, reverse, Merged(0), normal, Some(&mask)),
            ] {
                let contacts = rows(&actual, &patches, 0.015);
                for contact in [&contacts, &cut_rows] {
                    let points: Vec<_> = rectangle([0., sign], [-1., 1.])
                        .into_iter()
                        .map(|p| p - 0.125 * Z)
                        .collect();
                    check_points(contact, child, &points);
                    for row in contact.iter().flatten() {
                        let point = row.site.point;
                        let q = pose.point(point.local[child]);
                        let p = dvec3(q.x, q.y, -0.125);
                        assert!(row.normals[parent].abs_diff_eq(Z, 1e-13));
                        assert!(row.normals[child].abs_diff_eq(child_n, 1e-13));
                        assert!((point.gap - (q.z - p.z)).abs() < 1e-13);
                        assert!(point.local[parent].abs_diff_eq(p, 1e-12));
                        let arm = (point.local[parent] + q) * 0.5 - pivot;
                        assert!(
                            arm.cross(row.normals[parent])
                                .abs_diff_eq((p - pivot).cross(Z), 1e-12)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a_masked_rim_cannot_redirect_another_source_or_fill_an_open_strip() {
    let disk = tree(vec![slab(-1., 1., -0.125, 0.125)], false);
    let base = slab(-1., 1., -1., -0.125);
    let deck = tree(vec![base.clone(), base.clone()], false);
    let one = tree(vec![base], false);
    for reverse in [false, true] {
        let parent = reverse as usize;
        let pose = offset_mount_pose(1.);
        let view = pair(&deck, &disk, pose, reverse);
        let mut mask = Exclusion {
            parent,
            housing: Housing::Raw(Raw(0)),
            head_local: Aabb::from(&slab(-1., 0., -0.125, 0.125)),
        };
        let normal = pose.rotation * Z;
        let other = face(&view, reverse, Merged(1), normal, None);
        assert!(!other.vertices.is_empty());
        assert_eq!(other, face(&view, reverse, Merged(1), normal, Some(&mask)));
        let view = pair(&one, &disk, Pose::IDENTITY, reverse);
        mask.head_local = Aabb::from(&slab(-0.2, 0.2, -0.125, 0.125));
        let allowed = rows(&view, &solve(&view, Some(&mask)), 0.);
        let points: Vec<_> = [-1., -0.2, 0.2, 1.]
            .into_iter()
            .flat_map(|x| [-1., 1.].map(|y| dvec3(x, y, -0.125)))
            .collect();
        check_points(&allowed, 1 - parent, &points);
        assert!(allowed.iter().all(|group| group.iter().all(
            |row| row.site.point.local[1 - parent].x * group[0].site.point.local[1 - parent].x > 0.
        )));
    }
}

fn moving_contact(
    pair: &PairView,
    mask: Option<&Exclusion>,
    velocity: impl Fn(DVec3) -> DVec3,
) -> Patches {
    let mut patches = Patches::default();
    let leaves = pair.sides.map(|v| v.leaf(Merged(0)));
    let mut points = Vec::new();
    assert_eq!(
        convex::verify_motion(leaves, pair.b_in_a, 0., &[], &mut points, &velocity),
        Decision::Replace
    );
    exposed_motion(pair, [Merged(0); 2], &points, mask, &mut patches, velocity);
    patches
}

#[test]
fn a_common_edge_must_choose_its_motion_axis_on_the_permitted_endpoints() {
    let h = DVec3::splat(0.5);
    let cube = tree(vec![Collider::cuboid(-h, h)], false);
    let cut = tree(vec![Collider::cuboid((-h).with_z(0.), h)], false);
    let offset = dvec3(1., 1., 0.25);
    let mut failures = Vec::new();
    for reverse in [false, true] {
        let parent = reverse as usize;
        let child = 1 - parent;
        let mask = Exclusion {
            parent,
            housing: Housing::Raw(Raw(0)),
            head_local: Aabb {
                min: -DVec3::ONE,
                max: DVec3::ONE.with_z(0.),
            },
        };
        let all = Exclusion {
            head_local: Aabb {
                min: -DVec3::ONE,
                max: DVec3::ONE,
            },
            ..mask
        };
        for vy in [1., -3.] {
            for (name, body, filter, z0) in [
                ("whole", &cube, None, -0.5),
                ("excluded", &cube, Some(&all), 0.),
                ("cut", &cut, None, 0.),
                ("masked", &cube, Some(&mask), 0.),
            ] {
                let pair = pair(
                    &cube,
                    body,
                    Pose {
                        translation: offset,
                        ..Pose::IDENTITY
                    },
                    reverse,
                );
                let velocity = |local| {
                    let b = if reverse { local } else { local - offset };
                    let v = dvec3(-1., vy, 0.) + (-8. * X).cross(b);
                    if reverse { -v } else { v }
                };
                let patches = moving_contact(&pair, filter, velocity);
                if name == "excluded" {
                    assert!(patches.pieces.is_empty());
                    continue;
                }
                let contacts = rows(&pair, &patches, 1e-13);
                check_points(&contacts, child, &[z0, 0.25].map(|z| dvec3(-0.5, -0.5, z)));
                let min_rate = contacts
                    .iter()
                    .flatten()
                    .map(|row| {
                        let w = row.site.point;
                        assert!(w.gap.abs() < 1e-13);
                        velocity(w.local[0]).dot(w.n_a)
                    })
                    .reduce(f64::min)
                    .unwrap();
                let expected = (vy + 8. * z0).max(-1.);
                if (min_rate - expected).abs() > 1e-12 {
                    failures.push((name, reverse, vy, min_rate, expected));
                }
            }
        }
    }
    assert!(failures.is_empty(), "裁后棱速度错误 {failures:?}");
}

#[test]
fn a_tilted_incident_face_chooses_on_its_touching_edge_and_reprojects_the_other_end() {
    let h = DVec3::splat(0.5);
    let cube = tree(vec![Collider::cuboid(-h, h)], false);
    let cut = tree(vec![Collider::cuboid((-h).with_z(0.), h)], false);
    let rotation = DQuat::from_rotation_z(0.3);
    let placement = Pose {
        rotation,
        translation: dvec3(0.5, 0.5, 0.25) - rotation * dvec3(-0.5, 0.5, 0.),
    };
    let mut failed = Vec::new();
    for reverse in [false, true] {
        let parent = reverse as usize;
        let mask = Exclusion {
            parent,
            housing: Housing::Raw(Raw(0)),
            head_local: Aabb {
                min: -DVec3::ONE,
                max: DVec3::ONE.with_z(0.),
            },
        };
        let velocity = |p: DVec3| {
            let offset = if reverse {
                rotation * p
            } else {
                p - placement.translation
            };
            let v = dvec3(-0.1, 1., 0.) + (-8. * X).cross(offset);
            if reverse {
                rotation.conjugate() * -v
            } else {
                v
            }
        };
        let sample = |child: &LocalTree, filter: Option<&Exclusion>| {
            let pair = pair(&cube, child, placement, reverse);
            let patches = moving_contact(&pair, filter, velocity);
            let samples = rows(&pair, &patches, f64::INFINITY);
            let edge = rows(&pair, &patches, 1e-13);
            check_points(&edge, parent, &[0.25, 0.5].map(|z| dvec3(0.5, 0.5, z)));
            samples.into_iter().flatten().collect::<Vec<_>>()
        };
        let reference = sample(&cut, None);
        let masked = sample(&cube, Some(&mask));
        assert_eq!(reference.len(), 4);
        assert_eq!(masked.len(), 4);
        for row in reference {
            assert!(row.normals[parent].abs_diff_eq(rotation * X, 1e-12));
            if !masked.iter().any(|r| {
                r.normals[parent].abs_diff_eq(row.normals[parent], 1e-12)
                    && coincident(r.site.point.local, row.site.point.local)
                    && (r.site.point.gap - row.site.point.gap).abs() < 1e-13
            }) {
                failed.push((
                    parent,
                    masked[0].normals[parent],
                    row.normals[parent],
                    row.site.point.gap,
                ));
            }
        }
    }
    assert!(failed.is_empty(), "斜入射面双锚未重投影 {failed:?}");
}

#[test]
fn a_projected_edge_can_become_a_face_or_keep_a_real_incoming_endpoint() {
    let h = DVec3::splat(0.5);
    let cube = tree(vec![Collider::cuboid(-h, h)], false);
    let rotation = DQuat::from_rotation_z(0.3);
    let placement = Pose {
        rotation,
        translation: dvec3(0.5, 0.5, 0.25) - rotation * dvec3(-0.5, 0.5, 0.),
    };
    for reverse in [false, true] {
        let parent = reverse as usize;
        let mask = Exclusion {
            parent,
            housing: Housing::Raw(Raw(0)),
            head_local: Aabb {
                min: -DVec3::ONE,
                max: DVec3::ONE.with_z(0.),
            },
        };
        let pair = pair(&cube, &cube, placement, reverse);
        for (vy, wy, original_kind) in [(1., -1., Kind::Segment), (0.1, 0., Kind::Face)] {
            let velocity = |p: DVec3| {
                let r = if reverse {
                    rotation * p
                } else {
                    p - placement.translation
                };
                let v = dvec3(-0.1, vy, 0.) + dvec3(-8., wy, 0.).cross(r);
                if reverse {
                    rotation.conjugate() * -v
                } else {
                    v
                }
            };
            let whole = moving_contact(&pair, None, velocity);
            assert_eq!(whole.pieces[0].kind, original_kind);
            let projected = moving_contact(&pair, Some(&mask), velocity);
            assert_eq!(projected.pieces.len(), 1);
            assert_eq!(projected.pieces[0].kind, Kind::Face);
            let all = rows(&pair, &projected, f64::INFINITY);
            check_points(
                &all,
                parent,
                &[
                    dvec3(0.5, 0.5, 0.25),
                    dvec3(0.5, 0.5, 0.5),
                    dvec3(0.5, -0.5, 0.25),
                    dvec3(0.5, -0.5, 0.5),
                ],
            );
            let mut incoming = 0;
            for row in all.iter().flatten() {
                let w = row.site.point;
                let p = w.local[parent];
                assert!(row.normals[parent].abs_diff_eq(rotation * X, 1e-13));
                assert!((w.gap - (0.5 - p.y) * 0.3_f64.sin()).abs() < 1e-13);
                if w.gap.abs() < 1e-13 && velocity(w.local[0]).dot(w.n_a) < 0. {
                    incoming += 1;
                }
            }
            assert_eq!(incoming, usize::from(vy == 0.1));
        }
    }
}

#[test]
fn a_unique_face_interior_support_never_samples_a_motion_cone() {
    let h = DVec3::splat(0.5);
    let cube = tree(vec![Collider::cuboid(-h, h)], false);
    for reverse in [false, true] {
        let parent = reverse as usize;
        let mask = Exclusion {
            parent,
            housing: Housing::Raw(Raw(0)),
            head_local: Aabb {
                min: -DVec3::ONE,
                max: DVec3::ONE.with_z(0.),
            },
        };
        for angle in [0., 0.3] {
            let rotation = DQuat::from_rotation_z(angle);
            let placement = Pose {
                rotation,
                translation: dvec3(0.5, 0., 0.25) - rotation * dvec3(-0.5, 0.5, 0.),
            };
            let view = pair(&cube, &cube, placement, reverse);
            let patches = moving_contact(&view, Some(&mask), |_| panic!("唯一面内支撑不应查速度"));
            let actual = rows(&view, &patches, 1e-13);
            let ys: &[f64] = if angle == 0. { &[-0.5, 0.] } else { &[0.] };
            let expected: Vec<_> = ys
                .iter()
                .flat_map(|&y| [0.25, 0.5].map(|z| dvec3(0.5, y, z)))
                .collect();
            check_points(&actual, parent, &expected);
            assert!(
                actual
                    .iter()
                    .flatten()
                    .all(|r| r.normals[parent].abs_diff_eq(X, 1e-13))
            );
        }
    }
}

#[test]
fn disconnected_allowed_edge_intervals_have_independent_motion_axes() {
    let h = DVec3::splat(0.5);
    let cube = tree(vec![Collider::cuboid(-h, h)], false);
    let offset = dvec3(1., 1., 0.25);
    for reverse in [false, true] {
        let parent = reverse as usize;
        let child = 1 - parent;
        let mask = Exclusion {
            parent,
            housing: Housing::Raw(Raw(0)),
            head_local: Aabb {
                min: (-h).with_z(-0.25),
                max: h.with_z(0.),
            },
        };
        let view = pair(
            &cube,
            &cube,
            Pose {
                translation: offset,
                ..Pose::IDENTITY
            },
            reverse,
        );
        let velocity = |local| {
            let b = if reverse { local } else { local - offset };
            let v = dvec3(-1., 1., 0.) + (-8. * X).cross(b);
            if reverse { -v } else { v }
        };
        let patches = moving_contact(&view, Some(&mask), velocity);
        let contacts = rows(&view, &patches, 1e-13);
        assert_eq!(contacts.len(), 2);
        check_points(
            &contacts,
            child,
            &[-0.5, -0.25, 0., 0.25].map(|z| dvec3(-0.5, -0.5, z)),
        );
        for group in contacts {
            assert_eq!(group.len(), 2);
            for row in group {
                let p = row.site.point;
                let expected = if p.local[child].z < 0. { X } else { Y };
                assert!(row.normals[parent].abs_diff_eq(expected, 1e-13));
                assert!(row.normals[child].abs_diff_eq(-expected, 1e-13));
                assert!(p.local[parent].abs_diff_eq(p.local[child] + offset, 1e-13));
                assert_eq!(p.gap, 0.);
            }
        }
    }
}

#[test]
fn permitted_rings_preserve_the_original_surface_without_creating_a_cut_wall() {
    let h = DVec3::splat(0.5);
    let cube = Collider::cuboid(-h, h);
    let head = Aabb {
        min: -h,
        max: h.with_y(0.),
    };
    let mut area = 0.;
    permitted_faces(&cube, head, |normal, ring| {
        assert!(normal != -Y);
        assert!(ring.iter().all(|&p| p.y >= 0. && normal.dot(p) == 0.5));
        let cross = ring
            .iter()
            .zip(ring.iter().cycle().skip(1))
            .map(|(&a, &b)| a.cross(b))
            .sum::<DVec3>();
        assert!(cross.dot(normal) > 0.);
        area += 0.5 * cross.dot(normal);
    });
    assert_eq!(area, 3.);
    permitted_faces(&cube, Aabb { min: -h, max: h }, |_, _| {
        panic!("完全遮蔽仍有候选")
    });
}

#[test]
fn excluded_entry_does_not_hide_the_later_rim_inside_the_same_leaf() {
    let half = dvec3(0.125, 0.5, 0.5);
    let wall = tree(
        vec![Collider::cuboid(dvec3(1., -2., -1.), dvec3(2., 2., 1.))],
        false,
    );
    let disk = tree(vec![Collider::cuboid(-half, half)], false);
    for reverse in [false, true] {
        let parent = reverse as usize;
        let rotation = DQuat::from_rotation_z(0.6_f64.atan2(0.8));
        let mask = Exclusion {
            parent,
            housing: Housing::Raw(Raw(0)),
            head_local: Aabb {
                min: -half,
                max: half.with_y(0.),
            },
        };
        for (x, filter, entry) in [
            (0.6, None, Some(-0.325)),
            (0.6, Some(&mask), None),
            (0.9, Some(&mask), Some(0.075)),
        ] {
            let view = pair(
                &wall,
                &disk,
                Pose {
                    rotation,
                    translation: X * x,
                },
                reverse,
            );
            let velocity = |_| {
                if reverse {
                    rotation.conjugate() * -X
                } else {
                    X
                }
            };
            let patches = moving_contact(&view, filter, velocity);
            let contacts = rows(&view, &patches, 1e-12);
            if let Some(y) = entry {
                check_points(&contacts, parent, &[-0.5, 0.5].map(|z| dvec3(1., y, z)));
                for row in contacts.iter().flatten() {
                    assert!(row.site.point.gap.abs() < 1e-12);
                    assert!(row.normals[parent].abs_diff_eq(-X, 1e-12));
                }
            } else {
                assert!(contacts.is_empty());
            }
        }
    }
}

#[test]
fn exclusion_tracks_the_housing_source_and_leaves_coincident_parts_untouched() {
    let cargo = tree(vec![slab(-0.5, 0.5, 0., 1.)], false);
    let housing = SourceKey::Part { part: 9, piece: 0 };
    for overlap in [false, true] {
        let mut parts = vec![(9, 0, slab(-1., 1., -1., 0.))];
        if overlap {
            parts.push((2, 0, slab(-1., 1., -1., 0.)));
        }
        for flip in [false, true] {
            if flip {
                parts.reverse();
            }
            let deck = Geometry::default().sourced_tree(
                GridKey(1),
                Revision::new(1),
                Generation(1),
                parts.clone(),
                None,
            );
            for reverse in [false, true] {
                let pair = pair(&deck, &cargo, Pose::IDENTITY, reverse);
                let parent = reverse as usize;
                let mask = Exclusion {
                    parent,
                    housing: Housing::Source(housing),
                    head_local: Aabb {
                        min: dvec3(-1., -1., 0.),
                        max: dvec3(0., 1., 1.),
                    },
                };
                let out = solve(&pair, Some(&mask));
                let expected = rectangle([if overlap { -0.5 } else { 0. }, 0.5], [-1., 1.]);
                let selected = rows(&pair, &out, RIGID_CONTACT_M);
                check_points(&selected, parent, &expected);
                for site in &out.vertices {
                    let key = site.source[parent].unwrap();
                    assert_eq!(deck.raw_for(key), Some(site.raw[parent]));
                    if key == housing {
                        assert!(site.point.local[parent].x >= 0.);
                    }
                }
                let full = Exclusion {
                    head_local: Aabb {
                        min: dvec3(-1., -1., 0.),
                        max: dvec3(1., 1., 1.),
                    },
                    ..mask
                };
                let out = solve(&pair, Some(&full));
                assert_eq!(out.pieces.is_empty(), !overlap);
                assert!(
                    out.vertices
                        .iter()
                        .all(|site| site.source[parent] != Some(housing))
                );
            }
        }
    }
}

fn tile(kind: ShapeKind, base: Face) -> Symbol {
    Symbol::new(
        StateId::for_orientation(
            kind,
            Orientation {
                base,
                spin: Spin::Deg0,
            },
        ),
        MaterialId(1),
    )
}

#[test]
fn mixed_foot_retains_the_actual_hull_vertices_and_the_missing_corner() {
    for kind in [ShapeKind::Ramp, ShapeKind::InnerCorner] {
        for missing in [false, true] {
            for flip in [false, true] {
                let mut cells = Vec::new();
                for x in -1..=1 {
                    for y in 0..=1 {
                        if !missing || x != -1 || y != 0 {
                            cells.extend(cell_colliders(
                                IVec3::new(x, y, -1),
                                tile(ShapeKind::InnerCorner, Face::PosZ),
                            ));
                        }
                    }
                }
                let deck = tree(cells, flip);
                let mut feet = vec![Collider::cuboid(O, DVec3::splat(CELL))];
                feet.extend(cell_colliders(IVec3::X, tile(kind, Face::NegZ)));
                let cargo = tree(feet, flip);
                let pose = Pose {
                    translation: CELL * dvec3(-0.5, 0.25, 0.),
                    ..Pose::IDENTITY
                };
                for reverse in [false, true] {
                    let pair = pair(&deck, &cargo, pose, reverse);
                    let actual = rows(&pair, &solve(&pair, None), RIGID_CONTACT_M);
                    let i = reverse as usize;
                    let mut expected = rectangle([-0.5, 1.5], [0.25, 1.25]);
                    if missing {
                        expected.remove(0);
                        expected.extend([
                            dvec3(-0.5, 1., 0.),
                            dvec3(0., 0.25, 0.),
                            dvec3(0., 1., 0.),
                        ]);
                    }
                    if kind == ShapeKind::InnerCorner {
                        expected.extend([dvec3(0.5, 0.25, 0.), dvec3(0.5, 1.25, 0.)]);
                    }
                    let expected: Vec<_> = expected.iter().map(|p| *p * CELL).collect();
                    check_points(&actual, i, &expected);
                }
            }
        }
    }
}

fn mixed_foot() -> LocalTree {
    let mut leaves = vec![Collider::cuboid(O, DVec3::splat(CELL))];
    leaves.extend(cell_colliders(
        IVec3::X,
        tile(ShapeKind::InnerCorner, Face::NegZ),
    ));
    tree(leaves, false)
}

fn drop_deck() -> LocalTree {
    use ShapeKind::{InnerCorner as I, OuterCorner as C, Ramp as R};
    // PVS-GEN-002 seed 0，冻结原秩，以便对照 hit、候选与实解。
    let cells = [
        [(R, 0), (I, 1), (I, 2), (R, 1), (I, 1), (I, 1)],
        [(R, 0), (C, 0), (I, 3), (R, 1), (C, 2), (C, 0)],
        [(I, 1), (R, 1), (R, 2), (R, 0), (I, 0), (C, 2)],
        [(C, 2), (I, 0), (R, 0), (R, 0), (I, 0), (C, 1)],
        [(R, 1), (C, 3), (C, 3), (R, 3), (I, 0), (I, 1)],
        [(R, 3), (I, 2), (R, 0), (C, 1), (R, 2), (C, 0)],
    ];
    let mut deck = Vec::new();
    for (x, column) in cells.into_iter().enumerate() {
        for (y, (kind, spin)) in column.into_iter().enumerate() {
            let orientation = Orientation {
                base: Face::PosZ,
                spin: Spin::ALL[spin],
            };
            deck.extend(cell_colliders(
                IVec3::new(x as i32 - 3, y as i32 - 3, -1),
                Symbol::new(StateId::for_orientation(kind, orientation), MaterialId(1)),
            ));
        }
    }
    tree(deck, false)
}

fn check_arrival(pose: Pose, v: DVec3, w: DVec3, floor_raw: Raw, expected: [DVec3; 2]) {
    let (deck, cargo) = (drop_deck(), mixed_foot());
    let center = pose.point(dvec3(0.109375, 0.059375, 0.05625));
    let at = |p| v + w.cross(p - center);
    let rim = expected[0];
    assert!(pose.point(rim).z.abs() < 1e-15 && at(pose.point(rim)).z < 0.);
    let results = [false, true].map(|reverse| {
        let pair = pair(&deck, &cargo, pose, reverse);
        let velocity = |p| {
            if reverse {
                pose.rotation.conjugate() * -at(pose.point(p))
            } else {
                at(p)
            }
        };
        let mut patches = Patches::default();
        let mut points = Vec::new();
        candidates(&pair, 0.015, |leaves| {
            let shapes = std::array::from_fn(|i| pair.sides[i].leaf(leaves[i]));
            if convex::verify_motion(shapes, pair.b_in_a, 0.015, &[], &mut points, velocity)
                == Decision::Replace
            {
                exposed_motion(&pair, leaves, &points, None, &mut patches, velocity);
            }
        });
        let i = usize::from(reverse);
        let mut selected = Vec::new();
        let mut origins = [O; 2];
        origins[1 - i] = pose.translation;
        let eligible = |s: &Site| {
            let leaves = std::array::from_fn(|j| pair.sides[j].raw(s.raw[j]));
            s.point.gap <= contact_roundoff(origins, leaves)
        };
        assert!(patches.vertices.iter().any(|s| eligible(s)
            && s.raw[i] == floor_raw
            && s.point.local[1 - i].abs_diff_eq(rim, 1e-13)
            && s.raw[1 - i] != Raw(0)));
        group(&pair, &patches, eligible, |rows| {
            selected.extend_from_slice(rows)
        });
        selected
    });
    assert_eq!(
        results.each_ref().map(Vec::len),
        [expected.len(); 2],
        "{results:?}"
    );
    for (i, selected) in results.iter().enumerate() {
        for p in expected {
            let q = pose.point(p);
            let row = selected
                .iter()
                .find(|r| r.site.point.local[1 - i].abs_diff_eq(p, 1e-13))
                .unwrap();
            assert!(row.site.point.local[i].abs_diff_eq(dvec3(q.x, q.y, 0.), 1e-13));
            assert!(row.normals[i].abs_diff_eq(Z, 1e-13));
            assert!(row.normals[1 - i].abs_diff_eq(pose.rotation.conjugate() * -Z, 1e-13));
            assert!((row.site.point.gap - q.z).abs() < 1e-14);
            if p == rim {
                assert_eq!(row.site.raw[i], floor_raw);
            }
        }
    }
}

#[test]
fn the_positive_y_profile_vertex_survives_the_first_rocking_impact() {
    check_arrival(
        Pose {
            translation: dvec3(
                0.013190930132667497,
                0.003271776820993638,
                2.604177489452797e-5,
            ),
            rotation: DQuat::from_xyzw(
                -8.533402336977525e-5,
                -7.26038200978645e-5,
                0.5947474445307823,
                0.8039125976565448,
            ),
        },
        dvec3(
            0.00016844584116723526,
            0.007144077174211452,
            -0.02459614265115344,
        ),
        dvec3(
            -0.11223842535415479,
            0.1584520403268492,
            0.024044446457589463,
        ),
        Raw(23),
        [CELL * (X + Y), CELL * Y],
    );
}

#[test]
fn the_negative_y_profile_vertex_survives_the_late_rocking_impact() {
    check_arrival(
        Pose {
            translation: dvec3(
                0.013079865209178853,
                0.0033918555379564425,
                2.6275257872243607e-9,
            ),
            rotation: DQuat::from_xyzw(
                1.799570284144799e-8,
                2.6390342909539323e-8,
                0.5948148169444408,
                0.8038627579029586,
            ),
        },
        dvec3(
            0.003980536428886012,
            -0.004132571161743915,
            -0.01191578403438976,
        ),
        dvec3(
            0.20006685625147783,
            0.11763112327586414,
            -0.03098231315017332,
        ),
        Raw(29),
        [CELL * X, 2. * CELL * X],
    );
}

#[test]
fn an_incident_tilt_preserves_the_profile_but_not_the_paving_seams() {
    let mixed = mixed_foot();
    let solid = tree(vec![Collider::cuboid(O, CELL * dvec3(2., 1., 1.))], false);
    let l = CELL * 0.5;
    let r = CELL * 1.5;
    let whole = vec![slab(-1., 1., -1., 0.)];
    let split = vec![slab(-1., l, -1., 0.), slab(l, 1., -0.5, 0.)];
    let overhang = vec![slab(-1., r, -1., 0.)];
    let step = vec![slab(-1., r, -1., 0.), slab(r, 1., -1., -CELL)];
    let slot = vec![slab(-1., l, -1., 0.), slab(r, 1., -1., 0.)];
    for angle in [0., -6e-8, 6e-8] {
        let rotation = DQuat::from_rotation_x(angle);
        let pose = Pose {
            rotation,
            translation: Z * -(rotation * (CELL * Y)).z.min(0.),
        };
        let check = |tiles: &[Collider], foot: &LocalTree, xs: &[f64]| {
            let expected: Vec<_> = xs
                .iter()
                .flat_map(|&x| [0., CELL].map(|y| pose.point(dvec3(x, y, 0.))))
                .collect();
            for flip in [false, true] {
                check_support(&tree(tiles.to_vec(), flip), foot, pose, &expected);
            }
        };
        for plane in [&whole, &split] {
            check(plane, &solid, &[0., 2. * CELL]);
            check(plane, &mixed, &[0., CELL, 2. * CELL]);
        }
        for cut in [&overhang, &step] {
            check(cut, &solid, &[0., r]);
            check(cut, &mixed, &[0., CELL, r]);
        }
        for foot in [&mixed, &solid] {
            check(&slot, foot, &[0., l, r, 2. * CELL]);
        }
    }
}

fn overhanging_wing(tilt: f64, yaw: f64) -> (LocalTree, Vec<Collider>, Pose, [DVec3; 4]) {
    let r = 1.5 * CELL;
    let (s, c) = yaw.sin_cos();
    let (t, q) = tilt.sin_cos();
    let tx = r - c * r + s * q * CELL * 0.5;
    let pose = Pose {
        translation: dvec3(tx, 0., -CELL * t.min(0.)),
        rotation: DQuat::from_rotation_z(yaw) * DQuat::from_rotation_x(tilt),
    };
    let (board, far) = if tilt < 0. {
        (slab(-1., r, -1., 0.), CELL)
    } else {
        (slab(r, 1., -1., 0.), 2. * CELL)
    };
    let cut = |y| dvec3((r - tx + s * q * y) / c, y, 0.);
    let corners = [far * X, far * X + CELL * Y, cut(0.), cut(CELL)];
    let wing = cell_colliders(IVec3::X, tile(ShapeKind::InnerCorner, Face::NegZ));
    (tree(vec![board], false), wing, pose, corners)
}

fn cold_and_warm(pair: &PairView, mask: Option<&Exclusion>, mut check: impl FnMut(&Patches)) {
    let mut passes = [Patches::default(), Patches::default()];
    candidates(pair, 0.015, |leaves| {
        let shapes = std::array::from_fn(|i| pair.sides[i].leaf(leaves[i]));
        let mut previous = Vec::new();
        for pass in &mut passes {
            let mut next = Vec::new();
            match convex::verify(shapes, pair.b_in_a, 0.015, &previous, &mut next) {
                Decision::Separate => return,
                Decision::Keep => assert!(!previous.is_empty()),
                Decision::Replace => previous = next,
            }
            exposed(pair, leaves, &previous, mask, pass);
        }
    });
    for pass in &passes {
        check(pass);
    }
}

#[test]
fn a_buried_diagonal_recovers_the_opposite_rim_after_yaw_and_tilt() {
    for tilt in [-6e-8, 6e-8] {
        for yaw in [-0.17, 0., 0.17] {
            let (deck, wing, pose, corners) = overhanging_wing(tilt, yaw);
            for flip in [false, true] {
                let foot = tree(wing.clone(), flip);
                for reverse in [false, true] {
                    let pair = pair(&deck, &foot, pose, reverse);
                    let i = reverse as usize;
                    let mask = Exclusion {
                        parent: i,
                        housing: Housing::Raw(Raw(0)),
                        head_local: Aabb::from(&slab(-1., 0., -1., 1.)),
                    };
                    for exclude in [None, Some(&mask)] {
                        cold_and_warm(&pair, exclude, |pass| {
                            let result = rows(&pair, pass, RIGID_CONTACT_M);
                            check_points(&result, 1 - i, &corners);
                            for p in corners {
                                let q = pose.point(p);
                                assert!(
                                    result.iter().flatten().any(|row| {
                                        let w = row.site.point;
                                        w.local[1 - i].abs_diff_eq(p, 1e-12)
                                            && w.local[i].abs_diff_eq(q - q.z * Z, 1e-12)
                                            && row.normals[i].abs_diff_eq(Z, 1e-12)
                                            && (w.gap - q.z).abs() < 1e-14
                                    }),
                                    "{tilt} {yaw} {flip} {reverse} {p:?} {pass:?}"
                                );
                            }
                        });
                    }
                }
            }
        }
    }
}

#[test]
fn a_third_support_changes_the_axis_only_past_the_opposite_rim() {
    for tilt in [-6e-8, 6e-8] {
        let (_, wing, pose, _) = overhanging_wing(tilt, 0.);
        let edge = usize::from(tilt > 0.);
        let r = CELL * 1.5;
        let (lo, hi) = if tilt < 0. {
            (dvec3(-1., -1., -1.), dvec3(r, 1.25 * CELL, 0.))
        } else {
            (dvec3(r, -0.25 * CELL, -1.), dvec3(1., 1., 0.))
        };
        let deck = tree(vec![Collider::cuboid(lo, hi)], false);
        for (extra, gap, step) in [
            (0.01, 0., 0.),
            (0.1, 0., 0.),
            (0.1, 1e-6, 0.),
            (0.1, 0., 1e-5),
        ] {
            let (y0, y1) = if tilt < 0. {
                (CELL + gap, CELL + extra)
            } else {
                (-extra, -gap)
            };
            let mut parts = wing.clone();
            parts.push(Collider::cuboid(
                dvec3(CELL, y0, step),
                dvec3(2. * CELL, y1, CELL + step),
            ));
            for flip in [false, true] {
                let foot = tree(parts.clone(), flip);
                for reverse in [false, true] {
                    let view = pair(&deck, &foot, pose, reverse);
                    let i = reverse as usize;
                    let mut leaves = [Merged(0); 2];
                    leaves[1 - i] = Merged(if flip { 2 - edge } else { edge });
                    let shapes = std::array::from_fn(|j| view.sides[j].leaf(leaves[j]));
                    let mut points = Vec::new();
                    assert_eq!(
                        convex::verify(shapes, view.b_in_a, 0.015, &[], &mut points),
                        Decision::Replace
                    );
                    assert_eq!(points.len(), 1);
                    let mask = Exclusion {
                        parent: 1 - i,
                        housing: Housing::Raw(Raw(if flip { 0 } else { 2 })),
                        head_local: Aabb::from(&slab(-1., 1., -1., 1.)),
                    };
                    for excluded in [None, Some(&mask)] {
                        let axis = seam_axis(&view, leaves, &points, excluded).unwrap();
                        let support = if gap == 0. && step == 0. && excluded.is_none() {
                            extra
                        } else {
                            0.
                        };
                        let expected = if support > 0.25 * CELL {
                            pose.rotation * Z
                        } else {
                            Z
                        };
                        assert!(
                            normals(&view, axis)[i].abs_diff_eq(expected, 1e-13),
                            "{tilt} {flip} {reverse} {extra} {gap} {step} {excluded:?}: {axis:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a_split_extension_across_a_block_edge_gives_the_same_support_envelope() {
    let width = voxel::BLOCK_SIZE as f64 * CELL;
    for tilt in [-6e-8, 6e-8] {
        let (_, _, mut pose, _) = overhanging_wing(tilt, 0.);
        let sign = -tilt.signum();
        let y = if tilt < 0. { width - CELL } else { width };
        pose.translation -= pose.rotation * (y * Y);
        let origin = IVec3::new(1, (y / CELL) as i32, 0);
        let base = cell_colliders(origin, tile(ShapeKind::InnerCorner, Face::NegZ));
        let r = CELL * 1.5;
        let (lo, hi) = if tilt < 0. {
            (dvec3(-1., -1., -1.), dvec3(r, 1.25 * CELL, 0.))
        } else {
            (dvec3(r, -0.25 * CELL, -1.), dvec3(1., 1., 0.))
        };
        let deck = tree(vec![Collider::cuboid(lo, hi)], false);
        let strip = |a: f64, b: f64| {
            let u = width + sign * a;
            let v = width + sign * b;
            Collider::cuboid(dvec3(CELL, u.min(v), 0.), dvec3(2. * CELL, u.max(v), CELL))
        };
        let distant = slab(12., 13., 0., 1.);
        for split in [false, true] {
            for flip in [false, true] {
                let mut first = base.clone();
                if split {
                    first.push(strip(0., 0.01));
                }
                first.extend([
                    distant.clone(),
                    slab(16., 17., 0., 1.),
                    slab(-16., -15., 0., 1.),
                ]);
                let count = first.len();
                let prefix = tree(first, flip);
                let last = strip(if split { 0.01 } else { 0. }, 0.1);
                let foot = prefix.with_parts([last].into_iter());
                assert_eq!(foot.len(), count + 1);
                assert_eq!(foot.surface_len(), count + 1);
                for reverse in [false, true] {
                    let view = pair(&deck, &foot, pose, reverse);
                    let i = reverse as usize;
                    let edge = usize::from(tilt > 0.);
                    let mut leaves = [Merged(0); 2];
                    leaves[1 - i] = Merged(if flip { count - 1 - edge } else { edge });
                    let shapes = std::array::from_fn(|j| view.sides[j].leaf(leaves[j]));
                    let mut points = Vec::new();
                    assert_eq!(
                        convex::verify(shapes, view.b_in_a, 0.015, &[], &mut points),
                        Decision::Replace
                    );
                    let axis = seam_axis(&view, leaves, &points, None).unwrap();
                    assert!(
                        normals(&view, axis)[i].abs_diff_eq(pose.rotation * Z, 1e-13),
                        "{tilt} {split} {flip} {reverse}: {axis:?}"
                    );
                    if split {
                        let mask = Exclusion {
                            parent: 1 - i,
                            housing: Housing::Raw(Raw(if flip { count - 3 } else { 2 })),
                            head_local: Aabb::from(&slab(-1., 1., -1., 1.)),
                        };
                        let axis = seam_axis(&view, leaves, &points, Some(&mask)).unwrap();
                        assert!(normals(&view, axis)[i].abs_diff_eq(Z, 1e-13));
                    }
                }
            }
        }
    }
}

#[test]
fn a_middle_cover_blocks_the_distant_part_of_the_same_support() {
    for tilt in [-6e-8, 6e-8] {
        let (_, wing, pose, _) = overhanging_wing(tilt, 0.);
        let edge = usize::from(tilt > 0.);
        let r = CELL * 1.5;
        let (lo, hi) = if tilt < 0. {
            (dvec3(-1., -1., -1.), dvec3(r, 1.25 * CELL, 0.))
        } else {
            (dvec3(r, -0.25 * CELL, -1.), dvec3(1., 1., 0.))
        };
        let deck = tree(vec![Collider::cuboid(lo, hi)], false);
        let strip = |start: f64, end: f64, bottom: f64| {
            let (a, b) = if tilt < 0. {
                (CELL + start, CELL + end)
            } else {
                (-end, -start)
            };
            Collider::cuboid(dvec3(CELL, a, bottom), dvec3(2. * CELL, b, 0.02))
        };
        for start in [0.01, 0.06] {
            let mut parts = wing.clone();
            parts.extend([strip(0., 0.1, 0.), strip(start, start + 0.001, -0.001)]);
            for flip in [false, true] {
                let foot = tree(parts.clone(), flip);
                for reverse in [false, true] {
                    let view = pair(&deck, &foot, pose, reverse);
                    let i = reverse as usize;
                    let mut leaves = [Merged(0); 2];
                    leaves[1 - i] = Merged(if flip { 3 - edge } else { edge });
                    let shapes = std::array::from_fn(|j| view.sides[j].leaf(leaves[j]));
                    let mut points = Vec::new();
                    assert_eq!(
                        convex::verify(shapes, view.b_in_a, 0.015, &[], &mut points),
                        Decision::Replace
                    );
                    let axis = seam_axis(&view, leaves, &points, None).unwrap();
                    let expected = if start < CELL * 0.25 {
                        Z
                    } else {
                        pose.rotation * Z
                    };
                    assert!(
                        normals(&view, axis)[i].abs_diff_eq(expected, 1e-13),
                        "{tilt} {start} {flip} {reverse}: {axis:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_real_diagonal_cannot_borrow_support_across_a_gap_step_or_installation_strip() {
    for tilt in [-6e-8, 6e-8] {
        let (deck, wing, pose, _) = overhanging_wing(tilt, 0.12);
        let edge = usize::from(tilt > 0.);
        let other = 1 - edge;
        for reverse in [false, true] {
            let i = reverse as usize;
            let mut leaves = [Merged(0), Merged(edge)];
            if reverse {
                leaves.reverse();
            }
            let full = tree(wing.clone(), false);
            let view = pair(&deck, &full, pose, reverse);
            let shapes = std::array::from_fn(|j| view.sides[j].leaf(leaves[j]));
            let mut points = Vec::new();
            assert_eq!(
                convex::verify(shapes, view.b_in_a, 0.015, &[], &mut points),
                Decision::Replace
            );
            assert_eq!(points.len(), 1);
            let p = points[0];
            assert!(matches!(
                p.feature,
                [Some(Feature::Edge(_)), Some(Feature::Edge(_))]
            ));
            assert!(p.local[1 - i].abs_diff_eq(CELL * dvec3(1.5, 0.5, 0.), 1e-12));
            assert!(!normals(&view, p.n_a)[i].abs_diff_eq(Z, 1e-10));
            let axis = seam_axis(&view, leaves, &points, None).unwrap();
            assert!(normals(&view, axis)[i].abs_diff_eq(Z, 1e-12));
            for parent_leaf in [edge, other] {
                let mask = Exclusion {
                    parent: 1 - i,
                    housing: Housing::Raw(Raw(parent_leaf)),
                    head_local: Aabb::from(&slab(-1., 1., -1., 1.)),
                };
                assert!(seam_axis(&view, leaves, &points, Some(&mask)).is_none());
            }
            for shift in [None, Some(tilt.signum() * X * 1e-6), Some(Z * 1e-5)] {
                let mut parts = vec![wing[edge].clone()];
                if let Some(offset) = shift {
                    let mut neighbor = wing[other].clone();
                    neighbor.min += offset;
                    neighbor.max += offset;
                    let hull = std::sync::Arc::make_mut(neighbor.hull.as_mut().unwrap());
                    for vertex in &mut hull.vertices {
                        *vertex += offset;
                    }
                    parts.push(neighbor);
                }
                let foot = tree(parts, false);
                let solo = pair(&deck, &foot, pose, reverse);
                cold_and_warm(&solo, None, |pass| {
                    let own: Vec<_> = pass
                        .vertices
                        .iter()
                        .filter(|s| s.raw[1 - i] == Raw(0))
                        .collect();
                    assert_eq!(own.len(), 1, "{tilt} {reverse} {shift:?} {pass:?}");
                    assert!(own[0].point.n_a.abs_diff_eq(p.n_a, 1e-12));
                    assert!(coincident(own[0].point.local, p.local));
                });
            }
            for (lo, hi) in [(0., 0.5), (0.4, 0.6), (0.5, 1.), (0.6, 0.7), (0.3, 0.4)] {
                let mask = Exclusion {
                    parent: i,
                    housing: Housing::Raw(Raw(0)),
                    head_local: Aabb {
                        min: dvec3(-1., lo * CELL, -1.),
                        max: dvec3(1., hi * CELL, 1.),
                    },
                };
                assert!(seam_axis(&view, leaves, &points, Some(&mask)).is_none());
                cold_and_warm(&view, Some(&mask), |pass| {
                    assert!(pass.vertices.iter().all(|s| {
                        let y = s.point.local[1 - i].y;
                        y <= lo * CELL + 1e-12 || y >= hi * CELL - 1e-12
                    }));
                    assert!(!pass.vertices.is_empty());
                });
            }
        }
    }
}

fn key(pair: &PairView, reverse: bool, raws: [usize; 2], local: Anchors) -> RowKey {
    let (mut raw, mut local, mut n) = (raws.map(Raw), local, Z);
    if reverse {
        raw.reverse();
        local.reverse();
        n = -Z;
    }
    RowKey {
        site: make_site(pair, raw, n, local),
        normals: normals(pair, n),
        response: pair.response,
    }
}

#[test]
fn slide_history_crosses_only_continuous_allowed_surfaces() {
    let cargo = tree(vec![slab(-1., 1., 0., 1.)], false);
    for reverse in [false, true] {
        for flip in [false, true] {
            for (gap, lip) in [(0., false), (1e-5, false), (0., true)] {
                let mut pieces = vec![slab(-1., -gap, -0.5, 0.), slab(gap, 1., -1., 0.)];
                if lip {
                    pieces.push(slab(-1e-5, 1e-5, 0., 0.01));
                }
                let left = if flip { pieces.len() - 1 } else { 0 };
                let right = if flip { pieces.len() - 2 } else { 1 };
                let deck = tree(pieces, flip);
                let pair = pair(&deck, &cargo, Pose::IDENTITY, reverse);
                let old = key(&pair, reverse, [left, 0], [-0.03335 * X, O]);
                let new = key(&pair, reverse, [right, 0], [0.03335 * X, O]);
                assert_eq!(compatible(&pair, None, &old, &new), gap == 0. && !lip);
                assert_eq!(compatible(&pair, None, &new, &old), gap == 0. && !lip);
            }
        }
        let deck = tree(vec![slab(-1., 1., -1., 0.)], false);
        let pair = pair(&deck, &cargo, Pose::IDENTITY, reverse);
        let mask = Exclusion {
            parent: reverse as usize,
            housing: Housing::Raw(Raw(0)),
            head_local: Aabb {
                min: dvec3(-0.01, -1., 0.),
                max: dvec3(0.01, 1., 0.5),
            },
        };
        let at = |x| key(&pair, reverse, [0; 2], [O, X * x]);
        assert!(!compatible(&pair, Some(&mask), &at(-0.02), &at(0.02)));
        assert!(compatible(&pair, Some(&mask), &at(0.01), &at(0.02)));
        assert!(compatible(&pair, Some(&mask), &at(0.01), &at(0.01)));
        assert!(!compatible(&pair, Some(&mask), &at(0.), &at(0.)));
        assert!(compatible(&pair, None, &at(-0.02), &at(0.02)));
    }
}

#[test]
fn an_overlapping_allowed_part_does_not_license_the_excluded_source() {
    let deck = tree(vec![slab(-1., 1., -1., 0.); 2], false);
    let cargo = tree(vec![slab(-1., 1., 0., 1.)], false);
    for reverse in [false, true] {
        let pair = pair(&deck, &cargo, Pose::IDENTITY, reverse);
        let mask = Exclusion {
            parent: reverse as usize,
            housing: Housing::Raw(Raw(0)),
            head_local: Aabb {
                min: dvec3(-0.5, -0.5, 0.),
                max: dvec3(0.5, 0.5, 0.5),
            },
        };
        let blocked = key(&pair, reverse, [0, 0], [O, O]);
        let allowed = key(&pair, reverse, [1, 0], [O, O]);
        assert!(compatible(&pair, Some(&mask), &allowed, &allowed));
        assert!(!compatible(&pair, Some(&mask), &blocked, &allowed));
        assert!(!compatible(&pair, Some(&mask), &allowed, &blocked));
    }
}

#[test]
fn opposite_quadrants_need_a_chain_of_shared_edges_at_the_corner() {
    let a = Collider::cuboid(dvec3(-1., -1., -1.), O);
    let b = Collider::cuboid(-Z, dvec3(1., 1., 0.));
    let cargo = tree(vec![slab(-1., 1., 0., 1.)], false);
    let corner = tree(vec![Collider::cuboid(O, DVec3::ONE)], false);
    for bridge in [false, true] {
        let mut pieces = vec![a.clone(), b.clone()];
        if bridge {
            pieces.push(Collider::cuboid(dvec3(0., -1., -0.5), X));
        }
        let deck = tree(pieces, false);
        assert_eq!(
            connected_at(&View::Tree(&deck), &Convex::new(&a), &Convex::new(&b), O, Z),
            bridge
        );
        for reverse in [false, true] {
            let view = pair(&deck, &cargo, Pose::IDENTITY, reverse);
            let p = dvec3(0.01, 0.01, 0.);
            let old = key(&view, reverse, [0, 0], [-p, O]);
            let new = key(&view, reverse, [1, 0], [p, O]);
            assert_eq!(compatible(&view, None, &old, &new), bridge);
            assert_eq!(compatible(&view, None, &new, &old), bridge);
            if bridge {
                let at = |translation| {
                    pair(
                        &deck,
                        &corner,
                        Pose {
                            translation,
                            ..Pose::IDENTITY
                        },
                        reverse,
                    )
                };
                let old = key(&at(-p), reverse, [0, 0], [-p, O]);
                let new = key(&at(p), reverse, [1, 0], [p, O]);
                let mask = Exclusion {
                    parent: reverse as usize,
                    housing: Housing::Raw(Raw(2)),
                    head_local: Aabb {
                        min: O,
                        max: DVec3::ONE,
                    },
                };
                assert!(compatible(&at(p), None, &old, &new));
                assert!(
                    !compatible(&at(p), Some(&mask), &old, &new),
                    "禁桥 Raw(2) 不得串联仅共一点的两垫，reverse={reverse}"
                );
                assert!(!compatible(&at(-p), Some(&mask), &new, &old));
            }
        }
    }
}

#[test]
fn only_an_exposed_and_permitted_bridge_carries_history_in_both_orders() {
    let p = dvec3(0.01, 0.01, 0.);
    let corner = tree(vec![Collider::cuboid(O, DVec3::ONE)], false);
    for flip in [false, true] {
        for cover in [None, Some(0.), Some(1e-6)] {
            let mut pieces = vec![
                Collider::cuboid(dvec3(-1., -1., -1.), O),
                Collider::cuboid(-Z, dvec3(1., 1., 0.)),
                Collider::cuboid(dvec3(0., -1., -0.5), X),
            ];
            if let Some(x) = cover {
                pieces.push(Collider::cuboid(dvec3(x, -0.02, 0.), dvec3(0.02, 0., 0.02)));
            }
            let count = pieces.len();
            let id = |j: usize| if flip { count - 1 - j } else { j };
            let deck = tree(pieces, flip);
            for reverse in [false, true] {
                let at = |translation| {
                    pair(
                        &deck,
                        &corner,
                        Pose {
                            translation,
                            ..Pose::IDENTITY
                        },
                        reverse,
                    )
                };
                let old = key(&at(-p), reverse, [id(0), 0], [-p, O]);
                let new = key(&at(p), reverse, [id(1), 0], [p, O]);
                let check = |mask: Option<Exclusion>, allowed: bool| {
                    let exposed = cover != Some(0.);
                    for (a, b, q) in [(old, new, p), (new, old, -p)] {
                        assert_eq!(
                            compatible(&at(q), mask.as_ref(), &a, &b),
                            allowed && exposed,
                            "reverse={reverse} flip={flip} cover={cover:?} mask={mask:?} q={q:?}"
                        );
                    }
                };
                check(None, true);
                for (offset, enabled) in [(0., false), (1e-6, true)] {
                    check(
                        Some(Exclusion {
                            parent: reverse as usize,
                            housing: Housing::Raw(Raw(id(2))),
                            head_local: Aabb {
                                min: offset * X,
                                max: DVec3::splat(0.004),
                            },
                        }),
                        enabled,
                    );
                    check(
                        Some(Exclusion {
                            parent: 1 - reverse as usize,
                            housing: Housing::Raw(Raw(0)),
                            head_local: Aabb {
                                min: dvec3(offset, -0.004, -0.004),
                                max: dvec3(0.004, 0., 0.),
                            },
                        }),
                        enabled,
                    );
                }
            }
        }
    }
}

#[test]
fn a_cut_rim_is_available_only_if_its_permitted_side_is_exposed() {
    let deck = tree(
        vec![
            Collider::cuboid(dvec3(-1., -1., -1.), O),
            Collider::cuboid(-Z, dvec3(1., 1., 0.)),
            Collider::cuboid(dvec3(0., -1., -0.5), X),
        ],
        false,
    );
    let p = dvec3(0.01, 0.01, 0.);
    for cover in [false, true] {
        let mut parts = vec![slab(-1., 1., 0., 1.)];
        if cover {
            parts.push(slab(-1., 0., -0.1, 0.));
        }
        let cargo = tree(parts, false);
        for reverse in [false, true] {
            let at = |translation| {
                pair(
                    &deck,
                    &cargo,
                    Pose {
                        translation,
                        ..Pose::IDENTITY
                    },
                    reverse,
                )
            };
            let old = key(&at(-p), reverse, [0, 0], [-p, O]);
            let new = key(&at(p), reverse, [1, 0], [p, O]);
            let mask = Exclusion {
                parent: reverse as usize,
                housing: Housing::Raw(Raw(2)),
                head_local: Aabb {
                    min: dvec3(0., -1., 0.),
                    max: DVec3::ONE,
                },
            };
            assert_eq!(compatible(&at(p), Some(&mask), &old, &new), !cover);
            assert_eq!(compatible(&at(-p), Some(&mask), &new, &old), !cover);
        }
    }
}

#[test]
fn coincident_sources_compete_only_after_eligibility_and_only_within_the_same_response() {
    let deck = tree(vec![slab(-1., 1., -1., 0.), slab(-1., 1., -1., 0.)], false);
    let cargo = tree(vec![slab(-0.5, 0.5, 0., 1.)], false);
    let pair = pair(&deck, &cargo, Pose::IDENTITY, false);
    let mut patches = solve(&pair, None);
    assert_eq!(patches.pieces.len(), 2);
    for _ in 0..2 {
        for raw in [Raw(0), Raw(1)] {
            let mut selected = Vec::new();
            group(
                &pair,
                &patches,
                |s| s.raw[0] == raw,
                |g| selected.extend_from_slice(g),
            );
            assert_eq!(selected.len(), 4);
            assert!(selected.iter().all(|k| k.site.raw[0] == raw));
        }
        let both = rows(&pair, &patches, RIGID_CONTACT_M);
        assert_eq!(both.len(), 1);
        assert!(both[0].iter().all(|k| k.site.raw[0] == Raw(0)));
        patches.pieces.reverse();
    }
    patches.pieces[0].response = Response(1);
    let both = rows(&pair, &patches, RIGID_CONTACT_M);
    assert_eq!(both.len(), 2);
    assert_ne!(both[0][0].response, both[1][0].response);
}

fn check_support(deck: &LocalTree, cargo: &LocalTree, pose: Pose, support: &[DVec3]) {
    for reverse in [false, true] {
        let pair = pair(deck, cargo, pose, reverse);
        let out = solve(&pair, None);
        let groups = rows(&pair, &out, RIGID_CONTACT_M);
        let i = reverse as usize;
        let actual: Vec<_> = groups
            .iter()
            .flatten()
            .map(|r| (r.site.point.local[i], r.normals[i], r.site.point.gap))
            .collect();
        assert_eq!(actual.len(), support.len(), "{reverse}: {actual:?}");
        for p in support {
            let anchor = dvec3(p.x, p.y, 0.);
            assert!(
                actual
                    .iter()
                    .any(|&(q, n, gap)| q.abs_diff_eq(anchor, 1e-10)
                        && n.abs_diff_eq(Z, 1e-10)
                        && (gap - p.z).abs() < 1e-14),
                "{reverse}: {p:?} missing from {actual:?}"
            );
        }
    }
}

#[test]
fn unequal_deck_does_not_stop_a_sloping_edge_at_the_seam() {
    let deck = tree(
        vec![slab(-2., 0., -0.5, 0.), slab(0., 2., -0.75, 0.)],
        false,
    );
    let half = dvec3(0.5, 0.25, 0.125);
    let cargo = tree(vec![Collider::cuboid(-half, half)], false);
    let rotation = DQuat::from_rotation_y(-5e-9) * DQuat::from_rotation_x(1.6e-4);
    let pose = Pose {
        translation: dvec3(-0.5, -0.25, -2e-9) + rotation * half,
        rotation,
    };
    check_support(
        &deck,
        &cargo,
        pose,
        &[-half, -half + X].map(|p| pose.point(p)),
    );
}

#[test]
fn a_buried_face_axis_recovers_the_short_overhang_only_on_a_continuous_plane() {
    let cargo = tree(
        vec![Collider::cuboid(
            dvec3(-0.0001, -0.5, -0.0002),
            dvec3(0.4, 0.5, 0.2),
        )],
        false,
    );
    for flip in [false, true] {
        for reverse in [false, true] {
            for height in [0., CELL] {
                let deck = tree(
                    vec![slab(-2., 0., -0.5, height), slab(0., 2., -0.75, 0.)],
                    flip,
                );
                let pair = pair(&deck, &cargo, Pose::IDENTITY, reverse);
                let groups = rows(&pair, &solve(&pair, None), RIGID_CONTACT_M);
                let i = reverse as usize;
                if height == 0. {
                    check_points(&groups, i, &rectangle([-0.0001, 0.4], [-0.5, 0.5]));
                    assert!(
                        groups
                            .iter()
                            .flatten()
                            .all(|r| r.normals[i].abs_diff_eq(Z, 1e-13))
                    );
                } else {
                    assert!(
                        groups
                            .iter()
                            .flatten()
                            .any(|r| r.normals[i].abs_diff_eq(X, 1e-13)
                                && r.site.point.local[i].z == height)
                    );
                }
            }
        }
    }
}

#[test]
fn slanted_foot_selects_three_real_corners_before_prediction() {
    let deck = tree(
        vec![
            Collider::cuboid(dvec3(-4., -4., -0.5), dvec3(0., 0., 0.)),
            Collider::cuboid(dvec3(0., -4., -0.75), dvec3(4., 0., 0.)),
        ],
        false,
    );
    let cargo = tree(
        vec![
            Collider::cuboid(dvec3(-0.5, -0.375, 0.), dvec3(0., 0., 0.75)),
            Collider::cuboid(dvec3(-0.5, 0., 0.), dvec3(0., 0.375, 0.75)),
            Collider::cuboid(dvec3(0., -0.375, 0.), dvec3(0.5, 0., 0.75)),
            Collider::cuboid(dvec3(0., 0., 0.), dvec3(0.5, 0.375, 0.75)),
        ],
        false,
    );
    let pose = Pose {
        translation: dvec3(0.04, -1.6, 0.59e-8),
        rotation: DQuat::from_rotation_y(-0.76e-8) * DQuat::from_rotation_x(-0.30e-8),
    };
    let support: Vec<_> = rectangle([-0.5, 0.5], [-0.375, 0.375])
        .into_iter()
        .map(|p| pose.point(p))
        .filter(|p| p.z <= RIGID_CONTACT_M)
        .collect();
    assert_eq!(support.len(), 3);
    check_support(&deck, &cargo, pose, &support);
}

fn tiled(top: ShapeKind, base: ShapeKind) -> (LocalTree, LocalTree) {
    let mut deck = Vec::new();
    for x in -1..=0 {
        for y in -2..=0 {
            deck.extend(cell_colliders(IVec3::new(x, y, -1), tile(base, Face::PosZ)));
        }
    }
    (
        tree(deck, false),
        tree(cell_colliders(IVec3::ZERO, tile(top, Face::NegZ)), false),
    )
}

#[test]
fn rolling_edge_ends_at_the_overhang_in_both_orders() {
    let cargo = tree(
        cell_colliders(IVec3::ZERO, tile(ShapeKind::Ramp, Face::NegZ)),
        false,
    );
    let pose = Pose {
        translation: CELL * dvec3(-0.5, 0.25, 0.),
        rotation: DQuat::from_rotation_x(0.27),
    };
    for complete in [false, true] {
        let mut deck = Vec::new();
        for x in -1..=if complete { 0 } else { -1 } {
            deck.extend(cell_colliders(
                IVec3::new(x, 0, -1),
                tile(ShapeKind::InnerCorner, Face::PosZ),
            ));
        }
        let end = if complete { 0.5 } else { 0. };
        check_support(
            &tree(deck, false),
            &cargo,
            pose,
            &[-0.5, end].map(|x| CELL * dvec3(x, 0.25, 0.)),
        );
    }
}

#[test]
fn tilted_inner_corner_retains_both_local_depths() {
    let (deck, cargo) = tiled(ShapeKind::InnerCorner, ShapeKind::Ramp);
    let rotation = DQuat::from_rotation_z(1.)
        * DQuat::from_rotation_x(-1.6e-4)
        * DQuat::from_rotation_y(-4.5e-8);
    let pose = Pose {
        translation: dvec3(-0.05, -0.102, -7e-10) - rotation * (DVec3::Y * CELL),
        rotation,
    };
    check_support(
        &deck,
        &cargo,
        pose,
        &[DVec3::Y, DVec3::Y + X].map(|p| pose.point(CELL * p)),
    );
}

#[test]
fn the_projection_may_turn_through_a_shared_fan_but_not_a_single_corner() {
    let (source, cargo) = tiled(ShapeKind::Ramp, ShapeKind::InnerCorner);
    let pose = Pose {
        translation: dvec3(0.072, -0.143, 1.5e-8),
        rotation: DQuat::from_rotation_x(-6e-8) * DQuat::from_rotation_z(1.14),
    };
    for (bridge, cover) in [(false, false), (true, false), (true, true)] {
        let mut deck: Vec<_> = [2, 9, 11].map(|k| source.raw(Raw(k)).clone()).into();
        if bridge {
            deck.push(source.raw(Raw(8)).clone());
        }
        if cover {
            let mut lid = source.raw(Raw(8)).clone();
            let offset = 1e-5 * Z;
            lid.min += offset;
            lid.max += offset;
            for p in &mut std::sync::Arc::make_mut(lid.hull.as_mut().unwrap()).vertices {
                *p += offset;
            }
            deck.push(lid);
        }
        for flip in [false, true] {
            let floor = tree(deck.clone(), flip);
            let index = |n| if flip { deck.len() - 1 - n } else { n };
            for reverse in [false, true] {
                let i = reverse as usize;
                let view = pair(&floor, &cargo, pose, reverse);
                let mut leaves = [Merged(0); 2];
                leaves[i] = Merged(index(0));
                let shapes = std::array::from_fn(|j| view.sides[j].leaf(leaves[j]));
                let mut points = Vec::new();
                assert_eq!(
                    convex::verify(shapes, view.b_in_a, 0.015, &[], &mut points),
                    Decision::Replace
                );
                assert_eq!(points.len(), 1);
                assert!(points[0].local[i].abs_diff_eq(-0.0003295680021733749 * Y, 1e-12));
                let mask = bridge.then(|| Exclusion {
                    parent: i,
                    housing: Housing::Raw(Raw(index(3))),
                    head_local: Aabb::from(&slab(-1., 1., -1., 1.)),
                });
                for excluded in [mask.as_ref(), None] {
                    let axis = seam_axis(&view, leaves, &points, excluded).unwrap();
                    let expected = if bridge && !cover && excluded.is_none() {
                        Z
                    } else {
                        pose.rotation * Z
                    };
                    assert!(
                        normals(&view, axis)[i].abs_diff_eq(expected, 1e-13),
                        "{bridge} {cover} {excluded:?} {flip} {reverse}: {axis:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn tilted_ramp_keeps_only_the_supported_edge() {
    let (deck, cargo) = tiled(ShapeKind::Ramp, ShapeKind::InnerCorner);
    let pose = Pose {
        translation: dvec3(0.072, -0.143, 1.5e-8),
        rotation: DQuat::from_rotation_x(-6e-8) * DQuat::from_rotation_z(1.14),
    };
    check_support(
        &deck,
        &cargo,
        pose,
        &[X, X + DVec3::Y].map(|p| pose.point(CELL * p)),
    );
}

#[test]
fn rotating_staggered_inner_corners_keep_the_same_tilted_ramp_edge() {
    let mut tiles = Vec::new();
    for x in -1..=0 {
        for y in -2..=0 {
            let state = StateId::for_orientation(
                ShapeKind::InnerCorner,
                Orientation {
                    base: Face::PosZ,
                    spin: Spin::ALL[(x + 2 * y + 12) as usize % 4],
                },
            );
            tiles.extend(cell_colliders(
                IVec3::new(x, y, -1),
                Symbol::new(state, MaterialId(1)),
            ));
        }
    }
    let local = DQuat::from_rotation_y(0.18);
    let pose = Pose {
        translation: local
            * dvec3(
                0.07058101602731068,
                -0.1427462160759061,
                0.01284360956139291,
            ),
        rotation: local
            * DQuat::from_xyzw(
                -0.048621452038443896,
                -0.07559171917355408,
                0.5387786459830703,
                0.8376391926281324,
            ),
    };
    let cargo = tree(
        cell_colliders(IVec3::ZERO, tile(ShapeKind::Ramp, Face::NegZ)),
        false,
    );
    for flip in [false, true] {
        check_support(
            &tree(tiles.clone(), flip),
            &cargo,
            pose,
            &[X, X + DVec3::Y].map(|p| pose.point(CELL * p)),
        );
    }
}

#[test]
fn an_opening_keeps_the_outer_and_inner_contours_and_never_supports_the_insert() {
    let rim = vec![
        slab(-1., -0.25, -0.5, 0.),
        slab(0.25, 1., -0.5, 0.),
        Collider::cuboid(dvec3(-0.25, -1., -0.25), dvec3(0.25, -0.25, 0.)),
        Collider::cuboid(dvec3(-0.25, 0.25, -0.25), dvec3(0.25, 1., 0.)),
    ];
    let mut expected = rectangle([-0.75, 0.75], [-0.75, 0.75]);
    expected.extend(rectangle([-0.25, 0.25], [-0.25, 0.25]));
    for reverse in [false, true] {
        for flip in [false, true] {
            let deck = tree(rim.clone(), flip);
            for h in [0.125, 0.75] {
                let cargo = tree(
                    vec![Collider::cuboid(dvec3(-h, -h, 0.), dvec3(h, h, 1.))],
                    false,
                );
                let pair = pair(&deck, &cargo, Pose::IDENTITY, reverse);
                let selected = rows(&pair, &solve(&pair, None), RIGID_CONTACT_M);
                if h < 0.25 {
                    assert!(selected.is_empty());
                } else {
                    check_points(&selected, reverse as usize, &expected);
                }
            }
        }
    }
}

#[test]
fn a_partitioned_load_crosses_four_hundred_tiles_without_interior_rows() {
    for unequal in [false, true] {
        let mut tiles = Vec::new();
        for x in -10..10 {
            for y in -10..10 {
                let z = if unequal && (x + y) % 2 != 0 {
                    -0.75
                } else {
                    -0.5
                };
                let p = dvec3(x as f64, y as f64, 0.);
                tiles.push(Collider::cuboid(p + z * Z, p + dvec3(1., 1., 0.)));
            }
        }
        let mut boxes = Vec::new();
        for x in [-9.5, 0.] {
            for y in [-9.5, 0.] {
                boxes.push(Collider::cuboid(
                    dvec3(x, y, 0.),
                    dvec3(x + 9.5, y + 9.5, 1.),
                ));
            }
        }
        for flip in [false, true] {
            let deck = tree(tiles.clone(), flip);
            let cargo = tree(boxes.clone(), !flip);
            for reverse in [false, true] {
                let pair = pair(&deck, &cargo, Pose::IDENTITY, reverse);
                let selected = rows(&pair, &solve(&pair, None), RIGID_CONTACT_M);
                check_points(
                    &selected,
                    reverse as usize,
                    &rectangle([-9.5, 9.5], [-9.5, 9.5]),
                );
                for row in selected.iter().flatten() {
                    for i in 0..2 {
                        let c = pair.sides[i].raw(row.site.raw[i]);
                        let p = row.site.point.local[i];
                        assert!(p.cmpge(c.min).all() && p.cmple(c.max).all());
                        assert!(row.site.point.feature[i].is_some());
                    }
                }
            }
        }
    }
}

fn ramp(lo: f64, hi: f64, rise: f64) -> Collider {
    let tile = Symbol::from_geometry(voxel::Shape::RampUpXPos as u8, 1);
    let mut c = cell_colliders(IVec3::ZERO, tile).remove(0);
    let offset = rise * (X + Z).normalize();
    c.min = dvec3(0., lo, 0.) + offset;
    c.max = dvec3(CELL, hi, CELL) + offset;
    for p in &mut std::sync::Arc::make_mut(c.hull.as_mut().unwrap()).vertices {
        p.y = if p.y == 0. { lo } else { hi };
        *p += offset;
    }
    c
}

fn slope() -> Pose {
    Pose {
        translation: 0.5 * CELL * (X + Z),
        rotation: DQuat::from_mat3(&glam::DMat3::from_cols(
            DVec3::Y,
            (Z - X).normalize(),
            (X + Z).normalize(),
        )),
    }
}

fn check_slope_rows(
    deck: &LocalTree,
    cargo: &LocalTree,
    placement: Pose,
    normal: DVec3,
    expected: &[(DVec3, f64)],
    only_riser: bool,
) {
    let base = Pose {
        rotation: DQuat::from_rotation_z(-0.35) * DQuat::from_rotation_x(0.41),
        translation: dvec3(1.02, -1.66, 0.79),
    };
    let load = Pose {
        rotation: base.rotation * placement.rotation,
        translation: base.point(placement.translation),
    };
    let centers = [
        base.point(dvec3(0.04, -0.023, 0.03)),
        load.point(dvec3(0.008, -0.002, 0.001)),
    ];
    for reversed in [false, true] {
        let mut poses = [base, load];
        let mut views = [View::Tree(deck), View::Tree(cargo)];
        if reversed {
            poses.reverse();
            views.reverse();
        }
        let pair = PairView::new(views, poses, Response(0));
        let i = reversed as usize;
        let out = solve(&pair, None);
        let selected = rows(&pair, &out, RIGID_CONTACT_M);
        let actual: Vec<_> = selected
            .iter()
            .flatten()
            .filter(|r| !only_riser || r.normals[i].abs_diff_eq(normal, 1e-12))
            .map(|row| {
                let p = row.site.point;
                (p.local[i], p.local[1 - i], row.normals[i], p.gap)
            })
            .collect();
        assert_eq!(
            actual.len(),
            expected.len(),
            "reversed={reversed}, {actual:?} {expected:?}"
        );
        for &(a, gap) in expected {
            let b = placement.local(a + normal * gap);
            let expected_mid = base.point(a + normal * (0.5 * gap));
            let (x, y, d, g) = actual
                .iter()
                .copied()
                .find(|(x, _, _, _)| x.abs_diff_eq(a, 1e-11))
                .unwrap_or_else(|| panic!("reversed={reversed}, {a:?} missing in {actual:?}"));
            assert!(
                d.abs_diff_eq(normal, 1e-12) && (g - gap).abs() < 1e-13,
                "{actual:?}"
            );
            assert!(y.abs_diff_eq(b, 1e-11));
            let mid = (base.point(x) + load.point(y)) * 0.5;
            for center in centers {
                let arm = mid - center;
                let expected_arm = expected_mid - center;
                assert!(arm.abs_diff_eq(expected_arm, 1e-11));
                assert!(
                    arm.cross(base.rotation * d)
                        .abs_diff_eq(expected_arm.cross(base.rotation * normal), 1e-11)
                );
            }
        }
    }
}

#[test]
fn inclined_contact_preserves_both_anchors_and_levers_across_real_ramp_tiles() {
    let frame = slope();
    let normal = (X + Z).normalize();
    let half = dvec3(0.04, 0.018, 0.014);
    for slot in [0., 0.01] {
        let tilt = if slot == 0. { -5e-8 } else { 0. };
        let rotation =
            frame.rotation * DQuat::from_rotation_y(tilt) * DQuat::from_rotation_x(1.6e-4);
        let placement = Pose {
            rotation,
            translation: frame.point(dvec3(-half.x, -half.y, -2e-9)) + rotation * half,
        };
        let mut ends = vec![-half.x, half.x];
        if slot > 0. {
            ends.extend([-slot, slot]);
        }
        let expected: Vec<_> = ends
            .into_iter()
            .map(|u| {
                let b = placement.point(dvec3(u, -half.y, -half.z));
                let gap = (b - frame.translation).dot(normal);
                (b - normal * gap, gap)
            })
            .collect();
        for flip in [false, true] {
            let divided = tree(vec![ramp(-0.15, -slot, 0.), ramp(slot, 0.15, 0.)], flip);
            assert_eq!(divided.surface_len(), 2);
            for pieces in [
                vec![Collider::cuboid(-half, half)],
                vec![
                    Collider::cuboid(-half, dvec3(-0.007, half.y, half.z)),
                    Collider::cuboid(dvec3(-0.007, -half.y, -half.z), half + 0.004 * Z),
                ],
            ] {
                let cargo = tree(pieces, flip);
                if slot == 0. {
                    let solid = tree(vec![ramp(-0.15, 0.15, 0.)], false);
                    check_slope_rows(&solid, &cargo, placement, normal, &expected, false);
                    let mut tiles = cell_colliders(
                        IVec3::NEG_Y,
                        Symbol::from_geometry(voxel::Shape::RampUpXPos as u8, 1),
                    );
                    tiles.extend(cell_colliders(
                        IVec3::ZERO,
                        Symbol::from_geometry(voxel::Shape::OuterCornerUpXPosYPos as u8, 1),
                    ));
                    let mixed = tree(tiles, flip);
                    assert_eq!(mixed.surface_len(), 2);
                    check_slope_rows(&mixed, &cargo, placement, normal, &expected, false);
                }
                check_slope_rows(&divided, &cargo, placement, normal, &expected, false);
            }
        }
    }
}

#[test]
fn a_step_between_real_ramps_only_loads_the_exposed_riser() {
    let frame = slope();
    let rise = 0.004;
    let penetration = 0.0001;
    let cargo = tree(
        vec![Collider::cuboid(
            dvec3(-penetration, -0.018, -0.0002),
            dvec3(0.04, 0.018, 0.02),
        )],
        false,
    );
    let mut expected = Vec::new();
    for v in [-0.018, 0.018] {
        for h in [0., rise] {
            expected.push((frame.point(dvec3(0., v, h)), -penetration));
        }
    }
    for flip in [false, true] {
        let deck = tree(vec![ramp(-0.15, 0., rise), ramp(0., 0.15, 0.)], flip);
        check_slope_rows(&deck, &cargo, frame, DVec3::Y, &expected, true);
    }
}

fn tip_body(state: u8, lower: bool, rotation: DQuat, flip: bool) -> (LocalTree, Pose, DVec3) {
    let id = StateId::from_u8(state).unwrap();
    let [x, y, z] = id
        .orientation()
        .unwrap()
        .axes()
        .map(|v| DVec3::from_array(v.map(f64::from)));
    let delta = (z - x - y) * 0.5;
    let point = CELL * (DVec3::splat(0.5) + delta);
    let up = if lower { Z } else { -Z };
    let aligned = DQuat::from_rotation_arc((up + 0.4 * delta).normalize(), up);
    let q = rotation
        * if lower {
            aligned
        } else {
            DQuat::from_rotation_z(0.37) * aligned
        };
    let hulls = cell_colliders(IVec3::ZERO, Symbol::new(id, MaterialId(1)));
    for hull in &hulls {
        let vertices = &hull.hull.as_ref().unwrap().vertices;
        assert!(vertices.contains(&point));
        assert!(
            vertices
                .iter()
                .all(|&p| p == point || (q * (point - p)).dot(rotation * up) > 0.02)
        );
    }
    (
        tree(hulls, flip),
        Pose {
            rotation: q,
            translation: -(q * point),
        },
        point,
    )
}

fn tip_pair<'a>(
    a: &'a LocalTree,
    b: &'a LocalTree,
    mut poses: [Pose; 2],
    reverse: bool,
) -> PairView<'a> {
    let mut views = [View::Tree(a), View::Tree(b)];
    if reverse {
        views.reverse();
        poses.reverse();
    }
    PairView::new(views, poses, Response(0))
}

fn tip_pass(
    pair: &PairView,
    mask: Option<&Exclusion>,
    velocity: impl Fn(DVec3) -> DVec3 + Copy,
) -> Patches {
    let mut out = Patches::default();
    candidates(pair, 0.015, |leaves| {
        let shapes = std::array::from_fn(|i| pair.sides[i].leaf(leaves[i]));
        let mut points = Vec::new();
        if convex::verify_motion(shapes, pair.b_in_a, 0.015, &[], &mut points, velocity)
            == Decision::Replace
        {
            exposed_motion(pair, leaves, &points, mask, &mut out, velocity);
        }
    });
    out
}

fn tip_row(pair: &PairView, out: &Patches, tips: Anchors) -> RowKey {
    let result = rows(pair, out, 1e-13);
    assert_eq!(result.iter().flatten().count(), 1, "{tips:?} {out:?}");
    let row = result[0][0];
    check_tip_row(pair, row, tips);
    row
}

fn check_tip_row(pair: &PairView, row: RowKey, tips: Anchors) {
    for (i, tip) in tips.into_iter().enumerate() {
        assert!(row.site.point.local[i].abs_diff_eq(tip, 1e-14));
        assert!(matches!(
            row.site.point.feature[i],
            Some(Feature::Vertex(_))
        ));
        assert!(visible(
            &pair.sides[i],
            row.site.raw[i],
            tip,
            row.normals[i]
        ));
        let View::Tree(side) = pair.sides[i] else {
            unreachable!()
        };
        for r in 0..side.len() {
            let c = side.raw(Raw(r));
            for &p in &c.hull.as_ref().unwrap().vertices {
                assert!((p - tip).dot(row.normals[i]) <= 1e-14);
            }
        }
    }
}

fn original_tip_axes(pair: &PairView, tips: Anchors) -> Vec<([Raw; 2], DVec3)> {
    let [View::Tree(a), View::Tree(b)] = pair.sides else {
        unreachable!()
    };
    assert_eq!((a.len(), b.len()), (a.surface_len(), b.surface_len()));
    let mut result = Vec::new();
    for i in 0..a.len() {
        for j in 0..b.len() {
            let mut points = Vec::new();
            let leaves = [a.raw(Raw(i)), b.raw(Raw(j))];
            assert_eq!(
                convex::verify(leaves, pair.b_in_a, 0.015, &[], &mut points),
                Decision::Replace
            );
            let [w] = points.as_slice() else {
                panic!("{points:?}")
            };
            assert!((0..2).all(|k| w.local[k].distance(tips[k]) < 1e-14));
            let ns = [w.n_a, pair.b_in_a.rotation.conjugate() * -w.n_a];
            let visible = [a, b].into_iter().enumerate().all(|(k, tree)| {
                (0..tree.len()).all(|r| {
                    tree.raw(Raw(r))
                        .hull
                        .as_ref()
                        .unwrap()
                        .vertices
                        .iter()
                        .all(|&p| (p - tips[k]).dot(ns[k]) <= 1e-14)
                })
            });
            if visible {
                result.push(([Raw(i), Raw(j)], w.n_a));
            }
        }
    }
    result
}

#[test]
fn a_partitioned_tip_preserves_each_exposed_direction_and_only_fills_missing_support() {
    let mut counts = [0; 3];
    for a in (26..=29).chain(50..=53) {
        for b in (30..=33).chain(54..=57) {
            for flip in [false, true] {
                let (left, pa, x) = tip_body(a, true, DQuat::IDENTITY, flip);
                let (right, pb, y) = tip_body(b, false, DQuat::IDENTITY, flip);
                for reverse in [false, true] {
                    let tips = if reverse { [y, x] } else { [x, y] };
                    let pair = tip_pair(&left, &right, [pa, pb], reverse);
                    let expected = original_tip_axes(&pair, tips);
                    counts[expected.len()] += 1;
                    let out = tip_pass(&pair, None, |_| O);
                    if expected.is_empty() {
                        tip_row(&pair, &out, tips);
                        continue;
                    }
                    let actual: Vec<_> = rows(&pair, &out, 1e-13).into_iter().flatten().collect();
                    assert_eq!(
                        actual.len(),
                        expected.len(),
                        "{a} {b} {reverse} {expected:?} {actual:?}"
                    );
                    for &row in &actual {
                        check_tip_row(&pair, row, tips);
                    }
                    for (raw, n) in expected {
                        assert!(
                            actual.iter().any(|r| r.site.raw == raw
                                && r.normals[0].distance(n) < 1e-13
                                && (0..2).all(|k| r.site.point.local[k].distance(tips[k]) < 1e-14)),
                            "{a} {b} {reverse} {raw:?} {n:?} {actual:?}"
                        );
                    }
                }
            }
        }
    }
    assert_eq!(counts, [24 * 4, 32 * 4, 8 * 4]);
}

#[test]
fn shared_vertex_normals_survive_body_order_leaf_order_and_rigid_rotation() {
    for (a, b) in [(50, 57), (50, 33), (26, 57)] {
        let mut reference = None::<DVec3>;
        for rotation in [
            DQuat::IDENTITY,
            DQuat::from_rotation_arc(Z, X),
            DQuat::from_rotation_x(-1.4),
        ] {
            for flip in [false, true] {
                let (left, pa, x) = tip_body(a, true, rotation, flip);
                let (right, pb, y) = tip_body(b, false, rotation, !flip);
                for reverse in [false, true] {
                    let pair = tip_pair(&left, &right, [pa, pb], reverse);
                    let tips = if reverse { [y, x] } else { [x, y] };
                    let patches = tip_pass(&pair, None, |_| O);
                    let row = tip_row(&pair, &patches, tips);
                    let n = row.normals[reverse as usize];
                    assert!(n.abs_diff_eq(*reference.get_or_insert(n), 1e-12));
                    let static_row = tip_row(&pair, &solve(&pair, None), tips);
                    assert!(n.abs_diff_eq(static_row.normals[reverse as usize], 1e-12));
                    assert_eq!(patches.vertices.len(), left.len() * right.len());
                }
            }
        }
    }
}

#[test]
fn a_shared_vertex_uses_the_velocity_at_the_tip_to_find_a_separating_ray() {
    let (left, pa, x) = tip_body(50, true, DQuat::IDENTITY, false);
    let (right, pb, y) = tip_body(57, false, DQuat::IDENTITY, false);
    for reverse in [false, true] {
        let pair = tip_pair(&left, &right, [pa, pb], reverse);
        let tips = if reverse { [y, x] } else { [x, y] };
        for v in [
            X + Y - 0.08 * Z,
            X + Y,
            X + Y + 0.08 * Z,
            dvec3(0.08, 0.08, -0.1),
        ] {
            let omega = 8. * (Y - X);
            let local_rate = |p| v + omega.cross(p - x);
            assert!(local_rate(O).dot(X + Y) <= 0.);
            let velocity = |p| {
                if reverse {
                    -(pair.b_in_a.rotation * local_rate(pair.b_in_a.local(p)))
                } else {
                    local_rate(p)
                }
            };
            let patches = tip_pass(&pair, None, velocity);
            if v.x == 1. {
                // 各片分别沿 Y+Z、Y+Z、R 的一条棱叉轴、X+Z 分离。共锥的 +Z 不能判进入。
                let axes = [
                    Y + Z,
                    Y + Z,
                    dvec3(0.5218723342649023, 0., 0.8530236026798449),
                    X + Z,
                ];
                for (k, n) in axes.into_iter().enumerate() {
                    let n = n.normalize();
                    assert!(v.dot(n) > 0.);
                    for (leaf, tip, normal) in [
                        (left.raw(Raw(k / 2)), x, n),
                        (
                            right.raw(Raw(k % 2)),
                            y,
                            pb.rotation.conjugate() * (pa.rotation * -n),
                        ),
                    ] {
                        assert!(
                            leaf.hull
                                .as_ref()
                                .unwrap()
                                .vertices
                                .iter()
                                .all(|&p| (p - tip).dot(normal) <= 1e-14)
                        );
                    }
                }
                assert!(
                    patches
                        .vertices
                        .iter()
                        .all(|s| s.point.n_a.dot(velocity(s.point.local[0])) > 0.),
                    "{v:?} {patches:?}"
                );
                continue;
            }
            let row = tip_row(&pair, &patches, tips);
            // 两条固定侧棱分别沿 +X 和 +Y，故共锥内 n.x,n.y ≤ 0。
            assert!(
                row.normals[reverse as usize].abs_diff_eq(Z, 1e-12),
                "{v:?} {row:?}"
            );
            assert!((velocity(tips[0]).dot(row.normals[0]) - v.z).abs() < 1e-12);
        }
    }
}

#[test]
fn a_separating_piece_cannot_own_a_real_impact_at_the_same_vertex() {
    let v = dvec3(0.02, 0.03, -1.);
    for flip in [false, true] {
        let (a, pa, x) = tip_body(50, true, DQuat::IDENTITY, flip);
        let (b, pb, y) = tip_body(57, false, DQuat::IDENTITY, flip);
        let escaping = Raw(usize::from(flip));
        let n = dvec3(-0.8278971732020521, 0.5608799074704419, 0.);
        assert!(n.dot(v) > 0.);
        for (shape, tip, normal) in [
            (a.raw(escaping), x, n),
            (
                b.raw(escaping),
                y,
                pb.rotation.conjugate() * (pa.rotation * -n),
            ),
        ] {
            assert!(
                shape
                    .hull
                    .as_ref()
                    .unwrap()
                    .vertices
                    .iter()
                    .all(|&p| (p - tip).dot(normal) <= 1e-14)
            );
        }
        for reverse in [false, true] {
            let pair = tip_pair(&a, &b, [pa, pb], reverse);
            let tips = if reverse { [y, x] } else { [x, y] };
            let rate = if reverse {
                pair.b_in_a.rotation * -v
            } else {
                v
            };
            let patches = tip_pass(&pair, None, |_| rate);
            let row = tip_row(&pair, &patches, tips);
            assert!(row.normals[0].dot(rate) < 0.);
            assert_ne!(row.site.raw, [escaping; 2]);
            assert!(
                patches
                    .vertices
                    .iter()
                    .all(|s| s.raw != [escaping; 2] || s.point.n_a.dot(rate) > 0.)
            );
        }
    }
}

#[test]
fn a_tip_does_not_bridge_a_gap_or_an_excluded_source() {
    let (left, pa, x) = tip_body(50, true, DQuat::IDENTITY, false);
    let (right, pb, y) = tip_body(57, false, DQuat::IDENTITY, false);
    let (single, pc, _) = tip_body(33, false, DQuat::IDENTITY, false);
    let head = Aabb {
        min: -DVec3::splat(1.),
        max: DVec3::splat(1.),
    };
    for reverse in [false, true] {
        let pair = tip_pair(&left, &right, [pa, pb], reverse);
        let tips = if reverse { [y, x] } else { [x, y] };
        let side = reverse as usize;
        let mut mask = Exclusion {
            parent: side,
            housing: Housing::Raw(Raw(0)),
            head_local: head,
        };
        let allowed = tip_pass(&pair, Some(&mask), |_| O);
        let row = tip_row(&pair, &allowed, tips);
        assert_eq!(row.site.raw[side], Raw(1));
        assert!(allowed.vertices.iter().all(|s| s.raw[side] != Raw(0)));
        mask.parent = 1 - side;
        let all = tip_pair(&left, &single, [pa, pc], reverse);
        assert!(tip_pass(&all, Some(&mask), |_| O).pieces.is_empty());
        let shifted = Pose {
            translation: pb.translation + 1e-8 * Z,
            ..pb
        };
        let raised = tip_pair(&left, &right, [pa, shifted], reverse);
        assert!(rows(&raised, &tip_pass(&raised, None, |_| O), 1e-13).is_empty());
        let opening = tree(
            vec![slab(-1., -0.3, -1., CELL), slab(0.3, 1., -1., CELL)],
            false,
        );
        let over_hole = tip_pair(&opening, &right, [pa, pb], reverse);
        assert!(tip_pass(&over_hole, None, |_| O).pieces.is_empty());
    }
}

#[test]
fn a_shared_but_internal_vertex_is_not_a_point_support() {
    let (left, pa, x) = tip_body(50, true, DQuat::IDENTITY, false);
    let (right, pb, _) = tip_body(57, false, DQuat::IDENTITY, false);
    for reverse in [false, true] {
        for cover in [
            Collider::cuboid(x - CELL * X, x + CELL * (Z + Y)),
            Collider::cuboid(x - DVec3::splat(0.01), x + DVec3::splat(0.01)),
        ] {
            let floor = tree(
                vec![left.raw(Raw(0)).clone(), left.raw(Raw(1)).clone(), cover],
                false,
            );
            let hidden = tip_pair(&floor, &right, [pa, pb], reverse);
            let mut patches = Patches::default();
            for a in 0..2 {
                for b in 0..2 {
                    let mut leaves = [Merged(a), Merged(b)];
                    if reverse {
                        leaves.reverse();
                    }
                    let shapes = std::array::from_fn(|i| hidden.sides[i].leaf(leaves[i]));
                    let mut points = Vec::new();
                    assert_eq!(
                        convex::verify(shapes, hidden.b_in_a, 0.015, &[], &mut points),
                        Decision::Replace
                    );
                    exposed(&hidden, leaves, &points, None, &mut patches);
                }
            }
            assert!(patches.vertices.is_empty(), "{patches:?}");
        }
    }
}

fn concave_tip_rows(v: DVec3, exclude_y: Option<bool>, flip: bool, reverse: bool) -> Vec<RowKey> {
    let cell = |p, id| cell_colliders(p, Symbol::new(StateId::from_u8(id).unwrap(), MaterialId(1)));
    let a = tree(cell(-IVec3::Z, 50), flip);
    let b = tree(cell(-IVec3::X - IVec3::Y, 31), false);
    assert_eq!((a.len(), b.len()), (2, 1));
    let mut y = None;
    for i in 0..2 {
        let vertices = a.raw(Raw(i)).hull.as_ref().unwrap().vertices.as_ref();
        assert!(vertices.contains(&O));
        let x_side = vertices.iter().all(|p| p.x + p.z <= 0.);
        let y_side = vertices.iter().all(|p| p.y + p.z <= 0.);
        assert_ne!(x_side, y_side);
        if y_side {
            y = Some(i);
        }
    }
    let y = y.unwrap();
    let upper = b.raw(Raw(0)).hull.as_ref().unwrap().vertices.as_ref();
    assert!(upper.contains(&O));
    assert!(upper.iter().all(|p| p.x + p.z >= 0. && p.y + p.z >= 0.));
    let mask = exclude_y.map(|remove| Exclusion {
        parent: reverse as usize,
        housing: Housing::Raw(Raw(if remove { y } else { 1 - y })),
        head_local: Aabb {
            min: -DVec3::ONE,
            max: DVec3::ONE,
        },
    });
    let pair = pair(&a, &b, Pose::IDENTITY, reverse);
    let rate = if reverse { -v } else { v };
    let patches = tip_pass(&pair, mask.as_ref(), |_| rate);
    let mut rows = Vec::new();
    group(
        &pair,
        &patches,
        |s| s.point.gap <= 0.,
        |g| rows.extend_from_slice(g),
    );
    for r in &rows {
        assert_eq!(r.site.point.local, [O; 2]);
        let raw = r.site.raw[reverse as usize];
        if let Some(mask) = &mask {
            assert_ne!(mask.housing, Housing::Raw(raw));
        }
        if v.y + v.z < 0. && v.x + v.z > 0. && rate.dot(r.site.point.n_a) < 0. {
            assert_eq!(raw, Raw(y), "{v:?} {r:?}");
        }
    }
    rows
}

#[test]
fn a_separating_axis_on_each_tip_piece_prevents_a_false_common_closure() {
    let mut failures = Vec::new();
    for reverse in [false, true] {
        for flip in [false, true] {
            for scale in [1., 1e-14] {
                for (v, mask) in [
                    (dvec3(1., 1., -0.1), None),
                    (dvec3(1., 0.05, -0.1), Some(true)),
                ] {
                    let v = scale * v;
                    let rows = concave_tip_rows(v, mask, flip, reverse);
                    for row in rows {
                        if v.dot(row.normals[reverse as usize]) < 0. {
                            failures.push((reverse, flip, v, mask, row));
                        }
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn two_opening_tip_pieces_have_no_joint_impact_in_either_order() {
    let mut failures = Vec::new();
    for reverse in [false, true] {
        for flip in [false, true] {
            for scale in [1., 1e-14] {
                let v = scale * dvec3(1., 1., -0.1);
                assert!(v.dot(X + Z) > 0. && v.dot(Y + Z) > 0.);
                for r in concave_tip_rows(v, None, flip, reverse) {
                    let n = r.normals[reverse as usize];
                    if n.dot(v) <= 0. {
                        failures.push((reverse, flip, scale, n));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
fn only_a_closing_allowed_piece_can_own_a_shared_tip_load() {
    for reverse in [false, true] {
        for flip in [false, true] {
            for (v, mask) in [
                (O, None),
                (dvec3(0.02, 0.03, -0.1), None),
                (dvec3(1., 0.05, -0.1), Some(false)),
                (dvec3(1., 0.05, -0.1), None),
            ] {
                let rows = concave_tip_rows(v, mask, flip, reverse);
                assert_eq!(rows.len(), 1, "{v:?} {mask:?} {rows:?}");
                assert!(v == O || v.dot(rows[0].normals[reverse as usize]) < 0.);
            }
        }
    }
}
