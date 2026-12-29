use super::*;
use crate::{CELL, geometry::Geometry};
use glam::IVec3;
use voxel::{MaterialId, StateId, Symbol, VoxelModel};

fn cell(state: u8, lower: bool) -> Body {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    let symbol = Symbol::new(StateId::from_u8(state).unwrap(), MaterialId(1));
    edit.set(IVec3::ZERO, symbol).unwrap();
    edit.publish();
    let shape = Geometry::compile(&model.snapshot(), None, |_| 1000.);
    // 锚点取原 PVS-PAIR-001 的模板几何分数，不从编译后的质心反推。
    let (x, y) = match state {
        1 => (8., 8.),
        36 => (4., 6.),
        38 => (12., 6.),
        73 => (7., 10.),
        63 => (10., 7.),
        _ => unreachable!(),
    };
    let anchor = CELL * DVec3::new(x / 16., y / 16., if lower { 1. } else { 0. });
    let rotation = if lower {
        DQuat::IDENTITY
    } else {
        DQuat::from_rotation_z(0.37)
    };
    Body {
        id: if lower { 1 } else { 2 },
        pose: Pose {
            translation: -(rotation * anchor),
            rotation,
        },
        mass: shape.mass(),
        colliders: shape.colliders().into(),
        gravity: if lower { ZERO } else { -9.81 * Z },
        linear: ZERO,
        angular: ZERO,
        sleeping: false,
        prescribed: lower,
    }
}

fn face(state: u8, point: DVec3) -> bool {
    point.x.min(point.y) >= -EPS
        && point.x.max(point.y) <= CELL + EPS
        && match state {
            1 => true,
            36 => point.x + point.y <= CELL + EPS,
            73 => point.x <= point.y + EPS,
            38 | 63 => point.y <= point.x + EPS,
            _ => unreachable!(),
        }
}

fn first_patch(lower: u8, upper: u8) {
    let frames = [
        Pose::IDENTITY,
        Pose {
            translation: DVec3::new(4., -2., 8.),
            rotation: DQuat::from_xyzw(0.5, 0.5, 0.5, 0.5),
        },
        Pose {
            translation: DVec3::new(-2., 5., 3.),
            rotation: DQuat::from_rotation_y(1.91) * DQuat::from_rotation_x(-0.63),
        },
    ];
    for frame in frames {
        let mut scene = [cell(lower, true), cell(upper, false)];
        let axis = frame.rotation * Z;
        for b in &mut scene {
            b.pose.translation = frame.point(b.pose.translation);
            b.pose.rotation = frame.rotation * b.pose.rotation;
            b.gravity = frame.rotation * b.gravity;
        }
        let [a, b] = scene.each_ref().map(|b| b.pose);
        for reversed in [false, true] {
            if reversed {
                scene.reverse();
            }
            for preload in [None, Some(0.), Some(1e-12), Some(-1e-12)] {
                let mut run = Run::default();
                if let Some(gap) = preload {
                    let mut pre = scene.clone();
                    let load = pre.iter_mut().find(|b| b.id == 2).unwrap();
                    load.gravity = ZERO;
                    load.pose.translation += axis * gap;
                    run.step(&mut pre);
                }
                let report = run.step(&mut scene.clone());
                let first = &report.substeps[0];
                let rows = &first.rows;
                assert!(
                    rows.len() >= 3
                        && rows
                            .iter()
                            .any(|r| r.net.normal_impulse > REPORT_IMPULSE_NS),
                    "{lower}/{upper} reversed={reversed} preload={preload:?}: {rows:?}"
                );
                for r in rows {
                    let p = r.net.point;
                    let (lo, hi) = (a.local(p), b.local(p));
                    assert_eq!(r.leaves, [usize::from(lower == 73); 2]);
                    assert!(
                        normal_from(r, 1).distance(axis) < EPS
                            && r.net.penetration <= PENETRATION_M,
                        "{lower}/{upper} {frame:?} reversed={reversed} preload={preload:?}: {r:?}"
                    );
                    assert!((lo.z - CELL).abs() <= EPS && hi.z.abs() <= EPS);
                    assert!(face(lower, lo) && face(upper, hi), "{lo:?}, {hi:?}, {r:?}");
                }
                let p = rows[0].net.point;
                assert!(rows[1..].iter().any(|u| {
                    rows[1..]
                        .iter()
                        .any(|v| (u.net.point - p).cross(v.net.point - p).length() > EPS)
                }));
            }
        }
    }
}

#[test]
fn touching_outer_corners_keep_their_shared_face() {
    first_patch(36, 38);
}

#[test]
fn only_the_second_prisms_touch_on_the_inner_corners() {
    first_patch(73, 63);
}

#[test]
fn touching_cubes_have_the_same_cold_and_preloaded_domain() {
    first_patch(1, 1);
}

#[test]
fn a_supported_interior_patch_cannot_sink_after_the_first_tick() {
    for (lower, upper) in [(36, 38), (73, 63), (1, 1)] {
        let mut scene = [cell(lower, true), cell(upper, false)];
        let samples =
            [ZERO, DVec3::X, -DVec3::X, Y, -Y].map(|d| scene[1].pose.local(d * (CELL / 32.)));
        Run::default().step(&mut scene);
        for local in samples {
            let p = scene[0].pose.local(scene[1].pose.point(local));
            assert!(
                face(upper, local) && face(lower, p),
                "{lower}/{upper}: {p:?}"
            );
            assert!(
                p.z >= CELL - PENETRATION_M,
                "{lower}/{upper}: gap={}",
                p.z - CELL
            );
        }
    }
}
