use super::{FrameTransform, METERS_PER_VOXEL, RigidPose, frustum::Frustum};
use glam::{DMat4, DQuat, DVec3, DVec4};

fn view(pose: RigidPose, eye: DVec3, vp: DMat4) -> Frustum {
    Frustum::new(&FrameTransform::new(pose, eye, vp).unwrap())
}

#[test]
fn closed_boundaries_and_all_six_outside_planes() {
    let eye = DVec3::new(8., 8., 4.);
    let vp =
        DMat4::from_scale(DVec3::new(0.125, 0.125, 0.125)) * DMat4::from_translation(DVec3::Z * 4.);
    let f = view(RigidPose::default(), eye, vp);
    assert!(f.intersects([0; 3]));
    for axis in 0..3 {
        for sign in [-1, 1] {
            let mut page = [0; 3];
            page[axis] = sign;
            assert!(f.intersects(page), "touching {page:?}");
            page[axis] *= 2;
            assert!(!f.intersects(page), "outside {page:?}");
        }
    }
}

#[test]
fn reverse_z_near_crossing_negative_keys_and_rotation() {
    let focal = 1.0 / 0.6_f64.tan();
    let vp = DMat4::from_cols(
        DVec4::X * focal,
        DVec4::Y * focal,
        -DVec4::W,
        DVec4::Z * 0.025,
    );
    let eye = DVec3::new(-0.01, 0.0, 0.01);
    let normal = view(RigidPose::default(), eye, vp);
    assert!(normal.intersects([-1, 0, -1]));
    assert!(normal.intersects([0, -1, -10]));
    assert!(!normal.intersects([0, 0, 1]));
    assert!(!normal.intersects([-10, 0, -1]));
    let rotated =
        RigidPose::new(DVec3::ZERO, DQuat::from_rotation_x(std::f64::consts::PI)).unwrap();
    let flipped = view(rotated, eye, vp);
    assert!(flipped.intersects([0, 0, 1]));
    assert!(!flipped.intersects([0, -1, -10]));
}

#[test]
fn local_grid_extremes_and_camera_beyond_anchor_range() {
    let pose = RigidPose::new(DVec3::new(1e12, -1e12, 1e12), DQuat::IDENTITY).unwrap();
    for (key, anchor) in [
        (i32::MIN / 128, i32::MIN as f64 - 0.5),
        (i32::MAX / 128, i32::MAX as f64 + 0.5),
    ] {
        let eye = pose.transform_point(DVec3::new(anchor, 0.0, 0.0) * METERS_PER_VOXEL);
        let f = view(pose, eye, DMat4::IDENTITY);
        assert!(f.intersects([key, 0, 0]));
        assert!(!f.intersects([!key, 0, 0]));
    }
}

#[test]
fn visible_grid_points_survive_rotating_oblique_views() {
    // Independent point projection via the world pose, not extracted planes.
    // Include all eight corners and interior samples, across origin rebases.
    let origin = DVec3::new(-1e12, 1e12, 1e12);
    let focal = 1.0 / 0.59_f64.tan();
    let depth = 210.0 / (0.025 - 210.0);
    let finite = DMat4::from_cols(
        DVec4::X * focal * (9. / 16.),
        DVec4::Y * focal,
        DVec4::Z * depth - DVec4::W,
        DVec4::Z * (0.025 * depth),
    );
    let mut camera = crate::camera::Camera::new(origin);
    camera.resize(2560, 1440);
    let reverse = camera.view_projection().unwrap();
    let mut visible = 0;
    let mut outside = 0;
    for (turn, vp) in [finite, reverse]
        .into_iter()
        .flat_map(|vp| (0..24).map(move |turn| (turn, vp)))
    {
        let angle = turn as f64 * std::f64::consts::PI / 12.0;
        let pose = RigidPose::new(
            origin,
            DQuat::from_rotation_y(angle) * DQuat::from_rotation_z(0.61),
        )
        .unwrap();
        let eye = origin + DVec3::new(-2.01 + angle, 3.001, 0.005);
        let f = view(pose, eye, vp);
        for x in -3..=3 {
            for y in -3..=3 {
                for z in -4..=4 {
                    let key = [x, y, z];
                    let keep = f.intersects(key);
                    outside += usize::from(!keep);
                    for i in 0..27 {
                        let step = DVec3::new((i % 3) as f64, (i / 3 % 3) as f64, (i / 9) as f64);
                        let local = (DVec3::from_array(key.map(f64::from)) + step * 0.5)
                            * DVec3::new(16., 16., 8.);
                        let p = vp * (pose.transform_point(local) - eye).extend(1.);
                        if p.x.abs() <= p.w && p.y.abs() <= p.w && p.z >= 0. && p.z <= p.w {
                            assert!(keep, "turn {turn}, {key:?}, point {local:?}");
                            visible += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(visible > 1000 && outside > 1000);
}
