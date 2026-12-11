use super::{camera, changes, shader, storage};
use crate::View;
use bootstarp_render::scene::RigidPose;
use glam::{DMat4, DQuat, DVec3, DVec4, IVec3, Mat4, Vec3, Vec4};
use voxel::{Shape, Symbol, VoxelModel};
use voxel_render::scene::METERS_PER_VOXEL as M;

#[path = "inside_gpu.rs"]
mod inside_gpu;

#[test]
fn both_tree_shaders_validate_with_distinct_main_and_depth_entries() {
    for tight in [false, true] {
        let src = shader::source(tight);
        let ir = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("tight={tight}: {}", e.emit_to_string(&src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&ir)
        .unwrap_or_else(|e| panic!("tight={tight}: {e:?}"));
        assert!(
            ir.entry_points
                .iter()
                .any(|e| e.name == "main_fs" && e.stage == naga::ShaderStage::Fragment)
        );
        assert!(
            ir.entry_points
                .iter()
                .any(|e| e.name == "shadow_fs" && e.stage == naga::ShaderStage::Fragment)
        );
        assert_eq!(
            ir.global_variables
                .iter()
                .any(|(_, v)| v.binding.is_some_and(|b| b.group == 0 && b.binding == 4)),
            tight
        );
        let (_, f) = ir
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("Frame"))
            .unwrap();
        let naga::TypeInner::Struct { span, .. } = &f.inner else {
            panic!("Frame layout")
        };
        assert_eq!(*span as usize, size_of::<camera::Frame>());
    }
}

// 独立构造 f64 绝对世界 VP。相机与局部坐标轴斜交；实体同时有平移和三维旋转。
fn camera_case(ortho: bool) -> (RigidPose, View) {
    let pose = RigidPose::new(
        DVec3::new(251.2, -481.3, 833.7),
        DQuat::from_rotation_z(0.58) * DQuat::from_rotation_y(-0.31),
    )
    .unwrap();
    let local_dir = DVec3::new(0.12, -0.07, -1.).normalize();
    let local_right = local_dir.cross(DVec3::Y).normalize();
    let forward = pose.transform_normal(local_dir);
    let right = pose.transform_normal(local_right);
    let up = right.cross(forward);
    let eye = pose.transform_point((DVec3::splat(0.5) - 5. * local_dir) * M);
    let view = DMat4::from_cols(
        DVec4::new(right.x, up.x, -forward.x, 0.),
        DVec4::new(right.y, up.y, -forward.y, 0.),
        DVec4::new(right.z, up.z, -forward.z, 0.),
        DVec4::new(-right.dot(eye), -up.dot(eye), forward.dot(eye), 1.),
    );
    let (w, h) = (60, 40);
    let (near, far) = (0.02, 5.);
    let fov_y: f64 = 0.35;
    let f = 1. / (fov_y * 0.5).tan();
    let extent = 2. * M;
    let aspect = f64::from(w) / f64::from(h);
    let proj = if ortho {
        DMat4::from_cols(
            DVec4::X * (2. / (aspect * extent)),
            DVec4::Y * (2. / extent),
            DVec4::Z / (far - near),
            DVec4::new(0., 0., far / (far - near), 1.),
        )
    } else {
        DMat4::from_cols(
            DVec4::X * (f / aspect),
            DVec4::Y * f,
            DVec4::new(0., 0., near / (far - near), -1.),
            DVec4::Z * (near * far / (far - near)),
        )
    };
    (
        pose,
        View {
            eye,
            forward,
            right,
            up,
            vp: proj * view,
            near,
            far,
            fov_y,
            ortho_height: ortho.then_some(extent),
            width: w,
            height: h,
        },
    )
}

fn xyz(v: [f32; 4]) -> Vec3 {
    Vec4::from_array(v).truncate()
}

#[test]
fn orthographic_and_perspective_rays_hit_rotated_ramp_not_proxy_entry() {
    for ortho in [true, false] {
        let (pose, v) = camera_case(ortho);
        let u = camera::frame(&v, pose, 3, &storage::Geometry::default()).unwrap();
        let clip = Mat4::from_cols_array_2d(&u.clip);
        let grid_eye =
            IVec3::new(u.anchor[0], u.anchor[1], u.anchor[2]).as_vec3() + xyz(u.eye_frac);
        let mut rays = Vec::new();
        for (px, py) in [(-1.5f32, 0.5f32), (1.5, -0.5)] {
            let delta = xyz(u.right) * px + xyz(u.down) * py;
            let (offset, dir) = if u.down[3] != 0. {
                (delta, xyz(u.forward))
            } else {
                (Vec3::ZERO, xyz(u.forward) * u.forward[3] + delta)
            };
            let origin = grid_eye + offset;
            // 真几何是单格 RampUpXPos 的 x+z=1 斜面；z=1 只是外盒。
            let hit_t = (1. - origin.x - origin.z) / (dir.x + dir.z);
            let box_t = (1. - origin.z) / dir.z;
            let hit = origin + hit_t * dir;
            let box_entry = origin + box_t * dir;
            assert!(hit_t > box_t && hit.min_element() > 0. && hit.max_element() < 1.);
            assert!((0.0..1.).contains(&box_entry.x) && (0.0..1.).contains(&box_entry.y));
            let q = clip * (offset + hit_t * dir).extend(1.);
            let proxy = clip * (offset + box_t * dir).extend(1.);
            assert!(proxy.z / proxy.w - q.z / q.w > 0.0005);

            // 独立 oracle：反投影该像素近/远点，以 f64 光线与已知世界斜面求交。
            let unproject = |depth| {
                let p = v.vp.inverse()
                    * DVec4::new(
                        2. * f64::from(px) / f64::from(v.width),
                        -2. * f64::from(py) / f64::from(v.height),
                        depth,
                        1.,
                    );
                p.truncate() / p.w
            };
            let p0 = unproject(1.);
            let world_dir = (unproject(0.) - p0).normalize();
            let world_normal = pose.transform_normal(DVec3::new(1., 0., 1.).normalize());
            let distance = (pose.transform_point(DVec3::Z * M) - p0).dot(world_normal)
                / world_dir.dot(world_normal);
            let known = p0 + world_dir * distance;
            let expected = v.vp * known.extend(1.);
            assert!((known - pose.transform_point(hit.as_dvec3() * M)).length() < 2e-6);
            assert!((f64::from(q.z / q.w) - expected.z / expected.w).abs() < 2e-6);
            assert!(
                (pose.transform_normal(dir.as_dvec3().normalize()) - world_dir).length() < 2e-6
            );
            if ortho {
                let plane_origin = pose.transform_point(origin.as_dvec3() * M);
                assert!((plane_origin + v.near * v.forward - p0).length() < 2e-6);
            }
            rays.push((origin, dir.normalize()));
        }
        if ortho {
            assert_ne!(rays[0].0, rays[1].0);
            assert_eq!(rays[0].1, rays[1].1);
        } else {
            assert_eq!(rays[0].0, rays[1].0);
            assert_ne!(rays[0].1, rays[1].1);
        }
    }
}

#[test]
fn orthographic_corner_tie_matches_displacing_origin_not_direction() {
    let d = DVec3::new(1., 1., 0.).normalize();
    let pixel_right = DVec3::new(-1., 1., 0.).normalize() * 0.125;
    let o = DVec3::splat(0.5);
    let crossing = |p: DVec3, a: usize| (1. - p[a]) / d[a];
    assert_eq!(crossing(o, 0), crossing(o, 1));
    // frozen trace_brick 的 tx 比较：+x 像素微扰时 y 边界先到，D 始终平行。
    let tie = |a: usize| -pixel_right[a] / d[a];
    assert!(tie(1) < tie(0));
    let shifted = o + pixel_right * 1e-6;
    assert!(crossing(shifted, 1) < crossing(shifted, 0));
    let n = -DVec3::Y;
    let den = -n.dot(d);
    let surface_tangent = pixel_right * den + d * n.dot(pixel_right);
    let at_y = |p| p + crossing(p, 1) * d;
    assert!(((at_y(shifted) - at_y(o)) / 1e-6 - surface_tangent / den).length() < 1e-8);
}

#[test]
fn geometry_revision_plan_rejects_missed_entity_and_ignores_pose_only_frame() {
    let mut a = VoxelModel::empty();
    let mut edit = a.begin_edit();
    edit.set(IVec3::ZERO, Symbol::new(Shape::Full as u8, 2))
        .unwrap();
    edit.publish();
    let models = [VoxelModel::empty(), a];
    let target = [0, models[1].version()];
    assert_ne!(target[1], 0);
    assert!(changes(&models, &target, &[]).unwrap().is_empty());
    assert!(changes(&models, &[0, 0], &[]).is_err());
    assert_eq!(changes(&models, &[0, 0], &[1]).unwrap(), vec![1]);
    assert!(changes(&models, &[0, 0], &[1, 1]).is_err());
}
