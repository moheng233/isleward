use super::*;
use crate::logic::{LogicWorld, Pose};
use glam::DQuat;
use voxel::{Face, MaterialId, Orientation, Spin, Symbol, VoxelModel};

fn model(cell: IVec3, symbol: Symbol) -> VoxelModel {
    let mut voxels = VoxelModel::empty();
    let mut edit = voxels.begin_edit();
    edit.set(cell, symbol).unwrap();
    edit.publish();
    voxels
}

#[test]
fn scene_picks_the_nearest_parent_then_stable_identity_even_if_reordered() {
    let mut world = LogicWorld::default();
    let mut spawn = |y| {
        let pose = Pose {
            translation: DVec3::Y * y,
            ..Pose::IDENTITY
        };
        world
            .spawn(model(IVec3::ZERO, Symbol::cube(22)), pose)
            .unwrap()
    };
    let far = spawn(5.);
    let near = spawn(2.);
    let tie = spawn(2.);
    let origin = DVec3::new(0.0625, 0., 0.0625);
    let mut states = world.snapshots();
    for _ in 0..2 {
        let (owner, hit) = pick_scene(&states, origin, DVec3::Y * 3., 16.).unwrap();
        assert_eq!((owner.id, hit.distance), (near, 2.));
        assert!(pick_scene(&states, origin, DVec3::Y, 1.99).is_none());
        states.reverse();
    }
    for (removed, expected) in [(near, tie), (tie, far)] {
        states.retain(|s| s.id != removed);
        assert_eq!(
            pick_scene(&states, origin, DVec3::Y, 16.).unwrap().0.id,
            expected
        );
    }
}

#[test]
fn diagonal_finite_ray_prunes_off_axis_entities_inside_its_bounding_box() {
    let mut world = LogicWorld::default();
    let mut spawn = |x, y| {
        let pose = Pose {
            translation: DVec3::new(x, y, 0.),
            ..Pose::IDENTITY
        };
        world
            .spawn(model(IVec3::ZERO, Symbol::cube(22)), pose)
            .unwrap()
    };
    let on_ray = spawn(10., 10.);
    spawn(80., 80.);
    for i in 1..50 {
        spawn(f64::from(i), f64::from(i) + 1.);
    }
    let origin = DVec3::Z * 0.0625;
    let dir = DVec3::X + DVec3::Y;
    let ray = segment(origin, dir, 75.).unwrap();
    assert_eq!(world.physics.projection.pick_candidates(ray), [on_ray]);
    assert_eq!(world.pick(origin, dir, 75.).unwrap().0, on_ray);
    assert!(world.pick(origin, -dir, 75.).is_none());
}

#[test]
fn all_slope_poses_keep_the_logical_base_and_exact_surface() {
    let cell = IVec3::new(-33, -2, 31);
    let center = cell.as_dvec3() + DVec3::splat(0.5);
    for base in Face::ALL {
        for spin in Spin::ALL {
            let pose = Orientation { base, spin };
            let [x, y, z] = pose.axes().map(|a| axis(a).as_dvec3());
            let point = |h| center + x * 0.125 - y * 0.25 + z * (h - 0.5);
            for (kind, height) in [
                (ShapeKind::Ramp, 0.375),
                (ShapeKind::InnerCorner, 0.75),
                (ShapeKind::OuterCorner, 0.375),
            ] {
                let symbol = Symbol::new(StateId::for_orientation(kind, pose), MaterialId(22));
                let mut world = LogicWorld::default();
                let id = world.spawn(model(cell, symbol), Pose::IDENTITY).unwrap();
                let state = world.snapshot(id).unwrap();
                let hit = voxel_hit(&state.voxels, point(2.), -z, 8., InitialCell::Include);
                assert_eq!(hit, Some((cell, z.as_ivec3(), 2. - height)));
                let hit = brush_hit(&state, point(2.), -z, 8.);
                assert_eq!(hit, Some((cell, z.as_ivec3(), point(height))));
                let inside = voxel_hit(&state.voxels, point(0.125), -z, 8., InitialCell::Include);
                assert_eq!(inside, Some((cell, z.as_ivec3(), 0.)));
            }
        }
    }
}

#[test]
fn grid_visits_only_entered_negative_blocks_and_crosses_ties_once() {
    let origin = DVec3::new(0., -1.75, 0.125);
    let path: Vec<_> = grid(origin, DVec3::NEG_X, 0., 2.)
        .map(|s| (s.cell, s.enter, s.normal))
        .collect();
    assert_eq!(
        path,
        [
            (IVec3::new(-1, -2, 0), 0., IVec3::X),
            (IVec3::new(-2, -2, 0), 1., IVec3::X),
        ]
    );
    let diagonal: Vec<_> = grid(DVec3::splat(0.5), DVec3::ONE.normalize(), 0., 2.)
        .map(|s| (s.cell, s.normal))
        .collect();
    assert_eq!(
        diagonal,
        [(IVec3::ZERO, IVec3::ZERO), (IVec3::ONE, IVec3::NEG_X)]
    );
    let edge = DVec3::new(i32::MAX as f64 + 0.5, 0., 0.);
    assert_eq!(grid(edge, DVec3::X, 0., 10.).count(), 1);
}

#[test]
fn pickup_slabs_are_half_open_on_parallel_axes_and_reject_point_touches() {
    let min = DVec3::new(-4., 0., 0.);
    let max = DVec3::new(0., 1., 1.);
    let test = |x, y, dir| slab(DVec3::new(x, y, 0.5), dir, min, max);
    assert_eq!(test(-5., 0., DVec3::X), Some((1., 5.)));
    assert_eq!(test(-5., 1., DVec3::X), None);
    assert_eq!(test(-2., 0.5, DVec3::X), Some((0., 2.)));
    assert_eq!(test(0., 0.5, DVec3::NEG_X), Some((0., 4.)));
    assert_eq!(test(0., 0.5, DVec3::X), None);
    assert_eq!(test(-5., 0., (DVec3::X + DVec3::Y).normalize()), None);
}

#[test]
fn world_and_local_hits_use_meters_and_ignore_direction_magnitude() {
    let pose = Pose {
        translation: DVec3::new(1e6, -100., 5.),
        rotation: DQuat::from_rotation_z(0.75),
    };
    let mut world = LogicWorld::default();
    let id = world
        .spawn(model(IVec3::NEG_X, Symbol::cube(22)), pose)
        .unwrap();
    let state = world.snapshot(id).unwrap();
    let origin = DVec3::new(-0.0625, -0.5, 0.0625);
    let expected = HitTarget::Voxel {
        cell: IVec3::NEG_X,
        normal: IVec3::NEG_Y,
    };
    let local = state.pick_local(origin, DVec3::Y * 7., 1.).unwrap();
    assert_eq!((local.target, local.distance), (expected, 0.5));
    assert!(state.pick_local(origin, DVec3::Y, 0.5).is_none());
    let hit = state
        .pick(
            pose.translation + pose.rotation * origin,
            pose.rotation * DVec3::Y,
            1.,
        )
        .unwrap();
    assert_eq!(hit.target, expected);
    assert!((hit.distance - local.distance).abs() < 1e-9);
    let inside = DVec3::new(-0.0625, 0.0625, 0.0625);
    let hit = state.pick_local(inside, DVec3::Y, 1.).unwrap();
    assert_eq!((hit.target, hit.distance), (expected, 0.));
    assert!(brush_hit(&state, inside * CELLS_PER_METER, DVec3::Y, 8.).is_none());
}

#[test]
fn invalid_or_unbounded_tool_rays_are_rejected() {
    let mut world = LogicWorld::default();
    let id = world
        .spawn(model(IVec3::ZERO, Symbol::cube(22)), Pose::IDENTITY)
        .unwrap();
    let state = world.snapshot(id).unwrap();
    let p = DVec3::splat(0.0625);
    for reach in [f64::NAN, f64::INFINITY, 0., -1., MAX_REACH_METERS + 1.] {
        assert!(state.pick_local(p, DVec3::X, reach).is_none());
    }
    for dir in [DVec3::ZERO, DVec3::NAN, DVec3::INFINITY] {
        assert!(state.pick_local(p, dir, 1.).is_none());
    }
    for origin in [DVec3::NAN, DVec3::INFINITY, DVec3::splat(f64::MAX)] {
        assert!(state.pick_local(origin, DVec3::X, 1.).is_none());
    }
    assert!(state.pick_local(p, DVec3::X, MAX_REACH_METERS).is_some());
}
