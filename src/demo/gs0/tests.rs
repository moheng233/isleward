use std::{collections::HashSet, sync::Arc};

use voxel::ModelVersion;
use voxel_render::scene::{CellInvalidation, EntityGeometry, METERS_PER_VOXEL, invalidated_cells};

use super::*;
use crate::demo::{BuildDeadline, FrameBuildBudget};

#[test]
fn parser_validates_the_script_and_applies_inclusive_overwrites() {
    const CAMERAS: &str = "camera 0 -1 2 3 2 3 4\ncamera 360 3 6 7 6 11 16\n";
    let source = format!(
        "\n   # note\nversion 1\nship -1 0 0 1 0 0 20\n\n\
         dock 0 0 0 0 0 0 31\nship 0 0 0 0 0 0 0\nship 1 0 0 1 0 0 27\n{CAMERAS}"
    );
    let scene = parse_scene(&source).unwrap();
    let ship = build_model(&scene.writes[SHIP_INDEX]).unwrap().snapshot();
    let dock = build_model(&scene.writes[DOCK_INDEX]).unwrap().snapshot();
    assert_eq!(ship.version(), 1);
    assert_eq!(dock.version(), 1);
    assert_eq!(
        ship.symbol_at(-IVec3::X),
        Symbol::new(Shape::Full as u8, 20)
    );
    assert_eq!(ship.symbol_at(IVec3::ZERO), Symbol::AIR);
    assert_eq!(ship.symbol_at(IVec3::X), WALL);
    assert_eq!(
        dock.symbol_at(IVec3::ZERO),
        Symbol::new(Shape::Full as u8, 31)
    );
    assert_eq!(
        camera_at(&scene.camera_keys, 90),
        (DVec3::new(0., 3., 4.), DVec3::new(3., 5., 7.))
    );

    for bad in [
        format!("version 2\n{CAMERAS}"),
        format!("ship 0 0 0 0 0 0 20\nversion 1\n{CAMERAS}"),
        format!("version 1\nship 2 0 0 1 0 0 20\n{CAMERAS}"),
        format!("version 1\nship 0 0 0 0 0 0 19\n{CAMERAS}"),
        format!("version 1\nship 0 0 0 0 0 0 20 # only whole-line comments\n{CAMERAS}"),
        format!("version 1\n{CAMERAS}camera 360 3 6 7 6 11 16\n"),
        "version 1\ncamera 1 0 0 0 1 0 0\ncamera 360 0 0 0 1 0 0\n".to_owned(),
        "version 1\ncamera 0 0 0 0 1 0 0\ncamera 361 0 0 0 1 0 0\n".to_owned(),
        "version 1\ncamera 0 NaN 0 0 1 0 0\ncamera 360 0 0 0 1 0 0\n".to_owned(),
        "version 1\ncamera 0 0 0 0 1 0 1\ncamera 360 0 0 0 -1 0 1\n".to_owned(),
    ] {
        assert!(parse_scene(&bad).is_err(), "accepted {bad:?}");
    }
}

#[test]
fn replay_edits_the_exact_patch_in_eighteen_real_revisions() {
    assert_eq!(DEFAULT_SEED, 24301);
    assert_eq!(KEYFRAMES.len(), KEYFRAME_NAMES.len());
    let (mut replay, mut demo, mut camera) = Replay::new(DVec3::ZERO).unwrap();
    let (ship, dock) = (
        &demo.logic.entities[SHIP_INDEX],
        &demo.logic.entities[DOCK_INDEX],
    );
    let original = ship.model.snapshot();
    let dock_original = dock.model.snapshot();
    assert_eq!(original.version(), 1);
    assert_eq!(dock_original.version(), 1);
    assert!(replay.step(&mut demo, &mut camera, 2).is_err());
    let mut expected_hole = None;
    let mut edits = Vec::new();
    let expected_cells = HashSet::from([
        CellCoord(IVec3::new(0, -1, 0)),
        CellCoord(IVec3::new(1, -1, 0)),
        CellCoord(IVec3::new(0, 0, 0)),
        CellCoord(IVec3::new(1, 0, 0)),
    ]);
    assert_eq!(
        edited_cells().into_iter().collect::<HashSet<_>>(),
        expected_cells
    );

    for tick in 0..=360 {
        let before = demo.logic.entities[SHIP_INDEX].model.snapshot();
        let previous_hole = expected_hole;
        expected_hole = match tick {
            120 => Some(Aabb {
                min: IVec3::new(31, -4, 10),
                max: IVec3::new(32, 3, 17),
            }),
            150..=165 => {
                let mut grown = previous_hole.unwrap();
                match (tick - 150) % 4 {
                    0 => grown.max.y += 1,
                    1 => grown.min.y -= 1,
                    2 => grown.max.z += 1,
                    _ => grown.min.z -= 1,
                }
                Some(grown)
            }
            210 => None,
            _ => previous_hole,
        };
        replay.step(&mut demo, &mut camera, tick).unwrap();
        let model = &demo.logic.entities[SHIP_INDEX].model;
        let after = model.snapshot();
        assert!(
            (demo.logic.simulation_time - tick as f64 / 60.0).abs() < 1e-15,
            "tick {tick}"
        );
        assert!(Arc::ptr_eq(
            &demo.logic.entities[DOCK_INDEX].model.snapshot(),
            &dock_original
        ));
        if previous_hole == expected_hole {
            assert!(
                Arc::ptr_eq(&before, &after),
                "tick {tick} changed content without an edit"
            );
            continue;
        }
        assert_eq!(after.version(), before.version() + 1, "tick {tick}");
        assert_eq!(after.journal().source_revision, before.version());
        edits.push(tick);
        let changed: Vec<_> = voxels(FULL_HOLE)
            .filter(|&p| before.symbol_at(p) != after.symbol_at(p))
            .collect();
        assert!(!changed.is_empty(), "tick {tick} did not edit any cells");
        for p in voxels(FULL_HOLE) {
            let expected = if expected_hole.is_some_and(|hole| hole.contains(p)) {
                Symbol::AIR
            } else {
                WALL
            };
            assert_eq!(after.symbol_at(p), expected, "tick {tick}, {p:?}");
        }
        if tick == 120 || tick == 210 {
            assert_eq!(changed.len(), if tick == 120 { 128 } else { 512 });
            let CellInvalidation::Cells(invalidated) =
                invalidated_cells(model, &after, Some(before.version()))
            else {
                panic!("tick {tick} must have granular invalidation");
            };
            assert_eq!(
                invalidated.into_iter().collect::<HashSet<_>>(),
                expected_cells
            );
        }
        if tick == 165 {
            assert_eq!(expected_hole, Some(FULL_HOLE));
            let CellInvalidation::Cells(invalidated) = invalidated_cells(model, &after, Some(1))
            else {
                panic!("multi-version dirty history must remain available");
            };
            assert!(
                invalidated
                    .into_iter()
                    .collect::<HashSet<_>>()
                    .is_superset(&expected_cells)
            );
        }
        replay.step(&mut demo, &mut camera, tick).unwrap();
        assert!(Arc::ptr_eq(
            &after,
            &demo.logic.entities[SHIP_INDEX].model.snapshot()
        ));
    }
    assert_eq!(
        edits,
        EDIT_TICKS.iter().map(|event| event.0).collect::<Vec<_>>()
    );
    assert!(replay.step(&mut demo, &mut camera, 210).is_err());
    assert!(replay.step(&mut demo, &mut camera, 361).is_err());
    let restored = demo.logic.entities[SHIP_INDEX].model.snapshot();
    assert_eq!(restored.version(), 19);
    assert_eq!(restored.aabb(), original.aabb());
    for p in voxels(original.aabb().unwrap()) {
        assert_eq!(restored.symbol_at(p), original.symbol_at(p), "{p:?}");
    }
}

#[test]
fn world_replay_edits_and_repairs_without_a_mesh_host() {
    let origin = DVec3::new(1e12, -1e12, 1e12);
    for fleet in [None, Some(10)] {
        let (mut replay, mut world, mut camera) = match fleet {
            None => Replay::new_world(origin),
            Some(fleet) => Replay::new_harbor_world(origin, fleet),
        }
        .unwrap();
        assert_eq!(world.origin, origin);
        assert_eq!(world.entities.len(), fleet.unwrap_or(1) + 1);
        assert!(replay.step_world(&mut world, &mut camera, 2).is_err());
        assert_eq!(world.simulation_time, 0.0);

        let originals: Vec<_> = world.entities.iter().map(|e| e.model.snapshot()).collect();
        let initial_dock_pose = world.entities[DOCK_INDEX].pose;
        let initial_tender_pose = world.entities.get(DOCK_INDEX + 1).map(|e| e.pose);
        let full_open_tick = EDIT_TICKS[EDIT_TICKS.len() - 2].0;
        let mut expected_revision = 1;

        for tick in 0..=REPAIR_TICK {
            let before = world.entities[SHIP_INDEX].model.snapshot();
            replay.step_world(&mut world, &mut camera, tick).unwrap();
            let after = world.entities[SHIP_INDEX].model.snapshot();
            if EDIT_TICKS.iter().any(|&(when, _)| when == tick) {
                expected_revision += 1;
                for (position, symbol) in edited_voxels_at(tick) {
                    assert_ne!(before.symbol_at(position), symbol);
                    assert_eq!(after.symbol_at(position), symbol);
                }
                replay.step_world(&mut world, &mut camera, tick).unwrap();
                assert!(Arc::ptr_eq(
                    &after,
                    &world.entities[SHIP_INDEX].model.snapshot()
                ));
            } else {
                assert!(Arc::ptr_eq(&before, &after));
            }
            assert_eq!(after.version(), expected_revision);
            if let Some(air) = match tick {
                OPEN_TICK => Some(128),
                tick if tick == full_open_tick => Some(512),
                REPAIR_TICK => Some(0),
                _ => None,
            } {
                assert_eq!(
                    voxels(FULL_HOLE)
                        .filter(|&p| after.symbol_at(p).is_air())
                        .count(),
                    air
                );
            }
        }

        let ship = &world.entities[SHIP_INDEX];
        let repaired = ship.model.snapshot();
        assert_eq!(repaired.version(), 19);
        assert!(
            voxels(FULL_HOLE).all(|p| repaired.symbol_at(p) == originals[SHIP_INDEX].symbol_at(p))
        );
        assert_eq!(world.simulation_time, REPAIR_TICK as f64 * TICK_SECONDS);
        for (entity, original) in world.entities.iter().zip(&originals).skip(1) {
            assert!(Arc::ptr_eq(&entity.model.snapshot(), original));
        }
        assert_eq!(world.entities[DOCK_INDEX].pose, initial_dock_pose);
        if let Some(initial) = initial_tender_pose {
            let tender = world.entities[DOCK_INDEX + 1].pose;
            let traveled = DVec3::Y * (40.0 * world.simulation_time);
            assert_eq!(tender.translation(), initial.translation() - traveled);
            assert_eq!(ship.pose.translation(), origin + traveled);
        }
        let (eye, target) = camera_at(&replay.camera_keys, REPAIR_TICK);
        assert_eq!(camera.position, ship.pose.transform_point(eye));
        assert!(camera.forward().abs_diff_eq(
            ship.pose.transform_normal((target - eye).normalize()),
            1e-12
        ));
    }
}

#[test]
fn wall_edit_leaves_no_partial_revision_on_error() {
    let patch = hole_after_growth(0);
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.fill(patch.min, patch.max, WALL).unwrap();
    edit.set(patch.max, Symbol::AIR).unwrap();
    edit.publish();

    let before = model.snapshot();
    assert!(edit_wall(&mut model, 120, 0).is_err());
    let after = model.snapshot();
    assert!(Arc::ptr_eq(&before, &after));
    assert_eq!(after.symbol_at(patch.min), WALL);
}

#[test]
fn camera_has_clearance_and_expected_sightlines_even_with_a_far_origin() {
    let offset = DVec3::new(1e12, -1e12, 1e12);
    let (mut replay, mut demo, mut camera) = Replay::new(DVec3::ZERO).unwrap();
    let (mut far, mut far_demo, mut far_camera) = Replay::new(offset).unwrap();
    camera.resize(1600, 900);

    for tick in 0..=360 {
        replay.step(&mut demo, &mut camera, tick).unwrap();
        far.step(&mut far_demo, &mut far_camera, tick).unwrap();
        let (ship, dock) = (
            &demo.logic.entities[SHIP_INDEX],
            &demo.logic.entities[DOCK_INDEX],
        );
        let (far_ship, far_dock) = (
            &far_demo.logic.entities[SHIP_INDEX],
            &far_demo.logic.entities[DOCK_INDEX],
        );
        let (eye, target) = camera_at(&replay.camera_keys, tick);
        let local_eye = ship.pose.inverse_point(camera.position);
        let dock_eye = dock.pose.inverse_point(camera.position);
        assert!(local_eye.abs_diff_eq(eye, 1e-12));
        assert!(camera.forward().abs_diff_eq(
            ship.pose.transform_normal((target - eye).normalize()),
            1e-12
        ));
        assert_eq!(
            camera.forward(),
            far_camera.forward(),
            "origin-dependent camera direction at tick {tick}"
        );
        assert!(
            camera
                .position
                .abs_diff_eq(far_camera.position - offset, 0.00013)
        );
        assert_eq!(ship.pose.rotation(), far_ship.pose.rotation());
        assert!(
            ship.pose
                .translation()
                .abs_diff_eq(far_ship.pose.translation() - offset, 0.00013)
        );
        assert_eq!(dock.pose, RigidPose::default());
        assert_eq!(
            far_dock.pose,
            RigidPose::new(offset, DQuat::IDENTITY).unwrap()
        );
        assert_eq!(ship.model.version(), far_ship.model.version());
        assert_eq!((camera.width, camera.height), (1600, 900));
        assert!(camera.view_projection().unwrap().is_finite());
        let ship_snapshot = ship.model.snapshot();
        let dock_snapshot = dock.model.snapshot();
        assert!(
            clearance(&ship_snapshot, local_eye, METERS_PER_VOXEL),
            "ship eye clearance at tick {tick}"
        );
        assert!(
            clearance(&dock_snapshot, dock_eye, METERS_PER_VOXEL),
            "dock eye clearance at tick {tick}"
        );

        let hit_ship = |tilt| {
            ray_hit(
                &ship_snapshot,
                local_eye,
                ship.pose.rotation().conjugate() * (camera.forward() + DVec3::Z * tilt),
            )
        };
        let hit_dock = |tilt| ray_hit(&dock_snapshot, dock_eye, camera.forward() + DVec3::Z * tilt);
        match tick {
            44 => assert!(
                hit_ship(0.0).is_some_and(|(cell, _)| cell.y >= 0),
                "cargo door blocks the view"
            ),
            115 | 210 | 240 => assert!(hit_ship(0.0).is_some_and(|(cell, symbol)| cell.x == 31
                && FULL_HOLE.contains(cell)
                && symbol == WALL)),
            120..=209 => {
                assert!(
                    hit_ship(0.0).is_none(),
                    "ship blocks the opened hole at tick {tick}"
                );
                // The authored z=1.75m sightline is exactly between voxels 13
                // and 14. RigidPose's quaternion multiplication can move the
                // world eye one ulp to either side even for a pure yaw. Require
                // identical XY and material on both sides, not a floor() tie.
                let (cell, symbol) =
                    hit_dock(0.0).unwrap_or_else(|| panic!("dock pipe not visible at tick {tick}"));
                let part = (cell.x, cell.y, symbol.material());
                assert!(
                    (13..=14).contains(&cell.z)
                        && matches!(
                            part,
                            (79, 67..=69 | 93..=95 | 119..=121, 31)
                                | (80, 66..=70 | 92..=96 | 118..=122, 23)
                                | (80, 77..=81 | 106..=110, 24)
                                | (81, 58..=132, 26)
                        ),
                    "wrong pipe hit at tick {tick}: {cell:?}, {symbol:?}"
                );
                let anchor = match tick {
                    120 => Some((79, 67, 31)),
                    144 => Some((80, 81, 24)),
                    165 => Some((79, 93, 31)),
                    185 => Some((81, 104, 26)),
                    209 => Some((80, 118, 23)),
                    _ => None,
                };
                if let Some(anchor) = anchor {
                    assert_eq!(part, anchor, "pipe landmark at tick {tick}");
                }
                for (tilt, layer) in [(-0.003, 13), (0.003, 14)] {
                    assert!(
                        hit_ship(tilt).is_none(),
                        "ship blocks layer {layer} at tick {tick}"
                    );
                    assert_eq!(
                        hit_dock(tilt),
                        Some((IVec3::new(cell.x, cell.y, layer), symbol)),
                        "pipe layer {layer} at tick {tick}"
                    );
                }
            }
            360 => {
                assert!(hit_ship(0.0).is_none(), "bridge view blocked");
                assert!(
                    hit_dock(0.0).is_some_and(|(cell, _)| cell.y >= 300),
                    "bridge view missing its exterior landmark"
                );
                assert_eq!(ship.pose.translation(), DVec3::Y * 24.0);
                assert!(
                    ship.pose
                        .rotation()
                        .abs_diff_eq(DQuat::from_rotation_z(0.15), 1e-15)
                );
            }
            _ => {}
        }
    }
}

// Exact sphere-versus-box clearance for the authored full voxels.
fn clearance(model: &ModelVersion, eye: DVec3, radius: f64) -> bool {
    let bounds = Aabb {
        min: ((eye - radius) / METERS_PER_VOXEL).floor().as_ivec3(),
        max: ((eye + radius) / METERS_PER_VOXEL).floor().as_ivec3(),
    };
    voxels(bounds).all(|voxel| {
        let min = voxel.as_dvec3() * METERS_PER_VOXEL;
        model.symbol_at(voxel).is_air()
            || eye.distance_squared(eye.clamp(min, min + METERS_PER_VOXEL)) > radius * radius
    })
}

// Test-only full-voxel DDA, in entity-local meters. Not a rendering path.
fn ray_hit(model: &ModelVersion, eye: DVec3, direction: DVec3) -> Option<(IVec3, Symbol)> {
    let eye = eye / METERS_PER_VOXEL;
    let direction = direction / METERS_PER_VOXEL;
    let mut voxel = eye.floor().as_ivec3();
    let mut crossing = DVec3::splat(f64::INFINITY);
    let mut stride = crossing;
    let mut step = IVec3::ZERO;
    for axis in 0..3 {
        let dir = direction[axis];
        if dir != 0.0 {
            step[axis] = if dir > 0.0 { 1 } else { -1 };
            let plane = voxel[axis] + i32::from(dir > 0.0);
            crossing[axis] = (f64::from(plane) - eye[axis]) / dir;
            stride[axis] = dir.abs().recip();
        }
    }
    loop {
        let symbol = model.symbol_at(voxel);
        if !symbol.is_air() {
            return Some((voxel, symbol));
        }
        let next = crossing.min_element();
        if next > 40.0 {
            return None;
        }
        for axis in 0..3 {
            if crossing[axis] == next {
                voxel[axis] += step[axis];
                crossing[axis] += stride[axis];
            }
        }
    }
}

#[test]
fn production_meshcell_keeps_pose_only_frames_and_catches_up_after_edits() {
    let (mut replay, mut demo, mut camera) = Replay::new(DVec3::new(1e9, -1e9, 1e9)).unwrap();
    demo.build(&[]).unwrap();
    assert!(demo.is_converged());
    let cells = edited_cells();
    let initial: Vec<_> = cells
        .iter()
        .map(|&cell| Arc::clone(geometry(&demo).cells.lookup(cell).unwrap()))
        .collect();
    let completed = demo.scheduler.stats().completed;

    for tick in 1..=210 {
        replay.step(&mut demo, &mut camera, tick).unwrap();
        if tick == 120 {
            // Freeze the first real revision, then prevent publishing while more
            // logic edits arrive, independent of how quickly the worker runs.
            demo.frame_budget = FrameBuildBudget {
                dispatches: 0,
                commit_groups: 0,
            };
            let frozen = demo.extract().unwrap();
            assert!(frozen.iter().any(|request| request.revision() == 2));
            demo.schedule(&frozen).unwrap();
        }
        let requests = demo.extract_with_camera(Some(&camera)).unwrap();
        demo.update_builds(&requests, Some(&camera), BuildDeadline::Deferred)
            .unwrap();
        if tick == 119 {
            assert_eq!(geometry(&demo).revision, 1);
            assert_eq!(demo.scheduler.stats().completed, completed);
            assert_eq!(
                demo.render
                    .instances
                    .get(demo.handles[SHIP_INDEX])
                    .unwrap()
                    .pose,
                demo.logic.entities[SHIP_INDEX].pose
            );
            assert!(
                cells.iter().zip(&initial).all(|(&cell, old)| Arc::ptr_eq(
                    old,
                    geometry(&demo).cells.lookup(cell).unwrap()
                ))
            );
        }
        if tick == 165 {
            assert_eq!(geometry(&demo).revision, 1);
            assert_eq!(demo.logic.entities[SHIP_INDEX].model.version(), 18);
            demo.frame_budget = FrameBuildBudget::default();
            demo.build(&[]).unwrap();
            assert_eq!(geometry(&demo).revision, 18);
            assert!(
                cells
                    .iter()
                    .zip(&initial)
                    .all(|(&cell, old)| old.rects
                        != geometry(&demo).cells.lookup(cell).unwrap().rects)
            );
        }
    }
    demo.build(&[]).unwrap();
    assert!(demo.is_converged());
    assert_eq!(geometry(&demo).revision, 19);
    assert!(
        cells
            .iter()
            .zip(initial)
            .all(|(&cell, old)| old.rects == geometry(&demo).cells.lookup(cell).unwrap().rects)
    );
    assert_eq!(demo.publication.rejected_groups, 0);
}

fn geometry(demo: &Demo) -> &EntityGeometry {
    let handle = demo
        .render
        .instances
        .get(demo.handles[SHIP_INDEX])
        .unwrap()
        .geometry
        .unwrap();
    demo.render.geometry(handle).unwrap()
}
