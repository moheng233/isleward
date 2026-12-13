use std::{
    collections::BTreeMap,
    sync::Arc,
    time::{Duration, Instant},
};

use bootstarp_render::scene::{Bounds, LogicalEntityId};
use voxel::ModelVersion;
use voxel_render::scene::{CellInvalidation, METERS_PER_VOXEL, invalidated_cells};

use super::*;
use crate::demo::BuildDeadline;
use crate::demo::gs0::{
    EDIT_TICKS, FULL_HOLE, KEYFRAMES, LAST_TICK, WALL, camera_at, edited_cells, edited_voxels_at,
    scene_fingerprint,
};

#[test]
fn harbor_rejects_invalid_scales_and_boxes_before_building() {
    for invalid in [0, 2, 9, 99, 101, usize::MAX] {
        assert!(Replay::new_harbor(DVec3::ZERO, invalid).is_err());
    }
    assert!(Replay::new_harbor(DVec3::NAN, 1).is_err());

    const SUFFIX: &str = "tender -22 -39 -12 -22 -39 -12 23\n\
                          camera 0 0 0 0 1 0 0\ncamera 360 0 0 0 1 0 0\n";
    let validate = |records: &str| {
        let source = format!("version 1\n{records}\n{SUFFIX}");
        let Scene {
            writes: [tender, dock],
            ..
        } = parse_asset(&source, SceneAsset::Harbor)?;
        validate_layout(&dock, &tender)
    };
    assert!(validate("# inclusive limits\ndock -145 0 0 -145 639 0 20").is_ok());
    assert!(validate("dock 0 0 128 0 639 128 20").is_ok());
    for (records, reason) in [
        ("dock 144 0 0 144 640 0 23", "80 m tile"),
        ("dock -144 0 0 -144 639 0 23", "intrudes into the channel"),
        ("dock 143 0 127 143 639 127 23", "intrudes into the channel"),
        ("dock 144 0 0 33554432 0 0 23", "coordinate range"),
        ("dock 144 0 0 1000000 639 288 23", "voxel write budget"),
        (
            "dock 144 0 0 144 639 0 23\ntender 22 0 0 22 0 0 23",
            "traffic envelope",
        ),
        ("dock 144 0 0 144 639 0 23 # trailing", "expected 8 fields"),
        ("ship 0 0 0 0 0 0 23", "unknown record"),
    ] {
        let error = validate(records).unwrap_err();
        assert!(
            error.starts_with("harbor.scene:") && error.contains(reason),
            "{error}"
        );
    }
    let scattered = (0..=MAX_DOCK_TILE_BLOCKS)
        .map(|block| {
            let x = 144 + block * 32;
            format!("dock {x} 0 0 {x} 0 0 23\n")
        })
        .collect::<String>();
    assert!(validate(&scattered).unwrap_err().contains("block budget"));
}

#[test]
fn single_ship_harbor_keeps_only_the_original_ship_and_six_exact_port_tiles() {
    let (legacy, old, _) = Replay::new(DVec3::ZERO).unwrap();
    let (harbor, demo, _) = Replay::new_harbor(DVec3::ZERO, 1).unwrap();
    assert_eq!(legacy.fleet_size(), 1);
    assert_eq!(harbor.fleet_size(), 1);
    assert_eq!(legacy.scene_fingerprint(), scene_fingerprint());
    assert_eq!(harbor.scene_fingerprint(), harbor_scene_fingerprint(1));
    assert_ne!(harbor.scene_fingerprint(), legacy.scene_fingerprint());
    assert_eq!(demo.logic.entities.len(), 2);
    assert_eq!(demo.handles.len(), 2);
    assert_eq!(metadata_limits(&old), [4096; 3]);
    assert_eq!(metadata_limits(&demo), [8192; 3]);
    assert_eq!(demo.render.cpu_budget_bytes, old.render.cpu_budget_bytes);

    let original_ship = old.logic.entities[SHIP_INDEX].model.snapshot();
    let ship = demo.logic.entities[SHIP_INDEX].model.snapshot();
    assert_eq!(ship.aabb(), original_ship.aabb());
    assert_eq!(ship.occupied_voxels(), original_ship.occupied_voxels());
    for position in voxels(ship.aabb().unwrap()) {
        assert_eq!(ship.symbol_at(position), original_ship.symbol_at(position));
    }
    let dock = demo.logic.entities[DOCK_INDEX].model.snapshot();
    let old_dock = old.logic.entities[DOCK_INDEX].model.snapshot();
    let legacy_only = IVec3::new(80, 67, 13);
    assert!(!old_dock.symbol_at(legacy_only).is_air());
    assert!(dock.symbol_at(legacy_only).is_air());
    let bounds = dock.aabb().unwrap();
    assert_eq!((bounds.min.y, bounds.max.y), (-640, 3199));
    assert_eq!(dock.occupied_blocks(), 6546);
    assert_eq!(dock.version(), 1);
    for y in [-640, 0, 640, 1280, 1920, 2560] {
        for position in [IVec3::new(148, 0, -5), IVec3::new(-149, 0, -5)] {
            assert!(!dock.symbol_at(position).is_air());
            assert_eq!(
                dock.symbol_at(position + IVec3::Y * y),
                dock.symbol_at(position)
            );
        }
    }
}

#[test]
fn dense_fleet_uses_independent_cargo_and_safe_continuous_routes() {
    let fleet = 100;
    let (mut replay, mut demo, mut camera) = Replay::new_harbor(DVec3::ZERO, fleet).unwrap();
    let snapshots: Vec<_> = demo
        .logic
        .entities
        .iter()
        .map(|e| e.model.snapshot())
        .collect();
    let initial_poses: Vec<_> = demo.logic.entities.iter().map(|e| e.pose).collect();
    assert_eq!(replay.fleet_size(), fleet);
    assert_eq!(demo.logic.entities.len(), fleet + 1);
    assert_eq!(demo.handles.len(), fleet + 1);
    assert_eq!(metadata_limits(&demo), [8192; 3]);
    assert_eq!(demo.render.cpu_budget_bytes, 512 * 1024 * 1024);
    assert_eq!(
        snapshots
            .iter()
            .map(|s| s.occupied_blocks() as usize)
            .sum::<usize>(),
        8164
    );
    let fingerprints = [1, 10, 100].map(harbor_scene_fingerprint);
    assert_eq!(fingerprints.into_iter().collect::<HashSet<_>>().len(), 3);
    assert_eq!(replay.scene_fingerprint(), fingerprints[2]);
    assert_ne!(replay.scene_fingerprint(), scene_fingerprint());

    let mut ids = HashSet::new();
    let mut models = HashSet::new();
    let mut cargo_profiles = HashSet::new();
    let cargo_volume = Aabb {
        min: IVec3::new(-12, -30, 3),
        max: IVec3::new(11, 5, 20),
    };
    for (index, (entity, model)) in demo.logic.entities.iter().zip(&snapshots).enumerate() {
        assert!(ids.insert(entity.identity));
        assert!(models.insert(Arc::as_ptr(model)));
        assert_eq!(model.version(), 1);
        assert_eq!(entity.identity, LogicalEntityId(index as u64 + 1));
        let render_instance = demo.render.instances.get(demo.handles[index]).unwrap();
        assert_eq!(render_instance.identity, entity.identity);
        assert_eq!(render_instance.pose, initial_poses[index]);
        if index <= DOCK_INDEX {
            continue;
        }
        assert_eq!(model.aabb(), Some(TENDER_LIMITS));
        let cargo: Vec<_> = voxels(cargo_volume)
            .filter(|&p| !model.symbol_at(p).is_air())
            .collect();
        assert!(!cargo.is_empty());
        assert!(
            cargo
                .iter()
                .all(|p| !model.symbol_at(IVec3::new(p.x, p.y, 2)).is_air())
        );
        assert!(
            cargo_profiles.insert(cargo),
            "duplicate solid cargo at entity {index}"
        );
    }
    assert_eq!(cargo_profiles.len(), 99);
    assert_traffic_layout(&demo, DVec3::ZERO, fleet);

    assert!(replay.step(&mut demo, &mut camera, 2).is_err());
    let mut previous_eye = camera.position;
    let mut previous_poses = initial_poses.clone();
    let mut previous_ship = Arc::clone(&snapshots[SHIP_INDEX]);
    let mut edit_ticks = Vec::new();
    for tick in 0..=LAST_TICK {
        replay.step(&mut demo, &mut camera, tick).unwrap();
        let time = tick as f64 / 60.0;
        assert!((demo.logic.simulation_time - time).abs() < 1e-15);
        let ship = &demo.logic.entities[SHIP_INDEX];
        let ship_snapshot = ship.model.snapshot();
        let (eye, target) = camera_at(&replay.camera_keys, tick);
        assert!(
            camera
                .position
                .abs_diff_eq(ship.pose.translation() + eye, 1e-12)
        );
        assert!(
            camera
                .forward()
                .abs_diff_eq((target - eye).normalize(), 1e-12)
        );
        for (i, entity) in demo.logic.entities.iter().enumerate() {
            let expected_speed = match i {
                SHIP_INDEX => 40.0,
                DOCK_INDEX => 0.0,
                _ => -40.0,
            };
            let expected_position =
                initial_poses[i].translation() + DVec3::Y * (expected_speed * time);
            assert!(
                entity
                    .pose
                    .translation()
                    .abs_diff_eq(expected_position, 1e-12)
            );
            assert_eq!(entity.pose.rotation(), initial_poses[i].rotation());

            // Between logical ticks, interpolated eye and body move linearly,
            // with constant orientation. Test that entire relative segment,
            // not merely its two endpoints. On an edit, also check the new
            // completed geometry at the tick boundary.
            let from = previous_poses[i].inverse_point(previous_eye);
            let to = entity.pose.inverse_point(camera.position);
            let interval = if i == SHIP_INDEX {
                &previous_ship
            } else {
                &snapshots[i]
            };
            assert!(
                clear_segment(interval, from, to),
                "camera clipped entity {i} at tick {tick}"
            );
            if i != SHIP_INDEX {
                assert!(Arc::ptr_eq(&entity.model.snapshot(), &snapshots[i]));
            }
            previous_poses[i] = entity.pose;
        }

        let delta: BTreeMap<_, _> = edited_voxels_at(tick)
            .map(|(p, s)| (p.to_array(), s))
            .collect();
        if delta.is_empty() {
            assert!(Arc::ptr_eq(&previous_ship, &ship_snapshot));
        } else {
            edit_ticks.push(tick);
            assert_eq!(ship_snapshot.version(), previous_ship.version() + 1);
            let actual: BTreeMap<_, _> = voxels(FULL_HOLE)
                .filter_map(|p| {
                    let symbol = ship_snapshot.symbol_at(p);
                    (symbol != previous_ship.symbol_at(p)).then_some((p.to_array(), symbol))
                })
                .collect();
            assert_eq!(actual, delta, "edit attribution at tick {tick}");
            assert!(clear_segment(&ship_snapshot, eye, eye));
            if matches!(tick, 120 | 210) {
                let CellInvalidation::Cells(changed) =
                    invalidated_cells(&ship.model, &ship_snapshot, Some(previous_ship.version()))
                else {
                    panic!("tick {tick}: expected the real cross-cell invalidation");
                };
                assert_eq!(
                    changed.into_iter().collect::<HashSet<_>>(),
                    edited_cells().into_iter().collect()
                );
            }
        }
        previous_ship = ship_snapshot;
        previous_eye = camera.position;
    }
    assert_eq!(
        edit_ticks,
        EDIT_TICKS.iter().map(|&(tick, _)| tick).collect::<Vec<_>>()
    );
    assert_eq!(previous_ship.version(), 19);
    assert!(voxels(FULL_HOLE).all(|p| previous_ship.symbol_at(p) == WALL));
    assert!(replay.step(&mut demo, &mut camera, LAST_TICK + 1).is_err());
}

#[test]
fn sparse_fleet_at_far_origin_only_rebuilds_the_edited_ship() {
    let origin = DVec3::new(1e12, -1e12, 1e12);
    let (mut replay, mut demo, mut camera) = Replay::new_harbor(origin, 10).unwrap();
    assert_eq!(demo.logic.entities.len(), 11);
    assert_eq!(replay.scene_fingerprint(), harbor_scene_fingerprint(10));
    assert_traffic_layout(&demo, origin, 10);
    demo.build(&[]).unwrap();
    assert!(demo.is_converged());
    let initial_instances: Vec<_> = demo
        .handles
        .iter()
        .map(|&handle| {
            let instance = demo.render.instances.get(handle).unwrap();
            (instance.geometry.unwrap(), instance.metrics.builds)
        })
        .collect();
    let edited_cells = edited_cells();
    let rectangles = |demo: &Demo| {
        let instance = demo.render.instances.get(demo.handles[SHIP_INDEX]).unwrap();
        let geometry = demo.render.geometry(instance.geometry.unwrap()).unwrap();
        edited_cells
            .iter()
            .map(|&cell| Arc::clone(geometry.cells.lookup(cell).unwrap()))
            .collect::<Vec<_>>()
    };
    let original = rectangles(&demo);

    for tick in 1..=LAST_TICK {
        replay.step(&mut demo, &mut camera, tick).unwrap();
        if matches!(tick, 115 | 120 | 165 | 210) || KEYFRAMES.contains(&tick) {
            let time = tick as f64 / 60.0;
            let (eye, target) = camera_at(&replay.camera_keys, tick);
            assert!(
                camera
                    .position
                    .abs_diff_eq(origin + DVec3::Y * (40.0 * time) + eye, 0.00013)
            );
            assert!(
                camera
                    .forward()
                    .abs_diff_eq((target - eye).normalize(), 1e-12)
            );
            let requests = demo.extract().unwrap();
            assert!(
                requests
                    .iter()
                    .all(|r| r.entity() == demo.handles[SHIP_INDEX])
            );
            demo.build(&requests).unwrap();
            assert!(demo.is_converged());
            for (i, (&handle, &(geometry, builds))) in
                demo.handles.iter().zip(&initial_instances).enumerate()
            {
                let instance = demo.render.instances.get(handle).unwrap();
                assert_eq!(instance.pose, demo.logic.entities[i].pose);
                if i != SHIP_INDEX {
                    assert_eq!(instance.geometry, Some(geometry));
                    assert_eq!(instance.revision, 1);
                    assert_eq!(instance.metrics.builds, builds);
                }
            }
        }
        if tick == 165 {
            assert!(
                rectangles(&demo)
                    .iter()
                    .zip(&original)
                    .all(|(a, b)| a.rects != b.rects)
            );
        }
    }
    assert!(
        rectangles(&demo)
            .iter()
            .zip(&original)
            .all(|(a, b)| a.rects == b.rects)
    );
    assert_eq!(
        demo.logic.entities[SHIP_INDEX].pose.translation(),
        origin + DVec3::Y * 240.0
    );
    assert_eq!(demo.logic.entities[DOCK_INDEX].pose.translation(), origin);
}

#[test]
#[ignore = "full-load CPU warm-up; run explicitly in release"]
fn dense_fleet_warms_every_entity_through_deferred_meshcell() {
    let start = Instant::now();
    let (_, mut demo, mut camera) = Replay::new_harbor(DVec3::ZERO, 100).unwrap();
    let model_startup = start.elapsed();
    camera.resize(2560, 1440);
    let warmup_start = Instant::now();
    let mut pumps = 0;
    while !demo.is_converged() {
        assert!(
            warmup_start.elapsed() < Duration::from_secs(120),
            "warm-up timed out at pump {pumps}: {:?}",
            demo.diagnostics()
        );
        pumps += 1;
        let requests = demo
            .extract_with_camera(Some(&camera))
            .unwrap_or_else(|error| {
                panic!("warm-up extraction failed at pump {pumps}: {error:?}");
            });
        demo.update_builds(&requests, Some(&camera), BuildDeadline::Deferred)
            .unwrap_or_else(|error| panic!("warm-up build failed at pump {pumps}: {error:?}"));
        std::thread::yield_now();
    }
    assert_eq!(demo.handles.len(), 101);
    let live_cells: Vec<_> = demo
        .handles
        .iter()
        .map(|&handle| {
            let instance = demo.render.instances.get(handle).unwrap();
            assert_eq!(instance.revision, 1);
            let geometry = demo.render.geometry(instance.geometry.unwrap()).unwrap();
            assert!(!geometry.cells.is_empty());
            geometry.cells.len()
        })
        .collect();
    assert!(live_cells[DOCK_INDEX] > 4096);
    eprintln!(
        "GS0.2 CPU: model startup {model_startup:?}, warm-up {:?}, {pumps} pumps, {} port and {} total active cells",
        warmup_start.elapsed(),
        live_cells[DOCK_INDEX],
        live_cells.iter().sum::<usize>(),
    );
}

fn metadata_limits(demo: &Demo) -> [usize; 3] {
    let limits = &demo.render.metadata_limits;
    [
        limits.cells_per_entity,
        limits.page_watermarks,
        limits.empty_cells,
    ]
}

fn assert_traffic_layout(demo: &Demo, origin: DVec3, fleet: usize) {
    let world_bounds = |index: usize| {
        let body = &demo.logic.entities[index];
        let bounds = body.model.snapshot().aabb().unwrap();
        Bounds::new(
            bounds.min.as_dvec3() * METERS_PER_VOXEL,
            (bounds.max + IVec3::ONE).as_dvec3() * METERS_PER_VOXEL,
        )
        .unwrap()
        .transformed(
            RigidPose::new(body.pose.translation() - origin, body.pose.rotation()).unwrap(),
        )
    };
    let ship = &demo.logic.entities[SHIP_INDEX];
    assert_eq!(ship.pose, RigidPose::new(origin, DQuat::IDENTITY).unwrap());
    assert_eq!(demo.logic.entities[DOCK_INDEX].pose, ship.pose);
    let ship = world_bounds(SHIP_INDEX);
    let mut tenders: Vec<Bounds> = Vec::new();
    let mut crossings = Vec::<f64>::new();
    for (ordinal, index) in (DOCK_INDEX + 1..=fleet).enumerate() {
        let tender = &demo.logic.entities[index];
        let position = tender.pose.translation() - origin;
        let row = if fleet == 10 {
            ordinal * 2
        } else {
            ordinal / 6
        };
        assert_eq!(
            position,
            DVec3::new(
                if ordinal.is_multiple_of(2) {
                    -11.75
                } else {
                    11.75
                },
                48.0 + 27.0 * row as f64,
                6.0 * ((ordinal / 2) % 3) as f64
            )
        );
        assert_eq!(tender.pose.transform_normal(DVec3::Y), -DVec3::Y);
        let bounds = world_bounds(index);
        assert_eq!(bounds.max.y - bounds.min.y, 9.875);
        assert!(bounds.max.x < ship.min.x || bounds.min.x > ship.max.x);
        assert!(bounds.min.x > -18.0 && bounds.max.x < 18.0 && bounds.max.z < 16.0);
        // A common -Y velocity preserves these pairwise separations forever.
        for other in &tenders {
            assert!(bounds.max.cmplt(other.min).any() || other.max.cmplt(bounds.min).any());
        }
        tenders.push(bounds);
        crossings.push(position.y / 80.0);
    }
    assert!((crossings[0] - 0.6).abs() < 1e-12);
    assert_eq!(crossings.last().copied(), Some(6.0));
    let longest_gap = crossings
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .fold(0.0, f64::max);
    assert!((longest_gap - if fleet == 10 { 0.675 } else { 0.3375 }).abs() < 1e-12);
}

fn clear_segment(model: &ModelVersion, from: DVec3, to: DVec3) -> bool {
    let radius = METERS_PER_VOXEL;
    let model_bounds = model.aabb().unwrap();
    let range = Aabb {
        min: (((from.min(to) - radius) / METERS_PER_VOXEL)
            .floor()
            .as_ivec3()
            - IVec3::ONE)
            .max(model_bounds.min),
        max: ((from.max(to) + radius) / METERS_PER_VOXEL)
            .floor()
            .as_ivec3()
            .min(model_bounds.max),
    };
    range.is_empty()
        || voxels(range).all(|p| {
            if model.symbol_at(p).is_air() {
                return true;
            }
            // Expanding the solid voxel by a cube of radius one voxel is
            // conservative for a spherical eye clearance of the same radius.
            let min = p.as_dvec3() * METERS_PER_VOXEL - radius;
            let max = min + (METERS_PER_VOXEL + radius * 2.0);
            !segment_hits_box(from, to - from, min, max)
        })
}

fn segment_hits_box(from: DVec3, delta: DVec3, min: DVec3, max: DVec3) -> bool {
    let (mut enter, mut leave) = (0.0_f64, 1.0_f64);
    for axis in 0..3 {
        if delta[axis] == 0.0 {
            if from[axis] < min[axis] || from[axis] > max[axis] {
                return false;
            }
        } else {
            let a = (min[axis] - from[axis]) / delta[axis];
            let b = (max[axis] - from[axis]) / delta[axis];
            enter = enter.max(a.min(b));
            leave = leave.min(a.max(b));
            if enter > leave {
                return false;
            }
        }
    }
    true
}
