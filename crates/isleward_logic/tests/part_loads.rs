use glam::{DQuat, DVec3, IVec3};
use isleward_logic::{
    logic::{LogicWorld, Outcome, Pose, SpatialId, SpatialSnapshot, StructureCommand},
    part::{PartConfig, PartId, PartType, Placement},
    placement::{Action, Change},
};
use isleward_physics::{CELL, DT};
use voxel::{Orientation, Symbol, VoxelModel};

const G: f64 = 9.81;
const MASS: f64 = 1000. * CELL * CELL * CELL;
const SUBSTEPS: usize = 4;
const H: f64 = DT / SUBSTEPS as f64;

fn solid(cells: impl IntoIterator<Item = IVec3>) -> VoxelModel {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for cell in cells {
        edit.set(cell, Symbol::cube(7)).unwrap();
    }
    edit.publish();
    model
}

fn commit(world: &mut LogicWorld, order: StructureCommand) {
    let due = world.next_tick() + order.action.duration();
    let result = world.step_commands([order.into()]).unwrap();
    let tx = result.accepted[0].as_ref().unwrap().transaction.unwrap();
    world.advance_before(due).unwrap();
    let report = world.step([]).unwrap();
    assert!(
        matches!(&report.outcomes[..], [Outcome::Committed(id, _)] if *id == tx),
        "{:?}",
        report.outcomes
    );
}

#[derive(Debug, Default)]
struct Errors {
    worlds: usize,
    position: f64,
    center: f64,
    speed: f64,
    angular: f64,
    time: f64,
    impulse: f64,
}

fn load(
    state: &SpatialSnapshot,
    base: SpatialId,
    impact: Option<(usize, f64)>,
    expected: f64,
    errors: &mut Errors,
) {
    let frame = state.debug_contacts().unwrap();
    assert_eq!(frame.tick, state.tick);
    assert!(!frame.truncated);
    let contacts = if impact.is_some() {
        &frame.events
    } else {
        &frame.final_contacts
    };
    let mut total = DVec3::ZERO;
    let mut impulses = [DVec3::ZERO; SUBSTEPS];
    for c in contacts {
        let sign = if (c.first, c.second) == (base, state.id) {
            1.
        } else if (c.second, c.first) == (base, state.id) {
            -1.
        } else {
            continue;
        };
        let impulse = sign * (c.normal_impulse * c.normal + c.friction_impulse);
        if c.normal_impulse > 1e-10 {
            if let Some((k, time)) = impact {
                let i = (c.time / H).floor() as usize;
                let time = if i == (k - 1) % SUBSTEPS {
                    time
                } else {
                    i as f64 * H
                };
                let dt = (c.time - time).abs();
                assert!(
                    dt < 1e-8,
                    "tick={} impact {} expected {time}",
                    state.tick,
                    c.time
                );
                errors.time = errors.time.max(dt);
                impulses[i] += impulse;
            } else {
                assert!(c.supporting);
            }
        }
        total += impulse;
    }
    if let Some((k, _)) = impact {
        let first = (k - 1) % SUBSTEPS;
        let gravity = expected / (k.div_ceil(SUBSTEPS) * SUBSTEPS) as f64;
        for (i, j) in impulses.into_iter().enumerate() {
            let count = if i < first {
                0
            } else if i == first {
                k
            } else {
                1
            };
            assert!(
                j.distance(gravity * count as f64 * DVec3::Z) < 1e-8,
                "substep={i} J={j:?}"
            );
        }
    }
    let dj = total.distance(expected * DVec3::Z);
    assert!(
        dj < 1e-8,
        "tick={} J={total:?} expected {expected}",
        state.tick
    );
    errors.impulse = errors.impulse.max(dj);
}

fn trajectory(
    world: &mut LogicWorld,
    base: SpatialId,
    probe: SpatialId,
    start: DVec3,
    gap: f64,
    mass: f64,
    errors: &mut Errors,
) {
    let fall = |k: usize| G * H * H * (k * (k + 1)) as f64 / 2.;
    let k = (1..).find(|&k| fall(k) >= gap).unwrap();
    let hit = k.div_ceil(SUBSTEPS);
    for n in 1..=hit + 90 {
        if n > 1 {
            world.step([]).unwrap();
        }
        let floor = world.snapshot(base).unwrap();
        let s = world.snapshot(probe).unwrap();
        let pos = floor.pose.point(start) - DVec3::Z * fall(n * SUBSTEPS).min(gap);
        let v = floor.linear - DVec3::Z * if n < hit { G * DT * n as f64 } else { 0. };
        let dx = s.pose.translation.distance(pos);
        let dv = s.linear.distance(v);
        assert!(
            dx < 1e-8 && dv < 1e-8 && s.angular.length() < 1e-8,
            "tick={} n={n}/{hit} gap={gap} start={start:?} dx={dx} dv={dv} w={:?}",
            s.tick,
            s.angular
        );
        errors.position = errors.position.max(dx);
        errors.speed = errors.speed.max(dv);
        errors.angular = errors.angular.max(s.angular.length());
        if n < hit {
            let f = s.debug_contacts().unwrap();
            assert!(
                !s.sleeping
                    && !f.truncated
                    && f.events
                        .iter()
                        .chain(&f.final_contacts)
                        .all(|c| c.normal_impulse <= 1e-10)
            );
        } else if n == hit {
            let t = ((k - 1) % SUBSTEPS) as f64 * H + (gap - fall(k - 1)) / (k as f64 * G * H);
            load(&s, base, Some((k, t)), mass * hit as f64 * G * DT, errors);
        } else if n == hit + 90 {
            assert!(s.sleeping);
            load(&s, base, None, mass * G * DT, errors);
        }
    }
}

fn deck(anchor: IVec3, model: VoxelModel, part: Placement) -> (LogicWorld, SpatialId) {
    let mut world = LogicWorld::default();
    let velocity = if anchor == IVec3::ZERO {
        DVec3::ZERO
    } else {
        DVec3::new(0.75, -0.25, 0.)
    };
    let pose = Pose {
        rotation: DQuat::from_rotation_z(if anchor == IVec3::ZERO { 0. } else { 0.37 }),
        ..Pose::IDENTITY
    };
    let base = world.spawn(model, pose).unwrap();
    world.enable_island(base, anchor, velocity).unwrap();
    commit(
        &mut world,
        StructureCommand {
            target: base,
            action: Action::Place,
            voxels: vec![],
            remove: vec![],
            install: vec![part],
        },
    );
    world.set_contact_debug(true);
    (world, base)
}

fn drop_probe(
    placement: Placement,
    support: IVec3,
    offset: DVec3,
    release: f64,
    height: f64,
    errors: &mut Errors,
) {
    let radius = 4 + (offset.abs().max_element() / CELL).ceil() as i32;
    let floor = (-radius..=radius)
        .flat_map(|x| (-radius..=radius).map(move |y| support + IVec3::new(x, y, 0)));
    let scene = deck(support, solid(floor), placement.supported_by(support));
    probe_on_deck(scene, support, offset, release, height, errors);
}

fn probe_on_deck(
    (mut world, base): (LogicWorld, SpatialId),
    support: IVec3,
    offset: DVec3,
    release: f64,
    height: f64,
    errors: &mut Errors,
) {
    let before = world.snapshot(base).unwrap();
    let key = before.parts.iter().next().unwrap().key();
    let origin = (support + IVec3::Z).as_dvec3() * CELL + offset;
    let start = origin + DVec3::Z * release;
    let probe = world
        .spawn_rigid(
            solid([IVec3::ZERO]),
            Pose {
                translation: before.pose.point(start),
                ..before.pose
            },
            before.linear,
        )
        .unwrap();
    world.step([]).unwrap();
    trajectory(
        &mut world,
        base,
        probe,
        start,
        release - height,
        MASS,
        errors,
    );
    if height > 0. {
        commit(
            &mut world,
            StructureCommand {
                target: base,
                action: Action::Dismantle,
                voxels: vec![],
                remove: vec![key],
                install: vec![],
            },
        );
        assert!(before.parts.get(key).is_some() && world.snapshot(base).unwrap().parts.is_empty());
        trajectory(
            &mut world,
            base,
            probe,
            origin + DVec3::Z * height,
            height,
            MASS,
            errors,
        );
    }
    errors.worlds += 1;
}

const ANCHORS: [IVec3; 2] = [IVec3::ZERO, IVec3::new(-32, -32, 0)];

#[test]
fn rotated_cargo_edges_and_beacon_recesses_transfer_load_to_the_deck() {
    let mut errors = Errors::default();
    for support in ANCHORS {
        let mut orientation = Orientation::default();
        for turn in 0..4 {
            for axis in [DVec3::X, DVec3::NEG_X, DVec3::Y, DVec3::NEG_Y] {
                let long = (axis.x != 0.) == (turn % 2 == 0);
                let cases = [
                    (PartId::Cargo, 3.1, 7., if long { 5. } else { 0. }),
                    (PartId::Beacon, 1.1, 14., 12.),
                    (PartId::Beacon, 2.1, 14., 2.),
                    (PartId::Beacon, 1.1, 5., 2.),
                ];
                for (id, offset, release, height) in cases {
                    let part =
                        Placement::new(PartType::native(id), support + IVec3::Z, orientation);
                    drop_probe(
                        part,
                        support,
                        axis * (offset * CELL),
                        release * CELL,
                        height * CELL,
                        &mut errors,
                    );
                }
            }
            orientation = orientation.rotate();
        }
    }
    eprintln!("cargo/beacon {errors:?}");
}

#[test]
fn only_the_trunk_carries_load_not_the_pickable_crown() {
    let mut errors = Errors::default();
    let oak = PartType::native(PartId::Oak);
    for support in ANCHORS {
        for (seed, yaw_deg) in [(73, 12), (58, -90), (101, 173), (0, 0)] {
            let mut part = Placement::new(oak, support + IVec3::Z, Orientation::default());
            let mut config = oak.definition().default_tree_config().unwrap();
            config.seed = seed;
            config.yaw_deg = yaw_deg;
            part.config = PartConfig::Tree(config);
            let tree = config.shape().unwrap();
            let offset = |p: IVec3| {
                (p.as_dvec3() / 1000. - (tree.root_cell.as_dvec3() + DVec3::splat(0.5)) * CELL)
                    .with_z(0.)
            };
            let tip = tree.stems[2].end;
            let h = f64::from(tip.z) / 1000.;
            drop_probe(part.clone(), support, offset(tip), h + 0.25, h, &mut errors);
            let crown = tree
                .crowns
                .iter()
                .max_by_key(|c| (c.center - tree.stems[0].start).truncate().length_squared())
                .unwrap();
            let xy = offset(crown.center);
            assert!(xy.abs().max_element() > 0.9);
            drop_probe(
                part,
                support,
                xy,
                f64::from(crown.center.z + crown.radii.z) / 1000.,
                0.,
                &mut errors,
            );
        }
    }
    eprintln!("oak {errors:?}");
}

#[test]
fn cutting_a_pedestal_transfers_the_part_and_the_load_with_the_cap() {
    let mut errors = Errors::default();
    for anchor in ANCHORS {
        for gap in [1, 3, 7] {
            let cell = |z| anchor + z * IVec3::Z;
            let cap = cell(gap + 1);
            for (id, kg, height, boxes) in [
                (PartId::Cargo, 40., 5, 1),
                (PartId::Beacon, 24., 12, 3),
                (PartId::Oak, 480., 44, 3),
            ] {
                let part =
                    Placement::new(PartType::native(id), cap + IVec3::Z, Orientation::default())
                        .supported_by(cap);
                let (mut world, base) = deck(anchor, solid((0..=gap + 1).map(cell)), part);
                let before = world.snapshot(base).unwrap();
                let old = before
                    .part_ref(before.parts.iter().next().unwrap().key())
                    .unwrap();
                let payload = (id != PartId::Oak).then(|| {
                    let top = cap + (height + 1) * IVec3::Z;
                    world
                        .spawn_rigid(solid([top]), before.pose, before.linear)
                        .unwrap()
                });
                world.advance_before(world.next_tick() + 90).unwrap();
                if let Some(probe) = payload {
                    load(
                        &world.snapshot(probe).unwrap(),
                        base,
                        None,
                        MASS * G * DT,
                        &mut errors,
                    );
                }
                let cut = (1..=gap)
                    .map(|z| Change {
                        cell: cell(z),
                        before: Symbol::cube(7),
                        after: Symbol::AIR,
                    })
                    .collect();
                commit(
                    &mut world,
                    StructureCommand {
                        target: base,
                        action: Action::Dismantle,
                        voxels: cut,
                        remove: vec![],
                        install: vec![],
                    },
                );
                let body = world
                    .snapshots()
                    .into_iter()
                    .find(|s| s.parts.get(old.key()).is_some())
                    .unwrap();
                assert!(world.part(old).is_none());
                assert_ne!(body.id, base);
                assert_eq!(body.family, base);
                assert_eq!(body.family_size(), 2);
                assert_eq!(body.parts.get(old.key()).unwrap().support(), Some(cap));
                assert_eq!(body.voxels.occupied_voxels(), 1);
                assert_eq!(body.free_mass, Some(kg + MASS));
                let view = body.debug_body().unwrap();
                assert_eq!(view.raw.len() - view.parts_start, boxes);
                let center = cap.as_dvec3()
                    + DVec3::splat(0.5)
                    + DVec3::Z * (0.5 * f64::from(height + 1) * kg / (kg + MASS));
                let dc = body.pose.point(center * CELL).distance(view.center);
                assert!(dc < 1e-10, "{id:?} anchor={anchor:?} gap={gap} dc={dc}");
                errors.center = errors.center.max(dc);
                let total = kg + MASS + if payload.is_some() { MASS } else { 0. };
                trajectory(
                    &mut world,
                    base,
                    body.id,
                    DVec3::ZERO,
                    f64::from(gap) * CELL,
                    total,
                    &mut errors,
                );
                if let Some(probe) = payload {
                    let s = world.snapshot(probe).unwrap();
                    assert!(s.sleeping);
                    load(&s, body.id, None, MASS * G * DT, &mut errors);
                }
                errors.worlds += 1;
            }
        }
    }
    eprintln!("cut {errors:?}");
}
