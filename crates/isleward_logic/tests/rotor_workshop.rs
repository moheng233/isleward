use glam::{DQuat, DVec3, IVec3};
use isleward_logic::{
    logic::{
        Command, LogicWorld, ObjectCommand, ObjectCopy, Pose, RotorCommand, RotorState, SpatialId,
        SpatialSnapshot, StructureCommand, TractorInput,
    },
    part::{PartId, PartType, Placement},
    placement::Action,
};
use isleward_physics::{CELL, Collider, DT, geometry::cell_colliders, solver::overlaps};
use voxel::Orientation;

#[path = "../../../src/scenes/forest.rs"]
pub mod forest;
#[path = "../../../src/scenes/yard.rs"]
pub mod yard;

const PRACTICE: DVec3 = DVec3::new(1.875, -0.5, 0.);
const TOP: DVec3 = DVec3::new(CELL, CELL, 2. * CELL);
const KG: f64 = (12. * 1_200. + 56. * 750. + 220. * 200.) / 512.;
const G: f64 = 9.81;
const GRAVITY: DVec3 = DVec3::new(0., 0., -G);

fn workshop(powered: bool) -> (LogicWorld, SpatialId, RotorState) {
    let mut w = LogicWorld::default();
    let base = w.spawn(yard::deck(), Pose::IDENTITY).unwrap();
    w.enable_island(base, IVec3::NEG_Z, DVec3::ZERO).unwrap();
    w.spawn_player(DVec3::new(0.3, -3.75, 0.)).unwrap();
    let source = w
        .spawn_rigid(
            yard::practice_crate().unwrap(),
            Pose {
                translation: PRACTICE,
                ..Pose::IDENTITY
            },
            DVec3::ZERO,
        )
        .unwrap();
    let rotor = Placement::new(
        PartType::native(PartId::Rotor),
        IVec3::ZERO,
        Orientation::default(),
    )
    .supported_by(IVec3::NEG_Z);
    forest::settle(
        &mut w,
        StructureCommand {
            target: base,
            action: Action::Place,
            voxels: vec![],
            remove: vec![],
            install: vec![rotor],
        },
    )
    .unwrap();
    let r = w
        .snapshots()
        .into_iter()
        .find_map(|s| s.rotor_head())
        .unwrap();
    let report = w
        .step_commands([Command::Rotor(RotorCommand {
            base,
            key: r.key,
            powered,
            target_rpm: 15,
        })])
        .unwrap();
    report.accepted[0].as_ref().unwrap();
    w.advance_before(w.next_tick() + 24).unwrap();
    w.set_contact_debug(true);
    let head = w.snapshot(r.head).unwrap();
    let state = head.rotor_head().unwrap();
    assert!((head.pose.point(DVec3::new(2., 2., 1.) * CELL) - TOP).length() < 1e-9);
    assert!((state.rpm - if powered { 15. } else { 0. }).abs() < 1e-8);
    assert!((state.load_n - 14. * CELL.powi(3) * 1200. * G).abs() < 1e-8);
    assert_eq!(w.snapshot(source).unwrap().free_mass, Some(KG));
    (w, source, state)
}

fn copy(w: &mut LogicWorld, source: SpatialId, pose: Pose) -> SpatialId {
    let eye = w.player().unwrap().eye();
    let sample = ObjectCopy::pick(&w.snapshots(), PRACTICE + 3. * CELL * DVec3::Z - eye).unwrap();
    assert_eq!(sample.target(), source);
    sample.preview(&w.snapshot(source).unwrap(), pose).unwrap();
    let report = w
        .step_commands([ObjectCommand::Copy { sample, pose }.into()])
        .unwrap();
    report.accepted[0].as_ref().unwrap();
    w.snapshots()
        .into_iter()
        .find(|s| s.id != source && s.free_mass == Some(KG))
        .unwrap()
        .id
}

fn drop_copy(powered: bool, offset: DVec3) {
    let (mut w, source, axis) = workshop(powered);
    let pose = Pose {
        translation: TOP + offset + DVec3::Z,
        ..Pose::IDENTITY
    };
    let id = copy(&mut w, source, pose);
    check_fall(w, axis, id, pose.translation.z, DVec3::ZERO);
}

fn check_fall(mut w: LogicWorld, axis: RotorState, id: SpatialId, z0: f64, mut velocity: DVec3) {
    let mut z = z0;
    let mut impact = false;
    for t in 1..=120 {
        let s = w.snapshot(id).unwrap();
        let r = w.snapshot(axis.head).unwrap().rotor_head().unwrap();
        assert_eq!(s.voxels.occupied_voxels(), 288);
        assert_eq!(s.free_mass, Some(KG));
        assert_eq!(s.grip, None);
        assert!(!r.has_direct_mounts);
        let frame = s.debug_contacts().unwrap();
        assert_eq!(frame.tick, s.tick);
        assert!(!frame.truncated);
        let mut j = DVec3::ZERO;
        let mut first = f64::INFINITY;
        for c in &frame.events {
            let sign = if c.first == id {
                assert_eq!(c.second, r.head);
                -1.
            } else if c.second == id {
                assert_eq!(c.first, r.head);
                1.
            } else {
                continue;
            };
            assert!((0. ..=DT).contains(&c.time) && c.normal_impulse >= 0.);
            assert!((sign * c.normal - DVec3::Z).length() < 1e-8);
            assert!((c.point.z - TOP.z).abs() < 1e-5);
            j += sign * (c.normal * c.normal_impulse + c.friction_impulse);
            if c.normal_impulse > 0. {
                first = first.min(c.time);
            }
        }
        // 矩形箱底始终水平，偏心量小于盘面内切圆半径。逐角检查，避免中心高度漏掉倾斜穿入。
        for x in [-4., 4.] {
            for y in [-3., 3.] {
                assert!(
                    s.pose.point(DVec3::new(x, y, 0.) * CELL).z >= TOP.z - 1e-5,
                    "t={t}, pose={:?}",
                    s.pose
                );
            }
        }
        let free = velocity + GRAVITY * DT;
        let dv = s.linear - free;
        assert!(
            (dv * KG - j).length() < 1e-8 + 1e-10 * j.length(),
            "t={t} dv={dv:?} j={j:?}"
        );
        let load = (j + DVec3::Z * axis.load_n * DT).length();
        assert!(
            (r.load_n * DT - load).abs() < 1e-8 + 1e-10 * load,
            "t={t} axis={r:?} j={j:?}"
        );
        // 自由段按四子步积分，扫掠首次触盘的整刻由机构接管。
        let end_z = z + velocity.z * DT + GRAVITY.z * (5. / 8.) * DT * DT;
        if !impact && end_z > TOP.z {
            assert!(first.is_infinite());
            z = end_z;
            assert!((s.pose.translation.z - z).abs() < 1e-8);
        } else if !impact {
            let expected = (TOP.z - z) / free.z;
            assert!(
                (first - expected).abs() < DT * 1e-6,
                "t={t} first={first}, expected={expected}"
            );
            assert!(r.load_n > axis.load_n + KG * G);
            impact = true;
        }
        velocity = s.linear;
        if t == 120 {
            assert!(impact);
            assert!((s.pose.translation.z - TOP.z).abs() < 1e-5);
            assert!(s.linear.z.abs() < 1e-8);
            assert!(r.load_n >= axis.load_n + KG * G - 1e-6);
            if axis.powered {
                assert!(s.angular.z > 0.);
            }
            break;
        }
        w.step([]).unwrap_or_else(|e| {
            panic!(
                "{e}: drop_tick={} world_tick={} before={:?} v={:?} w={:?} rotor={r:?}",
                t + 1,
                s.tick + 1,
                s.pose,
                s.linear,
                s.angular
            )
        });
    }
}

#[test]
fn workshop_copy_drops_on_an_unpowered_rotor() {
    drop_copy(false, DVec3::ZERO)
}

#[test]
fn workshop_copy_drops_off_center_on_a_running_rotor() {
    drop_copy(true, CELL * DVec3::X)
}

fn planar_inertia() -> (f64, f64) {
    let mut moment = 0.;
    let mut center = DVec3::ZERO;
    for x in -4_i32..4 {
        for y in -3_i32..3 {
            let rim = (x == -4 || x == 3, y == -3 || y == 2);
            let density_sum = match rim {
                (true, true) => 2. * 1200. + 4. * 750.,
                (false, false) => 6. * 200.,
                _ if y == -3 && (-1..=0).contains(&x) => 2. * (750. + 1200. + 200.),
                _ => 2. * 750. + 4. * 200.,
            };
            let kg = density_sum * CELL.powi(3);
            let r = DVec3::new(f64::from(x) + 0.5, f64::from(y) + 0.5, 0.) * CELL;
            center += kg * r;
            moment += kg * (r.length_squared() + CELL.powi(2) / 6.);
        }
    }
    let radius_sq = (center / KG).length_squared();
    (moment - KG * radius_sq, radius_sq)
}

#[test]
fn loose_crate_follows_the_disk_through_reverse_brake_and_power_off() {
    use std::f64::consts::TAU;

    let (mut w, source, axis) = workshop(false);
    let pose = Pose {
        translation: TOP + DVec3::Z,
        rotation: DQuat::from_rotation_z(0.37),
    };
    let id = copy(&mut w, source, pose);
    w.advance_before(w.next_tick() + 60).unwrap();
    let disk = 1200. * (128. / 3. - 4. * 17. / 6.) * CELL.powi(5);
    let (cargo, mut radius_sq) = planar_inertia();
    let mut momentum = 0.;
    let mut omega = 0.;
    let mut energy = w
        .snapshot(axis.head)
        .unwrap()
        .rotor_head()
        .unwrap()
        .energy_j;
    for (powered, rpm) in [(true, 15), (true, -15), (true, 0), (false, 15)] {
        let input = RotorCommand {
            base: axis.base,
            key: axis.key,
            powered,
            target_rpm: rpm,
        };
        for tick in 0..=120 {
            if tick == 0 {
                w.step_commands([Command::Rotor(input)]).unwrap().accepted[0]
                    .as_ref()
                    .unwrap();
            } else {
                w.step([])
                    .unwrap_or_else(|e| panic!("{e} {powered} {rpm} {tick}"));
            }
            // 先给空盘施矩，再与散箱粘着。质心沿本刻起点的切线推进，绕轴角动量守恒。
            if powered {
                let demand = disk * (f64::from(rpm) * TAU / 60. - omega);
                momentum += demand.clamp(-360. * DT, 360. * DT);
            }
            omega = momentum / (disk + cargo + KG * radius_sq);
            radius_sq *= 1. + (omega * DT).powi(2);
            let s = w.snapshot(id).unwrap();
            let a = w.snapshot(axis.head).unwrap().rotor_head().unwrap();
            assert_eq!((a.powered, a.target_rpm), (powered, rpm));
            assert_eq!(s.free_mass, Some(KG));
            assert!(!a.has_direct_mounts && s.grip.is_none());
            assert!((s.pose.translation.z - TOP.z).abs() <= 1e-5);
            assert!(a.load_n >= axis.load_n + KG * G - 1e-6);
            let expected = omega * 60. / TAU;
            assert!(
                (a.rpm - expected).abs() < 1e-8,
                "{rpm} {tick} {a:?} expected={expected}"
            );
            assert!((s.angular - omega * DVec3::Z).length() < 1e-8);
            if powered {
                assert!((0. ..=1800.).contains(&a.power_w) && a.power_w > 0.);
                assert!((a.energy_j - energy - a.power_w * DT).abs() < 1e-8);
            } else {
                assert_eq!((a.power_w, a.energy_j), (0., energy));
            }
            energy = a.energy_j;
        }
    }
}

#[test]
fn thrown_crate_can_tip_off_the_disk_and_reach_the_deck() {
    for powered in [false, true] {
        let (mut w, source, axis) = workshop(powered);
        let pose = Pose {
            translation: TOP + DVec3::Z - DVec3::X * 0.42,
            rotation: DQuat::from_rotation_z(0.31) * DQuat::from_rotation_y(0.16),
        };
        let id = copy(&mut w, source, pose);
        let mut disk_hit = None;
        let mut deck_hit = None;
        for tick in 2..=240 {
            w.step([])
                .unwrap_or_else(|e| panic!("{e} {powered} {tick}"));
            let s = w.snapshot(id).unwrap();
            assert_eq!(s.free_mass, Some(KG));
            assert!(s.linear.is_finite() && s.angular.is_finite());
            for x in [-4., 4.] {
                for y in [-3., 3.] {
                    for z in [0., 6.] {
                        assert!(s.pose.point(DVec3::new(x, y, z) * CELL).z >= -1e-5);
                    }
                }
            }
            for c in &s.debug_contacts().unwrap().events {
                if c.normal_impulse <= 0. || (c.first != id && c.second != id) {
                    continue;
                }
                let other = if c.first == id { c.second } else { c.first };
                if other == axis.head {
                    disk_hit.get_or_insert(tick);
                }
                if other == axis.base && c.point.z.abs() <= 1e-5 {
                    deck_hit.get_or_insert(tick);
                }
            }
        }
        assert!(disk_hit.unwrap() < deck_hit.unwrap());
    }
}

fn disk_surface(disk: &SpatialSnapshot) -> Vec<Collider> {
    (0..4)
        .flat_map(|i| (0..4).map(move |j| IVec3::new(i, j, 0)))
        .flat_map(|p| cell_colliders(p, disk.voxels.symbol_at(p)))
        .collect()
}

#[track_caller]
fn check_loose_crate(
    surface: &[Collider],
    disk: &SpatialSnapshot,
    cargo: &SpatialSnapshot,
    case: impl std::fmt::Debug,
) {
    let bounds = Collider::cuboid(
        DVec3::new(-4., -3., 0.) * CELL,
        DVec3::new(4., 3., 6.) * CELL,
    );
    assert!(!surface.is_empty());
    assert_eq!(cargo.free_mass, Some(KG));
    assert!(cargo.grip.is_none() && !disk.rotor_head().unwrap().has_direct_mounts);
    assert!(cargo.linear.is_finite() && cargo.angular.is_finite());
    let frame = cargo.debug_contacts().unwrap();
    assert_eq!(frame.tick, cargo.tick);
    assert!(!frame.truncated, "{case:?}");
    assert!(
        surface
            .iter()
            .all(|c| !overlaps(disk.pose, c, cargo.pose, &bounds)),
        "{case:?}"
    );
    for x in [-4., 4.] {
        for y in [-3., 3.] {
            for z in [0., 6.] {
                assert!(
                    cargo.pose.point(DVec3::new(x, y, z) * CELL).z >= -1e-5,
                    "{case:?}"
                );
            }
        }
    }
}

#[test]
fn practice_crate_survives_tilted_landings_at_different_disk_phases() {
    let mut failures = Vec::new();
    for rpm in [0, 15, -15, 30] {
        for (phase, x, y, yaw, pitch, roll) in [
            (1, 0., 0., 0.3, -0.1, 0.04),
            (5, 0.11, 0.01, 1.4, 0.17, -0.12),
            (9, -0.07, -0.1, -0.6, 0.23, 0.22),
            (17, -0.22, 0.11, 0.43, 0.06, 0.17),
            (21, -0.31, -0.05, 0.1, -0.04, -0.35),
            (29, 0.26, -0.15, -1.1, 0.35, -0.12),
        ] {
            let (mut w, source, axis) = workshop(false);
            let command = RotorCommand {
                base: axis.base,
                key: axis.key,
                powered: rpm != 0,
                target_rpm: rpm,
            };
            w.step_commands([Command::Rotor(command)]).unwrap().accepted[0]
                .as_ref()
                .unwrap();
            w.advance_before(w.next_tick() + phase).unwrap();
            let surface = disk_surface(&w.snapshot(axis.head).unwrap());
            let id = copy(
                &mut w,
                source,
                Pose {
                    translation: TOP + DVec3::new(x, y, 1.),
                    rotation: DQuat::from_rotation_z(yaw)
                        * DQuat::from_rotation_y(pitch)
                        * DQuat::from_rotation_x(roll),
                },
            );
            let mut hit = false;
            for tick in 2..=180 {
                let case = (rpm, phase, tick);
                if let Err(error) = w.step([]) {
                    failures.push((case, error));
                    break;
                }
                let s = w.snapshot(id).unwrap();
                let d = w.snapshot(axis.head).unwrap();
                check_loose_crate(&surface, &d, &s, case);
                hit |= s.debug_contacts().unwrap().events.iter().any(|c| {
                    c.normal_impulse > 0.
                        && ((c.first == id && c.second == axis.head)
                            || (c.second == id && c.first == axis.head))
                });
                if tick == 180 {
                    assert!(hit, "{case:?}");
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

fn release_above_disk(
    powered: bool,
    turn: DQuat,
) -> (LogicWorld, RotorState, SpatialId, f64, DVec3) {
    let (mut w, source, axis) = workshop(powered);
    let eye = w.player().unwrap().eye();
    let grab = DVec3::new(0., -3., 3.) * CELL;
    w.tractor(TractorInput::Grab {
        target: source,
        revision: w.snapshot(source).unwrap().structure_revision,
        direction: (PRACTICE + grab - eye).normalize(),
    });
    w.step([]).unwrap();
    assert!((w.snapshot(source).unwrap().grip.unwrap().local_point - grab).length() < 1e-8);
    let aim = |pos: DVec3, turn: DQuat| {
        let ray = pos + grab - eye;
        TractorInput::Aim {
            direction: ray.normalize(),
            distance: ray.length(),
            turn,
        }
    };
    let above = TOP + DVec3::Z;
    for p in [PRACTICE + above.z * DVec3::Z, above] {
        w.tractor(aim(p, DQuat::IDENTITY));
        w.advance_before(w.next_tick() + 90).unwrap();
        assert!((w.snapshot(source).unwrap().pose.translation - p).length() < 1e-5);
    }
    w.tractor(aim(above, turn));
    w.step([]).unwrap();
    let held = w.snapshot(source).unwrap();
    assert!(held.grip.is_some() && held.angular.z > 0. && held.linear.truncate().length() > 0.);
    w.tractor(TractorInput::Release);
    w.step([]).unwrap();
    let free = w.snapshot(source).unwrap();
    assert_eq!(free.grip, None);
    assert!((free.angular - held.angular).length() < 1e-8);
    assert!((free.linear - held.linear - GRAVITY * DT).length() < 1e-8);
    (w, axis, source, held.pose.translation.z, held.linear)
}

#[test]
fn letting_go_of_the_practice_crate_keeps_its_spin_until_the_unpowered_rotor_takes_load() {
    let (w, axis, source, height, velocity) =
        release_above_disk(false, DQuat::from_rotation_z(0.125));
    check_fall(w, axis, source, height, velocity);
}

#[test]
fn releasing_a_tumbling_crate_hits_the_uncovered_disk_before_the_deck() {
    for powered in [false, true] {
        for tilt in [DVec3::X, -DVec3::Y, DVec3::new(-0.6, 0.8, 0.)] {
            let turn = DQuat::from_rotation_z(0.125) * DQuat::from_axis_angle(tilt, 0.1);
            let (mut w, axis, id, _, _) = release_above_disk(powered, turn);
            let surface = disk_surface(&w.snapshot(axis.head).unwrap());
            assert!(w.snapshot(id).unwrap().angular.truncate().length() > 0.);
            let mut first = None;
            for tick in 2..=180 {
                w.step([])
                    .unwrap_or_else(|e| panic!("{powered} {tilt:?} {tick} {e}"));
                let cargo = w.snapshot(id).unwrap();
                let disk = w.snapshot(axis.head).unwrap();
                check_loose_crate(&surface, &disk, &cargo, (powered, tilt, tick));
                for c in &cargo.debug_contacts().unwrap().events {
                    if c.normal_impulse > 0. && (c.first == id || c.second == id) {
                        first.get_or_insert(if c.first == id { c.second } else { c.first });
                    }
                }
            }
            assert_eq!(first, Some(axis.head));
        }
    }
}
