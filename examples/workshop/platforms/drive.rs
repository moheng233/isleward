use super::Block;
use glam::{DVec3, IVec3};
use isleward::{
    logic::{Command, LogicWorld, RotorCommand, RotorState, SpatialId, StructureCommand},
    part::{PartId, PartType, Placement},
    placement::{Action, Change},
    scenes::forest,
};
use isleward_logic::material::{STEEL_PANEL, TIMBER_PANEL};
use voxel::{Orientation, Symbol};

const BLUE: u8 = 25;
const WHITE: u8 = 27;
const GOLD: u8 = 26;
const CYAN: u8 = 30;
const SEATS: [IVec3; 2] = [IVec3::new(-88, 144, 10), IVec3::new(-64, 88, 10)];
pub(super) const AIM: DVec3 = DVec3::new(
    SEATS[0].x as f64 / 8.,
    SEATS[0].y as f64 / 8.,
    (SEATS[0].z as f64 + 0.5) / 8.,
);

fn ring(inner: i32, outer: i32, mut strip: impl FnMut(i32, i32, i32)) {
    for row in (-outer..outer).step_by(2) {
        let span = |radius: i32| (radius * radius - (row + 1).pow(2)).max(0).isqrt();
        let (a, b) = (span(inner), span(outer));
        strip(-b, -a - 1, row);
        strip(a, b - 1, row);
    }
}

fn landmark(block: &mut Block<'_>) {
    let (x, y) = (128, 48);
    block([x - 12, y - 90, 0], [x + 19, y + 89, 5], STEEL_PANEL);
    block([x - 13, y - 91, 6], [x + 20, y + 90, 7], BLUE);
    for sign in [-1, 1] {
        for step in 0..22 {
            let leg = y + sign * (44 - 2 * step);
            let z = 8 + step * 4;
            block([x + 6, leg - 5, z], [x + 15, leg + 4, z + 3], STEEL_PANEL);
        }
    }
    block([x - 3, y - 71, 94], [x + 2, y + 70, 101], WHITE);
    block([x - 3, y - 4, 27], [x + 2, y + 3, 168], WHITE);
    for step in -13..13 {
        let z = 98 + step * 4;
        for spoke in [y + step * 4, y - 4 - step * 4] {
            block([x - 3, spoke - 3, z], [x + 2, spoke + 6, z + 3], WHITE);
        }
    }
    ring(68, 80, |lo, hi, row| {
        block([x - 5, y + lo, 98 + row], [x + 4, y + hi, 99 + row], BLUE);
    });
    ring(68, 71, |lo, hi, row| {
        block([x - 6, y + lo, 98 + row], [x - 6, y + hi, 99 + row], CYAN);
    });
    block([x - 10, y - 12, 86], [x + 16, y + 11, 109], STEEL_PANEL);
    block([x - 12, y - 8, 90], [x - 11, y + 7, 105], GOLD);
}

pub(super) fn machinery(block: &mut Block<'_>) {
    landmark(block);
    for (IVec3 { x, y, z }, color) in SEATS.into_iter().zip([CYAN, GOLD]) {
        ring(18, 20, |lo, hi, row| {
            block([x + lo, y + row, -1], [x + hi, y + row + 1, -1], WHITE);
        });
        for offset in [-20, 18] {
            block([x - 2, y + offset, -1], [x + 1, y + offset + 1, -1], color);
            block([x + offset, y - 2, -1], [x + offset + 1, y + 1, -1], color);
        }
        block([x - 5, y - 5, 0], [x + 4, y + 4, 1], STEEL_PANEL);
        block([x - 4, y - 4, 2], [x + 3, y + 3, 3], color);
        block([x - 3, y - 3, 4], [x + 2, y + 2, z - 2], BLUE);
        block([x - 3, y - 3, z - 1], [x + 2, y + 2, z - 1], WHITE);
    }
}

fn arm(target: SpatialId, weighted: bool) -> StructureCommand {
    let mut voxels = Vec::new();
    let mut add = |x, y, z, material| {
        voxels.push(Change {
            cell: IVec3::new(x, y, z),
            before: Symbol::AIR,
            after: Symbol::cube(material),
        });
    };
    for x in 1..=2 {
        for y in 1..=2 {
            for z in 1..=2 {
                add(x, y, z, STEEL_PANEL);
            }
        }
        for y in -8..12 {
            for z in 3..=4 {
                add(x, y, z, TIMBER_PANEL);
            }
        }
    }
    if weighted {
        for x in 0..4 {
            for y in (-8..-5).chain(9..12) {
                add(x, y, 5, STEEL_PANEL);
            }
        }
    }
    StructureCommand {
        target,
        action: Action::Place,
        voxels,
        install: vec![],
        remove: vec![],
    }
}

fn shafts(world: &LogicWorld, id: SpatialId) -> Result<[RotorState; 2], String> {
    let base = world.snapshot(id).ok_or("动力试场缺失")?;
    let axis = |seat: IVec3| {
        base.parts
            .iter()
            .find(|p| p.support() == Some(seat - IVec3::ONE))
            .and_then(|p| base.rotor(p.key()))
            .ok_or_else(|| format!("动力试场 {seat} 缺少旋转轴"))
    };
    Ok([axis(SEATS[0])?, axis(SEATS[1])?])
}

pub(super) fn start(world: &mut LogicWorld, id: SpatialId) -> Result<(), String> {
    let install = SEATS
        .into_iter()
        .map(|seat| {
            let support = seat - IVec3::ONE;
            Placement::new(
                PartType::native(PartId::Rotor),
                support + IVec3::Z,
                Orientation::default(),
            )
            .supported_by(support)
        })
        .collect();
    forest::settle(
        world,
        StructureCommand {
            target: id,
            action: Action::Place,
            voxels: vec![],
            install,
            remove: vec![],
        },
    )?;
    let [light, heavy] = shafts(world, id)?;
    forest::settle_all(world, vec![arm(light.head, false), arm(heavy.head, true)])?;
    let controls = [light, heavy].map(|r| {
        Command::Rotor(RotorCommand {
            base: id,
            key: r.key,
            powered: true,
            target_rpm: 12,
        })
    });
    for reply in world.step_commands(controls)?.accepted {
        reply?;
    }
    Ok(())
}

#[test]
fn arrival_targets_a_live_shaft_and_removing_weights_equalizes_loads() -> Result<(), String> {
    use super::{DRIVE, SITES};
    use isleward::logic::{Pose, pick::pick_scene};

    let site = SITES[DRIVE];
    let mut world = LogicWorld::default();
    let pose = Pose {
        translation: site.origin.as_dvec3(),
        ..Pose::IDENTITY
    };
    let base = world.spawn(site.model(DRIVE), pose)?;
    world.enable_island(base, IVec3::NEG_Z, DVec3::ZERO)?;
    start(&mut world, base)?;
    world.spawn_player(site.feet())?;
    let [light, heavy] = shafts(&world, base)?;
    let eye = world.player().unwrap().eye();
    let states = world.snapshots();
    let (s, hit) = pick_scene(&states, eye, pose.translation + AIM - eye, 16.).unwrap();
    assert_eq!(super::super::rotor::aimed(s, hit.target), Some(light));
    assert!(light.rpm > heavy.rpm && heavy.rpm > 0.);

    world.advance_before(world.next_tick() + 360)?;
    let [a, b] = shafts(&world, base)?;
    assert!(b.load_n > a.load_n && a.load_n > 0.);
    for (r, count) in [(a, 104), (b, 128)] {
        let head = world.snapshot(r.head).unwrap();
        assert_eq!(head.rotor_head(), Some(r));
        assert_eq!(head.voxels.occupied_voxels(), count);
        assert!((r.rpm - 12.).abs() < 1e-6);
        assert!(r.angle > std::f64::consts::TAU);
    }
    let reverse = Command::Rotor(RotorCommand {
        base,
        key: light.key,
        powered: true,
        target_rpm: -6,
    });
    world.step_commands([reverse])?.accepted[0]
        .as_ref()
        .unwrap();
    let mut cut = arm(heavy.head, true);
    cut.action = Action::Dismantle;
    cut.voxels.retain(|v| v.cell.z == 5);
    for v in &mut cut.voxels {
        std::mem::swap(&mut v.before, &mut v.after);
    }
    forest::settle(&mut world, cut)?;
    world.advance_before(world.next_tick() + 180)?;
    let [a, b] = shafts(&world, base)?;
    assert_eq!((a.head, b.head), (light.head, heavy.head));
    assert!((a.rpm + 6.).abs() < 1e-6 && (b.rpm - 12.).abs() < 1e-6);
    assert!((b.load_n - a.load_n).abs() < 1e-6);
    assert_eq!(
        world.snapshot(b.head).unwrap().voxels.occupied_voxels(),
        104
    );
    assert_eq!(world.snapshots().len(), 3);
    Ok(())
}
