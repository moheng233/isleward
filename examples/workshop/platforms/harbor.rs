use super::Block;
use glam::{DQuat, DVec3, IVec3};
use isleward::{
    logic::{LogicWorld, Pose, SpatialId, StructureCommand},
    part::{PartId, PartType, Placement},
    placement::Action,
    scenes::yard,
};
use isleward_logic::material::{STEEL_PANEL, TIMBER_PANEL};
use voxel::Orientation;

const RED: u8 = 24;
const BLUE: u8 = 25;
const GOLD: u8 = 26;
const WHITE: u8 = 27;
const YELLOW: u8 = 28;
const TEAL: u8 = 30;
const ORANGE: u8 = 31;
const SILVER: u8 = 32;

pub(super) const DOCK_PAD: IVec3 = IVec3::new(216, -96, 0);
pub(in crate::workshop) const PINS: [IVec3; 2] =
    [IVec3::new(171, -106, 12), IVec3::new(171, -86, 12)];
const LOAD: IVec3 = IVec3::new(157, -96, 8);
const START: IVec3 = IVec3::new(-164, -141, 0);
const RUN: i32 = 6 * 8;

pub(super) const CARGO_AIM: DVec3 = DVec3::new(-20.5, -17.625, 0.375);
pub(super) const DOCK_AIM: DVec3 = DVec3::new(21.4375, -10.6875, 1.5625);

fn truss(block: &mut Block<'_>, x: i32, z: i32, color: u8) {
    for base in [z, z + 36] {
        block([x - 3, -154, base], [x + 3, 153, base + 4], color);
        block([x - 4, -154, base], [x + 4, 153, base], color);
    }
    for span in 0..8 {
        let start = span * 36 - 144;
        for step in 0..12 {
            let y = start + step * 3;
            let rise = z + if span % 2 == 0 {
                step * 3
            } else {
                33 - step * 3
            };
            block([x - 2, y, rise], [x + 2, y + 2, rise + 5], color);
        }
    }
    for y in [-144, 144] {
        block([x - 4, y - 4, z], [x + 4, y + 3, z + 40], color);
        block([x - 5, y - 5, z + 36], [x + 5, y + 4, z + 41], WHITE);
    }
}

fn suspended_deck(block: &mut Block<'_>) {
    block([140, -114, -1], [175, -78, -1], STEEL_PANEL);
    block([146, -110, 6], [171, -82, 7], TIMBER_PANEL);
    for x in [146, 171] {
        block([x, -110, 6], [x, -82, 7], STEEL_PANEL);
    }
    block([126, -108, 23], [130, -84, 26], RED);
    for pin in PINS {
        let IVec3 { x, y, .. } = pin - IVec3::X;
        block([124, y - 4, 0], [132, y + 4, 2], STEEL_PANEL);
        block([126, y - 2, 3], [130, y + 2, 26], RED);
        block([126, y - 2, 23], [x + 2, y + 2, 26], RED);
        block([x - 2, y - 2, 22], [x + 2, y + 2, 24], WHITE);
        block([x - 1, y - 1, 13], [x + 1, y + 1, 21], STEEL_PANEL);
        block([x - 1, y - 1, 8], [x + 1, y + 1, 11], STEEL_PANEL);
        for h in [10, 13] {
            block([x - 1, y - 1, h], [x + 1, y + 1, h + 1], RED);
        }
        block(pin.to_array(), pin.to_array(), YELLOW);
        block([176, y - 2, -1], [176, y + 2, -1], YELLOW);
        block([177, y, -1], [182, y, -1], YELLOW);
    }
}

fn boarding_lane(block: &mut Block<'_>) {
    let turn = DOCK_PAD.x + DOCK_PAD.y;
    for y in DOCK_PAD.y..0 {
        let x = turn - y - 1;
        block([x - 4, y, -1], [x + 4, y, -1], 21);
        block([x - 1, y, -1], [x + 1, y, -1], TEAL);
    }
    for y in (-76..-4).step_by(16) {
        let x = turn - y - 1;
        block([x, y - 5, -1], [x + 1, y, -1], WHITE);
        block([x, y - 1, -1], [x + 5, y, -1], WHITE);
    }
    block([90, -3, -1], [turn, 2, -1], 21);
    block([90, -1, -1], [turn, 0, -1], TEAL);
    for x in [96, 108] {
        for i in 0..4 {
            block([x + i, i, -1], [x + i + 1, i, -1], WHITE);
            block([x + i, -i - 1, -1], [x + i + 1, -i - 1, -1], WHITE);
        }
    }
}

pub(super) fn dock(block: &mut Block<'_>) {
    let rails = [104, 176];
    block([-184, -127, -1], [183, 126, -1], STEEL_PANEL);
    for x in (-176..180).step_by(16) {
        block([x, -127, -1], [x, 126, -1], 21);
    }
    for y in [-144, 144] {
        block([-192, y - 16, 11], [191, y + 15, 11], WHITE);
        for edge in [y - 16, y + 15] {
            block([-192, edge, 0], [191, edge, 10], STEEL_PANEL);
            for x in (-192..192).step_by(16) {
                block([x, edge, 8], [x + 7, edge, 10], GOLD);
            }
        }
        for x in [-192, 191] {
            block([x, y - 15, 0], [x, y + 14, 10], SILVER);
        }
        for i in 0..6 {
            let x = 192 + i * 3;
            block([x, y - 9, 0], [x + 2, y + 8, 11 - i * 2], WHITE);
        }
        for x in rails {
            block([x - 10, y - 10, 12], [x + 10, y + 9, 16], STEEL_PANEL);
            block([x - 7, y - 6, 17], [x + 7, y + 5, 62], RED);
            block([x - 8, y - 7, 53], [x + 8, y + 6, 57], ORANGE);
        }
    }
    for x in rails {
        truss(block, x, 62, RED);
    }
    let [left, right] = rails;
    block([left + 3, -144, 63], [right - 3, 143, 64], TIMBER_PANEL);
    for y in (-144..144).step_by(24) {
        block([left, y, 59], [right, y + 2, 62], STEEL_PANEL);
    }
    suspended_deck(block);
    boarding_lane(block);
}

pub(super) fn dock_load(id: SpatialId) -> StructureCommand {
    let cargo = Placement::new(
        PartType::native(PartId::Cargo),
        LOAD,
        Orientation::default(),
    )
    .supported_by(LOAD - IVec3::Z);
    StructureCommand {
        target: id,
        action: Action::Place,
        voxels: vec![],
        remove: vec![],
        install: vec![cargo],
    }
}

fn crane(block: &mut Block<'_>) {
    for x in [-20, 60] {
        for y in [-144, 144] {
            block([x - 11, y - 12, 0], [x + 10, y + 11, 6], STEEL_PANEL);
            block([x - 8, y - 8, 7], [x + 7, y + 7, 15], WHITE);
            block([x - 1, y - 6, 16], [x + 1, y + 5, 130], GOLD);
            for dx in [-6, 5] {
                block([x + dx, y - 7, 16], [x + dx + 1, y + 6, 130], YELLOW);
            }
            for z in [36, 112] {
                block([x - 7, y - 8, z], [x + 7, y + 7, z + 5], WHITE);
            }
        }
        truss(block, x, 130, GOLD);
        block([x - 4, -154, 168], [x + 4, 153, 170], YELLOW);
    }
    for y in [-144, 144] {
        block([-23, y - 5, 125], [63, y + 4, 130], GOLD);
        block([-120, y - 6, -1], [203, y + 5, -1], STEEL_PANEL);
        block([-120, y - 1, -1], [203, y, -1], SILVER);
    }
    block([-25, -44, 171], [65, -24, 175], STEEL_PANEL);
    block([6, -42, 176], [34, -26, 181], BLUE);
    for x in [9, 31] {
        block([x, -34, 52], [x + 1, -33, 170], STEEL_PANEL);
    }
    block([5, -38, 49], [35, -29, 52], YELLOW);
    block([18, -35, 43], [21, -32, 48], STEEL_PANEL);
    block([18, -35, 40], [25, -32, 42], STEEL_PANEL);
    block([24, -35, 43], [25, -32, 44], STEEL_PANEL);
}

fn container(block: &mut Block<'_>, x: i32, y: i32, z: i32, paint: u8) {
    for h in [z, z + 19] {
        block([x, y, h], [x + 39, y + 19, h], STEEL_PANEL);
    }
    for u in [x, x + 39] {
        block([u, y, z + 1], [u, y + 19, z + 18], paint);
        for i in [1, 8, 11, 18] {
            block([u, y + i, z + 1], [u, y + i, z + 18], STEEL_PANEL);
        }
        block([u, y + 3, z + 12], [u, y + 6, z + 15], WHITE);
    }
    for v in [y, y + 19] {
        block([x + 1, v, z + 1], [x + 38, v, z + 18], paint);
        for i in (3..38).step_by(4) {
            block([x + i, v, z + 2], [x + i, v, z + 17], SILVER);
        }
    }
}

fn lane(block: &mut Block<'_>) {
    let IVec3 { x, y, .. } = START;
    block([x - 4, y - 6, -1], [x + 6, y + RUN + 6, -1], STEEL_PANEL);
    for side in [x - 4, x + 6] {
        block([side, y - 5, -1], [side, y + 5, -1], WHITE);
        block([side, y + RUN - 5, -1], [side, y + RUN + 5, -1], YELLOW);
    }
    block([x - 4, y - 5, -1], [x + 6, y - 5, -1], WHITE);
    block([x - 4, y + RUN, -1], [x + 6, y + RUN + 1, -1], YELLOW);
    for i in 0..=6 {
        let t = y + i * 8;
        block([x + 8, t, -1], [x + 11, t, -1], WHITE);
    }
    for t in [y + 14, y + 27, y + 40] {
        for r in 0..=2 {
            block([x - r, t - r, -1], [x - r, t - r + 1, -1], YELLOW);
            block([x + r, t - r, -1], [x + r, t - r + 1, -1], YELLOW);
        }
    }
}

pub(super) fn cargo(block: &mut Block<'_>) {
    crane(block);
    for (x, y, colors) in [
        (128, -133, &[RED, TEAL][..]),
        (171, -133, &[WHITE]),
        (128, -109, &[GOLD, BLUE, RED]),
        (171, -109, &[TEAL, WHITE]),
        (138, 63, &[WHITE, RED]),
        (138, 87, &[TEAL]),
        (-196, 80, &[TEAL, WHITE]),
        (-148, 80, &[RED]),
        (-196, 105, &[GOLD, BLUE, RED]),
    ] {
        for (level, &color) in colors.iter().enumerate() {
            container(block, x, y, level as i32 * 20, color);
        }
    }
    lane(block);
}

pub(super) fn stack(world: &mut LogicWorld, origin: DVec3) -> Result<(), String> {
    for z in [0, 6] {
        let pose = Pose {
            translation: origin + (START + IVec3::Z * z).as_dvec3() / 8.,
            rotation: DQuat::from_rotation_z(-std::f64::consts::FRAC_PI_2),
        };
        world.spawn_rigid(yard::practice_crate()?, pose, DVec3::ZERO)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{CARGO, DOCK, SITES};
    use super::*;
    use isleward::logic::{
        EditCommand, Grip, Outcome, TractorInput, WorkshopControl,
        pick::{HitTarget, pick_scene},
    };
    use isleward::scenes::forest;
    use voxel::Symbol;

    fn visit(index: usize) -> Result<(LogicWorld, SpatialId), String> {
        let site = SITES[index];
        let origin = site.origin.as_dvec3();
        let mut world = LogicWorld::default();
        let id = world.spawn(
            site.model(index),
            Pose {
                translation: origin,
                ..Pose::IDENTITY
            },
        )?;
        if index == DOCK {
            forest::settle(&mut world, dock_load(id))?;
        }
        world.enable_island(id, IVec3::NEG_Z, DVec3::ZERO)?;
        if index == CARGO {
            stack(&mut world, origin)?;
        }
        world.spawn_player(site.feet())?;
        world.workshop_control(WorkshopControl::default());
        world.advance_before(world.next_tick() + 45)?;
        Ok((world, id))
    }

    #[test]
    fn both_pins_are_visible_from_the_gate_and_only_the_last_cut_releases_the_load()
    -> Result<(), String> {
        let (mut world, id) = visit(DOCK)?;
        let cargo = world.snapshot(id).unwrap().parts.occupant(LOAD).unwrap();
        for (i, cell) in PINS.into_iter().enumerate() {
            let eye = world.player().unwrap().eye();
            let target = world
                .snapshot(id)
                .unwrap()
                .pose
                .point((cell.as_dvec3() + 0.5) / 8.);
            let states = world.snapshots();
            let (hit, result) = pick_scene(&states, eye, (target - eye).normalize(), 16.).unwrap();
            assert_eq!(hit.id, id);
            assert_eq!(
                result.target,
                HitTarget::Voxel {
                    cell,
                    normal: IVec3::X
                }
            );
            assert_eq!(hit.voxels.symbol_at(cell), Symbol::cube(YELLOW));
            assert!(hit.parts.get(cargo).is_some());
            let cut = world.step([EditCommand {
                target: id,
                action: Action::Dismantle,
                material: Symbol::AIR,
                cells: vec![cell],
            }])?;
            assert_eq!(cut.accepted, [Ok(1)]);
            world.advance_before(cut.tick + Action::Dismantle.duration())?;
            let report = world.step([])?;
            assert!(
                matches!(report.outcomes.as_slice(), [Outcome::Committed(_, _)]),
                "{:?}",
                report.outcomes
            );
            assert_eq!(world.snapshot(id).unwrap().family_size(), i + 1);
        }
        assert!(world.snapshot(id).unwrap().parts.is_empty());
        let deck = world.snapshots().into_iter().find(|s| s.id != id).unwrap();
        assert_eq!(deck.family, id);
        assert!(deck.linear.z < 0.);
        assert_eq!(
            deck.parts.get(cargo).unwrap().support(),
            Some(LOAD - IVec3::Z)
        );
        assert_eq!(deck.voxels.occupied_voxels(), 26 * 29 * 2 + 2 * 3 * 3 * 4);
        Ok(())
    }

    #[test]
    fn grab_only_the_lower_box_at_arrival_and_carry_both_to_the_yellow_line() -> Result<(), String>
    {
        let (mut world, island) = visit(CARGO)?;
        let eye = world.player().unwrap().eye();
        let site = SITES[CARGO];
        let direction = (site.origin.as_dvec3() + site.aim - eye).normalize();
        let states = world.snapshots();
        let (base, hit) = pick_scene(&states, eye, direction, Grip::REACH).unwrap();
        assert_ne!(base.id, island);
        let top = states
            .iter()
            .find(|s| s.id != island && s.id != base.id)
            .unwrap();
        assert_eq!(base.free_mass, top.free_mass);
        assert!(top.pose.translation.z > base.pose.translation.z);
        let hand = eye + direction * hit.distance;
        world.tractor(TractorInput::Grab {
            target: base.id,
            revision: base.structure_revision,
            direction,
        });
        world.step([])?;
        for tick in 0..=360 {
            let t = f64::from(tick);
            let smooth = |u: f64| 0.5 * (1. - (u.clamp(0., 1.) * std::f64::consts::PI).cos());
            let delta = DVec3::new(0., 6. * smooth((t - 120.) / 180.), 0.8 * smooth(t / 90.));
            let ray = hand + delta - eye;
            world.tractor(TractorInput::Aim {
                direction: ray.normalize(),
                distance: ray.length(),
                turn: DQuat::IDENTITY,
            });
            world.step([])?;
        }
        let carried = world.snapshot(base.id).unwrap();
        let cargo = world.snapshot(top.id).unwrap();
        assert!(carried.grip.is_some() && cargo.grip.is_none());
        assert!(carried.pose.translation.z > base.pose.translation.z + 0.7);
        assert!((carried.pose.translation.y - base.pose.translation.y - 6.).abs() < 0.01);
        assert!(
            carried
                .pose
                .local(cargo.pose.translation)
                .abs_diff_eq(DVec3::Z * 0.75, 0.01)
        );
        Ok(())
    }
}
