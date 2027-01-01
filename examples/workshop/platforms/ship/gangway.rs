use super::{IVec3, LogicWorld, Symbol, VoxelModel};
use crate::logic::SpatialId;
use isleward_logic::material::STEEL_PANEL;
use voxel::Shape;

const HINGE: IVec3 = IVec3::new(-60, 0, 20);
const TEAL: u8 = 30;
const BRASS: u8 = 26;
const SILVER: u8 = 32;
const WHITE: u8 = 27;

fn gangway() -> VoxelModel {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    let mut put = |x, y, z, material, shape: Shape| {
        edit.set(
            IVec3::new(x, y, z),
            Symbol::from_geometry(shape.as_u8(), material),
        )
        .unwrap();
    };
    for step in 0..10 {
        let a = HINGE.x + (step - 10) * 4;
        let z = HINGE.z + (step - 10) * 2;
        let edge = if step == 0 || step == 9 { BRASS } else { TEAL };
        for x in a..a + 4 {
            for y in -6..6 {
                let material = match y {
                    -6 | 5 => edge,
                    _ if x == a + 3 => STEEL_PANEL,
                    _ => SILVER,
                };
                let level = if step == 0 { 1 } else { z + (x - a) / 2 };
                let profile = if x == HINGE.x - 1 {
                    Shape::RampDownXPos
                } else if step > 0 && (x - a) % 2 == 0 {
                    Shape::RampUpXNeg
                } else {
                    Shape::Full
                };
                put(x, y, level, material, profile);
            }
            // 扶手内收一格，收梯时避开舱口两侧的立柱。
            for (y, rail) in [(-7, -6), (6, 5)] {
                if step == 0 && x < a + 2 {
                    put(x, y, 0, STEEL_PANEL, Shape::Full);
                    put(x, rail, 0, STEEL_PANEL, Shape::Full);
                }
                for level in (z - 1).max(1)..z + 2 {
                    if x == HINGE.x - 1 && level < z + 1 {
                        continue;
                    }
                    let shape = if x == HINGE.x - 1 || x == a + 3 && level == z - 1 {
                        Shape::RampDownXPos
                    } else {
                        Shape::Full
                    };
                    put(x, y, level, STEEL_PANEL, shape);
                }
                if step >= 8 {
                    continue;
                }
                if x == a + 1 && (step % 2 == 0 || step == 7) {
                    for level in (z + 1).max(2)..z + 8 {
                        put(x, rail, level, WHITE, Shape::Full);
                    }
                }
                let height = z + 8 + (x - a) / 2;
                put(x, rail, height, BRASS, Shape::Full);
                let slope = if (x - a) % 2 == 0 {
                    Shape::Full
                } else {
                    Shape::RampUpXNeg
                };
                put(x, rail, height + 1, BRASS, slope);
            }
        }
    }
    edit.publish();
    model
}

pub(super) fn mount(world: &mut LogicWorld, ship: SpatialId) -> Result<SpatialId, String> {
    world.mount_gangway(ship, gangway(), HINGE)
}

#[cfg(test)]
#[test]
fn walk_across_the_hinge_in_both_directions() -> Result<(), String> {
    use crate::logic::{Control, Pose};
    use glam::DVec3;
    let mut world = LogicWorld::default();
    let mut platform = VoxelModel::empty();
    let mut edit = platform.begin_edit();
    for x in -70..135 {
        for y in -40..40 {
            edit.set(IVec3::new(x, y, -1), Symbol::cube(STEEL_PANEL))
                .unwrap();
        }
    }
    edit.publish();
    let dock = world.spawn(platform, Pose::IDENTITY)?;
    world.enable_island(dock, IVec3::NEG_Z, DVec3::ZERO)?;
    super::moor(&mut world, DVec3::ZERO)?;
    let ship = world
        .snapshots()
        .iter()
        .find(|s| s.gangway().is_some())
        .unwrap()
        .id;
    let head = world.gangway(ship).unwrap().head;
    world.spawn_player(DVec3::X * 15.)?;
    world.step([])?;
    for direction in [DVec3::NEG_X, DVec3::X] {
        world.control(Control {
            direction,
            ..Control::default()
        });
        let mut climbed = false;
        for tick in 1..=180 {
            world.step([])?;
            let p = world.player().unwrap();
            let support = p.support.map(|s| s.body);
            assert!(world.gangway(ship).unwrap().angle < 0.002, "{tick}: {p:?}");
            climbed |= support == Some(head.get());
        }
        assert!(climbed);
        let player = world.player().unwrap();
        let expected = if direction.x < 0. { ship } else { dock };
        assert_eq!(
            player.support.map(|s| s.body),
            Some(expected.get()),
            "{player:?}"
        );
    }
    Ok(())
}
