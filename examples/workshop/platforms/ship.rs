use super::{IVec3, Symbol, VoxelModel};

const JIANYUN: &[u8] = include_bytes!("../../../assets/workshop/jianyun.voxels");

pub(super) fn jianyun() -> VoxelModel {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    let (cells, remainder) = JIANYUN.as_chunks::<5>();
    assert!(remainder.is_empty());
    for &[x, y, z, material, geometry] in cells {
        let cell = IVec3::new(i32::from(x) - 128, i32::from(y) - 128, i32::from(z));
        edit.set(cell, Symbol::from_geometry(geometry, material))
            .expect("valid ship cell");
    }
    edit.publish();
    model
}

#[cfg(test)]
mod tests {
    use super::super::{DOCK, SITES, shipyard};
    use crate::logic::{
        Control, WorkshopControl,
        pick::{self, HitTarget},
    };
    use glam::DVec3;
    use isleward_logic::material::GLASS;

    #[test]
    fn walk_aboard_and_pick_the_real_windows() -> Result<(), String> {
        let mut world = shipyard()?.world;
        let origin = SITES[DOCK].origin.as_dvec3();
        let dock = world.player().unwrap().support.unwrap().body;
        let control = |direction| WorkshopControl {
            movement: Control {
                direction,
                ..Control::default()
            },
            ..WorkshopControl::default()
        };
        world.workshop_control(control(DVec3::X));
        for tick in 1..=318 {
            world.step([])?;
            let p = world.player().unwrap();
            assert!(!p.flying());
            let local = p.feet - origin;
            if tick == 180 {
                assert_ne!(p.support.unwrap().body, dock);
                assert!((local.z - 2.5).abs() < 0.01, "{local:?}");
            }
        }
        let p = world.player().unwrap();
        let local = p.feet - origin;
        assert!(
            (5.0..5.8).contains(&local.x) && (local.z - 3.5).abs() < 0.01,
            "{local:?}"
        );
        let states = world.snapshots();
        for direction in [
            DVec3::X,
            DVec3::new(-0.35, 1., 0.),
            DVec3::new(-0.35, -1., 0.),
        ] {
            let (ship, hit) = pick::pick_scene(&states, p.eye(), direction, 3.).unwrap();
            let HitTarget::Voxel { cell, .. } = hit.target else {
                unreachable!()
            };
            assert_eq!(ship.id.get(), p.support.unwrap().body);
            assert_eq!(
                ship.voxels.symbol_at(cell).material(),
                GLASS,
                "{direction:?} {cell:?}"
            );
        }
        world.workshop_control(control(DVec3::NEG_X));
        world.advance_before(world.next_tick() + 360)?;
        let p = world.player().unwrap();
        assert_eq!(p.support.unwrap().body, dock);
        assert!(p.feet.x < origin.x - 12., "{p:?}");
        Ok(())
    }
}
