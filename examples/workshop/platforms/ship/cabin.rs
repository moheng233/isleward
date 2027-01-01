use crate::part::{PartId, PartType, Placement};
use glam::IVec3;
use voxel::{Orientation, Spin};

fn mount(id: PartId, spin: Spin, target: IVec3) -> Placement {
    let orientation = Orientation {
        spin,
        ..Orientation::default()
    };
    Placement::new(PartType::native(id), target, orientation).supported_by(target - IVec3::Z)
}

pub(super) fn furniture() -> Vec<Placement> {
    let mut parts = vec![mount(PartId::Helm, Spin::Deg0, IVec3::new(52, 0, 28))];
    for (spin, side) in [(Spin::Deg90, 1), (Spin::Deg270, -1)] {
        let y = |distance| if side == 1 { distance } else { -distance - 1 };
        for x in [20, 30] {
            parts.push(mount(PartId::Seat, spin, IVec3::new(x, y(6), 28)));
        }
        parts.push(mount(PartId::Console, spin, IVec3::new(42, y(7), 28)));
        for x in [-39, -33, -10, -4] {
            parts.push(mount(PartId::Locker, spin, IVec3::new(x, y(9), 20)));
        }
        parts.push(mount(PartId::Workbench, spin, IVec3::new(-21, y(9), 20)));
    }
    parts
}

#[test]
fn ship_furniture_is_reachable_removable_and_weighed_on_commit() -> Result<(), String> {
    use crate::logic::{LogicWorld, StructureCommand, pick::HitTarget};
    use crate::placement::Action;
    use crate::workshop::fittings::{Catalog, PartTool};
    use glam::DVec3;

    let mut world = LogicWorld::default();
    super::moor(&mut world, DVec3::ZERO)?;
    let plan = furniture();
    assert_eq!(plan.len(), 17);
    let ship = world
        .snapshots()
        .into_iter()
        .find(|state| state.parts.occupant(plan[0].target).is_some())
        .unwrap();
    let catalog = Catalog::native();
    let mut remove = Vec::new();
    let mut install = Vec::new();
    let mut total = 0.;
    for mount in &plan {
        let key = ship.parts.occupant(mount.target).unwrap();
        let item = ship.parts.get(key).unwrap();
        assert!(item.kind().same_definition(&mount.kind));
        assert_eq!(item.support(), mount.support);
        assert!(item.pickup().eq(item.collision()));
        let p = mount.target.as_dvec3() / 8.;
        let (eye, aim) = if item.kind().same_definition(&PartType::native(PartId::Helm)) {
            (DVec3::new(5.2, 0., 5.12), DVec3::new(6.35, 0., 4.45))
        } else {
            (DVec3::new(p.x, 0., p.z + 1.62), p + 0.55 * DVec3::Z)
        };
        let origin = ship.pose.point(eye);
        let hit = ship
            .pick(origin, ship.pose.point(aim) - origin, 3.)
            .unwrap();
        assert_eq!(hit.target, HitTarget::Part(key), "{mount:?}");
        let mut tool = PartTool::default();
        assert!(tool.sample(&catalog, item));
        let dismantle = tool.aim(&catalog, &ship, hit.target, true)?.command?;
        assert_eq!(dismantle.remove, [key]);
        remove.push(key);
        let rebuilt = tool
            .placement(&catalog, mount.target, mount.orientation.base)?
            .supported_by(mount.support.unwrap());
        assert!(rebuilt.kind.same_definition(item.kind()));
        assert_eq!(rebuilt.orientation, mount.orientation);
        install.push(rebuilt);
        total += item.kind().mass_kg();
    }
    assert_eq!(total, 780.);
    let target = ship.id;
    let mass = ship.free_mass.unwrap();
    let dismantle = StructureCommand {
        target,
        action: Action::Dismantle,
        voxels: vec![],
        remove,
        install: vec![],
    };
    let place = StructureCommand {
        target,
        action: Action::Place,
        voxels: vec![],
        remove: vec![],
        install,
    };
    for cmd in [dismantle, place] {
        let adding = cmd.action == Action::Place;
        let due = world.next_tick() + cmd.action.duration();
        let report = world.step_commands([cmd.into()])?;
        assert_eq!(report.accepted[0].as_ref().unwrap().count, plan.len());
        world.advance_before(due)?;
        let during = world.snapshot(target).unwrap();
        assert_eq!(
            during.free_mass.unwrap(),
            if adding { mass - total } else { mass }
        );
        for item in &plan {
            if adding {
                assert!(during.reserved(item.target));
                assert!(during.parts.occupant(item.target).is_none());
                assert!(
                    during
                        .installing_at(item.target)
                        .unwrap()
                        .kind()
                        .same_definition(&item.kind)
                );
            } else {
                let key = ship.parts.occupant(item.target).unwrap();
                assert!(during.removing(key));
                assert_eq!(during.parts.occupant(item.target), Some(key));
            }
        }
        assert_eq!(world.step([])?.committed, plan.len());
        let after = world.snapshot(target).unwrap();
        assert_eq!(
            after.free_mass.unwrap(),
            if adding { mass } else { mass - total }
        );
        for item in &plan {
            assert!(!after.reserved(item.target));
            assert_eq!(after.parts.occupant(item.target).is_some(), adding);
        }
    }
    Ok(())
}
