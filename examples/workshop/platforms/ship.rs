use super::{Action, DVec3, IVec3, LogicWorld, Pose, StructureCommand, Symbol, VoxelModel, forest};
use glam::DQuat;

mod cabin;
mod gangway;

const JIANYUN: &[u8] = include_bytes!("../../../assets/workshop/jianyun.voxels");

pub(super) fn moor(world: &mut LogicWorld, origin: DVec3) -> Result<(), String> {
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
    let pose = Pose {
        translation: origin + DVec3::Z * 0.001,
        rotation: DQuat::from_rotation_z(std::f64::consts::PI),
    };
    let ship = world.spawn_rigid(model, pose, DVec3::ZERO)?;
    // 梯脚和船脚齐平，随船一起落座，避免在已承重的甲板上生成梯脚。
    gangway::mount(world, ship)?;
    forest::settle(
        world,
        StructureCommand {
            target: ship,
            action: Action::Place,
            voxels: vec![],
            remove: vec![],
            install: cabin::furniture(),
        },
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{DOCK, FREE, Gates, HOME, SITES, load, tests::teleport};
    use crate::logic::{
        Command, Control, HelmCommand, LogicWorld, PilotInput, SpatialId, WorkshopControl,
        pick::{self, HitTarget},
    };
    use crate::part::{PartId, PartType};
    use crate::workshop::{KeyCode, helm::controls};
    use glam::DVec3;
    use isleward_logic::material::GLASS;

    fn helm(world: &mut LogicWorld, order: HelmCommand) -> Result<(), String> {
        world
            .step_commands([Command::Helm(order)])?
            .accepted
            .pop()
            .unwrap()?;
        Ok(())
    }

    fn fly(
        world: &mut LogicWorld,
        ship: SpatialId,
        input: PilotInput,
        ticks: u64,
    ) -> Result<(), String> {
        world.pilot_control(ship, input);
        world.advance_before(world.next_tick() + ticks).map(|_| ())
    }

    fn take_helm(world: &mut LogicWorld, ship: SpatialId) -> Result<(), String> {
        let before = world.snapshot(ship).unwrap();
        let key = before
            .parts
            .iter()
            .find(|p| p.kind().same_definition(&PartType::native(PartId::Helm)))
            .unwrap()
            .key();
        let player = world.player().unwrap();
        let ray = before.pose.point(DVec3::new(6.35, 0., 4.45)) - player.eye();
        assert!(
            helm(
                world,
                HelmCommand::Take {
                    ship,
                    key,
                    ray: -ray
                }
            )
            .is_err()
        );
        helm(world, HelmCommand::Take { ship, key, ray })
    }

    #[test]
    fn hover_outside_gravity_and_return_to_the_same_berth() -> Result<(), String> {
        let world = &mut LogicWorld::default();
        let deck = world.spawn(SITES[DOCK].model(DOCK), super::Pose::IDENTITY)?;
        world.enable_island(deck, super::IVec3::NEG_Z, DVec3::ZERO)?;
        super::moor(world, DVec3::ZERO)?;
        let before = world
            .snapshots()
            .into_iter()
            .find(|s| s.gangway().is_some())
            .unwrap();
        let ship = before.id;
        world.spawn_player(before.pose.point(DVec3::new(5.2, 0., 3.505)))?;
        world.advance_before(world.next_tick() + 40)?;
        let feet = world
            .snapshot(ship)
            .unwrap()
            .pose
            .local(world.player().unwrap().feet);
        take_helm(world, ship)?;
        let neutral = PilotInput::default();
        let climb = PilotInput { lift: 1, ..neutral };
        fly(world, ship, climb, 12)?;
        assert!(!world.snapshot(ship).unwrap().pilot.unwrap().powered);
        helm(world, HelmCommand::Gangway { ship, stow: true })?;
        fly(world, ship, neutral, 75)?;
        let angle = world.gangway(ship).unwrap().angle;
        assert!(angle > 0.1 && world.gangway(ship).unwrap().moving());
        fly(world, ship, neutral, 165)?;
        assert!(world.gangway(ship).unwrap().stowed());
        fly(world, ship, climb, 360)?;
        fly(world, ship, neutral, 160)?;
        let hover = world.snapshot(ship).unwrap();
        assert!(hover.pose.translation.z - before.pose.translation.z > 26.);
        assert!(!hover.pilot.unwrap().landed);
        assert!(hover.linear.length() < 0.05);
        assert!(
            hover
                .pose
                .local(world.player().unwrap().feet)
                .distance(feet)
                < 0.001
        );
        assert!(helm(world, HelmCommand::Leave { ship }).is_err());
        assert!(helm(world, HelmCommand::Gangway { ship, stow: false }).is_err());
        fly(world, ship, PilotInput { turn: 1, ..neutral }, 60)?;
        fly(world, ship, neutral, 90)?;
        assert!(
            world
                .snapshot(ship)
                .unwrap()
                .pose
                .rotation
                .angle_between(hover.pose.rotation)
                .abs()
                > 0.35
        );
        fly(
            world,
            ship,
            PilotInput {
                turn: -1,
                ..neutral
            },
            60,
        )?;
        fly(world, ship, neutral, 90)?;
        fly(
            world,
            ship,
            PilotInput {
                forward: 1,
                ..neutral
            },
            46,
        )?;
        fly(world, ship, neutral, 125)?;
        assert!(world.snapshot(ship).unwrap().pose.translation.x < hover.pose.translation.x - 2.);
        fly(
            world,
            ship,
            PilotInput {
                forward: -1,
                ..neutral
            },
            46,
        )?;
        fly(world, ship, neutral, 125)?;
        let descend = PilotInput {
            lift: -1,
            ..neutral
        };
        fly(world, ship, descend, 120)?;
        let returning = world.snapshot(ship).unwrap();
        assert!(
            returning.pose.translation.z < hover.pose.translation.z - 3.
                && returning.pilot.unwrap().powered
        );
        fly(world, ship, descend, 900)?;
        fly(world, ship, neutral, 45)?;
        let landed = world.snapshot(ship).unwrap();
        assert!(landed.pilot.unwrap().landed && !landed.pilot.unwrap().powered);
        assert!(landed.pose.translation.distance(before.pose.translation) < 0.5);
        helm(world, HelmCommand::Leave { ship })?;
        world.advance_before(world.next_tick() + 240)?;
        assert!(world.gangway(ship).unwrap().deployed());
        Ok(())
    }

    fn control(direction: DVec3) -> WorkshopControl {
        WorkshopControl {
            movement: Control {
                direction,
                ..Control::default()
            },
            ..WorkshopControl::default()
        }
    }

    fn board() -> Result<(LogicWorld, Gates, SpatialId), String> {
        let scene = load()?;
        let mut world = scene.world;
        let gates = scene.gates.unwrap();
        assert_eq!(
            world.player().unwrap().support.unwrap().body,
            gates[HOME].get()
        );
        teleport(&mut world, &gates, HOME, DOCK)?;
        let origin = SITES[DOCK].origin.as_dvec3();
        let dock = gates[DOCK].get();
        let approach = (DVec3::Y - DVec3::X).normalize();
        world.workshop_control(control(approach));
        world.advance_before(world.next_tick() + 257)?;
        let turn = world.player().unwrap();
        assert!(
            turn.feet.distance(origin + DVec3::X * 15.) < 0.1,
            "{turn:?}"
        );
        assert_eq!(turn.support.unwrap().body, dock);
        world.workshop_control(control(DVec3::NEG_X));
        for tick in 1..=311 {
            world.step([])?;
            let p = world.player().unwrap();
            assert!(!p.flying());
            let local = p.feet - origin;
            if tick == 180 {
                assert!(p.support.is_some_and(|s| s.body != dock), "{p:?}");
                assert!((local.z - 2.5).abs() < 0.01, "{local:?}");
            }
        }
        let p = world.player().unwrap();
        let local = p.feet - origin;
        assert!(
            (5.0..5.8).contains(&-local.x) && (local.z - 3.5).abs() < 0.01,
            "{local:?}"
        );
        let ship = world
            .snapshots()
            .into_iter()
            .find(|s| s.id.get() == p.support.unwrap().body)
            .unwrap();
        assert!(ship.gangway().unwrap().deployed());
        Ok((world, gates, ship.id))
    }

    #[test]
    fn travel_from_home_and_walk_aboard_to_pick_the_windows() -> Result<(), String> {
        let (mut world, gates, _) = board()?;
        let origin = SITES[DOCK].origin.as_dvec3();
        let dock = gates[DOCK].get();
        let p = world.player().unwrap();
        let states = world.snapshots();
        for direction in [
            DVec3::NEG_X,
            DVec3::new(0.35, 1., 0.),
            DVec3::new(0.35, -1., 0.),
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
        world.workshop_control(control(DVec3::X));
        world.advance_before(world.next_tick() + 303)?;
        let p = world.player().unwrap();
        assert_eq!(p.support.unwrap().body, dock);
        assert!(p.feet.x > origin.x + 12., "{p:?}");
        world.workshop_control(control((DVec3::X - DVec3::Y).normalize()));
        world.advance_before(world.next_tick() + 255)?;
        world.workshop_control(WorkshopControl::default());
        teleport(&mut world, &gates, DOCK, HOME)
    }

    #[test]
    fn manual_flight_to_free_deck_and_walk_off() -> Result<(), String> {
        use KeyCode::*;
        let (mut world, gates, ship) = board()?;
        let before = world.snapshot(ship).unwrap();
        let ramp = before.gangway().unwrap().head;
        take_helm(&mut world, ship)?;
        helm(&mut world, HelmCommand::Gangway { ship, stow: true })?;
        world.advance_before(world.next_tick() + 200)?;
        let legs: &[(u64, &[KeyCode])] = &[
            (160, &[Space]),
            (80, &[Space, KeyA]),
            (134, &[KeyA]),
            (66, &[]),
            (490, &[ShiftLeft, KeyW]),
            (292, &[ShiftLeft, KeyW, ControlLeft]),
        ];
        for &(ticks, keys) in legs {
            assert!(world.gangway(ship).unwrap().stowed());
            fly(&mut world, ship, controls(|k| keys.contains(&k)), ticks)?;
        }
        let cruise = world.snapshot(ship).unwrap();
        assert!(cruise.linear.truncate().length() > 18. && cruise.linear.z < -1.9);
        fly(&mut world, ship, controls(|k| k == ControlLeft), 790)?;
        let arrived = world.snapshot(ship).unwrap();
        let deck = SITES[FREE].origin.as_dvec3();
        assert!(arrived.pilot.is_some_and(|p| p.landed && !p.powered));
        assert!(
            arrived.pose.translation.distance(deck) < 2.,
            "{:?}",
            arrived.pose
        );
        assert_eq!(arrived.gangway().unwrap().head, ramp);
        assert_eq!(arrived.parts.len(), before.parts.len());
        assert!(
            before
                .parts
                .iter()
                .all(|p| arrived.parts.get(p.key()).is_some())
        );
        world.pilot_control(ship, PilotInput::default());
        helm(&mut world, HelmCommand::Gangway { ship, stow: false })?;
        // 梯脚触地会产生碰撞，但不应在每刻重复拆分四个物理子步。
        let mut sweeps = 0;
        for _ in 0..200 {
            world.step([])?;
            sweeps += world.small_step_stats().unwrap().sweeps;
        }
        assert!(sweeps < 200, "放梯期间追加了 {sweeps} 次碰撞扫描");
        world.advance_before(world.next_tick() + 60)?;
        let parked = world.snapshot(ship).unwrap();
        assert!(parked.gangway().unwrap().deployed());
        assert!(parked.sleeping && world.snapshot(ramp).unwrap().sleeping);
        assert!(parked.pilot.is_some_and(|p| p.landed && !p.powered));
        assert_eq!(world.small_step_stats().unwrap().sweeps, 0);
        helm(&mut world, HelmCommand::Leave { ship })?;
        world.advance_before(world.next_tick() + 240)?;
        assert!(world.gangway(ship).unwrap().deployed());
        world.workshop_control(control(arrived.pose.rotation * DVec3::NEG_X));
        world.advance_before(world.next_tick() + 318)?;
        let player = world.player().unwrap();
        assert!(!player.flying());
        assert_eq!(player.support.unwrap().body, gates[FREE].get());
        world.workshop_control(WorkshopControl::default());
        world.advance_before(world.next_tick() + 90)?;
        assert!(world.snapshot(ship).unwrap().sleeping && world.snapshot(ramp).unwrap().sleeping);
        Ok(())
    }
}
