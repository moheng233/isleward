use super::*;

fn scene() -> (LogicWorld, SpatialId) {
    let mut world = LogicWorld::default();
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.fill(
        IVec3::new(-32, -8, -1),
        IVec3::new(-1, 8, -1),
        Symbol::cube(7),
    )
    .unwrap();
    edit.publish();
    let id = world.spawn(model, Pose::IDENTITY).unwrap();
    world
        .enable_island(id, IVec3::new(-1, 0, -1), DVec3::Y)
        .unwrap();
    world.spawn_player(-DVec3::X).unwrap();
    world.workshop_control(WorkshopControl::default());
    world.step([]).unwrap();
    assert_eq!(world.player().unwrap().support.unwrap().body, id.get());
    (world, id)
}

#[test]
fn departure_trace() {
    let (mut world, id) = scene();
    let base = world.physics.workshop.as_ref().unwrap().footing.unwrap();
    let control = Control {
        direction: DVec3::X,
        ..Default::default()
    };
    for _ in 0..40 {
        let t = world.next_tick();
        let before = world.player().unwrap();
        let mut replay = before;
        let mut bodies = [world.physics.projection.body(id).unwrap().clone()];
        let mut broad = BroadPhase::default();
        let gravity = world.gravity(before.feet);
        let walk = replay
            .workshop_walk(&mut broad, &mut bodies, control, false, gravity)
            .unwrap();
        let mid = replay;
        world.workshop_control(WorkshopControl {
            movement: control,
            ..Default::default()
        });
        world.step([]).unwrap();
        let after = world.player().unwrap();
        bodies[0] = world.physics.projection.body(id).unwrap().clone();
        replay.finish_indexed(&mut broad, &mut bodies).unwrap();
        assert_eq!(replay, after);
        let local = bodies[0].pose.local(after.feet);
        let relative = after.velocity - bodies[0].linear;
        let delta = after.velocity.z - before.velocity.z - gravity.z * DT;
        let gap = local.x.max(0.).hypot(local.z + 0.3) - 0.3;
        let departed = after.departed_edge(walk, &broad, &bodies);
        let grace = world.physics.workshop.as_ref().unwrap().grace;
        assert_eq!(id, base.id);
        assert_eq!(
            world.snapshot(id).unwrap().structure_revision,
            base.revision
        );
        if local.x > -0.11 {
            eprintln!(
                "coyote WALK t={t} id={id:?} rev={} local={local:?} relative={relative:?} gap={gap} Jz={} before={before:?} mid={mid:?} after={after:?} walk={walk:?} departed={departed:?} grace={:?}",
                base.revision,
                delta * after.mass,
                grace.map(|(b, at)| (b.id, b.revision, at))
            );
        }
        if after.support.is_some() {
            continue;
        }
        world.workshop_control(WorkshopControl {
            movement: Control {
                jump: true,
                ..Default::default()
            },
            ..Default::default()
        });
        world.step([]).unwrap();
        let tap = world.player().unwrap();
        eprintln!("coyote TAP t={} player={tap:?}", t + 1);
        assert!(gap > 1e-5);
        assert_eq!(bodies[0].linear, DVec3::Y);
        assert!(tap.support.is_none());
        assert!((tap.velocity.y - 1.).abs() < 1e-9);
        return;
    }
    panic!("did not leave platform");
}

fn walk_out(world: &mut LogicWorld, id: SpatialId) -> u64 {
    let first = world.next_tick();
    for _ in 0..40 {
        world.workshop_control(WorkshopControl {
            movement: Control {
                direction: DVec3::X,
                ..Default::default()
            },
            ..Default::default()
        });
        let tick = world.step([]).unwrap().tick;
        if world.player().unwrap().support.is_none() {
            let (base, at) = world.physics.workshop.as_ref().unwrap().grace.unwrap();
            assert_eq!((base.id, base.revision, at), (id, 0, tick));
            return tick + 1 - first;
        }
    }
    panic!("no actual departure");
}

fn denied_tap(world: &mut LogicWorld) {
    let before = world.player().unwrap();
    world.workshop_control(WorkshopControl {
        movement: Control {
            jump: true,
            ..Default::default()
        },
        ..Default::default()
    });
    world.step([]).unwrap();
    let after = world.player().unwrap();
    assert!(after.support.is_none());
    assert!(
        after
            .velocity
            .abs_diff_eq(before.velocity - 9.81 * DT * DVec3::Z, 1e-9)
    );
}

#[test]
fn replacing_the_only_body_in_place_discards_grace_even_with_the_same_revision() {
    let (mut world, id) = scene();
    walk_out(&mut world, id);
    let old = world.snapshot(id).unwrap();
    let voxels = world.entities[&id].config.voxels.clone();
    assert_eq!(
        world.physics.projection.iter().next().unwrap().body.id,
        id.get()
    );
    assert!(world.despawn(id));
    let other = world.spawn(voxels, old.pose).unwrap();
    world
        .enable_island(other, IVec3::new(-1, 0, -1), DVec3::Y)
        .unwrap();
    assert_ne!(id, other);
    assert_eq!(
        old.structure_revision,
        world.snapshot(other).unwrap().structure_revision
    );
    assert_eq!(
        world.physics.projection.iter().next().unwrap().body.id,
        other.get()
    );
    denied_tap(&mut world);
}

#[test]
fn a_real_version_change_on_the_tap_tick_discards_grace() {
    let (mut reference, id) = scene();
    let steps = walk_out(&mut reference, id);
    let (mut world, id) = scene();
    let order = world
        .step([EditCommand {
            target: id,
            action: Action::Dismantle,
            cells: vec![IVec3::new(-32, 8, -1)],
            material: Symbol::cube(7),
        }])
        .unwrap();
    let due = order.tick + Action::Dismantle.duration();
    while world.next_tick() + steps < due {
        world.workshop_control(WorkshopControl::default());
        world.step([]).unwrap();
    }
    assert_eq!(walk_out(&mut world, id), steps);
    assert_eq!(world.next_tick(), due);
    denied_tap(&mut world);
    assert_eq!(world.snapshot(id).unwrap().structure_revision, 1);
}
