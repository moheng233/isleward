use super::*;
use crate::logic::debug::RAW_REQUESTS;
use crate::part::{PartId, PartType};
use isleward_physics::{
    geometry::boundary::{Raw, SourceKey},
    solver::articulation::Ship,
};
use voxel::{Orientation, Shape};

const FULL: Symbol = Symbol::cube(7);

#[derive(Debug, Default)]
pub(super) struct Visits {
    pub(super) scene: usize,
    pub(super) moved: usize,
    pub(super) fixed: usize,
    pub(super) overlaps: usize,
    pub(super) player: usize,
}

thread_local! {
    pub(super) static VISITS: std::cell::RefCell<Visits> = std::cell::RefCell::default();
}

fn island(cells: impl IntoIterator<Item = IVec3>) -> (LogicWorld, SpatialId) {
    let mut world = LogicWorld::default();
    let mut voxels = VoxelModel::empty();
    let mut edit = voxels.begin_edit();
    for cell in cells {
        edit.set(cell, FULL).unwrap();
    }
    edit.publish();
    let id = world.spawn(voxels, Pose::IDENTITY).unwrap();
    world.enable_island(id, IVec3::ZERO, DVec3::ZERO).unwrap();
    (world, id)
}

fn structure(target: SpatialId) -> StructureCommand {
    StructureCommand {
        target,
        action: Action::Place,
        voxels: vec![],
        remove: vec![],
        install: vec![],
    }
}

fn replace(id: SpatialId, cell: IVec3, before: Symbol, after: Symbol) -> StructureCommand {
    let mut order = structure(id);
    if after.is_air() {
        order.action = Action::Dismantle;
    }
    order.voxels.push(Change {
        cell,
        before,
        after,
    });
    order
}

fn submit(world: &mut LogicWorld, command: StructureCommand) -> u64 {
    let duration = command.action.duration();
    let report = world.step_commands([command.into()]).unwrap();
    assert!(
        report
            .accepted
            .into_iter()
            .next()
            .unwrap()
            .unwrap()
            .transaction
            .is_some()
    );
    report.tick + duration
}

fn rotor_order(id: SpatialId) -> StructureCommand {
    let mut order = structure(id);
    let rotor = Placement::new(
        PartType::native(PartId::Rotor),
        IVec3::Z,
        Orientation::default(),
    );
    order.install.push(rotor.supported_by(IVec3::ZERO));
    order
}

fn commit_before_motion(world: &mut LogicWorld, id: SpatialId, due: u64) -> Vec<TreeBody> {
    world.advance_before(due).unwrap();
    let mut outcomes = Vec::new();
    let count = world.settle_physical(vec![id], due, &mut outcomes);
    assert_eq!(count, 1, "{outcomes:?}");
    let mut bodies: Vec<_> = world
        .physics
        .projection
        .iter()
        .map(|entry| {
            let mut body = entry.body.clone();
            body.gravity = world.gravity(body.center());
            body
        })
        .collect();
    world.receive_shafts(&bodies).unwrap();
    world.prepare_shafts(&mut bodies).unwrap();
    bodies
}

fn jump_impulse(world: &mut LogicWorld, pair: &[TreeBody]) -> f64 {
    let mut bodies = pair.to_vec();
    let feet = bodies[1].pose.point(DVec3::new(2., 2., 1.) * CELL);
    let mut player = Character::new(feet);
    player.velocity.z = -0.1;
    player
        .finish_indexed(&mut world.physics.broad, &mut bodies)
        .unwrap();
    assert_eq!(player.support.unwrap().body, bodies[1].id);
    let before = (bodies[1].linear.z, player.velocity.z);
    let gravity = world.gravity(player.feet).z;
    world.control(Control {
        jump: true,
        ..Default::default()
    });
    world
        .move_player(&mut player, &mut bodies, |_, _, _, _, _, _| Ok(None))
        .unwrap();
    assert!(player.support.is_none() && player.feet.z > feet.z);
    let recoil = (before.0 - bodies[1].linear.z) * bodies[1].mass.kg;
    let impulse = (player.velocity.z - before.1 - gravity * DT) * player.mass;
    assert!((recoil - impulse).abs() < 1e-8, "{recoil} {impulse}");
    impulse
}

#[test]
fn first_character_query_uses_the_new_mount() {
    let (mut world, id) = island([IVec3::ZERO]);
    let due = submit(&mut world, rotor_order(id));
    let pair = commit_before_motion(&mut world, id, due);
    let mounted = jump_impulse(&mut world, &pair);
    world.physics.broad.set_mounts(&[] as &[Ship<LocalTree>]);
    let loose = jump_impulse(&mut world, &pair);
    let expected = 7. / (1. / 80. + pair[1].mass.kg.recip());
    assert!((loose - 7. * 80.).abs() < 1e-8, "{loose}");
    assert!(
        (mounted - expected).abs() < 1e-8,
        "{mounted} {expected} {loose}"
    );
}

fn mounted_island() -> (LogicWorld, RotorState) {
    let (mut world, base) = island([IVec3::ZERO, IVec3::NEG_X]);
    let due = submit(&mut world, rotor_order(base));
    world.advance_before(due).unwrap();
    assert_eq!(world.step([]).unwrap().committed, 1);
    let rotor = *world.physics.rotors.axes.values().next().unwrap();
    (world, rotor)
}

#[test]
fn changed_mount_rejects_stale_parent_and_empty_set_retires_the_pair() {
    for remove in [false, true] {
        let (mut world, rotor) = mounted_island();
        let id = rotor.base;
        let installed = world.snapshot(id).unwrap();
        let old: Vec<_> = installed.bodies.iter().map(|b| b.body.clone()).collect();
        let key = SourceKey::Part {
            part: rotor.key.as_u64(),
            piece: 0,
        };
        assert!(old[0].colliders.raw_for(key).is_some());
        let order = if remove {
            let mut order = structure(id);
            order.action = Action::Dismantle;
            order.remove.push(rotor.key);
            order
        } else {
            replace(
                id,
                IVec3::NEG_X,
                FULL,
                Symbol::from_geometry(Shape::RampUpXNeg.as_u8(), 7),
            )
        };
        let due = submit(&mut world, order);
        let pair = commit_before_motion(&mut world, id, due);
        assert!(!old[0].colliders.same(&pair[0].colliders));
        assert_eq!(installed.rotor(rotor.key), Some(rotor));
        assert_eq!(pair[0].colliders.raw_for(key).is_none(), remove);
        assert_eq!(world.physics.shafts.is_empty(), remove);
        if remove {
            assert_eq!(pair.len(), 1);
            assert!(world.snapshot(rotor.head).is_none());
        } else {
            assert!(old[1].colliders.same(&pair[1].colliders));
            let expected = 7. / (1. / 80. + pair[1].mass.kg.recip());
            assert!((jump_impulse(&mut world, &pair) - expected).abs() < 1e-8);
        }
        let replay = jump_impulse(&mut world, &old);
        assert!((replay - 7. * 80.).abs() < 1e-8, "{remove} {replay}");
    }
}

#[test]
fn mounted_jump_load_reaches_the_axis_once_in_the_same_tick() {
    let (mut world, rotor) = mounted_island();
    let disk = world.snapshot(rotor.head).unwrap();
    let mass = disk.free_mass.unwrap();
    let weight = mass * 9.81 * DT;
    let feet = disk.pose.point(DVec3::new(2., 2., 1.) * CELL);
    world.spawn_player(feet).unwrap();
    world.step([]).unwrap();
    let player = world.player().unwrap();
    assert_eq!(player.support.unwrap().body, rotor.head.local);
    let before = world.snapshot(rotor.head).unwrap();
    world.control(Control {
        jump: true,
        ..Default::default()
    });
    world.step([]).unwrap();
    let jumping = world.player().unwrap();
    assert!(jumping.support.is_none() && jumping.feet.z > feet.z);
    let impulse = (jumping.velocity.z - player.velocity.z + 9.81 * DT) * player.mass;
    let after = world.snapshot(rotor.head).unwrap();
    let net = mass * (after.linear.z - before.linear.z);
    let axis = after.rotor_head().unwrap().load_n * DT;
    assert!(impulse > 0. && net.abs() < 1e-8, "{impulse} {net}");
    assert!(
        (axis - impulse - weight - net).abs() < 1e-8,
        "{axis} {impulse} {weight} {net}"
    );
    eprintln!(
        "mounted_jump initial_z={} final_z={} disk_dp={net} impulse={impulse} axis={axis} weight={weight}",
        player.velocity.z, jumping.velocity.z
    );
    world.step([]).unwrap();
    let next = world.snapshot(rotor.head).unwrap().rotor_head().unwrap();
    assert!((next.load_n * DT - weight).abs() < 1e-8);
    assert!((world.player().unwrap().velocity.z - jumping.velocity.z + 9.81 * DT).abs() < 1e-8);
}

fn tree(s: &SpatialSnapshot) -> &LocalTree {
    &s.bodies.body(s.id).unwrap().colliders
}

fn source(id: SpatialId, cell: IVec3) -> SourceKey {
    SourceKey::Cell {
        grid: GridKey(id.local),
        cell,
        piece: 0,
    }
}

#[test]
fn structure_replaces_shape_at_deadline_and_keeps_old_snapshots() {
    let cell = IVec3::NEG_X;
    let ramp = Symbol::from_geometry(Shape::RampUpXNeg.as_u8(), 7);
    let (mut world, id) = island([cell, IVec3::ZERO]);
    let first = world.snapshot(id).unwrap();
    let original = first.debug_body().unwrap();
    let key = source(id, cell);
    let bounds = Aabb {
        min: cell.as_dvec3() * CELL,
        max: (cell + IVec3::ONE).as_dvec3() * CELL,
    };
    let mut previous = world.snapshot(id).unwrap();
    for (a, b) in [(FULL, ramp), (ramp, Symbol::AIR), (Symbol::AIR, FULL)] {
        RAW_REQUESTS.set(0);
        let at = submit(&mut world, replace(id, cell, a, b));
        let prepared = world.snapshot(id).unwrap();
        let candidate = prepared.candidate.as_ref().unwrap();
        assert_eq!(candidate.symbol_at(cell), b);
        assert_eq!(prepared.voxels.symbol_at(cell), a);
        assert!(tree(&prepared).same(tree(&previous)));
        world.advance_before(at).unwrap();
        assert!(tree(&world.snapshot(id).unwrap()).same(tree(&previous)));
        let report = world.step([]).unwrap();
        assert_eq!((report.tick, report.committed), (at, 1));
        let current = world.snapshot(id).unwrap();
        assert!(Arc::ptr_eq(candidate, &current.voxels));
        assert_eq!(current.voxels.symbol_at(cell), b);
        assert_eq!(previous.voxels.symbol_at(cell), a);
        let before = tree(&previous).snapshot().unwrap();
        let after = tree(&current).snapshot().unwrap();
        let change = after.change.unwrap();
        assert_eq!(change.base, before.revision);
        assert_eq!(change.next, after.revision);
        assert_eq!(after.motion, before.motion);
        assert_eq!(
            change.old,
            if a.is_air() {
                &[][..]
            } else {
                std::slice::from_ref(&bounds)
            }
        );
        assert_eq!(
            change.new,
            if b.is_air() {
                &[][..]
            } else {
                std::slice::from_ref(&bounds)
            }
        );
        assert_eq!(tree(&previous).raw_for(key).is_some(), !a.is_air());
        assert_eq!(tree(&current).raw_for(key).is_some(), !b.is_air());
        let fraction = if b == ramp {
            0.75
        } else if b.is_air() {
            0.5
        } else {
            1.
        };
        let state = current.debug_body_state().unwrap();
        assert!((state.mass() - fraction * original.mass).abs() < 1e-10);
        assert!(state.solved().next().is_some());
        assert_eq!(RAW_REQUESTS.get(), 0);
        let raw = current.debug_body().unwrap();
        assert_eq!(RAW_REQUESTS.get(), 1);
        assert_eq!(raw.raw.len(), tree(&current).len());
        if let Some(i) = tree(&current).raw_for(key) {
            assert_eq!(raw.raw[i.0], cell_colliders(cell, b)[0]);
        }
        assert!(std::ptr::eq(original.raw, first.debug_body().unwrap().raw));
        assert_eq!(
            original.raw[tree(&first).raw_for(key).unwrap().0],
            cell_colliders(cell, FULL)[0]
        );
        previous = current;
    }
}

#[test]
fn support_removed_from_the_same_island_expires_before_jump() {
    let (mut world, id) = island([IVec3::ZERO, IVec3::Z]);
    let top = DVec3::new(0.5, 0.5, 2.) * CELL;
    world.spawn_player(top).unwrap();
    let at = submit(&mut world, replace(id, IVec3::Z, FULL, Symbol::AIR));
    world.advance_before(at).unwrap();
    let supported = world.player().unwrap();
    assert_eq!(supported.support.unwrap().body, id.local);
    world.control(Control {
        jump: true,
        ..Default::default()
    });
    assert_eq!(world.step([]).unwrap().committed, 1);
    let falling = world.player().unwrap();
    assert!(falling.support.is_none());
    assert!((falling.velocity.z - supported.velocity.z + 9.81 * DT).abs() < 1e-8);
    assert!(falling.feet.z < supported.feet.z);
}

#[test]
fn removing_the_last_bridge_assigns_child_sources_once() {
    let (mut world, id) = island((-34..=0).map(|x| IVec3::X * x));
    let old = world.snapshot(id).unwrap();
    let cut = IVec3::X * -31;
    let moved = IVec3::X * -32;
    let at = submit(&mut world, replace(id, cut, FULL, Symbol::AIR));
    let pair = commit_before_motion(&mut world, id, at);
    assert_eq!(pair.len(), 2);
    let parent = &pair[0];
    let child = &pair[1];
    let root = parent.colliders.snapshot().unwrap();
    let fragment = child.colliders.snapshot().unwrap();
    assert_eq!(root.motion, tree(&old).snapshot().unwrap().motion);
    assert_ne!(fragment.motion, root.motion);
    assert!(fragment.change.is_none());
    assert!(parent.prescribed && !child.prescribed);
    assert_eq!(child.pose, old.pose);
    assert_eq!(
        child.linear,
        old.bodies.body(id).unwrap().velocity_at(child.center())
    );
    assert_eq!(child.angular, old.angular);
    assert!(tree(&old).raw_for(source(id, moved)).is_some());
    assert!(tree(&old).raw_for(source(id, cut)).is_some());
    assert!(parent.colliders.raw_for(source(id, moved)).is_none());
    assert!(child.colliders.raw_for(source(id, moved)).is_none());
    let key = SourceKey::Cell {
        grid: GridKey(child.id),
        cell: moved,
        piece: 0,
    };
    assert!(child.colliders.raw_for(key).is_some());
    let unit = old.debug_body_state().unwrap().mass() / 35.;
    assert!((parent.mass.kg - 31. * unit).abs() < 1e-10);
    assert!((child.mass.kg - 3. * unit).abs() < 1e-10);
}

#[test]
fn nearby_matches_the_raw_distance_on_each_snapshot_without_exporting() {
    let pose = Pose {
        translation: DVec3::new(-24., 18., 7.),
        rotation: DQuat::from_rotation_z(0.79) * DQuat::from_rotation_y(-0.37),
    };
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    edit.fill(IVec3::NEG_X * 34, IVec3::ZERO, FULL).unwrap();
    edit.publish();
    let mut world = LogicWorld::default();
    let id = world.spawn(model, pose).unwrap();
    world.enable_island(id, IVec3::ZERO, DVec3::ZERO).unwrap();
    RAW_REQUESTS.set(0);
    let old = world.snapshot(id).unwrap();
    let at = submit(
        &mut world,
        replace(id, IVec3::NEG_X * 34, FULL, Symbol::AIR),
    );
    world.advance_before(at).unwrap();
    assert_eq!(world.step([]).unwrap().committed, 1);
    let current = world.snapshot(id).unwrap();
    let edge = DVec3::new(-34. * CELL - 16., 0., 0.);
    for (s, touches) in [(&old, true), (&current, false)] {
        let state = s.debug_body_state().unwrap();
        assert_eq!(state.near_raw_bounds(edge, 16.), touches);
        assert!(!state.near_raw_bounds(edge.with_x(edge.x.next_down()), 16.));
        for pt in [
            edge,
            edge + 0.0625 * DVec3::X,
            edge + DVec3::X,
            DVec3::new(-16., 12., 10.),
            DVec3::ZERO,
        ] {
            let camera = pose.point(pt);
            let local = s.pose.local(camera);
            let raw = tree(s);
            let expected = (0..raw.len()).any(|i| {
                let c = raw.raw(Raw(i));
                local.distance_squared(local.clamp(c.min, c.max)) <= 16. * 16.
            });
            assert_eq!(state.near_raw_bounds(local, 16.), expected);
        }
        assert!(state.prescribed());
        assert!(state.center().is_finite());
        assert_eq!(state.gravity(), DVec3::ZERO);
        assert_eq!(state.solved().count(), 1);
    }
    assert_eq!(RAW_REQUESTS.get(), 0);
    let before = old.debug_body().unwrap();
    let after = current.debug_body().unwrap();
    assert_eq!(RAW_REQUESTS.get(), 2);
    assert_ne!(before.raw, after.raw);
    assert!(std::ptr::eq(before.raw, old.debug_body().unwrap().raw));
}

fn exhaustive(
    scene: &Projection,
    moved: &LocalTree,
    pose: Pose,
    actor: Option<&Character>,
    excluded: &[SpatialId],
) -> bool {
    (0..moved.len()).any(|i| {
        let c = moved.raw(Raw(i));
        actor.is_some_and(|player| player.overlaps(pose, c))
            || scene.bodies.iter().any(|(id, entry)| {
                let b = &entry.body;
                !excluded.contains(id)
                    && (0..b.colliders.len())
                        .any(|j| solver::overlaps(pose, c, b.pose, b.colliders.raw(Raw(j))))
            })
    })
}

#[test]
fn preview_matches_exhaustive_volume_with_rotation_exclusions_and_touching() {
    let (mut world, id) = island([IVec3::ZERO, IVec3::NEG_X]);
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    let ramp = Symbol::from_geometry(Shape::RampUpXNeg.as_u8(), 7);
    for x in -128..=128 {
        edit.set(IVec3::X * x, ramp).unwrap();
        edit.set(IVec3::X * x - IVec3::Z, FULL).unwrap();
    }
    edit.publish();
    let source = world
        .spawn_rigid(
            model,
            Pose {
                translation: DVec3::Y * 3.,
                ..Pose::IDENTITY
            },
            DVec3::ZERO,
        )
        .unwrap();
    let deck = world.snapshot(id).unwrap();
    let scene = &deck.bodies;
    let moved = &scene.body(source).unwrap().colliders;
    let actor = Character::new(DVec3::new(0.0625, 0.0625, CELL));
    RAW_REQUESTS.set(0);
    VISITS.take();
    for shapes in [moved, rotor::disk_colliders()] {
        for rotation in [
            DQuat::IDENTITY,
            DQuat::from_rotation_z(0.7) * DQuat::from_rotation_x(0.1),
        ] {
            for height in [
                -0.25,
                -CELL,
                0.,
                CELL - 1e-4,
                CELL,
                CELL + 1e-4,
                2. * CELL,
                4.,
            ] {
                let pose = Pose {
                    translation: DVec3::Z * height,
                    rotation,
                };
                for player in [None, Some(&actor)] {
                    for omitted in [&[][..], &[id][..], &[id, source][..]] {
                        let expected = exhaustive(scene, shapes, pose, player, omitted);
                        assert_eq!(
                            scene.blocked(shapes, pose, player, omitted),
                            expected,
                            "pose={pose:?} player={} omitted={omitted:?}",
                            player.is_some()
                        );
                    }
                }
                if shapes.same(moved) {
                    assert_eq!(
                        deck.weld_obstructed(source, pose),
                        exhaustive(scene, moved, pose, None, &[id, source])
                    );
                    assert_eq!(
                        scene.copy_blocked(source, pose, &actor),
                        exhaustive(scene, moved, pose, Some(&actor), &[])
                    );
                }
            }
        }
    }
    let matrix = VISITS.take();
    assert!(matrix.player > 0 && matrix.overlaps > 0);
    let pose = Pose {
        translation: DVec3::Z * (2. * CELL),
        ..Pose::IDENTITY
    };
    assert!(!scene.blocked(moved, pose, None, &[]));
    let partial = VISITS.take();
    assert!(partial.moved > 0 && partial.moved < moved.len());
    assert_eq!(RAW_REQUESTS.get(), 0);
    eprintln!(
        "preview raw={} matrix={matrix:?} touching={partial:?}",
        moved.len()
    );
}
