use super::*;
use crate::{
    logic::pick::HitTarget,
    part::{CellBox, MeterBox, PartChange, PartDefinition, PartType},
};
use std::sync::LazyLock;
use voxel::Orientation;

const STONE: Symbol = Symbol::cube(31);

fn frame() -> PartDefinition {
    let size = IVec3::new(3, 1, 3);
    let low = CellBox {
        min: IVec3::ZERO,
        max: IVec3::new(1, 1, 3),
    };
    let high = CellBox {
        min: IVec3::Z * 2,
        max: size,
    };
    let foot = MeterBox {
        min: DVec3::ZERO,
        max: DVec3::splat(0.125),
    };
    let collision = MeterBox {
        min: DVec3::new(-5., 0., 0.),
        max: DVec3::new(-4., 0.125, 0.125),
    };
    let pickup = MeterBox {
        min: DVec3::new(5., 0., 0.),
        max: DVec3::new(5.5, 0.125, 0.125),
    };
    PartDefinition::new(
        size,
        IVec3::X,
        vec![low, high],
        vec![foot, collision],
        Some(vec![foot, pickup]),
    )
    .unwrap()
}

fn setup() -> (LogicWorld, SpatialId, PartType) {
    static DEFS: LazyLock<PartDefinitions> =
        LazyLock::new(|| PartDefinitions::fixture([("test:part/frame", frame())]).unwrap());
    let mut world = LogicWorld::with_definitions(&DEFS);
    let id = world.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap();
    let kind = DEFS.get("test:part/frame").unwrap();
    (world, id, kind)
}

fn install(id: SpatialId, kind: &PartType, origin: IVec3) -> StructureCommand {
    StructureCommand {
        target: id,
        action: Action::Place,
        voxels: vec![],
        remove: vec![],
        install: vec![Placement::new(
            *kind,
            origin + IVec3::X,
            Orientation::default(),
        )],
    }
}

fn remove(id: SpatialId, key: PartKey) -> StructureCommand {
    StructureCommand {
        target: id,
        action: Action::Dismantle,
        voxels: vec![],
        remove: vec![key],
        install: vec![],
    }
}

fn write(cell: IVec3) -> Change {
    Change {
        cell,
        before: Symbol::AIR,
        after: STONE,
    }
}

fn clear(cell: IVec3) -> Change {
    Change {
        cell,
        before: STONE,
        after: Symbol::AIR,
    }
}

fn submit(world: &mut LogicWorld, cmd: StructureCommand) -> TransactionId {
    world.step_commands([cmd.into()]).unwrap().accepted[0]
        .as_ref()
        .unwrap()
        .transaction
        .unwrap()
}

fn settle(world: &mut LogicWorld, cmd: StructureCommand) -> SpatialSnapshot {
    let due = world.next_tick() + cmd.action.duration();
    let target = cmd.target;
    let tx = submit(world, cmd);
    world.advance_before(due).unwrap();
    let report = world.step([]).unwrap();
    let state = world.snapshot(target).unwrap();
    assert_eq!(
        report.outcomes,
        [Outcome::Committed(tx, state.structure_revision)]
    );
    state
}

#[test]
fn part_animation_borrows_accepted_changes_and_shares_the_voxel_clock() {
    let (mut w, id, kind) = setup();
    w.advance_before(7).unwrap();
    let installed = settle(&mut w, install(id, &kind, IVec3::ZERO));
    let key = installed.parts.occupant(IVec3::ZERO).unwrap();
    let mut replace = install(id, &kind, IVec3::X * 4);
    replace.remove.push(key);
    replace.voxels.push(write(IVec3::NEG_X));
    let tx = submit(&mut w, replace);
    let state = w.snapshot(id).unwrap();
    let order = state.transaction(tx).unwrap();
    assert!(order.part_animation(order.start() - 1).is_none());
    for tick in order.start()..order.due() {
        let part = order.part_animation(tick).unwrap();
        let voxel = order.animation(tick).unwrap();
        assert!(std::ptr::eq(part.changes, order.part_changes()));
        assert!(
            matches!(part.changes, [PartChange::Remove(p), PartChange::Install(_)] if p.key() == key)
        );
        assert_eq!(part.progress, voxel.progress);
        assert_eq!(part.progress, (tick - order.start()) as f32 / 30.);
    }
    assert!(order.part_animation(order.due()).is_none());
}

#[test]
fn pure_install_is_not_a_voxel_edit_and_only_exact_predecessors_receive_diffs() {
    let (mut w, id, kind) = setup();
    let pos = IVec3::new(-33, -1, 31);
    let old = w.snapshot(id).unwrap();
    let tx = submit(&mut w, install(id, &kind, pos));
    w.advance_before(30).unwrap();
    let waiting = w.snapshot(id).unwrap();
    assert!(waiting.reserved(pos) && !waiting.reserved(pos + IVec3::X));
    assert!(waiting.candidate.is_none() && waiting.parts.is_empty());
    assert!(
        waiting
            .pick_local(pos.as_dvec3() / 8., DVec3::Y, 2.)
            .is_none()
    );
    let order = waiting.transaction(tx).unwrap();
    assert!(order.changes().is_empty());
    assert_eq!((order.start(), order.due()), (0, 30));
    assert!(order.animation(15).is_none());
    assert_eq!(order.part_animation(15).unwrap().progress, 0.5);
    let [PartChange::Install(preview)] = order.part_changes() else {
        panic!()
    };
    assert_eq!(waiting.installing_at(pos).unwrap().key(), preview.key());
    assert!(waiting.installing_at(pos + IVec3::X).is_none());
    w.step([]).unwrap();
    let state = w.snapshot(id).unwrap();
    assert!(state.installing_at(pos).is_none());
    assert_eq!((state.structure_revision, state.parts.version()), (1, 1));
    assert!(Arc::ptr_eq(&old.voxels, &state.voxels) && state.candidate.is_none());
    assert!(old.parts.is_empty() && waiting.reserved(pos) && !state.reserved(pos));
    assert!(state.parts.changes_since(&Arc::default()).is_none());
    let [PartChange::Install(part)] = state.parts.changes_since(&old.parts).unwrap() else {
        panic!()
    };
    assert_eq!(preview.key(), part.key());
    assert_eq!(part.attachment().origin(), pos);
    assert_eq!(state.parts.occupant(pos), Some(part.key()));
    assert_eq!(
        state.parts.occupant(pos + IVec3::new(2, 0, 2)),
        Some(part.key())
    );
    assert_eq!(state.parts.occupant(pos + IVec3::X), None);
    assert_eq!(state.parts.in_block(IVec3::new(-2, -1, 1)).count(), 1);
    let next = settle(&mut w, remove(id, part.key()));
    assert!(next.parts.is_empty() && Arc::ptr_eq(&state.voxels, &next.voxels));
    assert!(next.parts.changes_since(&old.parts).is_none());
    assert!(
        matches!(next.parts.changes_since(&state.parts).unwrap(), [PartChange::Remove(p)] if p.key() == part.key())
    );
    assert_eq!(state.parts.occupant(pos), Some(part.key()));
    assert_eq!(next.parts.in_block(IVec3::new(-2, -1, 1)).count(), 0);
}

#[test]
fn independent_proxies_and_voxels_compete_in_parent_space_without_runtime_entities() {
    let (mut w, id, kind) = setup();
    let pose = Pose {
        translation: DVec3::new(1e6, -5., 50.),
        rotation: DQuat::from_rotation_z(0.63),
    };
    w.entities.get_mut(&id).unwrap().simulation.pose = pose;
    let mut cmd = install(id, &kind, IVec3::ZERO);
    cmd.voxels = vec![
        write(IVec3::X),
        write(IVec3::Y * 2),
        write(IVec3::new(40, -1, 0)),
    ];
    let s = settle(&mut w, cmd);
    let key = s.parts.occupant(IVec3::ZERO).unwrap();
    let ray = |x, z| s.pick_local(DVec3::new(x, -1., z), DVec3::Y, 2.);
    assert_eq!(ray(0.0625, 0.0625).unwrap().target, HitTarget::Part(key));
    assert_eq!(
        ray(0.1875, 0.0625).unwrap().target,
        HitTarget::Voxel {
            cell: IVec3::X,
            normal: IVec3::NEG_Y
        }
    );
    assert!(ray(0.0625, 0.1875).is_none());
    assert_eq!(s.parts.occupant(IVec3::Z), Some(key));
    assert_eq!(
        ray(5.0625, 0.0625).unwrap().target,
        HitTarget::Voxel {
            cell: IVec3::new(40, -1, 0),
            normal: IVec3::NEG_Y
        }
    );
    assert_eq!(ray(5.25, 0.0625).unwrap().target, HitTarget::Part(key));
    assert!(ray(-4.5, 0.0625).is_none());
    let world_hit = s
        .pick(
            pose.translation + pose.rotation * DVec3::new(5.25, -1., 0.0625),
            pose.rotation * DVec3::Y,
            2.,
        )
        .unwrap();
    assert_eq!(world_hit.target, HitTarget::Part(key));
    assert!((world_hit.distance - 1.).abs() < 1e-9);
    let box_at = |x| MeterBox {
        min: DVec3::new(x, 0., 0.),
        max: DVec3::new(x + 0.125, 0.125, 0.125),
    };
    assert_eq!(s.parts.collisions(box_at(-4.5)), [key]);
    assert!(s.parts.collisions(box_at(-4.)).is_empty());
    assert!(s.parts.collisions(box_at(5.25)).is_empty());
    assert_eq!(
        s.parts.collisions(MeterBox {
            min: DVec3::splat(-10.),
            max: DVec3::splat(10.)
        }),
        [key]
    );
}

#[test]
fn pickup_only_part_outside_its_anchor_survives_snapshot_and_geometry_changes() {
    use crate::logic::pick::pick_scene;
    static DEFS: LazyLock<PartDefinitions> = LazyLock::new(|| {
        let footprint = CellBox {
            min: IVec3::ZERO,
            max: IVec3::ONE,
        };
        let pickup = MeterBox {
            min: DVec3::new(-9., 0., 0.),
            max: DVec3::new(-8., 0.125, 0.125),
        };
        let kind = PartDefinition::new(
            IVec3::new(2, 1, 1),
            IVec3::X,
            vec![footprint],
            vec![],
            Some(vec![pickup]),
        )
        .unwrap();
        PartDefinitions::fixture([("test:part/pickup", kind)]).unwrap()
    });
    let mut world = LogicWorld::with_definitions(&DEFS);
    let pose = Pose {
        translation: DVec3::new(1e6, -1e6, 3.),
        rotation: DQuat::from_rotation_z(0.6),
    };
    let id = world.spawn(VoxelModel::empty(), pose).unwrap();
    let kind = DEFS.get("test:part/pickup").unwrap();
    let active = settle(&mut world, install(id, &kind, IVec3::ZERO));
    let key = active.parts.occupant(IVec3::ZERO).unwrap();
    let eye = pose.point(DVec3::new(-8.5, -1., 0.0625));
    let dir = pose.rotation * DVec3::Y;
    assert_eq!(
        world.pick(eye, dir, 2.).unwrap().1.target,
        HitTarget::Part(key)
    );
    assert!(world.pick_except(eye, dir, 2., Some(id)).is_none());
    assert!(world.pick(eye, dir, 0.99).is_none());
    let mut removed = settle(&mut world, remove(id, key));
    assert!(world.pick(eye, dir, 2.).is_none());
    assert!(pick_scene(std::slice::from_ref(&removed), eye, dir, 2.).is_none());
    assert_eq!(
        pick_scene(std::slice::from_ref(&active), eye, dir, 2.)
            .unwrap()
            .1
            .target,
        HitTarget::Part(key)
    );
    removed.parts = active.parts.clone();
    assert_eq!(
        pick_scene(&[removed], eye, dir, 2.).unwrap().1.target,
        HitTarget::Part(key)
    );
}

#[test]
fn mixed_edits_validate_the_final_layout_and_switch_both_models_once() {
    let (mut w, id, kind) = setup();
    let pos = IVec3::new(-1, 33, 31);
    w.step([edit(id, Action::Place, vec![pos])]).unwrap();
    w.advance_before(31).unwrap();
    let before = w.snapshot(id).unwrap();
    let mut swap = install(id, &kind, pos);
    swap.voxels = vec![clear(pos), write(pos + IVec3::X)];
    let tx = submit(&mut w, swap);
    let wait = w.snapshot(id).unwrap();
    let prepared = wait.candidate.as_ref().unwrap();
    assert!(prepared.symbol_at(pos).is_air());
    assert!(Arc::ptr_eq(&before.voxels, &wait.voxels) && Arc::ptr_eq(&before.parts, &wait.parts));
    w.advance_before(61).unwrap();
    assert_eq!(w.step([]).unwrap().outcomes, [Outcome::Committed(tx, 2)]);
    let installed = w.snapshot(id).unwrap();
    assert!(Arc::ptr_eq(prepared, &installed.voxels));
    assert_eq!(
        (
            installed.structure_revision,
            installed.voxels.version(),
            installed.parts.version()
        ),
        (2, 2, 1)
    );
    let key = installed.parts.occupant(pos).unwrap();
    let mut replace = install(id, &kind, pos);
    replace.remove.push(key);
    let new = settle(&mut w, replace);
    let replacement = new.parts.occupant(pos).unwrap();
    assert_ne!(replacement, key);
    assert!(Arc::ptr_eq(&installed.voxels, &new.voxels));
    assert!(w.step_commands([remove(id, key).into()]).unwrap().accepted[0].is_err());
    let mut reverse = remove(id, replacement);
    reverse.action = Action::Place;
    reverse.voxels.push(write(pos));
    let final_state = settle(&mut w, reverse);
    assert_eq!(final_state.voxels.symbol_at(pos), STONE);
    assert!(final_state.parts.is_empty());
    assert_eq!(
        (
            final_state.structure_revision,
            final_state.voxels.version(),
            final_state.parts.version()
        ),
        (4, 3, 3)
    );
    assert!(w.step_commands([Command::Cancel(tx)]).unwrap().accepted[0].is_err());
}

#[test]
fn failed_mixed_edits_never_write_models_history_or_reservations() {
    let (mut w, id, kind) = setup();
    let block = IVec3::new(2, 0, 2);
    w.step([edit(id, Action::Place, vec![block])]).unwrap();
    w.advance_before(31).unwrap();
    let old = w.snapshot(id).unwrap();
    let mut overlap = install(id, &kind, IVec3::ZERO);
    overlap.voxels.push(write(IVec3::Y));
    let mut invalid = install(id, &kind, IVec3::NEG_Y);
    invalid.voxels = vec![
        write(IVec3::Y),
        Change {
            after: Symbol(0xffff),
            ..write(IVec3::NEG_X)
        },
    ];
    let mut duplicate = install(id, &kind, IVec3::NEG_Y);
    duplicate.install.push(duplicate.install[0].clone());
    let mut self_conflict = install(id, &kind, IVec3::NEG_Y);
    self_conflict.voxels.push(write(IVec3::NEG_Y));
    for cmd in [overlap, invalid, duplicate, self_conflict] {
        assert!(w.step_commands([cmd.into()]).unwrap().accepted[0].is_err());
        let state = w.snapshot(id).unwrap();
        assert_eq!(state.structure_revision, old.structure_revision);
        assert!(Arc::ptr_eq(&old.voxels, &state.voxels) && Arc::ptr_eq(&old.parts, &state.parts));
        assert!(state.candidate.is_none() && state.active().len() == 0);
        assert!(!state.reserved(IVec3::Y) && !state.reserved(IVec3::NEG_Y));
    }
    let voxels = &w.entities[&id].config.voxels;
    assert_eq!(voxels.version(), 1);
    assert_eq!(
        voxels.dirty_blocks_between(0, &old.voxels).unwrap().count(),
        1
    );
}

#[test]
fn same_tick_reservations_are_bidirectional_and_only_brushes_clip() {
    let (mut w, id, kind) = setup();
    let p = IVec3::new(-32, -1, 31);
    let a = install(id, &kind, p);
    let b = install(id, &kind, p + IVec3::Y);
    let first = w
        .step_commands([
            a.clone().into(),
            a.into(),
            edit(id, Action::Place, vec![p, p + IVec3::X, p + IVec3::Y]).into(),
            b.into(),
            install(id, &kind, p - IVec3::Y).into(),
        ])
        .unwrap();
    assert!(first.accepted[1].is_err() && first.accepted[3].is_err());
    assert_eq!(first.accepted[2].as_ref().unwrap().count, 2);
    let tx = |i: usize| first.accepted[i].as_ref().unwrap().transaction.unwrap();
    w.advance_before(30).unwrap();
    let events = w.step([]).unwrap().outcomes;
    assert_eq!(
        events,
        [
            Outcome::Committed(tx(0), 1),
            Outcome::Committed(tx(2), 2),
            Outcome::Committed(tx(4), 3)
        ]
    );
    let state = w.snapshot(id).unwrap();
    assert_eq!((state.parts.len(), state.voxels.occupied_voxels()), (2, 2));
    assert!(state.voxels.symbol_at(p).is_air() && !state.reserved(p));
    assert_eq!(
        w.step([edit(id, Action::Place, vec![p, p + IVec3::Z * 3])])
            .unwrap()
            .accepted,
        [Ok(1)]
    );
    w.advance_before(62).unwrap();
    assert!(Arc::ptr_eq(&state.parts, &w.snapshot(id).unwrap().parts));
}

#[test]
fn cancelled_mixed_preparation_cannot_authorize_an_equal_revision_replacement() {
    let (mut w, id, kind) = setup();
    let mut cmd = install(id, &kind, IVec3::ZERO);
    cmd.voxels.push(write(IVec3::X));
    let old_id = submit(&mut w, cmd.clone());
    let old = w.snapshot(id).unwrap();
    let old_key = match &old.transaction(old_id).unwrap().part_changes()[0] {
        PartChange::Install(p) => p.key(),
        _ => panic!(),
    };
    let report = w
        .step_commands([Command::Cancel(old_id), cmd.into(), Command::Cancel(old_id)])
        .unwrap();
    assert_eq!(report.outcomes, [Outcome::Cancelled(old_id)]);
    assert!(report.accepted[2].is_err());
    let fresh = w.snapshot(id).unwrap();
    let (a, b) = (old.candidate.unwrap(), fresh.candidate.unwrap());
    assert_eq!(a.version(), b.version());
    assert!(!Arc::ptr_eq(&a, &b));
    w.advance_before(31).unwrap();
    assert_eq!(w.snapshot(id).unwrap().structure_revision, 0);
    w.step([]).unwrap();
    let state = w.snapshot(id).unwrap();
    assert!(Arc::ptr_eq(&state.voxels, &b) && !Arc::ptr_eq(&state.voxels, &a));
    assert_ne!(state.parts.occupant(IVec3::ZERO).unwrap(), old_key);
}

#[test]
fn failed_damage_preserves_dismantle_then_valid_damage_withdraws_it_once() {
    let (mut w, id, kind) = setup();
    let mut place = install(id, &kind, IVec3::ZERO);
    place.voxels.push(write(IVec3::X));
    let state = settle(&mut w, place);
    let key = state.parts.occupant(IVec3::ZERO).unwrap();
    let mut dismantle = remove(id, key);
    dismantle.voxels.push(clear(IVec3::X));
    let pending = submit(&mut w, dismantle);
    let mut damage = remove(id, key);
    damage.action = Action::Destroy;
    let mut bad = damage.clone();
    bad.voxels.push(clear(IVec3::Y));
    assert!(w.step_commands([bad.into()]).unwrap().accepted[0].is_err());
    assert!(w.snapshot(id).unwrap().transaction(pending).is_some());
    let due = w.next_tick() + 60;
    let report = w
        .step_commands([damage.clone().into(), damage.into()])
        .unwrap();
    let hit = report.accepted[0].as_ref().unwrap().transaction.unwrap();
    assert_eq!(report.outcomes, [Outcome::Cancelled(pending)]);
    assert!(report.accepted[1].is_err());
    assert!(!w.snapshot(id).unwrap().reserved(IVec3::X));
    assert!(w.step_commands([Command::Cancel(hit)]).unwrap().accepted[0].is_err());
    let fast = submit(&mut w, install(id, &kind, IVec3::Y));
    w.advance_before(due).unwrap();
    let prior = w.snapshot(id).unwrap();
    assert!(prior.transaction(fast).is_none() && prior.parts.len() == 2);
    assert_eq!(w.step([]).unwrap().outcomes, [Outcome::Committed(hit, 3)]);
    let after = w.snapshot(id).unwrap();
    assert!(after.parts.get(key).is_none() && after.parts.len() == 1);
    assert!(Arc::ptr_eq(&state.voxels, &after.voxels));
}

#[test]
fn changed_reads_at_deadline_reject_both_sides_even_with_equal_versions() {
    let (mut w, id, kind) = setup();
    let other = w.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap();
    let a = settle(&mut w, install(id, &kind, IVec3::ZERO));
    let b = settle(&mut w, install(other, &kind, IVec3::ZERO));
    assert_eq!(a.parts.version(), b.parts.version());
    let old_key = a.parts.occupant(IVec3::ZERO).unwrap();
    let mut teardown = remove(id, old_key);
    teardown.action = Action::Place;
    teardown.voxels.push(write(IVec3::ZERO));
    let due = w.next_tick() + 30;
    let tx = submit(&mut w, teardown);
    w.advance_before(due).unwrap();
    let candidate = w.snapshot(id).unwrap().candidate.unwrap();
    w.entities.get_mut(&id).unwrap().config.parts.current = b.parts.clone();
    let report = w.step([]).unwrap();
    assert!(matches!(&report.outcomes[..], [Outcome::Rejected(failed, _)] if *failed == tx));
    let state = w.snapshot(id).unwrap();
    assert!(Arc::ptr_eq(&a.voxels, &state.voxels) && Arc::ptr_eq(&b.parts, &state.parts));
    assert_eq!((state.structure_revision, state.rejected), (1, 1));
    assert!(!state.reserved(IVec3::ZERO) && state.transaction(tx).is_none());
    assert!(
        w.entities[&id]
            .config
            .voxels
            .dirty_blocks_between(0, &candidate)
            .is_none()
    );
}

#[test]
fn stale_voxel_side_rejects_mixed_removal_without_detaching_the_part() {
    let (mut w, id, kind) = setup();
    let mut cmd = install(id, &kind, IVec3::ZERO);
    cmd.voxels.push(write(IVec3::X));
    let base = settle(&mut w, cmd);
    let key = base.parts.occupant(IVec3::ZERO).unwrap();
    let mut teardown = remove(id, key);
    teardown.voxels.push(clear(IVec3::X));
    let due = w.next_tick() + 30;
    let tx = submit(&mut w, teardown);
    w.advance_before(due).unwrap();
    let mut swapped = VoxelModel::empty();
    let mut e = swapped.begin_edit();
    e.set(IVec3::X, Symbol::cube(22)).unwrap();
    e.publish();
    assert_eq!(swapped.version(), base.voxels.version());
    let current = swapped.snapshot();
    w.entities.get_mut(&id).unwrap().config.voxels = swapped;
    let report = w.step([]).unwrap();
    assert!(matches!(&report.outcomes[..],[Outcome::Rejected(failed,_)] if *failed==tx));
    let after = w.snapshot(id).unwrap();
    assert!(Arc::ptr_eq(&after.voxels, &current) && Arc::ptr_eq(&after.parts, &base.parts));
    assert_eq!(after.parts.occupant(IVec3::ZERO), Some(key));
    assert_eq!(after.structure_revision, base.structure_revision);
    assert!(after.active().len() == 0 && after.candidate.is_none());
    assert!(settle(&mut w, remove(id, key)).parts.is_empty());
}

#[test]
fn definition_scope_and_ownership_do_not_alias_new_installations() {
    let (mut w, id, kind) = setup();
    static OTHER: LazyLock<PartDefinitions> = LazyLock::new(|| {
        PartDefinitions::fixture([("test:part/frame", frame()), ("other:part/frame", frame())])
            .unwrap()
    });
    let foreign = OTHER.get(kind.name()).unwrap();
    assert_eq!(kind.name(), foreign.name());
    assert_eq!(kind.index(), foreign.index());
    assert!(!kind.same_definition(&foreign));
    assert!(PartDefinitions::fixture([(kind.name(), frame()), (kind.name(), frame())]).is_err());
    assert!(PartDefinitions::fixture([("frame", frame())]).is_err());
    for bad in [foreign, OTHER.get("other:part/frame").unwrap()] {
        let report = w
            .step_commands([install(id, &bad, IVec3::ZERO).into()])
            .unwrap();
        assert_eq!(
            report.accepted[0].as_ref().unwrap_err(),
            "foreign part definition"
        );
        assert_eq!(w.snapshot(id).unwrap().active().len(), 0);
    }
    let other = w.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap();
    let a = settle(&mut w, install(id, &kind, IVec3::ZERO));
    let key = a.parts.occupant(IVec3::ZERO).unwrap();
    assert!(
        w.step_commands([remove(other, key).into()])
            .unwrap()
            .accepted[0]
            .is_err()
    );
    let pending = submit(&mut w, remove(id, key));
    assert!(w.despawn(id));
    let new = w.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap();
    let b = settle(&mut w, install(new, &kind, IVec3::ZERO));
    assert_ne!(key, b.parts.occupant(IVec3::ZERO).unwrap());
    let report = w
        .step_commands([
            Command::Cancel(pending),
            remove(id, key).into(),
            remove(new, key).into(),
        ])
        .unwrap();
    assert!(report.accepted.iter().all(Result::is_err));
}

#[test]
fn sparse_giant_boxes_remain_queryable_without_expanding_empty_space() {
    const SIZE: IVec3 = IVec3::splat(1_000_000);
    static DEFS: LazyLock<PartDefinitions> = LazyLock::new(|| {
        let volume = CellBox {
            min: IVec3::ZERO,
            max: SIZE,
        };
        let giant = PartDefinition::new(SIZE, IVec3::X, vec![volume], vec![], None).unwrap();
        PartDefinitions::fixture([("test:part/frame", frame()), ("test:part/large", giant)])
            .unwrap()
    });
    let mut w = LogicWorld::with_definitions(&DEFS);
    let id = w.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap();
    let kind = DEFS.get("test:part/frame").unwrap();
    let giant = DEFS.get("test:part/large").unwrap();
    let size = SIZE;
    let p = -size / 2;
    let last = p + size - IVec3::ONE;
    w.step([edit(id, Action::Place, vec![last])]).unwrap();
    w.advance_before(31).unwrap();
    let mut cmd = install(id, &giant, p);
    let box_at = cmd.install[0].resolve().unwrap().extent();
    assert_eq!(
        w.snapshot(id)
            .unwrap()
            .placement_conflicts(&[box_at])
            .occupied,
        [last]
    );
    assert!(w.step_commands([cmd.clone().into()]).unwrap().accepted[0].is_err());
    cmd.voxels.push(clear(last));
    let s = settle(&mut w, cmd);
    let key = s.parts.occupant(p).unwrap();
    assert_eq!(s.parts.occupant(last), Some(key));
    assert_eq!(s.parts.occupant(IVec3::ZERO), Some(key));
    assert_eq!(s.parts.occupant(last + IVec3::X), None);
    assert_eq!(
        s.placement_conflicts(&[CellBox {
            min: last,
            max: last + IVec3::ONE
        }]),
        PlacementConflicts {
            occupied: vec![last],
            reserved: vec![],
            parts: vec![key],
        }
    );
    assert!(
        w.step_commands([install(id, &kind, IVec3::ZERO).into()])
            .unwrap()
            .accepted[0]
            .is_err()
    );
    assert!(settle(&mut w, remove(id, key)).parts.occupant(p).is_none());
}

#[test]
fn placement_conflicts_are_local_and_keep_committed_cells_ahead_of_reservations() {
    let mut voxels = VoxelModel::empty();
    let mut e = voxels.begin_edit();
    e.fill(IVec3::new(-32, 0, 0), IVec3::new(-1, 31, 31), STONE)
        .unwrap();
    e.set(IVec3::X, STONE).unwrap();
    e.publish();
    static DEFS: LazyLock<PartDefinitions> =
        LazyLock::new(|| PartDefinitions::fixture([("test:frame", frame())]).unwrap());
    let mut w = LogicWorld::with_definitions(&DEFS);
    let id = w.spawn(voxels, Pose::IDENTITY).unwrap();
    let kind = DEFS.get("test:frame").unwrap();
    let committed = settle(&mut w, install(id, &kind, IVec3::ZERO));
    let key = committed.parts.occupant(IVec3::ZERO).unwrap();
    let space = committed.placement_space();
    w.entities.get_mut(&id).unwrap().simulation.pose.translation = DVec3::Y;
    w.step([]).unwrap();
    let moved = w.snapshot(id).unwrap();
    assert_ne!(moved.pose, committed.pose);
    assert_ne!(moved.tick, committed.tick);
    assert!(space.matches(&moved));
    let another = w.spawn(VoxelModel::empty(), Pose::IDENTITY).unwrap();
    assert!(!space.matches(&w.snapshot(another).unwrap()));

    let mut pending = install(id, &kind, IVec3::X * 3);
    pending.voxels.push(write(IVec3::X * 2));
    let tx = submit(&mut w, pending);
    w.step([edit(id, Action::Dismantle, vec![IVec3::X])])
        .unwrap();
    let waiting = w.snapshot(id).unwrap();
    assert!(waiting.reserved(IVec3::X));
    assert!(!space.matches(&waiting));
    let bounds = CellBox {
        min: IVec3::NEG_X,
        max: IVec3::new(4, 1, 3),
    };
    let conflicts = waiting.placement_conflicts(&[
        bounds,
        bounds,
        CellBox {
            min: IVec3::ZERO,
            max: IVec3::ZERO,
        },
    ]);
    assert_eq!(
        conflicts,
        PlacementConflicts {
            occupied: vec![
                IVec3::NEG_X,
                IVec3::new(-1, 0, 1),
                IVec3::new(-1, 0, 2),
                IVec3::ZERO,
                IVec3::Z,
                IVec3::Z * 2,
                IVec3::X,
                IVec3::new(1, 0, 2),
                IVec3::new(2, 0, 2),
            ],
            reserved: vec![
                IVec3::X * 2,
                IVec3::X * 3,
                IVec3::new(3, 0, 1),
                IVec3::new(3, 0, 2)
            ],
            parts: vec![key],
        }
    );
    assert!(waiting.available(CellBox {
        min: IVec3::new(1, 0, 1),
        max: IVec3::new(2, 1, 2)
    }));
    let pending_space = waiting.placement_space();
    let report = w.step_commands([Command::Cancel(tx)]).unwrap();
    assert_eq!(report.outcomes, [Outcome::Cancelled(tx)]);
    let cancelled = w.snapshot(id).unwrap();
    assert!(!pending_space.matches(&cancelled));
    assert_eq!(
        cancelled.placement_conflicts(&[bounds]),
        PlacementConflicts {
            reserved: vec![],
            ..conflicts
        }
    );
}

#[test]
fn realtime_projections_keep_structure_receipts_and_results_when_frames_coalesce() {
    use std::time::{Duration, Instant};
    let (w, id, kind) = setup();
    let mut host = realtime::Realtime::start(w, id);
    assert!(host.submit(install(id, &kind, IVec3::ZERO)).unwrap());
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut receipts = Vec::new();
    let mut outcomes = Vec::new();
    loop {
        if let Some(update) = host.poll().unwrap() {
            receipts.extend(update.receipts);
            outcomes.extend(update.outcomes);
            if update.snapshot.parts.len() == 1 {
                assert_eq!(receipts.len(), 1);
                assert_eq!(receipts[0].accepted, Ok(1));
                assert_eq!(
                    outcomes,
                    [Outcome::Committed(receipts[0].transaction.unwrap(), 1)]
                );
                assert_eq!(update.snapshot.voxels.version(), 0);
                break;
            }
        }
        assert!(Instant::now() < deadline);
        std::thread::park_timeout(Duration::from_millis(60));
    }
}

#[test]
fn earlier_part_only_commit_does_not_drop_or_rebuild_the_next_voxel_edit() {
    let (mut w, id, kind) = setup();
    w.step([edit(id, Action::Place, vec![IVec3::X])]).unwrap();
    w.advance_before(31).unwrap();
    w.step([edit(id, Action::Destroy, vec![IVec3::X])]).unwrap();
    let planned = w.snapshot(id).unwrap().candidate.unwrap();
    submit(&mut w, install(id, &kind, IVec3::ZERO));
    for tick in 33..=90 {
        let s = w.snapshot(id).unwrap();
        assert_eq!(s.tick, tick - 1);
        assert_eq!(s.parts.len(), usize::from(s.tick >= 62));
        assert!(
            s.candidate.is_some_and(|c| Arc::ptr_eq(&planned, &c)),
            "lost voxel candidate at {}",
            s.tick
        );
        w.step([]).unwrap();
    }
    w.step([]).unwrap();
    assert!(Arc::ptr_eq(&planned, &w.snapshot(id).unwrap().voxels));
}

#[test]
fn mixed_damage_rebases_only_the_part_delta_after_an_unrelated_install() {
    let (mut w, id, kind) = setup();
    let mut initial = install(id, &kind, IVec3::ZERO);
    initial.voxels.push(write(IVec3::X));
    let before = settle(&mut w, initial);
    let original = before.parts.occupant(IVec3::ZERO).unwrap();
    let mut damage = remove(id, original);
    damage.action = Action::Destroy;
    damage.voxels.push(clear(IVec3::X));
    let due = w.next_tick() + damage.action.duration();
    let tx = submit(&mut w, damage);
    let planned = w.snapshot(id).unwrap().candidate.unwrap();
    let other = settle(&mut w, install(id, &kind, IVec3::Y));
    let new_key = other.parts.occupant(IVec3::Y).unwrap();
    assert!(Arc::ptr_eq(&planned, &other.candidate.unwrap()));
    w.advance_before(due).unwrap();
    assert_eq!(w.step([]).unwrap().outcomes, [Outcome::Committed(tx, 3)]);
    let after = w.snapshot(id).unwrap();
    assert!(Arc::ptr_eq(&planned, &after.voxels));
    assert_eq!(after.parts.occupant(IVec3::Y), Some(new_key));
    assert!(
        matches!(after.parts.changes_since(&other.parts).unwrap(), [PartChange::Remove(p)] if p.key() == original)
    );
}
