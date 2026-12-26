use super::*;
use crate::logic::weld::{WeldCommand, WeldFace};

const DAMAGE: Health = Health {
    current: 64,
    limit: 100,
};

fn mount_oak(world: &mut LogicWorld, id: SpatialId, support: IVec3) -> PartRef {
    let mut install = structure(id, vec![]);
    install.install.push(
        Placement::new(
            PartType::native(PartId::Oak),
            support + IVec3::Z,
            Orientation::default(),
        )
        .supported_by(support),
    );
    let (due, _) = accept(world, [install.into()]);
    assert_eq!(settle(world, due).committed, 1);
    world.attachments(id).unwrap().next().unwrap().0
}

fn assert_released(world: &LogicWorld, tickets: &[TransactionId], cells: &[IVec3]) {
    assert_eq!(world.state_counts().editing, 0);
    for s in world.snapshots() {
        assert_eq!(s.active().len(), 0);
        assert!(tickets.iter().all(|&tx| s.transaction(tx).is_none()));
        assert!(cells.iter().all(|&cell| !s.reserved(cell)));
    }
}

#[test]
fn a_pending_order_across_the_cut_must_be_cancelled_before_partitioning() {
    let cut = IVec3::X * 2;
    let ends = [IVec3::X, IVec3::X * 3];
    for cancel in [false, true] {
        let (mut world, id) = island((0..=4).map(|x| x * IVec3::X), DVec3::X);
        let (at, first) = accept(&mut world, [brush(id, Action::Dismantle, cut)]);
        let pair = EditCommand {
            target: id,
            action: Action::Dismantle,
            material: FULL,
            cells: ends.to_vec(),
        };
        let (later, pending) = accept(&mut world, [pair.into()]);
        assert_eq!(later, at + 1);
        world.advance_before(at).unwrap();
        let old = world.snapshot(id).unwrap();
        assert!(old.reserved(cut) && ends.iter().all(|&cell| old.reserved(cell)));
        let report = world
            .step_commands(cancel.then_some(Command::Cancel(pending[0])))
            .unwrap();
        assert_eq!(report.tick, at);
        world.rebuild_indexes();
        let s = world.snapshot(id).unwrap();
        assert!(!s.reserved(cut));
        if cancel {
            assert_eq!(
                report.outcomes,
                [
                    Outcome::Cancelled(pending[0]),
                    Outcome::Committed(first[0], 1)
                ]
            );
            assert_eq!(child(&world, id).voxels.symbol_at(ends[1]), FULL);
            assert!(s.voxels.symbol_at(cut).is_air());
            assert!(world.step_commands([]).unwrap().outcomes.is_empty());
        } else {
            assert!(
                matches!(&report.outcomes[..], [Outcome::Rejected(ticket, reason)] if *ticket == first[0] && reason.contains("spans"))
            );
            assert_eq!(world.snapshots().len(), 1);
            assert!(Arc::ptr_eq(&old.voxels, &s.voxels));
            assert_eq!(old.structure_revision, s.structure_revision);
            assert_eq!(s.transaction(pending[0]).unwrap().due(), later);
            assert!(ends.iter().all(|&cell| s.reserved(cell)));
            assert_eq!(
                world.step_commands([]).unwrap().outcomes,
                [Outcome::Committed(pending[0], 1)]
            );
        }
        let family = world.snapshots();
        assert_eq!(family.len(), if cancel { 2 } else { 3 });
        for x in 0..=4 {
            let cell = IVec3::X * x;
            let present = if cancel {
                cell != cut
            } else {
                !ends.contains(&cell)
            };
            assert_eq!(
                family
                    .iter()
                    .filter(|s| s.voxels.symbol_at(cell) == FULL)
                    .count(),
                usize::from(present)
            );
        }
        assert_released(&world, &[first[0], pending[0]], &[cut, ends[0], ends[1]]);
    }
}

#[test]
fn loaded_bridge_swap_rechecks_support_before_each_independent_cut() {
    use Order::*;
    #[derive(Clone, Copy, Debug)]
    enum Order {
        Atomic,
        UnloadAddCut,
        UnloadCutAdd,
        CutUnloadAdd,
    }

    let beam = IVec3::X;
    let bypass = beam + IVec3::Y;
    let far = beam * 2;
    for order in [Atomic, UnloadAddCut, UnloadCutAdd, CutUnloadAdd] {
        let (mut world, id) = island([BASE, IVec3::Y, beam, far, far + IVec3::Y], DVec3::X * 1.5);
        let oak = mount_oak(&mut world, id, beam);
        world.set_health(oak, DAMAGE).unwrap();
        let mut unload = structure(id, vec![]);
        unload.remove.push(oak.key());
        let add = brush(id, Action::Place, bypass);
        let cut = brush(id, Action::Dismantle, beam);
        let commands = match order {
            Atomic => {
                unload.voxels = vec![
                    Change {
                        cell: beam,
                        before: FULL,
                        after: Symbol::AIR,
                    },
                    Change {
                        cell: bypass,
                        before: Symbol::AIR,
                        after: FULL,
                    },
                ];
                vec![unload.into()]
            }
            UnloadAddCut => vec![unload.into(), add, cut],
            UnloadCutAdd => vec![unload.into(), cut, add],
            CutUnloadAdd => vec![cut, unload.into(), add],
        };
        let (due, tx) = accept(&mut world, commands);
        let check = world.schedule_health_check(oak, due).unwrap();
        world.advance_before(due).unwrap();
        let before = world.snapshot(id).unwrap();
        assert!(before.removing(oak.key()) && before.reserved(beam) && before.reserved(bypass));
        assert_eq!(before.voxels.symbol_at(beam), FULL);
        assert!(before.voxels.symbol_at(bypass).is_air());
        assert_eq!(world.health(oak), Ok(DAMAGE));

        let report = world.step_commands([]).unwrap();
        assert_eq!(report.tick, due);
        let rejected = matches!(order, CutUnloadAdd);
        assert_eq!(report.committed, if rejected { 2 } else { 3 }, "{order:?}");
        if rejected {
            assert!(
                matches!(report.outcomes.as_slice(),
                    [Outcome::Rejected(a, reason), Outcome::Committed(b, 2), Outcome::Committed(c, 3)]
                        if [*a, *b, *c] == tx.as_slice() && reason.contains("support")
                ),
                "{:?}",
                report.outcomes
            );
        } else {
            let expected: Vec<_> = tx
                .iter()
                .enumerate()
                .map(|(i, &ticket)| Outcome::Committed(ticket, 2 + i as u64))
                .collect();
            assert_eq!(report.outcomes, expected, "{order:?}");
        }
        let parent = world.snapshot(id).unwrap();
        assert_eq!(parent.voxels.symbol_at(beam) == FULL, rejected);
        assert_eq!(parent.voxels.symbol_at(bypass), FULL);
        assert!(!parent.removing(oak.key()));
        if matches!(order, UnloadCutAdd) {
            let platform = child(&world, id);
            assert!(parent.voxels.symbol_at(far).is_air());
            assert_eq!(platform.voxels.symbol_at(far), FULL);
            assert!(platform.voxels.symbol_at(bypass).is_air());
        } else {
            assert_eq!(world.snapshots().len(), 1, "{order:?}");
            assert_eq!(parent.voxels.symbol_at(far), FULL);
        }
        assert!(report.health_checks.is_empty());
        assert!(world.part(oak).is_none());
        assert!(!world.cancel_health_check(check));
        world.rebuild_indexes();
        assert_released(&world, &tx, &[beam, bypass]);
        assert_eq!(world.state_counts(), StateCounts::default());
        let retry = world
            .step_commands(tx.into_iter().map(Command::Cancel))
            .unwrap();
        assert!(retry.accepted.iter().all(Result::is_err));
        assert!(retry.outcomes.is_empty() && retry.health_checks.is_empty());
    }
}

#[test]
fn same_tick_weld_and_split_move_the_source_obligation_twice_or_not_at_all() {
    let seam = TOP + IVec3::Z;
    for weld_first in [true, false] {
        let (mut world, id) = island([BASE, STRUT, TOP], DVec3::X);
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.set(BASE, FULL).unwrap();
        edit.publish();
        let remote = Pose {
            translation: DVec3::X * 40.,
            ..Pose::IDENTITY
        };
        let source = world.spawn_rigid(model, remote, DVec3::Y).unwrap();
        let old = mount_oak(&mut world, source, BASE);
        let weld = WeldCommand {
            source: WeldFace::new(&world.snapshot(source).unwrap(), BASE, IVec3::NEG_Z),
            target: WeldFace::new(&world.snapshot(id).unwrap(), TOP, IVec3::Z),
            turns: 0,
        };
        let cut = brush(id, Action::Dismantle, STRUT);
        let commands = if weld_first {
            [Command::Weld(weld), cut]
        } else {
            [cut, Command::Weld(weld)]
        };
        let (due, tx) = accept(&mut world, commands);
        let check = world.schedule_health_check(old, due + 1).unwrap();
        world.set_health(old, DAMAGE).unwrap();
        world.advance_before(due).unwrap();
        assert!(world.snapshot(source).unwrap().reserved(BASE));
        let before = world.snapshot(id).unwrap();
        assert!(before.reserved(STRUT) && before.reserved(seam));
        assert_eq!(before.voxels.symbol_at(TOP), FULL);
        assert!(before.voxels.symbol_at(seam).is_air());
        assert_eq!(world.health(old), Ok(DAMAGE));

        let report = world.step_commands([]).unwrap();
        assert_eq!(report.tick, due);
        assert!(report.health_checks.is_empty());
        let group = world.snapshots();
        let platform = group
            .iter()
            .find(|s| s.voxels.symbol_at(TOP) == FULL)
            .unwrap();
        assert_ne!(platform.id, id);
        assert_eq!(platform.family, id);
        assert_eq!(platform.family_size(), 2);
        assert_eq!(platform.voxels.symbol_at(seam) == FULL, weld_first);
        let root = world.snapshot(id).unwrap();
        assert_eq!(root.voxels.occupied_voxels(), 1);
        assert!(root.part_ref(old.key()).is_none());
        let owner = if weld_first {
            assert_eq!(
                report.outcomes,
                [Outcome::Committed(tx[0], 1), Outcome::Committed(tx[1], 2)]
            );
            assert_eq!(group.len(), 2);
            assert!(world.snapshot(source).is_none());
            assert!(world.part(old).is_none());
            assert!(!world.cancel_health_check(check));
            platform.part_ref(old.key()).unwrap()
        } else {
            assert!(
                matches!(report.outcomes.as_slice(),
                    [Outcome::Committed(a, 1), Outcome::Rejected(b, _)] if [*a, *b] == tx.as_slice()
                ),
                "{:?}",
                report.outcomes
            );
            assert_eq!(group.len(), 3);
            assert!(platform.part_ref(old.key()).is_none());
            weld.source
                .check_source(&world.snapshot(source).unwrap())
                .unwrap();
            old
        };
        assert_eq!(
            world.part(owner).unwrap().support(),
            Some(if weld_first { seam } else { BASE })
        );
        assert_eq!(world.health(owner), Ok(DAMAGE));
        world.rebuild_indexes();
        assert_released(&world, &tx, &[BASE, STRUT, seam]);
        assert_eq!(world.state_counts().health_rows, 1);
        assert_eq!(world.state_counts().checks, 1);
        let next = world
            .step_commands([
                Command::Weld(weld),
                Command::Cancel(tx[0]),
                Command::Cancel(tx[1]),
            ])
            .unwrap();
        assert_eq!(next.tick, due + 1);
        assert!(next.accepted.iter().all(Result::is_err));
        assert!(next.outcomes.is_empty());
        let [(ticket, value)] = next.health_checks.as_slice() else {
            panic!("weld_first={weld_first} checks={:?}", next.health_checks)
        };
        assert_eq!(
            (ticket.target(), ticket.due(), *value),
            (owner, due + 1, DAMAGE)
        );
        world.rebuild_indexes();
        assert_eq!(world.state_counts().checks, 0);
        assert_released(&world, &tx, &[BASE, STRUT, seam]);
        assert!(world.step_commands([]).unwrap().health_checks.is_empty());
    }
}
