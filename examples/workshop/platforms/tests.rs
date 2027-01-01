use super::*;
use crate::logic::{Command, Control, EditCommand, WorkshopControl};

pub(super) fn teleport(
    world: &mut LogicWorld,
    gates: &Gates,
    from: usize,
    to: usize,
) -> Result<(), String> {
    let report = world.step_commands([Command::Travel {
        from: gates[from],
        to: gates[to],
    }])?;
    assert_eq!(report.accepted.into_iter().next().unwrap()?.count, 1);
    let player = world.player().unwrap();
    assert_eq!(player.support.unwrap().body, gates[to].get());
    assert!(
        player.feet.distance(SITES[to].feet()) < 1.1e-6,
        "{from} -> {to}: {player:?}"
    );
    assert!(!player.flying());
    Ok(())
}

#[test]
fn all_routes_land_on_the_same_six_editable_platforms() -> Result<(), String> {
    let planted = load()?;
    let mut world = planted.world;
    let gates = planted.gates.unwrap();
    world.workshop_control(WorkshopControl::default());
    let initial = world.snapshots();
    let arms: Vec<_> = initial.iter().filter_map(|s| s.rotor_head()).collect();
    assert_eq!(arms.len(), 2);
    assert!(world.snapshot(gates[CAMP]).unwrap().parts.len() > 80);
    let mut current = HOME;
    for from in 0..SITES.len() {
        if from != current {
            teleport(&mut world, &gates, current, from)?;
        }
        for to in from + 1..SITES.len() {
            teleport(&mut world, &gates, from, to)?;
            teleport(&mut world, &gates, to, from)?;
        }
        current = from;
    }
    for arm in arms {
        let live = world.snapshot(arm.head).unwrap().rotor_head().unwrap();
        assert!(live.angle != arm.angle && live.powered && live.rpm > 0.);
    }
    let edits = gates.map(|target| {
        let island = world.snapshot(target).unwrap();
        let mut cell = IVec3::NEG_Z;
        while island.voxels.symbol_at(cell) != Symbol::AIR {
            cell -= IVec3::Z;
        }
        EditCommand {
            target,
            action: Action::Place,
            cells: vec![cell],
            material: Symbol::cube(21),
        }
    });
    let expected = edits.each_ref().map(|e| (e.target, e.cells[0], e.material));
    let reply = world.step(edits)?;
    assert!(reply.accepted.iter().all(|n| *n == Ok(1)));
    teleport(&mut world, &gates, current, HOME)?;
    world.advance_before(reply.tick + Action::Place.duration())?;
    assert_eq!(world.step([])?.committed, gates.len());
    for (target, cell, material) in expected {
        let state = world.snapshot(target).unwrap();
        assert_eq!(
            state.family_size(),
            1,
            "disconnected scenery {:?}",
            state.pose
        );
        assert_eq!(state.voxels.symbol_at(cell), material);
    }
    assert!(
        initial
            .iter()
            .map(|s| s.id)
            .eq(world.snapshots().iter().map(|s| s.id))
    );
    Ok(())
}

#[test]
fn fly_from_workshop_to_free_build_and_return_by_gate() -> Result<(), String> {
    let planted = load()?;
    let mut world = planted.world;
    let gates = planted.gates.unwrap();
    let tap = WorkshopControl {
        movement: Control {
            jump: true,
            ..Control::default()
        },
        ..WorkshopControl::default()
    };
    let mut fly = |control: WorkshopControl, ticks| -> Result<(), String> {
        world.workshop_control(control);
        world.advance_before(world.next_tick() + ticks)
    };
    fly(tap, 2)?;
    fly(tap, 1)?;
    let fast = Control {
        run: true,
        ..Control::default()
    };
    fly(
        WorkshopControl {
            movement: fast,
            jump_held: true,
            descend: false,
        },
        60,
    )?;
    let meters = SITES[HOME].feet().y - SITES[FREE].feet().y;
    fly(
        WorkshopControl {
            movement: Control {
                direction: DVec3::NEG_Y,
                ..fast
            },
            ..WorkshopControl::default()
        },
        (meters * 6.).round() as u64,
    )?;
    fly(
        WorkshopControl {
            movement: fast,
            jump_held: false,
            descend: true,
        },
        92,
    )?;
    let p = world.player().unwrap();
    assert!(
        p.flying() && p.feet.distance(SITES[FREE].feet()) < 1.5,
        "{p:?}"
    );
    for _ in 0..2 {
        world.workshop_control(tap);
        world.advance_before(world.next_tick() + 2)?;
    }
    world.workshop_control(WorkshopControl::default());
    world.advance_before(world.next_tick() + 60)?;
    assert_eq!(
        world.player().unwrap().support.unwrap().body,
        gates[FREE].get()
    );
    teleport(&mut world, &gates, FREE, HOME)
}
