use super::{BroadPhaseBvh, ColliderHandle};
use crate::solver::kernel::data::Key;
use crate::solver::kernel::geometry::BroadPhasePairEvent;
use crate::solver::kernel::{
    ColliderBuilder, PhysicsPipeline, Pose, RigidBodyBuilder, State, Vector,
};
use parry3d_f64::utils::hashmap::HashMap;
use std::collections::BTreeSet;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::mem::size_of_val;

type Pairs = BTreeSet<(Key, Key)>;

fn star(n: usize, deck_first: bool) -> (State, ColliderHandle, Vec<ColliderHandle>) {
    let mut world = State::default();
    let deck = |world: &mut State| {
        world
            .insert(
                RigidBodyBuilder::fixed(),
                ColliderBuilder::cuboid(n as f64, 1., 0.5),
            )
            .1
    };
    let first = deck_first.then(|| deck(&mut world));
    let boxes = (0..n)
        .map(|i| {
            let x = (2 * i + 1) as f64 - n as f64;
            world
                .insert(
                    RigidBodyBuilder::dynamic().translation(Vector::new(x, 0., 1.)),
                    ColliderBuilder::cuboid(0.5, 0.5, 0.5),
                )
                .1
        })
        .collect();
    let deck = first.unwrap_or_else(|| deck(&mut world));
    (world, deck, boxes)
}

fn replace(world: &mut State, old: ColliderHandle, dz: f64) -> ColliderHandle {
    let parent = world.colliders[old].parent().unwrap();
    let new = ColliderBuilder::new(world.colliders[old].shape.clone())
        .position(Pose::from_translation(Vector::Z * dz));
    world.remove_collider(old);
    let next = world
        .colliders
        .insert_with_parent(new, parent, &mut world.bodies);
    assert_eq!(old.into_raw_parts().0, next.into_raw_parts().0);
    assert_ne!(old, next);
    next
}

fn pair(a: ColliderHandle, b: ColliderHandle) -> (Key, Key) {
    (a.0.min(b.0), a.0.max(b.0))
}

fn check_index(world: &State, index: &BroadPhaseBvh, expected: &Pairs) {
    let mut directed: Pairs = expected
        .iter()
        .flat_map(|&(a, b)| [(a, b), (b, a)])
        .collect();
    for (h, _) in world.colliders.iter_enabled() {
        let Some(neighbors) = index.pair_adjacency.get(h.0) else {
            continue;
        };
        for (i, &other) in neighbors.iter().enumerate() {
            assert!(
                directed.remove(&(h.0, other.0)),
                "unexpected adjacency {h:?} → {other:?}"
            );
            let (a, b) = pair(h, other);
            let positions = index.pairs[&(ColliderHandle(a), ColliderHandle(b))];
            assert_eq!(positions[usize::from(h.0 == b)], u32::try_from(i).unwrap());
        }
    }
    assert!(directed.is_empty(), "missing adjacency: {directed:?}");
    assert_eq!(index.pairs.len(), expected.len());
}

#[test]
fn pipeline_reuses_slot_without_new_overlap() {
    for first in [true, false] {
        let (mut world, old, boxes) = star(1, first);
        let mut pipeline = PhysicsPipeline::new();
        pipeline.step(&mut world, &());
        check_index(
            &world,
            &world.broad_phase,
            &Pairs::from([pair(old, boxes[0])]),
        );
        replace(&mut world, old, -4.);
        pipeline.step(&mut world, &());
        assert_eq!(world.narrow_phase.contact_pairs().count(), 0);
        check_index(&world, &world.broad_phase, &Pairs::new());
    }
}

#[test]
fn pipeline_reuses_slot_with_same_neighbor() {
    for first in [true, false] {
        let (mut world, mut deck, boxes) = star(1, first);
        let mut pipeline = PhysicsPipeline::new();
        pipeline.step(&mut world, &());
        for _ in 0..8 {
            deck = replace(&mut world, deck, 0.);
            pipeline.step(&mut world, &());
            let expected = Pairs::from([pair(deck, boxes[0])]);
            let narrow: Pairs = world
                .narrow_phase
                .contact_pairs()
                .map(|p| (p.collider1.0, p.collider2.0))
                .collect();
            assert_eq!(narrow, expected);
            check_index(&world, &world.broad_phase, &expected);
        }
    }
}

fn advance(world: &mut State, before: &mut Pairs, expected: Pairs) {
    let modified = world.colliders.take_modified();
    let removed = world.colliders.take_removed();
    let mut events = Vec::new();
    world.broad_phase.update(
        &world.integration_parameters,
        &world.colliders,
        &world.bodies,
        &modified,
        &removed,
        &mut events,
    );
    let mut added = Pairs::new();
    let mut deleted = Vec::new();
    let mut order = DefaultHasher::new();
    for event in events {
        match event {
            BroadPhasePairEvent::AddPair(p) => {
                (true, p).hash(&mut order);
                assert!(deleted.is_empty());
                assert!(added.insert((p.collider1.0, p.collider2.0)));
            }
            BroadPhasePairEvent::DeletePair(p) => {
                (false, p).hash(&mut order);
                deleted.push((p.collider1.0, p.collider2.0));
            }
        }
    }
    assert_eq!(added, expected.difference(before).copied().collect());
    let still_live = |h| world.colliders.contains(ColliderHandle(h));
    let lost: Vec<_> = before
        .difference(&expected)
        .copied()
        .filter(|&(a, b)| still_live(a) && still_live(b))
        .collect();
    assert_eq!(deleted, lost);
    eprintln!(
        "ordered events n={} add={} delete={} digest={:016x}",
        world.colliders.len(),
        added.len(),
        deleted.len(),
        order.finish()
    );
    for h in removed {
        assert!(world.broad_phase.pair_adjacency.get(h.0).is_none());
    }
    let mut cold = BroadPhaseBvh::default();
    let live: Vec<_> = world.colliders.iter_enabled().map(|(h, _)| h).collect();
    cold.update(
        &world.integration_parameters,
        &world.colliders,
        &world.bodies,
        &live,
        &[],
        &mut Vec::new(),
    );
    check_index(world, &cold, &expected);
    check_index(world, &world.broad_phase, &expected);
    *before = expected;
}

#[test]
fn recycled_slot_switches_neighbors() {
    for first in [true, false] {
        let (mut world, low, boxes) = star(1, first);
        let high = world
            .insert(
                RigidBodyBuilder::fixed().translation(Vector::Z * 4.),
                ColliderBuilder::cuboid(1., 1., 0.5),
            )
            .1;
        let mut box_handle = boxes[0];
        let mut pairs = Pairs::new();
        advance(&mut world, &mut pairs, Pairs::from([pair(low, box_handle)]));
        for (deck, dz) in [(high, 4.), (low, 0.), (high, 4.)] {
            box_handle = replace(&mut world, box_handle, dz);
            advance(
                &mut world,
                &mut pairs,
                Pairs::from([pair(deck, box_handle)]),
            );
        }
    }
}

#[test]
fn recycled_batch_replaces_both_ends_of_a_star() {
    for first in [true, false] {
        let (mut world, mut deck, mut boxes) = star(37, first);
        let mut pairs = Pairs::new();
        let mut touching = vec![true; boxes.len()];
        for step in 0..9 {
            if step > 0 {
                if step % 3 == 0 {
                    deck = replace(&mut world, deck, 0.);
                }
                for i in (step % 2..boxes.len()).step_by(2) {
                    touching[i] = (step + i) % 3 != 0;
                    boxes[i] = replace(&mut world, boxes[i], if touching[i] { 0. } else { 4. });
                }
            }
            let expected = boxes
                .iter()
                .enumerate()
                .filter(|(i, _)| touching[*i])
                .map(|(_, &h)| pair(deck, h))
                .collect();
            advance(&mut world, &mut pairs, expected);
        }
    }
}

fn move_z(world: &mut State, h: ColliderHandle, dz: f64) {
    let collider = world.colliders.index_mut_internal(h);
    collider.pos.0.translation.z += dz;
    let params = &world.integration_parameters;
    world.broad_phase.set_aabb(
        params,
        h,
        collider.compute_broad_phase_aabb(params, &world.bodies),
    );
}

#[test]
fn star_unlink_probes() {
    for n in [64, 256, 1024, 4096] {
        let (mut world, deck, boxes) = star(n, true);
        let mut pairs = Pairs::new();
        let mut expected: Pairs = boxes.iter().map(|&h| pair(deck, h)).collect();
        advance(&mut world, &mut pairs, expected.clone());
        let map = &world.broad_phase.pairs;
        let capacity = map.capacity();
        let key = (deck, boxes[0]);
        let payload = size_of_val(&key) + size_of_val(map.get(&key).unwrap());
        let mut old = HashMap::<(ColliderHandle, ColliderHandle), u32>::default();
        old.reserve(capacity);
        assert_eq!(old.capacity(), capacity);
        let allocations = (old.allocation_size(), map.allocation_size());
        let last = *world
            .broad_phase
            .pair_adjacency
            .get(deck.0)
            .unwrap()
            .last()
            .unwrap();
        move_z(&mut world, last, 4.);
        expected.remove(&pair(deck, last));
        advance(&mut world, &mut pairs, expected);
        let index = &world.broad_phase;
        let single = index.adjacency_probes + index.backfill_probes;
        assert_eq!(single, 2);
        for h in boxes {
            if h != last {
                move_z(&mut world, h, 4.);
            }
        }
        advance(&mut world, &mut pairs, Pairs::new());
        let index = &world.broad_phase;
        let backfills = index.backfill_probes;
        let batch = index.adjacency_probes + backfills - single;
        assert_eq!(batch, 2 * (n - 1) + 2 * backfills);
        assert!(batch <= 4 * (n - 1));
        eprintln!(
            "star n={n} tail={single} remaining={batch} probes backfills={backfills} capacity={capacity} payload={payload} allocations={allocations:?}"
        );
    }
}

#[test]
fn swaps_on_both_ends_survive_mixed_deletions_and_reordering() {
    let (mut world, deck, boxes) = star(1, true);
    let remote = (deck, boxes[0]);
    let mut group: Vec<_> = (0..7)
        .map(|_| {
            world
                .insert(
                    RigidBodyBuilder::dynamic().translation(Vector::X * 10.),
                    ColliderBuilder::cuboid(0.5, 0.5, 0.5),
                )
                .1
        })
        .collect();
    let clique = |handles: &[ColliderHandle]| {
        let mut expected = Pairs::from([pair(deck, boxes[0])]);
        for (i, &a) in handles.iter().enumerate() {
            expected.extend(handles[..i].iter().map(|&b| pair(a, b)));
        }
        expected
    };
    let mut pairs = Pairs::new();
    advance(&mut world, &mut pairs, clique(&group));
    let remote_positions = world.broad_phase.pairs[&remote];
    let adjacency = &world.broad_phase.pair_adjacency;
    let (a, b) = pairs
        .iter()
        .copied()
        .find(|&(a, b)| {
            adjacency.get(a).unwrap().last() != Some(&ColliderHandle(b))
                && adjacency.get(b).unwrap().last() != Some(&ColliderHandle(a))
        })
        .unwrap();
    let mut separated = pairs.clone();
    separated.remove(&(a, b));
    move_z(&mut world, ColliderHandle(a), 0.75);
    move_z(&mut world, ColliderHandle(b), -0.75);
    advance(&mut world, &mut pairs, separated);
    assert_eq!(world.broad_phase.backfill_probes, 2);
    move_z(&mut world, ColliderHandle(a), -0.75);
    move_z(&mut world, ColliderHandle(b), 0.75);
    advance(&mut world, &mut pairs, clique(&group));

    group[0] = replace(&mut world, group[0], 0.);
    group[1] = replace(&mut world, group[1], 0.);
    world.remove_collider(group.pop().unwrap());
    world.remove_collider(group.pop().unwrap());
    move_z(&mut world, group[2], 0.75);
    move_z(&mut world, group[3], -0.75);
    let mut mixed = clique(&group);
    mixed.remove(&pair(group[2], group[3]));
    advance(&mut world, &mut pairs, mixed);
    assert_eq!(world.broad_phase.pairs[&remote], remote_positions);

    let before = world.broad_phase.pairs.clone();
    let mut reordered: Vec<_> = world.colliders.iter_enabled().map(|(h, _)| h).collect();
    reordered.reverse();
    let mut events = Vec::new();
    world.broad_phase.update(
        &world.integration_parameters,
        &world.colliders,
        &world.bodies,
        &reordered,
        &[],
        &mut events,
    );
    assert!(events.is_empty());
    assert_eq!(world.broad_phase.pairs, before);
    check_index(&world, &world.broad_phase, &pairs);
}
