//! Small end-to-end fixtures for M1 publication, rollback, and CoW lifetime.

use std::{collections::BTreeSet, sync::Arc, time::Instant};

use glam::IVec3;
use voxel::{ModelVersion, Symbol, VoxelModel};
use voxel_render::gpu::{
    e2_m1::{
        CAPACITY_REJECT, EditOptions, EditRecord, Engine, Observation, Resident, Snapshot,
        StoreConfig,
    },
    tree64_pool::{PAGE_BYTES, PoolConfig, ProbePoint, RETIRE_FRAMES},
};

use crate::Result;

const TREE: PoolConfig = PoolConfig {
    node: 16 * PAGE_BYTES,
    brick_header: 4 * PAGE_BYTES,
    brick_payload: [4 * PAGE_BYTES; 3],
};
const STORE: StoreConfig = StoreConfig {
    logical: 32,
    slots: 3,
    blocks: 4,
};
const CLASSES: [u8; 256] = [0; 256];
const LOW_KEY: [i32; 3] = [0, 0, 0];
const LOW_CELL: IVec3 = IVec3::new(13, 1, 1);
const SIBLING_KEY: [i32; 3] = [1, 0, 0];
const SIBLING_CELL: IVec3 = IVec3::new(17, 1, 1);
const SIBLING_PRIMITIVES: usize = 72;
const SIBLING_BLOCKS: u32 = 2;
const EMPTY_DIGEST: u32 = 2166136261;

fn require(condition: bool, message: impl std::fmt::Display) -> Result<()> {
    if !condition {
        return Err(format!("M1 store verification: {message}").into());
    }
    Ok(())
}

fn expected(snapshot: &Snapshot, key: Option<[i32; 3]>) -> Observation {
    let mut result = Observation {
        tree_revision: snapshot.revision,
        mesh_revision: snapshot.revision,
        physical_id: 0,
        primitives: 0,
        digest: EMPTY_DIGEST,
    };
    if let Some((key, slot)) = key.and_then(|key| snapshot.slots.get(&key).map(|slot| (key, slot)))
    {
        result.physical_id = slot.physical_id;
        result.primitives = slot.words.len() as u32;
        result.digest = slot.checksum(key);
    }
    result
}

/// Use the resident's logical keys *after* the attempt. On success these include
/// newly registered IDs; on rejection tentative IDs beyond the registry are empty.
pub fn check_observations(
    edit: &EditRecord,
    keys: &[[i32; 3]],
    before: &Snapshot,
    after: &Snapshot,
) -> Result<()> {
    let ids = &edit.audit_ids;
    let empty = edit.dirty.node16.is_empty();
    require(
        edit.old.len() == ids.len()
            && edit.after.len() == ids.len()
            && if empty {
                ids.as_slice() == [0]
            } else {
                ids.len() == edit.dirty.node16.len() && ids.windows(2).all(|p| p[0] < p[1])
            },
        "probe coverage is not the complete audited dirty batch",
    )?;
    require(
        edit.revision == after.revision && (edit.faults == 0 || after.revision == before.revision),
        format_args!(
            "receipt/root revision mismatch: {:#010x}, {} -> {}, receipt {}",
            edit.faults, before.revision, after.revision, edit.revision
        ),
    )?;
    let dirty = edit.dirty.node16.iter().copied().collect::<BTreeSet<_>>();
    let mut seen = BTreeSet::new();
    for (&id, (old, new)) in ids.iter().zip(edit.old.iter().zip(&edit.after)) {
        let key = keys.get(id as usize).copied();
        if !empty {
            match key {
                Some(key) => require(
                    dirty.contains(&key) && seen.insert(key),
                    format_args!("probe {id} refers to duplicate or non-dirty Node16 {key:?}"),
                )?,
                None => require(
                    edit.faults != 0,
                    format_args!("accepted probe {id} has no key"),
                )?,
            }
        }
        let expect_old = expected(before, key);
        let expect_new = expected(after, key);
        require(
            (*old, *new) == (expect_old, expect_new),
            format_args!(
                "probe id {id} / {key:?}: observed {old:?} -> {new:?}, expected {expect_old:?} -> {expect_new:?}"
            ),
        )?;
        if edit.faults != 0 {
            require(old == new, format_args!("rejected probe {id} changed"))?;
        }
    }
    Ok(())
}

fn publish(
    model: &mut VoxelModel,
    writes: impl IntoIterator<Item = (IVec3, Symbol)>,
) -> Result<Arc<ModelVersion>> {
    let mut edit = model.begin_edit();
    for (p, symbol) in writes {
        edit.set(p, symbol)
            .map_err(|e| format!("M1 small authority edit {p:?} -> {symbol:?}: {e:?}"))?;
    }
    edit.publish();
    Ok(model.snapshot())
}

fn seed() -> Result<(VoxelModel, Arc<ModelVersion>)> {
    let mut model = VoxelModel::empty();
    // 12 isolated opaque unit cubes, six quads each. They are contained in the
    // unchanged sibling Node16, but the low Node16 can dirty its halo.
    let mut writes = Vec::new();
    for z in [1, 3] {
        for y in [1, 3] {
            for x in [17, 19, 21] {
                writes.push((IVec3::new(x, y, z), Symbol::new(1, 11)));
            }
        }
    }
    let old = publish(&mut model, writes)?;
    Ok((model, old))
}

fn submit(e: &Engine, resident: &mut Resident, target: Arc<ModelVersion>) -> Result<EditRecord> {
    resident
        .edit(
            e,
            target,
            EditOptions {
                ready: Instant::now(),
                stamps: None,
                audit: true,
            },
        )?
        .ok_or_else(|| "M1 small edit produced no submitted Ticket".into())
}

fn verify_seed(image: &Snapshot) -> Result<()> {
    require(
        image.slots.len() == 1
            && image.usage.active_slots == 1
            && image.usage.live_blocks == SIBLING_BLOCKS
            && image.slots.get(&SIBLING_KEY).is_some_and(|slot| {
                slot.directions == [12; 6]
                    && slot.slopes == 0
                    && slot.words.len() == SIBLING_PRIMITIVES
            }),
        "isolated cubes did not bootstrap to one slot with 72 quads in two MicroBlocks",
    )
}

fn reject_case(e: &Engine, name: &str, config: StoreConfig) -> Result<()> {
    let (mut model, old) = seed()?;
    let (mut resident, _) = Resident::load(e, old.clone(), TREE, config, CLASSES)?;
    let before = resident.snapshot(e)?;
    verify_seed(&before)?;
    let tree_usage = resident.tree().usage();
    let before_audit = resident.tree().audit(&old)?;
    let before_keys = resident.logical_keys().to_vec();
    let before_frame = resident.frame();
    let added = Symbol::new(1, 12);
    let target = publish(&mut model, [(LOW_CELL, added)])?;
    require(
        target.symbol_at(LOW_CELL) == added && target.version() > old.version(),
        format_args!("{name}: CPU authority did not advance"),
    )?;

    // Fresh-load the same target with headroom. Its two slots and two blocks
    // are precisely the *new* demand, while the old sibling must remain live.
    let (fresh, _) = Resident::load(e, target.clone(), TREE, STORE, CLASSES)?;
    let fresh = fresh.snapshot(e)?;
    let slots_exceed = fresh.usage.active_slots > before.usage.free_slots;
    let blocks_exceed = fresh.usage.live_blocks > before.usage.free_blocks;
    require(
        fresh.usage.active_slots == 2
            && fresh.usage.live_blocks == SIBLING_BLOCKS
            && (slots_exceed, blocks_exceed)
                == (config.slots == 1, config.blocks == SIBLING_BLOCKS),
        format_args!("{name}: fixture does not isolate a strict CoW capacity shortfall"),
    )?;

    let edit = submit(e, &mut resident, target)?;
    require(
        edit.faults == CAPACITY_REJECT
            && edit.frame == before_frame + 1
            && edit.ticket.observed_done().is_some()
            && edit.scatter_dispatches != 0
            && edit.dirty.node16.contains(&LOW_KEY)
            && edit.dirty.node16.contains(&SIBLING_KEY)
            && edit
                .audit_ids
                .iter()
                .any(|&id| id as usize >= before_keys.len()),
        format_args!(
            "{name}: expected a completed GPU capacity rejection, got {:#010x}",
            edit.faults
        ),
    )?;
    let after = resident.snapshot(e)?;
    check_observations(&edit, resident.logical_keys(), &before, &after)?;
    let mut tree_after = resident.tree().usage();
    // M0 records historical high-water on guarded submission, not on receipt.
    // Ignore only that metric; the complete current accounting must roll back.
    tree_after.peak_occupied_bytes = tree_usage.peak_occupied_bytes;
    require(
        resident.revision() == old.version()
            && resident.logical_keys() == before_keys.as_slice()
            && resident.pending_retirements() == 0
            && before.slots == after.slots
            && before.usage == after.usage
            && tree_after == tree_usage
            && resident.tree().audit(&old)? == before_audit,
        format_args!("{name}: live root, tree, slot data, or pool accounting changed on rejection"),
    )
}

fn churn(e: &Engine) -> Result<()> {
    let (mut model, old) = seed()?;
    let (mut resident, _) = Resident::load(e, old, TREE, STORE, CLASSES)?;
    let mut before = resident.snapshot(e)?;
    verify_seed(&before)?;
    let original = resident.tree().locate_node16(SIBLING_CELL);
    require(
        original.parent_word.is_some(),
        "expected a compact sibling parent entry",
    )?;
    require(RETIRE_FRAMES == 2, "fixture assumes H=2")?;
    let frozen_probe = resident.tree().new_probe(&[
        ProbePoint::tree(SIBLING_CELL),
        ProbePoint::inline(SIBLING_CELL, original.record),
        ProbePoint::tree(LOW_CELL),
    ])?;
    let mut reusable_slots = BTreeSet::new();
    let mut exact_reuses = 0;
    for round in 0..8 {
        let insert = round % 2 == 0;
        let symbol = if insert {
            Symbol::new(1, 12)
        } else {
            Symbol::AIR
        };
        let parent_before = resident.tree().locate_node16(SIBLING_CELL).parent_word;
        let target = publish(&mut model, [(LOW_CELL, symbol)])?;
        let frame = resident.frame();
        let edit = submit(e, &mut resident, target.clone())?;
        require(
            edit.faults == 0
                && edit.frame == frame + 1
                && edit.ticket.observed_done().is_some()
                && edit.reclaimed_groups == 0,
            format_args!(
                "round {round}: unexpected receipt or premature reclaim ({:#010x})",
                edit.faults
            ),
        )?;
        let after = resident.snapshot(e)?;
        check_observations(&edit, resident.logical_keys(), &before, &after)?;
        let moved = resident.tree().locate_node16(SIBLING_CELL);
        let old_slot = before
            .slots
            .get(&SIBLING_KEY)
            .ok_or("missing old sibling")?;
        let new_slot = after.slots.get(&SIBLING_KEY).ok_or("missing new sibling")?;
        require(
            moved.parent_word.is_some()
                && moved.parent_word != parent_before
                && moved.record == original.record
                && new_slot.node16 == moved.record.words()
                && new_slot.physical_id != old_slot.physical_id
                && new_slot.words == old_slot.words
                && new_slot.words.len() == SIBLING_PRIMITIVES
                && after.slots.contains_key(&LOW_KEY) == insert
                && after
                    .slots
                    .get(&LOW_KEY)
                    .is_none_or(|slot| slot.words.len() == 6)
                && after.revision == target.version(),
            format_args!("round {round}: CoW sibling/inline reference or low Node16 is incorrect"),
        )?;
        if reusable_slots.contains(&new_slot.physical_id) {
            exact_reuses += 1;
        }
        let retired = resident.tree().usage().retired_bytes;
        require(
            retired != [0; 5]
                && resident.pending_retirements() == 1
                && after.usage.retired_slots == (if insert { 1 } else { 2 })
                && after.usage.live_blocks == SIBLING_BLOCKS
                && after.usage.retired_blocks == SIBLING_BLOCKS
                && after.usage.free_slots == 0
                && after.usage.free_blocks == 0,
            format_args!("round {round}: old and new copies do not coexist in the pool"),
        )?;
        resident.tree().audit(&target)?;
        let (reference, _) = Resident::load(e, target.clone(), TREE, STORE, CLASSES)?;
        reference.tree().audit(&target)?;
        after.same_semantics(&reference.snapshot(e)?)?;

        let h_minus_1 = resident.idle(e)?;
        let waiting = resident.snapshot(e)?;
        require(
            h_minus_1 == 0
                && resident.frame() == edit.frame + 1
                && resident.pending_retirements() == 1
                && waiting.usage == after.usage
                && waiting.slots == after.slots
                && resident.tree().usage().retired_bytes == retired,
            format_args!("round {round}: H-1 released or corrupted a retired copy"),
        )?;

        let h = resident.idle(e)?;
        let reclaimed = resident.snapshot(e)?;
        require(
            h == 1
                && resident.frame() == edit.frame + RETIRE_FRAMES
                && resident.pending_retirements() == 0
                && reclaimed.usage.retired_slots == 0
                && reclaimed.usage.retired_blocks == 0
                && reclaimed.usage.free_slots == after.usage.retired_slots
                && reclaimed.usage.free_blocks == SIBLING_BLOCKS
                && reclaimed.slots == after.slots
                && resident.tree().usage().retired_bytes == [0; 5],
            format_args!("round {round}: H=2 reclaim did not return exactly the retired IDs"),
        )?;
        let values = resident.tree().query(&frozen_probe)?;
        require(
            values.iter().all(|v| v.revision() == target.version())
                && values.iter().map(|v| v.raw).eq([
                    u32::from(Symbol::new(1, 11).0),
                    u32::from(Symbol::new(1, 11).0),
                    u32::from(symbol.0),
                ]),
            format_args!(
                "round {round}: frozen inline reference or published root failed after H=2"
            ),
        )?;
        reusable_slots.insert(old_slot.physical_id);
        before = reclaimed;
    }
    // With four blocks total, all post-H free blocks have just been retired;
    // every subsequent edit allocated both, exhausting that exact free stack.
    require(
        exact_reuses >= 2,
        "expected repeated physical slot ID reuse",
    )?;
    println!(
        "M1 store audit: both capacity paths rolled back; 8 fresh-compared CoW edits; H=2 physical slot reuses={exact_reuses}, recycled two-block chains"
    );
    Ok(())
}

pub fn small(e: &Engine) -> Result<()> {
    reject_case(
        e,
        "physical slot exhaustion",
        StoreConfig { slots: 1, ..STORE },
    )?;
    reject_case(
        e,
        "MicroBlock exhaustion",
        StoreConfig {
            blocks: SIBLING_BLOCKS,
            ..STORE
        },
    )?;
    churn(e)
}
