use bootstarp_render::OffscreenDevice;
use glam::IVec3;
use voxel::{Symbol, VoxelModel};
use voxel_render::gpu::tree64_pool::{
    EditUpload, Error, GpuTree, PAGE_BYTES, PoolConfig, ProbePoint,
};

use super::{Result, publish, timing::wait, workload};

const SMALL: PoolConfig = PoolConfig {
    node: 16 * PAGE_BYTES,
    brick_header: PAGE_BYTES,
    brick_payload: [PAGE_BYTES; 3],
};

pub fn small(gpu: &OffscreenDevice, upload: EditUpload) -> Result<()> {
    let original = Symbol::new(2, 11);
    let added = Symbol::new(1, 12);
    let a = IVec3::new(1, 1, 1);
    let sibling = IVec3::new(17, 1, 1);
    let mut model = VoxelModel::empty();
    let snap = publish(&mut model, [(sibling, original)])?;
    let (mut tree, _) =
        GpuTree::load_with_upload(&gpu.device, &gpu.queue, SMALL, snap.clone(), upload)?;
    assert_eq!(tree.audit(&snap)?.mixed_bricks, 1);
    let inline = tree.locate_node16(sibling);
    assert!(inline.parent_word.is_some());
    let probes = tree.new_probe(&[
        ProbePoint::tree(a),
        ProbePoint::tree(sibling),
        ProbePoint::inline(sibling, inline.record),
    ])?;
    let before = tree.query(&probes)?;
    assert_eq!(
        before.iter().map(|v| v.raw).collect::<Vec<_>>(),
        [0, u32::from(original.0), u32::from(original.0)]
    );
    let after = publish(&mut model, [(a, added)])?;
    let (_, first) = tree.edit(after.clone(), Some(&probes), None)?.unwrap();
    let moved = tree.locate_node16(sibling);
    assert_ne!(inline.parent_word, moved.parent_word);
    assert_eq!(inline.record, moved.record);
    let retired = tree.usage().retired_bytes;
    assert!(retired.iter().sum::<u64>() > 0);
    wait(gpu, first.index)?;
    assert_eq!(tree.collect()?, 0, "GPU completed but H has not elapsed");
    wait(gpu, tree.idle_frame()?.index)?;
    assert_eq!(tree.collect()?, 0, "GPU completed but only H-1 elapsed");
    assert_eq!(tree.usage().retired_bytes, retired);
    wait(gpu, tree.idle_frame()?.index)?;
    assert!(tree.collect()? > 0);
    assert_eq!(tree.usage().retired_bytes, [0; 5]);
    let values = tree.read_probe(&probes)?;
    assert!(values.iter().all(|v| v.revision() == after.version()));
    assert_eq!(
        values.iter().map(|v| v.raw).collect::<Vec<_>>(),
        [
            u32::from(added.0),
            u32::from(original.0),
            u32::from(original.0)
        ]
    );

    // Remove/re-add the low-ranked Node16. This forces compact records to move both
    // ways, while old inline references to the other node must continue to work.
    let mut max_occupied_pages = tree.usage().occupied_pages;
    let mut reused_exact_parent_word = false;
    for i in 0..32 {
        let value = if i % 2 == 0 { Symbol::AIR } else { added };
        let target = publish(&mut model, [(a, value)])?;
        let (_, t) = tree.edit(target.clone(), Some(&probes), None)?.unwrap();
        let located = tree.locate_node16(sibling);
        assert_eq!(located.record, inline.record);
        reused_exact_parent_word |= located.parent_word == inline.parent_word;
        wait(gpu, t.index)?;
        let values = tree.read_probe(&probes)?;
        assert!(values.iter().all(|v| v.revision() == target.version()));
        assert_eq!(
            values.iter().map(|v| v.raw).collect::<Vec<_>>(),
            [
                u32::from(value.0),
                u32::from(original.0),
                u32::from(original.0)
            ]
        );
        for (peak, pages) in max_occupied_pages
            .iter_mut()
            .zip(tree.usage().occupied_pages)
        {
            *peak = (*peak).max(pages);
        }
    }
    wait(gpu, tree.idle_frame()?.index)?;
    wait(gpu, tree.idle_frame()?.index)?;
    assert!(tree.collect()? > 0);
    assert_eq!(tree.usage().retired_bytes, [0; 5]);
    let end = tree.audit(&model.snapshot())?;
    println!(
        "audit sibling parent_word={:?}->{:?} identical_inline=true gpu_points=99 edits=33 former_parent_word_reused_by_sibling={} H_minus_1_rejected=true H_reclaim=true max_pages={max_occupied_pages:?} reclaimed={:?} end={end:?}",
        inline.parent_word,
        moved.parent_word,
        reused_exact_parent_word,
        tree.reclaimed_bytes()
    );

    capacity(gpu, upload)?;
    if upload == EditUpload::ComputeScatter {
        assert_eq!(tree.scatter_receipts(), [33, 0]);
        scatter_fault_chain(gpu)?;
    }
    Ok(())
}

fn capacity(gpu: &OffscreenDevice, upload: EditUpload) -> Result<()> {
    let mut model = VoxelModel::empty();
    let a = Symbol::new(1, 1);
    let b = Symbol::new(1, 2);
    let key = |i| IVec3::new(i % 16 * 4, i / 16 * 4, 0);
    let old = publish(&mut model, (0..340).map(|i| (key(i), a)))?;
    let (mut tree, _) =
        GpuTree::load_with_upload(&gpu.device, &gpu.queue, SMALL, old.clone(), upload)?;
    let before = tree.usage();
    assert_eq!(before.live_bytes[1], 340 * 12);
    let old_audit = tree.audit(&old)?;
    let probe = tree.new_probe(&[ProbePoint::tree(key(0)), ProbePoint::tree(key(1))])?;
    let old_result = tree.query(&probe)?;
    let target = publish(&mut model, [(key(0), b), (key(1), b)])?;
    assert_eq!(target.symbol_at(key(0)), b, "CPU authority did not commit");
    assert!(target.version() > old.version());
    let error = tree.edit(target.clone(), Some(&probe), None).unwrap_err();
    assert_eq!(
        error,
        Error::Capacity {
            pool: "brick_header",
            request_bytes: 12,
            free_bytes: 4
        }
    );
    assert_eq!(tree.revision(), old.version());
    assert_eq!(tree.frame(), 0, "no edit submission");
    assert_eq!(
        tree.usage(),
        before,
        "reservations and counters rolled back"
    );
    assert_eq!(tree.query(&probe)?, old_result);
    assert_eq!(tree.audit(&old)?, old_audit);
    println!(
        "audit capacity cpu_rev={} gpu_rev={} before_bytes={:?} identical_after=true gpu_revision_and_bytes_unchanged=true {error}",
        target.version(),
        old.version(),
        before.live_bytes
    );
    Ok(())
}

fn scatter_fault_chain(gpu: &OffscreenDevice) -> Result<()> {
    let mut model = VoxelModel::empty();
    let [a, b, c] = [IVec3::ZERO, IVec3::new(17, 1, 1), IVec3::new(-1, 1, 1)];
    let sym = |v| Symbol::new(1, v);
    let old = publish(&mut model, [(a, sym(1)), (b, sym(2)), (c, sym(3))])?;
    let (mut tree, _) = GpuTree::load_with_upload(
        &gpu.device,
        &gpu.queue,
        SMALL,
        old.clone(),
        EditUpload::ComputeScatter,
    )?;
    let before = tree.usage();
    let expected = tree.audit(&old)?;
    let probes = [
        ProbePoint::tree(a),
        ProbePoint::tree(b),
        ProbePoint::tree(c),
    ];
    let anchor = tree.new_probe(&probes)?;
    let old_values = tree.query(&anchor)?;
    let mut settled = Vec::new();
    for (i, (p, s)) in [(a, sym(11)), (b, sym(12)), (c, sym(13))]
        .into_iter()
        .enumerate()
    {
        let target = publish(&mut model, [(p, s)])?;
        let probe = tree.new_probe(&probes)?;
        let (_, ticket) = tree
            .edit_scatter_in_flight_for_audit(target.clone(), &probe, i == 0)?
            .unwrap();
        settled.push((target, probe, ticket));
    }
    // All 3 are queued before observing ANY receipt; each writes its own output.
    wait(gpu, settled.last().unwrap().2.index.clone())?;
    for (_, p, _) in &settled {
        assert_eq!(
            tree.read_probe(p)?,
            old_values,
            "GPU exposed a rejected suffix"
        );
    }
    assert_eq!(
        tree.revision(),
        old.version() + 3,
        "host must still have the unconfirmed suffix"
    );
    let error = tree.collect().unwrap_err();
    assert_eq!(
        error,
        Error::ScatterRejected {
            target: old.version() + 1,
            resident: old.version(),
            faults: 1,
            discarded: 3
        }
    );
    assert_eq!(tree.revision(), old.version());
    assert_eq!(tree.usage().live_bytes, before.live_bytes);
    assert_eq!(tree.usage().free_bytes, before.free_bytes);
    assert_eq!(tree.usage().retired_bytes, [0; 5]);
    assert_eq!(tree.audit(&old)?, expected);
    for (target, _, _) in settled {
        let (_, ticket) = tree.edit(target, Some(&anchor), None)?.unwrap();
        wait(gpu, ticket.index)?;
    }
    wait(gpu, tree.idle_frame()?.index)?;
    wait(gpu, tree.idle_frame()?.index)?;
    tree.collect()?;
    let proof = tree.audit(&model.snapshot())?;
    let now = tree.query(&anchor)?;
    assert_eq!(
        now.iter().map(|v| v.raw).collect::<Vec<_>>(),
        [
            u32::from(sym(11).0),
            u32::from(sym(12).0),
            u32::from(sym(13).0)
        ]
    );
    assert!(now.iter().all(|v| v.revision() == model.version()));
    assert_eq!(tree.scatter_receipts(), [3, 1]);
    assert_eq!(tree.usage().retired_bytes, [0; 5]);
    println!(
        "audit scatter fault=1 submitted_suffix=3 all_gpu_probes_kept_old=true full_old_after_undo=true rollback_pages=true same_authoritative_replay=true final={proof:?} receipts={:?} {error}",
        tree.scatter_receipts()
    );
    Ok(())
}

pub fn island(gpu: &OffscreenDevice, model: &mut VoxelModel, tree: &mut GpuTree) -> Result<()> {
    let original = model.snapshot();
    let initial = tree.audit(&original)?;
    assert_eq!(
        (
            initial.sectors,
            initial.uniform_bricks,
            initial.mixed_bricks,
            initial.occupied_voxels
        ),
        (316, 4_451_632, 1_513_968, 355_311_360)
    );
    assert!(initial.reachable_bytes[2..].iter().all(|&v| v > 0));
    println!(
        "audit full_island_initial {initial:?} usage={:?}",
        tree.usage()
    );
    for n in workload::COUNTS {
        let tape = workload::tape(&original, n);
        for (side, edits) in tape.edits[..2].iter().enumerate() {
            let after = publish(model, edits.iter().copied())?;
            let mut points = Vec::with_capacity(edits.len() * 64);
            for &(p, _) in edits {
                let base = p & IVec3::splat(!3);
                points.extend((0..64).map(|i| base + IVec3::new(i & 3, (i >> 2) & 3, i >> 4)));
            }
            let probes = tree.new_probe(
                &points
                    .iter()
                    .copied()
                    .map(ProbePoint::tree)
                    .collect::<Vec<_>>(),
            )?;
            let (edit, t) = tree.edit(after.clone(), Some(&probes), None)?.unwrap();
            assert_eq!(edit.dirty_bricks, n);
            wait(gpu, t.index)?;
            let probed = tree.read_probe(&probes)?;
            for (p, actual) in points.into_iter().zip(probed) {
                assert_eq!(actual.revision(), after.version());
                assert_eq!(actual.raw, u32::from(after.symbol_at(p).0), "{p}");
            }
            let proof = tree.audit(&after)?;
            if side == 1 {
                assert_eq!(proof.fingerprint, initial.fingerprint);
            }
            println!(
                "audit island_cow dirty={n} side={side} gpu_samples={} tape={:016x} {proof:?} retired={:?}",
                n * 64,
                tape.fingerprint,
                tree.usage().retired_bytes
            );
        }
    }
    wait(gpu, tree.idle_frame()?.index)?;
    wait(gpu, tree.idle_frame()?.index)?;
    tree.collect()?;
    assert_eq!(tree.usage().retired_bytes, [0; 5]);
    let end = tree.audit(&model.snapshot())?;
    assert_eq!(end.fingerprint, initial.fingerprint);
    println!(
        "audit island_drained {end:?} usage={:?} reclaimed={:?}",
        tree.usage(),
        tree.reclaimed_bytes()
    );
    Ok(())
}
