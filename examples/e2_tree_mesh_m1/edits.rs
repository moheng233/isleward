use crate::{Engine, OPAQUE, Result, corpus, edit_tape, m0_time, oracle, publish, verify_store};
use bootstarp_render::OffscreenDevice;
use glam::IVec3;
use std::{
    collections::BTreeSet,
    io::Write,
    time::{Duration, Instant},
};
use voxel::{ModelVersion, VoxelModel};
use voxel_render::gpu::{
    chunk8_mesh::{Halo, MeshData},
    e2_m1::{EditOptions, EditRecord, Resident, Snapshot, StoreConfig},
    tree64_pool::PoolConfig,
};

pub const HEADER: &str = "order,timed,dirty,sample,frame,revision,input_fingerprint,candidate_bricks,changed_chunks,required_chunks,dirty_node16,dispatched_chunks,reclaimed_groups,status,tree_ingress_bytes,mesh_scratch_bytes,scatter_dispatches,authority_ns,maintenance_ns,tree_derive_ns,tree_stage_ns,mesh_prepare_cpu_ns,ready_to_submit_ns,submit_to_callback_ns,submit_to_confirm_ns,t0,t1,period_ns,device_consume_bracket_ns,ready_to_consume_estimate_ns";

fn load(e: &Engine) -> Result<(VoxelModel, Resident)> {
    let begin = Instant::now();
    let model = corpus::island()?;
    let generated = begin.elapsed();
    let source = model.snapshot();
    let (tree, timings) = e.load_tree(source.clone(), PoolConfig::ISLAND)?;
    println!(
        "edit load authority_generate={generated:?} tree={timings:?} tree_usage={:?}",
        tree.usage()
    );
    let (r, b) = Resident::from_tree(e, tree, &source, StoreConfig::ISLAND, OPAQUE)?;
    println!(
        "edit boot {b:?} total={:?} revision={}",
        begin.elapsed(),
        r.revision()
    );
    Ok((model, r))
}

fn semantic_hash(s: &Snapshot) -> u64 {
    let mut h = 0xcbf29ce484222325_u64;
    let mut word = |w: u32| {
        for b in w.to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        }
    };
    for (&k, v) in &s.slots {
        for v in k {
            word(v as u32);
        }
        word(v.node16[0]);
        word(v.node16[1]);
        word(v.node16[3]);
        if v.node16[3] == 1 {
            word(v.node16[2]);
        }
        for &v in &v.directions {
            word(u32::from(v));
        }
        word(v.slopes);
        for &w in &v.words {
            word(w);
        }
    }
    h
}

fn print_pool(caption: &str, s: &Snapshot) {
    let quads: u64 = s
        .slots
        .values()
        .flat_map(|x| x.directions)
        .map(u64::from)
        .sum();
    let tri: u64 = s.slots.values().map(|x| u64::from(x.slopes)).sum();
    println!(
        "{caption} revision={} hash={:016x} quads={quads} slopes={tri} packed_bytes={} usage={:?}",
        s.revision,
        semantic_hash(s),
        4 * (quads + tri),
        s.usage
    );
}

pub fn boot(e: &Engine) -> Result<()> {
    let (_model, r) = load(e)?;
    let s = r.snapshot(e)?;
    print_pool("full initial", &s);
    Ok(())
}

fn expected_dirty(
    writes: &[(IVec3, voxel::Symbol)],
) -> (BTreeSet<[i32; 3]>, BTreeSet<[i32; 3]>, BTreeSet<[i32; 3]>) {
    let changed = writes
        .iter()
        .map(|(p, _)| p.to_array().map(|v| v.div_euclid(8)))
        .collect::<BTreeSet<_>>();
    let mut neighbor = changed.clone();
    for &p in &changed {
        for i in 0..3 {
            for d in [-1, 1] {
                let mut q = p;
                q[i] += d;
                neighbor.insert(q);
            }
        }
    }
    let n = neighbor
        .iter()
        .map(|&p| p.map(|v| v.div_euclid(2)))
        .collect();
    (changed, neighbor, n)
}

fn cpu_chunk(source: &ModelVersion, c: [i32; 3]) -> [u16; 1000] {
    let origin = IVec3::from_array(c) * 8 - IVec3::ONE;
    std::array::from_fn(|i| {
        source
            .symbol_at(origin + IVec3::new((i % 10) as i32, (i / 10 % 10) as i32, (i / 100) as i32))
            .0
    })
}

fn runs(m: &MeshData, i: usize) -> (&[u32], &[u32]) {
    let c = m.chunks[i];
    (
        &m.quads[c.quad_base as usize..(c.quad_base + c.quads) as usize],
        &m.slopes[c.slope_base as usize..(c.slope_base + c.slopes) as usize],
    )
}

/// Pack an independent volume sample into reference Node16 streams without
/// reading tree64 or the resident allocator. Cover all touched child meshes.
fn check_cpu_patch(
    e: &Engine,
    s: &Snapshot,
    source: &ModelVersion,
    keys: &BTreeSet<[i32; 3]>,
) -> Result<()> {
    let mut count = 0;
    let keys: Vec<_> = keys.iter().copied().collect();
    for tile in keys.chunks(128) {
        let halo = tile
            .iter()
            .flat_map(|&k| {
                (0..8).map(move |i| {
                    let c = [2 * k[0] + i % 2, 2 * k[1] + i / 2 % 2, 2 * k[2] + i / 4];
                    (c, cpu_chunk(source, c))
                })
            })
            .collect::<Vec<_>>();
        let b = e.prepare_cpu(
            halo.iter().map(|(chunk, raw)| Halo { chunk: *chunk, raw }),
            &OPAQUE,
        )?;
        let mut enc = e.encoder("M1 independent CPU-halo edited slot reference");
        e.encode_cpu(&mut enc, &b);
        e.run(enc)?;
        let m = e.read_cpu_mesh(&b)?;
        assert_eq!(m.total.faults, 0);
        for (i, k) in tile.iter().enumerate() {
            let mut faces: [Vec<u32>; 6] = std::array::from_fn(|_| Vec::new());
            let mut slopes = Vec::new();
            let mut has_symbol = false;
            for j in 8 * i..8 * (i + 1) {
                let (p, raw) = &halo[j];
                let (qs, ss) = runs(&m, j);
                let offset = p.map(|x| (x.rem_euclid(2) * 8) as u32);
                oracle::check(raw, &OPAQUE, offset, qs, ss)?;
                has_symbol |= (1..=8).any(|z| {
                    (1..=8).any(|y| {
                        raw[100 * z + 10 * y + 1..=100 * z + 10 * y + 8]
                            .iter()
                            .any(|&w| w != 0)
                    })
                });
                for &w in qs {
                    faces[((w >> 18) & 7) as usize].push(w);
                }
                slopes.extend_from_slice(ss);
                count += 1;
            }
            let directions = faces.each_ref().map(|x| x.len() as u16);
            let n = slopes.len() as u32;
            let words = faces
                .into_iter()
                .flatten()
                .chain(slopes)
                .collect::<Vec<_>>();
            if let Some(slot) = s.slots.get(k) {
                if !has_symbol
                    || (slot.directions, slot.slopes, slot.words.as_slice())
                        != (directions, n, words.as_slice())
                {
                    return Err(format!("edited resident geometry differs from CPU-halo independent coverage at {k:?}").into());
                }
            } else if has_symbol || !words.is_empty() {
                return Err(format!("edited resident slot missing at {k:?}").into());
            }
        }
    }
    println!(
        "edit independent patch cpu_halo_chunks={count} full_oracle_and_persistent_word_diff=0"
    );
    Ok(())
}

fn assert_unchanged(
    before: &Snapshot,
    after: &Snapshot,
    touched: &BTreeSet<[i32; 3]>,
) -> Result<()> {
    for (&p, a) in &before.slots {
        if !touched.contains(&p) && after.slots.get(&p) != Some(a) {
            return Err(format!(
                "unaffected physical slot/inline reference/geometry changed: {p:?}"
            )
            .into());
        }
    }
    if let Some(p) = after
        .slots
        .keys()
        .find(|p| !touched.contains(*p) && !before.slots.contains_key(*p))
    {
        return Err(format!("unexpected insertion outside dirty closure at {p:?}").into());
    }
    Ok(())
}

pub fn audit(e: &Engine, count: usize) -> Result<()> {
    if !edit_tape::COUNTS.contains(&count) {
        return Err("edit-audit requires a frozen M0 count".into());
    }
    let (mut model, mut r) = load(e)?;
    let tape = edit_tape::tape(&model.snapshot(), count);
    let mut before = r.snapshot(e)?;
    let base_hash = semantic_hash(&before);
    print_pool("edit audit initial", &before);
    for (i, writes) in tape.edits.iter().take(2).enumerate() {
        let target = publish(&mut model, writes.iter().copied())?;
        let o = r
            .edit(
                e,
                target.clone(),
                EditOptions {
                    ready: Instant::now(),
                    stamps: None,
                    audit: true,
                },
            )?
            .ok_or("net tape edit did not submit")?;
        assert_eq!(
            (o.faults, o.dirty_bricks, o.revision),
            (0, count, target.version())
        );
        let (changed, required, nodes) = expected_dirty(writes);
        assert!(
            o.dirty
                .changed_chunks
                .iter()
                .copied()
                .eq(changed.iter().copied())
        );
        assert!(
            o.dirty
                .required_chunks
                .iter()
                .copied()
                .eq(required.iter().copied())
        );
        assert!(o.dirty.node16.iter().copied().eq(nodes.iter().copied()));
        let after = r.snapshot(e)?;
        verify_store::check_observations(&o, r.logical_keys(), &before, &after)?;
        assert_unchanged(&before, &after, &nodes)?;
        check_cpu_patch(e, &after, &target, &nodes)?;
        let tree_audit = r.tree().audit(&target)?;
        let full_start = Instant::now();
        let (reference, boot) =
            Resident::load(e, target, PoolConfig::ISLAND, StoreConfig::ISLAND, OPAQUE)?;
        let full = reference.snapshot(e)?;
        after.same_semantics(&full)?;
        println!(
            "edit full-audit dirty={count} pair={i} input_fingerprint={:016x} affected_chunks={}/{}/{} dirty_nodes={} checked_old_new={} full_slots={} tree_fingerprint={} full_build={boot:?} full_wall={:?} mismatch=0",
            tape.fingerprint,
            changed.len(),
            required.len(),
            o.dirty.dispatched_chunks(),
            nodes.len(),
            o.audit_ids.len(),
            full.slots.len(),
            tree_audit.fingerprint,
            full_start.elapsed()
        );
        print_pool("edit audit incremental", &after);
        before = after;
    }
    r.drain(e)?;
    let final_image = r.snapshot(e)?;
    assert_eq!(semantic_hash(&final_image), base_hash);
    print_pool("edit audit restored and drained", &final_image);
    Ok(())
}

fn ns(d: Duration) -> u128 {
    d.as_nanos()
}
fn rank(values: &mut [f64]) -> [f64; 3] {
    values.sort_by(f64::total_cmp);
    [50, 95, 99].map(|p| values[(p * values.len()).div_ceil(100) - 1])
}

pub fn bench(
    g: &OffscreenDevice,
    e: &Engine,
    order: &str,
    timed: bool,
    out: &mut dyn Write,
) -> Result<()> {
    let (mut model, mut r) = load(e)?;
    let mut counts = edit_tape::COUNTS;
    if order == "desc" {
        counts.reverse();
    }
    let tapes = counts.map(|n| edit_tape::tape(&model.snapshot(), n));
    let initial = r.snapshot(e)?;
    print_pool("edit bench initial", &initial);
    let hash = semantic_hash(&initial);
    drop(initial);
    for (count, tape) in counts.into_iter().zip(tapes) {
        let timeline = timed
            .then(|| m0_time::Timeline::new(g, 2 * tape.edits.len() as u32))
            .transpose()?;
        println!(
            "edit bench begin order={order} timed={timed} dirty={count} input_fingerprint={:016x} warm={} valid={} in_flight=1 uniform={} mixed={}",
            tape.fingerprint,
            edit_tape::WARMUP,
            edit_tape::SAMPLES,
            tape.uniform_bricks,
            tape.mixed_bricks
        );
        let mut rows = Vec::<(Duration, EditRecord)>::with_capacity(tape.edits.len());
        for (i, writes) in tape.edits.iter().enumerate() {
            let start = Instant::now();
            let target = publish(&mut model, writes.iter().copied())?;
            let ready = Instant::now();
            let rec = r
                .edit(
                    e,
                    target,
                    EditOptions {
                        ready,
                        stamps: timeline.as_ref().map(|t| (&t.queries, 2 * i as u32)),
                        audit: false,
                    },
                )?
                .ok_or("M0 edit tape net edit disappeared")?;
            if rec.dirty_bricks != count || rec.faults != 0 {
                return Err(format!("formal edit unexpectedly rejected: {rec:?}").into());
            }
            rows.push((ready - start, rec));
        }
        let stamps = timeline
            .as_ref()
            .map(|t| t.read(g, rows.last().unwrap().1.ticket.index.clone()))
            .transpose()?;
        let period = timeline.as_ref().map_or(0., |t| t.period_ns);
        let mut wall = Vec::new();
        let mut brackets = Vec::new();
        let mut estimates = Vec::new();
        let mut invalid = 0;
        for (i, (authority, x)) in rows.iter().enumerate().skip(edit_tape::WARMUP) {
            let ready = ns(x.ready_to_submit);
            let callback = ns(x.submit_to_callback);
            wall.push((ready + callback) as f64);
            let suffix = if let Some(ts) = &stamps {
                let (t0, t1) = (ts[2 * i], ts[2 * i + 1]);
                if t0 == 0 || t1 <= t0 {
                    invalid += 1;
                    format!("{t0},{t1},{period},,")
                } else {
                    let dt = (t1 - t0) as f64 * period;
                    let estimated = ready as f64 + dt;
                    brackets.push(dt);
                    estimates.push(estimated);
                    format!("{t0},{t1},{period},{dt:.0},{estimated:.0}")
                }
            } else {
                ",,,,".to_string()
            };
            writeln!(
                out,
                "{order},{timed},{count},{},{},{},{:016x},{},{},{},{},{},{},{:#x},{},{},{},{},{},{},{},{},{ready},{callback},{},{suffix}",
                i - edit_tape::WARMUP,
                x.frame,
                x.revision,
                tape.fingerprint,
                x.candidate_bricks,
                x.dirty.changed_chunks.len(),
                x.dirty.required_chunks.len(),
                x.dirty.node16.len(),
                x.dirty.dispatched_chunks(),
                x.reclaimed_groups,
                x.faults,
                x.tree_ingress,
                x.mesh_scratch_bytes,
                x.scatter_dispatches,
                ns(*authority),
                ns(x.maintenance),
                ns(x.tree_derive),
                ns(x.tree_stage),
                ns(x.mesh_prepare_cpu),
                ns(x.submit_to_confirm)
            )?;
        }
        out.flush()?;
        let pair = (invalid == 0 && !estimates.is_empty())
            .then(|| (rank(&mut brackets), rank(&mut estimates)));
        println!(
            "edit bench done dirty={count} samples={} invalid_device_ticks={invalid} ready_to_callback_ns_p50_p95_p99={:?} device_and_proxy_ns_p50_p95_p99={pair:?}",
            wall.len(),
            rank(&mut wall)
        );
    }
    r.drain(e)?;
    let s = r.snapshot(e)?;
    assert_eq!(semantic_hash(&s), hash);
    let a = r.tree().audit(&model.snapshot())?;
    println!("edit bench restored tree={a:?}");
    print_pool("edit bench restored and drained", &s);
    Ok(())
}
