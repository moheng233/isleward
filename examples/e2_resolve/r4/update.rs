//! Independent producer/update study using real M1 transactions. The frozen
//! renderer binary and its sampling entry points are unchanged.

use super::{Result, audit as proof, empty, pose, require, tape};
use crate::{HULL, OPAQUE, describe, fixture};
use bootstarp_render::OffscreenDevice;
use glam::IVec3;
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    sync::{Arc, mpsc},
    time::{Duration, Instant},
};
use voxel::ModelVersion;
use voxel_render::gpu::{
    e2_m1::{
        DirectBatch, EditOptions, EditRecord, Engine, Resident, StoreConfig, authority_node16,
    },
    e2_resolve::{EdgeTable, Expansion, Frame, Renderer},
    tree64_pool::{GpuTree, PoolConfig},
};

#[allow(dead_code)]
#[path = "../../e2_tree64_m0/timing.rs"]
mod timing;

const WARM: usize = 8;
const N: usize = 24;
const BOOT_WARM: usize = 2;
const BOOT_N: usize = 8;
const ARMS: [&str; 2] = ["raw", "summary"];
// The shared M0 module also exposes a pipelined probe (unused here).
// Its containing module supplies this bound; the update study is single-flight.
const IN_FLIGHT: usize = 1;

#[derive(Clone, Copy)]
pub(crate) enum Mode {
    Audit,
    Boot,
    Device,
    Queryless,
}

fn order(desc: bool) -> [usize; 2] {
    if desc { [1, 0] } else { [0, 1] }
}

fn csv(dir: &Path, file: &str, header: &str) -> Result<BufWriter<File>> {
    let mut w = BufWriter::new(File::create_new(dir.join(file))?);
    writeln!(w, "{header}")?;
    Ok(w)
}

struct Trial<'a> {
    id: &'static str,
    from: Arc<ModelVersion>,
    to: Arc<ModelVersion>,
    writes: usize,
    expected: [usize; 3], // dirty Brick4, full dispatched Chunk8, rebuilt Node16
    hull: Option<&'a fixture::Case>,
}

impl Trial<'_> {
    fn config(&self) -> (PoolConfig, StoreConfig) {
        if self.hull.is_some() {
            (HULL, StoreConfig::SHIP)
        } else {
            (tape::TREE, tape::STORE)
        }
    }

    fn load(&self, e: &Engine, source: &Arc<ModelVersion>) -> Result<Resident> {
        let (tree, store) = self.config();
        Ok(Resident::load(e, source.clone(), tree, store, OPAQUE)?.0)
    }

    fn edit(
        &self,
        e: &Engine,
        r: &mut Resident,
        stamps: Option<(&wgpu::QuerySet, u32)>,
        audit: bool,
        ready: Instant,
    ) -> Result<EditRecord> {
        require(
            r.revision() == self.from.version(),
            "update did not start at its frozen old revision",
        )?;
        let x = r
            .edit(
                e,
                self.to.clone(),
                EditOptions {
                    ready,
                    stamps,
                    audit,
                },
            )?
            .ok_or("R4 expected a real joint edit")?;
        require(
            x.faults == 0
                && x.revision == self.to.version()
                && x.scatter_dispatches == 1
                && [
                    x.dirty_bricks,
                    x.dirty.dispatched_chunks(),
                    x.dirty.node16.len(),
                ] == self.expected,
            format_args!("{} diverged from audited work: {x:?}", self.id),
        )?;
        Ok(x)
    }
}

fn trials(f: &fixture::Fixture) -> Result<Vec<Trial<'_>>> {
    let old = f
        .cases
        .iter()
        .find(|c| c.id == "hull-panel-old")
        .ok_or("missing old 377")?;
    let new = f
        .cases
        .iter()
        .find(|c| c.id == "hull-panel-new")
        .ok_or("missing new 377")?;
    let state = new.edit.as_ref().ok_or("missing 377 tape")?;
    require(
        !state.before
            && state.writes.len() == 162
            && old.snapshots[1].version() == state.old_version
            && new.snapshots[1].version() == state.new_version,
        "377 tape changed",
    )?;
    let mut v = vec![Trial {
        id: "hull-377",
        from: old.snapshots[1].clone(),
        to: new.snapshots[1].clone(),
        writes: state.writes.len(),
        expected: [27, 360, 45],
        hull: Some(new),
    }];
    let tape = tape::revisions()?;
    for (i, (id, expected)) in [
        ("recolor-0-255", [5, 48, 6]),
        ("uniform-to-mixed", [1, 32, 4]),
        ("mixed-to-uniform", [1, 32, 4]),
        ("slope-recolor", [1, 32, 4]),
    ]
    .into_iter()
    .enumerate()
    {
        v.push(Trial {
            id,
            from: tape[i].source.clone(),
            to: tape[i + 1].source.clone(),
            writes: tape[i + 1].color_only_cells,
            expected,
            hull: None,
        });
    }
    Ok(v)
}

fn boot(f: &fixture::Fixture, e: [&Engine; 2], dir: &Path, desc: bool) -> Result<()> {
    let mut w = csv(
        dir,
        "boot.csv",
        "fixture,arm,sample,revision,node16,chunks,tiles,tree_wall_ns,mesh_store_wall_ns,resident_wall_ns",
    )?;
    let inputs = [
        ("island", PoolConfig::ISLAND, StoreConfig::ISLAND),
        ("ship", HULL, StoreConfig::SHIP),
    ];
    for i in order(desc) {
        let (id, pool, store) = inputs[i];
        let model = &f.initial[i];
        for arm in order(desc) {
            for j in 0..BOOT_WARM + BOOT_N {
                let start = Instant::now();
                let (root, _) = e[arm].load_tree(model.clone(), pool)?;
                let tree_wall = start.elapsed();
                let (r, mesh) = Resident::from_tree(e[arm], root, model, store, OPAQUE)?;
                let full = start.elapsed();
                require(
                    r.revision() == model.version()
                        && mesh.node16 > 0
                        && mesh.chunks == 8 * mesh.node16,
                    "unexpected boot revision/geometry count",
                )?;
                if j >= BOOT_WARM {
                    writeln!(
                        w,
                        "{id},{},{},{},{},{},{},{},{},{}",
                        ARMS[arm],
                        j - BOOT_WARM,
                        r.revision(),
                        mesh.node16,
                        mesh.chunks,
                        mesh.tiles,
                        tree_wall.as_nanos(),
                        mesh.mesh_time.as_nanos(),
                        full.as_nanos()
                    )?;
                }
            }
            w.flush()?;
        }
    }
    Ok(())
}

fn chunks(keys: &[[i32; 3]]) -> Vec<[i32; 3]> {
    keys.iter()
        .flat_map(|&node| {
            (0..8).map(move |i| {
                (IVec3::from_array(node) * 2 + IVec3::new(i & 1, i >> 1 & 1, i >> 2)).to_array()
            })
        })
        .collect()
}

fn ticks(
    w: &mut impl Write,
    ts: Option<&[u64]>,
    period_ns: f64,
    i: usize,
    prev: &mut u64,
) -> Result<bool> {
    let Some(ts) = ts else {
        write!(w, ",,,,,queryless")?;
        return Ok(true);
    };
    let (lo, hi) = (ts[2 * i], ts[2 * i + 1]);
    let ok = lo != 0 && lo < hi && hi != u64::MAX && *prev <= lo;
    let ns = if ok {
        format!("{}", (hi - lo) as f64 * period_ns)
    } else {
        String::new()
    };
    write!(
        w,
        ",{lo},{hi},{period_ns},{ns},{}",
        if ok { "ok" } else { "invalid" }
    )?;
    *prev = hi;
    Ok(ok)
}

fn producer(
    g: &OffscreenDevice,
    e: &Engine,
    id: &str,
    arm: usize,
    root: &GpuTree,
    keys: &[[i32; 3]],
    desc: bool,
    w: &mut impl Write,
) -> Result<()> {
    let xyz = chunks(keys);
    let b: DirectBatch = e.prepare(root, &xyz, &OPAQUE)?;
    let mut setup = e.encoder("R4 untimed initial real Gather and Mesh");
    e.encode(&mut setup, &b);
    e.encode_gather_marker(&mut setup, &b);
    e.marker(&mut setup, &b, None);
    e.run(setup)?;
    let baseline = e.census(&b)?;
    require(
        baseline.0.faults == 0 && baseline.0.quads + baseline.0.slopes > 0,
        format_args!("{id}: producer fixture did not emit valid geometry"),
    )?;
    for stage in order(desc) {
        let label = ["gather", "mesh"][stage];
        let timeline = timing::Timeline::new(g, 2 * N as u32)?;
        let mut last = None;
        for i in 0..WARM + N {
            let mut enc = e.encoder("R4 isolated Gather or Mesh with actual consumers");
            let start = i
                .checked_sub(WARM)
                .map(|j| (&timeline.queries, 2 * j as u32));
            e.marker(&mut enc, &b, start);
            if stage == 0 {
                e.encode_gather(&mut enc, &b);
                e.encode_gather_marker(&mut enc, &b);
            } else {
                e.encode_mesh(&mut enc, &b);
            }
            e.marker(&mut enc, &b, start.map(|(q, j)| (q, j + 1)));
            let sub = g
                .queue
                .submit([enc.finish()])
                .ok_or("R4 isolated producer submission failed")?;
            timing::wait(g, sub.clone())?;
            last = Some(sub);
        }
        let ts = timeline.read(g, last.ok_or("missing R4 producer sample")?)?;
        require(
            e.census(&b)? == baseline,
            format_args!("{id} {label}: producer changed its mesh"),
        )?;
        let mut valid = true;
        let mut prev = 0;
        for i in 0..N {
            write!(
                w,
                "{id},{},{label},{i},{},{},{},{},{},{:08x}",
                ARMS[arm],
                root.revision(),
                keys.len(),
                xyz.len(),
                baseline.0.quads,
                baseline.0.slopes,
                baseline.1
            )?;
            valid &= ticks(w, Some(&ts), timeline.period_ns, i, &mut prev)?;
            writeln!(w)?;
        }
        w.flush()?;
        require(valid, format_args!("invalid {id}/{label} device bracket"))?;
    }
    Ok(())
}

struct Peer {
    r: Resident,
    edges: EdgeTable,
}

fn peer(e: &Engine, r: &Renderer, c: &Trial<'_>) -> Result<Peer> {
    let (other, s) = if let Some(h) = c.hull {
        crate::boot(e, h.snapshots[0].clone(), true)?
    } else {
        empty(e)?
    };
    let edges = r.edges(&other, &s)?;
    Ok(Peer { r: other, edges })
}

fn frame<'a>(
    r: &'a Renderer,
    a: &'a Resident,
    b: &'a Peer,
    e: &Engine,
    c: &Trial<'_>,
    arm: usize,
) -> Result<Frame<'a>> {
    let s = a.snapshot(e)?;
    let edges = r.edges(a, &s)?;
    let (camera, res, es, poses) = if let Some(h) = c.hull {
        (
            crate::camera(h.camera),
            [&b.r, a],
            [&b.edges, &edges],
            h.poses,
        )
    } else {
        (
            tape::View::Bottom.camera(),
            [a, &b.r],
            [&edges, &b.edges],
            [pose()?; 2],
        )
    };
    Ok(if arm == 0 {
        r.prepare(camera, res, poses, es, Expansion::B, false)?
    } else {
        r.prepare_r4(camera, res, poses, es, false)?
    })
}

#[derive(Default)]
struct First {
    prepare: Duration,
    encode: Duration,
    submit_call: Duration,
    return_to_callback: Duration,
    ready_to_callback: Duration,
}

fn first<'a>(
    g: &OffscreenDevice,
    make: impl FnOnce() -> Result<Frame<'a>>,
    ready: Instant,
    verify_marker: bool,
) -> Result<First> {
    let from = Instant::now();
    let f = make()?;
    let prep = Instant::now();
    let mut enc = g.device.create_command_encoder(&Default::default());
    f.encode_joint(&mut enc);
    f.encode_marker(&mut enc, None);
    let cb = enc.finish();
    let start = Instant::now();
    let ticket = g.queue.submit([cb]);
    let returned = Instant::now();
    let ticket = ticket.ok_or("R4 update first frame submission failed")?;
    let (tx, rx) = mpsc::channel();
    g.queue.on_submitted_work_done(move || {
        let _ = tx.send(Instant::now());
    });
    timing::wait(g, ticket)?;
    let callback = rx.recv_timeout(Duration::from_secs(30))?;
    require(callback >= returned, "frame callback preceded registration")?;
    if verify_marker {
        println!(
            "r4 update first_frame_marker={:08x}",
            f.check_marker(&g.queue)?
        );
    }
    Ok(First {
        prepare: prep - from,
        encode: start - prep,
        submit_call: returned - start,
        return_to_callback: callback - returned,
        ready_to_callback: callback - ready,
    })
}

fn verified_updates(
    g: &OffscreenDevice,
    e: [&Engine; 2],
    renderer: &Renderer,
    trials: &[Trial<'_>],
    out: &Path,
) -> Result<()> {
    let mut w = csv(
        out,
        "verified.csv",
        "fixture,arm,from,to,writes,quads_mixed,words,extra_backing_bytes",
    )?;
    for c in trials {
        let mut ref_s = None;
        let mut ref_f = None;
        for arm in 0..2 {
            let mut a = c.load(e[arm], &c.from)?;
            let before = a.snapshot(e[arm])?;
            let x = c.edit(e[arm], &mut a, None, true, Instant::now())?;
            let after = a.snapshot(e[arm])?;
            proof::verify_receipt(&x, a.logical_keys(), &before, &after)?;
            after.same_semantics(&c.load(e[arm], &c.to)?.snapshot(e[arm])?)?;
            let mixed = if arm == 1 {
                proof::verify_published(&a, &after, &c.to)?.mixed_quad
            } else {
                a.tree().audit(&c.to)?;
                0
            };
            if c.hull.is_none() {
                proof::same_geometry(&before, &after)?;
            }
            let b = peer(e[arm], renderer, c)?;
            let f = frame(renderer, &a, &b, e[arm], c, arm)?;
            crate::render(g, &f)?;
            let cap = proof::Capture {
                list: f.draw_list(&g.queue)?,
                image: f.read(&g.queue)?,
            };
            require(
                cap.image.source.is_none(),
                "update production frame wrote diagnostics",
            )?;
            if let (Some(s), Some(f)) = (&ref_s, &ref_f) {
                proof::same_geometry(s, &after)?;
                proof::same_pixels(f, &cap)?;
                require(s.usage == after.usage, "extra backing for Summary")?;
            }
            writeln!(
                w,
                "{},{},{},{},{},{},{},0",
                c.id,
                ARMS[arm],
                c.from.version(),
                c.to.version(),
                c.writes,
                mixed,
                after.slots.values().map(|s| s.words.len()).sum::<usize>()
            )?;
            ref_s = Some(after);
            ref_f = Some(cap);
            w.flush()?;
        }
    }
    println!("run end r4_update_audit=pass");
    Ok(())
}

fn edit_samples(
    g: &OffscreenDevice,
    engines: [&Engine; 2],
    renderer: &Renderer,
    trials: &[Trial<'_>],
    out: &Path,
    desc: bool,
    device: bool,
) -> Result<()> {
    let mut w = csv(
        out,
        "edit.csv",
        concat!(
            "fixture,arm,sample,from,to,frame,writes,dirty_bricks,chunks,node16,",
            "scatter,ingress,scratch,reclaimed,ready_submit_ns,submit_callback_ns,submit_confirm_ns,",
            "first_prepare_ns,first_encode_ns,first_submit_ns,first_return_callback_ns,ready_first_callback_ns,",
            "t0,t1,period_ns,gpu_ns,stamp_status"
        ),
    )?;
    for c in trials {
        for arm in order(desc) {
            let e = engines[arm];
            let timeline = device
                .then(|| timing::Timeline::new(g, 2 * N as u32))
                .transpose()?;
            let peer = (!device).then(|| peer(e, renderer, c)).transpose()?;
            let mut rows = Vec::with_capacity(N);
            for j in 0..WARM + N {
                let mut r = c.load(e, &c.from)?;
                let ready = Instant::now();
                let stamps = timeline
                    .as_ref()
                    .zip(j.checked_sub(WARM))
                    .map(|(t, i)| (&t.queries, (2 * i) as u32));
                let x = c.edit(e, &mut r, stamps, false, ready)?;
                let first = peer
                    .as_ref()
                    .map(|p| {
                        first(
                            g,
                            || frame(renderer, &r, p, e, c, arm),
                            ready,
                            j == WARM + N - 1,
                        )
                    })
                    .transpose()?;
                if j >= WARM {
                    rows.push((x, first));
                }
            }
            let ts = timeline
                .as_ref()
                .map(|t| t.read(g, rows.last().unwrap().0.ticket.index.clone()))
                .transpose()?;
            let mut prev = 0;
            let mut valid = true;
            for (i, (x, first)) in rows.iter().enumerate() {
                write!(
                    w,
                    "{},{},{i},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                    c.id,
                    ARMS[arm],
                    c.from.version(),
                    x.revision,
                    x.frame,
                    c.writes,
                    x.dirty_bricks,
                    x.dirty.dispatched_chunks(),
                    x.dirty.node16.len(),
                    x.scatter_dispatches,
                    x.tree_ingress,
                    x.mesh_scratch_bytes,
                    x.reclaimed_groups,
                    x.ready_to_submit.as_nanos(),
                    x.submit_to_callback.as_nanos(),
                    x.submit_to_confirm.as_nanos()
                )?;
                if let Some(f) = first {
                    write!(
                        w,
                        ",{},{},{},{},{}",
                        f.prepare.as_nanos(),
                        f.encode.as_nanos(),
                        f.submit_call.as_nanos(),
                        f.return_to_callback.as_nanos(),
                        f.ready_to_callback.as_nanos()
                    )?;
                } else {
                    write!(w, ",,,,,")?;
                }
                valid &= ticks(
                    &mut w,
                    ts.as_deref(),
                    timeline.as_ref().map_or(0., |t| t.period_ns),
                    i,
                    &mut prev,
                )?;
                writeln!(w)?;
            }
            w.flush()?;
            require(
                valid,
                format_args!("invalid transaction device bracket: {} {}", c.id, ARMS[arm]),
            )?;
        }
    }
    Ok(())
}

pub(super) fn run(
    g: &OffscreenDevice,
    e: [&Engine; 2],
    r: &Renderer,
    out: &Path,
    desc: bool,
    mode: Mode,
) -> Result<()> {
    fs::create_dir(out)?;
    let f = fixture::load()?;
    describe(&f);
    println!(
        "r4 update order={} samples={}+{} boot={}+{}",
        if desc { "desc" } else { "asc" },
        WARM,
        N,
        BOOT_WARM,
        BOOT_N
    );
    if matches!(mode, Mode::Boot) {
        return boot(&f, e, out, desc);
    }
    let mut cases = trials(&f)?;
    if desc {
        cases.reverse();
    }
    if matches!(mode, Mode::Audit) {
        return verified_updates(g, e, r, &cases, out);
    }
    let device = matches!(mode, Mode::Device);
    if device {
        let mut w = csv(
            out,
            "producer.csv",
            "fixture,arm,stage,sample,revision,node16,chunks,quads,slopes,mesh_digest,t0,t1,period_ns,gpu_ns,stamp_status",
        )?;
        let init = [
            ("island-first-256", PoolConfig::ISLAND),
            ("ship-initial", HULL),
        ];
        for i in order(desc) {
            let model = &f.initial[i];
            let keys = authority_node16(model);
            for arm in order(desc) {
                let (root, _) = e[arm].load_tree(model.clone(), init[i].1)?;
                producer(
                    g,
                    e[arm],
                    init[i].0,
                    arm,
                    &root,
                    &keys[..keys.len().min(256)],
                    desc,
                    &mut w,
                )?;
            }
        }
        for c in &cases {
            for arm in order(desc) {
                let mut a = c.load(e[arm], &c.from)?;
                let x = c.edit(e[arm], &mut a, None, false, Instant::now())?;
                producer(
                    g,
                    e[arm],
                    c.id,
                    arm,
                    a.tree(),
                    &x.dirty.node16,
                    desc,
                    &mut w,
                )?;
            }
        }
    }
    edit_samples(g, e, r, &cases, out, desc, device)?;
    println!("run end r4_update_sampling=complete");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn update_keeps_raw_ticks_and_has_a_queryless_shape() {
        let mut out = Vec::new();
        let mut prev = 0;
        assert!(ticks(&mut out, Some(&[2, 7, 6, 9]), 4., 0, &mut prev).unwrap());
        assert_eq!(out, b",2,7,4,20,ok");
        out.clear();
        assert!(!ticks(&mut out, Some(&[2, 7, 6, 9]), 4., 1, &mut prev).unwrap());
        assert_eq!(out, b",6,9,4,,invalid");
        out.clear();
        assert!(ticks(&mut out, None, 0., 0, &mut prev).unwrap());
        assert_eq!(out, b",,,,,queryless");
    }

    #[test]
    fn update_direct_batches_cover_all_octants_in_m1_order() {
        assert_eq!(
            chunks(&[[-1, 0, 2]]),
            [
                [-2, 0, 4],
                [-1, 0, 4],
                [-2, 1, 4],
                [-1, 1, 4],
                [-2, 0, 5],
                [-1, 0, 5],
                [-2, 1, 5],
                [-1, 1, 5],
            ]
        );
    }
}
