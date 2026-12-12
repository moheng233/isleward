//! Opt-in R2 census on the frozen B prefix/winners, plus a separate non-timed
//! GPU candidate capture. Host-assisted upload is never performance evidence.
#[path = "r2/catalog.rs"]
mod catalog;
#[path = "r2/reference.rs"]
mod reference;

use crate::{Result, boot, camera, fixture, render};
use bootstarp_render::{OffscreenDevice, conf::GraphicsOptions};
use catalog::{Bound, CONFIGS, Catalog};
use reference::{Baseline, Counts, KINDS, POLICIES, Reference, RowKey, STAGES};
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};
use voxel_render::gpu::{
    e2_m1::{DirtySet, EditOptions, Engine, Resident, Snapshot},
    e2_resolve::{
        DrawList, EdgeTable, Expansion, FrameImage, KIND_SLOPE, ORDINAL, Primitive, Renderer, SKY,
        decode_map, r2, r2_probe,
    },
};

const POLICIES_CPU: [r2::Policy; 3] = [
    r2::Policy::Demand,
    r2::Policy::ForceSharedCross8,
    r2::Policy::ForceAnyBoundary8,
];
const BASIS: u64 = 0xcbf2_9ce4_8422_2325;

fn byte(hash: u64, byte: u8) -> u64 {
    (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
}

fn fnv(words: impl IntoIterator<Item = u32>) -> u64 {
    words
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .fold(BASIS, byte)
}

fn open(dir: &Path, name: &str, columns: &str) -> Result<BufWriter<File>> {
    let mut w = BufWriter::new(File::create(dir.join(name))?);
    writeln!(w, "{columns}")?;
    Ok(w)
}

struct Output {
    frames: BufWriter<File>,
    emitted: BufWriter<File>,
    index: BufWriter<File>,
    edit: BufWriter<File>,
    owners: BufWriter<File>,
}

impl Output {
    fn new(path: &Path) -> Result<Self> {
        Ok(Self {
            frames: open(
                path,
                "census-frames.csv",
                "case,fixture_hash,extent_x,extent_y,b_prefix,b_island,b_hull,b_fixed_vertices,b_hits,b_frame_fnv64,b_image_fnv64,frozen_match",
            )?,
            emitted: open(
                path,
                "census-emitted.csv",
                concat!(
                    "case,fixture_hash,entity,revision,stage,kind,policy,primitives,perimeter_edges,base_emitted,emitted,extra_emitted,",
                    "split_primitives,split_edges,interior_sites,b_pixels_on_split,stream_fnv64,r0_predicted_total,r0_predicted_extra,exact_match",
                ),
            )?,
            index: open(
                path,
                "census-index.csv",
                concat!(
                    "build_source,entity,revision,policy,chunks,primitives,indexed_line_bands,indexed_axis_edges,index_edge_payload_bytes,",
                    "dense_mask_payload_bytes,nonzero_mask_payload_bytes,split_primitives,split_edges,interior_sites,cpu_full_index_build_ns",
                ),
            )?,
            edit: open(
                path,
                "census-edit-377.csv",
                concat!(
                    "entity,old_revision,new_revision,policy,batch_writes,m1_required_chunks,m1_dispatched_chunks,",
                    "published_changed_owners_audit,published_diff_audit_ns,submitted_with_geometry,update_list_prepare_ns,",
                    "old_new_lines,live_edges_rechecked,scanned_owners,base_primitives_changed,surviving_masks_changed,",
                    "dirty_owners,mask_only_owners_outside_face_required,mask_only_owners_outside_m1_dispatch,",
                    "cpu_replace_chunks_ns,full_verified_primitives,full_verified_emitted_triangles,exact_match",
                ),
            )?,
            owners: open(
                path,
                "census-edit-377-owners.csv",
                concat!(
                    "old_revision,new_revision,policy,chunk_x,chunk_y,chunk_z,node_x,node_y,node_z,",
                    "m1_required,m1_dispatched,published_geometry_diff,scanned,surviving_masks_changed,dirty",
                ),
            )?,
        })
    }

    fn flush(&mut self) -> Result<()> {
        for w in [
            &mut self.frames,
            &mut self.emitted,
            &mut self.index,
            &mut self.edit,
            &mut self.owners,
        ] {
            w.flush()?;
        }
        Ok(())
    }
}

struct Plans {
    cat: Catalog,
    index: [r2::EdgeIndex; 3],
}

impl Plans {
    fn build(cat: Catalog, tag: &str, out: &mut Output) -> Result<Self> {
        let chunks: Vec<_> = cat.chunks().collect();
        let mut indices = Vec::with_capacity(3);
        for (p, policy) in POLICIES_CPU.into_iter().enumerate() {
            let start = Instant::now();
            let idx = r2::EdgeIndex::from_chunks(policy, &chunks)?;
            let elapsed = start.elapsed().as_nanos();
            let s = idx.stats();
            if s.primitives != cat.published.len() {
                return Err("R2 index lost published geometry".into());
            }
            writeln!(
                out.index,
                "{tag},{},{},{},{},{},{},{},{},{},{},{},{},{},{elapsed}",
                cat.entity,
                cat.revision,
                POLICIES[p],
                s.chunks,
                s.primitives,
                s.lines,
                s.axis_edges,
                s.axis_edge_bytes,
                4 * s.primitives,
                4 * s.split_primitives,
                s.split_primitives,
                s.split_edges,
                s.interior_sites,
            )?;
            indices.push(idx);
        }
        let index = indices.try_into().ok().ok_or("missing R2 policy index")?;
        Ok(Self { cat, index })
    }
}

/// One same-generation demand index per entity for all static repeats or all
/// 17 cameras of a case. The dedicated census separately verifies incremental
/// index publication against a full build at frame 377 (revision 126 → 127).
pub(crate) struct GpuCase<'a> {
    probe: &'a r2_probe::Probe<'a>,
    catalogs: [Catalog; 2],
    indices: [r2::EdgeIndex; 2],
}

impl<'a> GpuCase<'a> {
    pub fn new(s: &crate::audit::Scene<'_>, probe: &'a r2_probe::Probe<'a>) -> Result<Self> {
        let catalogs = [Catalog::read(0, s.snap[0])?, Catalog::read(1, s.snap[1])?];
        let build = |i: usize| -> Result<r2::EdgeIndex> {
            let catalog = &catalogs[i];
            let chunks = catalog.chunks().collect::<Vec<_>>();
            let index = r2::EdgeIndex::from_chunks(r2::Policy::Demand, &chunks)?;
            if index.stats().primitives != s.edges[i].primitive_count {
                return Err("R2 GPU audit index lost or added a published primitive".into());
            }
            Ok(index)
        };
        let indices = [build(0)?, build(1)?];
        Ok(Self {
            probe,
            catalogs,
            indices,
        })
    }

    pub fn capture(
        &self,
        s: &crate::audit::Scene<'_>,
        camera: crate::Camera,
        diagnostic: bool,
    ) -> Result<r2_probe::Capture> {
        if self
            .catalogs
            .iter()
            .zip(s.snap)
            .any(|(c, snap)| c.revision != snap.revision)
        {
            return Err("R2 GPU audit catalog is from another publication".into());
        }
        let c = self.probe.capture(
            &s.g.queue,
            r2_probe::Input {
                camera,
                residents: s.res,
                snapshots: s.snap,
                poses: s.case.poses,
                edges: s.edges,
                diagnostic,
            },
            |p| -> Result<r2::Triangulation> {
                let e = p.entity as usize;
                let (_, b) = self.catalogs[e].bind(p)?;
                self.indices[e]
                    .triangulation(b.key)
                    .ok_or_else(|| "R2 demand plan missing bound ordinal".into())
            },
        )?;
        println!(
            "r2 stream case={} diagnostic={diagnostic} eye={:?} parent={:?} base={:?} emitted={:?} split={:?} verified_vertices={} mask_bytes={} token_bytes={} gpu_vertex_fnv64={:016x} non_timed=true",
            s.case.id,
            camera.eye,
            [c.list.header[1], c.list.header[5]],
            c.stream.base_triangles,
            c.stream.triangles,
            c.stream.split_primitives,
            c.stream.vertices_verified,
            c.stream.mask_bytes,
            c.stream.token_bytes,
            c.stream.gpu_vertex_fnv64,
        );
        Ok(c)
    }
}

#[derive(Clone, Copy)]
struct Measured {
    base: u64,
    emitted: u64,
    edges: u64,
    sites: u64,
    digest: u64,
}

fn measure(bound: Bound, plan: r2::Triangulation, ordinal: usize) -> Result<Measured> {
    let ordinal = u32::try_from(ordinal)?;
    let mut emitted = 0;
    let mut digest = BASIS;
    for (token, vertices) in plan
        .tagged(ordinal)
        .ok_or("R2 27+5 token prefix capacity exceeded")?
    {
        if token.ordinal() != ordinal || u64::from(token.local()) != emitted {
            return Err("R2 altered base ordinal or has a local triangle gap".into());
        }
        emitted += 1;
        for b in token
            .word()
            .to_le_bytes()
            .into_iter()
            .chain(vertices.into_iter().flatten())
        {
            digest = byte(digest, b);
        }
    }
    let bits = plan.masks().0;
    Ok(Measured {
        base: bound.base()?.triangles().count() as u64,
        emitted,
        edges: bits.into_iter().filter(|&m| m != 0).count() as u64,
        sites: bits.into_iter().map(|m| u64::from(m.count_ones())).sum(),
        digest,
    })
}

#[derive(Clone, Copy)]
struct Tally {
    counts: Counts,
    hash: u64,
}

impl Tally {
    fn new(winner: bool) -> Self {
        Self {
            counts: Counts {
                pixels_on_split: winner.then_some(0),
                ..Counts::default()
            },
            hash: BASIS,
        }
    }

    fn add(&mut self, measured: Measured, slope: bool, pixels: u64) {
        let c = &mut self.counts;
        c.primitives += 1;
        c.perimeter_edges += if slope { 3 } else { 4 };
        c.base += measured.base;
        c.total += measured.emitted;
        c.split_primitives += u64::from(measured.edges != 0);
        c.split_edges += measured.edges;
        c.interior_sites += measured.sites;
        if let Some(p) = &mut c.pixels_on_split {
            *p += if measured.edges != 0 { pixels } else { 0 };
        }
        self.hash = measured
            .digest
            .to_le_bytes()
            .into_iter()
            .fold(self.hash, byte);
    }
}

fn b_frame(
    case: &fixture::Case,
    list: &DrawList,
    prefix: &[Primitive],
    image: &FrameImage,
) -> Result<(Baseline, Vec<u64>)> {
    let source = image.source.as_ref().ok_or("missing B diagnostic source")?;
    let extent = [image.width.into(), image.height.into()];
    let screen = u64::from(image.width) * u64::from(image.height);
    let n = usize::try_from(screen)?;
    if extent != [case.camera.width.into(), case.camera.height.into()]
        || [
            image.vis.len(),
            image.depth.len(),
            image.resolved.len(),
            source.len(),
        ] != [n; 4]
    {
        return Err("unexpected B frame dimensions".into());
    }
    let mut b = Baseline {
        fixture_hash: case.hash,
        extent,
        screen,
        prefix: [
            list.header[1].into(),
            list.header[5].into(),
            (prefix.len() as u64),
        ],
        draw_vertices: u64::from(list.header[0]) * u64::from(list.header[1])
            + u64::from(list.header[4]) * u64::from(list.header[5]),
        frame_hash: fnv(list.entries.iter().flatten().copied()),
        output_hash: fnv(image
            .vis
            .iter()
            .chain(&image.depth)
            .chain(&image.resolved)
            .copied()),
        ..Baseline::default()
    };
    let mut wins = vec![0; prefix.len()];
    for (i, &id) in image.vis.iter().enumerate() {
        if id == SKY {
            if image.depth[i] != 0 || image.resolved[i] != SKY || source[i] != [0; 4] {
                return Err(format!("B background changed at {}:{i}", case.id).into());
            }
            b.sky += 1;
            continue;
        }
        let ord = (id & ORDINAL) as usize;
        let p = prefix
            .get(ord)
            .ok_or("B winner is outside the actual prefix")?;
        let e = p.entity as usize;
        let src_path = (source[i][3] as u32 >> 16) as usize;
        let out = image.resolved[i];
        let z = f32::from_bits(image.depth[i]);
        if id >> 31 != 0
            || p.slope != (id & KIND_SLOPE != 0)
            || e >= 2
            || out >> 16 != e as u32
            || !(z > 0.0 && z <= 1.0)
            || src_path >= 3
        {
            return Err(format!("invalid B hit at {}:{i}", case.id).into());
        }
        wins[ord] += 1;
        b.hits[0] += 1;
        b.hits[1 + e] += 1;
        b.hits_by_kind[usize::from(p.slope)] += 1;
        b.lookup[src_path] += 1;
        b.zero_material += u64::from(out as u8 == 0);
    }
    Ok((b, wins))
}

fn census(
    case: &fixture::Case,
    env: &crate::audit::Scene<'_>,
    plans: [&Plans; 2],
    refs: &mut Reference,
    out: &mut Output,
) -> Result<()> {
    let frame = env.r.prepare(
        camera(case.camera),
        env.res,
        case.poses,
        env.edges,
        Expansion::B,
        true,
    )?;
    render(env.g, &frame)?;
    let list = frame.draw_list(&env.g.queue)?;
    let prefix = decode_map(CONFIGS, env.snap, &list.header, &list.entries)?;
    let image = frame.read(&env.g.queue)?;
    let (b, wins) = b_frame(case, &list, &prefix, &image)?;
    refs.frame(case.id, b)?;
    drop(image);
    writeln!(
        out.frames,
        "{},{:016x},{},{},{},{},{},{},{},{:016x},{:016x},true",
        case.id,
        case.hash,
        b.extent[0],
        b.extent[1],
        b.prefix[2],
        b.prefix[0],
        b.prefix[1],
        b.draw_vertices,
        b.hits[0],
        b.frame_hash,
        b.output_hash,
    )?;

    let mut seen = plans.map(|p| vec![false; p.cat.published.len()]);
    for (e, p) in plans.iter().enumerate() {
        if p.cat.revision != env.snap[e].revision
            || p.cat.revision != case.snapshots[e].version()
            || p.cat.published.len() != env.edges[e].primitive_count
        {
            return Err("R2 census did not bind to the same published geometry as B".into());
        }
    }
    let mut actual_prefix = Vec::with_capacity(prefix.len());
    for p in prefix {
        let e = p.entity as usize;
        let (i, bound) = plans[e].cat.bind(p)?;
        if std::mem::replace(&mut seen[e][i], true) {
            return Err(format!("duplicate ordinal geometry in {}: {p:?}", case.id).into());
        }
        actual_prefix.push(bound);
    }

    for (policy, &policy_label) in POLICIES.iter().enumerate() {
        let mut tally: [[[Tally; 2]; 2]; 3] =
            std::array::from_fn(|stage| [[Tally::new(stage == 2); 2]; 2]);
        for (entity, p) in plans.iter().enumerate() {
            for (i, &bound) in p.cat.published.iter().enumerate() {
                let plan = p.index[policy]
                    .triangulation(bound.key)
                    .ok_or("missing published plan")?;
                let m = measure(bound, plan, i)?;
                let slope = bound.published.slope;
                tally[0][entity][usize::from(slope)].add(m, slope, 0);
            }
        }
        let mut emitted = 0u64;
        for (ordinal, (&bound, pixels)) in
            actual_prefix.iter().zip(wins.iter().copied()).enumerate()
        {
            let entity = bound.published.entity as usize;
            let plan = plans[entity].index[policy]
                .triangulation(bound.key)
                .ok_or("missing live prefix plan")?;
            let m = measure(bound, plan, ordinal)?;
            let slope = bound.published.slope;
            tally[1][entity][usize::from(slope)].add(m, slope, 0);
            emitted += m.emitted;
            if pixels != 0 {
                tally[2][entity][usize::from(slope)].add(m, slope, pixels);
            }
        }
        if r2::sparse_vertex_count(actual_prefix.len(), emitted).is_none() {
            return Err("R2 actual prefix does not fit its draw argument capacity".into());
        }
        for (stage, stage_label) in STAGES.into_iter().enumerate() {
            for (entity, p) in plans.iter().enumerate() {
                let revision = p.cat.revision;
                for (kind, kind_label) in KINDS.into_iter().enumerate() {
                    let t = tally[stage][entity][kind];
                    let c = t.counts;
                    let r0 = refs.split(
                        RowKey {
                            case: case.id,
                            entity,
                            revision,
                            stage,
                            kind,
                            policy,
                        },
                        c,
                    )?;
                    writeln!(
                        out.emitted,
                        "{},{:016x},{entity},{revision},{stage_label},{kind_label},{policy_label},{},{},{},{},{},{},{},{},{},{:016x},{},{},true",
                        case.id,
                        case.hash,
                        c.primitives,
                        c.perimeter_edges,
                        c.base,
                        c.total,
                        c.total - c.base,
                        c.split_primitives,
                        c.split_edges,
                        c.interior_sites,
                        c.pixels_on_split
                            .map_or_else(String::new, |p| p.to_string()),
                        t.hash,
                        r0.total,
                        r0.total - r0.base,
                    )?;
                }
            }
        }
    }
    println!(
        "r2 case={} fixture={:016x} b_prefix={} cpu_3way=exact_r0",
        case.id,
        case.hash,
        actual_prefix.len()
    );
    out.flush()
}

fn verify_edit(
    old: &Catalog,
    full: &Catalog,
    old_index: &r2::EdgeIndex,
    full_index: &r2::EdgeIndex,
) -> Result<(Vec<r2::PrimitiveKey>, Vec<r2::PrimitiveKey>)> {
    let mut geom = Vec::new();
    let mut masks = Vec::new();
    for b in &old.published {
        let x = old_index
            .triangulation(b.key)
            .ok_or("missing pre-edit key")?;
        match full_index.triangulation(b.key) {
            None => geom.push(b.key),
            Some(y) if x.primitive() != y.primitive() => geom.push(b.key),
            Some(y) if x.masks() != y.masks() => masks.push(b.key),
            _ => {}
        }
    }
    geom.extend(
        full.published
            .iter()
            .map(|p| p.key)
            .filter(|&k| !old.has(k)),
    );
    geom.sort_unstable();
    masks.sort_unstable();
    Ok((geom, masks))
}

fn incremental(
    old: &mut Plans,
    next: Catalog,
    full: &Plans,
    dirty: &DirtySet,
    writes: usize,
    out: &mut Output,
) -> Result<()> {
    let start = Instant::now();
    let dispatched = catalog::dispatched_owners(dirty, next.entity)?;
    let updates: Vec<_> = dispatched.iter().map(|&owner| next.update(owner)).collect();
    let submitted_with_geometry = dispatched
        .iter()
        .filter(|&&owner| old.cat.owner_has_geometry(owner) || next.owner_has_geometry(owner))
        .count();
    let updates_ns = start.elapsed().as_nanos();
    // Entire old/new catalogs are read ONLY to audit coverage of the actual
    // M1 dispatch-derived replacement list. Never charge this to EdgeIndex.
    let start = Instant::now();
    let expected_owner_diff = old.cat.diff_owners(&next);
    let diff_ns = start.elapsed().as_nanos();
    if !expected_owner_diff.is_subset(&dispatched)
        || next.revision != full.cat.revision
        || !next.diff_owners(&full.cat).is_empty()
    {
        return Err(
            "real 377 dispatch does not cover published geometry changes or full rebuild differs"
                .into(),
        );
    }
    let required: BTreeSet<_> = dirty.required_chunks.iter().copied().collect();
    for (p, &policy) in POLICIES.iter().enumerate() {
        let (geom, masks) = verify_edit(&old.cat, &full.cat, &old.index[p], &full.index[p])?;
        let start = Instant::now();
        let edit = old.index[p].replace_chunks(&updates)?;
        let elapsed = start.elapsed().as_nanos();
        let expected_dirty: Vec<_> = geom
            .iter()
            .chain(&masks)
            .map(|k| k.owner)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if edit.geometry_changed != geom
            || edit.masks_changed != masks
            || edit.dirty_owners != expected_dirty
            || old.index[p].stats() != full.index[p].stats()
        {
            return Err(format!(
                "377 {policy} incremental invalidation differs from complete comparison: {edit:?}"
            )
            .into());
        }
        let mut emitted = 0u64;
        for (ordinal, b) in next.published.iter().enumerate() {
            let inc = old.index[p]
                .triangulation(b.key)
                .ok_or("missing incremental key")?;
            let complete = full.index[p]
                .triangulation(b.key)
                .ok_or("missing full-rebuild key")?;
            let ordinal = u32::try_from(ordinal)?;
            if inc != complete
                || !inc
                    .tagged(ordinal)
                    .ok_or("incremental token overflow")?
                    .eq(complete.tagged(ordinal).ok_or("full token overflow")?)
            {
                return Err(
                    format!("377 {policy} incremental stream differs on {:?}", b.key).into(),
                );
            }
            // Count the actual stream, not the perimeter's lower bound.
            for (token, vertices) in inc.tagged(ordinal).ok_or("incremental token overflow")? {
                std::hint::black_box((token, vertices));
                emitted += 1;
            }
        }
        for b in &old.cat.published {
            if !next.has(b.key) && old.index[p].triangulation(b.key).is_some() {
                return Err(format!("retired geometry retained its 377 plan: {:?}", b.key).into());
            }
        }
        let mask_owners: BTreeSet<_> = masks.iter().map(|k| k.owner).collect();
        let mask_only_outside_required = mask_owners
            .iter()
            .filter(|k| !required.contains(&k.at) && !expected_owner_diff.contains(k))
            .count();
        let mask_only_outside_dispatch = mask_owners
            .iter()
            .filter(|k| !dispatched.contains(k) && !expected_owner_diff.contains(k))
            .count();
        let touched: BTreeSet<_> = edit
            .scanned_owners
            .iter()
            .chain(&edit.dirty_owners)
            .copied()
            .collect();
        for owner in touched {
            let [x, y, z] = owner.at;
            let [nx, ny, nz] = owner.at.map(|v| v.div_euclid(2));
            writeln!(
                out.owners,
                "{},{},{policy},{x},{y},{z},{nx},{ny},{nz},{},{},{},{},{},{}",
                old.cat.revision,
                next.revision,
                required.contains(&owner.at),
                dispatched.contains(&owner),
                expected_owner_diff.contains(&owner),
                edit.scanned_owners.binary_search(&owner).is_ok(),
                mask_owners.contains(&owner),
                edit.dirty_owners.binary_search(&owner).is_ok(),
            )?;
        }
        writeln!(
            out.edit,
            "{},{},{},{policy},{writes},{},{},{},{diff_ns},{submitted_with_geometry},{updates_ns},{},{},{},{},{},{},{mask_only_outside_required},{mask_only_outside_dispatch},{elapsed},{},{emitted},true",
            next.entity,
            old.cat.revision,
            next.revision,
            required.len(),
            dispatched.len(),
            expected_owner_diff.len(),
            edit.lines_rechecked,
            edit.live_edges_rechecked,
            edit.scanned_owners.len(),
            geom.len(),
            masks.len(),
            edit.dirty_owners.len(),
            next.published.len(),
        )?;
    }
    old.cat = next;
    Ok(())
}

struct Live {
    resident: Resident,
    snap: Snapshot,
    edges: EdgeTable,
    plans: Plans,
}

fn load(
    e: &Engine,
    r: &Renderer,
    source: &std::sync::Arc<voxel::ModelVersion>,
    entity: usize,
    out: &mut Output,
) -> Result<Live> {
    let (resident, snap) = boot(e, source.clone(), entity == 0)?;
    let edges = r.edges(&resident, &snap)?;
    let plans = Plans::build(Catalog::read(entity, &snap)?, "resident_load", out)?;
    Ok(Live {
        resident,
        snap,
        edges,
        plans,
    })
}

pub fn run(oracle: &Path, out_dir: &Path) -> Result<()> {
    if std::env::var("BOOTSTARP_GPU_BACKEND").as_deref() != Ok("vulkan") || cfg!(debug_assertions) {
        return Err("r2-census requires a release build and scripts/run-with-vulkan.sh".into());
    }
    let fixture = fixture::load()?;
    let mut refs = Reference::read(oracle, &fixture.cases)?;
    fs::create_dir_all(out_dir)?;
    if oracle.canonicalize()? == out_dir.canonicalize()? {
        return Err("R2 output must not be the R0 oracle directory".into());
    }
    let mut out = Output::new(out_dir)?;
    let g = OffscreenDevice::new_blocking(
        GraphicsOptions::strict_vulkan().with_timestamp_queries(false),
    )?;
    g.device
        .set_device_lost_callback(|why, text| eprintln!("R2 census device lost {why:?}: {text}"));
    println!(
        "r2-census device={:?} seed={} tape_sha256={} r2_gpu=false timing_gpu=false oracle={}",
        g.adapter_info,
        fixture::SEED,
        fixture::TAPE_SHA256,
        oracle.display()
    );
    let engine = Engine::new(&g.device, &g.queue)?;
    let renderer = Renderer::new(&g.device)?;
    let island = load(&engine, &renderer, &fixture.initial[0], 0, &mut out)?;
    let mut hull: Option<Live> = None;
    let mut edits = 0;
    for case in &fixture.cases {
        let next = &case.snapshots[1];
        if let Some(edit) = case.edit.as_ref().filter(|e| !e.before) {
            let live = hull
                .as_mut()
                .ok_or("missing actual 377 pre-edit Resident")?;
            if live.resident.revision() != edit.old_version
                || live.plans.cat.revision != edit.old_version
            {
                return Err("unpaired actual 377 Resident/edit generation".into());
            }
            let rec = live
                .resident
                .edit(
                    &engine,
                    next.clone(),
                    EditOptions {
                        ready: Instant::now(),
                        stamps: None,
                        audit: true,
                    },
                )?
                .ok_or("missing 377 M1 transaction")?;
            if rec.revision != edit.new_version || rec.faults != 0 {
                return Err(format!("377 M1 publication failed: {rec:?}").into());
            }
            let snap = live.resident.snapshot(&engine)?;
            let (_, independent) = boot(&engine, next.clone(), false)?;
            snap.same_semantics(&independent)?;
            let full = Plans::build(
                Catalog::read(1, &independent)?,
                "377_full_reference",
                &mut out,
            )?;
            incremental(
                &mut live.plans,
                Catalog::read(1, &snap)?,
                &full,
                &rec.dirty,
                edit.writes.len(),
                &mut out,
            )?;
            live.edges = renderer.edges(&live.resident, &snap)?;
            live.snap = snap;
            edits += 1;
        } else if hull
            .as_ref()
            .is_none_or(|s| s.resident.revision() != next.version())
        {
            hull = Some(load(&engine, &renderer, next, 1, &mut out)?);
        }
        let hull = hull.as_ref().ok_or("missing frozen hull")?;
        let scene = crate::audit::Scene {
            g: &g,
            r: &renderer,
            res: [&island.resident, &hull.resident],
            snap: [&island.snap, &hull.snap],
            edges: [&island.edges, &hull.edges],
            case,
        };
        census(
            case,
            &scene,
            [&island.plans, &hull.plans],
            &mut refs,
            &mut out,
        )?;
    }
    refs.finish()?;
    if edits != 1 {
        return Err("expected one frozen 377 update in the eight-case census".into());
    }
    out.flush()?;
    println!("r2-census complete=true cases=8 records=288 edit_377_exact=true gpu_candidate=false");
    Ok(())
}
