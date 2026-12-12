//! E2 首测②：独立 CPU halo，GPU Chunk8 网格化、全覆盖审计和计时。
#[path = "e2_chunk8_mesh/bench.rs"]
mod bench;
#[allow(dead_code)]
#[path = "e2_tree64_m0/timing.rs"]
mod m0_time;
#[path = "e2_chunk8_mesh/oracle.rs"]
mod oracle;
#[path = "e2_chunk8_mesh/synthetic.rs"]
mod synthetic;
#[path = "e2_chunk8_mesh/throughput.rs"]
mod throughput;
#[path = "e2_chunk8_mesh/workload.rs"]
mod workload;

use bootstarp_render::{OffscreenDevice, conf::GraphicsOptions};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};
use voxel_render::gpu::chunk8_mesh::{ChunkMeta, Halo, MeshData, Mesher, Poison};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const IN_FLIGHT: usize = 2;

fn digest_geometry(data: &MeshData) -> u64 {
    let mut hash = 0xcbf29ce484222325_u64;
    let mut add = |v: u32| {
        for b in v.to_le_bytes() {
            hash = (hash ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
    };
    let meta = |c: ChunkMeta| {
        [
            c.quads,
            c.slopes,
            c.quad_base,
            c.slope_base,
            c.max_slice,
            c.spill,
            c.faults,
            c.overflow_slices,
        ]
    };
    for c in data.chunks.iter().copied().chain([data.total]) {
        for w in meta(c) {
            add(w);
        }
    }
    for w in data.quads.iter().chain(&data.slopes) {
        add(*w);
    }
    hash
}

fn digest_marker(data: &MeshData) -> u32 {
    let h = data.total.quads
        ^ data.total.slopes.wrapping_mul(16777619)
        ^ data.total.faults.wrapping_mul(135);
    h ^ data.quads.last().copied().unwrap_or(0) ^ data.slopes.last().copied().unwrap_or(0)
}

fn verify_determinism(a: &MeshData, b: &MeshData) -> Result<()> {
    if a != b {
        fn diff<T: Eq>(a: &[T], b: &[T]) -> usize {
            a.iter()
                .zip(b)
                .position(|(a, b)| a != b)
                .unwrap_or(a.len().min(b.len()))
        }
        return Err(format!("device output nondeterministic; first differing chunk/quad/slope index: {}/{}/{}; totals: {:?} versus {:?}",
            diff(&a.chunks,&b.chunks),diff(&a.quads,&b.quads),diff(&a.slopes,&b.slopes),a.total,b.total).into());
    }
    Ok(())
}

struct Proof {
    meta: Vec<ChunkMeta>,
    coverage: Vec<oracle::OracleStats>,
}

fn prove(
    g: &OffscreenDevice,
    mesher: &Mesher,
    label: &str,
    halos: &[Halo<'_>],
    classes: &[u8; 256],
) -> Result<Proof> {
    let shared_poison = matches!(label, "synthetic-worst" | "ship-1000");
    let batch = if shared_poison {
        mesher.prepare_with_poison_witness(halos.iter().copied(), classes)?
    } else {
        mesher.prepare(halos.iter().copied(), classes)?
    };
    let run = |pattern, poison: Option<&Poison>| -> Result<MeshData> {
        batch.poison(&g.queue, pattern);
        let mut enc = g
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("E2 audit (poison, mesh, consume, read all logical bytes)"),
            });
        if let Some(diag) = poison {
            mesher.encode_with_shared_poison(&mut enc, &batch, diag)?;
        } else {
            mesher.encode(&mut enc, &batch);
        }
        mesher.encode_marker(&mut enc, &batch, None);
        let sub = g
            .queue
            .submit([enc.finish()])
            .ok_or("Chunk8 audit submission failed")?;
        m0_time::wait(g, sub)?;
        let out = batch.readback(&g.queue)?;
        if out.digest != digest_marker(&out) {
            return Err(format!("{label}: GPU marker did not consume the emitted payload").into());
        }
        Ok(out)
    };
    let a = run(0xcccc_dddd_u32, None)?;
    let b = run(0xeeee_ffff_u32, None)?;
    verify_determinism(&a, &b)?;
    if shared_poison {
        for (seed, pattern) in [
            (0xdead_beef_u32, 0x8888_9999_u32),
            (0xcafe_babe, 0xaaaa_bbbb),
        ] {
            let poison = mesher.diagnostic_poison(seed)?;
            let c = run(pattern, Some(&poison))?;
            let (witnesses, hash) = batch.verify_shared_poison(&g.queue, &poison)?;
            verify_determinism(&a, &c)?;
            println!(
                "audit shared-poison case={label} seed={seed:08x} lane_witnesses={witnesses} witness_hash={hash:016x} output_hash={:016x} identical=true",
                digest_geometry(&c)
            );
        }
    }
    if a.chunks.len() != halos.len() {
        return Err(format!("{label}: missing extent directory entries").into());
    }
    let mut coverage = Vec::with_capacity(halos.len());
    for (i, (meta, halo)) in a.chunks.iter().zip(halos).enumerate() {
        let q = meta.quad_base as usize;
        let s = meta.slope_base as usize;
        let checked = oracle::check(
            halo.raw,
            classes,
            halo.node_offset(),
            &a.quads[q..q + meta.quads as usize],
            &a.slopes[s..s + meta.slopes as usize],
        )
        .map_err(|e| format!("{label} chunk#{i} {:?}, {meta:?}: {e}", halo.chunk))?;
        coverage.push(checked);
    }
    let units: usize = coverage.iter().map(|s| s.expected_axis_units).sum();
    let partial: usize = coverage.iter().map(|s| s.partial_axis_tris).sum();
    let sloped: usize = coverage.iter().map(|s| s.non_axis_tris).sum();
    println!(
        "audit done case={label} chunks={} axis_units={units} partial_axis_tri={partial} oblique_tri={sloped} result={:?} mesh_bytes={} halo_bytes={} digest={:08x} hash={:016x} deterministic=true coverage_diff=0 truncations=0 bytes={:?}",
        halos.len(),
        a.total,
        4 * (u64::from(a.total.quads) + u64::from(a.total.slopes)),
        batch.bytes.halo,
        a.digest,
        digest_geometry(&a),
        batch.bytes
    );
    Ok(Proof {
        meta: a.chunks,
        coverage,
    })
}

fn stress_case<'a>(
    cases: &'a [synthetic::SyntheticChunk],
    classes: &'a [u8; 256],
) -> bench::Case<'a> {
    let mut h = 0xcbf29ce484222325_u64;
    let mut add = |b: u8| {
        h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
    };
    for &c in classes {
        add(c);
    }
    for c in cases {
        for x in c.coord.to_array() {
            for b in x.to_le_bytes() {
                add(b);
            }
        }
        for &s in &c.raw {
            for b in s.to_le_bytes() {
                add(b);
            }
        }
    }
    bench::Case {
        id: "synthetic-worst",
        primary: false,
        fixture: 0,
        fingerprint: h,
        classes,
        chunks: cases
            .iter()
            .map(|c| Halo {
                chunk: c.coord.to_array(),
                raw: &c.raw,
            })
            .collect(),
    }
}

fn audit_row(
    out: &mut impl Write,
    case: &bench::Case<'_>,
    chunk: [i32; 3],
    density: &str,
    occupancy: u16,
    m: &ChunkMeta,
    s: &oracle::OracleStats,
) -> Result<()> {
    let [x, y, z] = chunk;
    let bench::Case {
        id,
        primary,
        fixture,
        fingerprint,
        ..
    } = case;
    let ChunkMeta {
        quads,
        slopes,
        quad_base,
        slope_base,
        max_slice,
        spill,
        overflow_slices,
        ..
    } = m;
    let oracle::OracleStats {
        expected_axis_units,
        partial_axis_tris,
        non_axis_tris,
        ..
    } = s;
    writeln!(
        out,
        "{id},{primary},{fixture:016x},{fingerprint:016x},{x},{y},{z},{density},{occupancy},{quads},{slopes},{quad_base},{slope_base},{max_slice},{spill},{overflow_slices},{expected_axis_units},{partial_axis_tris},{non_axis_tris}"
    )?;
    Ok(())
}

fn worst(
    g: &OffscreenDevice,
    mesher: &Mesher,
    tiles: i32,
    mut out: Option<&mut BufWriter<File>>,
) -> Result<()> {
    let (cases, classes) = synthetic::worst(tiles);
    let case = stress_case(&cases, &classes);
    println!(
        "audit begin case={} primary=false chunks={} fixture=synthetic fingerprint={:016x}",
        case.id,
        case.chunks.len(),
        case.fingerprint
    );
    let proof = prove(g, mesher, case.id, &case.chunks, &classes)?;
    for (i, ((c, m), s)) in cases
        .iter()
        .zip(&proof.meta)
        .zip(&proof.coverage)
        .enumerate()
    {
        assert_eq!(
            m.slopes, c.exact_template_count,
            "worst shape count {}",
            c.label
        );
        match c.label {
            "class-checkerboard" => {
                assert_eq!(m.max_slice, 64);
                assert!(m.spill >= 64 && m.overflow_slices >= 2);
            }
            "opaque-merge-crossing" => {
                assert_eq!(m.quads, 5);
                assert_eq!(s.expected_axis_units, 5 * 64);
            }
            _ => assert!(s.non_axis_tris != 0 && m.quads != 0),
        }
        if i < 8 {
            println!(
                "audit synthetic piece={} coord={:?} max_template_expected={} meta={m:?}",
                c.label, c.coord, c.exact_template_count
            );
        }
        if let Some(f) = out.as_deref_mut() {
            let occupancy = if c.label == "class-checkerboard" {
                64
            } else {
                512
            };
            audit_row(f, &case, c.coord.to_array(), c.label, occupancy, m, s)?;
        }
    }
    Ok(())
}

fn audit(
    g: &OffscreenDevice,
    mesher: &Mesher,
    cases: &[workload::Batch],
    outfile: &Path,
) -> Result<()> {
    let mut file = BufWriter::new(File::create(outfile)?);
    writeln!(
        file,
        "case,primary,fixture,fingerprint,x,y,z,density,occupancy,quads,slopes,quad_base,slope_base,max_slice,spill,overflow_slices,axis_units,partial_axis_tris,oblique_tris"
    )?;
    println!(
        "audit input rule dense_min_occupancy={} selection={}",
        workload::DENSE_MIN,
        workload::SAMPLE_RULE
    );
    for case in cases {
        let bcase = bench::Case::from(case);
        let prescan = case.chunks.iter().fold([0_usize; 4], |mut a, c| {
            a[0] += c.axis_faces.iter().map(|&i| usize::from(i)).sum::<usize>();
            a[1] += c.axis_quads.iter().map(|&i| usize::from(i)).sum::<usize>();
            a[2] += usize::from(c.slope_voxels);
            a[3] += usize::from(c.template_triangles);
            a
        });
        println!(
            "audit begin case={} primary={} chunks={} fixture={:016x} fingerprint={:016x} seed={} sample_seed={:016x} candidates={} surface={} dense={} x/y/z_cross={:?} CPU_prescan_axis_faces/quads/sloping_voxels/unclipped_template_tris={prescan:?}",
            case.id,
            case.primary,
            bcase.chunks.len(),
            case.fixture,
            case.fingerprint,
            case.seed,
            case.sample_seed,
            case.candidate_count,
            case.surface_candidates,
            case.dense_candidates,
            case.cross_node_pairs,
        );
        let proof = prove(g, mesher, case.id, &bcase.chunks, bcase.classes)?;
        for ((c, m), s) in case.chunks.iter().zip(&proof.meta).zip(&proof.coverage) {
            audit_row(
                &mut file,
                &bcase,
                c.coord.to_array(),
                c.group.as_str(),
                c.occupancy,
                m,
                s,
            )?;
        }
        file.flush()?;
    }
    worst(g, mesher, synthetic::PRESSURE_TILES, Some(&mut file))?;
    file.flush()?;
    Ok(())
}

fn compare_auto_zero(
    g: &OffscreenDevice,
    original: &Mesher,
    cases: &[workload::Batch],
) -> Result<()> {
    let (stress, classes) = synthetic::worst(synthetic::PRESSURE_TILES);
    let ship = cases
        .iter()
        .find(|b| b.id == "ship-1000")
        .ok_or("missing real A/B case")?;
    let render = |mesher: &Mesher, case: &bench::Case<'_>| -> Result<MeshData> {
        let batch = mesher.prepare(case.chunks.iter().copied(), case.classes)?;
        let mut enc = g
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        mesher.encode(&mut enc, &batch);
        mesher.encode_marker(&mut enc, &batch, None);
        let sub = g
            .queue
            .submit([enc.finish()])
            .ok_or("Chunk8 auto-zero comparison submission failed")?;
        voxel_render::gpu::chunk8_mesh::wait(&g.device, sub)?;
        Ok(batch.readback(&g.queue)?)
    };
    println!("auto-zero A/B: only workgroup zero_initialize changes");
    let variant = Mesher::new_auto_zero_diagnostic(&g.device)?;
    for b in [bench::Case::from(ship), stress_case(&stress, &classes)] {
        let a = render(original, &b)?;
        let v = render(&variant, &b)?;
        verify_determinism(&a, &v)?;
        println!(
            "auto-zero case={} fingerprint={:016x} identical=true",
            b.id, b.fingerprint
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let cmd: Vec<_> = args.iter().map(String::as_str).collect();
    if !matches!(
        cmd.as_slice(),
        ["small" | "auto-zero"]
            | ["audit" | "calibrate", _]
            | ["bench" | "throughput", "asc" | "desc", _]
            | ["bench", "asc" | "desc", _, "queryless"]
    ) {
        return Err("usage: scripts/run-with-vulkan.sh <e2_chunk8_mesh> small | auto-zero | audit <csv> | calibrate <csv> | throughput asc|desc <csv> | bench asc|desc <csv> [queryless]".into());
    }
    if std::env::var("BOOTSTARP_GPU_BACKEND").as_deref() != Ok("vulkan") {
        return Err("launch with scripts/run-with-vulkan.sh".into());
    }
    let g = OffscreenDevice::new_blocking(
        GraphicsOptions::strict_vulkan()
            .with_timestamp_queries(cmd[0] == "calibrate" || cmd[0] == "bench" && cmd.len() == 3),
    )?;
    let lim = g.device.limits();
    g.device
        .set_device_lost_callback(|why, msg| eprintln!("Chunk8 device lost {why:?}: {msg}"));
    println!(
        "e2_mesh device={:?} build={} timestamp_period_ns={} max_storage_binding={} max_storage_per_stage={} workgroup_storage={}",
        g.adapter_info,
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        g.queue.get_timestamp_period(),
        lim.max_storage_buffer_binding_size,
        lim.max_storage_buffers_per_shader_stage,
        lim.max_compute_workgroup_storage_size
    );
    let mesher = Mesher::new(&g.device)?;
    if cmd[0] == "small" {
        return worst(&g, &mesher, 1, None);
    }
    let cases = workload::real_batches()?;
    match cmd.as_slice() {
        ["auto-zero"] => compare_auto_zero(&g, &mesher, &cases),
        ["audit", p] => audit(&g, &mesher, &cases, Path::new(p)),
        ["calibrate", p] => bench::calibrate(&g, &mesher, &cases, Path::new(p)),
        [mode @ ("bench" | "throughput"), order, p, ..] => {
            let (stress, classes) = synthetic::worst(synthetic::PRESSURE_TILES);
            let mut all: Vec<_> = cases.iter().map(bench::Case::from).collect();
            all.push(stress_case(&stress, &classes));
            if *mode == "throughput" {
                return throughput::run(&g, &mesher, &all, *order == "asc", Path::new(p));
            }
            bench::benchmark(
                &g,
                &mesher,
                &all,
                *order == "asc",
                cmd.len() == 3,
                Path::new(p),
            )
        }
        _ => unreachable!(),
    }
}
