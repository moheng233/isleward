use std::{collections::BTreeSet, ops::Range};

use glam::IVec3;
use voxel::{ModelVersion, Shape, Symbol, VoxelModel};
use voxel_render::gpu::{
    chunk8_mesh::{self, ChunkMeta, MeshData},
    e2_m1::Engine,
    tree64_pool::{GpuTree, PAGE_BYTES, PoolConfig},
};

const HALO_WORDS: usize = 1001;
const NODE_WORDS: usize = 4;

fn hash_words(words: impl IntoIterator<Item = u32>) -> u64 {
    words
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .fold(0xcbf2_9ce4_8422_2325, |hash, b| {
            (hash ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        })
}

fn meta_words(m: &ChunkMeta) -> [u32; 8] {
    [
        m.quads,
        m.slopes,
        m.quad_base,
        m.slope_base,
        m.max_slice,
        m.spill,
        m.faults,
        m.overflow_slices,
    ]
}

fn mesh_hash(m: &MeshData) -> u64 {
    hash_words(
        m.chunks
            .iter()
            .chain(std::iter::once(&m.total))
            .flat_map(meta_words)
            .chain(m.quads.iter().chain(&m.slopes).copied())
            .chain(std::iter::once(m.digest)),
    )
}

fn first_diff<T: Eq>(a: &[T], b: &[T]) -> Option<usize> {
    a.iter()
        .zip(b)
        .position(|(a, b)| a != b)
        .or_else(|| (a.len() != b.len()).then(|| a.len().min(b.len())))
}

fn extent(base: u32, len: u32) -> Range<usize> {
    // Batch::readback validates the packed extent directory before returning it.
    base as usize..base as usize + len as usize
}

/// `halos` are CPU-authoritative and must describe the same committed revision
/// as `tree`. Both paths consume the exact supplied chunk order and class LUT.
pub fn check(
    e: &Engine,
    tree: &GpuTree,
    label: &str,
    halos: &[chunk8_mesh::Halo<'_>],
    classes: &[u8; 256],
) -> crate::Result<MeshData> {
    let coords: Vec<_> = halos.iter().map(|h| h.chunk).collect();
    let direct = e.prepare(tree, &coords, classes)?;
    let cpu = e.prepare_cpu(halos.iter().copied(), classes)?;

    let run_direct = |poison| -> crate::Result<()> {
        e.poison_direct_output(&direct, poison);
        let mut enc = e.encoder("E2 M1 audit: tree gather and mesh");
        e.encode(&mut enc, &direct);
        e.marker(&mut enc, &direct, None);
        Ok(e.run(enc)?)
    };
    run_direct(0xcccc_dddd)?;
    let packed = e.read_packed_halo(&direct)?;
    let actual = e.read_mesh(&direct)?;
    run_direct(0xeeee_ffff)?;
    let repeated = e.read_mesh(&direct)?;
    if e.read_packed_halo(&direct)? != packed || repeated != actual {
        return Err(format!(
            "{label}: independent direct-path submissions produced different halo/mesh bytes"
        )
        .into());
    }
    let records_offset = halos.len() * HALO_WORDS;
    if packed.len() != records_offset + halos.len() * NODE_WORDS {
        return Err(format!(
            "{label}: GPU packed halo length unexpected: {} words for {} chunks",
            packed.len(),
            halos.len()
        )
        .into());
    }
    for (idx, halo) in halos.iter().enumerate() {
        let base = idx * HALO_WORDS;
        let [x, y, z] = halo.node_offset();
        let origin = x | (y << 4) | (z << 8);
        if packed[base] != origin {
            return Err(format!(
                "{label}: chunk#{idx} {:?} origin GPU={:#x}, CPU={origin:#x}",
                halo.chunk, packed[base]
            )
            .into());
        }
        for (slot, &raw) in halo.raw.iter().enumerate() {
            let material = usize::from(Symbol(raw).material());
            let expected = u32::from(raw) | (u32::from(classes[material]) << 16);
            let actual = packed[base + 1 + slot];
            if actual != expected {
                let rel = halo_cell(slot);
                let world = IVec3::from_array(halo.chunk) * 8 + rel;
                return Err(format!("{label}: chunk#{idx} {:?} halo[{slot}] rel={rel:?} world={world:?}: GPU={actual:#010x}, CPU={expected:#010x}", halo.chunk).into());
            }
        }
        let record_base = records_offset + idx * NODE_WORDS;
        let center = IVec3::from_array(halo.chunk) * 8;
        let expected = tree.locate_node16(center).record.words();
        let actual = &packed[record_base..record_base + NODE_WORDS];
        if actual != expected {
            return Err(format!(
                "{label}: chunk#{idx} {:?} center Node16 GPU={actual:08x?}, M0={expected:08x?}",
                halo.chunk
            )
            .into());
        }
    }

    let mut enc = e.encoder("E2 M1 audit: CPU halo baseline mesh");
    e.encode_cpu(&mut enc, &cpu);
    e.run(enc)?;
    let expected = e.read_cpu_mesh(&cpu)?;
    // All MeshData fields are padding-free u32 words (including ChunkMeta).
    if actual != expected {
        return Err(format!(
            "{label}: MeshData byte mismatch: first chunk/quad/slope {:?}/{:?}/{:?}, total {:?} vs {:?}, marker {:08x} vs {:08x}",
            first_diff(&actual.chunks, &expected.chunks), first_diff(&actual.quads, &expected.quads),
            first_diff(&actual.slopes, &expected.slopes), actual.total, expected.total, actual.digest, expected.digest,
        ).into());
    }
    if actual.chunks.len() != halos.len() || actual.total.faults != 0 {
        return Err(format!("{label}: incomplete or faulted mesh: {:?}", actual.total).into());
    }
    let marker = actual.total.quads
        ^ actual.total.slopes.wrapping_mul(16777619)
        ^ actual.total.faults.wrapping_mul(135)
        ^ actual.quads.last().copied().unwrap_or_default()
        ^ actual.slopes.last().copied().unwrap_or_default();
    if actual.digest != marker {
        return Err(format!(
            "{label}: consumer marker GPU={:08x}, CPU={marker:08x}",
            actual.digest
        )
        .into());
    }

    let mut axis_units = 0;
    let mut partial_tris = 0;
    let mut oblique_tris = 0;
    for (idx, (meta, halo)) in actual.chunks.iter().zip(halos).enumerate() {
        let coverage = crate::oracle::check(
            halo.raw,
            classes,
            halo.node_offset(),
            &actual.quads[extent(meta.quad_base, meta.quads)],
            &actual.slopes[extent(meta.slope_base, meta.slopes)],
        )
        .map_err(|err| format!("{label}: chunk#{idx} {:?}, {meta:?}: {err}", halo.chunk))?;
        axis_units += coverage.actual_axis_units;
        partial_tris += coverage.partial_axis_tris;
        oblique_tris += coverage.non_axis_tris;
    }
    println!(
        "halo_audit case={label} revision={} chunks={} symbols={} node16={} halo_bytes={} halo_hash={:016x} mesh_bytes={} mesh_hash={:016x} marker={:08x} axis_units={axis_units} partial_tris={partial_tris} oblique_tris={oblique_tris} total={:?} byte_equal=true poisoned_direct_repetitions=2 coverage_diff=0",
        tree.revision(),
        halos.len(),
        halos.len() * (HALO_WORDS - 1),
        halos.len(),
        packed.len() * 4,
        hash_words(packed),
        (actual.quads.len() + actual.slopes.len()) * 4,
        mesh_hash(&actual),
        actual.digest,
        actual.total,
    );
    Ok(actual)
}

fn halo_cell(i: usize) -> IVec3 {
    IVec3::new((i % 10) as i32, (i / 10 % 10) as i32, (i / 100) as i32) - IVec3::ONE
}

fn raw_halos(source: &ModelVersion, coords: &[[i32; 3]]) -> Vec<[u16; 1000]> {
    coords
        .iter()
        .map(|&c| {
            let start = IVec3::from_array(c) * 8;
            std::array::from_fn(|i| source.symbol_at(start + halo_cell(i)).0)
        })
        .collect()
}

fn check_authority(
    e: &Engine,
    tree: &GpuTree,
    source: &ModelVersion,
    label: &str,
    coords: &[[i32; 3]],
    classes: &[u8; 256],
) -> crate::Result<MeshData> {
    let raw = raw_halos(source, coords);
    let halos: Vec<_> = coords
        .iter()
        .zip(&raw)
        .map(|(&chunk, raw)| chunk8_mesh::Halo { chunk, raw })
        .collect();
    check(e, tree, label, &halos, classes)
}

pub fn edges(e: &Engine) -> crate::Result<()> {
    const POOL: PoolConfig = PoolConfig {
        node: 4 * PAGE_BYTES,
        brick_header: 2 * PAGE_BYTES,
        brick_payload: [PAGE_BYTES; 3],
    };
    const BRICKS: usize = 8 * 8 * 8;
    const SITES: [(i32, Shape); 5] = [
        (0, Shape::Full),
        (7, Shape::RampUpXPos),
        (31, Shape::InnerCornerUpXNegYNeg),
        (32, Shape::OuterCornerDownXPosYNeg),
        (63, Shape::Full),
    ];

    // Each axis crosses a Sector boundary, respectively -256, 0, +256.
    // All 512 bricks are mixed, with occupied bits on both sides of bit 31/32.
    let atlas = IVec3::new(-272, -16, 240);
    let uniform_block = IVec3::new(1, -2, 0);
    let inline = (uniform_block + IVec3::X) * 32;
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for i in 0..BRICKS {
        let [x, y, z] = [i & 7, i >> 3 & 7, i >> 6];
        let at = atlas + IVec3::new(x as i32, y as i32, z as i32) * 4;
        // Disjoint palettes separate the eight Block32s. Five materials × four
        // shapes fit the production 32-symbol limit within any one Block32.
        let octant = x / 4 + 2 * (y / 4) + 4 * (z / 4);
        let palette = if octant == 7 { 251 } else { 3 + 23 * octant };
        for (j, (bit, shape)) in SITES.into_iter().enumerate() {
            let p = at + IVec3::new(bit & 3, bit >> 2 & 3, bit >> 4);
            let material = (palette + (x + 2 * y + 3 * z + 2 * j) % 5) as u8;
            edit.set(p, Symbol::new(shape.as_u8(), material))
                .map_err(|err| format!("M1 edge authority at {p:?}: {err:?}"))?;
        }
    }
    edit.set_block_uniform(uniform_block, Symbol::new(Shape::Full.as_u8(), 3))
        .map_err(|err| format!("M1 edge uniform authority: {err:?}"))?;
    for bit in 0..64 {
        let p = inline + IVec3::new(bit & 3, bit >> 2 & 3, bit >> 4);
        edit.set(p, Symbol::new(Shape::Full.as_u8(), 254))
            .map_err(|err| format!("M1 edge inline authority at {p:?}: {err:?}"))?;
    }
    edit.publish();

    let source = model.snapshot();
    let (tree, _) = e.load_tree(source.clone(), POOL)?;
    let usage = tree.usage();
    // Allocations are 3 header words and 5 payload words per mixed brick.
    // A 4 KiB shard holds floor(1024/5) = 204 complete payloads.
    if usage.live_bytes[1..] != [6144, 4080, 4080, 2080]
        || usage.occupied_pages[1..] != [2, 1, 1, 1]
    {
        return Err(format!(
            "M1 edge fixture did not span both header pages and all payload shards: {usage:?}"
        )
        .into());
    }
    println!("halo_edges mixed_bricks={BRICKS} atlas={atlas:?} usage={usage:?}");

    let mut coords = BTreeSet::new();
    let lo = atlas >> 3i32;
    // All mixed bricks in chunk interiors plus every adjacent air shell chunk:
    // each sector face/edge/corner can be observed from both sides.
    for z in -1..=4 {
        for y in -1..=4 {
            for x in -1..=4 {
                coords.insert((lo + IVec3::new(x, y, z)).to_array());
            }
        }
    }
    let uniform = uniform_block * 4;
    for delta in [
        IVec3::NEG_X,
        IVec3::NEG_Y,
        IVec3::NEG_Z,
        IVec3::ZERO,
        IVec3::ONE,
        IVec3::splat(2),
        IVec3::splat(3),
        IVec3::X * 3,
        IVec3::X * 4,
        IVec3::X * 5,
    ] {
        coords.insert((uniform + delta).to_array());
    }
    coords.insert([127, -99, -203]); // Outside every occupied sector.
    // Nonzero air class deliberately verifies material 0 packing too.
    let classes = std::array::from_fn(|i| ((i + 2) % 3) as u8);
    let coords: Vec<_> = coords.into_iter().collect();
    check_authority(
        e,
        &tree,
        &source,
        "synthetic-shards-and-seams",
        &coords,
        &classes,
    )?;

    let empty = VoxelModel::empty().snapshot();
    let (empty_tree, _) = e.load_tree(empty.clone(), POOL)?;
    check_authority(
        e,
        &empty_tree,
        &empty,
        "synthetic-empty-root",
        &[[-33, 0, 31], [32, -1, -32]],
        &classes,
    )?;
    Ok(())
}
