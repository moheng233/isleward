// Chunk8 compiler directory ABI: one entry per chunk, followed by batch totals.
struct ChunkMeta {
    quads: u32,
    slopes: u32,
    quad_base: u32,
    slope_base: u32,
    max_slice: u32,
    spill: u32,
    faults: u32,
    overflow_slices: u32,
}

struct DrawRecord {
    base: vec3i,
    word: u32,
}

struct Params {
    chunks: u32,
    quads: u32,
    slopes: u32,
    padding: u32,
}

@group(0) @binding(0) var<storage, read> origins: array<vec4i>;
@group(0) @binding(1) var<storage, read> directory: array<ChunkMeta>;
@group(0) @binding(2) var<storage, read> quads: array<u32>;
@group(0) @binding(3) var<storage, read> slopes: array<u32>;
@group(0) @binding(4) var<storage, read_write> records: array<DrawRecord>;
@group(0) @binding(5) var<uniform> params: Params;

fn record(origin: vec4i, word: u32) -> DrawRecord {
    // 玻璃占用局部坐标的高位标记窗框，八分体信息取自源块。
    let octant = (vec3u(u32(origin.w)) >> vec3u(0u, 1u, 2u)) & vec3u(1u);
    let offset = select(vec3i(0), vec3i(octant) * 8, (word & BLEND_BIT) != 0u);
    return DrawRecord(origin.xyz + offset, word);
}

@compute @workgroup_size(64)
fn compact(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let total = directory[params.chunks];
    // The host sizes this page from totals, but the GPU also checks the producer's
    // actual batch result. Faulted or inconsistent compiler runs write nothing.
    if total.faults != 0u || total.quad_base != 0u || total.slope_base != 0u ||
       total.quads != params.quads || total.slopes != params.slopes {
        return;
    }
    let chunk = directory[group.x];
    if chunk.faults != 0u || chunk.quad_base > total.quads || chunk.slope_base > total.slopes ||
       chunk.quads > total.quads - chunk.quad_base || chunk.slopes > total.slopes - chunk.slope_base {
        return;
    }
    let origin = origins[group.x];
    for (var i = lane; i < chunk.quads; i += 64u) {
        let at = chunk.quad_base + i;
        records[at] = record(origin, quads[at]);
    }
    for (var i = lane; i < chunk.slopes; i += 64u) {
        let at = chunk.slope_base + i;
        records[total.quads + at] = record(origin, slopes[at]);
    }
}
