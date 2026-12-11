// E2 Chunk8, CPU-halo input. All offsets are u32 *word* offsets. A
// workgroup owns one chunk, except `allocate` which scans a whole batch.
struct ShapeLut {
    full: u32,
    slope: u32,
    half: array<u32, 6>,
}

struct Chunk {
    quads: u32,
    slopes: u32,
    quad_base: u32,
    slope_base: u32,
    max_slice: u32,
    spill: u32,
    faults: u32,
    overflow_slices: u32,
}

@group(0) @binding(0) var<storage, read> input: array<u32>;
@group(0) @binding(1) var<storage, read> shapes: array<ShapeLut>;
@group(0) @binding(2) var<storage, read_write> intermediate: array<u32>;
@group(0) @binding(3) var<storage, read_write> lane_slope_base: array<u32>;
@group(0) @binding(4) var<storage, read_write> chunks: array<Chunk>;
@group(0) @binding(5) var<storage, read_write> final_quads: array<u32>;
@group(0) @binding(6) var<storage, read_write> final_slopes: array<u32>;
@group(0) @binding(7) var<storage, read_write> digest: array<u32>;

const HALO_STRIDE: u32 = 1001u;
const PATCHES: u32 = 48u;
const AXIS_BOUND: u32 = PATCHES * 64u;
const SLICE_SCRATCH: u32 = 32u;
const LANES: u32 = 64u;
const STRIDE: array<u32, 3> = array(1u, 10u, 100u);
const DELTA: array<i32, 6> = array(-1, 1, -10, 10, -100, 100);
override SHARED_POISON: u32 = 0u;

// halo word = shape[4:0] + full-face bits[10:5] + render class[12:11].
var<workgroup> halo: array<u32, 1000>;
var<workgroup> slice_quads: array<u32, PATCHES * SLICE_SCRATCH>; // 6 KiB
var<workgroup> scan_scratch: array<vec4<u32>, LANES>;
var<workgroup> need_slopes: u32;

fn poison_word(seed: u32, array_id: u32, index: u32) -> u32 {
    return seed ^ (array_id * 0x27d4eb2du) ^ (index * 16777619u);
}

fn poison_shared(lane: u32, chunk: u32, phase: u32) {
    // Test-only pipeline specialization. The witness reads every written cell
    // across lanes and is saved to storage, so the poison is observable.
    if SHARED_POISON != 0u {
        let seed = SHARED_POISON ^ ((chunk + 1u) * 0x9e3779b9u) ^ ((phase + 1u) * 0x85ebca6bu);
        for (var i = lane; i < 1000u; i += LANES) { halo[i] = poison_word(seed, 0u, i); }
        for (var i = lane; i < PATCHES * SLICE_SCRATCH; i += LANES) { slice_quads[i] = poison_word(seed, 1u, i); }
        scan_scratch[lane] = vec4<u32>(
            poison_word(seed, 2u, 4u * lane), poison_word(seed, 2u, 4u * lane + 1u),
            poison_word(seed, 2u, 4u * lane + 2u), poison_word(seed, 2u, 4u * lane + 3u));
        if lane == 0u { need_slopes = poison_word(seed, 3u, 0u); }
        workgroupBarrier();
        let other = (lane + 1u) % LANES;
        var h = seed ^ lane;
        for (var i = other; i < 1000u; i += LANES) { h = (h ^ halo[i]) * 16777619u; }
        for (var i = other; i < PATCHES * SLICE_SCRATCH; i += LANES) { h = (h ^ slice_quads[i]) * 16777619u; }
        for (var j = 0u; j < 4u; j++) { h = (h ^ scan_scratch[other][j]) * 16777619u; }
        h = (h ^ need_slopes) * 16777619u;
        let n = arrayLength(&chunks) - 1u;
        digest[1u + (phase * n + chunk) * LANES + lane] = h;
        workgroupBarrier();
    }
}

@compute @workgroup_size(LANES)
fn poison_prelude(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    poison_shared(lane, group.x, 0u);
}

fn load_halo(chunk: u32, lane: u32) {
    let base = chunk * HALO_STRIDE + 1u;
    for (var i = lane; i < 1000u; i += LANES) {
        let raw = input[base + i];
        let shape = raw & 31u;
        halo[i] = shape | (shapes[shape].full << 5u) | ((raw >> 16u) << 11u);
    }
    workgroupBarrier();
}

fn blocked(at: u32, dir: u32) -> bool {
    let other = halo[u32(i32(at) + DELTA[dir])];
    // Non-opaque neighbours are deliberately not occluders. Half faces are
    // never occluders, irrespective of whether two half patches match.
    return (other >> 11u) == 0u && (other & (32u << (dir ^ 1u))) != 0u;
}

fn slab(lane: u32) -> array<vec2<u32>, 3> {
    var bits: array<vec2<u32>, 3>;
    let dir = lane / 8u;
    let slice = lane & 7u;
    let axis = dir / 2u;
    let u_axis = (axis + 1u) % 3u;
    let v_axis = (axis + 2u) % 3u;
    for (var v = 0u; v < 8u; v++) {
        let row_start = 111u + slice * STRIDE[axis] + v * STRIDE[v_axis];
        for (var u = 0u; u < 8u; u++) {
            let at = row_start + u * STRIDE[u_axis];
            let own = halo[at];
            if (own & (32u << dir)) != 0u && !blocked(at, dir) {
                let category = own >> 11u;
                bits[category][v >> 2u] |= 1u << ((v & 3u) * 8u + u);
            }
        }
    }
    return bits;
}

fn row(bits: vec2<u32>, v: u32) -> u32 {
    return (bits[v >> 2u] >> ((v & 3u) * 8u)) & 255u;
}

fn pack_quad(dir: u32, slice: u32, u: u32, v: u32, w: u32, h: u32, cls: u32, origin: u32) -> u32 {
    let axis = dir / 2u;
    var xyz = vec3<u32>(0u);
    xyz[axis] = slice;
    xyz[(axis + 1u) % 3u] = u;
    xyz[(axis + 2u) % 3u] = v;
    // Integer source voxel coordinates, not the positive face plane (which
    // can be 16 on the edge of a Node16).
    let cell = origin + (xyz.x | (xyz.y << 4u) | (xyz.z << 8u));
    return cell | ((w - 1u) << 12u) | ((h - 1u) << 15u) | (dir << 18u) | (cls << 21u);
}

fn rectangles(masks: array<vec2<u32>, 3>, lane: u32, origin: u32, spill: bool, destination: u32) -> u32 {
    var count = 0u;
    for (var cls = 0u; cls < 3u; cls++) {
        var bits = masks[cls];
        while (bits.x | bits.y) != 0u {
            let half = select(1u, 0u, bits.x != 0u);
            let first = firstTrailingBit(bits[half]);
            let u = first & 7u;
            let v = (first >> 3u) + 4u * half;
            let w = firstTrailingBit(~(row(bits, v) >> u));
            let columns = ((1u << w) - 1u) << u;
            var h = 1u;
            while v + h < 8u && (row(bits, v + h) & columns) == columns {
                h++;
            }
            for (var y = v; y < v + h; y++) {
                bits[y >> 2u] &= ~(columns << ((y & 3u) * 8u));
            }
            let word = pack_quad(lane / 8u, lane & 7u, u, v, w, h, cls, origin);
            if !spill && count < SLICE_SCRATCH {
                slice_quads[lane * SLICE_SCRATCH + count] = word;
            }
            if spill && count >= SLICE_SCRATCH {
                intermediate[destination + count] = word;
            }
            count++;
        }
    }
    return count;
}

fn cell_xyz8(i: u32) -> vec3<u32> {
    return vec3<u32>(i & 7u, (i >> 3u) & 7u, i >> 6u);
}

fn idx(p: vec3<u32>) -> u32 {
    return 111u + p.x + 10u * p.y + 100u * p.z;
}

fn slope_mask(shape: u32, at: u32) -> u32 {
    if shape < 2u { return 0u; }
    var m = shapes[shape].slope;
    for (var dir = 0u; dir < 6u; dir++) {
        let half = shapes[shape].half[dir];
        if half != 0u && !blocked(at, dir) { m |= half; }
    }
    return m;
}

fn combine(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    return vec4<u32>(a.xy + b.xy, max(a.z, b.z), a.w + b.w);
}

fn scan(lane: u32, value: vec4<u32>) -> vec4<u32> {
    // Inclusive Hillis–Steele. Split neighbour reads and writes by a barrier.
    scan_scratch[lane] = value;
    workgroupBarrier();
    for (var dist = 1u; dist < LANES; dist *= 2u) {
        var previous = vec4<u32>(0u);
        if lane >= dist { previous = scan_scratch[lane - dist]; }
        workgroupBarrier();
        scan_scratch[lane] = combine(scan_scratch[lane], previous);
        workgroupBarrier();
    }
    return scan_scratch[lane];
}

@compute @workgroup_size(LANES)
fn count(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let chunk = group.x;
    poison_shared(lane, chunk, 1u);
    let origin = input[chunk * HALO_STRIDE];
    load_halo(chunk, lane);
    var masks: array<vec2<u32>, 3>;
    var q = 0u;
    if lane < PATCHES {
        masks = slab(lane);
        q = rectangles(masks, lane, origin, false, 0u);
    }
    var s = 0u;
    // Lane-major order; every lane loops over exactly eight interior cells.
    for (var k = 0u; k < 8u; k++) {
        let at = idx(cell_xyz8(lane * 8u + k));
        s += countOneBits(slope_mask(halo[at] & 31u, at));
    }
    let spill_count = max(q, SLICE_SCRATCH) - SLICE_SCRATCH;
    let incl = scan(lane, vec4<u32>(q, s, q, spill_count));
    let outside = chunk * AXIS_BOUND + incl.x - q;
    for (var i = 0u; i < min(q, SLICE_SCRATCH); i++) {
        intermediate[outside + i] = slice_quads[lane * SLICE_SCRATCH + i];
    }
    if spill_count != 0u {
        // The observed opaque limit is not a capacity assumption. Replay this
        // lane's bitmap in the same order and directly emit words 32..q.
        _ = rectangles(masks, lane, origin, true, outside);
    }
    lane_slope_base[chunk * LANES + lane] = incl.y - s;
    if lane == LANES - 1u {
        var overflow_slices = 0u;
        if incl.w != 0u {
            var previous = 0u;
            for (var i = 0u; i < PATCHES; i++) {
                let prefix = scan_scratch[i].x;
                overflow_slices += u32(prefix - previous > SLICE_SCRATCH);
                previous = prefix;
            }
        }
        chunks[chunk] = Chunk(incl.x, incl.y, 0u, 0u, incl.z, incl.w, 0u, overflow_slices);
    }
}

@compute @workgroup_size(LANES)
fn allocate(@builtin(local_invocation_index) lane: u32) {
    poison_shared(lane, 0u, 2u);
    let n = arrayLength(&chunks) - 1u;
    let step = (n + LANES - 1u) / LANES;
    let start = lane * step;
    let stop = min(n, start + step);
    var own = vec4<u32>(0u);
    for (var i = start; i < stop; i++) {
        let c = chunks[i];
        own = combine(own, vec4<u32>(c.quads, c.slopes, c.max_slice, c.spill));
    }
    let incl = scan(lane, own);
    var cursor = incl.xy - own.xy;
    for (var i = start; i < stop; i++) {
        chunks[i].quad_base = cursor.x;
        chunks[i].slope_base = cursor.y;
        cursor += vec2<u32>(chunks[i].quads, chunks[i].slopes);
    }
    if lane == LANES - 1u {
        let fault = select(0u, 1u, incl.x > arrayLength(&final_quads) || incl.y > arrayLength(&final_slopes));
        var overflow_slices = 0u;
        if incl.w != 0u {
            for (var i = 0u; i < n; i++) { overflow_slices += chunks[i].overflow_slices; }
        }
        chunks[n] = Chunk(incl.x, incl.y, 0u, 0u, incl.z, incl.w, fault, overflow_slices);
    }
}

@compute @workgroup_size(LANES)
fn emit(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let chunk = group.x;
    poison_shared(lane, chunk, 3u);
    let c = chunks[chunk];
    if lane == 0u {
        need_slopes = select(c.slopes + 1u, 0u, chunks[arrayLength(&chunks) - 1u].faults != 0u);
    }
    let todo = workgroupUniformLoad(&need_slopes);
    if todo == 0u { return; }
    for (var i = lane; i < c.quads; i += LANES) {
        final_quads[c.quad_base + i] = intermediate[chunk * AXIS_BOUND + i];
    }
    if todo == 1u { return; }
    load_halo(chunk, lane);
    var off = c.slope_base + lane_slope_base[chunk * LANES + lane];
    let origin = input[chunk * HALO_STRIDE];
    for (var k = 0u; k < 8u; k++) {
        let p = cell_xyz8(lane * 8u + k);
        let at = idx(p);
        let shape = halo[at] & 31u;
        var mask = slope_mask(shape, at);
        let voxel = origin + (p.x | (p.y << 4u) | (p.z << 8u));
        while mask != 0u {
            let tri = firstTrailingBit(mask);
            final_slopes[off] = voxel | (shape << 12u) | (tri << 17u);
            off++;
            mask &= mask - 1u;
        }
    }
}

@compute @workgroup_size(1)
fn marker() {
    let c = chunks[arrayLength(&chunks) - 1u];
    // Read outputs at each pass-end boundary rather than timestamping an
    // empty encoder. Also make the dependency observable by readback.
    var hash = c.quads ^ (c.slopes * 16777619u) ^ (c.faults * 135u);
    if c.faults == 0u && c.quads > 0u { hash ^= final_quads[c.quads - 1u]; }
    if c.faults == 0u && c.slopes > 0u { hash ^= final_slopes[c.slopes - 1u]; }
    digest[0] = hash;
}
