// E2 ③.1: compact the visible M1 primitive stream, without atomic allocation.
// Separate compute passes: count(0), prefix(0), count(1), prefix(1), emit(0), emit(1).
struct Params {
    clip_from_rebased: mat4x4<f32>,
    rebased_from_clip: mat4x4<f32>,
    base: vec4<i32>,
    info: vec4<u32>, // logical slots, count groups, entity ID, list capacity
}

@group(0) @binding(0) var<storage, read> arena: array<u32>;
@group(0) @binding(1) var<storage, read> micro: array<u32>;
// Each logical slot: (visible count, exclusive within group).
// Then each group: (visible count or BAD_GROUP, exclusive across groups).
@group(0) @binding(2) var<storage, read_write> scratch: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> frame: array<u32>;
@group(0) @binding(4) var<uniform> params: Params;

const LANES: u32 = 64u;
const HEADER: u32 = 16u;
const SLOT_WORDS: u32 = 20u;
const BLOCK_WORDS: u32 = 64u;
const INLINE_WORDS: u32 = 8u;
const MAP_BASE: u32 = 16u;
const ORDINAL_CAP: u32 = 1u << 30u;
const SLOPE_BIT: u32 = 1u << 30u;
const MICRO_BIT: u32 = 1u << 31u;
const BAD_GROUP: u32 = 0xffffffffu;
const CAPACITY: u32 = 1u;
const INVARIANT: u32 = 2u;

struct M1Layout {
    slots: u32,
    next_block: u32,
    slot_cap: u32,
    block_cap: u32,
    ok: bool,
}

fn m1_storage_plan() -> M1Layout {
    let bad = M1Layout(0u, 0u, 0u, 0u, false);
    let words = arrayLength(&arena);
    if words < HEADER || words > MICRO_BIT { return bad; }
    let logical_cap = arena[0];
    let slot_cap = arena[1];
    let block_cap = arena[2];
    if logical_cap > words - HEADER || params.info.x > logical_cap ||
       slot_cap > (1u << 24u) || block_cap > MICRO_BIT / BLOCK_WORDS ||
       block_cap > arrayLength(&micro) / BLOCK_WORDS {
        return bad;
    }
    let rest = words - HEADER - logical_cap;
    if slot_cap > rest / (SLOT_WORDS + 1u) ||
       block_cap > (rest - slot_cap * (SLOT_WORDS + 1u)) / 2u {
        return bad;
    }
    // [header][directory][free slot stack][free block stack][next][slots].
    let next_block = HEADER + logical_cap + slot_cap + block_cap;
    return M1Layout(next_block + block_cap, next_block, slot_cap, block_cap, true);
}

fn valid_scratch() -> bool {
    let logical = params.info.x;
    let groups = params.info.y;
    let len = arrayLength(&scratch);
    return groups == logical / LANES + select(0u, 1u, logical % LANES != 0u) &&
           logical <= len && groups <= len - logical;
}

fn outside(plane: vec4<f32>, center: vec4<f32>, epsilon: f32) -> bool {
    // The 1e-3 quad edge expansion is already covered by this extent.
    let radius = 8.002 * dot(abs(plane.xyz), vec3<f32>(1.0));
    return dot(plane, center) + radius < -epsilon;
}

fn in_frustum(slot: u32) -> bool {
    let node = bitcast<vec3<i32>>(vec3<u32>(arena[slot], arena[slot + 1u], arena[slot + 2u]));
    let center = vec4<f32>(vec3<f32>(node * 16 - params.base.xyz) + vec3<f32>(8.0), 1.0);
    let m = params.clip_from_rebased;
    let rows = transpose(m);
    // Bound f32 error by pre-cancellation magnitudes in the vertex transform
    // and plane evaluation. Touching/uncertain nodes stay in the stream.
    let c = abs(center.xyz) + vec3<f32>(8.002);
    let tol = (abs(m[0]) * c.x + abs(m[1]) * c.y + abs(m[2]) * c.z + abs(m[3]))
              * 0.000002 + vec4<f32>(0.000001);
    return !(outside(rows[3] + rows[0], center, tol.w + tol.x) ||
             outside(rows[3] - rows[0], center, tol.w + tol.x) ||
             outside(rows[3] + rows[1], center, tol.w + tol.y) ||
             outside(rows[3] - rows[1], center, tol.w + tol.y) ||
             outside(rows[2], center, tol.z) ||
             outside(rows[3] - rows[2], center, tol.w + tol.z));
}

fn quad_count(slot: u32) -> u32 {
    let a = arena[slot + 8u];
    let b = arena[slot + 9u];
    let c = arena[slot + 10u];
    return ((a & 65535u) + (a >> 16u)) + ((b & 65535u) + (b >> 16u)) +
           ((c & 65535u) + (c >> 16u));
}

// Result: (visible count, fault). The committed M1 packed words are immutable
// during all six passes. Validate the directory and exact per-slot chain here,
// before either indirect draw can be published, including culled slots.
fn slot_count(logical: u32, storage_plan: M1Layout) -> vec2<u32> {
    if !storage_plan.ok { return vec2<u32>(0u, 1u); }
    let id = arena[HEADER + logical];
    if id == 0u { return vec2<u32>(0u); }
    if id > storage_plan.slot_cap { return vec2<u32>(0u, 1u); }
    let slot = storage_plan.slots + (id - 1u) * SLOT_WORDS;
    var q = 0u;
    for (var i = 8u; i < 11u; i++) {
        let pair = arena[slot + i];
        let a = pair & 65535u;
        let b = pair >> 16u;
        // Eight Chunk8s, each with eight slices of 64 cells in one direction.
        if max(a, b) > 4096u { return vec2<u32>(0u, 1u); }
        q += a + b;
    }
    let s = arena[slot + 11u];
    if s > 131072u { return vec2<u32>(0u, 1u); }
    let n = q + s;
    var block = arena[slot + 7u];
    if n > INLINE_WORDS {
        for (var i = 0u; i < n; i += BLOCK_WORDS) {
            if block == 0u || block > storage_plan.block_cap {
                return vec2<u32>(0u, 1u);
            }
            block = arena[storage_plan.next_block + block - 1u];
        }
    }
    if block != 0u { return vec2<u32>(0u, 1u); }
    if n == 0u || !in_frustum(slot) { return vec2<u32>(0u); }
    return vec2<u32>(n, 0u);
}

var<workgroup> scan: array<vec2<u32>, LANES>;

@compute @workgroup_size(LANES)
fn count(@builtin(workgroup_id) group: vec3<u32>,
         @builtin(num_workgroups) grid: vec3<u32>,
         @builtin(local_invocation_index) lane: u32) {
    let g = group.x + group.y * grid.x;
    let logical = g * LANES + lane;
    let active_group = group.z == 0u && g < params.info.y && valid_scratch();
    let active_slot = active_group && logical < params.info.x;
    var here = vec2<u32>(0u);
    if active_slot { here = slot_count(logical, m1_storage_plan()); }
    scan[lane] = here;
    workgroupBarrier();
    for (var step = 1u; step < LANES; step *= 2u) {
        var addend = vec2<u32>(0u);
        if lane >= step { addend = scan[lane - step]; }
        workgroupBarrier();
        scan[lane] += addend;
        workgroupBarrier();
    }
    let sum = scan[lane];
    if active_slot { scratch[logical] = vec2<u32>(here.x, sum.x - here.x); }
    if active_group && lane == LANES - 1u {
        scratch[params.info.x + g] = vec2<u32>(select(sum.x, BAD_GROUP, sum.y != 0u), 0u);
    }
}

fn fail(reason: u32) {
    // Preserve the legal six-vertex indirect commands, with zero instances.
    let len = arrayLength(&frame);
    if len > 1u { frame[1] = 0u; }
    if len > 5u { frame[5] = 0u; }
    if len > 8u { frame[8] = reason; }
    if len > 9u { frame[9] = 0u; }
}

fn prefix_frame() {
    let len = arrayLength(&frame);
    let entity = params.info.z;
    if entity == 0u {
        for (var i = 0u; i < min(len, MAP_BASE); i++) { frame[i] = 0u; }
        let nvert = select(6u, 30u, params.base.w != 0);
        if len > 0u { frame[0] = nvert; }
        if len > 4u { frame[4] = nvert; }
    }
    if len < MAP_BASE || entity > 1u || !valid_scratch() || !m1_storage_plan().ok {
        fail(INVARIANT);
        return;
    }
    if frame[8] != 0u { return; }

    let limit = min(min(params.info.w, ORDINAL_CAP), (len - MAP_BASE) / 2u);
    let prior = select(0u, frame[1], entity == 1u);
    if prior > limit {
        fail(CAPACITY);
        return;
    }
    var running = 0u;
    for (var g = 0u; g < params.info.y; g++) {
        let i = params.info.x + g;
        let n = scratch[i].x;
        if n == BAD_GROUP {
            fail(INVARIANT);
            return;
        }
        if n > limit - prior - running {
            fail(CAPACITY);
            return;
        }
        scratch[i].y = running;
        running += n;
    }
    frame[entity * 4u + 1u] = running;
    frame[9] = prior + running;
}

@compute @workgroup_size(1)
fn prefix() { prefix_frame(); }

// Optional trailer after the full-capacity map, not part of the frozen ABI.
// The R1 count and emit kernels dispatch exactly the needed frame ordinals.
@compute @workgroup_size(1)
fn prefix_sparse() {
    prefix_frame();
    let len = arrayLength(&frame);
    if len < MAP_BASE + 4u || params.info.w > (len - MAP_BASE - 4u) / 2u {
        fail(INVARIANT);
        return;
    }
    let args = MAP_BASE + 2u * params.info.w;
    if params.info.z == 0u {
        frame[args] = 0u;
        frame[args + 1u] = 1u;
        frame[args + 2u] = 1u;
    }
    if params.info.z == 1u && frame[8] == 0u {
        let groups = (frame[9] + LANES - 1u) / LANES;
        let height = max(1u, (groups + 1023u) / 1024u);
        frame[args] = (groups + height - 1u) / height;
        frame[args + 1u] = height;
    }
}

fn emit_word(ordinal: u32, physical: u32, slope: bool, address: u32) {
    let out = MAP_BASE + 2u * ordinal;
    // Classify may subsequently mark same-plane interior edges in bits 24..27.
    frame[out] = physical | select(0u, SLOPE_BIT, slope);
    frame[out + 1u] = address;
}

@compute @workgroup_size(LANES)
fn emit(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(num_workgroups) grid: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
    let logical = group.x + group.y * grid.x;
    if group.z != 0u || logical >= params.info.x || arrayLength(&frame) < MAP_BASE ||
       params.info.z > 1u || frame[8] != 0u {
        return;
    }
    let job = scratch[logical];
    if job.x == 0u { return; }
    let local = scratch[params.info.x + logical / LANES].y + job.y;
    let own = frame[params.info.z * 4u + 1u];
    if local > own || job.x > own - local { return; }
    let base = local + select(0u, frame[1], params.info.z == 1u);
    let limit = min(min(params.info.w, frame[9]), (arrayLength(&frame) - MAP_BASE) / 2u);
    if base > limit || job.x > limit - base { return; }

    let storage_plan = m1_storage_plan();
    let physical = arena[HEADER + logical] - 1u; // preflight by count
    let slot = storage_plan.slots + physical * SLOT_WORDS;
    let quads = quad_count(slot);
    if job.x <= INLINE_WORDS {
        if lane < job.x { emit_word(base + lane, physical, lane >= quads, slot + 12u + lane); }
        return;
    }

    // One workgroup per logical slot. Each lane takes its word of each
    // MicroBlock; all follow the same preflighted (one-based) link sequence.
    var block = arena[slot + 7u];
    for (var stripe = 0u; stripe < job.x; stripe += BLOCK_WORDS) {
        let i = stripe + lane;
        if i < job.x {
            let address = MICRO_BIT | ((block - 1u) * BLOCK_WORDS + lane);
            emit_word(base + i, physical, i >= quads, address);
        }
        block = arena[storage_plan.next_block + block - 1u];
    }
}
