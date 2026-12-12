// E2 R1, after the original ordinal map. No packing of V IDs changes here.
@group(0) @binding(0) var<storage, read> frame: array<u32>;
@group(0) @binding(1) var<storage, read> edges0: array<u32>;
@group(0) @binding(2) var<storage, read> edges1: array<u32>;
@group(0) @binding(3) var<storage, read_write> plan: array<u32>;
@group(0) @binding(4) var<storage, read_write> draw: array<u32>;
@group(0) @binding(5) var<storage, read_write> triangles: array<u32>;
@group(0) @binding(6) var<uniform> arena_words: vec4<u32>;

const LANES: u32 = 64u;
const MAP_BASE: u32 = 16u;
const SLOPE: u32 = 1u << 30u;
const MICRO: u32 = 1u << 31u;
const TOKEN_ORDINAL_CAP: u32 = 1u << 28u;
const MAX_TRIANGLES: u32 = 0xffffffffu / 3u;
const TRI_BITS: u32 = 10u;
const TRI_MASK: u32 = (1u << TRI_BITS) - 1u;

fn groups(n: u32) -> u32 { return n / LANES + u32(n % LANES != 0u); }

fn triangle_mask(ordinal: u32) -> u32 {
    let i = MAP_BASE + 2u * ordinal;
    if (frame[i] & SLOPE) != 0u { return 1u; }
    let addr = frame[i + 1u];
    let entity = u32(ordinal >= frame[1]);
    let word = (addr & ~MICRO) + select(0u, arena_words[entity], (addr & MICRO) != 0u);
    let shift = 8u * (word & 3u) + 4u; // B half-byte, as in raster.wgsl
    var enabled = 0u;
    if entity == 0u { enabled = (edges0[word / 4u] >> shift) & 15u; }
    else { enabled = (edges1[word / 4u] >> shift) & 15u; }
    // Duplicate each enabled edge bit to its pair of original triangles.
    let spread = (enabled | (enabled << 2u)) & 0x33u;
    let every_other = (spread | (spread << 1u)) & 0x55u;
    return 3u | ((every_other | (every_other << 1u)) << 2u);
}

fn valid(n: u32) -> bool {
    return frame[8] == 0u && n <= TOKEN_ORDINAL_CAP && frame[1] <= n &&
           arrayLength(&frame) >= MAP_BASE && n <= (arrayLength(&frame) - MAP_BASE) / 2u &&
           n <= arrayLength(&plan) && groups(n) <= arrayLength(&plan) - n;
}

var<workgroup> scan: array<u32, LANES>;

@compute @workgroup_size(LANES)
fn count_triangles(@builtin(workgroup_id) group: vec3<u32>,
                   @builtin(num_workgroups) grid: vec3<u32>,
                   @builtin(local_invocation_index) lane: u32) {
    let n = frame[9];
    let g = group.x + group.y * grid.x;
    let ordinal = g * LANES + lane;
    let active_group = g < groups(n) && valid(n);
    var mask = 0u;
    if active_group && ordinal < n { mask = triangle_mask(ordinal); }
    let count = countOneBits(mask);
    scan[lane] = count;
    workgroupBarrier();
    for (var step = 1u; step < LANES; step *= 2u) {
        var previous = 0u;
        if lane >= step { previous = scan[lane - step]; }
        workgroupBarrier();
        scan[lane] += previous;
        workgroupBarrier();
    }
    let inclusive = scan[lane];
    if mask != 0u { plan[ordinal] = ((inclusive - count) << TRI_BITS) | mask; }
    if active_group && lane == LANES - 1u { plan[n + g] = inclusive; }
}

fn fail(reason: u32) {
    draw[8] = reason;
    // Never reset during a Frame's lifetime; a later good sample must not hide
    // this failure from the readback outside the measured batch.
    draw[10] |= reason;
}

@compute @workgroup_size(1)
fn prefix_triangles() {
    for (var j = 0u; j < 10u; j++) { draw[j] = 0u; }
    let n = frame[9];
    if !valid(n) { fail(2u); return; }
    let boundary = frame[1];
    let limit = min(MAX_TRIANGLES, arrayLength(&triangles));
    var total = 0u;
    var split = 0u;
    for (var g = 0u; g < groups(n); g++) {
        let i = n + g;
        let count = plan[i];
        if count > limit - total { fail(1u); return; }
        if boundary < n && g == boundary / LANES {
            split = total + (plan[boundary] >> TRI_BITS);
        }
        plan[i] = total;
        total += count;
    }
    if boundary == n { split = total; }
    if total < n || split < boundary || split > total || total - split < n - boundary {
        fail(2u);
        return;
    }
    // Both draws are published only after validation. Draw 1's first_vertex
    // and vertex_count add up to at most the validated 3 * total.
    draw[0] = split * 3u;
    draw[1] = u32(split != 0u);
    draw[4] = (total - split) * 3u;
    draw[5] = u32(total != split);
    draw[6] = split * 3u;
    draw[9] = total;
}

@compute @workgroup_size(LANES)
fn emit_triangles(@builtin(workgroup_id) group: vec3<u32>,
                  @builtin(num_workgroups) grid: vec3<u32>,
                  @builtin(local_invocation_index) lane: u32) {
    let n = frame[9];
    let g = group.x + group.y * grid.x;
    let ordinal = g * LANES + lane;
    if ordinal >= n || draw[8] != 0u { return; }
    let job = plan[ordinal];
    var mask = job & TRI_MASK;
    var out = plan[n + g] + (job >> TRI_BITS);
    while mask != 0u {
        triangles[out] = (ordinal << 4u) | firstTrailingBit(mask);
        mask &= mask - 1u;
        out++;
    }
}
