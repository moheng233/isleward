// M0 tree64 bank offsets are u32 word offsets local to each binding.
@group(0) @binding(0) var<storage, read> nodes: array<u32>;
@group(0) @binding(1) var<storage, read> headers: array<u32>;
@group(0) @binding(2) var<storage, read> payload0: array<u32>;
@group(0) @binding(3) var<storage, read> payload1: array<u32>;
@group(0) @binding(4) var<storage, read> payload2: array<u32>;
// Request words: root mode (0 committed, 1 pending), count, packed u8 LUT,
// then one signed XYZ triplet per Chunk8. Seal words 0..3 are the pending
// root publication; word 6 is the scatter fault.
@group(0) @binding(5) var<storage, read> request: array<u32>;
@group(0) @binding(6) var<storage, read_write> output: array<u32>;
@group(0) @binding(7) var<storage, read> seal: array<u32>;

const UNIFORM: u32 = 1u;
const INLINE_BRICK: u32 = 1u << 31u;
const MESH_STRIDE: u32 = 1001u;
const COORD_START: u32 = 66u;

fn ordinal(at: vec3<i32>) -> u32 {
    let d = vec3<u32>(at & vec3<i32>(3));
    return d.x + 4u * d.y + 16u * d.z;
}

fn bit_set(mask: vec2<u32>, bit: u32) -> bool {
    return (mask[bit >> 5u] & (1u << (bit & 31u))) != 0u;
}

fn rank(mask: vec2<u32>, bit: u32) -> u32 {
    let before = (1u << (bit & 31u)) - 1u;
    return select(0u, countOneBits(mask.x), bit >= 32u) + countOneBits(mask[bit >> 5u] & before);
}

fn load_node(base: u32) -> vec4<u32> {
    return vec4<u32>(nodes[base], nodes[base + 1u], nodes[base + 2u], nodes[base + 3u]);
}

fn root_state() -> vec4<u32> {
    if request[0] == 0u {
        return load_node(0u);
    }
    if seal[6] != 0u {
        // No candidate root or candidate bank reads after a scatter fault.
        return vec4<u32>(0u);
    }
    return vec4<u32>(seal[0], seal[1], seal[2], seal[3]);
}

fn less3(a: vec3<i32>, b: vec3<i32>) -> bool {
    return a.x < b.x || (a.x == b.x && (a.y < b.y || (a.y == b.y && a.z < b.z)));
}

fn node16_at(at: vec3<i32>, state: vec4<u32>) -> vec4<u32> {
    let key = at >> vec3<u32>(8);
    var first = 0u;
    var end = state.y;
    while first < end {
        let mid = first + (end - first) / 2u;
        let entry = load_node(state.x + 4u * mid);
        let entry_key = bitcast<vec3<i32>>(entry.xyz);
        if all(entry_key == key) {
            var n = load_node(entry.w);
            for (var shift = 6u; shift >= 4u; shift -= 2u) {
                if n.w == UNIFORM { return n; }
                let bit = ordinal(at >> vec3<u32>(shift));
                if !bit_set(n.xy, bit) { return vec4<u32>(0u); }
                n = load_node(n.z + 4u * rank(n.xy, bit));
            }
            return n;
        }
        if less3(entry_key, key) { first = mid + 1u; } else { end = mid; }
    }
    return vec4<u32>(0u);
}

struct Brick {
    mask: vec2<u32>,
    address: u32,
    flat_symbol: u32,
}

fn brick_at(n: vec4<u32>, brick_world: vec3<i32>) -> Brick {
    let empty_mask = vec2<u32>(0u);
    if n.w == UNIFORM { return Brick(empty_mask, 0u, n.z); }
    let slot = ordinal(brick_world >> vec3<u32>(2));
    if !bit_set(n.xy, slot) { return Brick(empty_mask, 0u, 0u); }
    let brick = nodes[n.z + rank(n.xy, slot)];
    if (brick & INLINE_BRICK) != 0u { return Brick(empty_mask, 0u, brick & ~INLINE_BRICK); }
    let h = brick - 1u;
    return Brick(vec2<u32>(headers[h], headers[h + 1u]), headers[h + 2u], 0u);
}

fn payload_symbol(address: u32, slot: u32) -> u32 {
    let off = (address & 0x3fffffffu) + slot;
    switch address >> 30u {
        case 0u: { return payload0[off]; }
        case 1u: { return payload1[off]; }
        case 2u: { return payload2[off]; }
        default: { return 0u; }
    }
}

fn pack_symbol(raw: u32) -> u32 {
    let mat = (raw >> 5u) & 255u;
    let category = (request[2u + (mat >> 2u)] >> (8u * (mat & 3u))) & 255u;
    return (raw & 0xffffu) | (category << 16u);
}

@compute @workgroup_size(64)
fn gather_halo(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let chunk = group.x;
    let param = COORD_START + 3u * chunk;
    let start = bitcast<vec3<i32>>(vec3<u32>(request[param], request[param + 1u], request[param + 2u])) * 8;
    let base = chunk * MESH_STRIDE;

    // Each axis partitions [-1, 9) into Brick4 clips of lengths [1, 4, 4, 1].
    // Relative math keeps the exclusive endpoint and the loops independent of
    // signed world-coordinate limits. All 64 lanes own disjoint output cells.
    let brick_rel = vec3<i32>(i32(lane & 3u), i32((lane >> 2u) & 3u), i32(lane >> 4u)) * 4 - vec3<i32>(4);
    let clip_lo = max(brick_rel, vec3<i32>(-1));
    let clip_hi = min(brick_rel + vec3<i32>(4), vec3<i32>(9));
    let brick_world = start + brick_rel;
    let n = node16_at(brick_world, root_state());

    if lane == 21u { // Brick4 at relative (0,0,0) lies in the center Node16.
        let origin = vec3<u32>(start & vec3<i32>(15));
        output[base] = origin.x | (origin.y << 4u) | (origin.z << 8u);
        let dst = request[1] * MESH_STRIDE + 4u * chunk;
        output[dst] = n.x;
        output[dst + 1u] = n.y;
        output[dst + 2u] = n.z;
        output[dst + 3u] = n.w;
    }

    let brick = brick_at(n, brick_world);
    let flat = pack_symbol(brick.flat_symbol);
    for (var z = clip_lo.z; z < clip_hi.z; z++) {
        for (var y = clip_lo.y; y < clip_hi.y; y++) {
            let row = base + 1u + u32(clip_lo.x + 1 + 10 * (y + 1) + 100 * (z + 1));
            for (var x = clip_lo.x; x < clip_hi.x; x++) {
                let bit = ordinal(vec3<i32>(x, y, z)); // start is Brick4-aligned.
                var packed = flat;
                if bit_set(brick.mask, bit) {
                    packed = pack_symbol(payload_symbol(brick.address, rank(brick.mask, bit)));
                }
                output[row + u32(x - clip_lo.x)] = packed;
            }
        }
    }
}
