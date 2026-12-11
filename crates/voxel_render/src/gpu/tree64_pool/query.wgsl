// E2 M0 production-data ABI. Word offsets are local to their storage binding.
@group(0) @binding(0) var<storage, read> nodes: array<u32>;
@group(0) @binding(1) var<storage, read> headers: array<u32>;
@group(0) @binding(2) var<storage, read> payload0: array<u32>;
@group(0) @binding(3) var<storage, read> payload1: array<u32>;
@group(0) @binding(4) var<storage, read> payload2: array<u32>;

struct Probe {
    xyz_inline: vec4<i32>,
    node16: vec4<u32>,
};
@group(1) @binding(0) var<storage, read> probes: array<Probe>;
@group(1) @binding(1) var<storage, read_write> results: array<vec4<u32>>;

const UNIFORM: u32 = 1u;
const INLINE_BRICK: u32 = 0x80000000u;

fn ordinal(p: vec3<i32>) -> u32 {
    let d = vec3<u32>(p & vec3<i32>(3));
    return d.x + 4u*d.y + 16u*d.z;
}

fn bit_set(mask: vec2<u32>, bit: u32) -> bool {
    return (mask[bit >> 5u] & (1u << (bit & 31u))) != 0u;
}

fn rank(mask: vec2<u32>, bit: u32) -> u32 {
    let before = (1u << (bit & 31u)) - 1u;
    return select(0u, countOneBits(mask.x), bit >= 32u) + countOneBits(mask[bit >> 5u] & before);
}

fn node(base: u32) -> vec4<u32> {
    return vec4<u32>(nodes[base], nodes[base+1u], nodes[base+2u], nodes[base+3u]);
}

fn less3(a: vec3<i32>, b: vec3<i32>) -> bool {
    return a.x < b.x || (a.x == b.x && (a.y < b.y || (a.y == b.y && a.z < b.z)));
}

fn node16_at(p: vec3<i32>, state: vec4<u32>) -> vec4<u32> {
    let key = p >> vec3<u32>(8);
    var first = 0u;
    var end = state.y;
    while first < end {
        let mid = first + (end-first)/2u;
        let record = node(state.x + 4u*mid);
        if less3(bitcast<vec3<i32>>(record.xyz), key) { first = mid+1u; } else { end = mid; }
    }
    if first == state.y { return vec4<u32>(0u); }
    let record = node(state.x + 4u*first);
    if any(bitcast<vec3<i32>>(record.xyz) != key) { return vec4<u32>(0u); }
    var current = node(record.w);
    for (var shift = 6u; shift >= 4u; shift -= 2u) {
        if current.w == UNIFORM { return current; }
        let bit = ordinal(p >> vec3<u32>(shift));
        if !bit_set(current.xy, bit) { return vec4<u32>(0u); }
        current = node(current.z + 4u*rank(current.xy, bit));
    }
    return current;
}

fn symbol_from_node16(n: vec4<u32>, p: vec3<i32>) -> u32 {
    if n.w == UNIFORM { return n.z; }
    let slot = ordinal(p >> vec3<u32>(2));
    if !bit_set(n.xy, slot) { return 0u; }
    let brick = nodes[n.z + rank(n.xy, slot)];
    if (brick & INLINE_BRICK) != 0u { return brick & ~INLINE_BRICK; }
    let h = brick - 1u;
    let mask = vec2<u32>(headers[h], headers[h+1u]);
    let bit = ordinal(p);
    if !bit_set(mask, bit) { return 0u; }
    let address = headers[h+2u];
    let off = (address & 0x3fffffffu) + rank(mask, bit);
    switch address >> 30u {
        case 0u: { return payload0[off]; }
        case 1u: { return payload1[off]; }
        case 2u: { return payload2[off]; }
        default: { return 0u; }
    }
}

@compute @workgroup_size(64)
fn probe(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let i = invocation.x;
    if i >= arrayLength(&probes) { return; }
    let input = probes[i];
    let state = node(0u);
    let at = input.xyz_inline.xyz;
    var n = input.node16;
    if input.xyz_inline.w == 0 { n = node16_at(at, state); }
    results[i] = vec4<u32>(symbol_from_node16(n, at), state.z, state.w, 0u);
}
