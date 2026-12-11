// Only freshly allocated spans may be listed by the host. Words 0..4 of the
// node arena remain read-only here, including when a descriptor is rejected.
@group(0) @binding(0) var<storage, read_write> nodes: array<u32>;
@group(0) @binding(1) var<storage, read_write> headers: array<u32>;
@group(0) @binding(2) var<storage, read_write> payload0: array<u32>;
@group(0) @binding(3) var<storage, read_write> payload1: array<u32>;
@group(0) @binding(4) var<storage, read_write> payload2: array<u32>;

struct Seal {
    candidate: array<atomic<u32>, 4>,
    expected: array<u32, 2>,
    faults: atomic<u32>,
};
// wgpu tracks storage access at buffer granularity. All three views share one
// buffer and are declared read_write; the nonoverlapping inputs are never written.
@group(1) @binding(0) var<storage, read_write> input: array<u32>;
@group(1) @binding(1) var<storage, read_write> moves: array<vec4<u32>>;
@group(1) @binding(2) var<storage, read_write> seal: Seal;

fn bank_length(bank: u32) -> u32 {
    switch bank {
        case 0u: { return arrayLength(&nodes); }
        case 1u: { return arrayLength(&headers); }
        case 2u: { return arrayLength(&payload0); }
        case 3u: { return arrayLength(&payload1); }
        case 4u: { return arrayLength(&payload2); }
        default: { return 0u; }
    }
}

fn reject() {
    // Every rejected descriptor writes the SAME four words; never race with a
    // successful write of a new root. Only the following copy publishes these.
    atomicStore(&seal.candidate[0], nodes[0]);
    atomicStore(&seal.candidate[1], nodes[1]);
    atomicStore(&seal.candidate[2], nodes[2]);
    atomicStore(&seal.candidate[3], nodes[3]);
    atomicAdd(&seal.faults, 1u);
}

fn fits(base: u32, count: u32, limit: u32) -> bool {
    return base <= limit && count <= limit - base;
}

@compute @workgroup_size(64)
fn scatter(@builtin(workgroup_id) group: vec3<u32>,
           @builtin(num_workgroups) grid: vec3<u32>,
           @builtin(local_invocation_index) lane: u32) {
    let i = group.x + group.y * grid.x;
    if i >= arrayLength(&moves) { return; }
    let m = moves[i]; // bank, destination word, source word, word count
    let predecessor = nodes[2] == seal.expected[0] && nodes[3] == seal.expected[1];
    let empty_edit = all(m == vec4<u32>(5u, 0u, 0u, 0u));
    let valid = m.x < 5u && m.w != 0u && (m.x != 0u || m.y >= 4u)
                && fits(m.z, m.w, arrayLength(&input)) && fits(m.y, m.w, bank_length(m.x));
    if !predecessor || (!empty_edit && !valid) {
        if lane == 0u { reject(); }
        return;
    }
    if empty_edit { return; }
    for (var w = lane; w < m.w; w += 64u) {
        let v = input[m.z + w];
        let dst = m.y + w;
        switch m.x {
            case 0u: { nodes[dst] = v; }
            case 1u: { headers[dst] = v; }
            case 2u: { payload0[dst] = v; }
            case 3u: { payload1[dst] = v; }
            case 4u: { payload2[dst] = v; }
            default: {}
        }
    }
}
