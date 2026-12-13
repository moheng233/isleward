// One invocation per transaction, at most 32 compiler footers. Each old batch
// and its replacement may have different counts (including a deleted page).
struct Tail {
    counts: vec2u,
    bases: vec2u,
    max_slice: u32,
    spill: u32,
    faults: u32,
    overflow_slices: u32,
}
@group(0) @binding(0) var<storage, read> tails: array<Tail>;
// New capacities first, then immutable old counts.
@group(0) @binding(1) var<storage, read> limits: array<vec2u>;
@group(0) @binding(2) var<storage, read_write> args: array<vec4u>;

@compute @workgroup_size(1)
fn select_draws() {
    let n = arrayLength(&tails);
    let count = arrayLength(&limits);
    var valid = true;
    for (var i = 0u; i < n; i++) {
        let t = tails[i];
        valid = valid && t.faults == 0u && all(t.bases == vec2u(0u)) && all(t.counts <= limits[i]);
    }
    for (var i = 0u; i < count; i++) {
        var draw = vec2u(0u);
        if valid && i < n { draw = tails[i].counts; }
        if !valid && i >= n { draw = limits[i]; }
        // first_instance must stay zero even for the second record range.
        // The low three vertex bits are local indices for template fill/edges.
        let base = draw.x << 3u;
        args[4u*i] = vec4u(6u, draw.x, 0u, 0u);
        args[4u*i+1u] = vec4u(3u, draw.y, base, 0u);
        args[4u*i+2u] = vec4u(12u, draw.x, 0u, 0u);
        args[4u*i+3u] = vec4u(6u, draw.y, base, 0u);
    }
    // Read back the actual device decision together with the original tails.
    // Zeroed or missing dispatches must not look like a successful selection.
    args[4u*count] = vec4u(select(2u, 1u, valid), n, count, 0u);
    args[4u*count+1u] = vec4u(0u);
}
