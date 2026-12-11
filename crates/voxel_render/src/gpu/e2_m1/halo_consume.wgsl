// Diagnostic-only tail consumer. Read both regions of the exact DirectBatch
// output rather than using a timestamp marker disconnected from the gather.
@group(0) @binding(0) var<storage, read> halo: array<u32>;
@group(0) @binding(1) var<storage, read_write> digest: array<u32, 1>;

@compute @workgroup_size(1)
fn consume_halo() {
    let n = arrayLength(&halo) / 1005u;
    let tail = (n - 1u) * 1001u;
    let node = n * 1001u + (n - 1u) * 4u;
    var h = 0x811c9dc5u;
    h = (h ^ halo[tail]) * 16777619u;
    h = (h ^ halo[tail + 112u]) * 16777619u;
    h = (h ^ halo[tail + 889u]) * 16777619u;
    h = (h ^ halo[tail + 1000u]) * 16777619u;
    for (var i = 0u; i < 4u; i++) {
        h = (h ^ halo[node + i]) * 16777619u;
    }
    digest[0] = h;
}
