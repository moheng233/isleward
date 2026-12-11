// Diagnostic draw ONLY. Private variables start at zero per invocation. c_* and
// RCA_* are generated from the exact host layout in counters.rs.
@group(0) @binding(4) var<storage, read_write> rca_words: array<atomic<u32>>;
var<private> rca_local: array<u32, RCA_METRICS>;
var<private> rca_shard: u32;

fn rca_tick(id: u32) { rca_local[id] += 1u; }

fn rca_init(position: vec2f) {
    let xy = vec2u(position); // sample_count = 1; 16x16 screen-space interleave
    rca_shard = (xy.x & 15u) + 16u * (xy.y & 15u);
    rca_tick(c_fs_invocations);
}

fn rca_publish() {
    for (var m = 0u; m < RCA_METRICS; m++) {
        let n = rca_local[m];
        if n != 0u {
            let old = atomicAdd(&rca_words[m * RCA_SHARDS + rca_shard], n);
            // Never publish wrapped totals as valid. Helpers have no external
            // store effects; an indeterminate atomic result on them is harmless.
            if old > 0xffffffffu - n { atomicStore(&rca_words[RCA_OVERFLOW], 1u); }
        }
    }
}

fn rca_before_discard() {
    rca_tick(c_fs_discards);
    rca_publish(); // side effects BEFORE discard/demotion, never after it
}
