// Diagnostics only; the formal post-raster and joint endpoints read actual M.
@group(0) @binding(0) var<storage, read> frame: array<u32>;
@group(0) @binding(1) var<storage, read_write> sink: array<u32>;
@group(0) @binding(2) var<uniform> cfg: vec4<u32>; // E, job cap, frame words, reserved

fn class_at() -> u32 { return cfg.z - cfg.y - 16u - cfg.x * 4u; }

@compute @workgroup_size(1)
fn compact_marker() {
    let n = frame[9];
    var digest = n ^ frame[8] ^ frame[11];
    if n > 0u && n <= (class_at() - 16u) / 2u {
        digest ^= frame[16] ^ frame[16u + n] ^ frame[15u + 2u * n];
    }
    sink[0] = digest;
}

@compute @workgroup_size(1)
fn class_marker() {
    let at = class_at();
    let count = frame[at + 1u];
    let jobs = at + 16u + cfg.x * 4u;
    var digest = count ^ frame[at] ^ frame[11];
    if count > 0u && count <= cfg.y {
        digest ^= frame[jobs] ^ frame[jobs + count / 2u] ^ frame[jobs + count - 1u];
    }
    sink[0] = digest;
}
