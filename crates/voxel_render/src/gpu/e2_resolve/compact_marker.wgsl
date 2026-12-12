// Read real preparation outputs at the end of the GPU timing window.
@group(0) @binding(0) var<storage, read> frame: array<u32>;
@group(0) @binding(1) var<storage, read> draw: array<u32>;
@group(0) @binding(2) var<storage, read> triangles: array<u32>;
@group(0) @binding(3) var<storage, read_write> sink: array<u32>;

fn map_sample() -> u32 {
    let n = frame[9];
    var value = frame[1] * 31u + n * 17u + frame[8];
    if n != 0u { value ^= frame[17u] ^ frame[17u + 2u * (n / 2u)] ^ frame[15u + 2u * n]; }
    return value;
}

@compute @workgroup_size(1)
fn fixed_prepared() { sink[0] = map_sample(); }

@compute @workgroup_size(1)
fn sparse_prepared() {
    let n = draw[9];
    var value = map_sample() ^ draw[0] ^ draw[4] ^ draw[8] ^ draw[10];
    if n != 0u { value ^= triangles[n - 1u] ^ triangles[n / 2u]; }
    sink[0] = value;
}
