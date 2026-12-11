// Fixed synthetic compute load only. One independent u32 per invocation;
// no voxel buffers, frame attachments, textures, rasterization or present.
@group(0) @binding(0) var<storage, read_write> scratch: array<u32>;
override lanes: u32 = 64u;
override steps: u32 = 96u;

@compute @workgroup_size(lanes)
fn frame_load(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&scratch) {
        return;
    }
    var x = id.x ^ 0x9e3779b9u;
    for (var i = 0u; i < steps; i += 1u) {
        x = ((x ^ (x >> 13u)) * 0x85ebca6bu) + i;
        x = (x << 7u) | (x >> 25u);
    }
    scratch[id.x] = x;
}
