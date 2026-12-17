// 每轴 [-1, 9) 切为 1 + 4 + 4 + 1，64 个线程各查询一次 Brick4。
@compute @workgroup_size(64)
fn gs_gather(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let chunk = gs_chunk(group.x);
    let base = group.x * 1001u;
    if lane == 0u {
        let o = vec3<u32>(chunk & vec3<i32>(1)) * 8u;
        gs_halo[base] = o.x | (o.y << 4u) | (o.z << 8u);
    }
    let rel = vec3<i32>(i32(lane & 3u), i32((lane >> 2u) & 3u), i32(lane >> 4u)) - vec3<i32>(1);
    let handle = gs_brick(group.x, chunk * 2 + rel);
    let start = rel * 4;
    let lo = max(start, vec3<i32>(-1));
    let hi = min(start + vec3<i32>(4), vec3<i32>(9));
    for (var z = lo.z; z < hi.z; z++) {
        for (var y = lo.y; y < hi.y; y++) {
            let row = base + 1u + u32(10 * (y + 1) + 100 * (z + 1));
            for (var x = lo.x; x < hi.x; x++) {
                var packed = 0xffffffffu;
                if handle != 0xffffffffu {
                    packed = gs_cell(handle, vec3<u32>(vec3<i32>(x, y, z) - start));
                }
                gs_halo[row + u32(x + 1)] = packed;
            }
        }
    }
}
