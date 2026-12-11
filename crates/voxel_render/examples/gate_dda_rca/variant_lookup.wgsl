@group(0) @binding(4) var<storage, read> packed_symbols: array<u32>;
fn symbol_at(p: vec3i) -> u32 {
    let base=vec3u(packed_symbols[0],packed_symbols[1],packed_symbols[2]);
    let size=vec3u(packed_symbols[3],packed_symbols[4],packed_symbols[5]);
    if any(p<bitcast<vec3i>(base)) { return 0u; }
    // 无符号差值避免 p - min 的有符号溢出；越界即空气，不让鲁棒读钳位成邻居。
    let q=bitcast<vec3u>(p)-base;
    if any(q>=size) { return 0u; }
    let i=q.x+size.x*(q.y+size.y*q.z);
    let pair=packed_symbols[6u+(i>>1u)];
    return (pair>>(16u*(i&1u)))&0xffffu;
}
