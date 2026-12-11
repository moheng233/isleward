// 两条几何路径共用的线性 albedo；alpha 保存精确 u8 MaterialID，第 0 号也可有效。
fn bench_albedo(mat:u32) -> vec4f {
    let h = (mat * 1664525u + 1013904223u) ^ (mat * 2246822519u);
    let c = vec3f(vec3u(h & 255u, (h >> 8u) & 255u, (h >> 16u) & 255u)) / 255.;
    return vec4f(vec3f(0.15) + 0.75*c, f32(mat)/255.);
}
