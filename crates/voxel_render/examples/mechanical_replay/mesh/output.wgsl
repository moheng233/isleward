// 追加到原矩形或模板模块。两种 VsOut 的 normal 都有 .xyz，material 是查表后的真实材质号。
struct BenchMrt {
    @location(0) albedo: vec4f,
    @location(1) normal_entity: vec4f,
};

@fragment
fn fs_bench(hit: VsOut) -> BenchMrt {
    // 同三角形的材质恒定；原 VS 使用 f32 插值，round 避免 6.999999 转成 6。
    return BenchMrt(bench_albedo(u32(round(hit.material))), vec4f(normalize(hit.normal.xyz), frame.camera_pos.w));
}
