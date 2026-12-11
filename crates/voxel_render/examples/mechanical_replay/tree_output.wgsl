// f.right/down 是对一个像素的微分：透视为 dD/dpixel，正交为 dO/dpixel。
// 对平面命中 D*t+O，面内微分正比于 B*den + D*dot(n,B)，DDA 边界 t
// 的微分正比于 -B[a]/D[a]。透视 B 是方向微分（比例 t>0），正交 B 是原点微分
// （比例 1）。冻结 trace_shape 的 top-left 和 trace_brick 的 crossing tie 因此都可原样复用。
struct Surface { material: u32, normal: vec3f, depth: f32 };

fn replay_surface(in: Proxy, front: bool) -> Surface {
    if front == (in.back != 0u) { discard; }
    let pixel = in.position.xy - 0.5 * vec2f(f.screen.xy);
    var offset = vec3f(0.);
    var r = Ray(f.forward.xyz * f.forward.w + f.right.xyz * pixel.x + f.down.xyz * pixel.y,
                f.right.xyz, f.down.xyz);
    if f.down.w != 0. {
        // 像素在光源眼平面上偏移；整幅图的射线平行，方向不依赖像素或代理位置。
        offset = f.right.xyz * pixel.x + f.down.xyz * pixel.y;
        r.d = f.forward.xyz;
    }
    let origin = f.eye_frac.xyz - vec3f(in.box.xyz - f.anchor.xyz) + offset;
    let hit = trace_brick(origin, r, in.box, node(in.leaf));
    if hit.symbol == 0u { discard; }
    let q = f.clip * vec4f(offset + hit.t * r.d, 1.);
    if q.z <= 0. || q.z > q.w { discard; }
    return Surface(hit.symbol >> 5u, hit.normal, q.z / q.w);
}

struct MainOutput { @location(0) albedo: vec4f, @location(1) normal_entity: vec4f, @builtin(frag_depth) depth: f32 };
@fragment fn main_fs(in: Proxy, @builtin(front_facing) front: bool) -> MainOutput {
    let hit = replay_surface(in, front);
    let v = hit.normal;
    let q = f.rotation;
    let normal = normalize(v + 2. * cross(q.xyz, cross(q.xyz, v) + q.w * v));
    return MainOutput(bench_albedo(hit.material), vec4f(normal, f32(f.screen.w)), hit.depth);
}

@fragment fn shadow_fs(in: Proxy, @builtin(front_facing) front: bool) -> @builtin(frag_depth) f32 {
    return replay_surface(in, front).depth;
}
