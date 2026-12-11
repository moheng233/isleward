// 仅无保守深度声明的非计时审计。private 变量每 invocation 初始为零。
@group(0) @binding(5) var<storage,read_write> ez_counts:array<atomic<u32>>;
struct EzState {
    shard:u32, row:u32, entry:f32, final_z:f32,
    cells:u32, empty:u32, nonempty:u32, shapes:u32, neighbors:u32, uniforms:u32,
};
var<private> ez_local:EzState;

fn ez_add(metric:u32,n:u32) {
    if n==0u { return; }
    let old=atomicAdd(&ez_counts[metric*EZ_SHARDS+ez_local.shard],n);
    if old>0xffffffffu-n { atomicStore(&ez_counts[EZ_OVERFLOW],1u); }
}
fn ez_before_face(pos:vec2f) {
    let p=vec2u(pos);
    ez_local.shard=(p.x&15u)+16u*(p.y&15u);
    ez_add(eh_fs,1u);
}
fn ez_accepted(pos:vec4f,front:bool) {
    let final_z=bitcast<f32>(ez_depth(ez_pixel(pos.xy)));
    ez_local.final_z=final_z; ez_local.entry=pos.z;
    ez_add(select(eh_accepted_back,eh_accepted_front,front),1u);
    if !(pos.z>=0. && pos.z<=1. && final_z>=0. && final_z<=1.) { ez_add(eh_bad_depth,1u); }
    var row=er_background;
    if final_z!=0. {
        if pos.z<final_z { row=er_lt; }
        else if pos.z==final_z { row=er_eq; }
        else { row=er_gt; }
    }
    ez_local.row=row;
    ez_add(eh_background+row,1u);
}
fn ez_finish(outcome:u32) {
    let base=EZ_GROUP_BASE+(ez_local.row*EZ_OUTCOMES+outcome)*EZ_FIELDS;
    ez_add(base+ef_candidates,1u);
    ez_add(base+ef_dda_cells,ez_local.cells);
    ez_add(base+ef_dda_empty,ez_local.empty);
    ez_add(base+ef_dda_nonempty,ez_local.nonempty);
    ez_add(base+ef_shape_calls,ez_local.shapes);
    ez_add(base+ef_neighbor_calls,ez_local.neighbors);
    ez_add(base+ef_uniform,ez_local.uniforms);
}
fn ez_written(z:f32) {
    ez_add(eh_written,1u);
    if !(z>0. && z<=1.) { ez_add(eh_bad_depth,1u); }
    if z>ez_local.entry {
        ez_add(eh_above_entry,1u);
        // 正有限 f32 的位模式与实数单调同序；规范化 -0 避免 ULP 无符号减法绕回。
        let entry_bits=select(bitcast<u32>(ez_local.entry),0u,ez_local.entry==0.);
        atomicMax(&ez_counts[EZ_MAX_DELTA*EZ_SHARDS+ez_local.shard],bitcast<u32>(z-ez_local.entry));
        atomicMax(&ez_counts[EZ_MAX_ULP*EZ_SHARDS+ez_local.shard],bitcast<u32>(z)-entry_bits);
    }
    var outcome=eo_nearer;
    if z==ez_local.final_z { outcome=eo_same_final; }
    else if z<ez_local.final_z { outcome=eo_farther; }
    ez_finish(outcome);
}

