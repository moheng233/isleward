// B resolve/audit remain the full-screen N-entity reference entry points.
// These consume only jobs from an armed classification tail.
fn r5_job_xy(index: u32) -> vec3<u32> {
    let e = params.info.z;
    let owners = r5_directory_len();
    if e >= owners { return vec3<u32>(0u); }
    let base = r5_directory_base();
    if frame[base + R5_CLASS_STATUS] != 0u || frame[base + R5_CLASS_RUN] != 2u { return vec3<u32>(0u); }
    let at = r5_directory_record(e);
    let first = frame[at + 1u];
    let count = frame[at + 2u];
    let total = frame[base + R5_CLASS_TOTAL];
    let jobs = r5_directory_record(owners);
    if total > frame[base + R5_CLASS_JOB_CAP] || total > arrayLength(&frame) - jobs
       || index >= count || first > total || count > total - first {
        return vec3<u32>(0u);
    }
    let wh = textureDimensions(vis);
    let linear = frame[jobs + first + index];
    if wh.x == 0u || linear / wh.x >= wh.y { return vec3<u32>(0u); }
    return vec3<u32>(linear % wh.x, linear / wh.x, 1u);
}

@compute @workgroup_size(R5_LANES)
fn r5_jobs(@builtin(workgroup_id) id: vec3<u32>,
           @builtin(num_workgroups) grid: vec3<u32>,
           @builtin(local_invocation_index) lane: u32) {
    let q = r5_job_xy((id.x + id.y * grid.x) * R5_LANES + lane);
    if q.z == 0u { return; }
    let p = resolve_at(q.xy);
    if p.save { textureStore(resolved, vec2<i32>(q.xy), vec4<u32>(p.out)); }
}

@compute @workgroup_size(R5_LANES)
fn r5_jobs_audit(@builtin(workgroup_id) id: vec3<u32>,
                 @builtin(num_workgroups) grid: vec3<u32>,
                 @builtin(local_invocation_index) lane: u32) {
    let q = r5_job_xy((id.x + id.y * grid.x) * R5_LANES + lane);
    if q.z == 0u { return; }
    let p = resolve_at(q.xy);
    if p.save {
        textureStore(resolved, vec2<i32>(q.xy), vec4<u32>(p.out));
        textureStore(source, vec2<i32>(q.xy), p.xyz);
    }
}
