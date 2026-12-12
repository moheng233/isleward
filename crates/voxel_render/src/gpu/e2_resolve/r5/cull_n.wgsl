// Appended to B's count and emit. The caller encodes init, ordered prefixes,
// seal, then all emits. No draw arg is usable before seal and completed emit.
@group(0) @binding(5) var<storage, read_write> r5_draw_args: array<u32>;
@group(0) @binding(6) var<uniform> r5_cull_cfg: vec4<u32>; // E, job cap, frame words, reserved

fn r5_cull_base() -> u32 { return R5_MAP_WORDS + 2u * params.info.w + R5_FIXED_TRAILER; }
fn r5_cull_record(e: u32) -> u32 { return r5_cull_base() + R5_CLASS_HEAD + R5_ENTITY_WORDS * e; }

fn r5_cull_ok() -> bool {
    let n = r5_cull_cfg.x;
    let cap = params.info.w;
    if n == 0u || n > R5_MAX_ENTITIES || cap == 0u || cap > R5_ORDINAL
       || r5_cull_cfg.y > R5_MAX_PIXELS || r5_cull_cfg.w != 0u || params.base.w != 2 {
        return false;
    }
    return arrayLength(&frame) == r5_cull_cfg.z
        && r5_cull_record(n) + r5_cull_cfg.y == r5_cull_cfg.z
        && arrayLength(&r5_draw_args) == n * R5_INDIRECT_WORDS;
}

fn r5_zero_draws() {
    let len = min(arrayLength(&r5_draw_args), R5_INDIRECT_WORDS * R5_MAX_ENTITIES);
    for (var i = 0u; i < len; i++) { r5_draw_args[i] = 0u; }
}

fn r5_cull_fail(reason: u32) {
    r5_zero_draws();
    if arrayLength(&frame) > R5_CULL_TOTAL {
        frame[R5_CULL_STATUS] = reason;
        frame[R5_CULL_TOTAL] = 0u;
    }
    if arrayLength(&frame) > R5_BATCH_STATUS {
        frame[R5_BATCH_STATUS] |= R5_FAULT_CULL;
    }
}

@compute @workgroup_size(1)
fn r5_init() {
    r5_zero_draws();
    if !r5_cull_ok() || params.info.z != 0u { r5_cull_fail(INVARIANT); return; }
    for (var i = 0u; i < R5_MAP_WORDS; i++) {
        if i != R5_BATCH_STATUS { frame[i] = 0u; }
    }
    let at = r5_cull_base();
    for (var i = at; i < r5_cull_record(r5_cull_cfg.x); i++) { frame[i] = 0u; }
    frame[at + R5_CLASS_STATUS] = R5_UNARMED;
    frame[at + R5_CLASS_ENTITIES] = r5_cull_cfg.x;
    frame[at + R5_CLASS_JOB_CAP] = r5_cull_cfg.y;
}

@compute @workgroup_size(1)
fn r5_prefix() {
    if !r5_cull_ok() { r5_cull_fail(INVARIANT); return; }
    if frame[R5_CULL_STATUS] != 0u { return; }
    let e = params.info.z;
    if e >= r5_cull_cfg.x || e != frame[R5_CULL_NEXT] || !valid_scratch() || !m1_storage_plan().ok {
        r5_cull_fail(INVARIANT);
        return;
    }
    let cap = params.info.w;
    let prior = frame[R5_CULL_TOTAL];
    if prior > cap { r5_cull_fail(CAPACITY); return; }
    var n = 0u;
    for (var g = 0u; g < params.info.y; g++) {
        let i = params.info.x + g;
        let size = scratch[i].x;
        if size == BAD_GROUP { r5_cull_fail(INVARIANT); return; }
        if size > cap - prior - n { r5_cull_fail(CAPACITY); return; }
        scratch[i].y = n;
        n += size;
    }
    frame[r5_cull_record(e)] = prior + n;
    frame[R5_CULL_TOTAL] = prior + n;
    frame[R5_CULL_NEXT] = e + 1u;
}

fn r5_previous_end(e: u32) -> u32 {
    if e == 0u { return 0u; }
    return frame[r5_cull_record(e - 1u)];
}

fn r5_emit_ready() -> bool {
    return r5_cull_ok() && frame[R5_CULL_STATUS] == 0u
        && frame[R5_CULL_NEXT] == r5_cull_cfg.x && params.info.z < r5_cull_cfg.x;
}

@compute @workgroup_size(1)
fn r5_seal() {
    if !r5_cull_ok() { r5_cull_fail(INVARIANT); return; }
    if frame[R5_CULL_STATUS] != 0u { r5_zero_draws(); return; }
    if frame[R5_CULL_NEXT] != r5_cull_cfg.x { r5_cull_fail(INVARIANT); return; }
    var prior = 0u;
    for (var e = 0u; e < r5_cull_cfg.x; e++) {
        let end = frame[r5_cull_record(e)];
        if end < prior || end > params.info.w { r5_cull_fail(INVARIANT); return; }
        let at = R5_INDIRECT_WORDS * e;
        r5_draw_args[at] = 30u; // B's fixed geometry; no R1 dependency.
        r5_draw_args[at + 1u] = end - prior;
        r5_draw_args[at + 2u] = 0u;
        r5_draw_args[at + 3u] = 0u;
        prior = end;
    }
    if prior != frame[R5_CULL_TOTAL] { r5_cull_fail(INVARIANT); }
}
