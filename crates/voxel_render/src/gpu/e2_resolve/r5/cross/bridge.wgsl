// Consumed after the N emit pass by the original R1 indirect steps.
const X_R1_GROUP_X: u32 = 1024u;

fn x_reset_r1() {
    if arrayLength(&frame) >= R5_MAP_WORDS {
        frame[1] = 0u;
        frame[5] = 0u;
    }
    let cap = params.info.w;
    if cap == 0u || cap > R5_ORDINAL { return; }
    let at = R5_MAP_WORDS + 2u * cap;
    if arrayLength(&frame) < at + R5_FIXED_TRAILER { return; }
    frame[at] = 0u;
    frame[at + 1u] = 1u;
    frame[at + 2u] = 1u;
    frame[at + 3u] = 0u;
}

fn x_arm_r1() {
    let end0 = frame[r5_cull_record(0u)];
    let end1 = frame[r5_cull_record(1u)];
    if end0 > end1 || end1 != frame[R5_CULL_TOTAL] || end1 > params.info.w
        || end1 > (1u << 28u) {
        r5_cull_fail(INVARIANT);
        return;
    }
    let groups = end1 / LANES + u32(end1 % LANES != 0u);
    let y = max(1u, groups / X_R1_GROUP_X + u32(groups % X_R1_GROUP_X != 0u));
    let x = groups / y + u32(groups % y != 0u);
    if x > X_R1_DEVICE_LIMIT || y > X_R1_DEVICE_LIMIT {
        r5_cull_fail(INVARIANT);
        return;
    }
    frame[1] = end0;
    frame[5] = end1 - end0;
    let at = R5_MAP_WORDS + 2u * params.info.w;
    frame[at] = x;
    frame[at + 1u] = y;
    // z=1 and reserved=0 are already initialized by x_reset_r1.
}
