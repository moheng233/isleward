// Shared by the derived B vertex and Resolve modules. No extra binding.
fn r5_directory_base() -> u32 { return R5_MAP_WORDS + 2u * params.info.w + R5_FIXED_TRAILER; }
fn r5_directory_record(e: u32) -> u32 { return r5_directory_base() + R5_CLASS_HEAD + R5_ENTITY_WORDS * e; }

fn r5_directory_len() -> u32 {
    if params.info.w == 0u || params.info.w > R5_ORDINAL { return 0u; }
    let base = r5_directory_base();
    let len = arrayLength(&frame);
    if base > len || R5_CLASS_HEAD > len - base || frame[R5_CULL_STATUS] != 0u { return 0u; }
    let n = frame[base + R5_CLASS_ENTITIES];
    if n == 0u || n > R5_MAX_ENTITIES || r5_directory_record(n) > len
       || frame[R5_CULL_NEXT] != n {
        return 0u;
    }
    return n;
}

fn r5_span() -> vec2<u32> {
    let e = params.info.z;
    if e >= r5_directory_len() { return vec2<u32>(0u); }
    var lo = 0u;
    if e > 0u { lo = frame[r5_directory_record(e - 1u)]; }
    let hi = frame[r5_directory_record(e)];
    if lo > hi || hi > frame[R5_CULL_TOTAL] || hi > params.info.w { return vec2<u32>(0u); }
    return vec2<u32>(lo, hi);
}

fn r5_owns(ordinal: u32) -> bool {
    let span = r5_span();
    return ordinal >= span.x && ordinal < span.y;
}
