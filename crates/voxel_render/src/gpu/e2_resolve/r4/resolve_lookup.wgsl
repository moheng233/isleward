    var route = R4_NO_SUMMARY;
    if r4_has_summary(packed) {
        if slope { route = R4_SLOPE_FAST; }
        else { route = select(R4_OUTSIDE_QUAD, R4_QUAD_FAST, r4_use_quad_summary(packed, cell)); }
    }
    let fast = route == R4_QUAD_FAST || route == R4_SLOPE_FAST;
    let r4_output_base = (normal << 8u) | (params.info.z << 16u);
    if fast && !r4_audit {
        // Production never visits tree storage on a summary hit. No audit
        // coordinates, branch markers, or diagnostic work in this arm.
        return Sample(r4_output_base | r4_material(packed), vec4<i32>(0), true);
    }

    // Original B on a miss; shadow query on a diagnostic summary hit. The
    // output is still the candidate's, even when its proof is incorrect.
    let query = symbol_at(slot, cell);
    let s = query.x;
    let shape_fault = !fast && slope && (s & 31u) != shape;
    let material = select((s >> 5u) & 255u, r4_material(packed), fast);
    let out = r4_output_base | material | (u32(shape_fault) << 30u);
    return Sample(out, vec4<i32>(node_origin + cell, i32(s | (query.y << 16u) | (route << R4_ROUTE_SHIFT))), true);
