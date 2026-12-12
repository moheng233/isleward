@fragment
fn fs_main(input: VertexOut) -> @location(0) u32 {
    // The flat vertex payload uses the U/V bit fields for ORIGINAL extent-1.
    // Truncation of the now nonnegative value implements the half-open bins;
    // at or beyond the upper edge, select the last real cell in the face.
    let max_cell = vec2<f32>(r3_unpack_uv(input.packed_id));
    let uv = vec2<u32>(clamp(input.face_uv, vec2<f32>(0.0), max_cell));
    return (input.packed_id & (R3_ORDINAL_MASK | R3_FRONTEND_BIT)) | r3_pack_uv(uv);
}
