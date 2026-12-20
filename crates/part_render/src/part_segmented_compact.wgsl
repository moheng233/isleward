struct CompactPartPiece {
    origin: vec3f,
    rotation_01: u32,
    rotation_2_scale_x: u32,
    scale_yz: u32,
    tint_rotation_index: u32,
    piece_count: u32,
}

@group(1) @binding(0) var<storage, read> piece_palette: array<CompactPartPiece>;

fn compact_rotation(piece: CompactPartPiece) -> mat3x3f {
    let r = vec3f(unpack2x16snorm(piece.rotation_01), unpack2x16snorm(piece.rotation_2_scale_x).x);
    let m = sqrt(1.0 - dot(r, r));
    var q: vec4f;
    switch (piece.tint_rotation_index >> 30u) {
        case 0u: { q = vec4f(m, r); }
        case 1u: { q = vec4f(r.x, m, r.yz); }
        case 2u: { q = vec4f(r.xy, m, r.z); }
        default: { q = vec4f(r, m); }
    }
    let d = 2.0 * q.xyz;
    let sq = d * q.xyz;
    let wx = q.w * d.x;
    let wy = q.w * d.y;
    let wz = q.w * d.z;
    let xy = q.x * d.y;
    let xz = q.x * d.z;
    let yz = q.y * d.z;
    return mat3x3f(
        vec3f(1.0 - (sq.y + sq.z), xy + wz, xz - wy),
        vec3f(xy - wz, 1.0 - (sq.x + sq.z), yz + wx),
        vec3f(xz + wy, yz - wx, 1.0 - (sq.x + sq.y)),
    );
}

@vertex
fn vs_segmented_part(v: SegmentedPartVertex) -> PartVaryings {
    let piece = piece_palette[v.instance * piece_palette[0].piece_count + v.piece];
    let rotation = compact_rotation(piece);
    let scale = vec3f(unpack2x16float(piece.rotation_2_scale_x).y, unpack2x16float(piece.scale_yz));
    let local_basis = mat3x3f(rotation[0] * scale.x, rotation[1] * scale.y, rotation[2] * scale.z);
    let local_position = piece.origin + local_basis * v.position_meters;
    let local_normal_basis = mat3x3f(
        cross(rotation[1], rotation[2]) / scale.x,
        cross(rotation[2], rotation[0]) / scale.y,
        cross(rotation[0], rotation[1]) / scale.z,
    );
    let tint_bits = vec3u(piece.tint_rotation_index) >> vec3u(0u, 10u, 20u);
    let tint = vec3f(tint_bits & vec3u(1023u)) / 1023.0;
    return segmented_vertex(v, local_position, local_normal_basis, tint);
}
