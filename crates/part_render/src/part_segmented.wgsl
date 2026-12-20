struct PartPiece {
    x: vec4f,
    y: vec4f,
    z: vec4f,
    tint: vec3f,
    piece_count: u32,
}

@group(1) @binding(0) var<storage, read> piece_palette: array<PartPiece>;

@vertex
fn vs_segmented_part(v: SegmentedPartVertex) -> PartVaryings {
    let piece = piece_palette[v.instance * piece_palette[0].piece_count + v.piece];
    let local_basis = mat3x3f(piece.x.xyz, piece.y.xyz, piece.z.xyz);
    let local_origin = vec3f(piece.x.w, piece.y.w, piece.z.w);
    let local_position = local_origin + local_basis * v.position_meters;

    let inv_length = inverseSqrt(vec3f(
        dot(piece.x.xyz, piece.x.xyz),
        dot(piece.y.xyz, piece.y.xyz),
        dot(piece.z.xyz, piece.z.xyz),
    ));
    let x = piece.x.xyz * inv_length.x;
    let y = piece.y.xyz * inv_length.y;
    let z = piece.z.xyz * inv_length.z;
    // The common positive determinant cancels when the normal is normalized.
    let local_normal_basis = mat3x3f(
        cross(y, z) * inv_length.x,
        cross(z, x) * inv_length.y,
        cross(x, y) * inv_length.z,
    );
    return segmented_vertex(v, local_position, local_normal_basis, piece.tint);
}
