// Constants for this module are emitted from the Rust codec.
fn r3_pack_uv(uv: vec2<u32>) -> u32 {
    return (uv.x << R3_U_SHIFT) | (uv.y << R3_V_SHIFT);
}

fn r3_unpack_uv(id: u32) -> vec2<u32> {
    return vec2<u32>((id >> R3_U_SHIFT) & R3_CELL_MASK, (id >> R3_V_SHIFT) & R3_CELL_MASK);
}
