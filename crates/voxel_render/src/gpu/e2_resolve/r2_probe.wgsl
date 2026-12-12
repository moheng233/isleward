// Non-timed E2 R2: independently expand exact-grid vertices from the original
// GPU frame directory, R2 edge mask and (27-bit ordinal, 5-bit local) token.
// There is no CPU vertex buffer, skirt, bias, or change to the V-buffer ID.
struct Params {
    clip_from_rebased: mat4x4<f32>,
    rebased_from_clip: mat4x4<f32>,
    base: vec4<i32>,
    info: vec4<u32>,
}
struct VerifyArgs {
    first_vertex: u32,
    vertex_count: u32,
    _pad: vec2<u32>,
}
@group(0) @binding(0) var<storage, read> arena: array<u32>;
@group(0) @binding(1) var<storage, read> micro: array<u32>;
@group(0) @binding(2) var<storage, read> frame: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;
@group(0) @binding(4) var<uniform> templates: array<vec4<u32>, 512>;
@group(0) @binding(5) var<storage, read> masks: array<u32>;
@group(0) @binding(6) var<storage, read> tokens: array<u32>;
@group(1) @binding(0) var<storage, read_write> checked_vertices: array<vec4<u32>>;
@group(1) @binding(1) var<uniform> verify_args: VerifyArgs;

const MAP_BASE: u32 = 16u;
const SLOT_WORDS: u32 = 20u;
const SLOT_MASK: u32 = 0x00ffffffu;
const SLOPE_BIT: u32 = 0x40000000u;
const MICRO_BIT: u32 = 0x80000000u;
// Never valid in the original V ABI; compute readback treats this as failure.
const BAD_VERTEX: u32 = 0x80000000u;
// Readback-only: an unwritten zero record cannot pass, even for ordinal 0.
const AUDIT_WRITTEN: u32 = 0x20000000u;
const POS_CORNERS: array<u32, 6> = array(0u, 1u, 3u, 0u, 3u, 2u);
const NEG_CORNERS: array<u32, 6> = array(0u, 3u, 1u, 0u, 2u, 3u);

struct Vertex {
    xyz: vec3<i32>,
    id: u32,
}
struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) packed_id: u32,
}

fn knot(mask: u32, length: u32, k: u32) -> u32 {
    if k == 0u { return 0u; }
    var bits = mask;
    for (var i = 1u; i < k; i += 1u) {
        bits &= bits - 1u;
    }
    if bits == 0u { return length; }
    return firstTrailingBit(bits);
}

// First half, A=(0,0) B=(w,0) C=(w,h). Join the segments before the
// last A-B segment to C, then those of B-C to that last segment's start.
fn half_triangle(ab: u32, bc: u32, w: u32, h: u32, i: u32, k: u32) -> vec2<u32> {
    let n = countOneBits(ab);
    if i < n {
        if k == 2u { return vec2(w, h); }
        return vec2(knot(ab, w, i + k), 0u);
    }
    if k == 0u { return vec2(knot(ab, w, n), 0u); }
    return vec2(w, knot(bc, h, i - n + k - 1u));
}

fn invalid() -> Vertex { return Vertex(vec3<i32>(0), BAD_VERTEX); }

fn pull(vertex: u32) -> Vertex {
    let token = tokens[vertex / 3u];
    let ordinal = token >> 5u;
    let local = token & 31u;
    let own_entity = select(0u, 1u, ordinal >= frame[1]);
    if ordinal >= frame[9] || own_entity != params.info.z || local >= 30u {
        return invalid();
    }
    let i = MAP_BASE + 2u * ordinal;
    let flags = frame[i];
    let addr = frame[i + 1u];
    var word = 0u;
    if (addr & MICRO_BIT) != 0u { word = micro[addr & ~MICRO_BIT]; }
    else { word = arena[addr]; }
    let slot = 16u + arena[0] + arena[1] + 2u * arena[2] + (flags & SLOT_MASK) * SLOT_WORDS;
    let node = bitcast<vec3<i32>>(vec3(arena[slot], arena[slot + 1u], arena[slot + 2u]));
    let cell = node * 16 - params.base.xyz
        + vec3<i32>(vec3(word & 15u, (word >> 4u) & 15u, (word >> 8u) & 15u));
    let slope = flags & SLOPE_BIT;
    let mask = masks[ordinal];
    var k = vertex % 3u;
    var point = vec3<u32>(0u);
    if slope != 0u {
        let shape = (word >> 12u) & 31u;
        let tri = (word >> 17u) & 31u;
        if local != 0u || mask != 0u || tri >= 16u { return invalid(); }
        let code = templates[shape * 16u + tri][k];
        point = vec3(code & 1u, (code >> 1u) & 1u, (code >> 2u) & 1u);
    } else {
        let dir = (word >> 18u) & 7u;
        if dir >= 6u { return invalid(); }
        let w = ((word >> 12u) & 7u) + 1u;
        let h = ((word >> 15u) & 7u) + 1u;
        var uv = vec2<u32>(0u);
        if mask == 0u {
            if local >= 2u { return invalid(); }
            let corner = select(NEG_CORNERS[3u * local + k], POS_CORNERS[3u * local + k], (dir & 1u) != 0u);
            uv = vec2(select(0u, w, (corner & 1u) != 0u), select(0u, h, (corner & 2u) != 0u));
        } else {
            let u0 = mask & 255u;
            let u1 = (mask >> 8u) & 255u;
            let v0 = (mask >> 16u) & 255u;
            let v1 = mask >> 24u;
            let valid_h = (1u << h) - 2u;
            let valid_w = (1u << w) - 2u;
            let first = 1u + countOneBits(v0) + countOneBits(u1);
            let count = first + 1u + countOneBits(u0) + countOneBits(v1);
            if (((u0 | u1) & ~valid_h) | ((v0 | v1) & ~valid_w)) != 0u || local >= count {
                return invalid();
            }
            if (dir & 1u) == 0u && k != 0u { k = 3u - k; }
            if local < first {
                uv = half_triangle(v0, u1, w, h, local, k);
            } else {
                // Second half walks C-D-A. Reverse directed masks, then reflect
                // both axes and rotate the vertex order from C,D,A to A,C,D.
                let ab = reverseBits(v1) >> (31u - w);
                let bc = reverseBits(u0) >> (31u - h);
                uv = vec2(w, h) - half_triangle(ab, bc, w, h, local - first, (k + 2u) % 3u);
            }
        }
        let axis = dir / 2u;
        point[axis] = dir & 1u;
        point[(axis + 1u) % 3u] = uv.x;
        point[(axis + 2u) % 3u] = uv.y;
    }
    return Vertex(cell + vec3<i32>(point), ordinal | slope);
}

@vertex
fn vs_r2(@builtin(vertex_index) vertex: u32) -> VertexOut {
    // vertex_index includes first_vertex for the hull's disjoint interval.
    let p = pull(vertex);
    if p.id == BAD_VERTEX { return VertexOut(vec4(2.0, 0.0, 0.0, 1.0), p.id); }
    let clip = params.clip_from_rebased * vec4<f32>(vec3<f32>(p.xyz), 1.0);
    return VertexOut(clip, p.id);
}

@fragment
fn fs_r2(input: VertexOut) -> @location(0) u32 { return input.packed_id; }

@compute @workgroup_size(64)
fn verify_pull(@builtin(global_invocation_id) lane: vec3<u32>,
               @builtin(num_workgroups) grid: vec3<u32>) {
    let local = lane.x + lane.y * grid.x * 64u;
    if local >= verify_args.vertex_count { return; }
    let index = verify_args.first_vertex + local;
    let p = pull(index);
    checked_vertices[index] = vec4(bitcast<vec3<u32>>(p.xyz), p.id | AUDIT_WRITTEN);
}
