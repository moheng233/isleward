// E2 ③: six canonical base vertices plus four same-ID six-vertex skirts.
struct Params {
    clip_from_rebased: mat4x4<f32>,
    rebased_from_clip: mat4x4<f32>,
    base: vec4<i32>,
    info: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> arena: array<u32>;
@group(0) @binding(1) var<storage, read> micro: array<u32>;
@group(0) @binding(2) var<storage, read> frame: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;
@group(0) @binding(4) var<uniform> templates: array<vec4<u32>, 512>;
@group(0) @binding(5) var<storage, read> edge_flags: array<u32>;
@group(0) @binding(6) var<storage, read> triangles: array<u32>;

const MAP_BASE: u32 = 16u;
const SLOT_WORDS: u32 = 20u;
const SLOT_MASK: u32 = 0x00ffffffu;
const SLOPE_BIT: u32 = 0x40000000u;
const MICRO_BIT: u32 = 0x80000000u;
const EDGE_BIAS: f32 = 0.001;

// U,V are cyclic successors of the face axis, hence U×V = +axis.
// The two directions use opposite outward winding, with a common diagonal.
const POS_CORNERS: array<u32, 6> = array(0u, 1u, 3u, 0u, 3u, 2u);
const NEG_CORNERS: array<u32, 6> = array(0u, 3u, 1u, 0u, 2u, 3u);

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) packed_id: u32,
}

fn clipped() -> VertexOut {
    return VertexOut(vec4<f32>(2.0, 0.0, 0.0, 1.0), 0xffffffffu);
}

fn expansion(address: u32) -> u32 {
    if params.base.w == 0 { return 0u; }
    // One byte per M1 word; inline arena and MicroBlock words share one
    // contiguous address space. A/B each select one nibble of that byte.
    let addr = (address & ~MICRO_BIT) + select(0u, arrayLength(&arena), (address & MICRO_BIT) != 0u);
    let shift = 8u * (addr & 3u) + select(0u, 4u, params.base.w == 2);
    return (edge_flags[addr / 4u] >> shift) & 15u;
}

// Geometry is common to both submission policies. `vertex` is always the
// original vertex number within the fixed 30-vertex prototype.
fn pull(ordinal: u32, vertex: u32) -> VertexOut {
    let i = MAP_BASE + 2u * ordinal;
    let flags = frame[i];
    let addr = frame[i + 1u];
    var word = 0u;
    if (addr & MICRO_BIT) != 0u { word = micro[addr & ~MICRO_BIT]; }
    else { word = arena[addr]; }

    let slot = 16u + arena[0] + arena[1] + 2u * arena[2] + (flags & SLOT_MASK) * SLOT_WORDS;
    let node = bitcast<vec3<i32>>(vec3<u32>(arena[slot], arena[slot + 1u], arena[slot + 2u]));
    let cell = node * 16 - params.base.xyz + vec3<i32>(vec3<u32>(word & 15u, (word >> 4u) & 15u, (word >> 8u) & 15u));
    let slope = flags & SLOPE_BIT;
    var point = vec3<i32>(0);
    var bias = vec3<f32>(0.0);
    if slope != 0u {
        if vertex >= 6u { return clipped(); }
        let shape = (word >> 12u) & 31u;
        let tri = (word >> 17u) & 31u;
        if tri >= 16u { return clipped(); }
        // First triangle exactly matches the template winding; the second
        // triangle has three identical positions and produces no fragments.
        let k = select(0u, vertex, vertex < 3u);
        let code = templates[shape * 16u + tri][k];
        point = vec3<i32>(vec3<u32>(code & 1u, (code >> 1u) & 1u, (code >> 2u) & 1u));
    } else {
        let dir = (word >> 18u) & 7u;
        if dir >= 6u { return clipped(); }
        let positive = (dir & 1u) != 0u;
        let axis = dir / 2u;
        let ua = (axis + 1u) % 3u;
        let va = (axis + 2u) % 3u;
        let i = vertex % 6u;
        let corner = select(NEG_CORNERS[i], POS_CORNERS[i], positive);
        let w = i32(((word >> 12u) & 7u) + 1u);
        let h = i32(((word >> 15u) & 7u) + 1u);
        let upper_u = (corner & 1u) != 0u;
        let upper_v = (corner & 2u) != 0u;
        point[axis] = i32(dir & 1u);
        point[ua] = select(0,w,upper_u);
        point[va] = select(0,h,upper_v);
        if vertex >= 6u {
            let edge = vertex / 6u - 1u;
            if (expansion(addr) & (1u << edge)) == 0u { return clipped(); }
            // Preserve both exact base endpoints on BOTH neighbours. A
            // shifted original corner would quantize a once-shared screen
            // edge differently even when the geometric planes overlap.
            if edge < 2u {
                point[ua] = select(0,w,edge==1u);
                if upper_u == (edge==1u) { bias[ua] = select(-EDGE_BIAS,EDGE_BIAS,edge==1u); }
            } else {
                point[va] = select(0,h,edge==3u);
                if upper_v == (edge==3u) { bias[va] = select(-EDGE_BIAS,EDGE_BIAS,edge==3u); }
            }
        }
    }
    // Integer assembly before a single f32 transform is shared by every
    // incident base primitive. Project the tiny skirt direction separately
    // instead of rounding it into the potentially thousands-wide grid.
    var clip = params.clip_from_rebased * vec4<f32>(vec3<f32>(cell + point), 1.0);
    if any(bias != vec3<f32>(0.0)) { clip += params.clip_from_rebased * vec4<f32>(bias, 0.0); }
    return VertexOut(clip, ordinal | slope);
}

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32,
           @builtin(instance_index) instance: u32) -> VertexOut {
    let ordinal = instance + select(0u, frame[1], params.info.z == 1u);
    return pull(ordinal, vertex);
}

@vertex
fn vs_sparse(@builtin(vertex_index) vertex: u32) -> VertexOut {
    // vertex_index includes first_vertex; entity 1 starts at its own interval.
    let tri = triangles[vertex / 3u];
    return pull(tri >> 4u, (tri & 15u) * 3u + vertex % 3u);
}

@fragment
fn fs_main(input: VertexOut) -> @location(0) u32 {
    return input.packed_id;
}
