// Both streams pull this 16-byte record. For the triangle stream, first_instance
// is quad_count, so stock direct draws address the second contiguous range.
struct DrawRecord {
    base: vec3i,
    word: u32,
}

struct Entity {
    relative_voxel_to_clip: mat4x4f,
    local_to_world_normal: mat3x3f,
    camera_grid: vec4i,
    camera_residual: vec4f,
}

@group(0) @binding(0) var<uniform> entity: Entity;
@group(0) @binding(1) var<storage, read> templates: array<u32>;
@group(1) @binding(0) var<storage, read> records: array<DrawRecord>;
@group(1) @binding(1) var<storage, read> page1: array<DrawRecord>;
@group(1) @binding(2) var<storage, read> page2: array<DrawRecord>;
@group(1) @binding(3) var<storage, read> page3: array<DrawRecord>;

// Only pure quad streams are concatenated. Exact binding sizes supply the prefix sums.
fn load_quad(i: u32) -> DrawRecord {
    let a = arrayLength(&records);
    let b = a + arrayLength(&page1);
    let c = b + arrayLength(&page2);
    if i < b {
        if i < a { return records[i]; }
        return page1[i - a];
    }
    if i < c { return page2[i - b]; }
    return page3[i - c];
}

struct VsOut {
    @builtin(position) @invariant clip: vec4f,
    @location(0) @interpolate(flat) normal: vec3f,
    @location(1) uv: vec2f,
    @location(2) @interpolate(flat) material: u32,
}

struct GBufferOut {
    @location(0) albedo: vec4f,
    @location(1) normal: vec4f,
    @location(2) aux: vec4f,
}

fn cell(word: u32) -> vec3i {
    return vec3i((vec3u(word) >> vec3u(0u, 4u, 8u)) & vec3u(15u));
}

fn clip_for_grid_point(p: vec3i) -> vec4f {
    let i = entity.camera_grid.xyz;
    // Subtract before converting to f32. Use unsigned modulo for portable
    // overflow semantics, then correct the rare opposite-i32-extreme case in f32.
    let delta = bitcast<vec3i>(bitcast<vec3u>(p) - bitcast<vec3u>(i));
    let overflow = ((p ^ i) & (p ^ delta)) < vec3i(0);
    let sign = (p >> vec3u(31u)) - (i >> vec3u(31u));
    let d = vec3f(delta) + select(vec3f(0.0), vec3f(sign) * 4294967296.0, overflow);
    return entity.relative_voxel_to_clip * vec4f(d - entity.camera_residual.xyz, 1.0);
}

fn finish(p: vec3i, local_normal: vec3f, uv: vec2f, word: u32) -> VsOut {
    // Slot zero is real material. A summary-less primitive is a contract
    // violation and must never alias a real material (including zero).
    let mat = select(256u, (word >> 23u) & 255u, (word & 0x80000000u) != 0u);
    return VsOut(clip_for_grid_point(p), normalize(entity.local_to_world_normal * local_normal), uv, mat);
}

fn degenerate() -> VsOut {
    return VsOut(vec4f(2.0, 0.0, 0.0, 1.0), vec3f(0.0), vec2f(0.0), 256u);
}

// Right-handed outward winding for either sign; u×v is +axis by the
// compiler's cyclic axis convention. All six directions use CCW front faces.
const CORNERS: array<vec2i, 6> = array<vec2i, 6>(
    vec2i(0, 0), vec2i(1, 0), vec2i(1, 1),
    vec2i(0, 0), vec2i(1, 1), vec2i(0, 1),
);
const REVERSED: array<u32, 6> = array<u32, 6>(0u, 2u, 1u, 3u, 5u, 4u);
const LINE_VERTICES: array<u32, 6> = array<u32, 6>(0u, 1u, 1u, 2u, 2u, 0u);

fn quad_vertex(vi: u32, ii: u32) -> VsOut {
    let rec = load_quad(ii);
    let dir = (rec.word >> 18u) & 7u;
    if dir >= 6u {
        return degenerate();
    }
    let axis = dir >> 1u;
    let u = (axis + 1u) % 3u;
    let v = (axis + 2u) % 3u;
    let pos = dir & 1u;
    let corner = CORNERS[select(REVERSED[vi], vi, pos != 0u)];
    var xyz = cell(rec.word);
    xyz[axis] += i32(pos);
    xyz[u] += corner.x * i32(((rec.word >> 12u) & 7u) + 1u);
    xyz[v] += corner.y * i32(((rec.word >> 15u) & 7u) + 1u);

    var n = vec3f(0.0);
    n[axis] = select(-1.0, 1.0, pos != 0u);
    // D1 UV uses the other axes in ascending order, not cyclic order.
    // The integer 16³ base has no effect on fract(UV) and must not be cast to f32.
    let uv = select(vec2f(f32(xyz[u]), f32(xyz[v])), vec2f(f32(xyz[v]), f32(xyz[u])), axis == 1u);
    return finish(rec.base + xyz, n, uv, rec.word);
}

fn template_vertex(vi: u32, ii: u32) -> VsOut {
    let rec = records[ii];
    let shape_triangle = (rec.word >> TEMPLATE_CELL_BITS) & TEMPLATE_INDEX_MASK;
    let t = templates[shape_triangle];
    if t == 0u {
        return degenerate();
    }
    // Three 1-bit XYZ corners (sourced from SHAPE_TEMPLATES), then the
    // three signed cross-product components encoded as n+1 in two bits each.
    let bits = t >> (vi * 3u);
    let corner = vec3i((vec3u(bits) >> vec3u(0u, 1u, 2u)) & vec3u(1u));
    let n = vec3f((vec3u(t) >> vec3u(9u, 11u, 13u)) & vec3u(3u)) - vec3f(1.0);
    let a = abs(n);
    var uv = vec2f(corner.xy);
    if a.x >= a.y && a.x >= a.z {
        uv = vec2f(corner.yz);
    } else if a.y >= a.z {
        uv = vec2f(corner.xz);
    }
    return finish(rec.base + (cell(rec.word) + corner), n, uv, rec.word);
}

@vertex
fn vs_quad(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    return quad_vertex(vi, ii);
}

// Direct draws use a single instance. Gate still supplies six vertices per
// instance with first_vertex=0; the quotient is then zero for every vertex.
@vertex
fn vs_linear_quad(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    return quad_vertex(vi % 6u, ii + vi / 6u);
}

@vertex
fn vs_linear_edges(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    let corner = ((vi / 6u) % 2u) * 3u + LINE_VERTICES[vi % 6u];
    return quad_vertex(corner, ii + vi / 12u);
}

@vertex
fn vs_template(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    // Direct draws use first_instance. Indirect draws encode the same base in
    // first_vertex to avoid requiring INDIRECT_FIRST_INSTANCE.
    return template_vertex(vi & 7u, ii + (vi >> 3u));
}

// Fallback for devices without POLYGON_MODE_LINE: emit the same triangle
// edges (including the quad diagonal) as line lists, from the same records.
@vertex
fn vs_quad_edges(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    return quad_vertex((vi / 6u) * 3u + LINE_VERTICES[vi % 6u], ii);
}

@vertex
fn vs_template_edges(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    return template_vertex(LINE_VERTICES[vi & 7u], ii + (vi >> 3u));
}

@fragment
fn fs_fill(in: VsOut) -> GBufferOut {
    let h = in.material * 2654435761u;
    let rgb = vec3f(vec3u(h, h >> 8u, h >> 16u) & vec3u(255u)) / 255.0;
    let albedo = select(vec4f(rgb, f32(in.material) / 255.0), vec4f(1.0, 0.25, 0.0, 1.0), in.material == 256u);
    return GBufferOut(albedo, vec4f(in.normal, 0.0), vec4f(fract(in.uv), 0.0, 1.0));
}

@fragment
fn fs_quad_wire() -> GBufferOut {
    return GBufferOut(vec4f(1.0, 1.0, 0.0, 1.0), vec4f(0.0), vec4f(0.0));
}

@fragment
fn fs_template_wire() -> GBufferOut {
    return GBufferOut(vec4f(1.0, 0.0, 1.0, 1.0), vec4f(0.0), vec4f(0.0));
}
