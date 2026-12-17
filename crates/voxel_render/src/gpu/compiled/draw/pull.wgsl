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

// Unused bindings repeat the last source; subtract lengths instead of summing them.
fn load_quad(i: u32) -> DrawRecord {
    let a = arrayLength(&records);
    if i < a { return records[i]; }
    let j = i - a;
    let b = arrayLength(&page1);
    if j < b { return page1[j]; }
    let k = j - b;
    let c = arrayLength(&page2);
    if k < c { return page2[k]; }
    return page3[k - c];
}

fn cell(word: u32) -> vec3i {
    return vec3i((vec3u(word) >> vec3u(0u, 4u, 8u)) & vec3u(15u));
}

fn camera_relative(p: vec3i) -> vec3f {
    let i = entity.camera_grid.xyz;
    // Subtract before converting to f32. Use unsigned modulo for portable
    // overflow semantics, then correct the rare opposite-i32-extreme case in f32.
    let delta = bitcast<vec3i>(bitcast<vec3u>(p) - bitcast<vec3u>(i));
    let overflow = ((p ^ i) & (p ^ delta)) < vec3i(0);
    let sign = (p >> vec3u(31u)) - (i >> vec3u(31u));
    let d = vec3f(delta) + select(vec3f(0.0), vec3f(sign) * 4294967296.0, overflow);
    return d - entity.camera_residual.xyz;
}

fn finish(base: vec3i, offset: vec3i, local_normal: vec3f, word: u32) -> VsOut {
    // Slot zero is real material. A summary-less primitive is a contract
    // violation and must never alias a real material (including zero).
    let mat = select(256u, (word >> 23u) & 255u, (word & 0x80000000u) != 0u);
    let normal = normalize(entity.local_to_world_normal * local_normal);
    let relative = camera_relative(base + offset);
    let clip = entity.relative_voxel_to_clip * vec4f(relative, 1.0);
    // Wrap the shared origin, never the corners: a primitive may cross a tile boundary.
    let point = vec3f((base & vec3i(255)) + offset);
    let n = normalize(local_normal);
    let nv = dot(-relative, n);
    let tangent = -relative - n * nv;
    var uv = point.xy;
    var eye = tangent.xy;
    if n.z == 0.0 {
        if n.x != 0.0 {
            uv = point.yz;
            eye = tangent.yz;
        } else {
            uv = point.zx;
            eye = tangent.zx;
        }
    }
    return VsOut(clip, normal, mat, uv, vec3f(eye, nv));
}

fn degenerate() -> VsOut {
    return VsOut(vec4f(2.0, 0.0, 0.0, 1.0), vec3f(0.0), 256u, vec2f(0.0), vec3f(0.0));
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
    return finish(rec.base, xyz, n, rec.word);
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
    return finish(rec.base, cell(rec.word) + corner, n, rec.word);
}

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
    return template_vertex(vi, ii);
}

// Fallback for devices without POLYGON_MODE_LINE: emit the same triangle
// edges (including the quad diagonal) as line lists, from the same records.
@vertex
fn vs_template_edges(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    return template_vertex(LINE_VERTICES[vi], ii);
}

@fragment
fn fs_quad_wire() -> GBufferOut {
    return wire_out(vec4f(1.0, 1.0, 0.0, 1.0));
}

@fragment
fn fs_template_wire() -> GBufferOut {
    return wire_out(vec4f(1.0, 0.0, 1.0, 1.0));
}
