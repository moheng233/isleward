// Both streams pull this 16-byte record. For the triangle stream, first_instance
// is quad_count, so stock direct draws address the second contiguous range.
struct DrawRecord {
    base: vec3i,
    word: u32,
}

// 0 opaque, 1 glass, default both for wireframe.
override FILTER_GLASS: u32 = 2u;

fn reject_layer(word: u32) -> bool {
    return FILTER_GLASS < 2u && ((word & BLEND_BIT) != 0u) != (FILTER_GLASS == 1u);
}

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
    let mask = select(15u, 7u, (word & BLEND_BIT) != 0u);
    return vec3i((vec3u(word) >> vec3u(0u, 4u, 8u)) & vec3u(mask));
}

fn pane_bits(word: u32) -> u32 {
    return ((word >> 3u) & 1u) | ((word >> 6u) & 2u) | ((word >> 9u) & 4u);
}

fn finish(base: vec3i, offset: vec3i, local_normal: vec3f, word: u32) -> VsOut {
    // Slot zero is real material. A summary-less primitive is a contract
    // violation and must never alias a real material (including zero).
    let mat = select(256u, (word >> 23u) & 255u, (word & 0x80000000u) != 0u);
    let normal = normalize(entity.local_to_world_normal * local_normal);
    let relative = camera_relative(base + offset);
    let clip = entity.relative_voxel_to_clip * vec4f(relative, 1.0);
    // Wrap the shared origin, never the corners: a primitive may cross a tile boundary.
    let half_span = vec3i(i32(MATERIAL_WRAP / 2u));
    let origin = ((base & vec3i(i32(MATERIAL_WRAP) - 1)) ^ half_span) - half_span;
    let point = vec3f(origin + offset);
    let uv = surface_uv(point, local_normal);
    return VsOut(clip, normal, mat, uv, entity.local_to_world_normal * -relative, vec4f(1.0));
}

fn degenerate() -> VsOut {
    return VsOut(vec4f(2.0, 0.0, 0.0, 1.0), vec3f(0.0), 256u, vec2f(0.0), vec3f(0.0), vec4f(1.0));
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
    if dir >= 6u || reject_layer(rec.word) {
        return degenerate();
    }
    let axis = dir >> 1u;
    let u = (axis + 1u) % 3u;
    let v = (axis + 2u) % 3u;
    let pos = dir & 1u;
    let corner = CORNERS[select(REVERSED[vi], vi, pos != 0u)];
    var xyz = cell(rec.word);
    xyz[axis] += i32(pos);
    let size = vec2i((vec2u(rec.word) >> vec2u(12u, 15u)) & vec2u(7u)) + vec2i(1);
    let p = corner * size;
    xyz[u] += p.x;
    xyz[v] += p.y;

    var n = vec3f(0.0);
    n[axis] = select(-1.0, 1.0, pos != 0u);
    var out = finish(rec.base, xyz, n, rec.word);
    if FILTER_GLASS == 1u {
        let mask = pane_bits(rec.word) | (((rec.word >> 21u) & 1u) << 3u);
        let border = (vec4u(mask) & vec4u(1u, 2u, 4u, 8u)) != vec4u(0u);
        out.frame = select(vec4f(1.0), vec4f(vec4i(p.x, size.x - p.x, p.y, size.y - p.y)), border);
    }
    return out;
}

fn template_vertex(vi: u32, ii: u32) -> VsOut {
    let rec = records[ii];
    let shape_triangle = (rec.word >> TEMPLATE_CELL_BITS) & TEMPLATE_INDEX_MASK;
    let t = templates[shape_triangle];
    if t == 0u || reject_layer(rec.word) {
        return degenerate();
    }
    // Three 1-bit XYZ corners (sourced from SHAPE_TEMPLATES), then the
    // three signed cross-product components encoded as n+1 in two bits each.
    let bits = t >> (vi * 3u);
    let corner = vec3i((vec3u(bits) >> vec3u(0u, 1u, 2u)) & vec3u(1u));
    let n = vec3f((vec3u(t) >> vec3u(9u, 11u, 13u)) & vec3u(3u)) - vec3f(1.0);
    var out = finish(rec.base, cell(rec.word) + corner, n, rec.word);
    let side = pane_bits(rec.word);
    if FILTER_GLASS == 1u && side != 0u {
        let dir = side - 1u;
        let d = corner[dir >> 1u];
        out.frame.x = f32(select(d, 1 - d, (dir & 1u) != 0u));
    }
    return out;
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
