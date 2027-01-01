// count / emit 每工作组处理一块，allocate 扫描整个批目录。偏移单位为 u32。
struct ShapeLut {
    full: u32,
    slope: u32,
    half: array<u32, 6>,
}

struct Chunk {
    quads: u32,
    slopes: u32,
    quad_base: u32,
    slope_base: u32,
    max_slice: u32,
    spill: u32,
    faults: u32,
    overflow_slices: u32,
}

struct Params {
    chunk_count: u32,
    quad_capacity: u32,
    slope_capacity: u32,
    _pad: u32,
}

struct ScanValue {
    quads: u32,
    slopes: u32,
    max_slice: u32,
    spill: u32,
    faults: u32,
    overflow_slices: u32,
}

@group(0) @binding(0) var<storage, read> input: array<u32>;
@group(0) @binding(1) var<storage, read> shapes: array<ShapeLut>;
@group(0) @binding(2) var<storage, read_write> intermediate: array<u32>;
@group(0) @binding(3) var<storage, read_write> lane_slope_base: array<u32>;
@group(0) @binding(4) var<storage, read_write> chunks: array<Chunk>;
@group(0) @binding(5) var<storage, read_write> final_quads: array<u32>;
@group(0) @binding(6) var<storage, read_write> final_slopes: array<u32>;
@group(0) @binding(7) var<uniform> params: Params;

const STRIDE: array<u32, 3> = array(1u, 10u, 100u);
const DELTA: array<i32, 6> = array(-1, 1, -10, 10, -100, 100);
const HALO_CENTER: u32 = 111u;

// Shared cell: geometry[5:0] + full-face bits[11:6] + class[13:12] + GS summary[31:23].
const HALO_FULL_SHIFT: u32 = TEMPLATE_SHAPE_BITS;
const HALO_CLASS_SHIFT: u32 = HALO_FULL_SHIFT + 6u;
var<workgroup> halo: array<u32, HALO_LEN>;
var<workgroup> slice_quads: array<u32, AXIS_SLICES * SLICE_SCRATCH>;
var<workgroup> scan_scratch: array<ScanValue, LANES>;
var<workgroup> emit_state: u32;

fn load_halo(chunk: u32, lane: u32) -> u32 {
    let base = chunk * HALO_WORDS + 1u;
    var faults = 0u;
    for (var i = lane; i < HALO_LEN; i += LANES) {
        let raw = input[base + i];
        let cls = raw >> 16u;
        if !gs_valid_symbol(raw) || cls > 2u {
            // 不允许非法分类成为 slab 下标；计数目录仍记录故障。
            faults = INVALID_HALO_FAULT;
            halo[i] = 0u;
        } else {
            let shape = GS_STATE_GEOMETRY[raw & GS_STATE_MASK];
            halo[i] = shape | ((shapes[shape].full & 63u) << HALO_FULL_SHIFT) |
                      (cls << HALO_CLASS_SHIFT) | gs_summary_bits(raw);
        }
    }
    workgroupBarrier();
    return faults;
}

fn render_class(cell: u32) -> u32 {
    return (cell >> HALO_CLASS_SHIFT) & 3u;
}

fn material_bits(at: u32) -> u32 {
    return halo[at] & ~GS_GEOMETRY_MASK;
}

fn material_run(at: u32, step: u32, limit: u32, summary: u32) -> u32 {
    for (var i = 0u; i < limit; i++) {
        if material_bits(at + i * step) != summary { return i; }
    }
    return limit;
}

fn half_coverage(cell: u32, dir: u32) -> u32 {
    return (shapes[cell & TEMPLATE_SHAPE_MASK].full >> (6u + 4u * dir)) & 15u;
}

const SOLID_FACE: u32 = 15u;
const MATCHING_GLASS_FACE: u32 = 16u;

fn neighbor_coverage(at: u32, dir: u32) -> u32 {
    let other = halo[u32(i32(at) + DELTA[dir])];
    let opposite = dir ^ 1u;
    let full = (other & (1u << (HALO_FULL_SHIFT + opposite))) != 0u;
    if render_class(other) == 0u { return select(0u, SOLID_FACE, full); }
    if GLASS && render_class(halo[at]) == 2u && material_bits(at) == (other & ~GS_GEOMETRY_MASK) {
        if full { return MATCHING_GLASS_FACE; }
        return half_coverage(other, opposite);
    }
    return 0u;
}

fn slab(lane: u32) -> array<vec2<u32>, 3> {
    var bits: array<vec2<u32>, 3>;
    let dir = lane / 8u;
    let slice = lane & 7u;
    let axis = dir / 2u;
    let u_step = STRIDE[(axis + 1u) % 3u];
    let v_step = STRIDE[(axis + 2u) % 3u];
    for (var v = 0u; v < 8u; v++) {
        let row_start = HALO_CENTER + slice * STRIDE[axis] + v * v_step;
        for (var u = 0u; u < 8u; u++) {
            let at = row_start + u * u_step;
            let own = halo[at];
            if (own & (1u << (HALO_FULL_SHIFT + dir))) != 0u && neighbor_coverage(at, dir) == 0u {
                bits[render_class(own)][v >> 2u] |= 1u << ((v & 3u) * 8u + u);
            }
        }
    }
    return bits;
}

fn row(bits: vec2<u32>, v: u32) -> u32 {
    return (bits[v >> 2u] >> ((v & 3u) * 8u)) & 255u;
}

fn halo_index(p: vec3<u32>) -> u32 {
    return HALO_CENTER + p.x + 10u * p.y + 100u * p.z;
}

fn cell_word(p: vec3<u32>, origin: u32) -> u32 {
    // 存源格坐标，不是正向面所在的平面坐标（可能为 16）。
    return origin | p.x | (p.y << 4u) | (p.z << 8u);
}

// 玻璃按 Chunk8 寻址，原八分体位留给窗边标记。只给完整贴框的边着色，避免显出合面分界。
fn pane_bits(mask: u32) -> u32 {
    return ((mask & 1u) << 3u) | ((mask & 2u) << 6u) | ((mask & 4u) << 9u);
}

fn framed(at: u32) -> bool {
    let cell = halo[at];
    return render_class(cell) == 0u && (cell & TEMPLATE_SHAPE_MASK) != 0u;
}

fn framed_span(at: u32, step: u32, length: u32) -> bool {
    for (var i = 0u; i < length; i++) {
        if !framed(at + i * step) { return false; }
    }
    return true;
}

fn pane_quad(at: u32, du: u32, dv: u32, w: u32, h: u32) -> u32 {
    let mask = u32(framed_span(at - du, dv, h)) | (u32(framed_span(at + w * du, dv, h)) << 1u) |
               (u32(framed_span(at - dv, du, w)) << 2u);
    return pane_bits(mask) | (u32(framed_span(at + h * dv, du, w)) << 21u);
}

fn pane_slope(at: u32) -> u32 {
    for (var dir = 0u; dir < 6u; dir++) {
        if framed(u32(i32(at) + DELTA[dir])) { return pane_bits(dir + 1u); }
    }
    return 0u;
}

fn pack_quad(lane: u32, u: u32, v: u32, w: u32, h: u32, cls: u32, origin: u32) -> u32 {
    let dir = lane / 8u;
    let axis = dir / 2u;
    let u_axis = (axis + 1u) % 3u;
    let v_axis = (axis + 2u) % 3u;
    var xyz = vec3<u32>(0u);
    xyz[axis] = lane & 7u;
    xyz[u_axis] = u;
    xyz[v_axis] = v;

    let at = halo_index(xyz);
    let summary = material_bits(at);
    var extra = origin;
    if GLASS && cls == 2u { extra = pane_quad(at, STRIDE[u_axis], STRIDE[v_axis], w, h); }
    let geom = cell_word(xyz, extra) | ((w - 1u) << 12u) | ((h - 1u) << 15u) |
               (dir << 18u) | (cls << 21u);
    return gs_recolor(geom, summary);
}

fn rectangles(masks: array<vec2<u32>, 3>, lane: u32, origin: u32, spill: bool, destination: u32) -> u32 {
    let axis = (lane / 8u) / 2u;
    let u_step = STRIDE[(axis + 1u) % 3u];
    let v_step = STRIDE[(axis + 2u) % 3u];
    let slice_start = HALO_CENTER + (lane & 7u) * STRIDE[axis];
    var count = 0u;
    for (var cls = 0u; cls < 3u; cls++) {
        var bits = masks[cls];
        while (bits.x | bits.y) != 0u {
            let half = select(1u, 0u, bits.x != 0u);
            let first = firstTrailingBit(bits[half]);
            let u = first & 7u;
            let v = (first >> 3u) + 4u * half;
            let at = slice_start + u * u_step + v * v_step;
            let limit = firstTrailingBit(~(row(bits, v) >> u));
            let summary = material_bits(at);
            let w = 1u + material_run(at + u_step, u_step, limit - 1u, summary);
            let columns = ((1u << w) - 1u) << u;
            var h = 1u;
            while v + h < 8u && (row(bits, v + h) & columns) == columns {
                if material_run(at + h * v_step, u_step, w, summary) != w { break; }
                h++;
            }
            for (var y = v; y < v + h; y++) {
                bits[y >> 2u] &= ~(columns << ((y & 3u) * 8u));
            }
            if !spill && count < SLICE_SCRATCH {
                slice_quads[lane * SLICE_SCRATCH + count] = pack_quad(lane, u, v, w, h, cls, origin);
            } else if spill && count >= SLICE_SCRATCH {
                intermediate[destination + count] = pack_quad(lane, u, v, w, h, cls, origin);
            }
            count++;
        }
    }
    return count;
}

fn cell_xyz8(i: u32) -> vec3<u32> {
    return vec3<u32>(i & 7u, (i >> 3u) & 7u, i >> 6u);
}

fn slope_mask(shape: u32, at: u32) -> u32 {
    if shape < 2u { return 0u; }
    var mask = shapes[shape].slope;
    for (var dir = 0u; dir < 6u; dir++) {
        let half = shapes[shape].half[dir];
        if half == 0u { continue; }
        let cover = neighbor_coverage(at, dir);
        if cover == 0u {
            mask |= half;
        } else if GLASS && cover == MATCHING_GLASS_FACE {
            mask |= 1u << (COMPLEMENT_LAST - dir);
        } else if GLASS && cover != SOLID_FACE && cover != half_coverage(halo[at], dir) {
            mask |= half;
        }
    }
    return mask;
}

fn combine(a: ScanValue, b: ScanValue) -> ScanValue {
    return ScanValue(a.quads + b.quads, a.slopes + b.slopes, max(a.max_slice, b.max_slice),
                     a.spill + b.spill, a.faults | b.faults, a.overflow_slices + b.overflow_slices);
}

fn scan(lane: u32, value: ScanValue) -> ScanValue {
    // Inclusive Hillis–Steele；各轮跨 lane 读写用 barrier 分离。
    scan_scratch[lane] = value;
    workgroupBarrier();
    for (var dist = 1u; dist < LANES; dist *= 2u) {
        var previous: ScanValue;
        if lane >= dist { previous = scan_scratch[lane - dist]; }
        workgroupBarrier();
        scan_scratch[lane] = combine(scan_scratch[lane], previous);
        workgroupBarrier();
    }
    return scan_scratch[lane];
}

@compute @workgroup_size(LANES)
fn count(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let chunk = group.x;
    let header = input[chunk * HALO_WORDS];
    let origin = header & OCTANT_MASK;
    let faults = load_halo(chunk, lane) | select(0u, INVALID_HALO_FAULT, header != origin);
    var masks: array<vec2<u32>, 3>;
    var q = 0u;
    if lane < AXIS_SLICES {
        masks = slab(lane);
        q = rectangles(masks, lane, origin, false, 0u);
    }
    var s = 0u;
    // lane-major 与每格升序模板三角号定义三角流的顺序。
    for (var k = 0u; k < 8u; k++) {
        let at = halo_index(cell_xyz8(lane * 8u + k));
        s += countOneBits(slope_mask(halo[at] & TEMPLATE_SHAPE_MASK, at));
    }
    let spill = max(q, SLICE_SCRATCH) - SLICE_SCRATCH;
    let incl = scan(lane, ScanValue(q, s, q, spill, faults, u32(spill != 0u)));
    let outside = chunk * AXIS_BOUND + incl.quads - q;
    for (var i = 0u; i < min(q, SLICE_SCRATCH); i++) {
        intermediate[outside + i] = slice_quads[lane * SLICE_SCRATCH + i];
    }
    if spill != 0u {
        // 保持完全相同的矩形顺序，直接写出槽 32..q，不截断切片。
        _ = rectangles(masks, lane, origin, true, outside);
    }
    lane_slope_base[chunk * LANES + lane] = incl.slopes - s;
    if lane == LANES - 1u {
        chunks[chunk] = Chunk(incl.quads, incl.slopes, 0u, 0u, incl.max_slice, incl.spill,
                              incl.faults, incl.overflow_slices);
    }
}

@compute @workgroup_size(LANES)
fn allocate(@builtin(local_invocation_index) lane: u32) {
    let n = params.chunk_count;
    let step = (n + LANES - 1u) / LANES;
    let start = lane * step;
    let stop = min(n, start + step);
    var own: ScanValue;
    for (var i = start; i < stop; i++) {
        let c = chunks[i];
        own = combine(own, ScanValue(c.quads, c.slopes, c.max_slice, c.spill, c.faults, c.overflow_slices));
    }
    let incl = scan(lane, own);
    var q = incl.quads - own.quads;
    var s = incl.slopes - own.slopes;
    for (var i = start; i < stop; i++) {
        chunks[i].quad_base = q;
        chunks[i].slope_base = s;
        q += chunks[i].quads;
        s += chunks[i].slopes;
    }
    if lane == LANES - 1u {
        let too_small = incl.quads > params.quad_capacity || incl.slopes > params.slope_capacity;
        let faults = incl.faults | select(0u, CAPACITY_FAULT, too_small);
        chunks[n] = Chunk(incl.quads, incl.slopes, 0u, 0u, incl.max_slice, incl.spill,
                          faults, incl.overflow_slices);
    }
}

@compute @workgroup_size(LANES)
fn emit(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let chunk = group.x;
    let c = chunks[chunk];
    if lane == 0u {
        emit_state = select(c.slopes + 1u, 0u, chunks[params.chunk_count].faults != 0u);
    }
    let todo = workgroupUniformLoad(&emit_state);
    if todo == 0u { return; }
    for (var i = lane; i < c.quads; i += LANES) {
        final_quads[c.quad_base + i] = intermediate[chunk * AXIS_BOUND + i];
    }
    if todo == 1u { return; }
    _ = load_halo(chunk, lane);
    var off = c.slope_base + lane_slope_base[chunk * LANES + lane];
    let origin = input[chunk * HALO_WORDS];
    for (var k = 0u; k < 8u; k++) {
        let p = cell_xyz8(lane * 8u + k);
        let at = halo_index(p);
        let shape = halo[at] & TEMPLATE_SHAPE_MASK;
        var mask = slope_mask(shape, at);
        var extra = origin;
        if GLASS && mask != 0u && render_class(halo[at]) == 2u { extra = BLEND_BIT | pane_slope(at); }
        let voxel = cell_word(p, extra) | (shape << TEMPLATE_CELL_BITS);
        let summary = material_bits(at);
        while mask != 0u {
            let tri = firstTrailingBit(mask);
            final_slopes[off] = gs_recolor(voxel | (tri << (TEMPLATE_CELL_BITS + TEMPLATE_SHAPE_BITS)), summary);
            off++;
            mask &= mask - 1u;
        }
    }
}
