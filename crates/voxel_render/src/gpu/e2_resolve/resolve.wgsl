// §③: resolve one published pair. The two dispatches own disjoint pixels.
// Host prefixes entity 0 before entity 1, reserving ID 0xffffffff for background.
struct Params {
    clip_from_rebased: mat4x4<f32>,
    rebased_from_clip: mat4x4<f32>,
    base: vec4<i32>,
    info: vec4<u32>,
    ray_hi: array<vec4<f32>,4>,
    q_lo: array<vec4<u32>,6>,
    q_hi: array<vec4<u32>,6>,
};
@group(0) @binding(0) var<storage, read> nodes: array<u32>;
@group(0) @binding(1) var<storage, read> headers: array<u32>;
@group(0) @binding(2) var<storage, read> payload0: array<u32>;
@group(0) @binding(3) var<storage, read> payload1: array<u32>;
@group(0) @binding(4) var<storage, read> payload2: array<u32>;
@group(0) @binding(5) var<storage, read> arena: array<u32>;
@group(0) @binding(6) var<storage, read> micro: array<u32>;
@group(0) @binding(7) var<storage, read> frame: array<u32>;
@group(0) @binding(8) var<uniform> params: Params;
@group(0) @binding(9) var<uniform> templates: array<vec4<u32>,512>;
@group(0) @binding(10) var vis: texture_2d<u32>;
@group(0) @binding(11) var depth: texture_depth_2d;
@group(0) @binding(12) var resolved: texture_storage_2d<r32uint, write>;
@group(1) @binding(0) var source: texture_storage_2d<rgba32sint, write>;

const EMPTY: u32 = 0xffffffffu;
const BAD: u32 = 0xfffffffeu;
const SLOPE: u32 = 0x40000000u;
const OFFSET: u32 = 0x3fffffffu;
const MICRO: u32 = 0x80000000u;

fn rank(mask: vec2<u32>, bit: u32) -> u32 {
    return select(0u, countOneBits(mask.x), bit >= 32u)
        + countOneBits(mask[bit >> 5u] & ((1u << (bit & 31u)) - 1u));
}

fn ordinal(p: vec3<i32>) -> u32 {
    let q = vec3<u32>(p & vec3<i32>(3));
    return q.x + 4u*q.y + 16u*q.z;
}

fn bit_set(mask: vec2<u32>, bit: u32) -> bool {
    return (mask[bit >> 5u] & (1u << (bit & 31u))) != 0u;
}

fn symbol_at(slot: u32, cell: vec3<i32>) -> vec2<u32> {
    // The resident 16 B record travels with the versioned M1 slot. No root
    // traversal. 0/1/2 indirections: uniform Node16 / brick entry / mixed brick.
    let ptr = arena[slot+5u];
    if arena[slot+6u] == 1u { return vec2<u32>(ptr, 0u); }
    let mask = vec2<u32>(arena[slot+3u], arena[slot+4u]);
    let b = ordinal(cell >> vec3<u32>(2u));
    if !bit_set(mask,b) { return vec2<u32>(0u,1u); }
    let brick = nodes[ptr+rank(mask,b)];
    if (brick & MICRO) != 0u { return vec2<u32>(brick & ~MICRO,1u); }
    if brick == 0u { return vec2<u32>(0u,2u); }
    let h = brick - 1u;
    let bits = vec2<u32>(headers[h],headers[h+1u]);
    let v = ordinal(cell);
    if !bit_set(bits,v) { return vec2<u32>(0u,2u); }
    let address = headers[h+2u];
    let offset = (address & OFFSET) + rank(bits,v);
    switch address >> 30u {
        case 0u: { return vec2<u32>(payload0[offset],2u); }
        case 1u: { return vec2<u32>(payload1[offset],2u); }
        case 2u: { return vec2<u32>(payload2[offset],2u); }
        default: { return vec2<u32>(0u,2u); }
    }
}

fn decode_xyz(v: u32) -> vec3<i32> {
    return vec3<i32>(i32(v & 15u), i32((v >> 4u) & 15u), i32((v >> 8u) & 15u));
}

fn in_range_coord(x: f32, lo: i32, hi: i32) -> i32 {
    // Select a finite source address before float-to-int. Also handles +/-inf.
    return i32(clamp(select(f32(lo), x, x == x), f32(lo), f32(hi)));
}

// Two-word two's-complement arithmetic (low, high) for Q46 coefficients.
fn wide_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let x = a.x + b.x;
    return vec2<u32>(x,a.y+b.y+u32(x<a.x));
}
fn wide_neg(a: vec2<u32>) -> vec2<u32> { return wide_add(~a,vec2<u32>(1u,0u)); }
fn wide_mul(a: vec2<u32>, b: i32) -> vec2<u32> {
    let u = u32(abs(b));
    let low = (a.x & 65535u) * u;
    let mid = (a.x >> 16u) * u + (low >> 16u);
    let p = vec2<u32>((mid << 16u) | (low & 65535u),a.y*u+(mid>>16u));
    return select(p,wide_neg(p),b<0i);
}
fn coeff(k: u32, a: u32) -> vec2<u32> { return vec2<u32>(params.q_lo[k][a],params.q_hi[k][a]); }
fn affine(px: vec2<i32>, k: u32, a: u32) -> vec2<u32> {
    return wide_add(wide_add(coeff(k,a),wide_mul(coeff(k+1u,a),px.x)),wide_mul(coeff(k+2u,a),px.y));
}
fn at_or_above(px: vec2<i32>, a: u32, t: u32, plane: i32, boundary: i32) -> bool {
    let da = affine(px,0u,a);
    let dt = affine(px,0u,t);
    let c = affine(px,3u,3u-a-t);
    let orient = select(wide_neg(c),c,t==(a+1u)%3u);
    let det = wide_add(wide_add(wide_mul(dt,plane),wide_mul(da,-boundary)),orient);
    // Each of the three affine coefficients is rounded once to Q46.
    // Bound the sum of their absolute quantization errors in Q46 ulps;
    // intervals containing zero use the upper (closed-low) half-open cell.
    // This does not change the independent f64 comparator or its hard gate.
    let error = ((u32(abs(plane)) + u32(abs(boundary)) + 1u) * (1u + u32(px.x) + u32(px.y)) + 1u) / 2u;
    let m = select(det,wide_neg(det),(det.y & 0x80000000u) != 0u);
    return (m.y == 0u && m.x <= error) || ((da.y ^ det.y) & 0x80000000u) == 0u;
}
fn tangent(px: vec2<i32>, rd: vec3<f32>, node: vec3<i32>, a: u32, t: u32, plane: i32, distance: f32, lo: i32, span: i32) -> i32 {
    if span == 0 { return lo; }
    let approx = fma(rd[t],distance,params.ray_hi[0u][t] - f32(node[t]));
    let error = 0.00035 + 0.0000015 * max(1.0,abs(distance)) * (1.0 + abs(rd[t]) / max(0.000000001,abs(rd[a])));
    if approx == approx && error < 0.25 {
        let edge = round(approx);
        if abs(approx-edge)>error || edge<=f32(lo) || edge>f32(lo+span) {
            return in_range_coord(floor(approx),lo,lo+span);
        }
        let i = i32(edge);
        return select(i-1,i,at_or_above(px,a,t,plane,node[t]+i));
    }
    // At most three probes for a Chunk8 tangent on an almost parallel ray.
    var l = lo;
    var r = lo+span+1;
    while r-l > 1 {
        let i = (l+r)/2;
        if at_or_above(px,a,t,plane,node[t]+i) { l=i; } else { r=i; }
    }
    return l;
}

struct Sample {
    out: u32,
    xyz: vec4<i32>,
    save: bool,
};

fn resolve_at(ix: vec2<u32>) -> Sample {
    let dims = textureDimensions(vis);
    if any(ix >= dims) { return Sample(EMPTY,vec4<i32>(0),false); }
    let xy = vec2<i32>(ix);
    let id = textureLoad(vis, xy, 0).x;
    if id == EMPTY {
        return Sample(EMPTY,vec4<i32>(0),params.info.z == 0u);
    }
    let nth = id & OFFSET;
    if select(0u, 1u, nth >= frame[1u]) != params.info.z { return Sample(EMPTY,vec4<i32>(0),false); }
    if nth >= frame[9u] || frame[8u] != 0u || (id & MICRO) != 0u {
        return Sample(BAD,vec4<i32>(0),true);
    }
    let m = 16u + 2u*nth;
    let info = frame[m];
    let address = frame[m+1u];
    let slot = 16u + arena[0u] + arena[1u] + 2u*arena[2u] + 20u*(info & 0x00ffffffu);
    let slope = (id & SLOPE) != 0u;
    if (info & SLOPE) != (id & SLOPE) {
        return Sample(BAD,vec4<i32>(0),true);
    }
    var packed = 0u;
    if (address & MICRO) == 0u { packed = arena[address]; }
    else { packed = micro[address & ~MICRO]; }
    let node_origin = bitcast<vec3<i32>>(vec3<u32>(arena[slot],arena[slot+1u],arena[slot+2u]))*16;
    var cell = decode_xyz(packed);
    var normal = 0u;
    var shape = 0u;
    if slope {
        shape = (packed >> 12u) & 31u;
        let tri = (packed >> 17u) & 15u;
        normal = templates[16u*shape+tri].w;
    } else {
        let dir = (packed >> 18u) & 7u;
        if dir >= 6u {
            return Sample(BAD,vec4<i32>(0),true);
        }
        normal = dir;
        let a = dir / 2u;
        let u = (a+1u)%3u;
        let v = (a+2u)%3u;
        let width = i32((packed >> 12u) & 7u);
        let height = i32((packed >> 15u) & 7u);
        let center = vec2<f32>(ix) + vec2<f32>(0.5);
        let uv = center / vec2<f32>(dims);
        let z = textureLoad(depth, xy, 0);
        let clip = vec4<f32>(fma(2.0,uv.x,-1.0), fma(-2.0,uv.y,1.0), z, 1.0);
        let q = params.rebased_from_clip * clip;
        let node = node_origin - params.base.xyz;
        let rel = q.xyz / q.w - vec3<f32>(node);
        let p = select(f32(cell[a] + i32(dir&1u)), rel[a], rel[a] == rel[a]);
        let plane = round(p);
        cell[a] = i32(clamp(plane - f32(dir & 1u), 0.0, 15.0));
        // Depth chooses the normal plane. Intersect the camera-relative ray
        // with that integer plane instead of inheriting D32's interpolated
        // tangential position (far integer ties otherwise flip source cells).
        let rd = fma(vec3<f32>(center.y),params.ray_hi[3u].xyz,fma(vec3<f32>(center.x),params.ray_hi[2u].xyz,params.ray_hi[1u].xyz));
        let anchor_plane = node[a]+i32(plane);
        let distance = (f32(anchor_plane)-params.ray_hi[0u][a]) / rd[a];
        cell[u] = tangent(xy,rd,node,a,u,anchor_plane,distance,cell[u],width);
        cell[v] = tangent(xy,rd,node,a,v,anchor_plane,distance,cell[v],height);
    }
    let query = symbol_at(slot, cell);
    let s = query.x;
    let shape_fault = slope && (s & 31u) != shape;
    let out = ((s >> 5u) & 255u) | (normal << 8u) | (params.info.z << 16u) | (u32(shape_fault) << 30u);
    return Sample(out,vec4<i32>(node_origin + cell,i32(s | (query.y << 16u))),true);
}

@compute @workgroup_size(8,8) fn resolve(@builtin(global_invocation_id) i: vec3<u32>) {
    let p = resolve_at(i.xy);
    if p.save { textureStore(resolved,vec2<i32>(i.xy),vec4<u32>(p.out)); }
}
@compute @workgroup_size(8,8) fn audit(@builtin(global_invocation_id) i: vec3<u32>) {
    let p = resolve_at(i.xy);
    if p.save {
        textureStore(resolved,vec2<i32>(i.xy),vec4<u32>(p.out));
        textureStore(source,vec2<i32>(i.xy),p.xyz);
    }
}
