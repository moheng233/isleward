// One instance per compact tree path, NOT one full-screen ray per scene.
// Right handed, one sample per pixel, front-facing opaque *surfaces*. A proxy's
// own depth is never a candidate. Local grid and actual hit normal survive readback.
struct Frame {
    clip: mat4x4f, forward: vec4f, right: vec4f, down: vec4f,
    anchor: vec4i, eye_frac: vec4f, screen: vec4u, bases: vec4u,
};
@group(0) @binding(0) var<uniform> f: Frame;
@group(0) @binding(1) var<storage, read> nodes: array<vec4u>;
@group(0) @binding(2) var<storage, read> bricks: array<u32>;
@group(0) @binding(3) var<storage, read> paths: array<vec2u>;
const BRANCH = 0u;
const UNIFORM = 1u;
const BIG = 1e30f;

fn digit(i: u32) -> vec3i { return vec3i(vec3u(i & 3u, (i >> 2u) & 3u, i >> 4u)); }
fn ordinal(v: vec3i) -> u32 { return u32(v.x + 4*v.y + 16*v.z); }
fn node(id: u32) -> vec4u { return nodes[f.bases.y + id]; }
fn root(id: u32) -> vec4u { return nodes[f.bases.x + id]; }
fn has_bit(n: vec4u, bit: u32) -> bool {
    return (n[bit >> 5u] & (1u << (bit & 31u))) != 0u;
}
fn rank(n: vec4u, bit: u32) -> u32 {
    let before = (1u << (bit & 31u)) - 1u;
    return select(0u, countOneBits(n.x), bit >= 32u) + countOneBits(n[bit >> 5u] & before);
}
fn payload(n: vec4u, slot: u32) -> u32 {
    if !has_bit(n, slot) { return 0u; }
    return bricks[f.bases.z + n.z + rank(n, slot)];
}
fn less3(a: vec3i, b: vec3i) -> bool {
    return a.x < b.x || (a.x == b.x && (a.y < b.y || (a.y == b.y && a.z < b.z)));
}
// Only axis contact candidates need a neighbor. At most a binary directory
// search and the three 4-way splits; never scan the scene or all its proxies.
fn symbol_at(p: vec3i) -> u32 {
    let sector = p >> vec3u(8);
    var lo = 0u; var hi = f.screen.z;
    while lo < hi {
        let m = lo + (hi-lo)/2u;
        if less3(bitcast<vec3i>(root(m).xyz), sector) { lo=m+1u; } else { hi=m; }
    }
    if lo == f.screen.z { return 0u; }
    let r = root(lo);
    if any(bitcast<vec3i>(r.xyz) != sector) { return 0u; }
    var n = node(r.w);
    for (var shift=6u; shift>=2u; shift-=2u) {
        if n.w == UNIFORM { return n.z; }
        let slot=ordinal((p >> vec3u(shift)) & vec3i(3));
        if !has_bit(n,slot) { return 0u; }
        n=node(n.z+rank(n,slot));
    }
    if n.w == UNIFORM { return n.z; }
    return payload(n,ordinal(p & vec3i(3)));
}

struct Proxy {
    @builtin(position) position: vec4f,
    @location(0) @interpolate(flat) box: vec4i,
    @location(1) @interpolate(flat) leaf: u32,
    @location(2) @interpolate(flat) back: u32,
};
@vertex fn vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Proxy {
    let path = paths[f.bases.w + instance];
    let r = root(path.x);
    var origin = bitcast<vec3i>(r.xyz) * 256;
    var edge = 256; var id = r.w;
    for (var level=0u; level<3u; level++) {
        let n=node(id);
        if n.w != BRANCH { break; }
        let slot=(path.y >> (6u*level)) & 63u;
        edge/=4; origin += digit(slot)*edge; id=n.z+rank(n,slot);
    }
    let face = vertex/6u; let axis = face/2u;
    let uv = array<vec2i,6>(vec2i(0,0),vec2i(1,0),vec2i(1,1),vec2i(0,0),vec2i(1,1),vec2i(0,1))[vertex%6u];
    let positive = (face & 1u) != 0u;
    var corner = vec3i(0);
    corner[axis] = i32(positive);
    corner[(axis+1u)%3u]=select(uv.y,uv.x,positive);
    corner[(axis+2u)%3u]=select(uv.x,uv.y,positive);
    let base=vec3f(origin-f.anchor.xyz)-f.eye_frac.xyz;
    let clip=f.clip * vec4f(base+vec3f(corner*edge),1.);
    let wrow=vec3f(f.clip[0].w,f.clip[1].w,f.clip[2].w);
    let min_w=dot(wrow,base)+f32(edge)*dot(min(wrow,vec3f(0.)),vec3f(1.));
    return Proxy(clip,vec4i(origin,edge),id,u32(min_w <= f.eye_frac.w));
}

// Direction is in pixel focal-length units, WITHOUT dividing integer pixel
// offsets by the viewport and reconstructing NDC. rx/ry point right/down. Lexicographic
// (+epsilon, +epsilon^2) implements raster top-left ownership at exact edges;
// it does NOT move a sample, change a depth, or discard an uncertain pixel.
struct Ray { d: vec3f, rx: vec3f, ry: vec3f };
fn nonnegative(v: f32, x: f32, y: f32) -> bool {
    if v != 0. { return v>0.; } if x != 0. { return x>0.; } return y>=0.;
}
fn unit_cell(x: f32, dx: f32, dy: f32) -> i32 {
    return i32(floor(x))-i32(x==floor(x) && !nonnegative(0.,dx,dy));
}
// All 25 non-air solids are unit-cube z heightfields. For a Down variant q=1-z,
// so the same equations cover both orientations. h[i] := q - height[i] <= 0;
// ramps use one plane, outer corners intersect two, inner corners UNION two.
struct Height { h0: vec4f, h1: vec4f, count: u32, inner: bool };
fn height(shape: u32) -> Height {
    if shape==1u { return Height(vec4f(0.),vec4f(0.),0u,false); }
    let ramp=shape<10u;
    let variant=(shape-2u)&7u;
    let z=select(1.,-1.,variant>=4u);
    let negx=(variant&1u)!=0u;
    let negy=select((variant&2u)!=0u,negx,ramp);
    let nx=select(1.,-1.,negx); let ny=select(1.,-1.,negy);
    let q0=select(0.,1.,z<0.);
    let hx=vec4f(nx,0.,z,q0-select(1.,0.,negx));
    let hy=vec4f(0.,ny,z,q0-select(1.,0.,negy));
    if ramp { return Height(select(hx,hy,(variant&2u)!=0u),vec4f(0.),1u,false); }
    return Height(hx,hy,2u,shape>=18u);
}
fn under(h: vec4f, p: vec4f, dx: vec3f, dy: vec3f) -> bool {
    return nonnegative(-dot(h,p),-dot(h.xyz,dx),-dot(h.xyz,dy));
}
fn covers(h: Height, p: vec4f, dx: vec3f, dy: vec3f) -> bool {
    if h.count==0u { return true; }
    let a=under(h.h0,p,dx,dy);
    if h.count==1u { return a; }
    let b=under(h.h1,p,dx,dy);
    return select(a && b,a || b,h.inner);
}
fn face_code(n: vec3f) -> u32 {
    if n.z==0. || (n.x==0. && n.y==0.) {
        let axis=select(select(2u,1u,n.y!=0.),0u,n.x!=0.);
        return 2u*axis+u32(n[axis]>0.);
    }
    return 6u + 4u*u32(n.z<0.) + 2u*u32(n.y!=0.) + u32(n.x+n.y<0.);
}
struct Hit { t: f32, normal: vec3f, voxel: vec3i, symbol: u32 };
fn miss() -> Hit { return Hit(BIG,vec3f(0.),vec3i(0),0u); }

// origin is the eye relative to this cell/Uniform. Intersect only analytic
// boundary planes; testing the opposing voxel removes opaque overlap exactly,
// including partial contacts and a ray starting in a clipped occupied region.
fn trace_shape(origin: vec3f, ray: Ray, cell: vec3i, edge: i32, symbol: u32) -> Hit {
    let h=height(symbol&31u); let extent=f32(edge);
    var best=miss();
    for (var k=0u; k<6u+h.count; k++) {
        let axis=k/2u; let positive=(k&1u)!=0u;
        var plane=vec4f(0.);
        if k<6u { plane[axis]=select(-1.,1.,positive); plane.w=select(0.,-extent,positive); }
        else { plane=select(h.h0,h.h1,k==7u); }
        let n=plane.xyz;
        let den=-dot(n,ray.d);
        if den<=0. { continue; } // Geometric backfaces match the MeshCell draw.
        let num=dot(plane,vec4f(origin,1.));
        let t=num/den;
        if t<f.right.w || t>=best.t { continue; }
        // Keep p homogeneous for every inside test. Premature t division can
        // turn an exactly shared integer edge into two included silhouettes.
        var p=origin*den+num*ray.d;
        let dx=ray.rx*den+ray.d*dot(n,ray.rx);
        let dy=ray.ry*den+ray.d*dot(n,ray.ry);
        if k<6u { p[axis]=select(0.,extent*den,positive); }
        var valid=true;
        for (var a=0u; a<3u; a++) {
            if k<6u && a==axis { continue; }
            valid = valid && nonnegative(p[a],dx[a],dy[a]) && nonnegative(extent*den-p[a],-dx[a],-dy[a]);
        }
        if !valid { continue; }
        var owner=cell;
        if k<6u {
            if !covers(h,vec4f(p,den),dx,dy) { continue; }
            // Restore the precise surface voxel even when one uniform proxy spans
            // hundreds of cells. Tangential integer boundaries follow top-left.
            var v=vec3i(unit_cell(p.x/den,dx.x,dy.x),unit_cell(p.y/den,dx.y,dy.y),unit_cell(p.z/den,dx.z,dy.z));
            v[axis]=select(0,edge-1,positive);
            v=clamp(v,vec3i(0),vec3i(edge-1)); owner+=v;
            let adj=symbol_at(owner+vec3i(n));
            if adj!=0u && covers(height(adj&31u),vec4f(p-(vec3f(v)+n)*den,den),dx,dy) { continue; }
        } else if h.count==2u {
            // On the candidate plane q==h_i exactly; use h_j-h_i to avoid
            // re-testing the candidate's own rounded plane equation.
            let other=select(h.h1,h.h0,k==7u)-plane;
            if !under(select(other,-other,h.inner),vec4f(p,den),dx,dy) { continue; }
        }
        best=Hit(t,n,owner,symbol);
    }
    return best;
}

fn trace_brick(o: vec3f, r: Ray, box: vec4i, n: vec4u) -> Hit {
    if n.w==UNIFORM { return trace_shape(o,r,box.xyz,box.w,n.z); }
    var entry=f.right.w; var exit=BIG;
    for (var a=0u; a<3u; a++) {
        if r.d[a]==0. { if o[a]<0. || o[a]>4. { return miss(); } }
        else {
            let t0=-o[a]/r.d[a]; let t1=(4.-o[a])/r.d[a];
            entry=max(entry,min(t0,t1)); exit=min(exit,max(t0,t1));
        }
    }
    if entry>exit { return miss(); }
    let start=o+entry*r.d;
    var v=vec3i(0); var step=vec3i(0);
    for (var a=0u; a<3u; a++) {
        v[a]=i32(floor(start[a]))-i32(start[a]==floor(start[a]) && !nonnegative(r.d[a],r.rx[a],r.ry[a]));
        step[a]=i32(sign(r.d[a]));
    }
    v=clamp(v,vec3i(0),vec3i(3));
    // Each crossing strictly advances one coordinate; at most 1 + 3*(4-1)
    // in-bounds cells, including zero-length cells on exact crossing ties.
    for (var i=0u; i<10u; i++) {
        let s=payload(n,ordinal(v));
        if s!=0u {
            let hit=trace_shape(o-vec3f(v),r,box.xyz+v,1,s);
            if hit.symbol!=0u { return hit; }
        }
        var axis=0u; var next=BIG; var nx=0.; var ny=0.;
        for (var a=0u; a<3u; a++) {
            if step[a]==0 { continue; }
            let crossing=(f32(v[a]+i32(step[a]>0))-o[a])/r.d[a];
            let tx=-r.rx[a]/r.d[a]; let ty=-r.ry[a]/r.d[a];
            if crossing<next || (crossing==next && (tx<nx || (tx==nx && ty<ny))) {
                axis=a; next=crossing; nx=tx; ny=ty;
            }
        }
        if next>exit { break; }
        v[axis]+=step[axis];
        if v[axis]<0 || v[axis]>3 { break; }
    }
    return miss();
}

struct Output { @location(0) id: vec4i, @location(1) normal: vec4f, @builtin(frag_depth) depth: f32 };
@fragment fn fs(in: Proxy, @builtin(front_facing) front: bool) -> Output {
    if front==(in.back!=0u) { discard; }
    let pixel=in.position.xy-0.5*vec2f(f.screen.xy);
    let r=Ray(f.forward.xyz*f.forward.w+f.right.xyz*pixel.x+f.down.xyz*pixel.y,f.right.xyz,f.down.xyz);
    let o=f.eye_frac.xyz-vec3f(in.box.xyz-f.anchor.xyz);
    let hit=trace_brick(o,r,in.box,node(in.leaf));
    if hit.symbol==0u { discard; }
    let q=f.clip*vec4f(hit.t*r.d,1.);
    if q.z<=0. || q.z>q.w { discard; }
    let tag=0x10000u|((hit.symbol>>5u)<<8u)|face_code(hit.normal);
    return Output(vec4i(hit.voxel,i32(tag)),vec4f(normalize(hit.normal),0.),q.z/q.w);
}
