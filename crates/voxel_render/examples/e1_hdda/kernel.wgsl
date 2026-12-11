// Scene constants vary by view, never by lane. Rectangles are only a conservative
// broad phase; each passing ray is transformed and clipped against the local OBB.
struct Scene { info: vec4u, rect: array<vec4i,32> };
struct Frame { clip:mat4x4f, forward:vec4f, right:vec4f, down:vec4f,
              anchor:vec4i, eye_frac:vec4f, screen:vec4u, bases:vec4u, rotation:vec4f };
@group(0) @binding(0) var<uniform> scene:Scene;
@group(0) @binding(1) var<storage,read> frames:array<Frame>;
@group(0) @binding(2) var<storage,read> nodes:array<vec4u>;
@group(0) @binding(3) var<storage,read> bricks:array<u32>;
var<private> f:Frame;
// (node+signed directory loads, fine cell visits, intersected entities, mixed-brick entries).
var<private> counts:vec4u;
var<private> uniform_entries:u32;
var<private> previous:u32;
var<private> incoming:vec3i;
var<private> direct:bool;
const PROBE=false;
// __TREE_ACCESS__
// __PREDICATES__
// __TREE_SHAPE__
// __MATERIAL__

struct Beam {r:Ray, o:vec3f, lo:vec3i, size:vec3i, offset:vec3f};
fn beam(pixel:vec2f)->Beam {
    let lo=bitcast<vec3i>(nodes[f.bases.w].xyz);
    let hi=bitcast<vec3i>(nodes[f.bases.w+1u].xyz);
    let dx=pixel-0.5*vec2f(f.screen.xy);
    let side=f.right.xyz*dx.x+f.down.xyz*dx.y;
    var offset=vec3f(0.);
    var d=f.forward.xyz*f.forward.w+f.right.xyz*dx.x+f.down.xyz*dx.y;
    if f.down.w!=0. {offset=side; d=f.forward.xyz;}
    return Beam(Ray(d,f.right.xyz,f.down.xyz),f.eye_frac.xyz-vec3f(lo-f.anchor.xyz)+offset,lo,hi-lo,offset);
}
// At equal numeric t the ray family has a lexicographic derivative (right, down).
// The common positive factor t (perspective) or 1 (ortho) cancels in comparisons.
struct Key {t:f32, num:f32, den:f32, x:f32, y:f32, axis:u32, plane:i32};
fn bound(t:f32)->Key {return Key(t,t,1.,0.,0.,3u,0);}
fn time_order(a:Key,b:Key)->i32 {return product_sign(a.num,b.den,b.num,a.den);}
fn before(a:Key,b:Key)->bool {
    let t=time_order(a,b);if t!=0 {return t<0;}
    let x=product_sign(a.x,b.den,b.x,a.den);if x!=0 {return x<0;}
    let y=product_sign(a.y,b.den,b.y,a.den);return y<0 || (y==0 && a.axis<b.axis);
}
fn crossing(b:Beam, a:u32, plane:i32)->Key {
    let s=sign(b.r.d[a]);let n=(f32(plane)-b.o[a])*s;let den=abs(b.r.d[a]);
    return Key(n/den,n,den,-b.r.rx[a]*s,-b.r.ry[a]*s,a,plane);
}
fn interval(b:Beam)->Key {
    var enter=bound(f.right.w); var end=bound(BIG);
    for(var a=0u;a<3u;a++) {
        let d=b.r.d[a];
        if d==0. {
            let c=unit_cell(b.o[a],b.r.rx[a],b.r.ry[a]);
            if c<0 || c>=b.size[a] { return bound(BIG); }
        } else {
            let near=crossing(b,a,select(b.size[a],0,d>0.));
            let far=crossing(b,a,select(0,b.size[a],d>0.));
            if before(enter,near) {enter=near;} if before(far,end) {end=far;}
        }
    }
    if before(end,enter) {return bound(BIG);} return enter;
}
// Approximate floor is NOT the ownership test. Repair against the same integer plane
// events used to step. At a crossing explicitly force that coordinate, even if t*d
// rounded inside the old cell. Relative indices remain representable by admission.
fn locate(b:Beam, k:Key)->vec3i {
    var p=vec3i(0);
    for(var a=0u;a<3u;a++) {
        let d=b.r.d[a];
        if d==0. {p[a]=unit_cell(b.o[a],b.r.rx[a],b.r.ry[a]);continue;}
        let step=select(-1,1,d>0.);
        if a==k.axis {p[a]=k.plane-i32(step<0);continue;}
        var c=clamp(i32(floor(b.o[a]+k.t*d)),-1,b.size[a]);
        // Test both adjacent planes. This also includes zero-metric-length cells on
        // edge/corner ties without an epsilon or a float-coordinate nudge.
        while c>=0 && c<=b.size[a] && before(k,crossing(b,a,c+i32(step<0))) {
            c-=step; if c<0 || c>=b.size[a] {break;}
        }
        while c>=-1 && c<=b.size[a] && !before(k,crossing(b,a,c+i32(step>0))) {
            c+=step; if c<0 || c>=b.size[a] {break;}
        }
        p[a]=c;
    }
    return p;
}
const EMPTY=vec4u(0u,0u,0u,3u);
fn sector_node(pos:vec3i)->vec4u {
    var l=0u;var h=f.screen.z;
    while l<h {let m=l+(h-l)/2u;let v=root(m);let k=bitcast<vec3i>(v.xyz);
        if all(k==pos){return node(v.w);} if less3(k,pos){l=m+1u;}else{h=m;}}
    return EMPTY;
}
struct Walk {h:Hit,depth:f32};
fn walk(b:Beam,begin:Key)->Walk {
    let r=b.r; let step=vec3i(sign(r.d));
    var cache:array<vec4u,4>; var cold=true;var last=vec3i(0);
    var event=begin; var p=locate(b,event); var unique=false; var inside=false;
    previous=0u;
    while all(p>=vec3i(0)) && all(p<b.size) {
        let world=b.lo+p; var shift=8u;
        if cold || any((last>>vec3u(8))!=(world>>vec3u(8))) { cache[0]=sector_node(world>>vec3u(8)); }
        var n=cache[0]; var level=0u;
        while n.w==BRANCH && shift>2u {
            shift-=2u;level++;
            if cold || any((last>>vec3u(shift))!=(world>>vec3u(shift))) {
                let slot=ordinal((world>>vec3u(shift))&vec3i(3));
                var child=EMPTY; if has_bit(n,slot) {child=node(n.z+rank(n,slot));} cache[level]=child;
            }
            n=cache[level];
        }
        var edge=i32(1u<<shift); var symbol=0u;
        if n.w==2u {
            if PROBE { counts.y++; if cold || any((last>>vec3u(2))!=(world>>vec3u(2))) {counts.w++;} }
            edge=1;symbol=payload(n,ordinal(world&vec3i(3)));
        } else if n.w==UNIFORM {
            if PROBE {uniform_entries++;} symbol=n.z;
        }
        let base=world & vec3i(-edge); let local=base-b.lo;
        // Same origin convention as the frozen analytic tracer (anchor subtraction before f32).
        let o=f.eye_frac.xyz-vec3f(base-f.anchor.xyz)+b.offset;
        if cold && event.axis==3u && symbol!=0u {
            inside=covers(height(symbol&31u),vec4f(o+event.t*r.d,1.),r.rx,r.ry);
        }
        incoming=vec3i(0); direct=unique && !inside && event.axis<3u;
        if event.axis<3u {incoming[event.axis]=-step[event.axis];}
        if symbol!=0u {
            let h=trace_shape(o,r,base,edge,symbol);
            if h.symbol!=0u {
                let q=f.clip*vec4f(b.offset+h.t*r.d,1.);
                if q.z>0. && q.z<=q.w {return Walk(h,q.z/q.w);}
            }
        } else {inside=false;}
        cold=false;last=world;
        var next=bound(BIG);var ties=false;
        for(var a=0u;a<3u;a++) { if step[a]!=0 {
            let boundary=clamp(local[a]+select(0,edge,step[a]>0),0,b.size[a]);
            let k=crossing(b,a,boundary);
            let ord=time_order(k,next);
            if ord<0 {next=k;ties=false;}
            else if ord==0 {ties=true;if before(k,next) {next=k;}}
        }}
        // At least this coordinate strictly advances. Others never retreat, including
        // when an empty 64/16/4 child is skipped. No capped loop that can drop hits.
        let q=locate(b,next); let onward=select(min(p,q),max(p,q),step>vec3i(0));
        unique=!ties && time_order(event,next)!=0;
        if inside && symbol!=0u && (symbol&31u)!=1u {
            let axis=next.axis; let sign_n=f32(step[axis]); let den=abs(r.d[axis]);
            var normal=vec3f(0.);normal[axis]=-sign_n;
            let num=(f32(next.plane-local[axis])-o[axis])*sign_n;
            var ph=homogeneous(o,den,num,r.d);ph[axis]=f32(next.plane-local[axis])*den;
            let dx=homogeneous(r.rx,den,dot(normal,r.rx),r.d);let dy=homogeneous(r.ry,den,dot(normal,r.ry),r.d);
            inside=covers(height(symbol&31u),vec4f(ph,den),dx,dy);
        }
        // Edge ownership of the *new* region can involve another simultaneous plane
        // even when the old region was coarse. Never use previous for the wrong face.
        for(var a=0u;a<3u;a++) {if a!=next.axis && step[a]!=0 {
            let front=onward[a]+i32(step[a]<0);
            if time_order(crossing(b,a,front),next)==0 || time_order(crossing(b,a,front+step[a]),next)==0 {unique=false;}
        }}
        p=onward;event=next;previous=symbol;
    }
    return Walk(miss(),0.);
}
struct First {h:Hit,depth:f32,entity:u32,rotation:vec4f};
fn nearest(pixel:vec2f)->First {
    let px=vec2i(pixel);var mask=scene.info.x;var remaining=0u;
    while mask!=0u {let i=firstTrailingBit(mask);mask&=mask-1u;let rect=scene.rect[i];
        if all(px>=rect.xy)&&all(px<rect.zw){remaining|=1u<<i;}}
    var best=First(miss(),0.,32u,vec4f(0.));var first=true;
    // Near-ordered selection over the actual per-ray intervals, no tile/octant order,
    // no fixed candidate stack. Keep only a 32-bit remaining mask; rescan overlaps.
    // Even the sorted interval is NOT used as a rounded f32 proof to skip an equal hit.
    while remaining!=0u {
        var left=remaining;var eligible=0u;var index=32u;
        var selected:Beam;var start=bound(BIG);
        while left!=0u {let i=firstTrailingBit(left);left&=left-1u;
            f=frames[scene.info.y+i];let b=beam(pixel);let e=interval(b);
            if e.t<BIG {if PROBE && first {counts.z++;} eligible|=1u<<i;
                if time_order(e,start)<0 {index=i;selected=b;start=e;}}
        }
        if index==32u {break;} remaining=eligible & ~(1u<<index); first=false;
        f=frames[scene.info.y+index];let w=walk(selected,start);
        let order=product_sign(w.h.num,best.h.den,best.h.num,w.h.den);
        if w.h.symbol!=0u && (order<0 || (order==0 && index<best.entity)) {
            best=First(w.h,w.depth,index,f.rotation);
        }
    }
    return best;
}
@vertex fn vs(@builtin(vertex_index)i:u32)->@builtin(position)vec4f {
    let p=array<vec2f,3>(vec2f(-1.,-1.),vec2f(3.,-1.),vec2f(-1.,3.));return vec4f(p[i],0.5,1.);
}
struct MainOut {@location(0) a:vec4f,@location(1) n:vec4f,@builtin(frag_depth) z:f32};
@fragment fn main_fs(@builtin(position)p:vec4f)->MainOut {
    let w=nearest(p.xy);if w.h.symbol==0u{discard;}let n=w.h.normal;let q=w.rotation;
    return MainOut(bench_albedo(w.h.symbol>>5u),vec4f(normalize(n+2.*cross(q.xyz,cross(q.xyz,n)+q.w*n)),f32(w.entity+1u)),w.depth);
}
@fragment fn shadow_fs(@builtin(position)p:vec4f)->@builtin(frag_depth)f32 {
    let w=nearest(p.xy);if w.h.symbol==0u{discard;}return w.depth;
}
struct ProbeOut {@location(0) work:vec4u,@location(1) identity:vec4i};
@fragment fn probe_fs(@builtin(position)p:vec4f)->ProbeOut {
    let w=nearest(p.xy);var id=vec4i(0);
    if w.h.symbol!=0u {id=vec4i(w.h.voxel,i32((1u<<30u)|(w.entity<<20u)|(face_code(w.h.normal)<<16u)|w.h.symbol));}
    // Stay below the baseline's 32 B/sample MRT budget. A reserved word signals
    // a diagnostic-capacity error; CPU rejects it rather than reporting saturation.
    var work=counts;work.w=select(counts.w|(uniform_entries<<16u),0xffffffffu,max(counts.w,uniform_entries)>=65535u);
    return ProbeOut(work,id);
}
