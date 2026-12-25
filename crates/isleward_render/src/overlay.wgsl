struct Item { a:vec4f, b:vec4f, c:vec4f, d:vec4f }
@group(0) @binding(0) var<storage,read> items:array<Item>;
fn effect_tint(effect:vec4f)->vec4f {
    var color=vec3f(0.04,0.73,1.);
    if effect.x==1. {color=vec3f(1.,0.37,0.02);}
    if effect.x==2. {color=vec3f(1.,0.03,0.01);}
    return vec4f(color,effect.y);
}

fn quad(i:u32)->vec2f {
    return array<vec2f,6>(vec2f(0,0),vec2f(1,0),vec2f(1,1),vec2f(0,0),vec2f(1,1),vec2f(0,1))[i%6u];
}
// Intersect a unit cube with one or two diagonal planes. Inset corners use
// the nearer of two wedges. Used for both the toolbar icons and ghost stamps.
struct Hit { t:f32, far:f32, n:vec3f }
fn clip(h:Hit,p:vec3f,v:vec3f,n:vec3f)->Hit {
    let f=dot(p-vec3f(0.5),n);
    let k=dot(v,n);
    var s=h;
    if abs(k)<0.000001 {if f>0.0 {s.far=-1.0;}}
    else if k>0.0 {s.far=min(h.far,-f/k);}
    else if -f/k>h.t {s.t=-f/k;s.n=normalize(n);}
    return s;
}
fn shape_hit(p:vec3f,dir:vec3f,id:u32)->Hit {
    let v=select(dir,vec3f(1e-7),abs(dir)<vec3f(1e-7));
    let a=-p/v;
    let b=(1.0-p)/v;
    let near=min(a,b);let far=max(a,b);
    let t=max(max(near.x,near.y),near.z);
    var h=Hit(t,min(min(far.x,far.y),far.z),-sign(v)*select(vec3f(0),vec3f(1),near==vec3f(t)));
    if id==0u {return Hit(1.,0.,vec3f(0.));}
    let x=PLANES[2u*id];
    if x.w==CUBE {return h;}
    let hx=clip(h,p,v,x.xyz);
    if x.w==RAMP {return hx;}
    let y=PLANES[2u*id+1u].xyz;
    if x.w==OUTER {return clip(hx,p,v,y);}
    let hy=clip(h,p,v,y);
    if hx.far<=hx.t || (hy.far>hy.t && hy.t<hx.t) {return hy;}
    return hx;
}
struct World {
    @builtin(position) pos:vec4f,
    @location(0) uv:vec2f,@location(1) size:vec2f,
    @location(2) local:vec3f,@location(3) ray:vec3f,
    @location(4) tint:vec4f,@location(5) mode:vec2f,
    @location(6) @interpolate(flat) neighbour:u32,
    @location(7) scan:vec2f,
}
fn corner(i:u32)->vec3f {
    let axis=i/12u; let side=(i/6u)%2u;
    let uv=quad(i); let p=vec3f(select(1.0-uv.x,uv.x,side==1u),uv.y,f32(side));
    if axis==1u {return p.zxy;}
    if axis==2u {return p.yzx;}
    return p;
}
@vertex fn world_vs(@builtin(vertex_index) i:u32,@builtin(instance_index) j:u32)->World {
    let obj=items[j];let m=items[u32(obj.c.w)];let extent=obj.b.xyz;
    let axis=i/12u; let side=(i/6u)%2u;
    let uv=quad(i); let p=corner(i);
    var wh=extent.xy;
    if axis==1u {wh=extent.yz;}
    if axis==2u {wh=extent.zx;}
    // Keep stamps on the same integer lattice. Expand only the selection cage.
    let offset=select(0.0,0.009,obj.a.w==3.0);
    let ray=obj.a.xyz*8.0+p*extent+(p*2.-1.)*offset;
    var pos=mat4x4f(m.a,m.b,m.c,m.d)*vec4f(ray/8.,1);
    let pair=u32(obj.d[(axis+2u)%3u]); // face order Z, X, Y
    let neighbour=(pair>>(side*8u))&255u;
    if neighbour==1u && obj.b.w==1.0 {
        pos=vec4f(0.,0.,-1.,1.); // fully shared face: clip before rasterization
    } else if obj.a.w==1.0 {
        pos.z*=1.00002; // reverse-Z bias for removal over the still-solid model
    }
    var tint=obj.c;
    var scan=vec2f(0.);
    if obj.a.w==1.0 {
        let effect=items[u32(obj.d.w)];
        tint=effect_tint(effect.c);
        let size=effect.b.xyz;
        // Sweep the entire transaction, not each unit proxy. A flat floor
        // scans along its longer side, and walls and volumes along height.
        let k=select(select(1u,0u,size.x>=size.y),2u,size.z>1. || all(size==vec3f(1.)));
        scan=vec2f((ray[k]-effect.a[k]*8.)/size[k],select(0.,1.,effect.c.x==2.));
    }
    return World(pos,uv*wh,wh,p,ray,tint,vec2f(obj.a.w,obj.b.w),neighbour,scan);
}
@fragment fn world_fs(w:World)->@location(0) vec4f {
    let px=max(fwidth(w.uv),vec2f(0.0001));
    let d=min(w.uv,w.size-w.uv)/px;
    let edge=min(d.x,d.y);
    if w.mode.x>2.5 {
        let grid=abs(fract(w.uv+0.5)-0.5)/px;
        if edge<1.0 {return vec4f(1.,1.,1.,0.97);}
        if edge<2.8 {return vec4f(w.tint.rgb,1.);}
        if edge<4.0 {return vec4f(0.01,0.04,0.07,0.95);}
        return vec4f(w.tint.rgb,select(0.13,0.56,min(grid.x,grid.y)<0.65));
    }
    var h=Hit(0.,1.,w.ray);
    if w.mode.x>0. {h=shape_hit(w.local-w.ray,w.ray,u32(round(w.mode.y)));}
    if h.t>=h.far {discard;}
    // A proxy face can reveal a recessed slope. Cull only an actual axis hit
    // covered on the opposite side, never the slope behind the shared plane.
    if w.neighbour!=0u && max(max(abs(h.n.x),abs(h.n.y)),abs(h.n.z))==1.0 {
        let adjacent=shape_hit(w.local-h.n,h.n,w.neighbour);
        if adjacent.t<=0.00001 && adjacent.far>0.00001 {discard;}
    }
    let shade=0.56+0.44*max(0.,dot(h.n,normalize(vec3f(-0.3,-0.6,1))));
    if w.mode.x>1.5 {return vec4f(w.tint.rgb*shade,0.58);}
    if w.scan.y>0.5 {return vec4f(w.tint.rgb*shade,w.tint.a*0.99);}
    let sweep=1.-smoothstep(0.,0.075,abs(w.scan.x-w.tint.a));
    return vec4f(w.tint.rgb*shade+0.52*sweep,0.42+0.54*sweep);
}
@group(1) @binding(0) var<storage,read> glyph_masks:array<u32>;
struct Hud { @builtin(position) pos:vec4f,@location(0) uv:vec2f,@location(1) tint:vec4f,@location(2) @interpolate(flat) style:vec4f }
@vertex fn hud_vs(@builtin(vertex_index) i:u32,@builtin(instance_index) j:u32)->Hud {
    let item=items[j];let uv=quad(i);
    return Hud(vec4f(item.a.xy+uv*item.a.zw,0.,1.),uv,item.b,item.c);
}
@fragment fn hud_fs(in:Hud)->@location(0) vec4f {
    let pixel=vec2f(dpdx(in.uv.x),dpdy(in.uv.y));
    if in.style.x<0. {
        let texel=vec2u(in.uv*in.style.yz);
        let index=texel.y*u32(in.style.y)+texel.x;
        let coverage=unpack4x8unorm(glyph_masks[u32(in.style.w)+index/4u])[index%4u];
        return vec4f(in.tint.rgb,in.tint.a*coverage);
    }
    if in.style.x>0.5 {
        let eye=normalize(vec3f(1.15,-1.5,1.18));
        let right=normalize(cross(-eye,vec3f(0,0,1)));
        let up=cross(eye,right);
        let p=vec3f(0.5)+eye*2.+1.8*(right*(in.uv.x-0.5)+up*(0.5-in.uv.y));
        let h=shape_hit(p,-eye,u32(round(in.style.x)));
        if h.t>=h.far {discard;}
        if in.style.w>0. {
            let m=materials[u32(in.style.w)-1u];
            // Project the pixel footprint onto the hit plane, not across silhouette edges.
            let slope=h.n/dot(eye,h.n);
            let dx=right-eye*dot(right,slope);
            let dy=up-eye*dot(up,slope);
            // A 1.5 m swatch keeps board widths comparable across tile periods.
            let size=12.;
            let s=SurfaceInput(surface_uv(p-eye*h.t,h.n)*size,
                surface_uv(dx,h.n)*(1.8*size*pixel.x),surface_uv(dy,h.n)*(-1.8*size*pixel.y),eye);
            let key=max(0.,dot(h.n,normalize(vec3f(0.,-0.48,1.))));
            let light=0.49+0.65*(key+m.sheen);
            return vec4f(mix(eval_extended(s,m),vec3f(1.),surface_sheen(s,m,h.n))*light,1.);
        }
        let light=0.36+0.64*max(0.,dot(h.n,normalize(vec3f(0.08,-0.34,1.0))));
        return vec4f(in.tint.rgb*light,1.);
    }
    let radius=in.style.w;
    if radius>0.0 {
        let q=abs(in.uv-0.5)*in.style.yz-in.style.yz*0.5+radius;
        if length(max(q,vec2f(0)))>radius {discard;}
    }
    return in.tint;
}
